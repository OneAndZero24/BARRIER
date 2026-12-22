# settings/ddpm — DDPM class-forgetting adapter (CIFAR-10, forget airplane)

`python -m settings.ddpm.run` trains one (method × variant × seed) cell, samples the paper's eval set and writes
`results.json` (schema v1, `exp/SCHEMA.md`). It reuses the DDPM code base rather than copying it:
`DDPM/ablation_regions.py` (runner, model and loader construction, RL step, checkpoint layout, `sample_for_eval`),
`runners/diffusion.py` (SalUn's retain loss and mask recipe, samplers) and `pipeline.py` (classifier and TF-FID evaluators).
It doesn't modify any of these files, and it doesn't use wandb (`barrier_plugin.runlog.RunLogger` writes `metrics.jsonl`).

## Run

```bash
# from exp/ (what launch.py submits; see exp/plan.yaml settings.ddpm.entrypoint)
python -m settings.ddpm.run --job-config RUN/config.resolved.yaml --run_dir RUN --seed 0 --stage train
python -m settings.ddpm.run --job-config RUN/config.resolved.yaml --run_dir RUN --seed 0 --stage eval --shard i --n_shards 9
python -m settings.ddpm.run --job-config RUN/config.resolved.yaml --run_dir RUN --seed 0 --stage merge

# by hand: train + all eval + merge in one process (the run is marked proxy: true)
python -m settings.ddpm.run --method salun --variant B --seed 0 --run_dir /tmp/ddpm_salun_B \
    --classifier_ckpt /path/cifar10_resnet34.pth --ref_dir /path/cifar10_without_label_0 --data_path /path/data
python -m settings.ddpm.run ... --skip_eval          # train only
python -m settings.ddpm.run ... --eval_only          # eval + merge on RUN/ckpts/ckpt.pth
python -m settings.ddpm.run --method rl --variant P --alpha 1e-3 --run_dir /tmp/cal --calibrate_mu   # -> mu_calibration.json
```

**Precedence:** defaults < `--base_config` (or the inlined `config:` of `--job-config`) < env path overrides < explicit CLI.

**Paths:**

- The pre-trained model defaults to `DDPM.pth` at the repo root. The config's GMUM path is gone (D9). `--ckpt_folder` accepts either a folder holding `ckpts/ckpt.pth` or a `.pth` file.
- Set the classifier, FID reference and CIFAR root per cluster, with flags or with env vars (`BARRIER_DDPM_CLASSIFIER`, `BARRIER_DDPM_REF_DIR`, `BARRIER_DDPM_DATA`, `BARRIER_DDPM_CKPT`). Paths aren't part of the config hash.

**Job-config keys** (resolved `config:` section): `method.name`, `preserver.{variant, alpha, mu, lambda, k, percentiles, infinity_scale, targets, skip_svd, skip_interval, interval_mode, region_mode, uniform_margin, include_mean, include_res, include_db, restrict_to_forget_subspace}`, `train.{steps, lr, batch_size, draw_retain}`, `eval.{eval_seed, ua_n, fid_n_per_class, cond_scale}`, `data.forget_label` and `paths.*`. Flat keys that use the CLI names also work.

## Training flow and paired-comparison invariants

1. Seed with `--seed`. Then build the runner, loaders (`get_forget_dataset`) and model exactly as `ablation_regions.main` does (DataParallel, strict load of `states[0]`).
2. SalUn only: compute the saliency mask (see below) on a forked RNG seeded with `--seed`, so it shifts nothing.
3. Set up the preserver on the same forget/retain loaders, with `ddpm_forward_fn` and the same `data_transform`, `betas` and `num_timesteps` kwargs as `ablation_regions.setup_protection`.
   - R: `RetainLoss(alpha)`
   - P: `PointwiseKeyLoss(mu)`
   - B: `BarrierLoss(**core_kw)`. `core_kw` is mapped as `ablation_regions.main` maps it: λ, percentiles, k, infinity_scale, actual bounds and normalize_protection from the config, plus `normalize_region=True`, `region_random_seed=0` and `sign_flip_seed=seed`.
   - none: same targets, no term.
4. Re-seed with `--seed`, because setup consumes RNG differently per variant. Then create the cycling iterators and the Adam optimizer (`get_optimizer`) over `preserver.trainable_params(model)`. The set is identical for R, P, B and none: 17 modules, the same names sha.
5. Each step runs in saliency_unlearn's order:
   - **Retain stage.** Draw the retain batch, its noise and its antithetic t. This happens in every variant (`train.draw_retain: true`), so the global RNG stream is identical across variants. R's retain forward runs inside `torch.random.fork_rng` (all CUDA devices) with a per-step derived seed, so its dropout and conditioning dropout neither shift the global stream nor reuse the forget forward's masks.
   - **Forget stage.** Run the RL forget step exactly as `rl_unlearn_steps` does: pseudo label `(c+1)%10`, antithetic t, noising, MSE.
   - **Loss.** `L_forget + preserver.loss`. For R that's `alpha·loss_registry_conditional["simple"](model, x, t, c, e, b)`; for none it's `+ nothing`, so the loss is bitwise `L_forget`.

`train.draw_retain: false` skips the retain draws. That reproduces the `ablation_regions.py` stream (the D11 paper-recipe job `ddpm.repro.B.s0`).

**Equivalence test** (`tests/test_settings_ddpm.py`): rl / B / alpha 0 / `draw_retain false`, 5 steps, run in both `grad_mode` paper and clean, the same mode on both sides. The parameters come out bit-identical to `ablation_regions.rl_unlearn_steps` on an independently built `UnlearnIntervalProtection` with the same seed and data. Other tests check: R/P/B/none trainable sets are identical, `torch.rand` after the loop is identical across variants (rl and salun), fork_rng isolation holds, the mask matches `Diffusion.generate_mask` bitwise, the subspace restriction holds, sharded and unsharded eval samples are bit-identical, and an end-to-end train → eval → merge run is idempotent.

### Gradient semantics: `train.grad_mode` (`clean` everywhere, `paper` only in `ddpm.repro_legacy.B.s0`)

**The published quirk.** `freeze_non_target_params` doesn't set `requires_grad=False`, and `optimizer.zero_grad()` clears only the 17 target modules, while `clip_grad_norm_` runs over all of `model.parameters()`. So the frozen params' grads accumulate across steps and keep inflating the global clip norm. That shrinks every trainable update more and more, an implicit decaying learning rate.

**`clean` (default, all campaign jobs).** Every grad is cleared before backward and after the step, and clipping runs over the trainable set only.

**`paper`.** Reproduces the old behaviour bit-exactly. The same switch exists in `DDPM/ablation_regions.py` (`--grad_mode`), `runners/diffusion.intact_unlearn` (`train.py --grad_mode`, pipeline `unlearn.grad_mode`), and here.

The pre-clip norm is logged as `grad_norm_preclip`.

### SalUn mask semantics

- The mask follows `runners/diffusion.generate_mask` exactly: `model.eval()`, `mode="test"` with cond_scale 2.0, the whole forget set, per-batch clipping over all params, |Σ grads|, and the global top 50% by rank over **all** parameters (ratio 0.5).
- It's then restricted to the trainable set.
- It's applied after clipping, as in saliency_unlearn, and to the trainable grads only. The frozen params' grads therefore accumulate exactly as in RL, which keeps the clip norm comparable between rl and salun.
- It's cached as `RUN/saliency_mask_seed<s>_r<ratio>.pt` (bool, targets only, plus kept counts).

### `--restrict_to_forget_subspace` (ablation row `abl:restricted`)

This forces λ = 0 and builds the full B setup only to obtain U_f (the top-k right singular vectors of the centred forget inputs of each target layer, k × d_in with orthonormal rows). Steps:

1. After clipping (and the mask), each target weight gradient G becomes G U_fᵀU_f.
2. After the Adam step, the accumulated change is projected again: W ← W0 + (W − W0) U_fᵀU_f. Adam's element-wise scaling breaks the subspace, so the second projection is the one that guarantees ΔW = ΔW_f.

Biases are frozen by default (grad zeroed, value reset), because a bias shift isn't a ΔW_f. `--restrict_keep_bias` lets them train. 1×1 convs are reshaped to [out, in].

## Eval (paper protocol, D1, D13)

- **Samples:** 500/class × 10 classes for the classifier (UA = 1 − acc on airplane; RA = mean over the 9 retained classes, plus `ra/<class>`), and 5000/class × 9 retained classes for FID. FID uses the TF Inception evaluator against `ref_dir`.
- **Sampling calls:** every call goes through `ablation_regions.sample_for_eval` and covers **one class**. It's preceded by `seed_everything(eval_seed + offset + class)`, with offset 0 for classifier samples and 100 for FID samples. So all variants and methods share eval noise, and the shard layout doesn't change any image (tested).
- **Sharding:** with 9 shards, each shard samples one FID class plus about one classifier class.
- **Merge:** links all FID parts into the paper's flat folder `fid_samples_guidance_2.0_excluded_class_0/` as `c<class>_<id>.png`. It then calls `pipeline.classifier_eval`, `classifier_eval_remaining` and `compute_fid_reference` with the arguments `ablation_regions.compute_ua_ta_fid` uses. They're called directly rather than through that wrapper because the wrapper discards the per-class accuracies and the FID extras.
- **Caching:** results are cached in `eval_metrics.json`; finished sampling items have markers in `eval_items/`.

**Per-class FID:** the generated samples do carry class ids (`fid_parts/<c>/`), but the reference folder written by `save_base_dataset.py` doesn't, because it's shuffled and flat. Getting per-class FID takes two steps:

1. `--build_per_class_ref OUT` writes the same subset split by class (first n/class train images, `save_image(normalize=True)`).
2. `--per_class_fid --per_class_ref_root OUT` adds `fid/<class>`.

Note that the stock reference uses 500/class (4500 images) unless it was built with `--n_per_class 5000`.

## Outputs (RUN = run dir)

| file | contents |
|---|---|
| `ckpts/ckpt.pth` | `[state_dict, optim_state, n_iters-1]`, as ablation_regions |
| `train.json` | train stats, `preserver.describe()`, config hash; it's the train DONE marker |
| `metrics.jsonl` | per-step `forget_loss`, `preserve_loss`, `total_loss`, `lr`, `step_time_s`, `peak_mem_gb`, `grad_norm_preclip` (every `log_freq`) |
| `class_samples/<c>/`, `fid_parts/<c>/` | eval samples |
| `results.json` | schema v1 |

In `results.json`, `train` carries the extras `preserver`, `setup_wall_s`, `draw_retain` and `salun_mask`. `table_tags` come from the registry when the plan hash matches; manual runs are `proxy: true`.

**Idempotency:** training is skipped if the ckpt exists and `train.json` has the same config hash. Sampling items and metric parts that already exist are skipped too.

## Hyper-parameters (exp/plan.yaml, D10/D11)

| | steps | lr | batch | alpha (R) | λ (B) | μ (P) | retain draws | grad_mode |
|---|---|---|---|---|---|---|---|---|
| main rl / salun | 1000 | 1e-4 | 128 | 1e-3 | 2 | 1.0 placeholder → `--calibrate_mu` | yes | clean |
| ablation rows, `ddpm.repro.B.s0` (= row `abl:lam2`, seed 0) | 3000 | 1e-4 | 128 | 0 | per row | – | no | clean |
| `ddpm.repro_legacy.B.s0` (diagnostic, no table) | 3000 | 1e-4 | 128 | 0 | 2 | – | no | paper |

**Ablation rows** (paper recipe):

| row | variant / λ | change |
|---|---|---|
| `abl:lam2` | B, λ 2 | — |
| `abl:lam1` | B, λ 1 | — |
| `abl:lam0` | B, λ 0 | none |
| `abl:restricted` | B, λ 0 | `--restrict_to_forget_subspace` |
| `abl:ia_only` | B, λ 2 | `skip_svd` |
| `abl:svd_only` | B, λ 10 | `skip_interval` |
| `abl:cemb_only` | none | targets `cemb.dense.1` |
| `abl:centre_only`, `abl:width_only` | B | core `interval_mode` |
| `abl:uniform` | B | `uniform_margin` (P2) |

Where the values come from:

- **1000 / 1e-4 / 128 / grad_clip 1.0:** `DDPM/configs/cifar10_saliency_unlearn.yml`. `cifar10_forget.yml` differs only in `n_iters` 20000, `ema` True and `log_freq`.
- **α = 1e-3:** the SalUn README command (`--alpha 1e-3 --method rl`). `train.py` defaults to 1.0.
- **Mask:** generated with `--cond_scale` 2.0 (`train.py` default).

### Hyper-parameter grids (D15)

The main-row values of α, λ and μ come from pre-registered proxy grids. Each grid job is kind `grid`, runs at seed 0, ring R2, with `proxy: true` and tag `ddpm_grid`:

- R: α ∈ {1e-4 … 1}
- B: λ ∈ {0.1 … 30}
- P: μ = μ_cal × {0.1 … 10}

μ_cal is read at job start from the upstream `ddpm.<method>.calib.s0/<hash>/mu_calibration.json`. That file comes from `--stage calibrate`: one step of the R objective with α 1e-3, then 10 retain batches.

`--eval_profile proxy` computes FID on 100/class (900 samples) against the same reference and TF evaluator, keeps UA/RA at 500/class and eval seed 1234, and marks the result `proxy: true`.

`python exp/select_grid.py --cluster athena` applies the D15 rule and writes `exp/selected_hparams.yaml` and `paper/figdata/ddpm_grids.csv`. Until that file exists, `exp/registry.py` gates the main rows `ddpm.<method>.<R|P|B>.s*` and launch skips them.

Once selected:

- The main rows carry the frozen value, so it's in their config hash.
- Seeds 1–2 train fresh.
- Seed 0 gets `reuse_ckpt_from: {job_id: <selected grid job>}`, plus a dependency, so the grid hash is in its config. It copies that run's ckpt and `train.json` (after checking steps, grad_mode, draw_retain and the value), then runs only the full eval.

**semu** (SEMU-remain) is wired: `--method semu`, see `SEMU.md` (design, recipe, reproduction target).
Its plan block is in `PLAN_SNIPPET_semu.yaml` (lr 1e-3, batch 64, SVD options) until it is merged into `exp/plan.yaml`.
