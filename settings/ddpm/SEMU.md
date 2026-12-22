# SEMU-remain on the 17 BARRIER modules (`--method semu`)

SEMU is the "strong" DDPM method (DECISIONS D10). Upstream code is vendored at `third_party/semu@27c5745/` (see `VENDOR.md` there). The port lives in `settings/ddpm/semu.py` plus a few hooks in `settings/ddpm/run.py`. Tests: `tests/test_settings_ddpm.py -k semu`.

## What SEMU-remain does upstream (`--mode semu_unlearn_retrain`, no `--subset_size`)

1. **`generate_svd`** (`runners/diffusion.py` L1382). Runs over the whole forget set with `model.eval()`.
   - Loss: `mode="test"` with cond_scale 2.0, `‖ε − ε_θ‖²` summed over pixels and averaged over the batch.
   - Per batch, the grads are clipped to norm 1.0 over every Linear/Conv2d weight (all other params have `requires_grad=False`), then summed into G per layer.
   - Optionally (`--use_projection_grad`), G ← G − (⟨G,W⟩/‖W‖)·W.
   - SVD G = U S Vᵀ. Rank r = `searchsorted(cumsum(S²)/ΣS², γ, side="right")`, with γ = 0.95, or γ_attn = 1.0 for module names containing "attn".
2. **Reparametrisation** (`svd_utils`). Each layer becomes `W' = W0 + U R Vh`.
   - R is square, `min(d_out, d_in)`, initialised to 0, and is the only trainable tensor. Biases and everything else are frozen.
   - After the global clip, `svd_utils.clip_grad` zeroes R's grad outside the top-left r×r block, so only r² entries per layer ever move.
   - `svd_utils.train_phase` puts the whole model in eval mode except the SEMU layers, so there's no dropout anywhere during unlearning.
3. **Loop**, 1000 iterations of Adam:
   - Loss = `L_RL(forget) + α·L_simple(D_r)`. `L_RL` is the SalUn/RL forget loss: MSE to the detached prediction under pseudo-label (c+1) mod 10. `L_simple` is `loss_registry_conditional["simple"]` on a full-D_r batch.
   - Then `clip_grad_norm_(model.parameters(), 1.0)` (only R has grads), `clip_grad`, step.

## The port: our objective, SEMU's parametrisation, restricted to the 17 modules

| aspect | upstream | port |
|---|---|---|
| changed layers | every Linear and Conv2d in the U-Net (paper: 1.8 % params for SEMU-remain) | **only the 17 target modules** (11 patterns, core matcher, D2): attention q/k/v and `cemb.dense.{0,1}`. Done with patch 1 (name filter in `transform_model`). |
| 1×1 conv q/k/v | 4-D branch: per-input-channel SVD of a `C_out×1` slice (rank 1 each) | treated as Linear `[C_out, C_in]` (patch 2, survey pitfall 1). Same formula as `CustomLinear`. |
| gradient for the SVD | as upstream | unchanged. The clipping norm still spans every Linear/Conv2d weight of the model. Computed on a deepcopy under a forked RNG seeded with `--seed`, then cached as `RUN/semu_svd_seed<s>_g…_ga…_p….pt`. |
| layer swap | `CustomLinear`/`CustomConv2d` modules, model pickled with `torch.save(model)` | `torch.nn.utils.parametrize` on the original modules (`SemuDelta`), see the next section. The checkpoint is a plain `Conditional_Model` state_dict with the effective weights folded in, so eval is unchanged. |
| grad mask | `svd_utils.clip_grad` (reads `n_imp_comps` via `eval`) | the same r×r block mask, applied through run.py's `grad_mask` hook after clipping (as for the SalUn mask) |
| mode | `train_phase` (all eval, SEMU layers train) | same, through `unlearn_steps(train_modules=…)`, for every variant |
| retain term R | `α·L_simple` computed **before** the forget forward, on the global RNG | `α·L_simple` on the same batch/noise/t, drawn first in every variant. The forward runs after the forget forward, under `fork_rng` with a per-step seed. These are run.py's paired-RNG invariants. |
| clipping | over `model.parameters()` (only R has grads) | `grad_mode: clean`, i.e. over the trainable set = all R. Identical in effect. |

**The trainable set is identical across R / P / B / none.** It's the 17 R matrices: same names sha, same count, and `requires_grad` is True only for them. B and P replace only the R term. Upstream R is `α·L_simple`; B is `BarrierLoss` (λ); P is `PointwiseKeyLoss` (μ).

### ΔW for the preservers (design choice)

`W' = W0 + U R Vh` is registered with `parametrize.register_parametrization(module, "weight", SemuDelta)` on the same module objects the preservers resolved. This happens after `preserver.setup`, which saw the plain model; since R = 0, W' = W0 bitwise and the activations are identical. As a result, `module.weight` is the effective weight, differentiable in R:

- **P:** `weight_2d(mod) − w0` = U R Vh exactly.
- **B:** the core's `target_layer.weight − params_snapshot[name]` = U R Vh as well. There's one wrinkle: the core maps the weight to its name with `param_to_name[target_weight]`, a dict keyed by the setup-time Parameter. `SemuDelta.forward` tags each effective weight with that name. `install_semu` then wraps the protection's dict in a `dict` subclass whose `__missing__` reads the tag. `InTAct/` isn't modified (`test_core_untouched`).
- **Tested:**
  - B and P are exactly 0 at init and positive after one SEMU step.
  - Their gradients reach R.
  - ΔW = U R Vh holds for every module.
  - Nothing outside the r×r blocks moves.
- **Biases:** they're frozen (as upstream), so the preservers' Δb = 0.
- **Single device only:** multi-GPU DataParallel is refused.

## Hyper-parameters and their sources

| value | source |
|---|---|
| Adam lr **1e-3**, β1 0.9, eps 1e-8, wd 0 | `configs/cifar10_semu_unlearn.yml` (`lr: 0.001 # 0.0001`). Our model config has the same Adam settings. |
| batch **64**, **1000** iters, grad_clip 1.0 | `configs/cifar10_semu_unlearn.yml` |
| α **1e-3**, `--method rl` | README steps 3/4 (`train.py` default α is 1.0; the paper gives no α) |
| γ **0.95**, γ_attn **1.0**, `--use_projection_grad` **on** | README step 2. `train.py` defaults agree on γ, γ_attn, but its projection default is off; we follow the README. The paper says γ ∈ [0.9, 0.95] for DDPM. |
| cond_scale 2.0 (SVD gradient) | `train.py` default |
| `changed_layers_class` linear, conv2d | `train.py` default (used for the gradient pass only) |
| ema off | config (`ema: False`). The EMA branch would crash anyway (undefined `states`). |

The plan block goes in `PLAN_SNIPPET_semu.yaml`: lr 1e-3, batch 64 and the SVD options. Steps 1000 and α 1e-3 already come from the ddpm defaults. B λ and P μ come from the D15 grids like every other method.

**Discrepancies found:**

1. README step 4 uses `--config cifar10_semu_unlearn_retrain.yml`, which doesn't exist, and `--mode saliency_unlearn`. The correct call is `cifar10_semu_unlearn.yml --mode semu_unlearn_retrain`.
2. `train.py` defaults `use_projection_grad` to off, but the README turns it on.
3. The rank rule excludes the component that crosses γ: a rank-1 gradient with γ = 0.95 gives r = 0, so that layer doesn't train. The port keeps this. In the tiny test model, `cemb.dense.0` gets r = 1 and `cemb.dense.1` gets r = 0. Under classifier-free guidance the class-MLP gradient has rank ≤ 2 (class-0 and null embedding), so expect the same on the real model. Check `train.json` → `semu.ranks`.
4. γ_attn = 1.0 is compared against a float cumsum, so r can land slightly below full rank (e.g. 126/128).
5. The "projection" divides by ‖W‖, not ‖W‖².
6. Upstream evaluates TA without the 224 resize (survey); ignore SEMU's TA.

## Reproduction target (R1, ±20 % rule)

SEMU Table 6 (App. F.1, DDPM CIFAR-10, class-wise, airplane assumed):

- **SEMU-remain:** UA 100.00 / FID 14.51
- **SEMU-subset:** UA 99.40 / FID 13.93
- SEMU without D_r: UA 95.60 / FID 16.93

Ignore TA, which is ≈ 14 % for every row because of the resize bug.

Our check is `ddpm.semu.R.*` (α 1e-3) against SEMU-remain: UA ≥ 80 and FID in [11.6, 17.4] under our 45k-sample TF-evaluator protocol (D1).

The port changes fewer layers than upstream: 17 attention/class-MLP modules instead of every Linear/Conv2d, which upstream reports as 1.8 % of params. A FID gap in either direction is therefore attributable to that restriction. If the gate fails, the next step is an unrestricted run (`--targets Linear Conv2d`). That needs the per-channel 3×3-conv path, which the port refuses today. The fallback per D10 is SFR-on.
