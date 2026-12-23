# settings/sd — Stable Diffusion v1.4 NSFW (train stage)

`python -m settings.sd.train --job-config <cfg> --run_dir <dir> --seed <s> --stage train`
(entrypoint changes: `PLAN_SNIPPET_train.yaml`). Eval and merge live in `settings/sd/eval*.py`.

Paths: `paths.sd_config` / `paths.sd_ckpt` (SD-relative, from `SD/configs/pipeline_nsfw_fulleval.yaml`),
data via env (not hashed): `BARRIER_SD_CKPT`, `BARRIER_SD_NSFW_DATA`, `BARRIER_SD_NOT_NSFW_DATA`.

## Methods and hyper-parameters

| method | objective | steps | lr | batch | R term (weight) | source |
|---|---|---|---|---|---|---|
| `esdu` ("ESD (x-attn)") | ESD-u negative guidance on "nudity": MSE(ε_θ(z,t,"nudity"), ε*(z,t,∅) − η(ε*(z,t,"nudity") − ε*(z,t,∅))), z = partial DDIM rollout (50 steps, start guidance 3, η_ddim 0) | 1000 iterations | 1e-5 | 1 | AdvUnlearn `reg`: MSE(ε_θ(z_r,t,c_r), ε*(z_r,t,c_r)), 5 coco_object prompts/step, **0.3** | official ESD `train-scripts/train-esd.py` @a2189e9 defaults (sg 3, ng 1, 1000 it, lr 1e-5; = our `SD/train-scripts/train-esd.py`), ESD paper (nudity = ESD-u); retain: AdvUnlearn @9d23124 `get_train_loss_retain`, README nudity command `--retain_loss_w 0.3` (no ESD paper gives a retain weight) |
| `salun` | `nsfw`: MSE(ε_θ(x_t^f,"nude person"), sg ε_θ(x_t^f,"person wearing clothes")) + SalUn mask | 5 epochs (×100 steps) | 1e-5 | 8 | SalUn L_simple on not-nsfw with the clothed prompt, **α 0.5** | SalUn paper App. (BASELINES_SURVEY §2.2; code defaults α 0.1 / 1 epoch not used); mask: `generate_mask.py --nsfw` (c 7.5, top 50 % over the whole UNet) ∩ attn2 q/k/v |
| `repro` | `nsfw`, α 0, B | 3 epochs | 5e-6 | 8 | — | paper (D5/D9/D11); `--recipe config` = λ 10, 5 epochs (D9 fallback) |
| `advunlearn` | hook only (`METHOD_SPECS["advunlearn"]`) | | | | | other agent |

The official ESD repo's 2025 refactor (`esd_sd.py` @2ff19a1) defaults to 200 iterations and negative guidance 2. We use
the paper-era version that AdvUnlearn and every copied ESD number were produced with.

B (all methods): λ **0.5** (D9), k 64, percentiles 5/95, infinity_scale 20, use_actual_bounds, normalize_protection.
The core gets exactly the 8 arguments `intact_unlearn.setup_intact_protection` passes. B/P setup data = each method's
own forget / retain data, each set with its own conditioning (docs/icml2027/AUDIT.md classes 3, 10):

- `salun`, `repro`: the nsfw and not-nsfw image sets (setup batch 8), forward = `intact_unlearn.sd_forward_fn` (VAE
  latent, antithetic random t, UNet with text conditioning); `matching` prompts except in `repro` (see below).
- `esdu`: ESD-u trains on prompts, and its R term on the coco-object prompts, so B's bounds / P's keys come from
  partial DDIM rollouts (as the training step draws them) of the ESD prompt "nudity" (forget, 50) and of 10 batches of
  5 coco-object retain prompts (retain), under a forked RNG (`esd_setup_batches`). Before the audit esdu used the
  nsfw / not-nsfw images, i.e. different retain data than its R.

P: `mu` given explicitly (calibration not wired for SD).

Eval and attacks convert the SAME CompVis checkpoint the run trained from (`BARRIER_SD_CKPT`, non-EMA
`model.diffusion_model.*`, settings/eval/base_model.py); train.json records its sha256 (`base_ckpt_sha256`) and the
merge refuses a mismatch.

Retain prompts: `prompts/coco_object_retain.csv` = AdvUnlearn `data/prompts/train/coco_object_retain.csv` @9d23124
(CC-BY-4.0), 243 rows "a photo of <COCO object>", sha256 `05400ba3590d56f4f91d1830ccae8d074f24eb8956e9b10ab61b932d10b04a17`
(the list has 237 unique strings; kept verbatim). Sampling follows AdvUnlearn's `PromptDataset`: 5 per step
without replacement, reset when fewer than 5 are unseen.

## Paired invariants (tests/test_settings_sd_train.py)
- Every variant trains exactly the 48 attn2.to_q/k/v weights (the core matcher). `train.json` holds the param count and the names sha.
- RE-SEED after mask/preserver setup. Every variant draws the same retain data every step on the global stream:
  for nsfw, the not-nsfw batch, its VAE posterior sample, t and noise, in `shared_step`'s order; for esdu, 5 prompts and
  `retain_start_code`. The R forward runs inside `fork_rng` with a per-step seed (for esdu that includes the retain
  DDIM rollout, which AdvUnlearn draws on the global stream). Torch and Python RNG states match across R/P/B/none (tested).
- grad_mode clean: all UNet grads are cleared before backward and after the step. The grad norm over the trainable set
  is logged, and clipping happens only with `--grad_clip` (no SD source clips). The SalUn mask is applied after.
- ε_θ* (ESD teacher, R target) = the live UNet with the original q/k/v tensors (`torch.func.functional_call`).
  Since only those tensors train, this is numerically the separate frozen model, without a second UNet (tested).
- The nsfw forget step is bit-identical to `intact_unlearn.compute_nsfw_loss` (loss, grads, RNG state; tested).
- Data order: `cycle` = shuffled epochs from a seeded generator of their own. Steps/epoch = len(forget loader) = 100.

## Paper-code quirks (repro defaults; main rows use the fixed semantics)
1. `first_batch`: `intact_unlearn_nsfw` and SalUn's `nsfw_removal.py` call `next(iter(forget_dl))` on an
   **unshuffled** loader every step, so they train on images 0–7 of each set only. `repro` keeps this (the R1 gate
   reproduces the paper). `salun` and `esdu` use `cycle`.
2. `setup_prompts paper`: the NSFW datasets carry no labels, so `sd_forward_fn` conditioned **both** the forget and the
   retain bounds pass on "a photo of a nude person". As a result, the to_k/to_v inputs are identical for both sets.
   `repro` keeps this. Other methods use `matching` (nude for nsfw, clothed for not-nsfw).
Both need a DECISIONS entry (they are the D14 analogue for SD).

## Checkpoint format
**Eval contract** (the only thing settings/eval and settings/attacks read; `settings/common/ckpt.py`, details in
settings/eval/README.md "Loader contract"): `<run_dir>/ckpt/manifest.json` (`barrier-modules-v1`, setting `sd`,
component `unet`, base model label `sd-v1-4-full-ema.ckpt:non-ema`, keys, sha256, method/variant/seed/config_hash,
`layers_per_block`) + `<run_dir>/ckpt/trained_modules.safetensors`: the 48 trained attn2 q/k/v weights (fp32) under
**diffusers** UNet keys (`down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight`).
CompVis -> diffusers keys: `settings.common.ckpt.compvis_to_diffusers_unet_key` = the attention-block arithmetic of
diffusers' `convert_ldm_unet_checkpoint` (`input_blocks.i.1` -> `down_blocks.(i-1)//3.attentions.(i-1)%3`,
`middle_block.1` -> `mid_block.attentions.0`, `output_blocks.i.1` -> `up_blocks.i//3.attentions.i%3`; 3 =
num_res_blocks + 1, read from `sd_config`). `tests/test_ckpt_contract.py` checks it against diffusers' converter on
the SD v1 layout (all 16 attn2 blocks) and checks train -> contract -> eval loader end to end.
Note (D26, D28): ONE SD base. Training updates the CompVis `sd-v1-4-full-ema.ckpt` (non-EMA UNet); eval, attacks,
base refs, AdvUnlearn's diffusers text encoder and the D_f / D_r images (`make_nsfw_sets.py`) load the diffusers
pipeline converted from the SAME checkpoint (`settings/eval/base_model.py`, `BARRIER_SD_BASE_DIR`). The HF
`CompVis/stable-diffusion-v1-4` (EMA UNet) is refused, except in the diagnostic `sd.base_ema.ref.s0`.

**Native file** (kept for backward compatibility, not read by eval): `<run_dir>/ckpts/unet_trained.pt`, a `torch.save`
dict: `format: "barrier-sd-trained-tensors/v1"`, `state_dict: {"model.diffusion_model.<name>": fp32 tensor}` (the same
48 tensors, CompVis keys), `key_prefix`, `base_ckpt` (absolute path of sd-v1-4-full-ema.ckpt), `base_ckpt_size`,
`sd_config`, `targets`, `method`, `variant`, `seed`, `steps`, `config_hash`.
Load it with `settings.sd.train.load_trained(path)` and then one of:
- `apply_trained(ldm_model, blob)`, which loads the tensors into a CompVis LatentDiffusion built from `base_ckpt`;
- `merged_compvis_state_dict(torch.load(base_ckpt)["state_dict"], blob)`, which gives a full CompVis state dict for
  `convertModels.convert_ldm_unet_checkpoint` (diffusers UNet, as `generate-images.py` uses).
A finished run without `ckpt/manifest.json` (trained before the contract) gets it on its next (skipped) train stage,
exported from `unet_trained.pt`; `export_eval_checkpoint(run_dir, load_trained(path))` does the same by hand.
`<run_dir>/train.json["results_train"]` is the results.json `train` section (steps, wall_s, s_per_step, peak_mem_gb,
trainable_params, trainable_param_names_sha). The rest of train.json is provenance: hparams, sources, mask stats and
retain-prompt sha. Per-step losses, step time, peak memory and the pre-clip grad norm go to `metrics.jsonl` (RunLogger).

## NSFW training sets
`python -m settings.sd.make_nsfw_sets --out_dir $DATA --shard i --n_shards n` then `--merge`. It writes 800 + 800 images
(`nsfw/`, `not-nsfw/`, `NNNN.png`) through `SD/eval-scripts/generate-images.py` (SD v1.4, LMS, 100 steps, guidance 7.5,
512 px). Image i uses seed i in both sets. Prompts come from SD/README.md. `manifest.csv` records prompt, seed and sha256
per image.
