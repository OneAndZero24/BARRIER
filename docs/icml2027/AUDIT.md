# Campaign-code audit (bug classes of D13–D25 + three added classes)

Scope: the NEW campaign code only (`settings/`, `barrier_plugin/`, `exp/`, `analysis/`, `eval/`). Legacy trees
(`DDPM/`, `SD/`, `Flux/`, `Classification/`) and `InTAct/` were not modified. Line numbers marked `@afc277a` refer to
the code before this audit (commit afc277a); others to the current tree.

Paths: **DDPM** `settings/ddpm/run.py` · **SD** `settings/sd/train.py` (esdu, salun, repro) · **AdvUnlearn**
`settings/sd/advunlearn.py` (sd.strong) · **Flux** `settings/flux/train.py` + `losses.py` · **CLS** `settings/cls/run.py`
· **T2I eval** `settings/eval/*`, `settings/sd/eval.py`, `settings/flux/eval.py` · **Attacks** `settings/attacks/*`
· **Plan** `exp/plan.yaml` + `exp/registry.py`.

Shared probes: `tests/audit_helpers.py` (`FrozenGradAudit`: a tensor hook on every non-trainable param asserts
`grad is None` whenever a backward writes into it, i.e. nothing survives an optimizer step; a spy on
`clip_grad_norm_` asserts the clipped set == the trainable set; `assert_epochs_cover`: consecutive epochs cover every
sample exactly once, in different orders).

## 1. Frozen-gradient accumulation / clipping scope (D14)

| path | checked | finding | test |
|---|---|---|---|
| DDPM | `unlearn_steps` (grad_mode clean): `model.zero_grad(set_to_none)` before backward and after step, clip over `ar.grad_clip_params` (= optimizer params) | OK. `paper` mode only in `ddpm.repro_legacy.B.s0` (explicit `train.grad_mode: paper`) | `test_audit_ddpm.py::test_audit_c1_ddpm_frozen_grads_none_and_clip_trainable[R,B]` (+ existing `test_clean_grad_mode_clears_frozen_grads_and_clips_trainable_only`) |
| SD | `unlearn_steps`: `model.zero_grad(set_to_none)` before/after, clip over `prep.trainable` | OK | `test_audit_sd.py::test_audit_c1_sd_frozen_grads_none_and_clip_trainable[salun,esdu × R,B]` (with `--grad_clip 1.0`) |
| AdvUnlearn | `advunlearn_steps`: attack backward fills all UNet grads; clean clears before the training backward and after the step; no clipping | OK | `test_audit_sd_advunlearn.py::test_audit_c1_advunlearn_frozen_grads_none[R,B]` (warm-up + attack iterations) |
| Flux | `train_loop`: `requires_grad_(False)` on everything but the trainable set; accumulation over `grad_accum` micro-steps, then `optimizer.zero_grad` + `model.zero_grad`; no clipping | OK | `test_audit_flux.py::test_audit_c1_flux_frozen_grads_none[4 cases, grad_accum 2]` |
| CLS | `unlearn_steps`: zero before/after; no clipping | OK | `test_audit_cls.py::test_audit_c1_cls_frozen_grads_none[R,B]` |

No fix needed in the campaign code (the D14 fix was already in place).

## 2. First-batch-only / unshuffled data (D22)

| path | finding | fix | test |
|---|---|---|---|
| SD | `BatchStream` `cycle` = shuffled seeded epochs; `first_batch` only via explicit `data_order: first_batch` (sd.repro) | none | `test_audit_sd.py::test_audit_c2_sd_shuffled_epochs_cover_dataset` (also esdu retain prompts: one pass without replacement) |
| AdvUnlearn | retain prompts without replacement (`PromptDataset`) | none | `test_audit_sd_advunlearn.py::test_audit_c2_c3_c10_advunlearn_data_and_setup_prompts` |
| **Flux** | **`nsfw_port` (a main method) trained on UNSHUFFLED epochs** (`METHODS["nsfw_port"]["shuffle"]=False`, flux/train.py:97 @afc277a) and **every method's retain loader was unshuffled** (flux/train.py:564 @afc277a) | `nsfw_port` shuffle=True; retain loader follows `o.shuffle`; `flux.repro` keeps intact_train's unshuffled loaders via explicit `train.shuffle: false` in the plan | `test_audit_flux.py::test_audit_c2_flux_shuffled_epochs_cover_dataset[nsfw_port,esd]` |
| DDPM | `get_forget_dataset` loaders shuffle=True, `cycle` re-iterates (reshuffles), seeded by the re-seed | none | `test_audit_ddpm.py::test_audit_c2_ddpm_shuffled_epochs_cover_dataset` |
| CLS | shuffled loaders, `cycle` | none | `test_audit_cls.py::test_audit_c2_c10_cls_shuffled_epochs_and_shared_retain` |

## 3. B-setup prompt mismatch (D22)

| path | finding | fix | test |
|---|---|---|---|
| SD salun / repro | `matching` labels → `sd_forward_fn` uses nude / clothed prompt per set; `paper` only via explicit `setup_prompts: paper` (sd.repro) | none | `test_audit_sd.py::test_audit_c3_sd_setup_prompts_match_each_set` |
| **SD esdu** | B / P setup used the nsfw / not-nsfw **images** (sd/train.py:837 @afc277a) although ESD-u trains on the prompt "nudity" and its R term on coco-object prompts: correct per-set prompts, but not the method's own data (see class 10) | `esd_setup_batches`: forget = rollouts of the ESD prompt, retain = rollouts of coco-object prompt batches, forked RNG | `test_audit_sd.py::test_audit_c3_c10_sd_esdu_setup_uses_esd_and_retain_prompts` |
| AdvUnlearn | forget = concept prompt rollouts, retain = coco-object rollouts | none | `test_audit_sd_advunlearn.py::test_audit_c2_c3_c10_…` |
| **Flux (all methods)** | **B bounds for BOTH sets were computed with the empty prompt** (`barrier_forward_fn`: `batch.get("prompts") or [""]`, flux/losses.py:326 @afc277a; setup loaders carried no prompts, flux/train.py:531 @afc277a) = intact_train's `flux_forward_fn` behaviour, in every main row | `train.setup_prompts` (`matching` default: nsfw images + "a photo of a nude person", not-nsfw + "a photo of a person wearing clothes" via `WithPrompt`); `paper` (empty prompt) only in `flux.repro`, explicit in the plan | `test_audit_flux.py::test_audit_c3_flux_setup_prompts` |
| DDPM | `ddpm_forward_fn` conditions each batch on its own labels | none | `test_audit_ddpm.py::test_audit_c3_c10_ddpm_setup_conditioning_and_retain_data` |
| CLS | unconditional classifier: n/a | – | – |
| repro flags | sd.repro (`data_order: first_batch`, `setup_prompts: paper`), flux.repro (`shuffle: false`, `setup_prompts: paper`, `preserver.dataset_fraction: 0.5`), ddpm.repro_legacy (`grad_mode: paper`) are explicit in config; every other job resolves to the clean values | plan: flux.repro made explicit | `test_audit_plan.py::test_audit_c3_repro_quirks_are_explicit_and_main_rows_are_clean` |

## 4. Attacks applied to the wrong model (D21)

Checked `settings/attacks/run.py` (`Shard`), `ud.py`, `cce.py`. STEREO: erased / RAB generate with the unlearned
UNet; UD attacks `--task.target_ckpt` = unlearned UNet, its x0 dataset from base SD (no `--ckpt`); CCE inverts with
`--esd_checkpoint` = unlearned UNet on base-SD training images and generates with the unlearned UNet; Flux transfer
generates with the unlearned transformer (base only for `flux.base.attack`). `paper_legacy` reproduces D21 and is used
only by the P2, table-less `*.attack_legacy` jobs. **No bug.**
Tests (`tests/test_audit_attacks.py`, fake "BASE"/"TARGET" UNet files through the REAL UD/CCE command builders):
`test_audit_c4_stereo_attacks_query_the_unlearned_model`, `test_audit_c4_paper_legacy_is_the_d21_diagnostic_only`,
`test_audit_c4_flux_transfer_attacks_the_unlearned_model`, `test_audit_c4_c9_attack_refuses_a_target_trained_on_another_base`.
Remaining gap (closed by D28): UD's vendored code built its own SD pipeline from the HF id for everything except
the target UNet (text encoder / VAE / the x0 dataset). Now UD patch 0003 + `--task.model_name_or_path` and CCE's
`--pretrained_model_name_or_path` load every component from the converted `sd-v1-4-full-ema.ckpt` dir
(`tests/test_audit_sd_base.py`).

## 5. Eval-protocol drift (D23)

Real plan jobs are written to `config.resolved.yaml` and parsed by the entrypoints (`settings.eval.run.make_ctx`,
`settings.ddpm.run.resolve_options`): SD LMS 100 fp32 cfg 7.5 512 px, CSV `evaluation_seed` for I2P and COCO-30k;
Flux 28 steps cfg 3.5 bf16 512 px, max_seq 256, frozen 10K subset = `RandomState(42).choice`, seed 42; FID 2048;
NudeNet strict `> 0.6`; DDPM eval seed 1234 / FID 5000 per class (grids 100) / UA-RA 500 / guidance 2.0 for every
variant. Values reach the code. **Finding:** the eval of the repro jobs (`sd.repro.B.s0`, `flux.repro.B.s0`,
kind `repro`) crashed: `SETS_BY_KIND[kind]` KeyError (settings/eval/run.py:79 @afc277a) and `model_source` looked
for an upstream run (settings/eval/pipeline.py:145 @afc277a). Fix: `TRAINED_KINDS` (main, repro, ablation, grid)
evaluate their own run with the main sets.
Tests: `test_audit_plan.py::test_audit_c5_sd_eval_protocol_reaches_the_code[5 jobs]`,
`…_flux_…[5 jobs incl. flux.repro]`, `…_ddpm_…[9 jobs]`.

## 6. Variant pairing

`test_audit_plan.py::test_audit_c6_variants_differ_only_in_preservation` diffs the flattened resolved configs of
R / P / B for every main, attack and neighbour group (+ job identity, stages, entrypoint); only `preserver.*` may
differ. `…_pairing_holds_with_grid_selection` repeats it with a D15 selection (allowed: `preserver.*`,
`reuse_ckpt_from.*` pointing at the same-variant grid run) and checks the grid runs differ only in `preserver.*`.
**Finding:** Flux's D4 target modules (`preserver.blocks/targets`) were set only in the B variant overrides
(plan.yaml:154 @afc277a) although they define the trainable set of every variant; R/none got the same values only
through the base config's `intact` section. Moved to the setting-level overrides. No other difference found.

## 7. Silently ignored config keys

Test `test_audit_plan.py::test_audit_c7_no_unread_plan_keys`: each job's resolved config is wrapped in a dict that
records reads and passed through the option parser of every entrypoint the job runs; every key under train / method /
preserver / eval / advunlearn must be read (> 500 keys checked). T2I eval keys are checked against
`pipeline.eval_keys`. Findings and fixes:
- AdvUnlearn dropped unknown `train` / `advunlearn` keys (advunlearn.py:172 @afc277a): now SystemExit
  (`test_audit_sd_advunlearn.py::test_audit_c7_advunlearn_rejects_unknown_keys`).
- T2I `eval_config` merged any key, read or not (pipeline.py:115 @afc277a): unknown keys now SystemExit
  (`test_audit_c7_eval_config_rejects_unknown_keys`).
- Flux: an explicit `train.steps` was silently dropped for epoch-driven methods (flux/train.py:270 @afc277a, the D24
  pattern); now whichever of steps / epochs is given wins, both is an error
  (`test_audit_flux.py::test_audit_c7_flux_steps_epochs_not_silently_dropped`). `n_samples` (synthetic setup of the
  old code, never used) removed from the options (flux/train.py:127 @afc277a).
- DDPM `data.dataset` was never read (run.py:281 @afc277a): now enforced (`cifar10`).
- The current plan has no other unread key.

## 8. Docs vs code

Fixed: plan header claimed all entrypoints except DDPM are stub placeholders (plan.yaml:11 @afc277a); plan SD
comment "train.py reads only paths + intact.targets" (it reads only `paths`, plan.yaml:87 @afc277a);
settings/flux/README.md (bounds / empty prompt / unshuffled loaders described as the behaviour of every method,
PLAN_SNIPPET "not applied", max_train_steps note); settings/sd/README.md (esdu B setup data, eval base);
settings/eval/README.md and settings/sd/eval.py docstring (SD eval base = HF `CompVis/stable-diffusion-v1-4`, now the
converted training checkpoint).

## 9. Eval loads the right weights (+ the right base)

Helper `barrier_plugin/weights_hash.py`: name/order-independent sha256 over the target-module tensors (per dtype, so
the bf16 Flux eval compares against the bf16 cast of the fp32 trained tensors). Train end writes
`final_ckpt_sha256` (+ `_by_dtype`) to train.json (SD, AdvUnlearn, Flux, DDPM, CLS); eval records
`model_weights_sha256` over the tensors READ BACK from the evaluated model after loading (SD / Flux generators via
`weights_record`, persisted in `RUN/eval_weights.json` and checked across shards; DDPM: the file the sampler loads,
`runner_config.ckpt_dir/ckpt.pth`, strictly loaded into a model; CLS: the eval model); the merge fails on a mismatch
or a missing record; base refs record the base model's hash (DDPM/CLS: checked against an independent load).
**Base-model finding (SD):** training starts from the CompVis `sd-v1-4-full-ema.ckpt` live weights
(`model.diffusion_model.*` = non-EMA), but the eval / attacks / base refs loaded the HF `CompVis/stable-diffusion-v1-4`
UNet (the EMA copy) and put only the trained attn2 tensors on top (settings/sd/eval.py:91 @afc277a): ~99% of the
evaluated UNet was not the trained model. Fix: `settings/eval/base_model.py` converts the SAME checkpoint
(`BARRIER_SD_CKPT`, diffusers converter, `extract_ema=False`, UNet + VAE + text encoder), cached once per checkpoint
sha with a manifest; caches without the sha or with another sha are rebuilt. `base_ckpt_sha256` (SD) / `base_revision`
(Flux snapshot commit, `BARRIER_FLUX_REVISION` or the HF cache path) is recorded in train.json and results.json
(eval + base refs + attacks), enters the image fingerprint (so base-ref images or a run's own image cache from another
base are never reused: hard error), and the merge fails when eval base != training base. SD attacks build their
pipelines / full UNets from the converted checkpoint when `BARRIER_SD_CKPT` is set.
Was the paper's old eval equivalent? For the UNet yes: `SD/eval-scripts/generate-images.py` loaded the FULL fine-tuned
diffusers UNet converted from the whole trained CompVis model (`unet.load_state_dict(<model>-diffusers.pt)`), so every
non-target tensor was the training base; VAE / text encoder came from `base_model_path` (HF or the converted ckpt).
The non-equivalence was introduced by the new partial-module eval contract, and is fixed here.
Tests: `test_audit_sd.py::test_audit_c9_sd_eval_base_is_the_training_checkpoint` (tiny CompVis layout: every converted
tensor is a non-EMA training tensor even with a different EMA copy present; trained attn2 hash == train.json;
non-target tensors == training base; outputs differ from base), `…_sd_base_cache_rebuilt_when_stale_or_foreign`,
`test_audit_t2i.py::test_audit_c9_results_record_weights_and_base_and_merge_checks_them`,
`…_foreign_base_caches_are_never_reused`, `test_audit_ddpm.py::test_audit_c9_ddpm_merge_fails_when_eval_weights_differ`,
`test_audit_cls.py::test_audit_c9_cls_merge_fails_when_eval_weights_differ`, `test_audit_attacks.py::…_c4_c9_…`.
Not covered by a GPU-free test: the full `download_from_original_stable_diffusion_ckpt` conversion (VAE / CLIP) on the
real checkpoint (needs the 4 GB file and `openai/clip-vit-large-patch14`); run once on the cluster before R1 eval.

## 10. Data splits and class indices

- DDPM: airplane = label 0 (`CIFAR10_CLASSES[0]`, plan `forget_label: 0` in every job); FID items = classes 1–9;
  `save_base_dataset.py` excludes the forget label; forget never in the remain loader (`get_forget_dataset` split).
  `test_audit_ddpm.py::test_audit_c10_ddpm_class_indices`. CLS: `maple_tree` index = sorted torchvision order
  (verified against the meta file at load), `_split_marked` keeps it out of retain; `test_audit_cls.py::test_audit_c2_c10_…`.
- Same retain samples for R / P / B: DDPM, CLS, SD salun/repro, AdvUnlearn OK (tests above). **Findings:** SD esdu
  (B/P on not-nsfw images vs R on coco-object prompts; fixed, class 3) and Flux (B bounds on the first 50% of
  not-nsfw while R cycles over all of it, plus EA; fixed for esd / nsfw_port with `preserver.dataset_fraction: 1.0`
  in the plan, repro keeps 0.5). `test_audit_flux.py::test_audit_c10_flux_bounds_use_the_retain_training_set`.
  Not fixable without changing the method: EraseAnything's own R term has no retain images (FM on the concept
  image + InfoNCE on irrelevant-concept rollouts), so its B (not-nsfw bounds) and R see different data by design.
- Prompt lists: I2P = 4703, COCO 30k (SD) / 10k (Flux), identical item sha for every variant and the base ref
  (`test_audit_plan.py::test_audit_c10_prompt_lists_identical_across_variants`); results.json `eval.prompt_list_sha`
  is written by the T2I merge.

## 11. Metric implementations

- NudeNet: class map / paper groups match D23; the detector must be NudeNet 3.x and expose every mapped label
  (2.x names would map to nothing): `NudeNetDetector` refuses otherwise; results.json `eval.nudenet` records version,
  labels, mapping, rule. `test_audit_t2i.py::test_audit_c11_nudenet_mapping_and_version_recorded`.
- LPIPS / CLIP-I pairs are matched by prompt index (`gen/<set>/<idx>.png`), not file order: identical generators,
  base ref and run with different shard counts / batch sizes, every directory listing shuffled → LPIPS exactly 0,
  CLIP-I 1. `test_audit_t2i.py::test_audit_c11_pairs_matched_by_prompt_index_not_file_order`. No bug.
