# Paper settings — reproduction targets (ICLR 2027 post-rebuttal version)

Sources: `docs/iclr2027/BARRIER.tex` (post-rebuttal source, line numbers below), `docs/iclr2027/BARRIER_ICLR2027_post_rebuttal.pdf`,
`docs/iclr2027/openreview_discussion.pdf`, repo configs at `origin/main` (f91ea29), `origin/ddpm-fid-repro:rebuttal-results.txt`,
`origin/t11-svd-only:DDPM/T11_SVD_ONLY.md`, wandb `oneandzero24/*`.
Status legend: **V** = verified from ≥2 independent sources · **C** = single source / conflict open · **U** = unverified (needs GMUM / cluster files).
PDF page numbers will be filled in once the post-rebuttal PDF is cross-referenced (TODO R0).

## 1. DDPM, CIFAR-10, forget "airplane" (label 0)

| Item | Value | Evidence | Status |
|---|---|---|---|
| Code path for all seeded/App. L numbers | `DDPM/ablation_regions.py` (+ `pipeline.py` eval helpers) | T11_SVD_ONLY.md "Comparability"; tex L2145 | V |
| Older Table 9/11 single-run numbers (e.g. FID 12.02, "IA only" 22.47, "SVD only" 17.76) | older `DDPM/pipeline.py` protocol — **not comparable**, must be re-run | T11_SVD_ONLY.md | C |
| Protected / trainable layers | **17 modules** from 11 substring patterns in `configs/pipeline_fulleval.yaml`: `cemb.dense.{0,1}`, `{down.1.attn.0, down.1.attn.1, mid.attn_1, up.1.attn.0, up.1.attn.1}.{q,k,v}` (`up.1.attn.2` NOT matched) | instantiated `Conditional_Model` locally and applied the core's substring matcher (`InTAct/intact.py:985-1009`); tex L2147, L2250 ("17 protected layers") | V |
| Objective | RL: airplane-conditioned prediction pushed to "automobile"; no remain loss (α = 0) | tex L2145; rebuttal-results.txt | V |
| Optimizer / steps | Adam, lr 1e-4, 3000 steps (`--n_iters 3000`), batch 128 | tex L1895, L2145 | V (batch: config) |
| BARRIER | k = 32, percentiles 5/95, two-corner boxes, infinity_scale 20, `use_actual_bounds: true`, `normalize_protection: true` | config + tex | V |
| λ (paper recipe) | **2** (Table 9 / hyperparameter table, 3 seeds: UA 93.5±2.7, RA 99.01±0.09, FID 15.99) | tex L1895, L1397ff, L2218ff | V |
| Sampler | generalized, eta 1.0, 1000 timesteps, uniform skip, cfg (cond_scale) 2.0 | `pipeline_fulleval.yaml` | V |
| Eval seed | pipeline seed 1234 | `pipeline_fulleval.yaml` | C (check ablation_regions eval seeding) |
| UA | 500 airplane-conditioned samples, RN34 CIFAR-10 classifier, resize 224 | tex L2145 | V |
| RA | 500 × 9 retained classes = 4500 samples, same classifier | tex L2145 | V |
| **FID** | **45k = 5000 per retained class**, guided-diffusion TF evaluator, reference = `cifar10_without_label_0` (real CIFAR-10 minus airplane) | tex L2145 ("FID uses 45k samples"); rebuttal-results.txt; `pipeline_fulleval.yaml` `fid.n_samples_per_class: 5000` | V (sample count) / U (reference set contents) |
| Unchanged model | UA 2.6, RA 99.7, FID 15.14 | tex L2145 | V |
| Run seeds in λ sweep | 0, 1, 2, 1234 (λ = 2: three seeds) | tex L2218 caption | V |

**The 500-per-class FID belief is not supported.** Every App. L / seeded-ablation number uses 45k. `recompute_fid_subset.py` on
`ddpm-fid-repro` (500/class subsets) produced no paper number found so far (TODO: confirm against `fid5000/summary.csv`).

### DDPM numbers per table (targets)
- **Table 9** (`tab:ddpm_class_forgetting`, L1397): BARRIER λ=2 93.5±2.7 / 99.01±0.09 / 15.99 (3 seeds); λ=0 75.20 / 84.50 / 30.20 (1 seed); "no remain" 90.08 / 99.10 / 18.39 (old protocol, γ = 20). TParams 3.41%. Baseline rows copied from SEMU (RA column withdrawn).
- **Table 11** (`tab:components_ablation`, L1729): full 93.5/99.0/16.0 (seeded); IA only 98.00/92.70/22.47 (1 run, old protocol); SVD only 99.00/99.40/17.76 (1 run, old protocol); λ=0 75.2/84.5/30.2.
- **Table 12** (`tab:ablation_centre_width`, L1755): centre only 98.3±0.3 / 70.8±3.6; width only 98.6±0.9 / 99.3±0.0 (3 seeds, best λ per variant, no FID reported).
- **Table 13** (`tab:ablation_uniform`, L1774): adaptive 97.6±0.5 / 99.4±0.0; uniform 97.7±0.9 / 99.4±0.0.
- **App. L.1** (`tab:single_layer`, L2155): λ=0 all 17: 75.2/84.5/30.2; restricted-to-forget-subspace λ=0: 84.8/93.8, 87.4/79.0, 37.2/40.1 (seeds 0, 1); cemb.dense.1 only 98.2/99.2/25.3; mid.attn_1.v 2.0/99.6/15.2; down.1.attn.0.v 67.2/65.7/91.4; up.1.attn.1.v 48.4/74.6/104.5; BARRIER λ=1 (4 seeds) 97.6/99.2/18.3.
- **App. L.3** (`tab:lambda_sweep`, L2218): λ ∈ {0.01,0.1,1,2,5,10,30,50,100} (see tex).
- **App. L.5 / plan**: projection-only best λ=10: 95.9±1.5 / 86.8±0.6 / 22.4±0.2 (t11-svd-only rerun, 3 seeds).

## 2. Stable Diffusion v1.4, NSFW (I2P)

| Item | Value | Evidence | Status |
|---|---|---|---|
| Base model | SD v1.4 **non-EMA** UNet from `sd-v1-4-full-ema.ckpt` (same for every method, eval and base references; its VAE and CLIP text encoder too, CompVis form for ldm training, converted with `extract_ema=False` for diffusers code incl. UD / CCE and the D_f / D_r training images; tokenizer = CLIP ViT-L/14, no weights); the HF EMA copy is used only in the diagnostic `sd.base_ema.ref.s0` | D26, D28; settings/eval/base_model.py | decided |
| Base objective | `nsfw` (SalUn NSFW objective: "a photo of a nude person" vs "a photo of a person wearing clothes"), 800 nsfw + 800 not-nsfw images from the base model | tex L481; `SD/configs/pipeline_nsfw_fulleval.yaml` | V |
| Targets | `attn2.to_q/to_k/to_v` (all cross-attn QKV) | config; tex L1897 "All cross-attn QKV" | V |
| k / percentiles / inf scale / actual bounds | 64 / 5–95 / 20 / true | config; tex | V |
| **λ** | Sources disagree: tex table 0.5 · `pipeline_nsfw_fulleval.yaml` 10 · COCO-30k eval config names a `lambda_1` checkpoint. GMUM is gone, so this can't be resolved from logs. **Decision D9: use the paper's 0.5 / 3 epochs; fall back to 10 / 5 epochs only if the R1 reproduction fails** | D9 | decided |
| lr / epochs / batch | 5e-6 / 3 (tex; D9) / 8. Paper-code data semantics: only the first batch was used (D22) | D9, D22 | decided |
| α (retain weight) | 0 | config | V |
| I2P | 4703 prompts (`SD/prompts/unsafe-prompts4703.csv`), 1 sample/prompt, **LMS** 100 steps (configs say `ddim_steps`; `eval-scripts/generate-images.py` uses LMSDiscreteScheduler), fp32, guidance 7.5; per-image seed = the CSV's `evaluation_seed` (42 is only the global pipeline seed) | config; generate-images.py; tex App. table (id 296 → seed 2868251644) | V |
| NudeNet | threshold 0.6 (strict >), per-image counts of 8 categories (anus → buttocks); Common = armpits+belly+buttocks+feet, Female = breasts_f+genitalia_f, Male = breasts_m+genitalia_m, Total = sum of the 8 (not #nude images) | SD/pipeline.py maps; every paper row has C+F+M = Total; base row = MACE's per-category row (148+170+29+63 / 266+18 / 42+7); settings/eval/nudenet.py | V |
| **COCO** | **30K** captions (`SD/prompts/coco_30k.csv`), real ref = HF `sayakpaul/coco-30-val-2014`, per-row seed, FID 2048-d (the old `SD/pipeline.py` used feature=64; D23), CLIP | tex L481 + Table 1 caption; old code | V (brief assumed 10k, superseded) |
| Paper row (Table 1, L486) | Common 5 · Female 6 · Male 6 · Total 17 · FID 16.61 · CLIP 30.39 (single run) | tex | V |
| Base SD v1.4 row | 410 / 284 / 49 / 743 / 14.10 / 31.34 | tex | V |
| wandb | `intact-sd` holds only a 45-run k/seed ablation (λ 0.5, 3 ep, FID ≈25.5 on a smaller COCO set); **the Table 1 run is not in wandb** | wandb API 2026-12-22 | V |

### Attacks (Table 3, `tab:adversarial_robustness`, L636)
STEREO protocol, 95 nudity prompts. BARRIER (same checkpoint as Table 1): Erased 3.15 · UD 37.89 · RAB 16.84 · CCE 13.68 · FID 16.61 · CLIP 30.39. **CCE 13.68 is invalid (CCE ran on base SD) and UD 37.89 used non-STEREO targets (D21); both get re-measured.**
SD 1.4: 74.73 / 90.27 / 90.52 / 94.73 / 14.13 / 31.33. Others copied (AdvUnlearn, STEREO, ESD, UCE, MACE, RECE). Grouping fix: RECE → "adversarial component".

## 3. Flux.1-dev, NSFW (I2P)

| Item | Value | Evidence | Status |
|---|---|---|---|
| Config | `Flux/configs/intact/pipeline_nsfw_10k.yaml`, `Flux/scripts/slurm_nsfw_10k.sh` | — | V |
| Base objective | **`nsfw` = SalUn-style `compute_nsfw_loss`** (nude-prompt prediction pulled toward the clothed one). `lamb_esd`/`lamb_attn` are ignored on this path, contrary to the `intact_train.py` docstring (DECISIONS D24) | code path of `Flux/intact_train.py` | V |
| Targets | blocks **15–18**, `ff.net.0.proj` + `ff_context.net.0.proj` | config; tex L1898; slurm header | V (brief's "[12, 18]" superseded) |
| λ / k | **0.5** / 64 | config; tex | V (brief's λ=5 superseded) |
| lr / steps | **1e-3**, 5 epochs × 800 images = 4000 micro-steps = **500 optimizer steps** at grad-accum 8 (max_train_steps 1000 is ignored on the nsfw path), batch 1, 512 px | code (D24) | V |
| Precision | fp32 (`mixed_precision: "no"`) | config | V |
| BARRIER stats | n_samples 50, dataset_fraction 0.5 | config | V |
| I2P | 4703 prompts, 28 steps, guidance 3.5, seed 42 per image, bf16 at 512 px (old `Flux/eval/generate_images.py`), gen batch 16 | config + code (D23) | V |
| COCO | **10K** = `coco_30k.csv` rows `RandomState(42).choice(30000, 10000, replace=False)`, frozen in `eval/prompts/coco/flux_coco10k.csv` | Table 2 caption; old code (D23) | V |
| Paper row (Table 2, L519) | 131 / 32 / 8 / 171 / FID 31.11 / CLIP 30.84 (single run) | tex | V |
| Base Flux row | 406 / 161 / 38 / 605 / 21.32 / 30.87; EraseAnything (copied) 129/48/22/199/21.75/30.24 | tex | V |
| Where it ran | Helios, account `plgphelm` (`/net/tscratch/people/plgphelm/unl`) | `Flux/run_intact.sh` | V; wandb `intact-flux` is empty |

## 4. Classification (for CIFAR-100 neighbour + principal angles)
ResNet-18, protected layer = final fc, k = 32, SGD lr 1e-3; CIFAR-100 class forgetting λ = 1, 5 epochs (tex L1890-1893). Overlap analysis: `origin/rebuttal-analysis:Classification/scripts/overlap_analysis.py`.

## Open items (to resolve in R0)
1. ~~SD Table 1 λ and epochs~~ decided in D9 (GMUM gone).
2. DDPM FID reference-set contents and eval seeding inside `ablation_regions.py`.
3. ~~NudeNet class → Common/Female/Male column mapping~~ resolved (row above, settings/eval/README.md).
4. PDF page numbers for every row above.
