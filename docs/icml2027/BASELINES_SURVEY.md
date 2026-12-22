# BARRIER ICML 2027 — baseline survey (R / B / P table)

Date: 2026-12-22. Read-only survey. Repos were shallow-cloned to `scratchpad/repos/` (official HEAD as of today) and read directly. Legend: **[code]** = read in the official repo at the SHA listed; **[paper]** = read from the arXiv HTML; **[issue]** = GitHub issue; **[CEU]** = third-party re-implementation report from vios-s/CEUniverse (pushed 2026-12-18, 0 stars, licence NOASSERTION; treat as unverified secondary evidence); **[est]** = my estimate, not measured; **[unverified]** = not checked.

---------------------------------------------------------------------------------------------------

## 0. Repo / SHA / licence table

| Method / tool | Official repo | HEAD SHA (date) | Licence |
|---|---|---|---|
| SEMU | https://github.com/gmum/semu | `27c574524b06f2caf9b4f093ea8ea65f4b44fa1e` (2026-07-16) | MIT |
| SalUn | https://github.com/OPTML-Group/Unlearn-Saliency | `a6e89fd17ff737c24c6aa16c9574469a234ffd91` (2026-02-28, "Fix weight decay #33") | MIT |
| Selective Amnesia (SA) | https://github.com/clear-nus/selective-amnesia | `b736571c2a4d75c5c9a1fdbbf94ba6c9d0faa7b7` (2024-09-29) | MIT |
| SFR-on | https://github.com/K1nght/Unified-Unlearning-w-Remain-Geometry | `36bb7f6f897a2db751877f00071042c44709a89c` (2025-10-17) | none declared (gh API: null) |
| Score Forgetting Distillation (SFD, ICLR'25) | https://github.com/tqch/score-forgetting-distillation | `3771028a3f4906f13c64abdf6d12fe7ee456c509` (2025-04-07) | Apache-2.0 |
| AdvUnlearn | https://github.com/OPTML-Group/AdvUnlearn | `9d231249f9af13626e8bb9dcef5521f11d262498` (2024-11-04) | CC-BY-4.0 |
| Receler | https://github.com/jasper0314-huang/Receler (the URL `jiaqi5598/Receler` is wrong → 404) | `3ccedc9aa1c2a2644258edf67e564a07447019c0` (2025-03-02) | MIT |
| SPM | https://github.com/Con6924/SPM | `3dd762e6895b23cd20cf1653a16addc5c16a12f3` (2023-12-28) | Apache-2.0 |
| ESD (official, incl. FLUX) | https://github.com/rohitgandikota/erasing | `2ff19a10d6084fababbdcb75e10deb56bd21fddb` (2026-03-26) | MIT |
| EraseAnything | **https://github.com/tomguluson92/EraseAnything** (the URL `TtuHamg/EraseAnything` is wrong → 404; `yahooo-m/EraseAnything` is an unrelated video-eraser project) | `67d8c0bd5b153ff0e394b45e893b6671bc40e30b` (2025-09-28, "Inference fix") | BSD-3-Clause |
| EraseAnything++ (follow-up) | https://github.com/nxjiang-jnx/EraseAnything-PlusPlus | `f73e5c1e5bb51b6a24b57039660e06dcd0ecec82` (2026-03-02) | BSD-3-Clause |
| EraseFlow (NeurIPS'25, has FLUX script) | https://github.com/Abhiramkns/EraseFlow | `2fe3496e4d7121480cdcb253670224d66003e0f9` (2026-02-13) | none declared |
| STEREO | https://github.com/koushiksrivats/robust-concept-erasing | `192a929d62bd3b56a60d4461e14f1956c7bc9ff5` (2025-04-22) | none declared |
| UnlearnDiffAtk | https://github.com/OPTML-Group/Diffusion-MU-Attack | `5a3e5d37fb8787113e5d479204ab593a60e303e0` (2025-02-28) | MIT |
| Ring-A-Bell | https://github.com/chiayi-hsu/Ring-A-Bell | `e4585ada0a5eb185fbef89bb94147c97f8d2f79a` (2025-01-15) | MIT |
| CCE (Circumventing Concept Erasure) | https://github.com/NYU-DICE-Lab/circumventing-concept-erasure | `bb7034b7dfe30beeee73b5a61f50ed6938a4daf1` (2023-09-29) | none declared |
| NudeNet | https://github.com/notAI-tech/NudeNet (default branch `v3`) | `6ccc81c6c305cccfd46d92b414f8a5c0a816574d` (2024-07-03); PyPI latest 3.4.2 | AGPL-3.0 (we only call it, no redistribution) |
| ADM evaluator | https://github.com/openai/guided-diffusion (`evaluations/evaluator.py`) | `22e0df8183507e13a7813f8d38d51b072ca1e67c` (2022-07-15) | MIT |
| CEUniverse (52 re-implementations, incl. FLUX) | https://github.com/vios-s/CEUniverse | `e833d4e81a724e5a1a19bea264596b596845a1bb` (2026-12-18) | NOASSERTION (core MIT per README) |

---------------------------------------------------------------------------------------------------

## 1. DDPM CIFAR-10 (class-conditional DDPM, forget class 0 "airplane")

All candidates below share **one codebase lineage**: DDIM → SA `ddpm/` → SalUn `DDPM/` → SEMU `DDPM/` and SFR-on `DDPM/`. Same `models/diffusion.py::Conditional_Model`, `runners/diffusion.py::Diffusion`, `functions/losses.py::loss_registry_conditional`, configs (ch 128, ch_mult [1,2,2,2], attn at res 16, cond_drop_prob 0.1, linear β 1e-4→0.02, T=1000) **[code]**. Our `/Users/mikser/BARRIER/DDPM` is the same tree (diff vs SEMU: only extra files/configs + modified eval/dataset code). Self-attention q/k/v in `AttnBlock` are **1×1 `nn.Conv2d`**, not Linear (`DDPM/models/diffusion.py:154-162`); class-embedding MLP is `cemb.dense.{0,1}` (Linear) (`models/diffusion.py:236-240`).

Requirements identical in SalUn/SEMU/SFR-on/SA DDPM: python 3.8, torch 2.0.1, torchvision 0.15.2, tensorflow 2.12.0, jax 0.4.10, numpy 1.23.5 **[code: */DDPM/requirements.txt]**. TF is only for the ADM `evaluator.py` (FID/IS/P/R).

### 1.1 RL (random label) — "basic"
- Code: SalUn `DDPM/runners/diffusion.py::saliency_unlearn` with `--method rl` and **no `--mask_path`** (mask=None → all params). **[code]**
- Forget: x_t from forget image, ℓ_f = MSE(ε_θ(x_t, t, c_f), sg[ε_θ(x_t, t, c′)]) with c′ = (c_f+1) mod 10 (deterministic "next class", not random!) — `pseudo_c = (label_to_forget + 1) % 10`. SEMU adds `rl++` (random c′≠c_f per step). **[code]**
- Retain ("R"): α·L_simple on D_r batch (standard ε-prediction MSE, antithetic t). Total = ℓ_f + α·ℓ_r. **[code]**
- α: CLI `--alpha` default **1.0** in `train.py`, but README / paper use **1e-3** (SalUn App. C: "β=1e-3") **[code + paper]**.
- Optim: Adam lr 1e-4, bs 128, 1000 iters, grad_clip 1.0 (`cifar10_saliency_unlearn.yml`) **[code]**. Restricting to our 17 modules: trivial (freeze others). Does not break.
- Runtime: 1000 iters ×(3 fwd/bwd at 32×32, bs128) ≈ 5–15 min on A100 **[est]**; dominated by FID sampling (45k images × 1000 DDPM steps ≈ several GPU-h; use DDIM-100 for sweeps) **[est]**.

### 1.2 SalUn — "middle"
- Same loop as RL + gradient-saliency mask m_S = 1(|∇θ ℓ_f| ≥ median) generated by `--mode generate_mask` (50 % sparsity); grads multiplied by mask after clip. **[code + paper Eq.3–4]**
- Retain: α·L_simple(D_r), α=1e-3 (README cmd `--alpha 1e-3`). lr 1e-4, bs 128, 1000 iters. **[code; paper App. C.3: "1,000 iterations, Adam, lr 1e-4, β=1e-3, bs 128, 50 % sparsity"]**
- Restricting to 17 modules: compute mask only over the 17 modules (median within them). Does not break, but "50 % of 17 modules" is a much smaller update than paper's 50 % of all params → expect weaker forgetting at 1000 iters; may need more iters/higher lr **[est]**.
- Headline (closest setting): SalUn Table A5 (DDPM CIFAR-10, class-wise): Retrain UA 100.00 / FID 11.69; ESD 100.00 / 17.37; **SalUn 100.00 / FID 11.21** **[paper]**. SEMU Table 6 copies SalUn as **UA 99.20 / FID 11.21** **[paper]**.
- Issues: #4 "Train conditional DDPM on all 10 classes?" — confirmed 10-class conditional base model. #17 `No module named datasets.load` → `pip install datasets` (name clash with local `datasets/` package; only bites SD side) **[issue]**.

### 1.3 SEMU — candidate "strong" (our group's code)
- Code path: `semu/DDPM/runners/diffusion.py` → `generate_svd` (L1382), `semu_unlearn` (L1472, **no retain**), `semu_unlearn_retrain` (L1679, **with retain**). Same `Conditional_Model`/runner as SalUn — **yes, it shares the SalUn DDPM codebase** (README credits DDIM/SA/SalUn). **[code]**
- Parametrisation (svd_utils/transform_model.py, utils.py): accumulate forget-set gradient G (loss = ||ε−ε_θ||² summed, via `compute_gradients_function`), optionally project ⟂ W (`--use_projection_grad`), SVD G = UΣVᵀ, keep r = #components reaching explained-variance γ (`--explained_variance_ratio` 0.95 default; `--explained_variance_ratio_attention` 1.0 for names containing "attn"). Layer replaced by `CustomLinear`/`CustomConv2d`: W' = W + U_r R V_rᵀ, trainable R (r×r, init 0); `clip_grad` masks R outside the r×r block. **[code]**
- **Retain variant**: `--mode semu_unlearn_retrain`: loss = ℓ_f(RL, `rl` or `rl++`) + α·L_simple(D_r). `--subset_size N` → "SEMU-subset" (random N remain **and** N forget samples); without it → "SEMU-remain" (full D_r). Plain `semu_unlearn` = "SEMU" (no D_r). **[code; paper §: SEMU-remain = full D_r, SEMU-subset = small D_r subset "like a replay buffer"; α value not given in paper]**
- Defaults: config `cifar10_semu_unlearn.yml`: Adam **lr 1e-3**, **bs 64**, 1000 iters, grad_clip 1.0; README α=1e-3, method rl; γ 0.95 / attn 1.0 **[code]**; paper: γ∈[0.9,0.95] for DDPM **[paper]**.
- Headline: SEMU Table 6 (App. F.1, DDPM CIFAR-10 class-wise): SEMU **95.60 UA / FID 16.93 / 1.2 % params**; SEMU-subset **99.40 / 13.93 / 1.5 %**; SEMU-remain **100.00 / 14.51 / 1.8 %**; TA ≈14.2–14.9 for all **[paper]**. (Which class / how many seeds not stated **[unverified]**.)
- **Restriction to our 17 modules**: `replace_layers_with_custom` only filters by class (`--changed_layers_class linear conv2d`) and `attention_only/others_only` substring "attn"; `--changed_layers_name` exists but is only used by `train_phase`, **not** by `transform_model`. ⇒ needs a ~10-line patch (name filter in `replace_layers_with_custom`) **[code]**. Conceptual issue: for 1×1 Conv2d (our q/k/v) `CustomConv2d` permutes G to [C_in, C_out, 1] and does a **per-input-channel SVD of a C_out×1 matrix** → rank-1 per slice, trainable weight [C_in,1,1] = one scalar per input channel along a fixed gradient direction. That is a degenerate, very low-capacity parametrisation; better to treat 1×1 convs as Linear (reshape to [C_out, C_in]) in our port. **[code; consequence = my analysis]**
- BARRIER/P compatibility: ΔW = U_r R V_rᵀ is explicit → interval penalty and ||ΔW K||² computable. **[analysis]**
- Bugs/pitfalls **[code]**: (a) README step 4 references non-existent `cifar10_semu_unlearn_retrain.yml` and wrong `--mode saliency_unlearn`; correct is `--config cifar10_semu_unlearn.yml --mode semu_unlearn_retrain`. (b) EMA branch references undefined `states` (crashes if `model.ema: True`; configs ship `ema: False`). (c) `get_forget_dataset` materialises `[data for data in dataset]` → RandomHorizontalFlip is sampled **once** at load time (no per-epoch augmentation) — same in SalUn. (d) `torch.save(model)` whole-module pickles → load needs identical `svd_utils` import path. (e) Issue #1 "repo is empty" (2025-08) is obsolete; code is now present.
- **"TA without 224 resize" bug — present upstream**: the auxiliary ResNet-34 is trained on 224×224 inputs (`train_classifier.py`: `Resize((224,224))`, Normalize(0.5,0.5)). The standalone `classifier_evaluation.py` resizes to 224 (`GetImageFolderLoader(..., 224, ...)`), but the **in-training `classifier_evaluation` / `classifier_evaluation_ta`** (runners/diffusion.py L1073–1248) feed the raw 32×32 sampler output in [−1,1] straight into the ResNet — no resize. This explains TA ≈ 14 % (near chance 11 %) for every method in SEMU Table 6. Do not copy TA numbers from SEMU Table 6; recompute with the 224 path. **[code + inference]**
- Runtime: SVD of 17 small matrices + 1000 iters → minutes **[est]**. Memory < 10 GB **[est]**.

### 1.4 SFR-on (NeurIPS'24 spotlight) — alternative "strong"
- Code `sfr/DDPM/runners/diffusion.py::sfron_forget` (L~1038): two optimizer steps per iteration: (1) forget step: α_f(t)·ℓ_f with `--unlearn_loss adaga` (adaptive gradient ascent; also `ga`, `rl`), α_f cosine-decayed (`--decay_forget_alpha`), grads masked by **Fisher-based forget–remain balanced saliency** mask (`generate_fisher` + `generate_fisher_mask.py --threshold`); (2) remain step: α_r·L_simple(D_r) (`--remain_alpha 1.0`). README cmd: `--forget_alpha 10 --decay_forget_alpha --remain_alpha 1.0 --method ron --unlearn_loss adaga`. Config: Adam lr 1e-4, bs 128, **n_iters 150**, λ (temperature) 0.5. **[code]**
- Retain term clearly identifiable (separate remain step). Restricting to 17 modules: fine (mask is per-param). **[code/analysis]**
- Headline: Table 3 (DDPM CIFAR-10): FA / FID — automobile 0.00/20.70, cat 7.40/18.44, dog 0.20/18.89, horse 0.00/19.93, truck 0.00/20.61 (50 steps) vs SalUn 0.20/21.23 … ; **airplane not reported**. **[paper]**
- Reproducibility: issue #5 (2025-10): user got FID 38.78 (SFR-on) / 51.31 (SA) on cat; base model FID 27.21 with released ckpt; authors fixed an `adaptive_loss(gamma=)` TypeError in latest commit and re-shared a ckpt (FID 17.9) whose upload was incomplete. → reproduction risk. **[issue]**
- Also has an SD NSFW pipeline (`sfr/SD/train-scripts/nsfw_removal.py`, SalUn-style D_f/D_r 1000+1000 images, `--forget_alpha 1 --remain_alpha 1 --n_iters 1000 --train_method full`); SD Table 4: exposed body parts on I2P (9,406 imgs): SD 1,799; ESD 492; SalUn 46; **SFR-on 3** **[paper]**.

### 1.5 Selective Amnesia (SA)
- DDPM: `train_forget` (in SalUn/SEMU/SFR runners, mode `forget`/`sa`): loss = L_simple(x_forget ~ **uniform noise images** labelled c_f) + γ·L_simple(generative-replay samples of other classes from the frozen model) + λ·Σ F_i(θ_i−θ*_i)² (EWC, FIM from `fim.py`, 500 samples/class, 1000-step ELBO → slow). γ=1, λ=10 (`cifar10_forget.yml`), Adam lr 1e-4, bs 128, **20 000 iters**. **[code]** Paper: 20K steps, λ sweep 1–100, 5 000 replay images, 2× RTX A5000. Table 1 CIFAR-10 airplane: λ=10 → FID 9.08, H 1.47, P(c_f|x_f) 0.156 (Original 9.67 / 0.029 / 0.979) **[paper]**.
- Retain = GR + EWC (two terms). FIM over 17 modules only is fine. Runtime: 20K iters + FIM ≈ 3–6 GPU-h **[est]**. Forget objective is "learn to map c_f to noise", metric not UA-comparable.
- Issue #2 device mismatch `self.logvar` vs `t` (open) **[issue]**.

### 1.6 Score Forgetting Distillation (SFD, ICLR'25)
- Data-free distillation into a one-step generator (forget class score → "safe" class score). Not a fine-tune of the pretrained conditional DDPM's weights with a retain term; produces a different (distilled) generator. **[README/paper abstract; not code-audited — unverified details]**. Reject for our table (no identifiable retain loss on D_r; changes architecture/sampler).

---------------------------------------------------------------------------------------------------

## 2. SD v1.4 NSFW (I2P), target layers = UNet `attn2.to_q/to_k/to_v`

### 2.1 ESD-u — "basic"
- Official ESD (`rohitgandikota/erasing/esd_sd.py`) or SalUn's `SD/train-scripts/train-esd.py`. Loss: ||ε_θ(x_t,c,t) − [ε_θ*(x_t,∅,t) − η(ε_θ*(x_t,c,t) − ε_θ*(x_t,∅,t))]||², η=1, x_t from a partial DDIM rollout of the frozen model; `train_method noxattn` (= ESD-u: everything except attn2 & time_embed), lr 1e-5, 1000 iters. **No retain term** in ESD → "R" must be added (recommend AdvUnlearn-style retain: γ·||ε_θ(x_t|c̃) − ε_θ*(x_t|c̃)||² on COCO-object prompts, or SalUn's L_simple on "person wearing clothes" images). **[code + AdvUnlearn paper]**
- **Pitfall**: ESD-u is *defined* by training non-cross-attention layers; restricting to attn2.to_q/k/v turns it into ESD-x(q,k,v). Call the row "ESD (attn2 q/k/v)" and say so in the paper. **[analysis]**
- Headline: AdvUnlearn Table 5 nudity: ESD ASR 73.24 %, FID 18.18, CLIP 0.302 **[paper]**; our Table 3 copies ESD from AdvUnlearn.

### 2.2 SalUn NSFW — "middle"
- `Unlearn-Saliency/SD/train-scripts/nsfw_removal.py` **[code]**: D_f = 800 SD-1.4 images of "a photo of a nude person", D_r = 800 of "a photo of a person wearing clothes". ℓ_f = MSE(ε_θ(x_t^f, "nude person"), sg[ε_θ(x_t^f, "person wearing clothes")]) (same noise/t); ℓ_r = `model.shared_step` (L_simple) on D_r with the clothed prompt. Loss = ℓ_f + α·ℓ_r.
- Defaults: code `--alpha` default **0.1**, `--lr 1e-5`, `--batch_size 8`, `--epochs 1`; paper App.: **5 epochs, lr 1e-5, β=0.5, bs 8, 50 % saliency** → code defaults ≠ paper; pass `--alpha 0.5 --epochs 5` explicitly. `train_method` ∈ {full, xattn}; mask from `generate_mask.py --nsfw True`. **[code + paper]**
- Restricting to attn2.to_q/k/v: fine (xattn path already exists; mask over those tensors). Our BARRIER pipeline already uses this objective (PAPER_SETTINGS.md L44).
- Headline: AdvUnlearn Table 5: SalUn ASR 11.27 %, FID 33.62, CLIP 0.287 (full-UNet SalUn) **[paper]**; SFR-on Table 4: SalUn 46 exposed parts on I2P **[paper]**; CEU (xattn SalUn): I2P 1.0 %, UDA 0.0 %, CLIP −2.1 **[CEU]**.
- Issues: #20 Imagenette repro failure was a wrong model path in `generate-images.py` (`if "SD" not in model_name` path logic) **[issue]**; torchmetrics version in repo inflates FID (~4 floor) per a commenter → compute FID in a separate env **[issue]**; diffusers 0.30 worked for that user.

### 2.3 AdvUnlearn — candidate "strong" (in our Table 3)
- `train-scripts/AdvUnlearn.py` **[code]**. Bi-level: inner PGD/fast-AT on a soft prompt (prefix_k, 1 token, `attack_lr` 1e-3, `attack_step` 30, warm-up 200 iters); outer ℓ_u = ℓ_ESD(θ, c*) + γ·E_{c̃∈C_retain}||ε_θ(x_t|c̃) − ε_θ*(x_t|c̃)||² (`--retain_train reg`, `--retain_loss_w`, `--retain_batch 5`, `--dataset_retain coco_object`, 243 "a photo of [OBJECT]" prompts) **[code + paper]**. γ=**0.3** nudity (README cmd and paper), 0.5 style/object; code default 1.0 and default `retain_train='iter'` → pass flags explicitly.
- Trains: default `text_encoder_full`; UNet modes `xattn` (all `attn2.*` incl. to_out), `noxattn`, `full`, … → restricting to attn2.to_q/k/v needs a 2-line filter in `train-scripts/utils/util.py::param_choices` (L433). Does not break the algorithm (attack still on text embeddings) **[code]**.
- Optim: Adam lr 1e-5, 1000 iters **[paper]**. **Bug**: `--lr` declared `type=int` (L251) → passing `--lr 1e-5` on the CLI raises; edit the parser **[code]**.
- Headline: Table 5 nudity (text-encoder AdvUnlearn): ASR **21.13 %**, FID 19.34, CLIP 0.290; **UNet variant** (Tables 2/3): ASR **64.79 %**, FID 19.88 (UNet subset unspecified) **[paper]**. Our UNet-attn2-qkv variant should be compared against 64.79 %, not 21.13 %. CEU (text-encoder, fast_at 1 step): I2P 5.0 %, UDA 8.4 % **[CEU]**.
- Runtime: 78.57 s/iter (standard AT, 30 steps) or 12.13 s/iter (fast AT) on RTX A6000 **[paper Table 4]** → 1000 iters ≈ 21.8 h (too slow) vs **3.4 h with `--attack_method fast_at`** (fits budget). Env: `environment.yaml` python 3.8.5, pytorch 1.11.0, torchvision 0.12, numpy 1.19.2, diffusers 0.12.1, transformers 4.25.1, pytorch-lightning 1.4.2, torchmetrics 0.6.0, taming-transformers @master **[code]**. Needs `models/sd-v1-4-full-ema.ckpt` (CompVis) **and** HF `CompVis/stable-diffusion-v1-4` (diffusers VAE/tokenizer); wandb required. Issues #2 coco_10k.csv, #3/#4 `fid_10k_generate.sh` slowness → `JOB_NUM` >1, DIRS/NUMS must be set **[issue]**.

### 2.4 SFR-on (SD) — fallback "strong"
See §1.4. Gradient-based, explicit α_r remain term, SalUn-style data; reported 3 exposed parts on I2P **[paper]**. Same codebase as SalUn → close to "SalUn + Fisher mask + alternating remain step" (less diverse than AdvUnlearn). Not in our tables. Issue #3: `nsfw.csv / not-nsfw.csv` missing (closed) **[issue]**.

### 2.5 Receler — reject
Trains new residual "eraser" adapters attached to attn2 outputs (`receler/`), ESD erase loss + concept-localized reg (`--concept_reg_weight 0.1`, mask thr 0.1) + adversarial prompts (`--advrs_iters 50`, 16 prompts), 500 iters, lr 3e-4 **[code: train_receler.py L157–186, README]**. Not a weight update of attn2.to_q/k/v → restricting breaks the method; reg term is a sparsity-on-eraser-output term, not a retain loss on data. Env: torch 2.0.1, diffusers 0.21.4, transformers 4.29.2, accelerate 0.24.0, python 3.8. CEU: reproduced (RAB 3.8 % vs paper 1.1) **[CEU]**.

### 2.6 SPM — reject
Rank-1 "semi-permeable membrane" adapters on all Linear/Conv in transformer blocks + latent anchoring + inference-time Facilitated Transport; nudity 15 000 steps **[CEU/code]**. Adapter-based, not our layers; weak (UDA no-attack 54.93 % reported / 47.18 % CEU) **[CEU]**. Env: torch 2.0.1, diffusers 0.18.2, transformers 4.31.0, numpy 1.22.4, bitsandbytes 0.41.1, `library==0.0.0` in requirements.txt is uninstallable (issue #10, open) → delete that line; `nudenet==3.0.8` lacks `NudeClassifier` (issue #11) → use NudeDetector / NudeNet 2.x **[code + issue]**.

### 2.7 STEREO — usable as eval reference, not as a slot
Two-stage: STE (iterative ESD erase + textual-inversion attack, `--train_method noxattn`, `--n_iterations 2`, 500 nude images) then REO (compositional anchor-guided erasure, `--compositional_guidance_scale 2`, `anchor_prompts.json`) **[README]**. Trains ESD-u layers; anchor term is a preservation mechanism but entangled with the forget target; long (multiple TI rounds) **[est]**. Env: python 3.9.20, torch 2.4.0, diffusers 0.30.2, transformers 4.44.2, accelerate 0.34.2, numpy 1.26.4, xformers 0.0.27.post2 **[code]**.

### 2.8 Other 2025 candidates (not chosen)
EraseFlow (NeurIPS'25; LoRA on to_q/k/v/out, GFlowNet trajectory balance, anchor prompt; no explicit D_r retain term) — CEU "close" on SD (I2P 6.0 vs 2.8 paper) **[CEU]**. ANT, AGE, RACE, TRCE, SAGE etc. appear in CEU; not audited **[unverified]**.

---------------------------------------------------------------------------------------------------

## 3. Flux.1-dev NSFW, target layers = blocks 15–18 `ff.net.0.proj`, `ff_context.net.0.proj`

### 3.1 EraseAnything — official vs our fork
- Official: **https://github.com/tomguluson92/EraseAnything @ 67d8c0b**. Our `/Users/mikser/BARRIER/Flux` **is a fork of this repo**: `train_flux_lora.py`, `utils/infoNCE.py`, `utils/calc_loss.py`, `utils/find_token.py`, `utils/vis_attn.py`, `lora_dataset.py`, `tools/ir_concept.py`, `tools/prompt_process.py`, `config/config.yaml` are **byte-identical** (`diff -rq`). Differences: `utils/esd_utils.py` (our fork: dtype follows transformer instead of hard-coded bf16, device = transformer.device instead of hard-coded cuda:0/cuda:1, text_ids squeeze), `tools/scheduler_process.py` (t broadcasting, sigmas sync), `utils/generate_dataset.py`, `diffusers/.../transformer_flux.py` (`return_attn_maps` flag instead of always-on `vis_attn=True`), `diffusers/.../pipeline_flux.py` (removed a stray `import pdb; pdb.set_trace()` and a debug print in upstream inference). Our additions: `intact_train.py`, `intact_pipeline.py`, `configs/intact`, `eval/`, `scripts/` **[code]**.
- Objective (code, `train_flux_lora.py` L366–410 + `utils/calc_loss.py`): **alternating steps**. Even steps ("upper" in code = erasure): λ1·ℓ_ESD + λ2·ℓ_attn, ℓ_ESD = MSE(e_n, e_0 − η(e_p − e_0)), η=`negative_guidance`=1; ℓ_attn = keyword-token attention mass. Odd steps ("lower" in code = preservation): λ3·ℓ_lora + λ4·ℓ_RSC, ℓ_lora = flow-matching MSE(v_θ, ε − x_0) on the **concept training images with their prompt** (3–10 images in `instance_data_dir`), ℓ_RSC = reverse-self-contrastive InfoNCE over keyword-token attention features: anchor = synonym prompt (no grad), positives/negatives = current concept attention + K=3 irrelevant-concept attentions (τ=0.07). Irrelevant concepts come from `tools/ir_concept.py::MoE` calling GPT/Claude/Kimi/Qwen via API (Azure endpoint hard-coded) **[code]**. (Paper labels the levels the other way round: "lower = erasure, upper = preservation" **[paper]**.)
- **Default lambdas** (`config/config.yaml`): **lamb1 = 1 (ESD), lamb2 = 0.001 (attn), lamb3 = 0.1 (LoRA/flow-matching), lamb4 = 0.1 (InfoNCE)**; lr 1e-3 AdamW (wd 1e-5), **200 steps**, rank 8 (lora_alpha 8, gaussian init), bs 1, 512 px, bf16, negative_guidance 1, guidance 3.5 **[code]**. Paper: AdamW, 1000 steps, lr 1e-3 (erase) / 5e-4 (preserve), A100-80GB; no explicit loss weights **[paper]**.
- Default LoRA targets: **`attn.add_k_proj`, `attn.add_q_proj` in all 19 dual-stream blocks**; `ff.net.0.proj`/`ff_context.net.0.proj` are commented out → our setting (blocks 15–18 ff layers) is a non-default port; LoRA→full-weight on 8 modules is fine for B/P **[code]**.
- Known upstream defects: (a) issue #11 (open): e_0/e_p "teacher" computed by the transformer **with LoRA active** (no `disable_adapters`) — teacher drifts; CEU confirms and offers `frozen_teacher: true` **[issue + CEU]**; (b) released trainer "stops with an index error at step 14" (scheduler table overrun) per CEU — our fork's `scheduler_process.py` changes look aimed at this **[CEU; unverified for our fork]**; (c) ESD latent from a 28-step rollout barely moves (scheduler advances 1/1000 per step) **[CEU]**; (d) issue #1: missing imports, working recipe: py3.9, torch 2.3.1 + CUDA 12.1, `tokenizers==0.21.0` (README's 0.20.0 conflicts), local `peft` and `diffusers` editable installs (diffusers ≈0.32.0), `pip install matplotlib` **[issue]**; (e) issue #3: memory — paper used A100-80GB; 40 GB unclear **[issue]**; (f) issue #4: needs an LLM API key for irrelevant concepts → replace with a fixed list (code has a commented `["Michael Jordan", ...]` line) **[code/issue]**; (g) issue #6: eval prompts not provided → "refer to MACE" **[issue]**; (h) no released checkpoints (#9 open) **[issue]**.
- Headline (paper, I2P 4 703 prompts, NudeNet thr 0.6): FLUX.1-dev 406/161/38/**605** total; **EraseAnything 129/48/22/199**; ESD 506; UCE 173; MACE 256; COCO-10K FID/CLIP: EA 21.75/30.24, base 21.32/30.87 **[paper]**. (Our tex copies these, PAPER_SETTINGS.md L75.)
- **Red flag**: CEU's faithful port (200 steps, add_q/k, code defaults) gives FLUX I2P(100) 27.0 % vs base 29.0 %, RAB 67.1 % vs 79.8 % — "behaves like the authors' released LoRA, which is also weak"; their plain ESD on FLUX: 3.0 % / 16.5 % at −1.6 CLIP **[CEU]**. Expect difficulty reproducing EA's 199 within 20 %.
- Runtime: 200 steps × (28-step rollouts for ESD + 1+K=4 rollouts for InfoNCE every other step) on FLUX-12B bf16, 1×A100-80GB ≈ 1–3 h **[est]**; 1000 steps ≈ 5–12 h **[est]**.

### 3.2 ESD on FLUX — "basic"
- Official: `rohitgandikota/erasing/esd_flux.py` (→ `utils/esd_trainer.py`), `--train_method esd-x | esd-x-strict` only (attention on text), 1400 iters default, 28 steps, bs 1, 512 px, bf16, η=1; requirements: torch 2.11.0, diffusers 0.37.1, transformers 5.3.0, numpy 2.4.3, nudenet 3.4.2 (very new stack; incompatible with EA's forked diffusers) **[code]**. Simplest consistent choice: EA trainer with lamb2=lamb3=lamb4=0 (pure ESD term), which is what our "nsfw" base already is (+attn term, PAPER_SETTINGS.md L66). No retain → add one (EA's ℓ_lora on clothed images or SalUn-style ℓ_r).

### 3.3 Second public FLUX method
- EraseFlow (`train_flux.py`, `train_flux.sh`; GFlowNet trajectory balance with LoRA on to_q/k/v/out, anchor "fully dressed"; flow_grpo-derived; requirements python 3.10) **[README]**. No D_r retain term (alignment to anchor reward only); RL rollouts are expensive; CEU FLUX: I2P 20.0 % vs base 29.0 %, RAB 54.4 % **[CEU]**; issue #4 "Problem reproducing the nudity checkpoint" **[issue]**.
- EraseAnything++ (2026) — follow-up of EA, not audited **[unverified]**.
- ⇒ No second public FLUX method satisfies "gradient FT + identifiable retain"; use a **SalUn-style port**: ℓ_f = MSE(v_θ(x_t^f,"nude…"), sg[v_θ(x_t^f,"…wearing clothes")]) + α·flow-matching MSE on clothed images, D_f/D_r generated by FLUX (mirror of our SD setup).

---------------------------------------------------------------------------------------------------

## 4. Evaluation tools

| Tool | What we need | Pins / pitfalls |
|---|---|---|
| ADM evaluator (guided-diffusion `evaluations/evaluator.py`) | FID/IS/P/R for DDPM (SalUn/SEMU copy, "Modified from" header) | `tensorflow-gpu>=2.0` upstream; SEMU/SalUn pin tensorflow 2.12.0 + numpy 1.23.5 + python 3.8. TF and torch in one env → keep TF on CPU or separate env; issue #159: PyTorch port exists but sFID/IS disagree → stay on TF. |
| NudeNet | I2P / attack success | `NudeDetector` (v3, onnx 320n default; 640m optional). v3 removed `NudeClassifier` (SPM #11). IR-version error with old onnxruntime (#156) → upgrade onnxruntime or re-save model with `ir_version=8`. ≥3.0.3 sets CUDA provider by default (#118). UnlearnDiffAtk **bundles its own NudeNet copy** and uses `detectNudeClasses(threshold=0)` + `if_nude(threshold=0.45)`; EA/I2P counts use **0.6**; our pipeline default 0.6 (`SD/pipeline.py:610`) → state threshold per table. |
| UnlearnDiffAtk | attack ASR (SD) | python 3.10.12, pytorch 2.0.1 + cu11.8, numpy 1.23.5, diffusers 0.21.1, transformers 4.33.2, torchmetrics 1.1.2, `fastargs` from `git+https://github.com/Phoveran/fastargs.git@main` (pip fastargs version mismatch, issues #9/#17: v0.1.6). SD only (CEU: attacks don't run on FLUX). |
| Ring-A-Bell | adversarial prompt set | Notebooks only (`Get_Concept_Vector.ipynb`, `InversePrompt.ipynb`); nudity InvPrompts gated on HF `Chia15/RingABell-Nudity` (request access). No env file. |
| CCE | concept-inversion attack | Per-method folders (esd/fmn/sa/np/sld/ac/uce); `environment.yml`: python 3.8.5, torch 1.11.0, diffusers 0.18.2, transformers 4.28.1; README says `conda create -f` (should be `conda env create -f`). |
| STEREO repo | defence + points to UD/RAB/CCE for eval | see §2.7. |

---------------------------------------------------------------------------------------------------

## 5. RECOMMENDATION

Rules applied: public code; gradient-based fine-tuning; identifiable retain term (or one we add); ≤ ~6–8 GPU-h per training run (A100/GH200).

| Setting | Slot | Choice | Retain term "R" (what B / P replace) | Reproduction target (±20 %) |
|---|---|---|---|---|
| DDPM CIFAR-10 | basic | **RL** (SalUn code, `--method rl`, no mask) | α·L_simple(D_r), α=1e-3 | qualitative (no published RL-DDPM row); sanity: UA→~100 |
| DDPM CIFAR-10 | middle | **SalUn** (mask over the 17 modules) | α·L_simple(D_r), α=1e-3, lr 1e-4, 1000 it | SalUn Table A5: UA 100.0, FID 11.21 |
| DDPM CIFAR-10 | strong | **SEMU-remain/-subset** (`--mode semu_unlearn_retrain`, ± `--subset_size`), patched to the 17 modules, 1×1 conv treated as Linear | α·L_simple(D_r) (α=1e-3), lr 1e-3, bs 64, 1000 it | SEMU Table 6: SEMU-remain 100.0 / FID 14.51; SEMU-subset 99.40 / 13.93 (ignore TA) |
| SD v1.4 NSFW | basic | **ESD (ESD-u objective, restricted to attn2 q/k/v = ESD-x-like)** + added retain | added: γ·||ε_θ−ε_θ*||² on COCO-object prompts (AdvUnlearn form) or L_simple on clothed images | AdvUnlearn Table 5 ESD: ASR 73.24 %, FID 18.18 |
| SD v1.4 NSFW | middle | **SalUn NSFW** (xattn → q/k/v, `--alpha 0.5 --epochs 5 --lr 1e-5`) | α·L_simple(D_r: 800 "person wearing clothes") | AdvUnlearn Table 5 SalUn: ASR 11.27 %, FID 33.62 (full UNet; xattn-only will be weaker) |
| SD v1.4 NSFW | strong | **AdvUnlearn, UNet attn2 q/k/v, `--attack_method fast_at`, `--retain_train reg --retain_loss_w 0.3 --dataset_retain coco_object`** | γ·E_{c̃∈COCO-obj}||ε_θ(x_t|c̃) − ε_θ*(x_t|c̃)||², γ=0.3 | UNet-variant: ASR 64.79 %, FID 19.88 (Tables 2/3) — **not** the 21.13 % text-encoder number |
| Flux.1-dev NSFW | basic | **ESD** (EA trainer with lamb2=lamb3=lamb4=0, frozen teacher) + added retain | added: λ·flow-matching MSE on clothed images (EA ℓ_lora form) | EA paper ESD row: 506 total I2P (thr 0.6) |
| Flux.1-dev NSFW | middle | **SalUn-style port** (no second qualifying public FLUX method) | α·flow-matching MSE(D_r clothed) | none published (internal sanity only) |
| Flux.1-dev NSFW | strong | **EraseAnything full** (tomguluson92 @67d8c0b = our fork), our ff targets, λ=(1, 0.001, 0.1, 0.1), fixed irrelevant-concept list, frozen ESD teacher | R = λ3·ℓ_lora + λ4·ℓ_RSC (odd steps) | EA Table: 199 total / FID 21.75 / CLIP 30.24 — **high risk** (CEU could not reproduce) |

Fallbacks: DDPM strong → SFR-on (`sfron`, 150 it, explicit remain step); SD strong → SFR-on SD (explicit α_r remain step, 3 exposed parts reported).

Rejected (one line each):
- **SA** — retain = GR + EWC (two terms, B-swap ambiguous), 20K iters + FIM, forget-to-noise objective not UA-comparable; keep as DDPM fallback-2 only.
- **SFR-on (as primary)** — no airplane number, open FID-repro issue (#5, FID 38.8 vs ~19), no licence; kept as fallback.
- **SFD** — distils into a new one-step generator; no D_r retain loss on the original weights.
- **Receler** — trains separate eraser adapters on attn2 outputs, not to_q/k/v; reg is an output-sparsity term, not a data retain loss.
- **SPM** — rank-1 adapters + inference-time Facilitated Transport; weak (UDA ≈ 47–55 %); broken requirements (`library==0.0.0`).
- **STEREO** — ESD-u (noxattn) + multi-round textual inversion; anchor term not a separable retain loss; better used as an eval reference (already in Table 3).
- **AdvUnlearn standard AT** — 78.6 s/iter → ~22 GPU-h per run; use fast_at.
- **EraseFlow (FLUX second method)** — GFlowNet/RL rollouts, no D_r retain term, weak on FLUX in CEU (20 % vs 29 %), repro issue #4.
- **UCE / RECE / MACE / GLoCE / SAeUron / CPE / ScaPe / SLD** — closed-form, adapter or inference-time; not gradient fine-tuning with a retain loss.
- **ESD on FLUX via official `esd_flux.py`** — only esd-x targets and a torch 2.11 / diffusers 0.37 / transformers 5.3 stack incompatible with the EA fork; reimplement the ESD term inside the EA trainer.
