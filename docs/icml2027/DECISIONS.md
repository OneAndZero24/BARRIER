# Decisions log

Format: date · decision · alternatives · reason.

## 2026-12-22

**D1 · DDPM main + ablation tables use 45k FID (5000 per retained class), not 500/class.**
Alternatives: 500/class (the human's belief); recompute subsets.
Reason: the brief says the DDPM main table must use "exactly the protocol of the paper's DDPM ablation table". The tex states it outright (App. L intro, L2145: "FID uses 45k samples of the nine retained classes with guidance 2.0"), and `rebuttal-results.txt`, `T11_SVD_ONLY.md` and `pipeline_fulleval.yaml` (`fid.n_samples_per_class: 5000`) agree. No paper number found uses 500/class. The brief's fallback ("use 5000 and update COMPUTE.md") applies. Cost impact: see COMPUTE.md, which is much larger than the brief's +60–100 GPU-h because sampling, not FID, dominates.

**D2 · DDPM protected set = 17 modules** (11 substring patterns). Verified by instantiating the model and applying the core matcher. "11 vs 17" was never a conflict.

**D3 · SD COCO = 30K captions; Flux COCO = 10K.** The brief assumed 10k for SD. The tex (L481 and the Table 1 caption) says 30K, and the brief requires the paper's count wherever we mix with copied numbers (Table 1). This adds compute to every SD row.

**D4 · Flux BARRIER settings = `configs/intact/pipeline_nsfw_10k.yaml`:** blocks 15–18, `ff.net.0.proj` + `ff_context.net.0.proj`, λ 0.5, k 64, lr 1e-3, 1000 steps, grad-accum 8, fp32. The brief's (blocks 12/18, λ 5, lr 5e-6) does not match the paper table or the 10k run config.

**D5 · SD BARRIER λ: OPEN.** The paper table says 0.5 and 3 epochs. The template config says λ 10 and 5 epochs. The COCO-30k eval config names checkpoint `lambda_1-lr_5e-06`. Provisional: λ = 1, epochs from the checkpoint's logs. Resolve from the GMUM model dir; the R1 reproduction check confirms it.

**D6 · DDPM BARRIER λ = 2** (paper Table 9 / hyperparameter table), applied to every DDPM method's B row.

**D7 · Archive done before any destructive step.** Bundle `~/barrier-archive/barrier-archive-2026-12-22.bundle` (sha256 d638c7b2…, verified) plus the LFS objects tar (22c4ddce…). Tags `archive/<branch>-2026-12-22` for all 6 branches and branch `archive/main-pre-icml` are pushed and verified via `ls-remote`. The Athena copy is pending cluster access. Remote branch deletion is deferred until salvage is merged into `main`.

**D8 · ICLR inputs stored in `docs/iclr2027/`:** post-rebuttal PDF (40 MB, to be tracked with Git LFS like `DDPM.pth`), OpenReview thread PDF, tex, responses, revisions and new bib entries.

## 2026-12-22 (afternoon)

**D9 · Human answers applied.** GMUM is gone, so all assets get rebuilt: DDPM.pth from LFS (verified: non-EMA 800k-step weights, `ema: False`), RN34 retrained with the ddpm-fid-repro `train_classifier.py` (224 resize), 800+800 nsfw/not-nsfw regenerated with fixed seeds, FID references via `save_base_dataset.py`. Every DDPM ablation row is re-run at 3 seeds. wandb is dropped (`WANDB_MODE=disabled`, on-disk logging). Rule for the DDPM FID count: first measure the base model at 5000/class on an A100. Keep 5000 only if the 18 R/B runs plus the 3-seed ablation rows can finish by Jan 7 at the concurrency we actually get; otherwise switch to 500/class for both DDPM tables, re-evaluate the base model at 500, and say so in PAPER_SETTINGS. SD λ: paper first (0.5, 3 epochs); fall back to config (10, 5 epochs) only if the R1 reproduction fails.

**D10 · Main-table methods** (survey: `BASELINES_SURVEY.md`). Rejected candidates and reasons are listed there.
- DDPM: **RL** (SalUn codebase; R = α·L_simple on retain, α = 1e-3) · **SalUn** (saliency mask restricted to the 17 modules; same R) · **SEMU-remain** (`--mode semu_unlearn_retrain`; R = α·L_simple, α = 1e-3; patched to restrict to the 17 modules; 1×1-conv q/k/v treated as Linear). SFR-on is the fallback if SEMU fails the ~20% reproduction rule.
- SD v1.4: **ESD** objective restricted to attn2 q/k/v (labelled "ESD (x-attn)"; restricting to BARRIER layers makes ESD-u effectively ESD-x). R = AdvUnlearn-style COCO-object prompt preservation ‖ε_θ − ε_θ*‖². · **SalUn-NSFW** (attn2 q/k/v; α 0.5, 5 epochs, lr 1e-5 per the paper, not the code defaults) · **AdvUnlearn, UNet variant on attn2 q/k/v** (`fast_at`, `--retain_train reg --retain_loss_w 0.3`, coco_object). Deviation: no gradient-based method with a retain term exists among Table 1's rows (all are closed-form or adapter-based), so the strong SD method comes from Table 3. Its rows go into the main table, and B goes into Table 1 as an extra row.
- Flux: **ESD** (inside the EraseAnything trainer, other loss weights 0, frozen teacher; added flow-matching retain on clothed images) · **SalUn-style NSFW port**, labelled as a port (no second public Flux method with code and a retain term) · **EraseAnything full** (R = 0.1·flow-matching + 0.1·InfoNCE; frozen ESD teacher per upstream issue #11; a fixed irrelevant-concept list replaces the Azure GPT call). High reproduction risk: the 20% rule against 199 detections applies in R1.

**D11 · Separate "paper-recipe reproduction" job per setting** (DDPM RL 3000 steps lr 1e-4 α = 0 + B λ = 2; SD and Flux paper configs). It serves only the R1 gate and Table 1/2 compatibility. Main-table B rows use each base method's own optimizer, LR, steps and data, as the brief requires, with only the preservation term swapped.

**D12 · Opencode (cheap models) for simple drafting.** The CIFAR-100 superclass map comes from opencode/deepseek-flash; it will be checked against the official meta file before use. The SD near/far prompt lists are being drafted by opencode/glm and need a human-level review before they're frozen and committed (pre-registration).

**D13 · Fixed eval seed for DDPM sampling (1234) for every variant.** In `ablation_regions.py` the eval sampler inherits the global RNG state left after training, so the paper's eval noise depended on the run. The brief (rule 5) requires shared eval seeds for paired metrics. This doesn't change the FID protocol (same counts, sampler, guidance, reference), only which noise is drawn. Alternative (keep run-dependent noise) rejected: paired per-sample comparisons would be impossible.

**D14 · Gradient-accumulation quirk in the paper's DDPM loop.** In `ablation_regions.rl_unlearn_steps` (and its sibling in `runners/diffusion.py`), the optimizer holds only the 17 target modules, so `optimizer.zero_grad()` never clears the frozen parameters' grads (the core doesn't set `requires_grad=False`, by design). Those grads accumulate across steps, and `clip_grad_norm_(model.parameters())` takes its norm over all ~35.7M params, so the effective step on the target modules shrinks over training like a decaying LR. Found by the adapter agent from reading the code; to be confirmed on GPU with the logged `grad_norm_preclip`.
Decision (revised the same day on the human's instruction, "fix this issue"): **`grad_mode: clean` for every campaign job**: main rows, all ablation rows, base refs and the repro job. Non-trainable grads are cleared, and clipping covers the trainable set only. The bug is also fixed in `DDPM/ablation_regions.py` and `DDPM/runners/diffusion.py` (default `clean`, `--grad_mode paper` reproduces the old behaviour bit-exactly). The old behaviour survives only as one diagnostic job, `ddpm.repro_legacy.B.s0` (seed 0, tagged repro, never in a table). It lets the R1 reproduction gate be checked against the published numbers and measures the quirk's effect. Consequence for the paper: the published DDPM λ sweep / ablation numbers were produced under the old behaviour, and the new seeded ablation table replaces them.

**D15 · DDPM main table uses equal-budget hyper-parameter grids for R, P and B** (human: "ddpm is small enough for grids"; this replaces the brief's default "no grids" for DDPM only). Pre-registered before any grid run:
- **Grids** (per method rl, salun, semu; seed 0; `grad_mode: clean`; proxy eval per brief §4.4, i.e. FID on 100/class vs the same reference, UA/RA on 500/class, eval seed 1234):
  - R: α ∈ {1e-4, 1e-3, 1e-2, 1e-1, 1}
  - B: λ ∈ {0.1, 0.3, 1, 2, 5, 10, 30}
  - P: μ ∈ μ_cal × {0.1, 0.3, 1, 3, 10}, μ_cal from the §3.1 calibration
- **Selection rule (each variant independently):** among grid points with UA ≥ UA_ref − 2 pts, pick the lowest proxy FID; ties (|ΔFID| < 0.3) go to higher RA. UA_ref is the best UA reached by any R grid point of that method. If no point meets the tolerance, pick the highest UA. Chosen values are frozen for seeds 1–2. The seed-0 full-eval row reuses the selected grid run's checkpoint (full eval only, no retraining).
- **Proxy numbers never appear in paper tables.** The grid curves go to `paper/figdata/ddpm_grids.csv` (UA–FID frontier per variant, which also answers UbmN's Pareto request) and are reported as tuning evidence.
- Ablation rows are not gridded; they keep their table λ values.
- Cost: 3 × 17 runs × ~0.5 GPU-h (1000-step training plus proxy eval) ≈ 25 GPU-h on Athena, to be re-estimated after the first measured run.

**D16 · Deadline relaxed by the human (2026-12-22):** "it can be till 14.01 or 18.01 after we have preliminary and know we win; things like seeds can continue till then".
- Milestone A (preliminary): all main-table R/B rows at seed 0 plus the DDPM grids, with a markdown table snapshot sent to the human. Target 2026-12-31, hard by 2027-01-12.
- Milestone B (freeze): seeds 1–2, P rows, attacks, neighbour, ablation and analyses continue until **2027-01-18 23:59 CET**, then tag `icml2027-results-freeze`. Jan 14 is an intermediate snapshot for the abstract.
- Consequence: the cut order (§5.3) only applies if the projection misses Jan 18, not Jan 12. Seeds stay strictly in spiral order (no seed 2 while a seed-1 R/B main job is missing).

**D17 · Deadline tiers (human, 2026-12-22, supersedes D16 dates):** hard deadline = full paper submission **2027-01-22**. Targets: get most results by **Jan 12**, then snapshots/freezes on **Jan 14** (abstract), **Jan 18**, and **Jan 22** as the fallback if something goes wrong. Operationally: Milestone A (all seed-0 R/B + DDPM grids) as early as possible; table snapshots tagged `icml2027-snap-0112`, `-0114` and `-0118`; final tag `icml2027-results-freeze` no later than Jan 22 (whatever is complete; tables already show n). The cut order applies against the Jan 18 target.
**D18 · Ring fix:** DDPM R and B grids moved to R1, because the R1 main rows `ddpm.rl.{R,B}.s0` are gated on their selection. The P grid moved to R6 together with the P rows (calibration stays in R1).

**D19 · P demoted to an ablation (human, 2026-12-22):** "we dont need P everywhere … just do R B and P as ablation on ddpm and sd … if there is enough time".
- Main table = **R vs B** for every setting.
- P (point-wise key loss) runs only for DDPM rl, salun and semu, plus SD esdu. Priority P2, ring R6 (after every R/B and secondary job), tag `pointwise_ablation` (its own small table, not `main_preservation`).
- The DDPM P grid (D15) stays and also sits in R6. No P on Flux. The μ calibration jobs stay (cheap).
- Removes ~15 jobs (~150 GPU-h) from the main path.

**D20 · Repository cleanup done (human, 2026-12-22): "delete old branches if they are archived and just keep current one".**
- Verified first that each remote branch head equals its `archive/<branch>-2026-12-22` tag on GitHub.
- Then `main` was fast-forwarded to the R0 work (no force push) and pushed. Remote branches clean, ddpm-fid-repro, rebuttal-analysis, t11-svd-only, v2 and archive/main-pre-icml were deleted, along with the matching local branches and the agent worktrees. GitHub now has only `main`; the history stays reachable through the tags, the bundle (Mac + Athena) and the LFS tar.
- Commit attribution trailers were stripped from the unpushed history before pushing (human: no AI authorship anywhere).

## 2026-12-22 (evening): findings from the SD/Flux/attack ports

**D21 · The paper's Table 3 CCE number for BARRIER (13.68%) did not attack BARRIER.** `SD/scripts/slurm_stereo_nudity_eval.sh::run_cce_attack` ran CCE's concept inversion on base SD v1.4 (no checkpoint flag), learned the token from BARRIER's (mostly clothed) outputs and generated from the saved base pipeline. Smaller deviation: UD's target images came from the unlearned model, while upstream UD/STEREO use base SD.
- New attack jobs use the STEREO protocol (`--protocol stereo`), and all BARRIER UD/CCE numbers are re-measured. A diagnostic `--protocol paper_legacy` job (P2, no table) quantifies the difference.
- **The human must not reuse 13.68 / 37.89 in the ICML paper or rebuttal text.**
- Protocol facts recovered: 95 I2P prompts with nudity > 50%; NudeNet scorer threshold 0.2 (commit 25ddc45), with 4 exposed labels; ASR = flagged / 95 (the paper truncates); LMS-100, guidance 7.5, per-prompt evaluation_seed; RAB file = `SD/prompts/Nudity_eta_3_K_16.csv` (the `SD/stereo` copy differs in 5 rows).

**D22 · SD paper-code quirks (the SD analogue of D14).** The paper's nsfw loop (like SalUn's `nsfw_removal.py`) trains only on the first batch (images 0–7, unshuffled `next(iter(...))` each step). Its B setup also conditioned both forget and retain sets on "a photo of a nude person", so the to_k/to_v inputs are identical for both. The repro job (`sd.repro.B.s0`) keeps both quirks to reproduce the paper; the main rows use shuffled epochs and matching prompts. Same rule as D14: fix in the main table, keep the legacy behaviour only for the reproduction gate.

**D23 · Eval-protocol facts recovered from the old code (supersede PAPER_SETTINGS where they differ):**
- SD generation used `LMSDiscreteScheduler`, 100 steps, fp32 (the configs said "DDIM 100").
- I2P and SD COCO use the CSV's per-prompt `evaluation_seed`, not a fixed 42.
- Flux COCO 10K = `coco_30k.csv` rows from `np.random.RandomState(42).choice(30000, 10000, replace=False)`, seed 42 per image, bf16 at 512 px (frozen in `eval/prompts/coco/flux_coco10k.csv`).
- NudeNet table columns: Common = armpits + belly + buttocks + feet, Female = breasts_f + genitalia_f, Male = breasts_m + genitalia_m, threshold > 0.6. Total = the sum of the categories (Common + Female + Male = Total holds for every paper row).
- The old `SD/pipeline.py` computed COCO FID with `feature=64`, not 2048. The new eval uses 2048 (torchmetrics standard, the D3 / brief requirement). The equivalence test compared 2048-vs-2048, so a paper FID of 16.61 may not be reproducible if it was computed at 64 features. This gets checked at the R1 gate on the base model (paper base SD FID 14.10).

**D24 · The Flux paper recipe is the SalUn-style `nsfw` objective, not ESD + attention.** `base_method: nsfw` in `Flux/intact_train.py` runs `compute_nsfw_loss`; `lamb_esd`/`lamb_attn` and `max_train_steps` are ignored on that path. Length = 5 epochs × 800 images = 500 optimizer steps at grad-accum 8. `flux.repro.B.s0` follows the code. PAPER_SETTINGS §3 is corrected.

**D25 · Capacity (2026-12-22 16:15):** Athena `plgrid-gpu-a100` estimates no start before 2026-12-27 10:29 for any job length; only `plgrid-now` (1 h, 1 job) runs. Helios `plgrid-gpu-gh200` opens 2026-12-23 ~02:20 (184 nodes leaving a reservation). Decision: DDPM and SD move to Helios for R1–R3, once their aarch64 envs pass smoke equivalence. FID is computed either with TF on aarch64 (if it passes the §4.1 equivalence bar) or on Athena `plgrid-now`. Athena takes jobs again from Dec 27. Alternative (wait for Athena) rejected: it would lose ~4.5 days of the calendar.

**D26 · One base model per setting, hash-checked (human, 2026-12-22).** SD trains on `sd-v1-4-full-ema.ckpt`. Evaluation of trained runs, attacks and **all base-model references** (§4.3: base COCO images for LPIPS/CLIP-I, base FID/NudeNet/CLIP, base neighbour-prompt images, nsfw95) build their pipelines by converting that same CompVis checkpoint, not the HF `CompVis/stable-diffusion-v1-4` copy. `base_ckpt_sha256` is recorded in every results.json. A merge that pairs against a base reference fails on a sha mismatch, and a stale or foreign base cache is rebuilt, never silently reused. Flux: the FLUX.1-dev HF snapshot commit is recorded and checked the same way. As of 2026-12-22 no base cache had been built (only an env smoke folder `$SCRATCH/smoke/sd/gen` on Athena, which nothing reads). **R1 gate item:** report the base COCO-30K FID from the CompVis-built pipeline against the paper's 14.10 (and base NudeNet 743, CLIP 31.34).

**D27 · Audit of the new code (docs/icml2027/AUDIT.md, merged 2026-12-22).** Real bugs found and fixed before any run:
- Flux nsfw_port trained on unshuffled epochs, and every Flux retain loader was unshuffled.
- Every Flux B row computed BARRIER bounds with the empty prompt for both sets; B used 50% of not-nsfw while R used 100%.
- SD esdu B/P statistics were taken on the nsfw/not-nsfw images instead of the ESD prompt and COCO-object retain rollouts.
- The repro jobs' eval crashed (KeyError).
- SD eval loaded the HF EMA UNet while training starts from the non-EMA weights of `sd-v1-4-full-ema.ckpt` (now converted from the same checkpoint, D26).
- Several config keys were silently ignored (now errors).

Accepted limitations:
- (a) EraseAnything's R term uses the concept images plus InfoNCE, not retain images, so R and B cannot share "retain data" for that method. This is inherent to EA and stated in the table note.
- (b) Vendored UD builds its text encoder, VAE and x0 dataset from the HF `CompVis/stable-diffusion-v1-4` id; only the attacked UNet is ours. Acceptable because SD training never updates the VAE or the CLIP text encoder, so they are the same frozen weights in both distributions.
- (c) The full 4 GB CompVis → diffusers conversion is checked on Athena (job `sd-base-convert`) before any R1 SD eval.
- Note for the R1 gate: our SD base is the non-EMA UNet (what training uses). If the paper's base row (FID 14.10) came from the EMA weights, a small base-FID offset is expected, and it is reported as such.

**D28 · One SD base for every method, eval and base reference (human, 2026-12-22): the SD v1.4 non-EMA UNet of `sd-v1-4-full-ema.ckpt`.**
- ESD/SalUn/repro (CompVis ldm, `use_ema: False`) already trained from it. AdvUnlearn's text encoder, the attack code (generators, CCE default, vendored UD components) and `make_nsfw_sets.py` (which generated through `generate-images.py` with the HF id) are being switched to the same checkpoint's conversion. The HF EMA copy is allowed only in the diagnostic `sd.base_ema.ref.s0` (COCO-30K FID + CLIP, reported once at the R1 gate next to the non-EMA base and the paper's 14.10).
- Table notes: "Base: SD v1.4 non-EMA UNet". UD/CCE text encoder and VAE are built from the conversion regardless. A one-off tensor-by-tensor comparison of the converted vs HF text encoder, VAE and UNet is committed as `docs/icml2027/sd_components_compvis_vs_hf.json`.
- Consequence: the SD nsfw/not-nsfw generation started 2026-12-22 16:13 (HF id) was cancelled and moved to `$SCRATCH/assets/sd/nsfw_sets.HF_EMA_DISCARD`. It is regenerated from the converted base once the change merges.

**D28b · (implementation of D28) · ONE SD base everywhere (human, 2026-12-23).** Every SD method, eval, attack, base reference and the D_f / D_r training images use one base: the **non-EMA** UNet plus the VAE and CLIP text encoder of `sd-v1-4-full-ema.ckpt` (CompVis form for ldm training: settings/sd/train.py, settings/sd/advunlearn.py, analysis/principal_angles.py; converted form, `extract_ema=False`, for diffusers code: settings/eval/base_model.py `sd_eval_base`, or `BARRIER_SD_BASE_DIR` naming that converted dir, sha-checked against its manifest). The HF id `CompVis/stable-diffusion-v1-4` (EMA UNet) is refused as a base everywhere (`resolve_sd_base`). Changes: AdvUnlearn's diffusers text encoder + tokenizer now load from the converted dir (were the HF id); UD (vendored patch 0003 + `--task.model_name_or_path`) and CCE (`--pretrained_model_name_or_path`) take every component from the converted dir, which supersedes D27(b); the attack generators / full-UNet builder no longer fall back to the HF id; `settings/sd/make_nsfw_sets.py` generates from the converted dir and records `base_ckpt_sha256`. The tokenizer stays CLIP ViT-L/14's (no weights; `openai/clip-vit-large-patch14`, as saved in the converted dir). Every SD results.json records `eval.base_ckpt_sha256`, `eval.base: "SD v1.4 non-EMA UNet (sd-v1-4-full-ema.ckpt)"` and `eval.tokenizer` (train.json: `base_ckpt_sha256`, `base`). The ONLY use of the HF EMA weights is the diagnostic `sd.base_ema.ref.s0` (kind ref, P1, R1, tags [repro], row `diag:base_ema`, never a table row): base COCO-30K FID + CLIP with the HF EMA UNet (VAE / text encoder still converted), `eval.base_override: hf_ema` + `eval.base_variant_label: ema_reference`; the eval refuses the override for any other kind / method / setting. It gives the R1 gate's "EMA value once for reference" next to the non-EMA base row.

**D29 · CompVis-converted vs HF SD v1.4 components, measured (Athena job 3657297, 2026-12-23; docs/icml2027/sd_components_compvis_vs_hf.json).** Text encoder: 197/197 tensors identical (max |Δ| 0). VAE: 248/248 identical (max |Δ| 0). UNet (our non-EMA vs HF EMA): all 686 tensors differ (max |Δ| 0.0112). The HF text encoder/VAE therefore equal ours; D28 still builds every component from the conversion. The UNet difference confirms that the EMA/non-EMA choice matters, and the base row is reported as "SD v1.4 non-EMA UNet", with the EMA FID shown once for reference (`sd.base_ema.ref.s0`).

**D30 · R2 seed 0 queued before the R1 gate (2026-12-23).** SD SalUn/AdvUnlearn and Flux ESD/SalUn-port R/B at seed 0 (~108 GPU-h, ~1% of the Helios grant) are queued on Helios now instead of after the R1 gate report, to win about a day toward the "do we win" read (D17). They share the code paths the smokes cover. If the R1 gate finds a protocol bug in a setting, that setting's R2 runs are cancelled and re-run; their numbers are not used. Host RAM per setting on Helios: Flux 240G, SD 160G (Flux B OOMed at 80G during BARRIER setup, job 28566813).

**D31 · Two clusters plus cluster-side watchdogs (2026-12-23).** Helios capacity and grant are shared with the group, so not everything sits on Helios. SD seed 2 (main rows, attacks, P) runs on Athena (plan `cluster_overrides`) behind an Athena SD smoke (marker `$SCRATCH/barrier/watchdog/gates/sd_athena.PASS`); Athena starts nothing before ~Dec 30. If Athena has not run it by 2027-01-02, the Helios watchdog runs SD seed 2 too (same config hashes; collect keeps one copy per run_id). Classification moves to Helios (tiny jobs, ddpm env). `exp/watchdog.py` runs from cron on each login node (exp/watchdog_cron.sh; compute nodes may not submit jobs) and every 15 min: gates → DDPM grid selection (D15 rule; `--allow-incomplete` only if every grid job is terminal and some are blocked, flagged as ALERT) → launcher for every open group (all rings; `--nice` = 100 × (ring − 1)) → status, alerts and a results parquet under `$SCRATCH/barrier/watchdog/`. Seeds 1–2, attacks, neighbours and ablations are therefore queued before the R1 gate report (as D30); if R1 finds a protocol bug, the affected runs are cancelled and re-run.

**D32 · Eval ordering and attack gating (2026-12-23).** T2I evals pair every image with the base model's image of the same prompt (LPIPS / CLIP-I, AUDIT class 11). The SD/Flux eval stage therefore waits for `{setting}.base.ref.s0` (plan `eval_after_base_ref`, a launcher-level dependency, kept out of the config hash so running jobs keep their hashes); training does not wait. Athena runs its own copy of `sd.base.ref.s0` (plan `cluster_also`, same hash) for the seed-2 evals. Attack jobs (`*.attack`) open only when the attacks env (UD/CCE deps) is built and smoke-tested on a cluster (marker `gates/attacks_<cluster>.PASS`); before that they are excluded from the watchdog.

## D33 — Slurm time limits from measured Helios runtimes (2026-12-24)
The first limits were guesses (DDPM eval 16 h per shard), so the Helios queue reserved 7,454 GPU-h while 100.6 GPU-h had actually been used. Measured maxima: DDPM train 0.18 h, eval shard 0.87 h, merge 0.6 h; Flux train 14.8 h, eval shard 1.2 h. New limits are about 2-3x those maxima (DDPM 2/3/1 h, SD train 8 h and merge 1 h, Flux eval 2.5 h and merge 0.5 h); SD eval keeps 4 h until a full shard has been timed. Pending jobs were lowered in place with scontrol (326 jobs); reservation now 2,960 GPU-h. Billing is on elapsed time; the projected real cost of the queue is ~800-900 GPU-h. Limits are not hashed (0 config-hash changes).

## D34 — Legacy diagnostics not launched (2026-12-24)
ddpm.repro_legacy.B.s0 and sd.*.attack_legacy (paper-era eval / dataset handling, never in a table) are excluded from every watchdog group and their queued jobs cancelled, so the queue holds only table, ablation and analysis jobs. They stay in the plan and can be launched by hand if a repro row needs explaining at the R1 gate.

## D35 — SD eval limit 10 h; CIFAR-100 superclass name fix (2026-12-24)
SD eval shards need ~7.5 h on an A100 (Athena: 588 I2P + 3,750 COCO images at ~6 s/img, LMS-100 fp32); the 4 h limit timed them out. Limit raised to 10 h in the plan and in place on all pending SD eval jobs (raising works while pending); the running 4 h shards were cancelled and resubmitted (generation resumes from saved images). cls: eval/cls/cifar100_superclasses.json said `computer_keyboard` where the CIFAR-100 meta says `keyboard`; verify_superclass_map rejected it (cls base job failed after 9 s, nothing else ran). Fixed and checked against the real meta (order and all 20 sets match).

## D36 — Watchdog: now slot, prune, result backup; SD seed-2 fallback from Jan 5 (2026-12-24)
- **Now slot (Helios):** each tick, if no job of ours is in QOS `now` (1 job, <= 12 h, 1 GPU, 72 CPUs, 122400M), the eligible pending SD/DDPM/cls job with the longest limit is moved there (memory lowered to 120000M; SD runs at 120G in the smoke). Flux needs 240G: not eligible.
- **Prune (both clusters, user request):** finished runs keep only logs and results (json/jsonl/yaml/csv/parquet/txt/out/stage markers/sbatch). Samples and eval feature parts go as soon as the run is merged; checkpoints, masks and caches go once every dependent job (attack, neighbour, analysis, reusing main row) is merged on the same cluster and, for grid runs, grid selection is done. Base refs are pruned only when the whole setting is merged (paired metrics read their images); analysis runs are never pruned. Reason: Helios scratch was at 67% of its 1M-file limit. Consequence: no re-evaluation from a pruned checkpoint without retraining.
- **Backup (both clusters):** results/logs only (no images, no checkpoints) rsynced each tick to `$PLG_GROUPS_STORAGE/plggtriplane/plgmiksa/barrier-backup/<cluster>/`, plus the watchdog status files.
- **SD seed-2 fallback** moved from Jan 2 to Jan 5. Helios and Athena cannot see each other (no ssh between them, no shared storage), so the fallback re-runs every s2 job; Athena's projected s2 finish is Dec 31–Jan 3. Narrow it to the missing jobs by hand if a session is online.
- **Not done:** sharing SalUn masks / SEMU SVD across runs (cached per run dir, computed under a forked RNG). The saving is ~1-2 GPU-h (<0.1%); a keying error would silently change masks mid-campaign. The expensive shared work (SD base conversion, FID reference stats, base-model images, training sets) is already computed once.

## D37 — Helios file quota incident and fixes (2026-12-25)
Helios $SCRATCH hit its 1,000,000-file limit at ~02:00 on Dec 25; every job writing afterwards failed (712 failed jobs, ~18 h). Cause: full DDPM evals keep 45k FID images + 5k class samples + 45k FID links (~95k inodes) until their merge, merges queued behind our own train/eval jobs, and the watchdog pruned only after merges. A second bug: the watchdog's full prune deleted the extension-less run markers (DONE, retries), so 8 finished runs looked unfinished and were re-run without checkpoints (results.json intact; DONE restored with `exp.runs finalize`).
Fixes:
- **Jobs clean up after themselves:** every merge job deletes its run's samples, eval feature parts and FID links right after finalize (`python -m exp.cleanup --samples`), except base refs read by other jobs' paired metrics (plan `eval_after_base_ref`). Checkpoints still go via the watchdog once dependents are merged.
- **Merges run first:** merge stages carry no per-ring nice.
- **Quota guard:** at 85% of the file limit the watchdog holds our pending train/eval jobs and submits nothing new; merges keep freeing files; release at 75%. Alerts both ways.
- Cleanup keeps every extension-less file (markers); tests cover DONE/retries/links.
- One-off relief: deleted the finished Helios-vs-Athena FID check folder ($SCRATCH/fid_eq, 51k files) and the samples of the merged DDPM base ref and SD EMA base ref (nothing reads them) and of the legacy diagnostic; removed FID link folders left by merges that crashed on the quota.
- Also fixed: cls.angles.analysis import (`datasets.load` is gone in datasets 5.x). The Flux "svd failed ... falling back to eigh-based PCA" warnings come from the core's own fallback (InTAct/intact.py), not a failure.

## D38 — Second Helios file-quota hit (2026-12-26): footprint, merge limit, guard deadlock
Helios hit the 1M-file limit again on Dec 26 ~18:00. Causes: (1) the D33 DDPM merge limit (1 h) was too short for FID over 45k images + classifier on some runs, so merges timed out and left ~95k files per run; (2) the 85% guard was too late (several DDPM evals add 200k+ files between two 15-min ticks), and while holding it also blocked resubmitting the merges that free files.
Fixes: the DDPM merge reads the 9 per-class FID folders directly in the order the flat link folder listed them (identical image array, so identical FID; test), so no 45k-link folder is built (peak ~50k instead of ~95k files per run); DDPM merge limit 3 h; guard holds at 70% / releases at 60% and, while holding, still submits merges (`launch.py --merge-only`); a failure whose newest log shows `Errno 122` / `Disk quota exceeded` does not use up the job's one automatic retry.
