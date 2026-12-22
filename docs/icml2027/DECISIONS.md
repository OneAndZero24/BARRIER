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
