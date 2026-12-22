# PROGRESS — status board

_Last update: 2026-12-22 12:30 CET_

| Ring | Status | Notes |
|---|---|---|
| R0 Foundations | **in progress** | reading done; archive done; settings extracted; restructure next |
| R1–R7 | not started | blocked on cluster access |

## Done
- Read the brief, cookbook, post-rebuttal tex, OpenReview thread (3 reviews + AC), the human's ICML plan PDF, and all branch diffs.
- Archive: bundle + LFS tar in `~/barrier-archive/`; 6 `archive/*` tags + `archive/main-pre-icml` pushed and verified.
- `PAPER_SETTINGS.md` draft; DECISIONS D1–D8; protocol conflicts resolved except the SD λ.

## Blockers (waiting on the human)
1. Athena: still `Permission denied (publickey)` for plgmiksa (key ed25519 SHA256:6hhh+yYO…). Helios works.
2. HF token not yet on Helios (`~/.cache/huggingface/token` absent).

## Resolved
- Host keys refreshed for both clusters (user-approved). Helios SSH works (login01, $SCRATCH=/net/scratch/hscra/plgrid/plgmiksa, empty).
- GMUM is down for good, so every asset gets rebuilt (DDPM.pth from LFS, RN34 retrain, nsfw sets, FID refs) and every ablation row is re-run.
- Helios grant plgunhype-gpu-gh200: 100k h, 89,842 consumed → ~10.2k GPU-h left (group-shared), ends 2027-02-28. Partition plgrid-gpu-gh200, 48 h max walltime.

## Running
Nothing on clusters.

## Budget
0 GPU-h used. Grant balance unknown (needs cluster access).

## Next actions
1. Feature branch from `main`: salvage the ddpm-fid-repro / rebuttal-analysis / t11-svd-only content; add the core sha256 test.
2. `barrier_plugin/` (Preserver interface R/P/B), `exp/` (plan/launch/status/collect/tables) and empty tables.
3. Baseline survey (SEMU, SalUn, AdvUnlearn, Receler, SPM, EraseAnything repos + issues) → final method choice in DECISIONS by 2026-12-24.
