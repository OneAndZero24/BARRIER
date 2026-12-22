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
1. Athena: `Permission denied (publickey)` for plgmiksa from this Mac.
2. Helios: host key changed. I'm not accepting it blindly; I need confirmation of the new fingerprint.
3. GMUM (old results, SD models, nsfw/not-nsfw sets, DDPM ckpt folder, RN34 classifier): needs the VPN.

## Running
Nothing on clusters.

## Budget
0 GPU-h used. Grant balance unknown (needs cluster access).

## Next actions
1. Feature branch from `main`: salvage the ddpm-fid-repro / rebuttal-analysis / t11-svd-only content; add the core sha256 test.
2. `barrier_plugin/` (Preserver interface R/P/B), `exp/` (plan/launch/status/collect/tables) and empty tables.
3. Baseline survey (SEMU, SalUn, AdvUnlearn, Receler, SPM, EraseAnything repos + issues) → final method choice in DECISIONS by 2026-12-24.
