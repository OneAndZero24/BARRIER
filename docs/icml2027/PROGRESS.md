# PROGRESS — status board

_Last update: 2026-12-22 12:30 CET_

| Ring | Status | Notes |
|---|---|---|
| R0 Foundations | **in progress** | reading done; archive done; settings extracted; restructure next |
| R1–R7 | not started | envs + smoke tests in progress |

**Deadlines (D17):** most results by **Jan 12** → snapshots Jan 14 (abstract) → Jan 18 → **hard: Jan 22 paper submission** (fallback). Milestone A = all seed-0 R/B + DDPM grids, ASAP.

## Done
- Read the brief, cookbook, post-rebuttal tex, OpenReview thread, the human's ICML plan, and all branch diffs.
- Archive: bundle + LFS tar on the Mac (`~/barrier-archive/`) and Athena (`/net/pr2/projects/plgrid/plggtriplane/miksa/archive/`, sha256 OK). 6 `archive/*` tags + `archive/main-pre-icml` pushed.
- `main` (only branch on GitHub; old branches archived as tags, D20): salvage merged; core sha256 test; `barrier_plugin/` (R/P/B preservers, μ calibration, on-disk RunLogger replacing wandb); `exp/` tooling (registry 202 jobs, launch/status/collect/tables, empty tables). 49 tests pass.
- Method choices D10 (survey in BASELINES_SURVEY.md).

## Cluster facts
- Athena: login01, $SCRATCH=/net/tscratch/people/plgmiksa, account plgunhype-gpu-a100; grant 50k h, 30.2k used → **~19.8k A100-h left** (ends 2027-02-28). 24/48 nodes in `fail` state on 2026-12-22.
- Helios: login01, $SCRATCH=/net/scratch/hscra/plgrid/plgmiksa, account plgunhype-gpu-gh200; grant 100k h, 89.8k used → **~10.2k GH200-h left** (group-shared).

## Blockers
None. HF token installed on both clusters 2026-12-22 (token files only, chmod 600; FLUX.1-dev access verified).

## Running
- Env build Helios (flux, aarch64): subagent.
- Env build Athena (ddpm + TF-GPU evaluator, sd): subagent.
- SD near/far prompt-list drafting (opencode/glm) → needs review before pre-registration.

## Budget
~0 GPU-h used (env smoke tests only).

## Next actions
0. (after all adapters merge) Rewrite README.md: short and simple, same style/authors as the old one, only what's needed (what BARRIER is, repo layout, env setup per cluster, reproduce a table: launch → collect → tables, where results live). Old long README stays reachable via the archive tags.
1. Once the Athena env lands: base DDPM eval at 5000/class (FID ≈15.14 check + wall-clock), RN34 retrain (224), FID reference via save_base_dataset.py → apply the D9 rule for 500 vs 5000.
2. Wire exp/ entrypoints to setting adapters (settings/ddpm first: RL R/B via barrier_plugin).
3. Regenerate the 800+800 nsfw/not-nsfw sets (SD v1.4, fixed seeds).
4. Port SEMU-remain, AdvUnlearn-UNet and full EraseAnything (subagents, one each).
