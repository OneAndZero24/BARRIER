# PROGRESS — status board

_Last update: 2026-12-22 12:30 CET_

| Ring | Status | Notes |
|---|---|---|
| R0 Foundations | **in progress** | reading done; archive done; settings extracted; restructure next |
| R1–R7 | not started | envs + smoke tests in progress |

**Deadlines (D17):** most results by **Jan 12** → snapshots Jan 14 (abstract) → Jan 18 → **hard: Jan 22 paper submission** (fallback). Milestone A = all seed-0 R/B + DDPM grids, ASAP.

## Done (2026-12-22)
- Archive + repo cleanup (D7, D20). `main` is the only branch.
- All adapters merged and wired into exp/plan.yaml (no stub entrypoints left; 183 tests pass): DDPM RL/SalUn/SEMU (+grids, calibration, ablations), SD ESD/SalUn/AdvUnlearn/repro, SD+Flux sharded eval, Flux EA/ESD/SalUn-port/repro, attacks (STEREO UD/CCE/RAB + Flux transfer), CIFAR-100 neighbour, angles, drift, overhead.
- Envs: Athena ddpm (TF-GPU ok) + sd; Helios flux. FLUX.1-dev downloaded. DDPM assets staged on Athena: CIFAR-10/100, FID ref (4500), RN34 (95% test acc), SD v1.4 ckpt.
- Findings → D21 (paper Table 3 CCE attacked base SD), D22 (SD first-batch quirk), D23 (LMS-100, per-prompt seeds, NudeNet mapping, old FID feature=64), D24 (Flux recipe = nsfw objective, 500 steps).

## Capacity (D25)
Athena plgrid-gpu-a100: no start before **Dec 27**. Only plgrid-now (1 h, 1 job). Helios opens Dec 23 ~02:20 (184 nodes). DDPM + SD move to Helios for R1–R3 once their aarch64 envs pass smoke equivalence.

## Running (2026-12-23 ~12:00)
- **Helios Flux:** smoke 28566705 running. R1 (EA R/B s0, repro, base ref) gated `afterok` on it.
- **Helios DDPM:** smoke 28567171 (rl/salun/semu × R/B + mu calibration). R1 = 42 jobs (repro, repro_legacy, calib ×3, R/B grids for rl/salun/semu, base ref) gated on it. ddpm.rl.{R,B}.s0 wait for exp/select_grid.py.
- **Helios SD:** 800+800 sets regenerating from the converted non-EMA base (array 28567172, 8 shards). Next: SD smoke (esdu/salun/advunlearn/repro × R/B), then SD R1.
- **Done today:** single SD base merged (D28), CompVis vs HF component check (D29: TE/VAE identical, UNet EMA ≠ non-EMA), Helios envs for DDPM/SD with FID equivalence ≤2e-5 (FID_EQUIVALENCE.md), DDPM FID on the fp32 backend, revision file for cluster copies, DDPM/SD moved to Helios in the plan.

## Capacity (D25)
Athena plgrid-gpu-a100: no start before **Dec 27**. Only plgrid-now (1 h, 1 job). Helios opens Dec 23 ~02:20 (184 nodes). DDPM + SD move to Helios for R1–R3 once their aarch64 envs pass smoke equivalence.

## Running (2026-12-23 ~10:00)
- **Helios:** Flux 800+800 training images done (job 28531251/55). Flux smoke 28566705 is RUNNING (10 steps for each of EA/ESD/SalUn-port × R/B + repro, plus a limited base and EA-B eval).
- **Flux R1 submitted, gated `afterok` on the smoke:** flux.eraseanything.{R,B}.s0, flux.base.ref.s0, flux.repro.B.s0 (train → 8 eval shards → merge).
- **Athena:** plgrid-now 3657297 runs the SD base conversion + tensor comparison vs HF (D28). The SD 800+800 sets are regenerated from the converted base after the D28 code change merges.
- **Agents:** single SD base (D28); Helios DDPM/SD env + FID equivalence.

## Capacity (2026-12-23)
Athena plgrid-gpu-a100 estimate: **Dec 29 20:29** (worse than yesterday). Helios estimates said 18:28, but jobs started within minutes, so Helios is the working cluster. All DDPM/SD R1 work goes to Helios once its envs pass (D25).

## Blockers
None from the human. Capacity is the constraint (above).

## Budget
~3 GPU-h used (env smoke tests, assets). Grants: Athena ~19.8k, Helios ~10.2k (group-shared). Planned core: ~1,490 GPU-h (exp/registry.py).

## Next actions
- R1 gate checklist: DDPM base FID vs 15.14 (5000/class) and RA 99.7; SD base (CompVis-built, D26) COCO FID vs 14.10, NudeNet 743, CLIP 31.34; Flux base 605 / 21.32 / 30.87; repro rows vs paper (DDPM 93.5/99.0/16.0, SD 17/16.61/30.39 with D23's caveat, Flux 171/31.11/30.84); EraseAnything vs 199 (20% rule).
1. Once the Athena env lands: base DDPM eval at 5000/class (FID ≈15.14 check + wall-clock), RN34 retrain (224), FID reference via save_base_dataset.py → apply the D9 rule for 500 vs 5000.
2. Wire exp/ entrypoints to setting adapters (settings/ddpm first: RL R/B via barrier_plugin).
3. Regenerate the 800+800 nsfw/not-nsfw sets (SD v1.4, fixed seeds).
4. Port SEMU-remain, AdvUnlearn-UNet and full EraseAnything (subagents, one each).
