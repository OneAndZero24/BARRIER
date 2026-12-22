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

## Running
- Athena plgrid-now 3653625: DDPM nearest-class measurement (pre-registration) + sampling throughput benchmark. Next in the plgrid-now feeder: SD 800+800 nsfw sets (2 shards).
- Helios 28531251/28531255: Flux nsfw / not-nsfw 800+800 regeneration (starts ~02:20).
- Agents: Helios DDPM/SD envs + FID equivalence; checkpoint-contract unification (train → eval e2e tests).

## Blockers
None from the human. Capacity is the constraint (above).

## Budget
~3 GPU-h used (env smoke tests, assets). Grants: Athena ~19.8k, Helios ~10.2k (group-shared). Planned core: ~1,490 GPU-h (exp/registry.py).

## Next actions
0. (after all adapters merge) Rewrite README.md: short and simple, same style/authors as the old one, only what's needed (what BARRIER is, repo layout, env setup per cluster, reproduce a table: launch → collect → tables, where results live). Old long README stays reachable via the archive tags.
1. Once the Athena env lands: base DDPM eval at 5000/class (FID ≈15.14 check + wall-clock), RN34 retrain (224), FID reference via save_base_dataset.py → apply the D9 rule for 500 vs 5000.
2. Wire exp/ entrypoints to setting adapters (settings/ddpm first: RL R/B via barrier_plugin).
3. Regenerate the 800+800 nsfw/not-nsfw sets (SD v1.4, fixed seeds).
4. Port SEMU-remain, AdvUnlearn-UNet and full EraseAnything (subagents, one each).
