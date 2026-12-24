# PROGRESS — status board

_Last update: 2026-12-24 12:00 CET_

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

## Status (2026-12-24 12:00)
- Used: ~205 GPU-h (Helios 99, Athena 106). Projected total from measured runtimes: ~2,330 GPU-h (plan said 1,477; SD eval is ~4x the estimate: ~7.5 h per shard on A100). Grants: Helios ~10k, Athena ~19.8k.
- Throughput: Helios ~5 concurrent jobs (~100-120 GPU-h/day), Athena bursts (~70/day). Projection: all rings done ~Jan 5-8 at this rate; seed 0 + grids earlier.
- Fixed today: time limits from measurements (D33), legacy diagnostics dropped (D34), SD eval 10 h + cls superclass name (D35). cls base job resubmitted (28615382).
- Everything is submitted except what waits automatically: 27 DDPM main rows (grid selection), 6 SD jobs (base ref), cls rows (cls smoke).

## Unattended (2026-12-23 15:15)
- All gates open except cls (its smoke job 28570722 is estimated to start Dec 26; the watchdog opens cls when the log says `CLS SMOKE B OK`).
- Helios: DDPM+Flux 122 queued; SD 29 queued + 6 waiting for the base ref (smoke 28573128 PASS, transformers 4.57 fix 885157b); attacks 24 queued (env smoke 28574502 PASS).
- Athena: SD seed 2 (8 jobs) + attacks (4) queued; sd/attacks smokes PASS.
- Cron watchdogs on both login01 nodes every 15 min; status/ALERTS under `$SCRATCH/barrier/watchdog/`. Nothing depends on the laptop.
- Open for the human: the MMA-Diffusion prompt set is a gated HF dataset, so `asr/mma` is missing from the Flux attacks until its terms are accepted with the token's account (or a CSV is passed with `--mma_csv`).

## Running (2026-12-23 ~14:30)
- **Smokes passed:** Flux (all 7 train combos + base/EA-B eval), DDPM (rl/salun/semu × R/B + mu calibration). SD 800+800 sets done (800/800).
- **Helios DDPM R1 running:** base ref eval (9 shards), repro, repro_legacy, calib, R/B grids for rl/salun/semu. Main rows wait for exp/select_grid.py once the grids finish.
- **Helios Flux R1 + R2 seed 0:** EA R/B, repro, base ref, ESD R/B, SalUn-port R/B. Flux B OOMed at 80G host RAM during the BARRIER setup (800 activations); resubmitted with 240G (clusters.yaml `mem_by_setting`).
- **Helios SD:** smoke 28570212 (merge of the sets + esdu/salun/strong/repro × R/B + base ref, 6 steps, small eval). R1 (esdu R/B, repro, base ref, base EMA ref) and R2 seed 0 (salun, strong R/B) are gated `afterok` on it, with 160G.
- **Fix:** activate_sd_{helios,athena}.sh now export BARRIER_SD_NSFW_DATA / NOT_NSFW_DATA (the base config still pointed at the dead GMUM paths).
- **Watchdogs (D31):** exp/watchdog.py from cron on the Helios and Athena login nodes queues every ring, selects DDPM grids, retries, and writes status/ALERTS to `$SCRATCH/barrier/watchdog/`. SD seed 2 on Athena (fallback to Helios from Jan 2). Classification on Helios (base training 28570722).
- R2 seed 0 queued ahead of the R1 gate (~108 GPU-h, ~1% of the grant) to save a day; cancelled if the R1 gate finds a protocol bug.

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
