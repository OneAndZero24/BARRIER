# COMPUTE

## Grants (2026-12-22)
| Cluster | Allocation | Total | Used | Left | Ends |
|---|---|---|---|---|---|
| Athena | plgunhype-gpu-a100 | 50,000 h | 30,190 h | ~19,800 h | 2027-02-28 |
| Helios | plgunhype-gpu-gh200 | 100,000 h | 89,842 h | ~10,150 h (group-shared) | 2027-02-28 |

## Capacity (D25)
Athena plgrid-gpu-a100: no start before 2026-12-27 10:29, whatever the job length; plgrid-now (1 h, 1 job) is the only option until then. Helios plgrid-gpu-gh200: opens 2026-12-23 ~02:20 (184 nodes leaving a reservation).

## Measurements
| What | Where | Result |
|---|---|---|
| DDPM base, 50/class clf + 50/class FID (950 images, 1000-step generalized sampler, cfg 2.0) + RN34 + TF FID | Athena A100, job 3653625 | 825 s wall incl. model/classifier/TF load. Batches were only 50 images, so this is a lower bound on throughput |
| Projection: DDPM full eval (500/class clf + 5000/class FID = 50k images) | A100 | ~6–8 GPU-h per run; ~45–60 min wall at 9 eval shards. Matches the old note (~12 h on an RTX 4090) |
| RN34 retrain (224, 10 epochs) | Athena | 16.6 min, test acc 95.13% |

**D9 rule (500 vs 5000/class):** keep 5000 if all DDPM R/B (18) + ablation (27) full-eval runs finish by Jan 7 at real concurrency. Projected ~45 runs × ~7 GPU-h ≈ 315 GPU-h. On Helios from Dec 23 at ≥16 GPUs that is ~20 h wall, so **5000/class is kept**. To be re-checked with the first Helios-measured run.

## Planned (exp/registry.py, 2026-12-22)
~1,490 GPU-h in total over 235 jobs (Athena-assigned ~1,100, Helios ~390; DDPM and SD temporarily run on Helios, D25).
