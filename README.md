# BARRIER: Bounded Activation Regions for Robust Information Erasure

***Jan Miksa @ GMUM JU***  
***Patryk Krukowski @ GMUM JU***

BARRIER is a preservation term for concept and class erasure. At selected affine layers it finds the low-rank subspace (truncated SVD, rank `k`) where the forget-set activations vary, encloses them in a percentile box, and penalizes, in closed form via interval arithmetic, the worst-case change of the layer's response on the margins beside that box. It has no trainable parameters and can replace the retain loss of an existing erasure method.

```
L = L_erase + λ · (L_mean + L_res + L_interval)
```

## Repository

| Path | What |
|---|---|
| `InTAct/` | BARRIER core (`UnlearnIntervalProtection`). Pinned by `tests/test_core_untouched.py`. |
| `barrier_plugin/` | Preservation terms behind one interface: R (method's retain loss), P (point-wise key loss), B (BARRIER); on-disk run logging. |
| `settings/` | Per-setting train/eval entry points: `ddpm`, `sd`, `flux`, `cls`, `eval` (shared SD/Flux eval), `attacks`. |
| `exp/` | `plan.yaml` (every run), `launch.py`, `status.py`, `collect.py`, `tables.py`. |
| `eval/` | Fixed prompt lists and pre-registered sets (hashed). |
| `analysis/` | Principal angles, per-layer drift, nearest classes, overhead. |
| `envs/` | Environment specs and `activate_*` scripts per cluster. |
| `third_party/` | Vendored baselines (SEMU, AdvUnlearn, UnlearnDiffAtk) with `VENDOR.md`. |
| `DDPM/`, `SD/`, `Flux/`, `Classification/` | Original code bases the settings build on. |
| `docs/icml2027/` | Paper settings, decisions, progress, compute. |

## Setup

```bash
# Athena (A100): DDPM, SD, classification
source envs/activate_ddpm_athena.sh     # or activate_sd_athena.sh
# Helios (GH200): Flux
source envs/activate_flux_helios.sh
```

Build notes are in `envs/*.md`. Keep caches and data under `$SCRATCH`.

## Reproduce a table

```bash
python exp/launch.py --cluster athena --table main_preservation   # add --dry-run to inspect
python exp/status.py --cluster athena
python exp/collect.py --cluster athena      # -> results/all.parquet
python exp/tables.py                        # -> paper/tables/*.tex, docs/icml2027/tables.md
```

Jobs are resumable and skip finished work. Tables show mean ± std over the finished seeds.

On the clusters a watchdog runs from cron on the login node every 15 min (`exp/watchdog.py`, config `exp/watchdog.yaml`): it opens job groups when their smoke test passes, selects DDPM grids, resubmits missing stages and writes status and alerts to `$SCRATCH/barrier/watchdog/`. Install with `bash exp/watchdog_cron.sh --install helios`; stop with `touch $SCRATCH/barrier/watchdog/STOP-helios`.

## Tests

```bash
python -m pytest -q tests
```
