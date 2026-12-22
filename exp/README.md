# exp/ — BARRIER ICML 2027 campaign orchestration

The pipeline is plan → launch → collect → tables. It's pure Python (pyyaml, pandas, pyarrow, pytest) and uses no wandb.

| file | role |
|---|---|
| `plan.yaml` | declarative campaign: settings × methods × {R,P,B} × seeds plus secondary jobs, costs, entrypoints |
| `registry.py` | expands the plan into ordered `JobSpec`s (ring, priority, cost, cluster, config, hash) |
| `clusters.yaml` | Athena / Helios sbatch defaults (partition, account, env, caches, paths) |
| `launch.py` | renders and submits sbatch scripts (train → eval array → merge), keeps the queue ≤ N, retries once, then blocks |
| `runs.py` | config hash, run-dir layout, stage markers (`python -m exp.runs is-done/mark/finalize`) |
| `status.py` | done/running/failed/missing/blocked per ring × setting, GPU-h used vs planned |
| `results_io.py`, `schema.py`, `SCHEMA.md` | results.json schema v1: atomic write, load, validate |
| `collect.py` | results roots → `results/all.parquet` |
| `tables.py`, `tables.yaml` | `paper/tables/*.tex`, `*.provenance.json` and `docs/icml2027/tables.md` |
| `select_grid.py` | DDPM D15 grid selection: grid results → `exp/selected_hparams.yaml` (un-gates the DDPM main rows) + `paper/figdata/ddpm_grids.csv` |
| `stub.py` | placeholder entrypoint (exits 3). launch refuses to submit jobs that still point at it |

## 0. Setup (once per cluster, on the login node)

```bash
git clone <repo> && cd <repo>                 # Athena: under project storage, not $HOME
# Athena: conda env named in clusters.yaml (athena.env.name); Helios: venv at $SCRATCH/sd_venv
pip install pyyaml pandas pyarrow pytest       # plus each setting's own requirements
python -m pytest -q tests/test_core_untouched.py
```
Then edit `exp/clusters.yaml`: set `helios.account`, check the env names and paths, and set `results_root` (default `$SCRATCH/barrier/results`).
Wire the real entrypoints and `base_config`s in `exp/plan.yaml`. Until you do, launch skips the jobs (`stub=N` in its summary).

## 1. Inspect the plan

```bash
python exp/registry.py                         # all jobs in launch order: ring, priority, cost, cluster, hash
python exp/registry.py --ring R1 --cluster athena
python exp/registry.py --table robustness --json
```

Ordering key: `(ring, priority, spiral tie-break, cost_gpu_h, job_id)`. The spiral tie-break orders jobs inside a ring as
main → ref → attack → neighbour → ablation → analysis, then ddpm → sd → flux → cls, then method, then variant. In R6 the
seed comes first (seed spiral).

| ring | content |
|---|---|
| R1 | seed-0 R/B rows of `ddpm.rl`, `sd.esdu`, `flux.eraseanything` |
| R2 | all other seed-0 R/B rows |
| R3 | seed-0 secondary jobs: base references, attacks, neighbour evals, ablations, analyses |
| R4 / R5 | seed 1 / seed 2: main R/B → attacks → neighbour → ablation |
| R6 | all P rows (seed 0 ddpm → sd → flux, then seed 1, then seed 2), then every P2 item |
| R7 | only jobs with an explicit `ring: R7` in plan.yaml |

## 2. Launch (on the login node; there's no ssh logic)

```bash
python exp/launch.py --cluster athena --dry-run --only 'ddpm.rl.B.s0'   # print the scripts (works on the Mac)
python exp/launch.py --cluster athena --max-queued 20 --ring R2
python exp/launch.py --cluster helios --table i2p_flux_rows              # jobs feeding a table, plus their deps
python exp/launch.py --cluster athena --unblock 'sd.*.s1'                # clear BLOCKED and retries after fixing a bug
```
Run it again whenever you like (cron or by hand). Each run:
- checks the core sha256 test first, and every job script runs it again before doing any work;
- skips jobs that are complete (`DONE` with a matching hash), queued (`squeue -u $USER -h -o %j`, job names `bx.<job_id>.<stage>`) or `BLOCKED`;
- treats a job that was submitted but is neither queued nor complete as failed. It resubmits it once (`retries` file); a second failure writes `BLOCKED`;
- submits only the stages that aren't done: train, then the eval array (`--dependency=afterok:<train>`), then merge (`afterok:<eval>`). Eval resubmits only the missing shards;
- counts distinct campaign jobs in the queue against `--max-queued`;
- waits on `depends_on` jobs (e.g. attacks need the main checkpoint). Those are chained with `afterok` when the dependency is queued.

Run dir: `<results_root>/<setting>/<job_id>/<config_hash>/` holds `config.resolved.yaml`, `results.json`, `metrics.jsonl`,
`logs/`, `samples/`, `stages/*.done`, `DONE`, `slurm/*.sbatch`, `submissions.jsonl`, `retries` and `BLOCKED`.
`config_hash` = sha256 of the canonical JSON (sorted keys) of the resolved config, first 12 hex chars. The resolved config holds the job identity, the
inlined `base_config` plus overrides, and the hashes of upstream jobs. Changing any of these makes a new run dir, so stale outputs are
never reused.

### Entrypoint contract (to be wired)
Templates in `plan.yaml` take the placeholders `{run_dir} {seed} {config} {job_id} {config_hash} {stage}`, plus `{shard} {n_shards}` for eval.
- train writes its checkpoint into `{run_dir}`. eval shard `i` writes its partial outputs into `{run_dir}`.
- merge aggregates the shards and calls `exp.results_io.write_results(run_dir, record)` (schema v1, `SCHEMA.md`).
  `exp.results_io.environment_info()` fills in git/core/node/gpu/slurm.
- Stage markers and `DONE` are written by the sbatch wrapper, not by the entrypoint.

## 3. Status

```bash
python exp/status.py --cluster athena                 # running = in squeue
python exp/status.py --results-root /path --no-squeue --jobs --state failed
```

## 4. Collect → tables

```bash
python exp/collect.py --cluster athena                # or: python exp/collect.py /path/root1 /path/root2
python exp/tables.py                                  # reads results/all.parquet
```
- collect validates every `results.json` and warns about and skips invalid ones. It strips `table_tags` from proxy runs, so they can never reach a paper table.
- tables (column specs in `tables.yaml`): a run counts for a row only if every required metric is present. A cell shows mean ± std over the counting
  runs, with `^{n}` added when n < 3. A row with no counting run shows `—` (`---` in tex). Every cell is listed in `paper/tables/<name>.provenance.json`
  together with its run_ids.
