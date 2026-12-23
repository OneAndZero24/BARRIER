"""Walk results root(s) -> results/all.parquet (one row per run, metrics flattened).

    python exp/collect.py /path/to/results [/other/root ...] [--out results/all.parquet]
    python exp/collect.py --cluster athena            # root from exp/clusters.yaml

* Every results.json is validated against schema v1 (exp/SCHEMA.md); invalid files are
  skipped with a warning.
* A run whose directory name differs from its config_hash is skipped with a warning.
* Proxy runs (proxy: true) are kept for diagnostics but their table_tags are dropped, so they
  can never feed a paper table (warning if they were tagged).

Columns: run_id, job_id, setting, method, variant, seed, kind, row, table_tags (comma-joined),
proxy, config_hash, git_sha, git_dirty, cluster, node, gpu, slurm_job_id, started_at,
finished_at, run_dir, train.<field>, eval.wall_s, eval.prompt_list_sha, eval.eval_seed,
eval.n_samples.<k>, metric.<name>, core_sha256_json, resolved_config_json.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

if __package__ in (None, ""):
    import _bootstrap  # noqa: F401

import pandas as pd

from exp.results_io import RESULTS_NAME, InvalidResults, load_results

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "results" / "all.parquet"
METRIC_PREFIX = "metric."


def flatten(rec: dict, run_dir: Path) -> dict:
    job = (rec.get("resolved_config") or {}).get("job") or {}
    row = {
        "run_id": rec["run_id"], "job_id": rec["job_id"], "setting": rec["setting"],
        "method": rec["method"], "variant": rec["variant"], "seed": int(rec["seed"]),
        "kind": rec.get("kind", job.get("kind", "main")), "row": rec.get("row", job.get("row")),
        "table_tags": ",".join(rec["table_tags"]), "proxy": bool(rec["proxy"]),
        "config_hash": rec["config_hash"], "git_sha": rec["git_sha"], "git_dirty": rec["git_dirty"],
        "cluster": rec["cluster"], "node": rec["node"], "gpu": rec["gpu"],
        "slurm_job_id": None if rec["slurm_job_id"] is None else str(rec["slurm_job_id"]),
        "started_at": rec["started_at"], "finished_at": rec["finished_at"], "run_dir": str(run_dir),
        "core_sha256_json": json.dumps(rec["core_sha256"], sort_keys=True),
        "resolved_config_json": json.dumps(rec["resolved_config"], sort_keys=True),
    }
    for k, v in (rec.get("train") or {}).items():
        row[f"train.{k}"] = v
    ev = rec["eval"]
    for k in ("wall_s", "prompt_list_sha", "eval_seed"):
        row[f"eval.{k}"] = ev.get(k)
    for k, v in (ev.get("n_samples") or {}).items():
        row[f"eval.n_samples.{k}"] = v
    for k, v in rec["metrics"].items():
        row[METRIC_PREFIX + k] = float(v)
    return row


def collect(roots: list[Path | str]) -> pd.DataFrame:
    rows = []
    for root in roots:
        root = Path(root)
        if not root.exists():
            warnings.warn(f"results root does not exist: {root}")
            continue
        for p in sorted(root.rglob(RESULTS_NAME)):
            try:
                rec = load_results(p)
            except InvalidResults as e:
                warnings.warn(f"skipping invalid results: {e}")
                continue
            if p.parent.name != rec["config_hash"]:
                warnings.warn(f"skipping {p}: dir name {p.parent.name} != config_hash {rec['config_hash']}")
                continue
            if rec["proxy"] and rec["table_tags"]:
                warnings.warn(f"proxy run {rec['run_id']} ({rec['job_id']}) was tagged {rec['table_tags']}; "
                              "proxy runs cannot feed paper tables -> tags dropped")
                rec = {**rec, "table_tags": []}
            rows.append(flatten(rec, p.parent))
    df = pd.DataFrame(rows)
    if not df.empty:
        dup = df["run_id"].duplicated(keep=False)
        if dup.any():
            warnings.warn(f"duplicate run_ids: {sorted(df.loc[dup, 'run_id'].unique())}")
        df = df.sort_values(["setting", "job_id", "finished_at"])
        # the same run on two clusters (watchdog fallback): keep the first finished copy
        df = df.drop_duplicates("run_id", keep="first").reset_index(drop=True)
    return df


def write_parquet(df: pd.DataFrame, out: Path | str) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(out)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="*")
    ap.add_argument("--cluster", help="take the results root from exp/clusters.yaml")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)
    roots = list(a.roots)
    if not roots:
        if not a.cluster:
            ap.error("give results root(s) or --cluster")
        from exp.launch import load_cluster, resolve_results_root
        root = resolve_results_root(load_cluster(a.cluster), None)
        if "$" in root:
            ap.error(f"results root unresolved: {root}")
        roots = [root]
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.formatwarning = lambda m, *args, **kw: f"[collect] WARNING: {m}\n"
        df = collect(roots)
    out = write_parquet(df, a.out)
    n_metric = sum(c.startswith(METRIC_PREFIX) for c in df.columns)
    print(f"[collect] {len(df)} runs, {n_metric} metric columns -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
