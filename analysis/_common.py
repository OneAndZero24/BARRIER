"""Shared helpers for analysis/: result discovery, CSV/plot output, analysis-job results.json."""
from __future__ import annotations

import csv
import json
import math
import os
import statistics
import sys
import warnings
from pathlib import Path
from typing import Iterable, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
FIGDATA = REPO_ROOT / "paper" / "figdata"

# dataviz reference palette, categorical slots in fixed order (light mode)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, INK_MUTED, GRID = "#1f1f1e", "#6b6a66", "#e4e3df"


def iter_results(roots: Iterable[str | Path]) -> List[dict]:
    """Every valid results.json under the roots (dir name must equal config_hash),
    deduplicated per job_id to the latest finished run. Adds ``_run_dir``."""
    from exp.results_io import RESULTS_NAME, InvalidResults, load_results
    by_job = {}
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
                warnings.warn(f"skipping {p}: dir name != config_hash")
                continue
            rec["_run_dir"] = str(p.parent)
            job = (rec.get("resolved_config") or {}).get("job") or {}
            rec.setdefault("kind", job.get("kind", "main"))
            rec.setdefault("row", job.get("row"))
            old = by_job.get(rec["job_id"])
            if old is None or rec["finished_at"] >= old["finished_at"]:
                by_job[rec["job_id"]] = rec
    return sorted(by_job.values(), key=lambda r: r["job_id"])


def mean_std(vals: List[float]):
    vals = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not vals:
        return float("nan"), float("nan"), 0
    return statistics.fmean(vals), (statistics.stdev(vals) if len(vals) > 1 else float("nan")), len(vals)


def write_csv(path: str | Path, rows: List[dict], fields: Optional[List[str]] = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else [])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return path


def read_csv(path: str | Path) -> List[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def style_axes(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK_MUTED)
    ax.tick_params(colors=INK_MUTED, labelcolor=INK)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def write_analysis_results(run_dir: str, job_config: Optional[str], name: str, metrics: dict,
                           wall_s: float, notes: str = "", eval_extra: Optional[dict] = None) -> None:
    """results.json for a registry analysis job (kind analysis, train null, proxy false)."""
    import yaml
    from exp.results_io import environment_info, now_iso, write_results
    from exp.runs import config_hash
    resolved = yaml.safe_load(Path(job_config).read_text()) if job_config else {"analysis": name}
    job = resolved.get("job") or {}
    chash = config_hash(json.loads(json.dumps(resolved, default=str)))
    env = environment_info()
    jid = os.environ.get("BARRIER_JOB_ID") or job.get("job_id") or f"analysis.{name}"
    rec = {"schema": 1, "run_id": f"{jid}@{chash}#{env.get('slurm_job_id') or os.getpid()}", "job_id": jid,
           "setting": job.get("setting", "analysis"), "method": job.get("method", name), "variant": "none",
           "seed": int(job.get("seed", 0)), "table_tags": [], "proxy": job_config is None,
           "config_hash": chash, "resolved_config": json.loads(json.dumps(resolved, default=str)), **env,
           "started_at": now_iso(), "finished_at": now_iso(), "train": None,
           "eval": {"wall_s": float(wall_s), "n_samples": {}, "prompt_list_sha": None, "eval_seed": None,
                    **(eval_extra or {})},
           "metrics": {k: float(v) for k, v in metrics.items() if v is not None and math.isfinite(float(v))},
           "status": "complete", "kind": "analysis", "row": None, "notes": notes}
    write_results(run_dir, rec)
