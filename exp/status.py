"""Campaign status: done / running / failed / missing / blocked per ring and setting, plus GPU-h.

    python exp/status.py --cluster athena                  # uses squeue for 'running'
    python exp/status.py --results-root /path --no-squeue  # e.g. on the Mac on a synced copy
    python exp/status.py --cluster athena --jobs --state failed

GPU-h used = sum over completed runs of results.json train.wall_s + eval.wall_s (1 GPU/job);
planned = sum of registry cost_gpu_h over the same jobs.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from collections import defaultdict

if __package__ in (None, ""):
    import _bootstrap  # noqa: F401

from exp import runs
from exp.launch import DEFAULT_CLUSTERS, load_cluster, parse_job_name, resolve_results_root, squeue_names
from exp.registry import DEFAULT_PLAN, JobSpec, expand, load_plan, select

COLS = list(runs.STATES)


def job_states(jobs: list[JobSpec], results_root: str, queued: set[str]) -> dict[str, str]:
    return {j.job_id: runs.job_state(runs.run_dir(results_root, j.setting, j.job_id, j.config_hash),
                                     j.config_hash, j.job_id in queued) for j in jobs}


def summarize(jobs: list[JobSpec], results_root: str, queued: set[str]) -> list[dict]:
    states = job_states(jobs, results_root, queued)
    agg: dict[tuple, dict] = defaultdict(lambda: {**{c: 0 for c in COLS}, "used_gpu_h": 0.0, "planned_gpu_h": 0.0})
    for j in jobs:
        for key in ((j.ring, j.setting), (j.ring, "*"), ("*", "*")):
            a = agg[key]
            a[states[j.job_id]] += 1
            a["planned_gpu_h"] += j.cost_gpu_h
            if states[j.job_id] == "done":
                a["used_gpu_h"] += runs.used_gpu_hours(runs.run_dir(results_root, j.setting, j.job_id, j.config_hash))
    rows = []
    for (ring, setting), a in sorted(agg.items(), key=lambda kv: (kv[0][0] == "*", kv[0][0], kv[0][1] == "*", kv[0][1])):
        rows.append({"ring": ring, "setting": setting, **a})
    return rows


def format_table(rows: list[dict]) -> str:
    hdr = ["ring", "setting", *COLS, "total", "GPU-h used", "GPU-h planned"]
    lines = [hdr]
    for r in rows:
        tot = sum(r[c] for c in COLS)
        lines.append([r["ring"], r["setting"], *[str(r[c]) for c in COLS], str(tot),
                      f"{r['used_gpu_h']:.1f}", f"{r['planned_gpu_h']:.1f}"])
    w = [max(len(row[i]) for row in lines) for i in range(len(hdr))]
    out = []
    for k, row in enumerate(lines):
        out.append("  ".join(c.ljust(w[i]) if i < 2 else c.rjust(w[i]) for i, c in enumerate(row)))
        if k == 0:
            out.append("  ".join("-" * x for x in w))
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cluster", default="athena", help="for results_root default and squeue job-name prefix")
    ap.add_argument("--only-cluster", action="store_true", help="restrict to jobs assigned to --cluster")
    ap.add_argument("--results-root")
    ap.add_argument("--ring", help="max ring")
    ap.add_argument("--table", action="append")
    ap.add_argument("--only", action="append")
    ap.add_argument("--no-squeue", action="store_true")
    ap.add_argument("--jobs", action="store_true", help="also list per-job states")
    ap.add_argument("--state", action="append", choices=COLS, help="with --jobs: filter by state")
    ap.add_argument("--plan", default=str(DEFAULT_PLAN))
    ap.add_argument("--clusters", default=str(DEFAULT_CLUSTERS))
    a = ap.parse_args(argv)

    cfg = load_cluster(a.cluster, a.clusters)
    root = resolve_results_root(cfg, a.results_root)
    jobs = select(expand(load_plan(a.plan)), cluster=a.cluster if a.only_cluster else None,
                  max_ring=a.ring, tables=a.table, only=a.only)
    queued: set[str] = set()
    use_squeue = not a.no_squeue and shutil.which("squeue") is not None
    if use_squeue:
        queued = {j for j in (parse_job_name(cfg, n) for n in squeue_names()) if j}
    print(f"results_root={root}  jobs={len(jobs)}  squeue={'yes' if use_squeue else 'no (running not detected)'}")
    print(format_table(summarize(jobs, root, queued)))
    if a.jobs:
        states = job_states(jobs, root, queued)
        print()
        for j in jobs:
            if not a.state or states[j.job_id] in a.state:
                print(f"{j.ring:3} {j.priority} {states[j.job_id]:8} {j.cluster:7} {j.config_hash} {j.job_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
