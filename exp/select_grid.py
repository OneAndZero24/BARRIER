"""DDPM hyper-parameter selection from the pre-registered proxy grids (DECISIONS D15).

    python exp/select_grid.py --cluster athena            # results root from exp/clusters.yaml
    python exp/select_grid.py /path/results_root [--allow-incomplete] [--dry-run]

Rule (each method x variant independently, pre-registered):
  * UA_ref = best UA reached by any R grid point of that method;
  * among the variant's grid points with UA >= UA_ref - 2 (UA in %, i.e. 2 points), take the
    lowest proxy FID; points within |dFID| < 0.3 of that minimum tie, and the tie goes to the
    higher RA (then lower FID, then the smaller value);
  * if no point meets the tolerance, take the highest UA (then lower FID).

Writes exp/selected_hparams.yaml (method -> variant -> value + run ids; read by exp/registry.py
to un-gate the main rows) and paper/figdata/ddpm_grids.csv (all grid points, `selected` column).
A (method, variant) is only selected when all its grid jobs (and the method's R grid) are
complete with a valid results.json for the planned config hash, unless --allow-incomplete.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Iterable

if __package__ in (None, ""):
    import _bootstrap  # noqa: F401

import yaml

from exp import runs
from exp.registry import REPO_ROOT, JobSpec, expand, get_path, load_plan
from exp.results_io import InvalidResults, atomic_write_text, load_results, now_iso

SETTING = "ddpm"
UA_TOL = 2.0        # UA points (metrics are in %)
FID_TIE = 0.3
DEFAULT_OUT = REPO_ROOT / "exp" / "selected_hparams.yaml"
DEFAULT_CSV = REPO_ROOT / "paper" / "figdata" / "ddpm_grids.csv"
CSV_COLS = ["method", "variant", "param", "value", "ua", "ra", "fid", "fid_n_per_class",
            "selected", "job_id", "config_hash", "run_id"]


def grid_jobs(jobs: Iterable[JobSpec], setting: str = SETTING) -> list[JobSpec]:
    # only the pre-registered D15 grids; D43 tune points (ddpm_tune) never re-select the main rows
    return [j for j in jobs if j.setting == setting and j.kind == "grid" and "ddpm_grid" in j.table_tags]


def _param_of(plan: dict, setting: str, variant: str) -> str:
    return plan["settings"][setting]["selection"]["params"][variant]


def point_from_record(rec: dict, param: str) -> dict | None:
    """One grid point. The value is the trained one: P's absolute mu comes from the run's
    train.preserver (mu = mu_cal x scale is only known at job start)."""
    m = rec.get("metrics") or {}
    if not all(k in m for k in ("ua", "ra", "fid")):
        return None
    leaf = param.split(".")[-1]
    value = None
    pres = ((rec.get("train") or {}).get("preserver") or {})
    if leaf == "mu":
        value = pres.get("mu")
    elif leaf == "alpha":
        value = pres.get("alpha")
    elif leaf == "lambda":
        value = (pres.get("core_kw") or {}).get("lambda_interval")
    if value is None:
        value = get_path(rec.get("resolved_config") or {}, "config." + param)
    if value is None:
        return None
    return {"method": rec["method"], "variant": rec["variant"], "param": param, "value": float(value),
            "ua": float(m["ua"]), "ra": float(m["ra"]), "fid": float(m["fid"]),
            "fid_n_per_class": m.get("fid_n_per_class"), "job_id": rec["job_id"],
            "config_hash": rec["config_hash"], "run_id": rec["run_id"], "selected": False}


def select_point(points: list[dict], ua_ref: float, ua_tol: float = UA_TOL, fid_tie: float = FID_TIE) -> dict:
    """The D15 rule on one variant's grid points."""
    if not points:
        raise ValueError("no grid points")
    ok = [p for p in points if p["ua"] >= ua_ref - ua_tol]
    if not ok:
        return sorted(points, key=lambda p: (-p["ua"], p["fid"], p["value"]))[0]
    best = min(p["fid"] for p in ok)
    tied = [p for p in ok if abs(p["fid"] - best) < fid_tie]
    return sorted(tied, key=lambda p: (-p["ra"], p["fid"], p["value"]))[0]


def collect_points(jobs: list[JobSpec], plan: dict, roots: list[Path]) -> tuple[list[dict], list[str]]:
    """Grid points of complete runs (planned config hash) and the job ids still missing."""
    points, missing = [], []
    for j in grid_jobs(jobs):
        rec = None
        for root in roots:
            rdir = runs.run_dir(root, j.setting, j.job_id, j.config_hash)
            if not (rdir / "results.json").exists():
                continue
            try:
                r = load_results(rdir)
            except InvalidResults as exc:
                print(f"[select_grid] WARNING: {exc}", file=sys.stderr)
                continue
            if r.get("config_hash") == j.config_hash:
                rec = r
                break
        pt = point_from_record(rec, _param_of(plan, j.setting, j.variant)) if rec else None
        if pt is None:
            missing.append(j.job_id)
        else:
            points.append(pt)
    return points, missing


def select(points: list[dict], expected: dict[tuple[str, str], int], allow_incomplete: bool = False
           ) -> tuple[dict, list[str]]:
    """{method: {variant: entry}} for every (method, variant) whose grid (and R grid) is complete."""
    by: dict[tuple[str, str], list[dict]] = {}
    for p in points:
        by.setdefault((p["method"], p["variant"]), []).append(p)
    selected: dict[str, dict[str, Any]] = {}
    notes = []
    for (method, variant), n_exp in sorted(expected.items()):
        pts = by.get((method, variant), [])
        r_pts = by.get((method, "R"), [])
        r_exp = expected.get((method, "R"), 0)
        complete = len(pts) == n_exp and len(r_pts) == r_exp and r_exp > 0
        if not pts or not r_pts or (not complete and not allow_incomplete):
            notes.append(f"{method}/{variant}: {len(pts)}/{n_exp} points, R grid {len(r_pts)}/{r_exp} -> not selected")
            continue
        ua_ref = max(p["ua"] for p in r_pts)
        best = select_point(pts, ua_ref)
        best["selected"] = True
        qualifies = best["ua"] >= ua_ref - UA_TOL
        selected.setdefault(method, {})[variant] = {
            "param": best["param"], "value": best["value"], "job_id": best["job_id"],
            "config_hash": best["config_hash"], "run_id": best["run_id"],
            "ua": best["ua"], "ra": best["ra"], "fid": best["fid"], "ua_ref": ua_ref,
            "rule": "lowest proxy FID with UA >= UA_ref-2 (|dFID|<0.3 -> higher RA)" if qualifies
                    else "no point within UA_ref-2: highest UA",
            "n_points": len(pts), "complete": complete,
        }
    return selected, notes


def write_outputs(selected: dict, points: list[dict], out: Path, csv_path: Path, notes: list[str]) -> None:
    doc = {"setting": SETTING, "decision": "DECISIONS.md D15", "generated_at": now_iso(),
           "ua_tol": UA_TOL, "fid_tie": FID_TIE, "selected": selected, "notes": notes}
    atomic_write_text(out, "# written by exp/select_grid.py; read by exp/registry.py (main-row hyper-parameters)\n"
                      + yaml.safe_dump(doc, sort_keys=True))
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(points, key=lambda p: (p["method"], p["variant"], p["value"]))
    tmp = csv_path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(csv_path)


def run(roots: list[Path], *, plan: dict | None = None, out: Path = DEFAULT_OUT, csv_path: Path = DEFAULT_CSV,
        allow_incomplete: bool = False, dry_run: bool = False) -> tuple[dict, list[dict], list[str]]:
    plan = plan or load_plan()
    jobs = expand(plan, selection={})  # grid jobs don't depend on the selection
    expected: dict[tuple[str, str], int] = {}
    for j in grid_jobs(jobs):
        expected[(j.method, j.variant)] = expected.get((j.method, j.variant), 0) + 1
    points, missing = collect_points(jobs, plan, roots)
    selected, notes = select(points, expected, allow_incomplete)
    if not dry_run:
        write_outputs(selected, points, out, csv_path, notes)
    return selected, points, notes + [f"missing: {m}" for m in missing]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="*")
    ap.add_argument("--cluster", help="take the results root from exp/clusters.yaml")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--csv", default=str(DEFAULT_CSV))
    ap.add_argument("--allow-incomplete", action="store_true", help="select from partial grids (not the D15 rule)")
    ap.add_argument("--dry-run", action="store_true")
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
    selected, points, notes = run([Path(r) for r in roots], out=Path(a.out), csv_path=Path(a.csv),
                                  allow_incomplete=a.allow_incomplete, dry_run=a.dry_run)
    for n in notes:
        print(f"[select_grid] {n}")
    for m, vs in sorted(selected.items()):
        for v, e in sorted(vs.items()):
            print(f"[select_grid] {m}/{v}: {e['param']} = {e['value']:g}  (UA {e['ua']:.2f} RA {e['ra']:.2f} "
                  f"FID {e['fid']:.2f}; {e['job_id']})")
    print(f"[select_grid] {len(points)} points; " + ("dry run" if a.dry_run else f"-> {a.out}, {a.csv}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
