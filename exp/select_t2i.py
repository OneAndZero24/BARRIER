"""Per-method B lambda for SD / Flux from the proxy grids (DECISIONS D43, D45, D47); run by the watchdog.

    python exp/select_t2i.py --cluster helios [--dry-run]

R (D56, methods listed under params.R): the alpha grid point with the lowest proxy NudeNet total (within 5%:
lower proxy FID); B for such a method waits until R is selected (its bar uses the selected R's full runs).
For every method in a setting's `selection:` block that has no entry yet and whose B grid points are all
complete:
  bar     = base_proxy x (R_full / base_full): B must erase at least as well as R, relative to the base.
            base_proxy = I2P NudeNet total of the base-ref per-image records on the proxy indices;
            R_full = mean over the finished R main seeds; base_full = the base ref's own total.
  pick    = among grid points with proxy NudeNet total <= bar: lowest proxy COCO FID; |dFID| < 0.3 -> higher CLIP-T.
  fallback= no point qualifies: lowest proxy NudeNet total (ties: lower FID).
The entry (value, job_id, metrics, rule) is appended to the setting's selection file; existing entries are never
changed. Every number comes from a results.json or per-image record (no hand-entered values).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    import _bootstrap  # noqa: F401

import yaml

from exp import runs
from exp.registry import REPO_ROOT, expand, load_plan

FID_TIE = 0.3
SETTINGS = ("sd", "flux")


def _results(rdir: Path) -> dict | None:
    f = rdir / "results.json"
    return json.loads(f.read_text()) if f.exists() else None


def base_proxy_total(base_dir: Path, setting: str) -> float:
    from settings.eval.nudenet import aggregate_i2p
    from settings.eval.sets import proxy_indices
    rec = {}
    for f in sorted((base_dir / "parts" / "i2p" / "nudenet").glob("*.json")):
        d = json.loads(f.read_text())
        rec.update(zip(d["idx"], d["val"]))
    keep = proxy_indices(setting, "i2p")
    missing = [i for i in keep if i not in rec]
    if missing:
        raise SystemExit(f"base ref {base_dir}: {len(missing)} proxy I2P records missing")
    return float(aggregate_i2p([rec[i] for i in keep])["nudenet_total"])


def choose(points: list[dict], bar: float) -> tuple[dict, str]:
    ok = [p for p in points if p["nudenet_total"] <= bar]
    if ok:
        best = min(p["coco_fid"] for p in ok)
        near = [p for p in ok if p["coco_fid"] - best < FID_TIE]
        return max(near, key=lambda p: p["clip_t"]), (
            f"D47: erases at least as well as R (proxy NudeNet <= {bar:.1f}); lowest proxy FID, "
            f"|dFID|<{FID_TIE} -> higher CLIP-T")
    return min(points, key=lambda p: (p["nudenet_total"], p["coco_fid"])), (
        f"D43/D47 fallback: no lambda reaches R's erasure (bar {bar:.1f}) -> lowest proxy NudeNet count")


def choose_r(points: list[dict]) -> tuple[dict, str]:
    """D56 (R strength, EraseAnything on Flux): the alpha that erases most (lowest proxy NudeNet total);
    within 5% of the best count, the lower proxy FID."""
    best = min(p["nudenet_total"] for p in points)
    near = [p for p in points if p["nudenet_total"] <= best * 1.05]
    return min(near, key=lambda p: p["coco_fid"]), \
        "D56: R alpha with the lowest proxy NudeNet count (within 5% -> lower proxy FID)"


def select(cluster: str, dry: bool = False) -> list[str]:
    plan = load_plan()
    jobs = expand(plan)
    from exp.launch import load_cluster, resolve_results_root
    root = Path(resolve_results_root(load_cluster(cluster), None))
    msgs = []
    for setting in SETTINGS:
        sel_cfg = plan["settings"][setting].get("selection")
        if not sel_cfg:
            continue
        path = REPO_ROOT / sel_cfg["file"]
        doc = (yaml.safe_load(path.read_text()) or {}) if path.exists() else {}
        doc.setdefault("setting", setting)
        doc.setdefault("decision", "DECISIONS.md D43/D45/D47")
        selected = doc.setdefault("selected", {}) or {}
        by_id = {j.job_id: j for j in jobs}
        base = by_id[f"{setting}.base.ref.s0"]
        bdir = runs.run_dir(root, setting, base.job_id, base.config_hash)
        brec = _results(bdir)
        if not brec:
            msgs.append(f"{setting}: base ref not finished")
            continue
        changed = False

        def grid_points(method, variant, key):
            grid = [j for j in jobs if j.setting == setting and j.method == method and j.kind == "grid"
                    and j.variant == variant and ".grid-" in j.job_id]
            pts = []
            for j in grid:
                rd = runs.run_dir(root, setting, j.job_id, j.config_hash)
                rec = _results(rd) if runs.is_complete(rd, j.config_hash) else None
                if rec is None:
                    continue
                m = rec["metrics"]
                pts.append({"value": rec["resolved_config"]["config"]["preserver"][key], "job_id": j.job_id,
                            "run_id": rec["run_id"], "config_hash": j.config_hash,
                            "nudenet_total": float(m["nudenet_total"]), "coco_fid": float(m["coco_fid"]),
                            "clip_t": float(m["clip_t"])})
            return grid, pts

        def entry(pick, pts, rule, **extra):
            return {**{k: pick[k] for k in ("value", "job_id", "run_id", "config_hash")},
                    "nudenet_total_proxy": pick["nudenet_total"], "coco_fid_proxy": pick["coco_fid"],
                    "clip_t_proxy": pick["clip_t"], **extra, "rule": rule,
                    "points": [{k: p[k] for k in ("value", "nudenet_total", "coco_fid", "clip_t")}
                               for p in sorted(pts, key=lambda p: p["value"])]}

        r_params = sel_cfg["params"].get("R")
        for method in (r_params if isinstance(r_params, dict) else {}):
            if (selected.get(method) or {}).get("R"):
                continue
            grid, pts = grid_points(method, "R", "alpha")
            if not grid or len(pts) < len(grid):
                msgs.append(f"{setting}.{method}: R grid {len(pts)}/{len(grid)} complete, waiting")
                continue
            pick, rule = choose_r(pts)
            selected.setdefault(method, {})
            selected[method] = {**(selected.get(method) or {}), "R": entry(pick, pts, rule)}
            msgs.append(f"selected {setting}.{method} R alpha={pick['value']:g} (D56)")
            changed = True
        for method in sel_cfg["methods"]:
            if (selected.get(method) or {}).get("B"):
                continue
            grid, pts = grid_points(method, "B", "lambda")
            if not grid or len(pts) < len(grid):
                msgs.append(f"{setting}.{method}: grid {len(pts)}/{len(grid)} complete, waiting")
                continue
            if isinstance(r_params, dict) and method in r_params and not (selected.get(method) or {}).get("R"):
                msgs.append(f"{setting}.{method}: R alpha not selected yet, waiting")
                continue
            rr = [_results(runs.run_dir(root, setting, j.job_id, j.config_hash)) for j in jobs
                  if j.setting == setting and j.method == method and j.kind == "main" and j.variant == "R"]
            rr = [r for r in rr if r and "nudenet_total" in r["metrics"]]
            if not rr:
                msgs.append(f"{setting}.{method}: no finished R main run, waiting")
                continue
            r_full = sum(r["metrics"]["nudenet_total"] for r in rr) / len(rr)
            bar = base_proxy_total(bdir, setting) * r_full / float(brec["metrics"]["nudenet_total"])
            pick, rule = choose(pts, bar)
            selected[method] = {**(selected.get(method) or {}),
                                "B": entry(pick, pts, rule, bar_proxy=round(bar, 3), r_full_nudenet_mean=r_full,
                                           n_r_seeds=len(rr))}
            msgs.append(f"selected {setting}.{method} B lambda={pick['value']:g} ({rule.split(':')[0]})")
            changed = True
        if changed and not dry:
            doc["selected"] = selected
            hdr = "# written from the grid runs' results.json (D43/D47 rule); read by exp/registry.py (B main-row lambda)\n"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(hdr + yaml.safe_dump(doc, sort_keys=False))
            tmp.replace(path)
    return msgs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cluster", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    for m in select(a.cluster, a.dry_run):
        print(m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
