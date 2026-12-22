#!/usr/bin/env python3
"""Per-protected-layer retain / forget drift of the DDPM ablation runs, lambda = 0 vs B (Fig. 3b).

Extends DDPM/scripts/drift_analysis.py (its fixed evaluation batch, model loading and
``drift_for_split`` are reused unchanged) to the campaign's run dirs: runs are found via
their results.json (setting ddpm, kind ablation, row ``abl:lam0`` = lambda 0 or ``abl:lam2`` =
BARRIER lambda 2, seeds 0/1/2, non-proxy; ``ddpm.repro.B.s0`` is the seed-0 abl:lam2 run) and
the checkpoint is <run_dir>/ckpts/ckpt.pth. Model config, data path and the pre-trained model
(DDPM.pth) are resolved exactly as settings/ddpm/run.py does.

    drift(layer) = mean over (sample, t) of ||f_new(x) - f_orig(x)|| / ||f_orig(x)||   (layer OUTPUT)

on retain-class and forget-class inputs of one fixed batch (built once from --seed).

    python -m analysis.drift --results_root <root> [--root2 ...] [--work_dir results/drift]
    python -m analysis.drift --from_csv results/drift/drift_per_run_layer.csv     # re-aggregate only
Output: paper/figdata/drift_per_layer.csv  (row, condition, lambda, layer, n_seeds, seeds,
retain/forget drift mean and std over seeds; layer "mean" = mean over the protected layers).
"""
from __future__ import annotations

import argparse
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis._common import FIGDATA, REPO_ROOT, iter_results, mean_std, read_csv, write_analysis_results, write_csv  # noqa: E402

log = logging.getLogger("drift")
CONDITIONS = {"abl:lam0": ("lambda=0", 0.0), "abl:lam2": ("B", 2.0)}
RUN_FIELDS = ["row", "condition", "lambda", "seed", "job_id", "layer", "retain_drift", "forget_drift",
              "ua", "ra", "fid", "run_dir"]
AGG_FIELDS = ["row", "condition", "lambda", "layer", "n_seeds", "seeds", "retain_drift_mean", "retain_drift_std",
              "forget_drift_mean", "forget_drift_std"]


def discover(roots: List[str], rows=tuple(CONDITIONS), seeds=(0, 1, 2)):
    """(runs, skipped). A run: row, seed, job_id, run_dir, ckpt, ua/ra/fid."""
    runs, skipped = [], []
    for r in iter_results(roots):
        if r["setting"] != "ddpm" or r.get("kind") != "ablation" or r.get("row") not in rows:
            continue
        if r["proxy"] or int(r["seed"]) not in seeds:
            skipped.append({"job_id": r["job_id"], "reason": "proxy" if r["proxy"] else "seed not requested"})
            continue
        ckpt = os.path.join(r["_run_dir"], "ckpts", "ckpt.pth")
        if not os.path.exists(ckpt):
            skipped.append({"job_id": r["job_id"], "reason": "no ckpts/ckpt.pth"})
            continue
        m = r["metrics"]
        runs.append({"row": r["row"], "seed": int(r["seed"]), "job_id": r["job_id"], "run_dir": r["_run_dir"],
                     "ckpt": ckpt, "ua": m.get("ua"), "ra": m.get("ra"), "fid": m.get("fid")})
    runs.sort(key=lambda x: (x["row"], x["seed"]))
    return runs, skipped


def aggregate(per_layer: List[dict]) -> List[dict]:
    """Mean ± std (ddof 1) over seeds per (row, layer); adds layer 'mean' (mean over layers per run)."""
    by_run: Dict[tuple, List[dict]] = {}
    for r in per_layer:
        by_run.setdefault((r["row"], int(r["seed"])), []).append(r)
    rows = list(per_layer)
    for (row, seed), rr in by_run.items():
        if any(x["layer"] == "mean" for x in rr):
            continue
        rows.append({"row": row, "seed": seed, "layer": "mean",
                     "retain_drift": sum(float(x["retain_drift"]) for x in rr) / len(rr),
                     "forget_drift": sum(float(x["forget_drift"]) for x in rr) / len(rr)})
    groups: Dict[tuple, List[dict]] = {}
    for r in rows:
        groups.setdefault((r["row"], r["layer"]), []).append(r)
    out = []
    layer_order = {l: i for i, l in enumerate(dict.fromkeys(r["layer"] for r in per_layer))}
    for (row, layer), rr in sorted(groups.items(), key=lambda kv: (kv[0][0], layer_order.get(kv[0][1], 1e9))):
        rm, rs, n = mean_std([x["retain_drift"] for x in rr])
        fm, fs, _ = mean_std([x["forget_drift"] for x in rr])
        cond, lam = CONDITIONS.get(row, (row, float("nan")))
        out.append({"row": row, "condition": cond, "lambda": lam, "layer": layer, "n_seeds": n,
                    "seeds": " ".join(str(s) for s in sorted({int(x["seed"]) for x in rr})),
                    "retain_drift_mean": rm, "retain_drift_std": rs, "forget_drift_mean": fm, "forget_drift_std": fs})
    return out


def compute(runs: List[dict], args) -> List[dict]:
    """Forward passes with DDPM/scripts/drift_analysis.py on our run dirs."""
    import torch
    from settings.ddpm import run as SR            # puts DDPM/ first on sys.path
    sys.path.insert(0, str(REPO_ROOT / "DDPM" / "scripts"))
    import drift_analysis as DA

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    cli = ["--run_dir", str(work / "_runner"), "--seed", str(args.seed)]
    if args.data_path:
        cli += ["--data_path", args.data_path]
    o = SR.resolve_options(cli)
    cfg = SR.pipeline_cfg_for_run(o)
    runner_config, runner_args = SR.build_runner(o, cfg, o.run_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_path = work / "drift_eval_batch.pt"
    if batch_path.exists():
        batch = torch.load(batch_path)
        if batch["timesteps"].tolist() != args.timesteps:
            raise SystemExit(f"{batch_path} has other timesteps; delete it")
    else:
        batch = DA.build_eval_batch(runner_args, runner_config, o.label_to_forget, args.n, args.timesteps, args.seed)
        torch.save(batch, batch_path)
    DA.TIMESTEPS = batch["timesteps"].tolist()

    orig = DA.load_model(runner_config, SR.base_ckpt_path(o.ckpt_folder), device)
    finder = DA.make_protection({"intact": {"targets": list(o.targets)}}, {})
    finder._find_target_layers(orig)
    layers = list(finder.target_layers)
    mods_o = {n: dict(orig.module.named_modules())[n] for n in layers}
    log.info(f"{len(layers)} protected layers")
    out = []
    for i, run in enumerate(runs):
        log.info(f"[{i + 1}/{len(runs)}] {run['job_id']}")
        new = DA.load_model(runner_config, run["ckpt"], device)
        mods_n = {n: dict(new.module.named_modules())[n] for n in layers}
        rd = DA.drift_for_split(orig, new, mods_o, mods_n, batch["retain"], device, args.bs)
        fd = DA.drift_for_split(orig, new, mods_o, mods_n, batch["forget"], device, args.bs)
        cond, lam = CONDITIONS[run["row"]]
        for n in layers:
            out.append({**{k: run[k] for k in ("row", "seed", "job_id", "ua", "ra", "fid", "run_dir")},
                        "condition": cond, "lambda": lam, "layer": n, "retain_drift": rd[n], "forget_drift": fd[n]})
        del new
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_root", nargs="+", default=[])
    ap.add_argument("--from_csv")
    ap.add_argument("--work_dir", default=str(REPO_ROOT / "results" / "drift"))
    ap.add_argument("--out", default=str(FIGDATA / "drift_per_layer.csv"))
    ap.add_argument("--data_path", default=os.environ.get("BARRIER_DDPM_DATA"))
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--timesteps", type=int, nargs="+", default=[50, 250, 500, 750, 950])
    ap.add_argument("--seed", type=int, default=0, help="eval-batch seed (same batch for every run)")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--run_dir", default=os.environ.get("BARRIER_RUN_DIR"))
    ap.add_argument("--job-config", "--job_config", dest="job_config")
    ap.add_argument("--stage", default="merge")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    t0 = time.time()
    if args.from_csv:
        per_layer = read_csv(args.from_csv)
    else:
        roots = args.results_root or ([str(Path(args.run_dir).resolve().parents[2])] if args.run_dir else [])
        runs, skipped = discover(roots)   # registry job: <root>/<setting>/<job_id>/<hash> -> <root>
        for s in skipped:
            log.info(f"skipped {s['job_id']}: {s['reason']}")
        if not runs:
            raise SystemExit("no abl:lam0 / abl:lam2 runs with checkpoints found")
        per_layer = compute(runs, args)
        write_csv(Path(args.work_dir) / "drift_per_run_layer.csv", per_layer, RUN_FIELDS)
    agg = aggregate(per_layer)
    write_csv(args.out, agg, AGG_FIELDS)
    for r in (x for x in agg if x["layer"] == "mean"):
        log.info(f"{r['condition']}: retain {r['retain_drift_mean']:.4f} ± {r['retain_drift_std']:.4f}  "
                 f"forget {r['forget_drift_mean']:.4f} ± {r['forget_drift_std']:.4f}  (n={r['n_seeds']})")
    log.info(f"wrote {args.out}")
    if args.run_dir:
        metrics = {f"{r['row']}/{k}": r[k] for r in agg if r["layer"] == "mean"
                   for k in ("retain_drift_mean", "forget_drift_mean") if not math.isnan(r[k])}
        write_analysis_results(args.run_dir, args.job_config, "drift", metrics, time.time() - t0, notes=str(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
