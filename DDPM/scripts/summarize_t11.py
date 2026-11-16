"""
Summarise the Table 11 "SVD only" rerun (scripts/slurm_t11_svd_only.sh).

Reads every <results_dir>/runs/*/rows.json written by ablation_regions.py,
groups by lambda and reports mean +- std (over seeds) of UA, RA (= "ta" in the
sidecar) and FID.  Optionally prints the full method (two_corner, interval
terms on, L_mean + L_res on) from the lambda trade-off sweep next to it, and
picks one lambda per variant with a fixed rule:

    best mean UA * RA  subject to  mean FID <= --fid_max

so that the Table 11 row is chosen the same way for every variant.

Usage (from DDPM/):
    python scripts/summarize_t11.py \
        --results_dir /shared/results/common/miksa/intact/DDPM/t11_svd_only \
        --compare_dir /shared/results/common/miksa/intact/DDPM/lambda_sweep \
        --fid_max 18.14 --out t11_svd_only_summary.csv
"""

import argparse
import csv
import glob
import json
import os

import numpy as np


def load_runs(results_dir, interval_mode, mean_res=(1, 1), seeds=None):
    runs = []
    for path in sorted(glob.glob(os.path.join(results_dir, "runs", "*", "rows.json"))):
        try:
            r = json.load(open(path))["run"]
        except Exception:
            continue
        try:
            ua, ra, fid = float(r["ua"]), float(r["ta"]), float(r["fid"])
        except (KeyError, TypeError, ValueError):
            continue
        if not all(np.isfinite([ua, ra, fid])):
            continue
        if str(r.get("interval_mode")) != interval_mode:
            continue
        if (int(float(r.get("include_mean", 1))), int(float(r.get("include_res", 1)))) != mean_res:
            continue
        if str(r.get("region_mode", "two_corner")) != "two_corner":
            continue
        seed = int(float(r["seed"]))
        if seeds is not None and seed not in seeds:
            continue
        runs.append({"lambda": float(r["lambda"]), "seed": seed,
                     "ua": ua, "ra": ra, "fid": fid, "run_dir": os.path.dirname(path)})
    return runs


def per_lambda(runs):
    out = []
    for lam in sorted({r["lambda"] for r in runs}):
        g = [r for r in runs if r["lambda"] == lam]
        row = {"lambda": lam, "n": len(g), "seeds": " ".join(str(r["seed"]) for r in g)}
        for k in ("ua", "ra", "fid"):
            v = np.array([r[k] for r in g])
            row[f"{k}_mean"], row[f"{k}_std"] = float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
        out.append(row)
    return out


def pick(rows, fid_max):
    ok = [r for r in rows if fid_max is None or r["fid_mean"] <= fid_max]
    return max(ok, key=lambda r: r["ua_mean"] * r["ra_mean"]) if ok else None


def fmt(r):
    return (f"{100 * r['ua_mean']:.2f} ± {100 * r['ua_std']:.2f} | "
            f"{100 * r['ra_mean']:.2f} ± {100 * r['ra_std']:.2f} | "
            f"{r['fid_mean']:.2f} ± {r['fid_std']:.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--compare_dir", default=None,
                    help="lambda trade-off sweep dir (full method) to print alongside")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--fid_max", type=float, default=None,
                    help="FID cap for the selection rule (e.g. unchanged model + 3)")
    ap.add_argument("--out", default="t11_svd_only_summary.csv")
    args = ap.parse_args()

    variants = [("SVD only", load_runs(args.results_dir, "off", seeds=args.seeds))]
    if args.compare_dir:
        variants.append(("BARRIER (IA + SVD)",
                         load_runs(args.compare_dir, "full", seeds=args.seeds)))

    csv_rows = []
    for name, runs in variants:
        rows = per_lambda(runs)
        print(f"\n### {name}  ({len(runs)} runs, seeds {args.seeds})\n")
        print("| λ | n | UA (%) | RA (%) | FID |")
        print("|---|---|---|---|---|")
        for r in rows:
            print(f"| {r['lambda']:g} | {r['n']} | {fmt(r)} |")
            csv_rows.append({"variant": name, **r})
        best = pick(rows, args.fid_max)
        rule = f"max UA·RA s.t. FID ≤ {args.fid_max:g}" if args.fid_max is not None else "max UA·RA"
        print(f"\nselected ({rule}): " + (f"λ={best['lambda']:g}: {fmt(best)}" if best else "none"))

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0]) if csv_rows else ["variant"])
        w.writeheader()
        w.writerows(csv_rows)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
