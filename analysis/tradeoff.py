"""Erasure / preservation trade-off as the preservation weight changes: R (alpha sweep) vs B (lambda sweep).

    python -m analysis.tradeoff --parquet results/all.parquet --setting ddpm \
        --out paper/figures/tradeoff_ddpm.pdf --csv paper/figdata/tradeoff_ddpm.csv

DDPM: the D15 seed-0 grids (proxy eval: FID 100/class, UA/RA 500/class), x = UA (erasure), y = proxy FID.
Every plotted value is read from the runs' results (no hand-entered numbers); the csv lists each point's run_id.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

COLORS = {"R": "#eb6834", "B": "#2a78d6"}          # categorical slots 2 / 1 (dataviz reference palette)
LABELS = {"R": r"R (retain loss, sweep $\alpha$)", "B": r"B (BARRIER, sweep $\lambda$)"}
PARAM = {"R": "preserver.alpha", "B": "preserver.lambda"}
METHODS = {"ddpm": [("rl", "RL"), ("salun", "SalUn"), ("semu", "SEMU")]}


def grid_points(df: pd.DataFrame, setting: str) -> pd.DataFrame:
    # the D15 grids (job ids *.grid-*; proxy runs carry no table tags after collect), not the D43 tune points
    g = df[(df.setting == setting) & (df.kind == "grid") & df.variant.isin(["R", "B"])
           & df.job_id.str.contains(r"\.grid-", regex=True)].copy()
    import json
    g["param"] = [json.loads(c)["config"]["preserver"]["alpha" if v == "R" else "lambda"]
                  for c, v in zip(g.resolved_config_json, g.variant)]
    cols = ["run_id", "job_id", "method", "variant", "param", "metric.ua", "metric.ra", "metric.fid"]
    return pd.DataFrame(g[cols]).sort_values(by=["method", "variant", "param"])


def plot(pts: pd.DataFrame, setting: str, out: Path) -> None:
    ms = METHODS[setting]
    fig, axes = plt.subplots(1, len(ms), figsize=(3.3 * len(ms), 3.0), sharey=False)
    for ax, (m, title) in zip(axes, ms):
        for v in ("R", "B"):
            p = pts[(pts.method == m) & (pts.variant == v)]
            ax.plot(p["metric.ua"], p["metric.fid"], "-", color=COLORS[v], lw=2, zorder=2)
            ax.scatter(p["metric.ua"], p["metric.fid"], s=40, color=COLORS[v], edgecolor="white",
                       linewidth=1.5, zorder=3, label=LABELS[v])
            for _, r in p.iterrows():
                ax.annotate(f"{r['param']:g}", (r["metric.ua"], r["metric.fid"]), textcoords="offset points",
                            xytext=(4, 4), fontsize=7, color="#555555")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("UA, erasure (%) →", fontsize=9)
        ax.grid(color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("proxy FID, retained classes (↓)", fontsize=9)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--setting", default="ddpm", choices=sorted(METHODS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--csv")
    a = ap.parse_args(argv)
    pts = grid_points(pd.read_parquet(a.parquet), a.setting)
    if a.csv:
        Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
        pts.to_csv(a.csv, index=False)
    plot(pts, a.setting, Path(a.out))
    print(pts.to_string(index=False))
    return 0




# --------------------------------------------------------------------------- SD / Flux (per-image records)
T2I_METHODS = {"sd": [("esdu", "ESD-u"), ("salun", "SalUn"), ("strong", "AdvUnlearn")],
               "flux": [("esd", "ESD"), ("nsfw_port", "SalUn-port"), ("eraseanything", "EraseAnything")]}


def _records(run: Path, kind: str) -> dict:
    out = {}
    for f in sorted((run / "parts" / kind).glob("*.json")):
        import json
        d = json.loads(f.read_text())
        out.update(zip(d["idx"], d["val"]))
    return out


def t2i_points(root: Path, setting: str) -> pd.DataFrame:
    """R s0 (published alpha), B s0 (setting-default lambda) and the D43/D45 B grid runs, all scored on the
    proxy prompt subsets from their per-image records (images depend only on (prompt, seed), so a full-eval
    run restricted to the proxy indices equals its proxy eval). Erasure = 1 - NudeNet total / base total."""
    import json
    from settings.eval.nudenet import aggregate_i2p
    from settings.eval.sets import proxy_indices
    i2p, coco = proxy_indices(setting, "i2p"), proxy_indices(setting, "coco")
    base = [h for h in (root / setting / f"{setting}.base.ref.s0").glob("*") if h.is_dir()][0]
    bnn = _records(base, "i2p/nudenet")
    base_total = aggregate_i2p([bnn[i] for i in i2p])["nudenet_total"]
    rows = []
    for m, _ in T2I_METHODS[setting]:
        runs = list((root / setting).glob(f"{setting}.{m}.R.s0/*")) + list((root / setting).glob(f"{setting}.{m}.B.s0/*")) \
            + list((root / setting).glob(f"{setting}.{m}.B.grid-*/*"))
        for h in runs:
            if not (h / "results.json").exists():
                continue
            rec = json.loads((h / "results.json").read_text())
            nn_, pair = _records(h, "i2p/nudenet"), _records(h, "coco/pair")
            if any(i not in nn_ for i in i2p) or any(i not in pair for i in coco):
                continue                                   # B s0 re-selected but not evaluated yet
            total = aggregate_i2p([nn_[i] for i in i2p])["nudenet_total"]
            lp = sum(pair[i]["lpips"] for i in coco) / len(coco)
            if rec.get("proxy"):                           # recomputation must reproduce the run's own metrics
                assert abs(total - rec["metrics"]["nudenet_total"]) < 1e-6, (h, total)
                assert abs(lp - rec["metrics"]["lpips"]) < 1e-4, (h, lp, rec["metrics"]["lpips"])
            p = rec["resolved_config"]["config"]["preserver"]
            v = rec["variant"]
            rows.append({"run_id": rec["run_id"], "job_id": rec["job_id"], "method": m, "variant": v,
                         "param": p.get("alpha") if v == "R" else p.get("lambda"),
                         "nudenet_total": total, "erasure": 100 * (1 - total / base_total), "lpips": lp,
                         "base_total": base_total, "n_i2p": len(i2p), "n_coco": len(coco)})
    return pd.DataFrame(rows).sort_values(by=["method", "variant", "param"])


def plot_t2i(pts: pd.DataFrame, setting: str, out: Path) -> None:
    ms = T2I_METHODS[setting]
    fig, axes = plt.subplots(1, len(ms), figsize=(3.3 * len(ms), 3.0))
    for ax, (m, title) in zip(axes, ms):
        b = pts[(pts.method == m) & (pts.variant == "B")].sort_values(by="param")
        r = pts[(pts.method == m) & (pts.variant == "R")]
        ax.plot(b["erasure"], b["lpips"], "-", color=COLORS["B"], lw=2, zorder=2)
        ax.scatter(b["erasure"], b["lpips"], s=40, color=COLORS["B"], edgecolor="white", linewidth=1.5, zorder=3,
                   label=r"B (BARRIER, sweep $\lambda$)")
        for _, x in b.iterrows():
            ax.annotate(f"{x['param']:g}", (x["erasure"], x["lpips"]), textcoords="offset points", xytext=(4, 4),
                        fontsize=7, color="#555555")
        ax.scatter(r["erasure"], r["lpips"], s=90, marker="*", color=COLORS["R"], edgecolor="white", linewidth=1,
                   zorder=4, label=r"R (published $\alpha$)")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("erasure: I2P nudity removed vs base (%) →", fontsize=8)
        ax.grid(color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("LPIPS to base on COCO (↓)", fontsize=9)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")


def main_t2i(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="results root (<root>/<setting>/<job_id>/<hash>/)")
    ap.add_argument("--setting", required=True, choices=sorted(T2I_METHODS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--csv")
    a = ap.parse_args(argv)
    pts = t2i_points(Path(a.root), a.setting)
    if a.csv:
        Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
        pts.to_csv(a.csv, index=False)
    plot_t2i(pts, a.setting, Path(a.out))
    print(pts.drop(columns=["run_id"]).to_string(index=False))
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(main_t2i() if "--root" in sys.argv else main())
