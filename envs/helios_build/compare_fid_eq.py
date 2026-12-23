"""Summarise the FID equivalence artifacts (Athena TF-GPU vs Helios TF-CPU) as a markdown table.

    python compare_fid_eq.py EQ_DIR      # EQ_DIR/{athena,helios}/{feats_*.npz,fid_*.json,old_*.json}
"""
import json
import sys
from pathlib import Path

import numpy as np

d = Path(sys.argv[1])
print("| folder | n | max abs pool3 diff | mean abs pool3 diff | FID Athena TF-GPU (FID-only) | FID Athena paper path | "
      "FID Helios TF-CPU | abs dFID (Helios - Athena) | equal at 2 dp |")
print("|---|---|---|---|---|---|---|---|---|")
for name in ("ref", "bench", "real_test_c123", "real_test_c789", "train45k"):
    fa, fh = d / "athena" / f"feats_{name}.npz", d / "helios" / f"feats_{name}.npz"
    n = mx = mn = "–"
    if fa.exists() and fh.exists():
        a, h = np.load(fa), np.load(fh)
        assert list(a["names"]) == list(h["names"])
        diff = np.abs(a["pool3"].astype(np.float64) - h["pool3"].astype(np.float64))
        n, mx, mn = len(a["names"]), f"{diff.max():.2e}", f"{diff.mean():.2e}"
    def fid(side, kind="fid"):
        p = d / side / f"{kind}_{name}.json"
        return json.loads(p.read_text())["fid"] if p.exists() else None
    A, O, H = fid("athena"), fid("athena", "old"), fid("helios")
    f = lambda x: "–" if x is None else f"{x:.6f}"
    dd = "–" if A is None or H is None else f"{abs(H - A):.2e}"
    eq = "–" if A is None or H is None else ("yes" if f"{A:.2f}" == f"{H:.2f}" else "NO")
    print(f"| {name} | {n} | {mx} | {mn} | {f(A)} | {f(O)} | {f(H)} | {dd} | {eq} |")
