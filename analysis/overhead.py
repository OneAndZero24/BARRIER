#!/usr/bin/env python3
"""Training-overhead figure data: s/step, peak memory, setup and train wall per (setting, variant).

Thin CLI over ``exp.tables.overhead_summary``, which uses the same run selection as the ``overhead`` table
of exp/tables.yaml: non-proxy, deduplicated, kind main, all methods and seeds. It adds std, n and the
ratio to variant R of the same setting.

    python -m analysis.overhead --parquet results/all.parquet
    python -m analysis.overhead --results_root <root> [<root2> ...]      # collects results.json directly
Output: paper/figdata/overhead.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis._common import FIGDATA  # noqa: E402


def main(argv: Optional[List[str]] = None) -> int:
    import pandas as pd
    from exp.collect import DEFAULT_OUT, collect
    from exp.results_io import atomic_write_text
    from exp.tables import overhead_summary
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", default=str(DEFAULT_OUT))
    ap.add_argument("--results_root", nargs="*", default=[])
    ap.add_argument("--kinds", nargs="+", default=["main"])
    ap.add_argument("--out", default=str(FIGDATA / "overhead.csv"))
    a = ap.parse_args(argv)
    if a.results_root:
        df = collect(a.results_root)
    else:
        df = pd.read_parquet(a.parquet) if Path(a.parquet).exists() else pd.DataFrame()
    out = overhead_summary(df, tuple(a.kinds))
    atomic_write_text(a.out, out.to_csv(index=False))
    print(out.to_string(index=False) if not out.empty else "(no runs)")
    print(f"[overhead] -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
