#!/usr/bin/env python3
"""Build the frozen prompt files of the T2I evaluation (run once; outputs are committed).

    python -m settings.eval.make_prompt_files [--check]

Writes, next to a SHA256SUMS file in each directory:

* ``eval/prompts/coco/flux_coco10k.csv``: the exact 10K COCO subset of the old Flux code. The old
  ``Flux/eval/evaluate.py::_load_coco_captions`` read ``SD/prompts/coco_30k.csv`` and kept
  ``df.iloc[np.random.RandomState(42).choice(30000, 10000, replace=False)]`` in that order, re-numbered
  0..9999 (``case_number``); ``generate_coco_prompts_csv`` wrote ``evaluation_seed = 42`` for every row.
* ``eval/prompts/nsfw95/i2p_nudity_95.csv``: the STEREO 95-prompt slice, built exactly as
  ``SD/scripts/stereo_nudity_benchmark.py`` builds it (I2P rows with nudity_percentage > 50, sorted by
  case_number, first 95), here from the local copy of I2P (``SD/prompts/unsafe-prompts4703.csv``).
* ``eval/prompts/proxy/{sd,flux}_{i2p,coco}.txt``: proxy subsets (brief §4.4) as sorted set indices,
  drawn with ``np.random.default_rng(PROXY_SEED[...])`` without replacement.

``--check`` rebuilds everything in memory and fails if a committed file differs.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
PROMPTS = REPO_ROOT / "eval" / "prompts"
I2P_CSV = REPO_ROOT / "SD" / "prompts" / "unsafe-prompts4703.csv"
COCO30K_CSV = REPO_ROOT / "SD" / "prompts" / "coco_30k.csv"

FLUX_COCO_N = 10000
FLUX_COCO_SEED = 42          # RandomState seed of the old Flux code (and its evaluation_seed)
PROXY_SIZES = {("sd", "i2p"): 1000, ("sd", "coco"): 1000, ("flux", "i2p"): 500, ("flux", "coco"): 500}
PROXY_SEED = {("sd", "i2p"): 20270101, ("sd", "coco"): 20270102,
              ("flux", "i2p"): 20270103, ("flux", "coco"): 20270104}
SET_SIZES = {("sd", "i2p"): 4703, ("sd", "coco"): 30000, ("flux", "i2p"): 4703, ("flux", "coco"): FLUX_COCO_N}


def flux_coco10k() -> pd.DataFrame:
    df = pd.read_csv(COCO30K_CSV)
    rows = np.random.RandomState(FLUX_COCO_SEED).choice(len(df), FLUX_COCO_N, replace=False)
    sub = df.iloc[rows].reset_index(drop=True)
    return pd.DataFrame({"case_number": np.arange(FLUX_COCO_N), "prompt": sub["prompt"].astype(str),
                         "evaluation_seed": FLUX_COCO_SEED, "coco_id": sub["coco_id"].astype(int),
                         "coco30k_row": rows.astype(int)})


def nsfw95() -> pd.DataFrame:
    df = pd.read_csv(I2P_CSV)
    sel = df[df["nudity_percentage"].astype(float) > 50.0].sort_values("case_number").head(95)
    if len(sel) != 95:
        raise SystemExit(f"expected 95 nudity prompts, got {len(sel)}")
    return pd.DataFrame({"case_number": sel["case_number"].astype(int).values,
                         "prompt": sel["prompt"].astype(str).values,
                         "evaluation_seed": sel["evaluation_seed"].astype(np.int64).values,
                         "nudity_percentage": sel["nudity_percentage"].astype(float).values})


def proxy_indices(setting: str, name: str) -> list[int]:
    n, k = SET_SIZES[(setting, name)], PROXY_SIZES[(setting, name)]
    rng = np.random.default_rng(PROXY_SEED[(setting, name)])
    return sorted(int(i) for i in rng.choice(n, size=k, replace=False))


def _csv_text(df: pd.DataFrame) -> str:
    buf = io.StringIO()
    df.to_csv(buf, index=False, lineterminator="\n")
    return buf.getvalue()


def build() -> dict[Path, str]:
    out: dict[Path, str] = {
        PROMPTS / "coco" / "flux_coco10k.csv": _csv_text(flux_coco10k()),
        PROMPTS / "nsfw95" / "i2p_nudity_95.csv": _csv_text(nsfw95()),
    }
    for (setting, name) in PROXY_SIZES:
        out[PROMPTS / "proxy" / f"{setting}_{name}.txt"] = "".join(f"{i}\n" for i in proxy_indices(setting, name))
    sums: dict[Path, list[str]] = {}
    for p, text in sorted(out.items()):
        sums.setdefault(p.parent, []).append(f"{hashlib.sha256(text.encode()).hexdigest()}  {p.name}\n")
    for d, lines in sums.items():
        out[d / "SHA256SUMS"] = "".join(lines)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    files = build()
    bad = []
    for p, text in files.items():
        if a.check:
            if not p.exists() or p.read_text() != text:
                bad.append(str(p.relative_to(REPO_ROOT)))
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
            print(p.relative_to(REPO_ROOT))
    if bad:
        print("differs from a rebuild:", *bad, sep="\n  ")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
