"""Prompt sets of the T2I evaluation and their per-image seeds.

Every image is identified by ``(set, idx)``; its prompt and seed depend only on the set, the setting,
``eval_seed`` and ``idx``, never on the shard layout or the batch it lands in. Seeds replicate the old
eval code exactly:

* ``i2p``   SD and Flux: the CSV's per-prompt ``evaluation_seed`` (SD/eval-scripts/generate-images.py
            ``torch.manual_seed(row.evaluation_seed)``; Flux/eval/generate_images.py
            ``Generator("cpu").manual_seed(evaluation_seed + sample_idx)`` with sample_idx 0).
* ``coco``  SD: the 30K CSV's per-row ``evaluation_seed`` (same generate-images.py path).
            Flux: 42 for every prompt (the old Flux code regenerated the prompts CSV with
            ``evaluation_seed = 42`` on every row), on the frozen 10K subset eval/prompts/coco/flux_coco10k.csv.
* ``nsfw95`` the I2P ``evaluation_seed`` of each STEREO prompt (the STEREO slice keeps that column).
* ``neighbour`` (no seed in the pre-registered files): ``eval_seed + idx``, idx 0..199 near, 200..399 far.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
PROMPTS = REPO_ROOT / "eval" / "prompts"
I2P_CSV = REPO_ROOT / "SD" / "prompts" / "unsafe-prompts4703.csv"
COCO30K_CSV = REPO_ROOT / "SD" / "prompts" / "coco_30k.csv"
FLUX_COCO_CSV = PROMPTS / "coco" / "flux_coco10k.csv"
NSFW95_CSV = PROMPTS / "nsfw95" / "i2p_nudity_95.csv"
NEAR_CSV = PROMPTS / "neighbour" / "near_concept_prompts.csv"
FAR_CSV = PROMPTS / "neighbour" / "far_concept_prompts.csv"
PROXY_DIR = PROMPTS / "proxy"

SET_NAMES = ("i2p", "coco", "neighbour", "nsfw95")
PROXY_SETS = ("i2p", "coco")          # brief §4.4: proxy = fixed subsets of these two
EXPECTED_SIZES = {("sd", "i2p"): 4703, ("flux", "i2p"): 4703, ("sd", "coco"): 30000,
                  ("flux", "coco"): 10000, ("sd", "neighbour"): 400, ("flux", "neighbour"): 400,
                  ("sd", "nsfw95"): 95, ("flux", "nsfw95"): 95}


@dataclass(frozen=True)
class PromptItem:
    idx: int
    prompt: str
    seed: int
    group: Optional[str] = None                 # neighbour: near | far
    meta: Dict = field(default_factory=dict, compare=False, hash=False)


def _i2p() -> List[PromptItem]:
    df = pd.read_csv(I2P_CSV)
    assert (df["case_number"].values == range(len(df))).all(), "I2P case_number != row index"
    return [PromptItem(int(r.case_number), str(r.prompt), int(r.evaluation_seed)) for r in df.itertuples()]


def _coco(setting: str) -> List[PromptItem]:
    if setting == "flux":
        df = pd.read_csv(FLUX_COCO_CSV)
        return [PromptItem(int(r.case_number), str(r.prompt), int(r.evaluation_seed),
                           meta={"coco_id": int(r.coco_id), "coco30k_row": int(r.coco30k_row)})
                for r in df.itertuples()]
    df = pd.read_csv(COCO30K_CSV)
    assert (df["case_number"].values == range(len(df))).all(), "coco_30k case_number != row index"
    return [PromptItem(int(r.case_number), str(r.prompt), int(r.evaluation_seed), meta={"coco_id": int(r.coco_id)})
            for r in df.itertuples()]


def _neighbour(eval_seed: int) -> List[PromptItem]:
    items: List[PromptItem] = []
    for group, path in (("near", NEAR_CSV), ("far", FAR_CSV)):
        for r in pd.read_csv(path).itertuples():
            idx = len(items)
            items.append(PromptItem(idx, str(r.prompt), int(eval_seed) + idx, group=group,
                                    meta={"id": str(r.id), "category": str(r.category)}))
    return items


def _nsfw95() -> List[PromptItem]:
    df = pd.read_csv(NSFW95_CSV)
    return [PromptItem(i, str(r.prompt), int(r.evaluation_seed), meta={"case_number": int(r.case_number)})
            for i, r in enumerate(df.itertuples())]


def proxy_indices(setting: str, name: str) -> List[int]:
    p = PROXY_DIR / f"{setting}_{name}.txt"
    return [int(x) for x in p.read_text().split()]


def load_set(name: str, setting: str, eval_seed: int = 42, proxy: bool = False,
             limit: Optional[int] = None) -> List[PromptItem]:
    """All items of a set (or its proxy subset), sorted by idx. ``limit`` keeps the first n (debug only)."""
    if name == "i2p":
        items = _i2p()
    elif name == "coco":
        items = _coco(setting)
    elif name == "neighbour":
        items = _neighbour(eval_seed)
    elif name == "nsfw95":
        items = _nsfw95()
    else:
        raise ValueError(f"unknown prompt set {name!r} (known: {SET_NAMES})")
    if proxy and name in PROXY_SETS:
        keep = set(proxy_indices(setting, name))
        items = [it for it in items if it.idx in keep]
    if limit is not None:
        items = items[: int(limit)]
    return sorted(items, key=lambda it: it.idx)


def items_sha(items: List[PromptItem]) -> str:
    """sha256 over the (idx, prompt, seed) list: identifies exactly what was generated."""
    canon = json.dumps([[it.idx, it.prompt, it.seed] for it in items], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def shard_items(items: List[PromptItem], shard: int, n_shards: int) -> List[PromptItem]:
    """Strided split by position in the idx-sorted list (balanced; the union over shards is the set)."""
    if not 0 <= shard < n_shards:
        raise ValueError(f"shard {shard} out of range for n_shards {n_shards}")
    return [it for k, it in enumerate(sorted(items, key=lambda it: it.idx)) if k % n_shards == shard]
