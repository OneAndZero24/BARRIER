"""COCO FID, numerically equivalent to the old ``SD/pipeline.py::compute_fid_coco`` (torchmetrics, 2048-d).

What is reused verbatim from the old code (SD/pipeline.py, identical in Flux/eval/evaluate.py):

* image transform ``_fid_transform``: Resize(image_size, bicubic) -> CenterCrop -> convert("RGB") -> ToTensor,
  then ``(x * 255).clamp(0, 255).to(torch.uint8)`` (truncation, not rounding), for real and generated images;
* the feature extractor: ``torchmetrics.image.fid.FrechetInceptionDistance(feature=2048).inception``;
* the statistics: float64 running sum and X^T X, mean = sum/n, cov = (X^T X - n mu^T mu)/(n-1), and
  ``torchmetrics.image.fid._compute_fid``; the result is cast to the feature dtype (float32) as
  ``FrechetInceptionDistance.compute`` does.

What changes: features are extracted per image chunk on the GPU, stored per index (so any shard layout
gives the same set), and the statistics are formed in the merge in idx order. The real-set statistics are
computed once and cached under ``<cache_dir>/fid_ref/<key>.npz``, key = sha256 of the reference spec
(source + exact file/row list + transform + feature dim). tests/test_fid_equivalence_torchmetrics.py checks
the equivalence on tiny folders.

Reference sets (``coco_ref`` in the setting config), defaults replicate the old configs:

* SD (``pipeline_nsfw_eval_coco30k.yaml``): HF ``sayakpaul/coco-30-val-2014`` split train, all rows
  (the old code drew ``RandomState(42).choice(30000, 30000)``, a permutation: same set).
* Flux (``pipeline_nsfw_10k.yaml``, coco_images_dir null -> HF fallback): the same HF dataset, rows
  ``RandomState(42).choice(30000, 10000, replace=False)`` (= ``coco30k_row`` of flux_coco10k.csv).
* ``{"source": "dir", "path": ..., "files": [...]}``: a local image folder (old ``coco_images_dir`` branch).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch

log = logging.getLogger(__name__)

TRANSFORM_ID = "resize{size}-bicubic|centercrop{size}|rgb|totensor|x255-clamp-uint8trunc"
FID_FEATURE = 2048


# --------------------------------------------------------------------------- preprocessing (old code)
def fid_transform(image_size: int):
    """== SD/pipeline.py::_fid_transform (and Flux/eval/evaluate.py::_fid_transform)."""
    import torchvision.transforms as transforms
    return transforms.Compose([
        transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.Lambda(lambda img: img.convert("RGB")),
        transforms.ToTensor(),
    ])


def to_uint8(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    """== the batch conversion of SD/pipeline.py::_update_fid_from_paths."""
    return (torch.stack(list(tensors)) * 255).clamp(0, 255).to(torch.uint8)


def make_inception(feature: int = FID_FEATURE, device: str | torch.device = "cpu") -> torch.nn.Module:
    """The exact torchmetrics feature extractor the old ``FID(feature=2048)`` used."""
    from torchmetrics.image.fid import FrechetInceptionDistance
    return FrechetInceptionDistance(feature=feature).inception.to(device).eval()


@torch.no_grad()
def extract_features(inception: Callable, images: Iterable, image_size: int,
                     device: str | torch.device = "cpu", batch_size: int = 64) -> np.ndarray:
    """images: PIL images (or paths). Returns float32 [N, D] (torchmetrics casts these to float64)."""
    from PIL import Image
    tf = fid_transform(image_size)
    out: List[np.ndarray] = []
    buf: List[torch.Tensor] = []

    def flush():
        if buf:
            feats = inception(to_uint8(buf).to(device))
            out.append(feats.reshape(len(buf), -1).float().cpu().numpy())
            buf.clear()

    for im in images:
        if isinstance(im, (str, os.PathLike)):
            im = Image.open(im)
        buf.append(tf(im))
        if len(buf) >= batch_size:
            flush()
    flush()
    return np.concatenate(out, 0) if out else np.zeros((0, 0), np.float32)


# --------------------------------------------------------------------------- statistics (torchmetrics math)
class FeatureStats:
    """float64 sum / X^T X / n, exactly the states of torchmetrics' FrechetInceptionDistance."""

    def __init__(self, feat_sum: torch.Tensor, cov_sum: torch.Tensor, n: int):
        self.sum, self.cov_sum, self.n = feat_sum.double(), cov_sum.double(), int(n)

    @classmethod
    def from_features(cls, feats: np.ndarray | torch.Tensor) -> "FeatureStats":
        f = torch.as_tensor(np.asarray(feats)).double()
        return cls(f.sum(dim=0), f.t().mm(f), f.shape[0])

    def mean_cov(self):
        mean = (self.sum / self.n).unsqueeze(0)
        cov = (self.cov_sum - self.n * mean.t().mm(mean)) / (self.n - 1)
        return mean.squeeze(0), cov

    def save(self, path: Path, meta: dict) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
        np.savez(tmp, sum=self.sum.numpy(), cov_sum=self.cov_sum.numpy(), n=np.int64(self.n),
                 meta=np.array(json.dumps(meta, sort_keys=True)))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> "FeatureStats":
        z = np.load(path, allow_pickle=False)
        return cls(torch.from_numpy(z["sum"]), torch.from_numpy(z["cov_sum"]), int(z["n"]))


def fid_from_stats(real: FeatureStats, fake: FeatureStats, out_dtype=torch.float32) -> float:
    from torchmetrics.image.fid import _compute_fid
    if real.n < 2 or fake.n < 2:
        raise ValueError("FID needs at least 2 real and 2 fake samples")
    mr, cr = real.mean_cov()
    mf, cf = fake.mean_cov()
    return float(_compute_fid(mr, cr, mf, cf).to(out_dtype))


# --------------------------------------------------------------------------- reference sets + cache
def _hf_rows(rows, n_total: int) -> List[int]:
    if rows in (None, "all"):
        return list(range(n_total))
    if isinstance(rows, dict) and "random_state_choice" in rows:      # old-code subset draw
        rc = rows["random_state_choice"]
        return [int(i) for i in np.random.RandomState(int(rc["seed"])).choice(n_total, int(rc["n"]), replace=False)]
    return [int(i) for i in rows]


def resolve_ref_spec(spec: dict, n_total: Optional[int] = None) -> dict:
    """Canonical, fully explicit spec (sorted file list / row list) used for the cache key."""
    spec = dict(spec)
    src = spec.get("source", "hf")
    if src == "dir":
        root = Path(spec["path"])
        files = spec.get("files")
        if files is None:
            files = sorted(str(p.relative_to(root)) for ext in ("png", "jpg", "jpeg") for p in root.rglob(f"*.{ext}"))
        return {"source": "dir", "path": str(root), "files": sorted(str(f) for f in files)}
    if src == "hf":
        if n_total is None:
            raise ValueError("resolve_ref_spec(hf) needs the dataset length")
        return {"source": "hf", "dataset": spec.get("dataset", "sayakpaul/coco-30-val-2014"),
                "split": spec.get("split", "train"), "rows": sorted(_hf_rows(spec.get("rows"), n_total))}
    raise ValueError(f"unknown coco_ref source {src!r}")


def ref_key(resolved: dict, image_size: int, feature: int = FID_FEATURE) -> str:
    ident = {k: v for k, v in resolved.items() if k != "path"}  # the list, not where it is mounted
    ident.update(transform=TRANSFORM_ID.format(size=image_size), feature=int(feature))
    return hashlib.sha256(json.dumps(ident, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:20]


def _load_hf(spec: dict):
    from datasets import load_dataset
    return load_dataset(spec.get("dataset", "sayakpaul/coco-30-val-2014"), split=spec.get("split", "train"))


def reference_stats(spec: dict, cache_dir: Path | str, image_size: int, inception: Optional[Callable] = None,
                    device: str | torch.device = "cpu", batch_size: int = 64,
                    feature: int = FID_FEATURE) -> tuple[FeatureStats, str]:
    """Real-set statistics, computed once per reference list and cached. Returns (stats, key)."""
    ds = None
    if spec.get("source", "hf") == "hf":
        ds = _load_hf(spec)
        resolved = resolve_ref_spec(spec, n_total=len(ds))
    else:
        resolved = resolve_ref_spec(spec)
    key = ref_key(resolved, image_size, feature)
    path = Path(cache_dir) / "fid_ref" / f"{key}.npz"
    if path.exists():
        log.info(f"FID reference stats: cache hit {path}")
        return FeatureStats.load(path), key
    inception = inception or make_inception(feature, device)
    if resolved["source"] == "dir":
        root = Path(resolved["path"])
        images = (root / f for f in resolved["files"])
    else:
        images = (ds[i]["image"] for i in resolved["rows"])
    log.info(f"FID reference stats: computing {key} ({len(resolved.get('files') or resolved.get('rows'))} images)")
    feats = extract_features(inception, images, image_size, device=device, batch_size=batch_size)
    stats = FeatureStats.from_features(feats)
    stats.save(path, {"key": key, "spec": {k: v for k, v in resolved.items() if k not in ("files", "rows")},
                      "n": stats.n, "list_sha256": hashlib.sha256(json.dumps(
                          resolved.get("files") or resolved.get("rows")).encode()).hexdigest(),
                      "transform": TRANSFORM_ID.format(size=image_size), "feature": feature})
    (path.parent / f"{key}.list.json").write_text(json.dumps(resolved))
    return stats, key
