"""The new sharded/batched COCO-FID path equals the old SD/pipeline.py::compute_fid_coco (torchmetrics).

CPU only, no downloads: torchmetrics' Inception (``NoTrainInceptionV3``, which needs torch-fidelity and the
FID weights) is replaced by a deterministic 2048-d stand-in in BOTH paths; everything else is the real code:
the old function end to end (transform, uint8 truncation, FrechetInceptionDistance states and compute) and
the new one (settings.eval.fid reference cache + per-index feature chunks written by 3 shards + merge).
More than 2048 images per side keep both covariances full rank, so the comparison is well conditioned.
"""
import importlib.util
import sys

import numpy as np
import pytest
import torch
from PIL import Image

import torchmetrics.image
import torchmetrics.image.fid as tm_fid

from t2i_helpers import ROOT, StubInception

N = 2100


@pytest.fixture
def stub_inception(monkeypatch):
    monkeypatch.setattr(tm_fid, "_TORCH_FIDELITY_AVAILABLE", True)
    monkeypatch.setattr(tm_fid, "NoTrainInceptionV3", StubInception)
    # torchmetrics.image only re-exports the metric when torch-fidelity is installed (it is on the clusters)
    monkeypatch.setattr(torchmetrics.image, "FrechetInceptionDistance", tm_fid.FrechetInceptionDistance, raising=False)


@pytest.fixture(scope="module")
def folders(tmp_path_factory):
    rng = np.random.default_rng(0)
    real, fake = tmp_path_factory.mktemp("real"), tmp_path_factory.mktemp("fake")
    for i in range(N):   # real: odd sizes (resize + center crop path); fake: 32x32 like generated images
        Image.fromarray(rng.integers(0, 256, (40, 48, 3), dtype=np.uint8)).save(real / f"COCO_val2014_{i:012d}.jpg",
                                                                                quality=95)
        x = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
        x[:, :, 0] = np.clip(x[:, :, 0].astype(int) + 40, 0, 255)   # shifted distribution
        Image.fromarray(x).save(fake / f"{i}.png")
    return real, fake


def _old_pipeline():
    spec = importlib.util.spec_from_file_location("old_sd_pipeline", ROOT / "SD" / "pipeline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fid_new_path_equals_old_pipeline(stub_inception, folders, tmp_path, monkeypatch):
    from settings.eval import fid as F
    from settings.eval.pipeline import PartStore
    from settings.eval.sets import PromptItem, shard_items

    real, fake = folders
    monkeypatch.setenv("CACHE_ROOT", str(tmp_path / "hf_cache"))   # SD/pipeline.py imports setup_cache
    old = _old_pipeline().compute_fid_coco(str(fake), coco_images_dir=str(real), image_size=32, n=N,
                                           feature=2048, batch_size=64)
    assert old is not None and old > 0

    inception = F.make_inception(2048, "cpu")
    assert isinstance(inception, StubInception)
    ref_stats, key = F.reference_stats({"source": "dir", "path": str(real)}, tmp_path / "cache", 32,
                                       inception=inception, batch_size=50)
    # generated side: 3 shards write per-index feature chunks, the merge stacks them in idx order
    items = [PromptItem(i, "", 0) for i in range(N)]
    store = PartStore(tmp_path / "parts" / "coco" / "inception")
    for s in range(3):
        mine = shard_items(items, s, 3)
        for k in range(0, len(mine), 37):
            chunk = [it.idx for it in mine[k:k + 37]]
            store.write(chunk, F.extract_features(inception, [fake / f"{i}.png" for i in chunk], 32, batch_size=16))
    recs = store.load()
    feats = np.stack([recs[i] for i in range(N)])
    new = F.fid_from_stats(ref_stats, F.FeatureStats.from_features(feats))
    print(f"FID old={old!r} new={new!r} diff={abs(new - old):.3e}")
    assert abs(new - old) < 1e-6, (new, old)

    # cache: hit on the same list, new key when the list changes
    again, key2 = F.reference_stats({"source": "dir", "path": str(real)}, tmp_path / "cache", 32, inception=None)
    assert key2 == key and torch.equal(again.cov_sum, ref_stats.cov_sum)
    files = sorted(p.name for p in real.iterdir())[:-1]
    _, key3 = F.reference_stats({"source": "dir", "path": str(real), "files": files}, tmp_path / "cache", 32,
                                inception=inception)
    assert key3 != key


def test_stats_match_torchmetrics_states(stub_inception, folders):
    """FeatureStats == FrechetInceptionDistance's float64 states on the same images."""
    from settings.eval import fid as F
    real, _ = folders
    paths = sorted(real.iterdir())[:300]
    m = tm_fid.FrechetInceptionDistance(feature=2048)
    tf = F.fid_transform(32)
    for k in range(0, len(paths), 64):
        m.update(F.to_uint8([tf(Image.open(p)) for p in paths[k:k + 64]]), real=True)
    st = F.FeatureStats.from_features(F.extract_features(F.make_inception(), paths, 32, batch_size=7))
    assert st.n == int(m.real_features_num_samples)
    assert torch.allclose(st.sum, m.real_features_sum, rtol=0, atol=1e-9)
    assert torch.allclose(st.cov_sum, m.real_features_cov_sum, rtol=0, atol=1e-9)
