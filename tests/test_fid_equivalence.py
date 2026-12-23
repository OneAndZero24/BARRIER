"""DDPM FID (guided-diffusion TF evaluator): Helios TF-CPU (aarch64) vs Athena TF-GPU (x86_64), and the FID-only
cached path (settings/eval/fid_backend.py) vs the paper path (DDPM/pipeline.py::compute_fid_reference).

Numbers and procedure: docs/icml2027/FID_EQUIVALENCE.md. Acceptance (brief): |dFID| <= 0.005 and identical at 2 decimals.

* ``test_cross_cluster_*`` / ``test_tf32_*`` read the artifacts both clusters wrote (``envs/helios_build/
  athena_fid_eq.sbatch``, ``athena_fid_tf32.sbatch``, ``smoke_ddpm_fid.sbatch``, ``ddpm_fix_merge.sh``):
  ``$BARRIER_FID_EQ_DIR/{helios,athena_fp32,athena}/{feats_<name>.npz, fid_<name>.json, old_<name>.json}``.
  numpy only; skipped when the directory is not set/present (CPU-only machines without the artifacts).
* ``test_fid_only_path_matches_compute_fid_reference`` needs TensorFlow + the Inception graph
  (``BARRIER_TF_INCEPTION_PB`` or ``$SCRATCH/assets/tf_fid/``); skipped otherwise.
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest


TOL = 0.005
FOLDERS = ("bench", "real_test_c123", "real_test_c789")
EQ_DIR = os.environ.get("BARRIER_FID_EQ_DIR")
# subdirs of $BARRIER_FID_EQ_DIR: helios = TF 2.20 CPU (aarch64); athena_fp32 = TF 2.12 A100 with TF32 off (what
# settings/eval/fid_backend.py now does); athena = TF 2.12 A100 with the TF default (TF32 on, the paper-era path).
NEW, REF, REF_TF32 = "helios", "athena_fp32", "athena"


def _eq_dir(*subs) -> Path:
    if not EQ_DIR or not all((Path(EQ_DIR) / s).is_dir() for s in subs):
        pytest.skip(f"BARRIER_FID_EQ_DIR with {subs} artifacts not available")
    return Path(EQ_DIR)


def _fid(d: Path, side: str, kind: str, name: str):
    p = d / side / f"{kind}_{name}.json"
    if not p.exists():
        pytest.skip(f"{p} missing")
    return json.loads(p.read_text())["fid"]


def _feats(path: Path):
    z = np.load(path)
    return [str(n) for n in z["names"]], z["pool3"].astype(np.float64)


@pytest.mark.parametrize("name", ("ref",) + FOLDERS)
def test_cross_cluster_pool3_features(name):
    d = _eq_dir(NEW, REF)
    a, h = d / REF / f"feats_{name}.npz", d / NEW / f"feats_{name}.npz"
    if not (a.exists() and h.exists()):
        pytest.skip(f"features for {name} missing")
    na, fa = _feats(a)
    nh, fh = _feats(h)
    assert na == nh, "different file lists"
    assert fa.shape == fh.shape and fa.shape[1] == 2048
    # fp32 on both sides: only accumulation-order rounding (measured max 1.9e-5; TF32 on the A100 gives 3e-2)
    assert float(np.max(np.abs(fa - fh))) < 1e-4


@pytest.mark.parametrize("name", FOLDERS + ("train45k",))
def test_cross_cluster_fid(name):
    d = _eq_dir(NEW, REF)
    fa, fh = _fid(d, REF, "fid", name), _fid(d, NEW, "fid", name)
    assert abs(fa - fh) <= TOL, (fa, fh)
    assert f"{fa:.2f}" == f"{fh:.2f}", (fa, fh)


def test_tf32_default_at_protocol_size():
    """The paper-era Athena path (TF32 on) vs Helios at the protocol's 45k samples: within the bar too."""
    d = _eq_dir(NEW, REF_TF32)
    fa, fh = _fid(d, REF_TF32, "fid", "train45k"), _fid(d, NEW, "fid", "train45k")
    assert abs(fa - fh) <= TOL and f"{fa:.2f}" == f"{fh:.2f}", (fa, fh)


@pytest.mark.parametrize("name", FOLDERS)
def test_fid_only_matches_paper_path_on_athena(name):
    """Same GPU, fp32: the FID-only cached path == compute_fid_reference (which also computes IS/sFID/P/R)."""
    d = _eq_dir(REF)
    fn, fo = _fid(d, REF, "fid", name), _fid(d, REF, "old", name)
    assert abs(fn - fo) <= 1e-4, (fn, fo)


def _tf_or_skip():
    pytest.importorskip("tensorflow")
    pytest.importorskip("cv2")
    from settings.eval import fid_backend
    pb = fid_backend.default_pb()
    if not pb or not os.path.exists(pb):
        pytest.skip("Inception graph (BARRIER_TF_INCEPTION_PB) not available; no download in tests")
    return fid_backend, pb


def test_fid_only_path_matches_compute_fid_reference(tmp_path, monkeypatch):
    fid_backend, pb = _tf_or_skip()
    import cv2
    rng = np.random.default_rng(0)
    for sub, shift in (("ref", 0), ("smp", 40)):
        (tmp_path / sub).mkdir()
        for i in range(80):
            x = np.clip(rng.normal(128 + shift, 50, (32, 32, 3)), 0, 255).astype(np.uint8)
            cv2.imwrite(str(tmp_path / sub / f"{i:03d}.png"), x)
    monkeypatch.chdir(tmp_path)  # the evaluator resolves INCEPTION_V3_PATH against the CWD; fid_backend makes it absolute
    monkeypatch.setenv("BARRIER_TF_INCEPTION_PB", pb)
    inc = fid_backend.TFInception(pb)
    res = fid_backend.compute_fid(str(tmp_path / "ref"), str(tmp_path / "smp"), str(tmp_path / "cache"), inc=inc)
    res2 = fid_backend.compute_fid(str(tmp_path / "ref"), str(tmp_path / "smp"), str(tmp_path / "cache"), inc=inc)
    assert not res["ref_cached"] and res2["ref_cached"]
    assert res2["fid"] == pytest.approx(res["fid"], abs=1e-9)
    # paper path, unchanged code (pool3 + spatial, IS, sFID, P/R), same process and device
    import evaluator as E
    ref_arr, smp_arr = E.read_images_folder(str(tmp_path / "ref")), E.read_images_folder(str(tmp_path / "smp"))
    ref_stats, _ = inc.ev.read_statistics(inc.ev.read_activations(ref_arr))
    smp_stats, _ = inc.ev.read_statistics(inc.ev.read_activations(smp_arr))
    old = float(smp_stats.frechet_distance(ref_stats))
    inc.close()
    assert res["fid"] == pytest.approx(old, abs=1e-3)


def test_folder_hash_changes_with_content(tmp_path):
    from settings.eval import fid_backend
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.png").write_bytes(b"1")
    h1 = fid_backend.folder_hash(str(tmp_path / "a"))
    (tmp_path / "a" / "x.png").write_bytes(b"2")
    h2 = fid_backend.folder_hash(str(tmp_path / "a"))
    (tmp_path / "a" / "notes.txt").write_text("ignored")
    assert h1 != h2 and fid_backend.folder_hash(str(tmp_path / "a")) == h2
