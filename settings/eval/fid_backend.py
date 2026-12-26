"""DDPM FID backend: the guided-diffusion TF Inception evaluator (``DDPM/evaluator.py``), FID only, with cached
reference statistics. Runs on any TensorFlow build (Athena: TF 2.12 GPU, x86_64; Helios: TF 2.20 CPU, aarch64).

Same code path as ``DDPM/pipeline.py::compute_fid_reference`` for the number the paper reports:
``Evaluator`` graph (``classify_image_graph_def.pb``, ``pool_3:0``), images read with ``cv2.imread`` (BGR, as the
evaluator does), batches of 64, ``Evaluator.compute_statistics`` (mean, ``np.cov``) and
``FIDStatistics.frechet_distance``. Differences: only ``pool_3`` is fetched (no spatial features, sFID, IS,
precision/recall), files are read in sorted order (FID is order-invariant up to float rounding), and the
reference statistics are cached in ``<cache_dir>/tf_fid_ref/<key>.npz``, key = sha256 of the reference folder
(sorted file names + file bytes) + the Inception graph sha256 + the feature name.

    python -m settings.eval.fid_backend fid --ref_dir REF --sample_dir S [--cache_dir C] [--out res.json]
    python -m settings.eval.fid_backend features --dir D --out feats.npz        # sorted names + pool3
    python -m settings.eval.fid_backend profile --ref_dir REF --sample_dir S    # timings of every evaluator step

Env: ``BARRIER_TF_INCEPTION_PB`` (default ``$SCRATCH/assets/tf_fid/classify_image_graph_def.pb``; else the
evaluator downloads it into the CWD), ``BARRIER_TF_THREADS`` (TF intra-op threads; default
``$SLURM_CPUS_PER_TASK``), ``BARRIER_EVAL_CACHE`` (cache dir default), ``BARRIER_TF_ALLOW_TF32=1`` (allow TF32 on
Ampere+ GPUs; default off = true fp32, which makes Athena TF-GPU and Helios TF-CPU agree to |dFID| ~ 2e-5).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FEATURE = "pool_3:0"
BACKEND_VERSION = "tf-inception-pool3-fp32-v1"
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def default_pb() -> Optional[str]:
    p = os.environ.get("BARRIER_TF_INCEPTION_PB")
    if p:
        return p
    scratch = os.environ.get("SCRATCH")
    if scratch:
        cand = os.path.join(scratch, "assets", "tf_fid", "classify_image_graph_def.pb")
        if os.path.exists(cand):
            return cand
    return None


def _sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def list_images(folder: str) -> List[str]:
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTENSIONS))


def folder_hash(folder: str) -> str:
    """sha256 over the sorted (name, content sha256) list of the folder's images."""
    h = hashlib.sha256()
    for name in list_images(folder):
        h.update(name.encode())
        h.update(b"\0")
        h.update(_sha256_file(os.path.join(folder, name)).encode())
        h.update(b"\n")
    return h.hexdigest()


def read_images(folder: str, names: Optional[List[str]] = None) -> Tuple[List[str], np.ndarray]:
    """cv2.imread (BGR uint8), exactly as ``evaluator.read_images_folder`` but in sorted order."""
    import cv2
    names = list_images(folder) if names is None else names
    arr = np.array([cv2.imread(os.path.join(folder, n)) for n in names])
    return names, arr


class TFInception:
    """One TF session with the guided-diffusion Evaluator graph."""

    def __init__(self, pb: Optional[str] = None, threads: Optional[int] = None):
        sys.path.insert(0, str(ROOT / "DDPM"))
        import evaluator as E  # DDPM/evaluator.py
        import tensorflow.compat.v1 as tf
        pb = pb or default_pb()
        if pb:
            E.INCEPTION_V3_PATH = os.path.abspath(pb)
        self.E, self.tf = E, tf
        self.pb_path = os.path.abspath(E.INCEPTION_V3_PATH)
        threads = threads or int(os.environ.get("BARRIER_TF_THREADS") or os.environ.get("SLURM_CPUS_PER_TASK") or 0)
        # fp32 Inception on every device: TF >= 2.4 runs convs/matmuls in TF32 on Ampere+ GPUs by default, which moves
        # pool3 by ~0.3 % (median, relative) and FID by up to 0.02 on 3k images, and makes the result depend on batch
        # composition (docs/icml2027/FID_EQUIVALENCE.md). BARRIER_TF_ALLOW_TF32=1 restores the TF default.
        self.tf32 = os.environ.get("BARRIER_TF_ALLOW_TF32", "0") == "1"
        import tensorflow as tf2
        tf2.config.experimental.enable_tensor_float_32_execution(self.tf32)
        config = tf.ConfigProto(allow_soft_placement=True)
        config.gpu_options.allow_growth = True
        if threads:
            config.intra_op_parallelism_threads = threads
            config.inter_op_parallelism_threads = max(1, min(4, threads))
        self.sess = tf.Session(config=config)
        self.ev = E.Evaluator(self.sess)
        self.ev.warmup()
        self.device = "gpu" if tf.config.list_physical_devices("GPU") else "cpu"
        self.tf_version = tf.__version__

    @property
    def pb_sha256(self) -> str:
        if not hasattr(self, "_pb_sha"):
            self._pb_sha = _sha256_file(self.pb_path)
        return self._pb_sha

    def pool3(self, arr: np.ndarray, batch_size: Optional[int] = None) -> np.ndarray:
        bs = batch_size or self.ev.batch_size  # 64, as Evaluator.read_activations
        out = []
        for i in range(0, len(arr), bs):
            batch = arr[i:i + bs].astype(np.float32)
            pred = self.sess.run(self.ev.pool_features, {self.ev.image_input: batch})
            out.append(pred.reshape([pred.shape[0], -1]))
        return np.concatenate(out, axis=0)

    def stats(self, acts: np.ndarray):
        return self.ev.compute_statistics(acts)

    def close(self):
        self.sess.close()


def ref_cache_key(ref_dir: str, inc: TFInception) -> str:
    h = hashlib.sha256()
    for part in (BACKEND_VERSION, FEATURE, inc.pb_sha256, folder_hash(ref_dir)):
        h.update(part.encode())
        h.update(b"\n")
    return h.hexdigest()[:32]


def reference_stats(ref_dir: str, inc: TFInception, cache_dir: Optional[str] = None):
    """Return (FIDStatistics, info). Cached at <cache_dir>/tf_fid_ref/<key>.npz when cache_dir is given."""
    t0 = time.time()
    key = ref_cache_key(ref_dir, inc)
    path = os.path.join(cache_dir, "tf_fid_ref", f"{key}.npz") if cache_dir else None
    if path and os.path.exists(path):
        z = np.load(path)
        return inc.E.FIDStatistics(z["mu"], z["sigma"]), {"key": key, "cached": True, "n": int(z["n"]),
                                                          "path": path, "wall_s": time.time() - t0}
    _, arr = read_images(ref_dir)
    acts = inc.pool3(arr)
    st = inc.stats(acts)
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + f".tmp{os.getpid()}.npz"
        np.savez(tmp, mu=st.mu, sigma=st.sigma, n=len(acts), key=key, ref_dir=os.path.abspath(ref_dir),
                 pb_sha256=inc.pb_sha256, backend=BACKEND_VERSION, tf_version=inc.tf_version, device=inc.device)
        os.replace(tmp, path)
    return st, {"key": key, "cached": False, "n": int(len(acts)), "path": path, "wall_s": time.time() - t0}


def read_images_dirs(sample_dirs: List[str]) -> np.ndarray:
    """Images of several folders, concatenated in the given folder order (each folder sorted)."""
    return np.concatenate([read_images(d)[1] for d in sample_dirs], axis=0)


def compute_fid(ref_dir: str, sample_dir, cache_dir: Optional[str] = None,
                inc: Optional[TFInception] = None) -> Dict:
    """FID of ``sample_dir`` (one folder, or a list of folders read in that order) vs ``ref_dir``."""
    own = inc is None
    inc = inc or TFInception()
    t0 = time.time()
    ref, ref_info = reference_stats(ref_dir, inc, cache_dir)
    t1 = time.time()
    arr = read_images_dirs(list(sample_dir)) if isinstance(sample_dir, (list, tuple)) else read_images(sample_dir)[1]
    t2 = time.time()
    acts = inc.pool3(arr)
    t3 = time.time()
    fid = float(inc.stats(acts).frechet_distance(ref))
    t4 = time.time()
    out = {"fid": fid, "n_samples": int(len(acts)), "n_ref": ref_info["n"], "ref_key": ref_info["key"],
           "ref_cached": ref_info["cached"], "backend": BACKEND_VERSION, "tf_version": inc.tf_version,
           "device": inc.device, "tf32": inc.tf32, "pb_sha256": inc.pb_sha256,
           "timing_s": {"ref": t1 - t0, "read": t2 - t1, "features": t3 - t2, "stats_fid": t4 - t3, "total": t4 - t0}}
    if own:
        inc.close()
    return out


def profile(ref_dir: str, sample_dir: str) -> Dict:
    """Time every step of compute_fid_reference (the paper path computes all of these; only FID is reported)."""
    import tensorflow.compat.v1 as tf  # noqa: F401
    inc = TFInception()
    E, ev = inc.E, inc.ev
    T: Dict[str, float] = {}

    def tick(name, fn):
        t = time.time()
        r = fn()
        T[name] = time.time() - t
        return r

    ref_arr = tick("read_ref", lambda: E.read_images_folder(ref_dir))
    smp_arr = tick("read_samples", lambda: E.read_images_folder(sample_dir))
    ref_acts = tick("features_ref_pool+spatial", lambda: ev.read_activations(ref_arr))
    smp_acts = tick("features_samples_pool+spatial", lambda: ev.read_activations(smp_arr))
    tick("features_samples_pool_only", lambda: inc.pool3(smp_arr))
    ref_stats, ref_sp = tick("stats_ref_pool+spatial", lambda: ev.read_statistics(ref_acts))
    smp_stats, smp_sp = tick("stats_samples_pool+spatial", lambda: ev.read_statistics(smp_acts))
    fid = tick("fid", lambda: smp_stats.frechet_distance(ref_stats))
    sfid = tick("sfid", lambda: smp_sp.frechet_distance(ref_sp))
    isc = tick("inception_score", lambda: ev.compute_inception_score(smp_acts[0]))
    pr = tick("precision_recall", lambda: ev.compute_prec_recall(ref_acts[0], smp_acts[0]))
    inc.close()
    return {"n_ref": int(len(ref_arr)), "n_samples": int(len(smp_arr)), "device": inc.device,
            "tf_version": inc.tf_version, "fid": float(fid), "sfid": float(sfid), "inception_score": float(isc),
            "precision": pr[0], "recall": pr[1], "timing_s": T}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fid")
    f.add_argument("--ref_dir", required=True)
    f.add_argument("--sample_dir", required=True)
    f.add_argument("--cache_dir", default=os.environ.get("BARRIER_EVAL_CACHE"))
    f.add_argument("--out")
    g = sub.add_parser("features")
    g.add_argument("--dir", required=True)
    g.add_argument("--out", required=True)
    p = sub.add_parser("profile")
    p.add_argument("--ref_dir", required=True)
    p.add_argument("--sample_dir", required=True)
    p.add_argument("--out")
    a = ap.parse_args(argv)
    if a.cmd == "fid":
        res = compute_fid(a.ref_dir, a.sample_dir, a.cache_dir)
    elif a.cmd == "profile":
        res = profile(a.ref_dir, a.sample_dir)
    else:
        inc = TFInception()
        t0 = time.time()
        names, arr = read_images(a.dir)
        acts = inc.pool3(arr)
        np.savez(a.out, names=np.array(names), pool3=acts, device=inc.device, tf_version=inc.tf_version,
                 pb_sha256=inc.pb_sha256)
        res = {"dir": a.dir, "n": len(names), "out": a.out, "device": inc.device, "wall_s": time.time() - t0}
        inc.close()
    txt = json.dumps(res, indent=1, sort_keys=True)
    print(txt)
    if getattr(a, "out", None) and a.cmd != "features":
        Path(a.out).write_text(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
