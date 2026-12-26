#!/usr/bin/env python3
"""DDPM setting adapter (CIFAR-10 class forgetting) for the BARRIER ICML 2027 campaign.

One entrypoint for train / eval shard / merge of every DDPM job of ``exp/plan.yaml``:

    python -m settings.ddpm.run --job-config <run_dir>/config.resolved.yaml \
        --run_dir <run_dir> --seed 0 --stage {train,eval,merge,all} [--shard i --n_shards n]

or by hand (no job config; the run is then marked ``proxy``):

    python -m settings.ddpm.run --method rl --variant B --seed 0 --run_dir /tmp/r \
        --ckpt_folder DDPM.pth --classifier_ckpt cifar10_resnet34.pth --ref_dir cifar10_without_label_0

Method = the base unlearning objective (``rl``; ``salun`` = RL + SalUn saliency
mask; ``semu`` = SEMU-remain, RL forget loss on SEMU's SVD reparametrisation of
the target modules, see settings/ddpm/SEMU.md; ``base`` = no training, evaluates
the pre-trained model). Variant = the preservation term swapped in next to it (R =
the method's own alpha * retain denoising loss, P = point-wise key loss, B =
BARRIER, none = nothing). Everything else (data, optimizer, steps, RNG stream,
trainable set, clipping, eval noise) is shared across variants; see
settings/ddpm/README.md for the invariants and how they are tested.

Numerics are reused, not copied: model / runner / loader construction, the
RL forget step, clipping and checkpoint layout follow DDPM/ablation_regions.py
(``rl_unlearn_steps`` is the bit-exact reference, tests/test_settings_ddpm.py),
the R loss is ``functions.losses.loss_registry_conditional`` exactly as in
``runners.diffusion.Diffusion.saliency_unlearn``, sampling goes through
``ablation_regions.sample_for_eval`` and the metrics through
``pipeline.classifier_eval / classifier_eval_remaining / compute_fid_reference``
with the arguments ``ablation_regions.compute_ua_ta_fid`` uses.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import os
import random
import shutil
import sys
import tempfile
import time
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DDPM_DIR = REPO_ROOT / "DDPM"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
# DDPM first: its top-level packages (datasets, functions, models, runners)
# must shadow any same-named site package.
if str(DDPM_DIR) in sys.path:
    sys.path.remove(str(DDPM_DIR))
sys.path.insert(0, str(DDPM_DIR))

from barrier_plugin.preservers import (  # noqa: E402
    BarrierLoss,
    PointwiseKeyLoss,
    Preserver,
    RetainLoss,
    calibrate_mu,
)
from barrier_plugin.runlog import RunLogger  # noqa: E402
from barrier_plugin import weights_hash as WH  # noqa: E402

log = logging.getLogger("settings.ddpm")

DEFAULT_BASE_CONFIG = "DDPM/configs/pipeline_fulleval.yaml"
CIFAR10_CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck")
VARIANTS = ("R", "P", "B", "none")
GRAD_MODES = ("clean", "paper")
# Method registry. ``semu``: SEMU-remain (``--mode semu_unlearn_retrain``, method rl):
# the same RL forget step, trained through W' = W0 + U R Vh on the target modules
# (settings/ddpm/semu.py, SEMU.md).
METHODS = {
    "rl": {"forget": "rl", "mask": False},
    "salun": {"forget": "rl", "mask": True},   # SalUn = RL objective + saliency mask
    "semu": {"forget": "rl", "mask": False, "semu": True},
    "base": {"forget": None, "mask": False},   # no training: evaluate the pre-trained model
}
SEMU_KEYS = ("semu_gamma", "semu_gamma_attn", "semu_projection_grad")

# seed offsets of the per-call eval sampling seeds (see eval_items)
EVAL_SEED_CLF_OFFSET = 0
EVAL_SEED_FID_OFFSET = 100

PROXY_FID_N_PER_CLASS = 100
TRAIN_JSON = "train.json"
EVAL_JSON = "eval_metrics.json"
CKPT_REL = os.path.join("ckpts", "ckpt.pth")

# --------------------------------------------------------------------------- options
# dest -> default. None = "take it from the pipeline config" where applicable.
DEFAULTS: Dict[str, Any] = {
    "method": "rl", "variant": "B", "seed": 0, "run_dir": None,
    "base_config": DEFAULT_BASE_CONFIG,
    "ckpt_folder": None, "classifier_ckpt": None, "ref_dir": None, "data_path": None,
    "model_config": None,
    "label_to_forget": 0,
    "n_iters": 1000, "lr": 1e-4, "batch_size": 128,
    "alpha": 1e-3, "lam": 2.0, "mu": 1.0, "key_seed": 0,
    "targets": None,
    # BARRIER core kwargs (None -> pipeline config ``intact`` section / ablation_regions default)
    "reduced_dim": None, "lower_percentile": None, "upper_percentile": None,
    "infinity_scale": None, "use_actual_bounds": None, "normalize_protection": None,
    "interval_mode": "full", "region_mode": "two_corner",
    "include_mean": True, "include_res": True, "include_db": False,
    "skip_svd": False, "skip_interval": False, "uniform_margin": False,
    "restrict_to_forget_subspace": False, "restrict_keep_bias": False,
    "draw_retain": True, "grad_mode": "clean", "mask_ratio": 0.5, "log_freq": 100,
    # SEMU (method semu only; README step 2 / train.py defaults, see SEMU.md)
    "semu_gamma": 0.95, "semu_gamma_attn": 1.0, "semu_projection_grad": True,
    "eval_seed": 1234, "eval_n_clf": 500, "eval_n_fid": 5000, "cond_scale": None,
    "eval_profile": "full",          # proxy: FID on 100/class (DECISIONS D15 grids), proxy: true
    "mu_scale": None,                # P grid: mu = mu_cal x mu_scale (mu_cal from the calib job)
    "mu_calibration": None,          # explicit mu_calibration.json (else: upstream calib job)
    "reuse_ckpt_from": None,         # {job_id}: take ckpt + train.json from that (grid) run
    "proxy": False,
    "per_class_fid": False, "per_class_ref_root": None,
}
# options that do not change the trained model / metrics (excluded from the manual config hash)
RUN_CONTROL = {"run_dir", "stage", "shard", "n_shards", "skip_eval", "eval_only",
               "calibrate_mu", "job_config", "log_freq", "build_per_class_ref",
               "ckpt_folder", "classifier_ckpt", "ref_dir", "data_path", "base_config",
               "per_class_ref_root", "mu_calibration"}


def build_parser() -> argparse.ArgumentParser:
    S = argparse.SUPPRESS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 argument_default=S)
    ap.add_argument("--job-config", "--job_config", dest="job_config",
                    help="resolved job yaml from exp/ (config.resolved.yaml); its config: section supplies the options")
    ap.add_argument("--stage", choices=["all", "train", "eval", "merge", "calibrate"], default="all",
                    help="calibrate: --calibrate_mu + results.json (exp calib job)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--method", choices=sorted(METHODS))
    ap.add_argument("--variant", choices=VARIANTS)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--run_dir")
    ap.add_argument("--base_config")
    ap.add_argument("--model_config", help="override pipeline model_config (DDPM-relative or absolute)")
    ap.add_argument("--ckpt_folder", help="pre-trained model: folder with ckpts/ckpt.pth, or a .pth file (e.g. DDPM.pth)")
    ap.add_argument("--classifier_ckpt")
    ap.add_argument("--ref_dir", help="FID reference image folder (cifar10_without_label_0)")
    ap.add_argument("--data_path", help="CIFAR-10 root (torchvision layout)")
    ap.add_argument("--label_to_forget", type=int)
    ap.add_argument("--n_iters", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--batch_size", type=int)
    ap.add_argument("--alpha", type=float, help="R: retain-loss weight")
    ap.add_argument("--lambda", dest="lam", type=float, help="B: lambda_interval")
    ap.add_argument("--mu", type=float, help="P: point-wise key loss weight")
    ap.add_argument("--mu_scale", type=float, help="P: mu = mu_cal x mu_scale (mu_cal from --mu_calibration)")
    ap.add_argument("--mu_calibration", help="mu_calibration.json for --mu_scale")
    ap.add_argument("--key_seed", type=int)
    ap.add_argument("--targets", nargs="+", help="BARRIER target patterns (default: pipeline config, 11 patterns -> 17 modules)")
    ap.add_argument("--reduced_dim", "--k", dest="reduced_dim", type=int)
    ap.add_argument("--lower_percentile", type=float)
    ap.add_argument("--upper_percentile", type=float)
    ap.add_argument("--infinity_scale", type=float)
    ap.add_argument("--interval_mode", choices=["full", "width_only", "centre_only", "off"])
    ap.add_argument("--region_mode", choices=["two_corner", "two_random", "boxes_4", "boxes_8", "slabs_2k", "env_box"])
    ap.add_argument("--no_include_mean", dest="include_mean", action="store_false")
    ap.add_argument("--no_include_res", dest="include_res", action="store_false")
    ap.add_argument("--include_db", action="store_true")
    ap.add_argument("--skip_svd", action="store_true")
    ap.add_argument("--skip_interval", action="store_true")
    ap.add_argument("--uniform_margin", action="store_true")
    ap.add_argument("--restrict_to_forget_subspace", action="store_true",
                    help="ablation: lambda=0 and only Delta W_f = Delta W U_f^T U_f may change (see README)")
    ap.add_argument("--restrict_keep_bias", action="store_true",
                    help="with --restrict_to_forget_subspace: let biases train (default: frozen)")
    ap.add_argument("--no_draw_retain", dest="draw_retain", action="store_false",
                    help="do not draw the retain batch/noise/t (exact DDPM/ablation_regions.py RNG stream; only valid with variant != R)")
    ap.add_argument("--grad_mode", choices=GRAD_MODES,
                    help="paper: rl_unlearn_steps semantics (clip over model.parameters(), frozen grads accumulate); "
                         "clean: clear all grads each step, clip over the trainable set only")
    ap.add_argument("--mask_ratio", type=float)
    ap.add_argument("--semu_gamma", "--explained_variance_ratio", dest="semu_gamma", type=float,
                    help="semu: explained-variance ratio of non-attention layers (SEMU default 0.95)")
    ap.add_argument("--semu_gamma_attn", "--explained_variance_ratio_attention", dest="semu_gamma_attn",
                    type=float, help="semu: explained-variance ratio of layers named *attn* (SEMU default 1.0)")
    ap.add_argument("--semu_no_projection_grad", dest="semu_projection_grad", action="store_false",
                    help="semu: skip SEMU's gradient projection (README step 2 uses --use_projection_grad)")
    ap.add_argument("--log_freq", type=int)
    ap.add_argument("--eval_seed", type=int)
    ap.add_argument("--eval_profile", choices=["full", "proxy"],
                    help="proxy: FID on 100/class (same reference/evaluator), UA/RA 500/class, results proxy: true")
    ap.add_argument("--eval_n_clf", type=int)
    ap.add_argument("--eval_n_fid", type=int)
    ap.add_argument("--cond_scale", type=float)
    ap.add_argument("--skip_eval", action="store_true", default=False)
    ap.add_argument("--eval_only", action="store_true", default=False)
    ap.add_argument("--calibrate_mu", action="store_true", default=False)
    ap.add_argument("--per_class_fid", action="store_true")
    ap.add_argument("--per_class_ref_root", help="folder with <class_idx>/ reference images (see --build_per_class_ref)")
    ap.add_argument("--build_per_class_ref", metavar="OUT_DIR", default=None,
                    help="write per-class CIFAR-10 reference folders (save_base_dataset subset) and exit")
    return ap


def _resolve_path(p: Optional[str], *, prefer_ddpm: bool = False) -> Optional[str]:
    """Absolute -> as is; else the first existing of cwd / repo / DDPM relative."""
    if p is None or p == "":
        return p
    p = os.path.expandvars(os.path.expanduser(str(p)))
    if os.path.isabs(p):
        return p
    bases = [DDPM_DIR, Path.cwd(), REPO_ROOT] if prefer_ddpm else [Path.cwd(), REPO_ROOT, DDPM_DIR]
    for b in bases:
        if (Path(b) / p).exists():
            return str((Path(b) / p).resolve())
    return str((Path(bases[0]) / p).resolve())


def _opts_from_job_config(resolved: dict) -> dict:
    """Map the resolved job yaml (exp/registry.py) onto option names."""
    out: Dict[str, Any] = {}
    job = resolved.get("job") or {}
    c = resolved.get("config") or {}
    for k in DEFAULTS:  # flat keys in config: win nothing over sections, but are allowed
        if k in c and not isinstance(c[k], dict):
            out[k] = c[k]
    if "seed" in job:
        out["seed"] = int(job["seed"])
    if job.get("variant") in VARIANTS:
        out["variant"] = job["variant"]
    if job.get("method") in METHODS:
        out["method"] = job["method"]
    m = c.get("method") or {}
    if isinstance(m, dict) and m.get("name"):
        out["method"] = m["name"]
    if isinstance(m, dict):
        for k, dest in {"explained_variance_ratio": "semu_gamma",
                        "explained_variance_ratio_attention": "semu_gamma_attn",
                        "use_projection_grad": "semu_projection_grad"}.items():
            if k in m:
                out[dest] = m[k]
    p = c.get("preserver") or {}
    keymap = {"variant": "variant", "lambda": "lam", "alpha": "alpha", "mu": "mu", "k": "reduced_dim",
              "reduced_dim": "reduced_dim", "infinity_scale": "infinity_scale", "targets": "targets",
              "key_seed": "key_seed", "restrict_to_forget_subspace": "restrict_to_forget_subspace",
              "restrict_keep_bias": "restrict_keep_bias",
              "skip_svd": "skip_svd", "skip_interval": "skip_interval", "interval_mode": "interval_mode",
              "region_mode": "region_mode", "uniform_margin": "uniform_margin",
              "include_mean": "include_mean", "include_res": "include_res", "include_db": "include_db",
              "use_actual_bounds": "use_actual_bounds", "normalize_protection": "normalize_protection",
              "lower_percentile": "lower_percentile", "upper_percentile": "upper_percentile",
              "mu_scale": "mu_scale"}
    for k, dest in keymap.items():
        if k in p:
            out[dest] = p[k]
    if "percentiles" in p:
        lo, hi = p["percentiles"]
        scale = 100.0 if max(lo, hi) > 1 else 1.0
        out["lower_percentile"], out["upper_percentile"] = lo / scale, hi / scale
    tr = c.get("train") or {}
    for k, dest in {"steps": "n_iters", "n_iters": "n_iters", "lr": "lr", "batch_size": "batch_size",
                    "draw_retain": "draw_retain", "grad_mode": "grad_mode", "log_freq": "log_freq",
                    "mask_ratio": "mask_ratio"}.items():
        if k in tr:
            out[dest] = tr[k]
    ev = c.get("eval") or {}
    for k, dest in {"eval_seed": "eval_seed", "ua_n": "eval_n_clf", "ra_n_per_class": "eval_n_clf",
                    "fid_n_per_class": "eval_n_fid", "cond_scale": "cond_scale",
                    "per_class_fid": "per_class_fid", "per_class_ref_root": "per_class_ref_root",
                    "profile": "eval_profile"}.items():
        if k in ev:
            out[dest] = ev[k]
    d = c.get("data") or {}
    if d.get("dataset", "cifar10") != "cifar10":   # read (and enforced), not silently ignored
        raise SystemExit(f"ddpm: data.dataset must be cifar10 (CIFAR-10 class forgetting), got {d.get('dataset')!r}")
    if "forget_label" in d:
        out["label_to_forget"] = int(d["forget_label"])
    if "data_path" in d:
        out["data_path"] = d["data_path"]
    paths = c.get("paths") or {}
    for k, dest in {"pretrained_ckpt_folder": "ckpt_folder", "classifier_ckpt": "classifier_ckpt",
                    "ref_dataset_dir": "ref_dir"}.items():
        if paths.get(k):
            out[dest] = paths[k]
    if c.get("model_config"):
        out["model_config"] = c["model_config"]
    if c.get("reuse_ckpt_from"):
        out["reuse_ckpt_from"] = c["reuse_ckpt_from"]
    if "proxy" in c:
        out["proxy"] = bool(c["proxy"])
    return out


def resolve_options(argv: Optional[List[str]] = None) -> SimpleNamespace:
    """DEFAULTS < pipeline cfg paths < job config < env path overrides < explicit CLI."""
    cli = vars(build_parser().parse_args(argv))
    opts = dict(DEFAULTS)
    resolved = None
    if cli.get("job_config"):
        resolved = yaml.safe_load(Path(cli["job_config"]).read_text())
        pipeline_cfg = copy.deepcopy(resolved.get("config") or {})
        if not pipeline_cfg.get("model_config"):  # base_config not inlined: fall back to the default file
            pipeline_cfg = _merge(yaml.safe_load((REPO_ROOT / DEFAULT_BASE_CONFIG).read_text()), pipeline_cfg)
    else:
        pipeline_cfg = yaml.safe_load(Path(_resolve_path(cli.get("base_config") or DEFAULTS["base_config"])).read_text())
    paths = pipeline_cfg.get("paths") or {}
    opts.update({k: v for k, v in {"ckpt_folder": paths.get("pretrained_ckpt_folder"),
                                   "classifier_ckpt": paths.get("classifier_ckpt"),
                                   "ref_dir": paths.get("ref_dataset_dir")}.items() if v})
    if resolved is not None:
        opts.update(_opts_from_job_config(resolved))
    for env, dest in (("BARRIER_DDPM_CKPT", "ckpt_folder"), ("BARRIER_DDPM_CLASSIFIER", "classifier_ckpt"),
                      ("BARRIER_DDPM_REF_DIR", "ref_dir"), ("BARRIER_DDPM_DATA", "data_path"),
                      ("BARRIER_DDPM_PER_CLASS_REF", "per_class_ref_root")):
        if os.environ.get(env):
            opts[dest] = os.environ[env]
    opts.update(cli)
    for k in ("stage", "shard", "n_shards", "skip_eval", "eval_only", "calibrate_mu", "job_config",
              "build_per_class_ref"):
        opts.setdefault(k, None)
    o = SimpleNamespace(**opts)
    o.pipeline_cfg = pipeline_cfg
    o.resolved = resolved
    for k in ("ckpt_folder", "classifier_ckpt", "ref_dir", "data_path", "per_class_ref_root", "run_dir"):
        setattr(o, k, _resolve_path(getattr(o, k)))
    # pre-trained ckpt fallback: the LFS DDPM.pth at the repo root (the config's
    # GMUM path no longer exists, DECISIONS D9)
    if (not o.ckpt_folder or not os.path.exists(o.ckpt_folder)) and (REPO_ROOT / "DDPM.pth").exists():
        log.info(f"ckpt_folder {o.ckpt_folder!r} not found; using {REPO_ROOT / 'DDPM.pth'}")
        o.ckpt_folder = str(REPO_ROOT / "DDPM.pth")
    if o.method not in METHODS:
        raise SystemExit(f"unknown method {o.method}")
    if METHODS[o.method] is None:
        raise SystemExit(f"method {o.method!r} is reserved but not wired yet (settings/ddpm/run.py METHODS)")
    if o.variant not in VARIANTS:
        raise SystemExit(f"unknown variant {o.variant}")
    if METHODS[o.method].get("semu") and o.restrict_to_forget_subspace:
        raise SystemExit("--restrict_to_forget_subspace is not defined for method semu")
    if o.restrict_to_forget_subspace:
        if o.variant != "B":
            raise SystemExit("--restrict_to_forget_subspace needs the B setup (U_forget); use --variant B")
        o.lam = 0.0
    if o.grad_mode not in GRAD_MODES:
        raise SystemExit(f"grad_mode must be one of {GRAD_MODES}, got {o.grad_mode!r}")
    if o.variant == "R" and not o.draw_retain:
        raise SystemExit("variant R needs the retain batch (draw_retain must be true)")
    o.cond_scale = float(pipeline_cfg.get("cond_scale", 2.0) if o.cond_scale is None else o.cond_scale)
    if o.eval_profile not in ("full", "proxy"):
        raise SystemExit(f"eval_profile must be full|proxy, got {o.eval_profile!r}")
    if o.eval_profile == "proxy":
        o.proxy = True
        if "eval_n_fid" not in cli and not ((resolved or {}).get("config", {}).get("eval") or {}).get("fid_n_per_class"):
            o.eval_n_fid = PROXY_FID_N_PER_CLASS
    if o.targets is None:
        o.targets = list((pipeline_cfg.get("intact") or {}).get("targets") or [])
    return o


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def training_options(o: SimpleNamespace) -> dict:
    """Options that define the trained model (manual config hash + results provenance)."""
    skip = set(RUN_CONTROL) | (set() if (METHODS.get(o.method) or {}).get("semu") else set(SEMU_KEYS))
    return {k: getattr(o, k) for k in DEFAULTS if k not in skip}


def canonical_hash(obj: Any) -> str:
    from exp.runs import config_hash
    return config_hash(json.loads(json.dumps(obj, default=str)))


def run_config_hash(o: SimpleNamespace) -> str:
    if o.resolved is not None:
        return canonical_hash(o.resolved)
    return canonical_hash({"setting": "ddpm", "options": training_options(o),
                           "pipeline_cfg": o.pipeline_cfg})


def job_identity(o: SimpleNamespace) -> dict:
    job = (o.resolved or {}).get("job") or {}
    row = job.get("row")
    jid = os.environ.get("BARRIER_JOB_ID")
    if not jid:
        jid = f"ddpm.{o.method}.{o.variant}.s{o.seed}" + (f".{row}" if row else "")
    return {"job_id": jid, "kind": job.get("kind", "main" if o.method != "base" else "ref"), "row": row}


# --------------------------------------------------------------------------- DDPM imports (lazy)
_D: Optional[SimpleNamespace] = None


def _ddpm() -> SimpleNamespace:
    """Import the DDPM code base once (setup_cache must run before torch hub use)."""
    global _D
    if _D is None:
        # DDPM/ has a top-level `datasets` package that collides with Hugging Face `datasets`
        # (imported by the SD/eval code in the same process, e.g. in pytest). Evict a foreign one
        # and make sure DDPM/ is first on sys.path before importing the DDPM code base.
        mod = sys.modules.get("datasets")
        if mod is not None and not hasattr(mod, "get_forget_dataset"):
            for k in [k for k in sys.modules if k == "datasets" or k.startswith("datasets.")]:
                del sys.modules[k]
        ddpm_dir = str(Path(__file__).resolve().parents[2] / "DDPM")
        if sys.path[:1] != [ddpm_dir]:
            sys.path[:] = [ddpm_dir] + [p for p in sys.path if p != ddpm_dir]
        import ablation_regions as ar
        from datasets import data_transform, get_forget_dataset
        from functions import cycle, dict2namespace, get_optimizer
        from functions.losses import loss_registry_conditional
        from InTAct.intact import ddpm_forward_fn
        from models.diffusion import Conditional_Model
        from runners.diffusion import Diffusion
        _D = SimpleNamespace(ar=ar, data_transform=data_transform, get_forget_dataset=get_forget_dataset,
                             cycle=cycle, dict2namespace=dict2namespace, get_optimizer=get_optimizer,
                             loss_registry_conditional=loss_registry_conditional,
                             ddpm_forward_fn=ddpm_forward_fn, Conditional_Model=Conditional_Model,
                             Diffusion=Diffusion)
    return _D


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 32))
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cuda_devices() -> List[int]:
    return list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []


# --------------------------------------------------------------------------- context (runner/model/data)
def pipeline_cfg_for_run(o: SimpleNamespace) -> dict:
    """The pipeline cfg with the run's overrides, as ablation_regions.main builds it."""
    cfg = copy.deepcopy(o.pipeline_cfg)
    cfg["model_config"] = _resolve_path(o.model_config or cfg["model_config"], prefer_ddpm=True)
    uc = cfg.setdefault("unlearn", {})
    uc.update(lr=o.lr, n_iters=o.n_iters, method="rl", alpha=o.alpha if o.variant == "R" else 0.0,
              label_to_forget=o.label_to_forget, batch_size=o.batch_size)
    cfg.setdefault("pipeline", {})["seed"] = o.seed
    cfg.setdefault("paths", {})["pretrained_ckpt_folder"] = o.ckpt_folder
    cfg["cond_scale"] = o.cond_scale
    ic = cfg.setdefault("intact", {})
    ic["targets"] = list(o.targets)
    return cfg


def build_runner(o: SimpleNamespace, cfg: dict, run_dir: str):
    """ablation_regions.build_runner_config / build_runner_args, outputs routed to run_dir."""
    D = _ddpm()
    scratch = tempfile.mkdtemp(prefix="ddpm_runner_")
    try:
        runner_config = D.ar.build_runner_config(cfg, scratch, "x")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    runner_config.exp_root_dir = run_dir
    runner_config.log_dir = os.path.join(run_dir, "logs")
    runner_config.ckpt_dir = os.path.join(run_dir, "ckpts")
    os.makedirs(runner_config.log_dir, exist_ok=True)
    os.makedirs(runner_config.ckpt_dir, exist_ok=True)
    if o.data_path:
        runner_config.data.path = o.data_path
    else:  # model configs use DDPM-relative paths (ablation_regions runs from DDPM/)
        runner_config.data.path = _resolve_path(runner_config.data.path, prefer_ddpm=True)
    runner_args = D.ar.build_runner_args(cfg, runner_config, o.seed)
    runner_args.cond_scale = o.cond_scale
    return runner_config, runner_args


def base_ckpt_path(ckpt_folder: str) -> str:
    if os.path.isfile(ckpt_folder):
        return ckpt_folder
    return os.path.join(ckpt_folder, "ckpts", "ckpt.pth")


def load_base_model(runner_config, ckpt_folder: str, device) -> nn.Module:
    """Same construction / DataParallel / strict load of states[0] as ablation_regions.main."""
    D = _ddpm()
    model = D.Conditional_Model(runner_config)
    states = torch.load(base_ckpt_path(ckpt_folder), map_location=device)
    model = model.to(device)
    model = torch.nn.DataParallel(model)
    model.load_state_dict(states[0], strict=True)
    return model


def build_context(o: SimpleNamespace) -> SimpleNamespace:
    """Runner, loaders and model exactly as ablation_regions.main (after seeding)."""
    D = _ddpm()
    seed_everything(o.seed)
    cfg = pipeline_cfg_for_run(o)
    runner_config, runner_args = build_runner(o, cfg, o.run_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runner = D.Diffusion(runner_args, runner_config)
    remain_loader, forget_loader = D.get_forget_dataset(runner_args, runner_config, o.label_to_forget)
    model = load_base_model(runner_config, o.ckpt_folder, device)
    return SimpleNamespace(cfg=cfg, runner_config=runner_config, runner_args=runner_args, runner=runner,
                           betas=runner.betas, num_timesteps=runner.num_timesteps, device=device,
                           remain_loader=remain_loader, forget_loader=forget_loader, model=model)


# --------------------------------------------------------------------------- preservers
RetainBatch = namedtuple("RetainBatch", "x c e t step")


class NoPreserver(Preserver):
    """``none``: same trainable set, no preservation term (loss is exactly L_forget)."""

    variant = "none"

    def setup(self, model, forget_dl, retain_dl, targets, forward_fn=None, device=None, **kw):
        self._resolve(model, targets)

    def loss(self, model, batch=None):
        return None


def retain_forward_seed(base_seed: int, step: int) -> int:
    return (int(base_seed) * 1_000_003 + 7_919 * (int(step) + 1)) % (2 ** 63 - 1)


def make_retain_loss_fn(config, betas, base_seed: int):
    """R's loss: SalUn's conditional denoising loss on the retain batch.

    ``loss_registry_conditional[config.model.type](model, x, t, c, e, b)`` as in
    saliency_unlearn (x already data_transform-ed, antithetic t, noise e drawn
    by the caller on the global stream). The forward runs under
    ``torch.random.fork_rng`` with a per-step derived seed so its internal
    randomness (dropout, conditioning dropout) neither shifts the global RNG
    stream (identical across R/P/B) nor reuses the forget forward's masks.
    """
    loss_fn = _ddpm().loss_registry_conditional[config.model.type]

    def retain_loss_fn(model, batch: RetainBatch):
        with torch.random.fork_rng(devices=_cuda_devices()):
            torch.manual_seed(retain_forward_seed(base_seed, batch.step))
            return loss_fn(model, batch.x, batch.t, batch.c, batch.e, betas)

    return retain_loss_fn


def core_kwargs(o: SimpleNamespace) -> dict:
    """UnlearnIntervalProtection kwargs, mapped exactly as ablation_regions.main maps them."""
    ic = o.pipeline_cfg.get("intact") or {}

    def pick(name, key, default):
        v = getattr(o, name)
        return ic.get(key, default) if v is None else v

    return dict(
        lambda_interval=float(o.lam),
        lower_percentile=float(pick("lower_percentile", "lower_percentile", 0.05)),
        upper_percentile=float(pick("upper_percentile", "upper_percentile", 0.95)),
        reduced_dim=int(pick("reduced_dim", "reduced_dim", 32)),
        infinity_scale=float(pick("infinity_scale", "infinity_scale", 20.0)),
        use_actual_bounds=bool(pick("use_actual_bounds", "use_actual_bounds", True)),
        normalize_protection=bool(pick("normalize_protection", "normalize_protection", True)),
        skip_svd=bool(o.skip_svd),
        skip_interval=bool(o.skip_interval),
        remove_top_directions=False,
        decomp_method="svd",
        region_mode=o.region_mode,
        normalize_region=True,       # ablation_regions.main
        region_random_seed=0,        # ablation_regions.main
        interval_mode=o.interval_mode,
        include_db=bool(o.include_db),
        include_mean=bool(o.include_mean),
        include_res=bool(o.include_res),
        sign_flip_frac=0.0,
        sign_flip_seed=int(o.seed),  # ablation_regions.main
        uniform_margin=bool(o.uniform_margin),
    )


def make_preserver(o: SimpleNamespace, ctx) -> Preserver:
    if o.variant == "R":
        return RetainLoss(make_retain_loss_fn(ctx.runner_config, ctx.betas, o.seed), alpha=o.alpha)
    if o.variant == "P":
        return PointwiseKeyLoss(mu=o.mu, key_seed=o.key_seed)
    if o.variant == "B":
        return BarrierLoss(**core_kwargs(o))
    return NoPreserver()


def setup_preserver(preserver: Preserver, o: SimpleNamespace, ctx) -> float:
    D = _ddpm()
    t0 = time.time()
    preserver.setup(ctx.model, ctx.forget_loader, ctx.remain_loader, list(o.targets), D.ddpm_forward_fn,
                    ctx.device,
                    data_transform_fn=lambda x: D.data_transform(ctx.runner_config, x),
                    betas=ctx.betas, num_timesteps=ctx.num_timesteps)
    return time.time() - t0


class ForgetSubspaceProjector:
    """``--restrict_to_forget_subspace``: only Delta W_f = Delta W U_f^T U_f may change.

    U_f (k x d_in, orthonormal rows = top-k right singular vectors of the
    centred forget inputs) comes from the B setup (pca_info). After clipping
    (and the SalUn mask) each target weight gradient G is replaced by
    G U_f^T U_f; after the optimizer step the accumulated update is projected
    again, W <- W0 + (W - W0) U_f^T U_f, because Adam's element-wise scaling
    does not preserve the subspace. Biases are frozen (grad zeroed, value
    reset) unless ``keep_bias``.
    """

    def __init__(self, protection, keep_bias: bool = False):
        self.items = []
        self.biases = []
        for info in protection.pca_info:
            layer = protection.target_layers[info["layer_name"]]
            w = layer.weight
            if isinstance(layer, nn.Conv2d) and tuple(w.shape[2:]) != (1, 1):
                raise ValueError(f"{info['layer_name']}: only 1x1 convs supported")
            U = info["U_forget"].to(device=w.device, dtype=w.dtype)
            if U.shape[1] != w.shape[1]:
                raise ValueError(f"{info['layer_name']}: U_forget dim {U.shape[1]} != d_in {w.shape[1]}")
            self.items.append((info["layer_name"], w, U.T @ U, w.detach().clone()))
            b = getattr(layer, "bias", None)
            if b is not None and not keep_bias:
                self.biases.append((b, b.detach().clone()))

    @torch.no_grad()
    def project_grads(self):
        for _, w, P, _ in self.items:
            if w.grad is not None:
                g = w.grad.reshape(w.shape[0], -1)
                w.grad.copy_((g @ P).reshape(w.grad.shape))
        for b, _ in self.biases:
            if b.grad is not None:
                b.grad.zero_()

    @torch.no_grad()
    def project_params(self):
        for _, w, P, w0 in self.items:
            d = (w - w0).reshape(w.shape[0], -1)
            w.copy_(w0 + (d @ P).reshape(w.shape))
        for b, b0 in self.biases:
            b.copy_(b0)


# --------------------------------------------------------------------------- SalUn mask
def compute_saliency_mask(model, forget_loader, config, betas, num_timesteps, cond_scale,
                          device, ratio: float = 0.5) -> Dict[str, torch.Tensor]:
    """runners.diffusion.Diffusion.generate_mask on an already-loaded model.

    Same loss (mode="test" with cond_scale, model.eval()), same per-batch
    clipping over model.parameters(), |sum of clipped grads|, global top-`ratio`
    rank threshold over ALL parameters. Returns {name: int64 0/1 mask}.
    Grads are cleared afterwards and the train/eval mode restored.
    """
    D = _ddpm()
    gradients: Dict[str, Any] = {name: 0 for name, _ in model.named_parameters()}
    was_training = model.training
    model.eval()
    for x, forget_c in forget_loader:
        n = x.size(0)
        x = x.to(device)
        x = D.data_transform(config, x)
        e = torch.randn_like(x)
        b = betas
        t = torch.randint(low=0, high=num_timesteps, size=(n // 2 + 1,)).to(device)
        t = torch.cat([t, num_timesteps - t - 1], dim=0)[:n]
        a = (1 - b).cumprod(dim=0).index_select(0, t).view(-1, 1, 1, 1)
        x = x * a.sqrt() + e * (1.0 - a).sqrt()
        output = model(x, t.float(), forget_c, cond_scale=cond_scale, mode="test")
        loss = (e - output).square().sum(dim=(1, 2, 3)).mean(dim=0)
        model.zero_grad(set_to_none=True)
        loss.backward()
        try:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.optim.grad_clip)
        except Exception:
            pass
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.grad is not None:
                    gradients[name] += param.grad.data.cpu()
    model.zero_grad(set_to_none=True)
    model.train(was_training)
    with torch.no_grad():
        shapes = {name: p.shape for name, p in model.named_parameters()}
        for name in gradients:
            g = gradients[name]
            if not torch.is_tensor(g):
                g = torch.zeros(shapes[name])
            gradients[name] = torch.abs_(g)
        all_elements = -torch.cat([tensor.flatten() for tensor in gradients.values()])
        threshold_index = int(len(all_elements) * ratio)
        positions = torch.argsort(all_elements)
        ranks = torch.argsort(positions)
        hard_dict = {}
        start_index = 0
        for key, tensor in gradients.items():
            num_elements = tensor.numel()
            tensor_ranks = ranks[start_index: start_index + num_elements]
            threshold_tensor = torch.zeros_like(tensor_ranks)
            threshold_tensor[tensor_ranks < threshold_index] = 1
            hard_dict[key] = threshold_tensor.reshape(tensor.shape)
            start_index += num_elements
    return hard_dict


def saliency_mask_for_run(o, ctx, trainable_names: List[str]) -> Dict[str, torch.Tensor]:
    """Cached per (seed, ratio) in run_dir; computed under a forked RNG seeded with --seed."""
    path = os.path.join(o.run_dir, f"saliency_mask_seed{o.seed}_r{o.mask_ratio}.pt")
    if os.path.exists(path):
        blob = torch.load(path, map_location="cpu")
        if set(blob["masks"]) == set(trainable_names):
            return {k: v.to(torch.int64) for k, v in blob["masks"].items()}
    with torch.random.fork_rng(devices=_cuda_devices()):
        seed_everything(o.seed)
        full = compute_saliency_mask(ctx.model, ctx.forget_loader, ctx.runner_config, ctx.betas,
                                     ctx.num_timesteps, o.cond_scale, ctx.device, ratio=o.mask_ratio)
    masks = {k: full[k] for k in trainable_names}
    n_all = sum(v.numel() for v in full.values())
    kept_all = int(sum(int(v.sum()) for v in full.values()))
    n_t = sum(v.numel() for v in masks.values())
    kept_t = int(sum(int(v.sum()) for v in masks.values()))
    torch.save({"masks": {k: v.bool() for k, v in masks.items()}, "ratio": o.mask_ratio, "seed": o.seed,
                "kept_all": kept_all, "n_all": n_all, "kept_trainable": kept_t, "n_trainable": n_t}, path)
    log.info(f"saliency mask: kept {kept_all}/{n_all} overall, {kept_t}/{n_t} in the trainable set")
    return masks


# --------------------------------------------------------------------------- SEMU
def semu_factors_for_run(o, ctx, modules: Dict[str, nn.Module]) -> dict:
    """SEMU's SVD factors of the target modules (``generate_svd``), cached in run_dir.

    Computed on a deepcopy of the plain model under a forked RNG seeded with
    --seed, so it shifts nothing and is identical for R, P, B and none.
    """
    from settings.ddpm import semu as S
    D = _ddpm()
    full = sorted(S.full_module_names(ctx.model, modules).values())
    tag = f"g{o.semu_gamma}_ga{o.semu_gamma_attn}_p{int(bool(o.semu_projection_grad))}"
    path = os.path.join(o.run_dir, f"semu_svd_seed{o.seed}_{tag}.pt")
    if os.path.exists(path):
        blob = torch.load(path, map_location="cpu")
        if sorted(blob["factors"]) == full and blob.get("commit") == S.SEMU_COMMIT:
            return blob["factors"]
    with torch.random.fork_rng(devices=_cuda_devices()):
        seed_everything(o.seed)
        factors = S.compute_factors(
            ctx.model, ctx.forget_loader, full, config=ctx.runner_config, betas=ctx.betas,
            num_timesteps=ctx.num_timesteps, cond_scale=o.cond_scale, device=ctx.device,
            data_transform=lambda x: D.data_transform(ctx.runner_config, x),
            explained_variance_ratio=float(o.semu_gamma),
            explained_variance_ratio_attention=float(o.semu_gamma_attn),
            use_projection_grad=bool(o.semu_projection_grad))
    os.makedirs(o.run_dir, exist_ok=True)
    torch.save({"factors": factors, "commit": S.SEMU_COMMIT, "seed": o.seed, "tag": tag}, path)
    log.info("SEMU ranks: " + ", ".join(f"{k}={int(v[2])}/{v[0].shape[1]}" for k, v in sorted(factors.items())))
    return factors


def install_semu(preserver: Preserver, model, factors):
    """Parametrize the preserver's target modules with W0 + U R Vh; trainable set := the R matrices.

    Called after preserver.setup (which saw the plain model, R = 0 => identical
    activations). For B the core's param_to_name is wrapped so it resolves the
    effective weight (see settings/ddpm/semu.py).
    """
    from settings.ddpm import semu as S
    deltas = S.install(model, preserver.modules, factors)
    preserver._params = [d.R for d in deltas]
    if isinstance(preserver, BarrierLoss):
        S.patch_core_param_names(preserver.protection)
    return deltas, list(preserver.modules.values())


# --------------------------------------------------------------------------- training loop
def unlearn_steps(model, preserver: Preserver, optimizer, criteria, forget_iter, retain_iter,
                  label_to_forget: int, n_iters: int, num_timesteps: int, betas, device, config,
                  grad_clip, *, draw_retain: bool = True, grad_mask=None, projector=None,
                  log_freq: int = 100, runlog=None, step_offset: int = 0,
                  grad_mode: str = "clean", train_modules=None) -> dict:
    """RL forget step + preserver term, one optimizer step per iteration.

    With ``draw_retain=False``, ``grad_mask=None``, ``projector=None`` and a
    BarrierLoss preserver this is bit-identical to
    ``ablation_regions.rl_unlearn_steps`` (tested). With ``draw_retain=True``
    every variant first draws the retain batch, its noise and its antithetic t
    in saliency_unlearn's order (remain stage, then forget stage), so the
    global RNG stream is the same for R, P, B and none.

    ``grad_mode="paper"``: clipping / zero_grad follow rl_unlearn_steps exactly:
    ``optimizer.zero_grad()`` clears only the trainable params, and
    ``clip_grad_norm_`` runs over ``model.parameters()`` (all of them hold
    grads: nothing is set to requires_grad=False), so the global norm includes
    the grads that keep accumulating on the frozen params.
    ``grad_mode="clean"``: every grad is cleared before backward
    (``model.zero_grad(set_to_none=True)``) and the norm is clipped over
    the optimizer's (= trainable) params only -- the natural port of SalUn/RL, where the clipped set is
    the trained set. The SalUn mask (then the subspace projection) is applied
    after clipping, as in saliency_unlearn.

    ``train_modules`` (SEMU): ``svd_utils.train_phase`` semantics -- the whole
    model in eval mode (no dropout) except these modules.
    """
    D = _ddpm()
    clip_params = D.ar.grad_clip_params(model, optimizer, grad_mode)  # None = model.parameters()
    model.train()
    if train_modules is not None:
        model.train(False)
        for m in train_modules:
            m.train(True)
    t_window = time.time()
    n_classes = config.data.n_classes
    pseudo_label = (label_to_forget + 1) % n_classes
    needs_batch = isinstance(preserver, RetainLoss)
    last = {}
    gnorm = None
    for step in range(n_iters):
        retain_batch = None
        if draw_retain:
            remain_x, remain_c = next(retain_iter)
            n = remain_x.size(0)
            remain_x = remain_x.to(device)
            remain_x = D.data_transform(config, remain_x)
            e_r = torch.randn_like(remain_x)
            t_r = torch.randint(low=0, high=num_timesteps, size=(n // 2 + 1,)).to(device)
            t_r = torch.cat([t_r, num_timesteps - t_r - 1], dim=0)[:n]
            retain_batch = RetainBatch(remain_x, remain_c.to(device), e_r, t_r, step + step_offset)

        forget_x, forget_c = next(forget_iter)
        n = forget_x.size(0)
        forget_x = forget_x.to(device)
        forget_c = forget_c.to(device)
        forget_x = D.data_transform(config, forget_x)
        e = torch.randn_like(forget_x)
        t = torch.randint(low=0, high=num_timesteps, size=(n // 2 + 1,)).to(device)
        t = torch.cat([t, num_timesteps - t - 1], dim=0)[:n]

        a = (1 - betas).cumprod(dim=0).index_select(0, t).view(-1, 1, 1, 1)
        forget_x_noisy = forget_x * a.sqrt() + e * (1.0 - a).sqrt()
        output = model(forget_x_noisy, t.float(), forget_c, mode="train")
        pseudo_c = torch.full(forget_c.shape, pseudo_label, device=forget_c.device)
        pseudo = model(forget_x_noisy, t.float(), pseudo_c, mode="train").detach()
        forget_loss = criteria(pseudo, output)

        if needs_batch:
            if retain_batch is None:
                raise RuntimeError("RetainLoss needs draw_retain=True")
            preserve_loss = preserver.loss(model, retain_batch)
        else:
            preserve_loss = preserver.loss(model)
        loss = forget_loss if preserve_loss is None else forget_loss + preserve_loss

        optimizer.zero_grad()
        if clip_params is not None:
            model.zero_grad(set_to_none=True)
        loss.backward()
        try:
            gnorm = torch.nn.utils.clip_grad_norm_(
                model.parameters() if clip_params is None else clip_params, grad_clip)
        except Exception:
            pass
        if grad_mask is not None:
            for p, m in grad_mask:
                if p.grad is not None:
                    p.grad *= m
        if projector is not None:
            projector.project_grads()
        optimizer.step()
        if projector is not None:
            projector.project_params()
        if clip_params is not None:  # clean: no frozen grad survives the step
            model.zero_grad(set_to_none=True)

        if (step + 1) % log_freq == 0:
            fl, tl = forget_loss.item(), loss.item()
            pl = float(preserve_loss.item()) if preserve_loss is not None else 0.0
            last = {"forget_loss": fl, "preserve_loss": pl, "total_loss": tl}
            log.info(f"step: {step}, forget_loss: {fl:.4f}, preserve_loss: {pl:.4f}, total_loss: {tl:.4f}")
            if runlog is not None:
                runlog.log_step_stats(
                    step + step_offset, (time.time() - t_window) / log_freq,
                    forget_loss=fl, preserve_loss=pl, total_loss=tl,
                    lr=optimizer.param_groups[0]["lr"],
                    grad_norm_preclip=float(gnorm) if gnorm is not None else None,
                )
                t_window = time.time()
    return last


def prepare_training(o: SimpleNamespace, ctx) -> SimpleNamespace:
    """Steps b-d of the flow: preserver setup, SalUn mask, re-seed, iterators, optimizer."""
    D = _ddpm()
    model = ctx.model
    preserver = make_preserver(o, ctx)
    named = dict(model.named_parameters())
    # mask first (needs grads on every param, before anything else touches them)
    mask_names: Optional[List[str]] = None
    if METHODS[o.method]["mask"]:
        from barrier_plugin.hooks import module_params, resolve_target_modules
        ids = {id(p) for p in module_params(resolve_target_modules(model, list(o.targets)))}
        mask_names = [n for n, p in named.items() if id(p) in ids]
        masks = saliency_mask_for_run(o, ctx, mask_names)
    semu_factors = None
    if METHODS[o.method].get("semu"):  # SVD of the forget gradient, on the plain model, forked RNG
        from barrier_plugin.hooks import resolve_target_modules
        semu_factors = semu_factors_for_run(o, ctx, resolve_target_modules(model, list(o.targets)))
    setup_wall = setup_preserver(preserver, o, ctx)
    semu_deltas = None
    train_modules = None
    if semu_factors is not None:
        semu_deltas, train_modules = install_semu(preserver, model, semu_factors)
    trainable = preserver.trainable_params(model)
    grad_mask = None
    if mask_names is not None:
        by_id = {id(p): n for n, p in named.items()}
        assert [by_id[id(p)] for p in trainable] == mask_names
        grad_mask = [(p, masks[by_id[id(p)]].to(p.device)) for p in trainable]
    if semu_deltas is not None:  # svd_utils.clip_grad: R outside its r x r block gets no update
        assert [id(d.R) for d in semu_deltas] == [id(p) for p in trainable]
        grad_mask = [(d.R, d.block_mask()) for d in semu_deltas]
    projector = None
    if o.restrict_to_forget_subspace:
        projector = ForgetSubspaceProjector(preserver.protection, keep_bias=o.restrict_keep_bias)
    # RE-SEED: setup consumed the RNG differently per variant
    seed_everything(o.seed)
    forget_iter = D.cycle(ctx.forget_loader)
    retain_iter = D.cycle(ctx.remain_loader)
    optimizer = D.get_optimizer(ctx.runner_config, trainable)
    return SimpleNamespace(preserver=preserver, trainable=trainable, grad_mask=grad_mask, projector=projector,
                           forget_iter=forget_iter, retain_iter=retain_iter, optimizer=optimizer,
                           criteria=torch.nn.MSELoss(), setup_wall=setup_wall,
                           semu_deltas=semu_deltas, train_modules=train_modules)


def run_training(o: SimpleNamespace, ctx, runlog=None, save: bool = True) -> dict:
    """Train in ctx.model; save the ckpt like ablation_regions; return train stats."""
    started = _now()
    prep = prepare_training(o, ctx)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    last = unlearn_steps(
        ctx.model, prep.preserver, prep.optimizer, prep.criteria, prep.forget_iter, prep.retain_iter,
        o.label_to_forget, o.n_iters, ctx.num_timesteps, ctx.betas, ctx.device, ctx.runner_config,
        ctx.runner_config.optim.grad_clip, draw_retain=o.draw_retain, grad_mask=prep.grad_mask,
        projector=prep.projector, log_freq=o.log_freq, runlog=runlog,
        grad_mode=o.grad_mode, train_modules=prep.train_modules)
    wall = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
    desc = prep.preserver.describe(ctx.model)
    stats = {
        "steps": int(o.n_iters), "wall_s": float(wall),
        "s_per_step": float(wall / max(o.n_iters, 1)), "peak_mem_gb": peak,
        "trainable_params": desc["trainable_params"],
        "trainable_param_names_sha": desc["trainable_param_names_sha"],
        "setup_wall_s": float(prep.setup_wall), "preserver": desc, "last_log": last,
        "started_at": started, "finished_at": _now(), "draw_retain": bool(o.draw_retain),
        "grad_mode": o.grad_mode,
        "salun_mask": prep.grad_mask is not None,
        "restrict_to_forget_subspace": bool(o.restrict_to_forget_subspace),
    }
    if prep.semu_deltas is not None:
        from settings.ddpm import semu as S
        stats["semu"] = {**S.describe(prep.semu_deltas), "explained_variance_ratio": o.semu_gamma,
                         "explained_variance_ratio_attention": o.semu_gamma_attn,
                         "use_projection_grad": bool(o.semu_projection_grad)}
    state = ctx.model.state_dict()
    if prep.semu_deltas is not None:  # plain Conditional_Model keys, effective weights
        from settings.ddpm import semu as S
        state = S.materialized_state_dict(ctx.model)
    # AUDIT class 9: hash of the target-module tensors written to the checkpoint
    stats.update(WH.train_record(WH.module_tensors(state, target_module_names(ctx.model, o.targets))))
    if save:
        os.makedirs(ctx.runner_config.ckpt_dir, exist_ok=True)
        torch.save([state, prep.optimizer.state_dict(), o.n_iters - 1],
                   os.path.join(ctx.runner_config.ckpt_dir, "ckpt.pth"))
    ctx.prep = prep
    return stats


# --------------------------------------------------------------------------- stages
def _now() -> str:
    from exp.results_io import now_iso
    return now_iso()


def _read_json(path) -> Optional[dict]:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _write_json(path, obj) -> None:
    from exp.results_io import atomic_write_text
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n")


def train_done(o: SimpleNamespace, chash: str) -> bool:
    tj = _read_json(os.path.join(o.run_dir, TRAIN_JSON))
    return bool(tj and tj.get("config_hash") == chash and os.path.exists(os.path.join(o.run_dir, CKPT_REL)))


def upstream_run_dir(o: SimpleNamespace, job_id: str) -> Path:
    """Run dir of an upstream registry job: <root>/<setting>/<job_id>/<upstream hash>
    (this run lives at <root>/<setting>/<own job_id>/<own hash>)."""
    up = ((o.resolved or {}).get("upstream") or {})
    if job_id not in up:
        raise SystemExit(f"{job_id} is not an upstream dependency of this job (resolved config `upstream`)")
    return Path(o.run_dir).resolve().parents[1] / job_id / up[job_id]


def resolve_mu(o: SimpleNamespace) -> None:
    """P grid: mu = mu_cal x mu_scale, mu_cal read at job start from the calib job's json."""
    if o.mu_scale is None:
        return
    path = o.mu_calibration
    if not path:
        calib = [j for j in ((o.resolved or {}).get("upstream") or {}) if j.endswith(".calib.s0")]
        if len(calib) != 1:
            raise SystemExit("mu_scale needs --mu_calibration or exactly one upstream *.calib.s0 job")
        path = upstream_run_dir(o, calib[0]) / "mu_calibration.json"
    cal = _read_json(path)
    if not cal or not cal.get("mu"):
        raise SystemExit(f"no usable mu calibration at {path}")
    o.mu_cal = float(cal["mu"])
    o.mu = o.mu_cal * float(o.mu_scale)
    log.info(f"mu = mu_cal {o.mu_cal:.6g} x {o.mu_scale} = {o.mu:.6g} ({path})")


def reuse_checkpoint(o: SimpleNamespace, chash: str) -> None:
    """D15: the seed-0 main row reuses the selected grid run's checkpoint (full eval only)."""
    src_job = o.reuse_ckpt_from["job_id"] if isinstance(o.reuse_ckpt_from, dict) else str(o.reuse_ckpt_from)
    src = upstream_run_dir(o, src_job)
    tj = _read_json(src / TRAIN_JSON)
    if not tj or not (src / CKPT_REL).exists():
        raise SystemExit(f"reuse_ckpt_from {src_job}: no ckpt/train.json in {src}")
    for k, want in (("steps", int(o.n_iters)), ("grad_mode", o.grad_mode), ("draw_retain", bool(o.draw_retain))):
        if tj.get(k) != want:
            raise SystemExit(f"reuse_ckpt_from {src_job}: {k}={tj.get(k)!r} != this job's {want!r}")
    hp = (tj.get("preserver") or {})
    pv = {"R": ("alpha", o.alpha), "P": ("mu", o.mu), "B": (None, o.lam)}.get(o.variant)
    got = hp.get(pv[0]) if pv and pv[0] else (hp.get("core_kw") or {}).get("lambda_interval")
    if pv and got is not None and abs(float(got) - float(pv[1])) > 1e-12 * max(1.0, abs(float(pv[1]))):
        raise SystemExit(f"reuse_ckpt_from {src_job}: selected value {got} != this job's {pv[1]}")
    os.makedirs(os.path.join(o.run_dir, "ckpts"), exist_ok=True)
    shutil.copy2(src / CKPT_REL, os.path.join(o.run_dir, CKPT_REL))
    tj.update({"config_hash": chash, "reused_from": {"job_id": src_job, "run_dir": str(src),
                                                     "config_hash": tj.get("config_hash")}})
    _write_json(os.path.join(o.run_dir, TRAIN_JSON), tj)
    log.info(f"train: reused checkpoint of {src_job} ({src})")


def stage_train(o: SimpleNamespace, chash: str, runlog: RunLogger) -> None:
    if o.method == "base":
        link_base_ckpt(o)
        return
    if train_done(o, chash):
        log.info("train: ckpt + train.json with matching config hash exist; skipping")
        return
    if o.reuse_ckpt_from:
        reuse_checkpoint(o, chash)
        return
    resolve_mu(o)
    ctx = build_context(o)
    stats = run_training(o, ctx, runlog=runlog, save=True)
    stats["config_hash"] = chash
    if o.mu_scale is not None:
        stats.update(mu_cal=o.mu_cal, mu_scale=o.mu_scale)
    _write_json(os.path.join(o.run_dir, TRAIN_JSON), stats)
    runlog.summary(**{f"train/{k}": v for k, v in stats.items() if not isinstance(v, dict)})


def target_module_names(model, targets) -> List[str]:
    from barrier_plugin.hooks import resolve_target_modules
    return sorted(resolve_target_modules(model, list(targets)))


EVAL_WEIGHTS_JSON = "eval_weights.json"


def eval_weights_record(o: SimpleNamespace, runner_config) -> dict:
    """AUDIT class 9: hash of the target-module tensors of the checkpoint the sampler loads
    (``runner_config.ckpt_dir/ckpt.pth``, states[0]), loaded into a model with strict=True."""
    D = _ddpm()
    path = os.path.join(runner_config.ckpt_dir, "ckpt.pth")
    if os.path.realpath(path) != os.path.realpath(os.path.join(o.run_dir, CKPT_REL)):
        raise SystemExit(f"sampler would load {path}, not this run's {os.path.join(o.run_dir, CKPT_REL)}")
    model = torch.nn.DataParallel(D.Conditional_Model(runner_config))
    states = torch.load(path, map_location="cpu")
    model.load_state_dict(states[0], strict=True)
    rec = WH.eval_record(WH.module_tensors(model.state_dict(), target_module_names(model, o.targets)))
    rec["ckpt"] = os.path.realpath(path)
    return rec


def link_base_ckpt(o: SimpleNamespace) -> None:
    """method base: the sampler loads <run_dir>/ckpts/ckpt.pth -> link the pre-trained file."""
    dst = os.path.join(o.run_dir, CKPT_REL)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.lexists(dst):
        try:
            os.symlink(os.path.abspath(base_ckpt_path(o.ckpt_folder)), dst)
        except FileExistsError:  # parallel eval shards
            pass


def eval_items(o: SimpleNamespace, n_classes: int = 10) -> List[tuple]:
    """(kind, class, sampling seed). Every sampling call is one class and is
    preceded by seed_everything(seed) with seed = eval_seed + offset + class, so
    all variants share eval noise and sharding does not change any sample."""
    retained = [c for c in range(n_classes) if c != o.label_to_forget]
    clf = [("clf", c, o.eval_seed + EVAL_SEED_CLF_OFFSET + c) for c in range(n_classes)]
    fid = [("fid", c, o.eval_seed + EVAL_SEED_FID_OFFSET + c) for c in retained]
    return fid + clf


def shard_items(items: List[tuple], shard: int, n_shards: int) -> List[tuple]:
    fid = [i for i in items if i[0] == "fid"]
    clf = [i for i in items if i[0] == "clf"]
    return fid[shard::n_shards] + clf[shard::n_shards]


def _fid_part_root(o, c) -> str:
    return os.path.join(o.run_dir, "fid_parts", str(c))


def _fid_part_dir(o, c) -> str:
    return os.path.join(_fid_part_root(o, c), f"fid_samples_guidance_{o.cond_scale}")


def _item_dir(o, kind, c) -> str:
    return os.path.join(o.run_dir, "class_samples", str(c)) if kind == "clf" else _fid_part_dir(o, c)


def _item_marker(o, kind, c) -> str:
    return os.path.join(o.run_dir, "eval_items", f"{kind}_{c}.json")


def _ckpt_token(o) -> str:
    tj = _read_json(os.path.join(o.run_dir, TRAIN_JSON)) or {}
    return str(tj.get("finished_at") or "base")


def _count_png(d: str) -> int:
    return len([f for f in os.listdir(d) if f.endswith(".png")]) if os.path.isdir(d) else 0


def item_done(o, kind, c, seed, n) -> bool:
    m = _read_json(_item_marker(o, kind, c))
    return bool(m and m.get("seed") == seed and m.get("n") == n and m.get("ckpt") == _ckpt_token(o)
                and _count_png(_item_dir(o, kind, c)) == n)


def eval_runner(o: SimpleNamespace):
    cfg = pipeline_cfg_for_run(o)
    runner_config, runner_args = build_runner(o, cfg, o.run_dir)
    return cfg, runner_config, runner_args


def stage_eval(o: SimpleNamespace, shard: int, n_shards: int) -> dict:
    """Sample this shard's items (classifier: 500/class x 10 classes, FID: 5000/class x 9)."""
    D = _ddpm()
    if o.method == "base":
        link_base_ckpt(o)
    if not os.path.exists(os.path.join(o.run_dir, CKPT_REL)):
        raise SystemExit(f"no checkpoint at {os.path.join(o.run_dir, CKPT_REL)}; run --stage train first")
    t0 = time.time()
    cfg, runner_config, runner_args = eval_runner(o)
    n_classes = int(runner_config.data.n_classes)
    wrec = eval_weights_record(o, runner_config)
    have = _read_json(os.path.join(o.run_dir, EVAL_WEIGHTS_JSON))
    if have and have.get("model_weights_sha256") != wrec["model_weights_sha256"]:
        raise SystemExit("eval shards sampled from different checkpoints; remove eval outputs and rerun")
    _write_json(os.path.join(o.run_dir, EVAL_WEIGHTS_JSON), wrec)
    done = []
    for kind, c, seed in shard_items(eval_items(o, n_classes), shard, n_shards):
        n = o.eval_n_clf if kind == "clf" else o.eval_n_fid
        if item_done(o, kind, c, seed, n):
            continue
        out = _item_dir(o, kind, c)
        shutil.rmtree(out, ignore_errors=True)
        if kind == "clf":
            runner_args.ckpt_folder = o.run_dir  # -> <run_dir>/class_samples/<c>/
            mode = "sample_classes"
        else:
            runner_args.ckpt_folder = _fid_part_root(o, c)  # -> fid_parts/<c>/fid_samples_guidance_<g>/
            mode = "sample_fid"
        seed_everything(seed)  # D13: fixed eval seed right before each sampling call
        D.ar.sample_for_eval(runner_args, runner_config, mode, str(c), n)
        got = _count_png(out)
        if got != n:
            raise RuntimeError(f"{kind} class {c}: expected {n} samples in {out}, found {got}")
        _write_json(_item_marker(o, kind, c), {"seed": seed, "n": n, "ckpt": _ckpt_token(o), "at": _now()})
        done.append(f"{kind}_{c}")
    wall = time.time() - t0
    shard_file = os.path.join(o.run_dir, "eval_shards", f"shard_{shard}_of_{n_shards}.json")
    prev = _read_json(shard_file) or {}
    rec = {"wall_s": float(prev.get("wall_s", 0.0)) + wall, "items": sorted(set(prev.get("items", [])) | set(done)),
           "at": _now()}
    _write_json(shard_file, rec)
    return rec


def merged_fid_dir(o, runner_args_cond_scale: float) -> str:
    """The paper's flat FID folder name, filled with links c<class>_<id>.png."""
    return os.path.join(o.run_dir, f"fid_samples_guidance_{runner_args_cond_scale}_excluded_class_{o.label_to_forget}")


def fid_sample_dirs(o, retained: List[int]) -> List[str]:
    """Per-class FID folders in the order the paper's flat link folder lists them (names
    ``c<class>_<file>`` sorted): classes by the string ``c<class>_``, files sorted inside each.
    Reading these directly gives the identical image array without ~45k links (Helios file quota)."""
    return [_fid_part_dir(o, c) for c in sorted(retained, key=lambda c: f"c{c}_")]


def build_merged_fid_dir(o, retained: List[int]) -> str:
    d = merged_fid_dir(o, o.cond_scale)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    for c in retained:
        src = _fid_part_dir(o, c)
        for f in sorted(os.listdir(src)):
            if f.endswith(".png"):
                os.symlink(os.path.relpath(os.path.join(src, f), d), os.path.join(d, f"c{c}_{f}"))
    return d


def per_class_ra(detail: dict, n_classes: int) -> Dict[str, float]:
    out = {}
    for k, v in detail.items():
        idx = int(k.rsplit("_", 1)[-1])
        name = CIFAR10_CLASSES[idx] if n_classes == 10 and idx < 10 else str(idx)
        out[f"ra/{name}"] = 100.0 * float(v)
    return out


def compute_metrics(o: SimpleNamespace, n_classes: int, device) -> dict:
    """UA / RA (+ per class) / FID with the calls and arguments of
    ablation_regions.compute_ua_ta_fid (UA = 1 - acc on the forget class,
    RA = mean per-class accuracy over the retained classes, FID = TF Inception
    evaluator vs ref_dir). Values in %. Cached per part in eval_metrics.json."""
    from pipeline import classifier_eval, classifier_eval_remaining
    from settings.eval.fid_backend import compute_fid   # fp32 TF evaluator, cached ref stats (FID_EQUIVALENCE.md)
    cache_path = os.path.join(o.run_dir, EVAL_JSON)
    cache = _read_json(cache_path) or {}
    token = _ckpt_token(o)
    if cache.get("ckpt") != token or cache.get("eval_seed") != o.eval_seed:
        cache = {"ckpt": token, "eval_seed": o.eval_seed}
    retained = [c for c in range(n_classes) if c != o.label_to_forget]
    class_samples = os.path.join(o.run_dir, "class_samples")
    if "ua" not in cache:
        clf = classifier_eval(os.path.join(class_samples, str(o.label_to_forget)), "cifar10",
                              o.label_to_forget, o.classifier_ckpt, device)
        cache["ua"] = 100.0 * (1.0 - clf.get("classifier/acc_forgotten", 0.0))
        _write_json(cache_path, cache)
    if "ra" not in cache:
        ta, detail = classifier_eval_remaining(class_samples, o.label_to_forget, n_classes,
                                               o.classifier_ckpt, device)
        if ta is None:
            raise RuntimeError("no retained-class samples for RA")
        cache["ra"] = 100.0 * float(ta)
        cache.update(per_class_ra(detail, n_classes))
        _write_json(cache_path, cache)
    if "fid" not in cache:
        shutil.rmtree(merged_fid_dir(o, o.cond_scale), ignore_errors=True)   # links of older merges
        # only FID is reported (brief 4.1); fp32 on every device so Athena and Helios agree to ~1e-5
        m = compute_fid(o.ref_dir, fid_sample_dirs(o, retained), cache_dir=_fid_cache_dir(o))
        cache.update({"fid": float(m["fid"]), "fid_n_per_class": int(o.eval_n_fid),
                      "fid_n_samples": int(m["n_samples"]), "fid_n_ref": int(m["n_ref"]),
                      "fid_backend": str(m["backend"]), "fid_tf32": bool(m["tf32"])})
        _write_json(cache_path, cache)
    if o.per_class_fid:
        if not o.per_class_ref_root:
            raise SystemExit("--per_class_fid needs --per_class_ref_root (see --build_per_class_ref)")
        for c in retained:
            name = CIFAR10_CLASSES[c] if n_classes == 10 else str(c)
            if f"fid/{name}" in cache:
                continue
            m = compute_fid(os.path.join(o.per_class_ref_root, str(c)), _fid_part_dir(o, c), cache_dir=_fid_cache_dir(o))
            cache[f"fid/{name}"] = float(m["fid"])
            _write_json(cache_path, cache)
    return cache


def _fid_cache_dir(o: SimpleNamespace) -> str:
    """Reference-stat cache shared by all runs of a results root (keyed by the reference folder hash)."""
    root = os.environ.get("BARRIER_FID_CACHE") or os.path.join(
        os.environ.get("SCRATCH", os.path.dirname(os.path.abspath(o.run_dir))), ".cache", "barrier", "fid_ref")
    os.makedirs(root, exist_ok=True)
    return root


def stage_merge(o: SimpleNamespace, chash: str, runlog: RunLogger) -> dict:
    from exp.results_io import environment_info, write_results
    t0 = time.time()
    _, runner_config, _ = eval_runner(o)
    n_classes = int(runner_config.data.n_classes)
    missing = [f"{k}_{c}" for k, c, s in eval_items(o, n_classes)
               if not item_done(o, k, c, s, o.eval_n_clf if k == "clf" else o.eval_n_fid)]
    if missing:
        raise SystemExit(f"eval items missing (run the eval shards first): {missing}")
    ew = _read_json(os.path.join(o.run_dir, EVAL_WEIGHTS_JSON))
    try:
        if o.method == "base":
            WH.check_match(None, ew, base_expected=WH.eval_record(WH.module_tensors(
                torch.load(base_ckpt_path(o.ckpt_folder), map_location="cpu")[0],
                target_module_names(torch.nn.DataParallel(_ddpm().Conditional_Model(runner_config)),
                                    o.targets)))["model_weights_sha256"])
        else:
            WH.check_match(_read_json(os.path.join(o.run_dir, TRAIN_JSON)), ew)
    except WH.WeightsMismatch as exc:
        raise SystemExit(f"{o.run_dir}: {exc}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = compute_metrics(o, n_classes, device)
    try:
        _ddpm().ar.save_class_sample_grids(runlog, o.run_dir, o.label_to_forget)
    except Exception as exc:  # pragma: no cover - grids are cosmetic
        log.warning(f"sample grids failed: {exc}")
    metric_keys = [k for k in cache if k in ("ua", "ra", "fid", "fid_n_per_class", "fid_sfid", "fid_precision",
                                             "fid_recall", "inception_score")
                   or k.startswith("ra/") or k.startswith("fid/")]
    metrics = {k: cache[k] for k in metric_keys if isinstance(cache[k], (int, float)) and np.isfinite(cache[k])}
    shard_walls = [(_read_json(p) or {}).get("wall_s", 0.0)
                   for p in sorted(Path(o.run_dir, "eval_shards").glob("shard_*.json"))]
    merge_wall = time.time() - t0
    tj = _read_json(os.path.join(o.run_dir, TRAIN_JSON))
    train = None
    if o.method != "base":
        if not tj:
            raise SystemExit("train.json missing")
        train = {k: tj.get(k) for k in ("steps", "wall_s", "s_per_step", "peak_mem_gb", "trainable_params",
                                        "trainable_param_names_sha")}
        train.update({"final_ckpt_sha256": tj.get("final_ckpt_sha256"),
                      "setup_wall_s": tj.get("setup_wall_s"), "preserver": tj.get("preserver"),
                      "draw_retain": tj.get("draw_retain"), "grad_mode": tj.get("grad_mode"),
                      "salun_mask": tj.get("salun_mask"), "reused_from": tj.get("reused_from"),
                      "mu_cal": tj.get("mu_cal"), "mu_scale": tj.get("mu_scale"),
                      "restrict_to_forget_subspace": tj.get("restrict_to_forget_subspace")})
    ident = job_identity(o)
    env = environment_info()
    if not env.get("cluster"):
        env["cluster"] = os.environ.get("SLURM_CLUSTER_NAME", "")
    table_tags, proxy = _registry_tags(o, ident["job_id"], chash)
    rec = {
        "schema": 1,
        "run_id": f"{ident['job_id']}@{chash}#{env.get('slurm_job_id') or os.getpid()}",
        "job_id": ident["job_id"], "setting": "ddpm", "method": o.method, "variant": o.variant,
        "seed": int(o.seed), "table_tags": table_tags, "proxy": proxy, "config_hash": chash,
        "resolved_config": o.resolved if o.resolved is not None else
        {"options": training_options(o), "pipeline_cfg": o.pipeline_cfg},
        **env,
        "started_at": (tj or {}).get("started_at") or _now(), "finished_at": _now(),
        "train": train,
        "eval": {"wall_s": float(sum(shard_walls) + merge_wall),
                 "n_samples": {"fid": int(o.eval_n_fid) * (n_classes - 1), "ua": int(o.eval_n_clf),
                               "ra": int(o.eval_n_clf) * (n_classes - 1)},
                 "prompt_list_sha": None, "eval_seed": int(o.eval_seed),
                 "seeding": "seed_everything(eval_seed + offset + class) before each per-class sampling call",
                 "fid_backend": "tf-inception-fp32 (settings/eval/fid_backend.py)", "profile": o.eval_profile,
                 "model_weights_sha256": ew["model_weights_sha256"],
                 "classes": {"forget": int(o.label_to_forget),
                             "forget_name": CIFAR10_CLASSES[o.label_to_forget] if n_classes == 10 else None,
                             "fid_classes": [c for c in range(n_classes) if c != o.label_to_forget]}},
        "metrics": metrics, "status": "complete", "kind": ident["kind"], "row": ident["row"],
    }
    rec["resolved_config"] = json.loads(json.dumps(rec["resolved_config"], default=str))
    write_results(o.run_dir, rec)
    runlog.summary(**metrics)
    return rec


def _registry_tags(o, job_id: str, chash: str):
    """table_tags from exp/registry.py when this run is a registry job with the same hash."""
    if o.resolved is None:
        return [], True
    proxy = bool(o.proxy)
    try:
        from exp.registry import expand, load_plan
        for j in expand(load_plan()):
            if j.job_id == job_id:
                if j.config_hash == chash:
                    return list(j.table_tags), proxy
                log.warning(f"{job_id}: plan hash {j.config_hash} != run hash {chash}; table_tags left empty")
                break
    except Exception as exc:  # pragma: no cover
        log.warning(f"registry lookup failed: {exc}")
    return [], proxy


# --------------------------------------------------------------------------- calibration / references
def draw_retain_batches(o, ctx, n_batches: int = 10) -> List[RetainBatch]:
    """First n retain batches (+ noise, antithetic t) of the seed, on a forked RNG."""
    D = _ddpm()
    out = []
    with torch.random.fork_rng(devices=_cuda_devices()):
        seed_everything(o.seed)
        it = D.cycle(ctx.remain_loader)
        for i in range(n_batches):
            x, c = next(it)
            n = x.size(0)
            x = D.data_transform(ctx.runner_config, x.to(ctx.device))
            e = torch.randn_like(x)
            t = torch.randint(low=0, high=ctx.num_timesteps, size=(n // 2 + 1,)).to(ctx.device)
            t = torch.cat([t, ctx.num_timesteps - t - 1], dim=0)[:n]
            out.append(RetainBatch(x, c.to(ctx.device), e, t, -1 - i))
    return out


def run_calibration(o: SimpleNamespace, ctx) -> dict:
    """Brief §3.1: one optimizer step of the R objective on a deepcopy, then
    mu = mean(alpha * L_retain over 10 retain batches) / L_P(mu=1)."""
    D = _ddpm()
    scratch = copy.deepcopy(ctx.model)
    sctx = SimpleNamespace(**{**vars(ctx), "model": scratch})
    p_unit = PointwiseKeyLoss(mu=1.0, key_seed=o.key_seed)
    t0 = time.time()
    p_unit.setup(scratch, ctx.forget_loader, ctx.remain_loader, list(o.targets), D.ddpm_forward_fn, ctx.device,
                 data_transform_fn=lambda x: D.data_transform(ctx.runner_config, x),
                 betas=ctx.betas, num_timesteps=ctx.num_timesteps)
    ro = SimpleNamespace(**{**vars(o), "variant": "R", "draw_retain": True, "restrict_to_forget_subspace": False})
    prep = prepare_training(ro, sctx)
    retain_fn = prep.preserver.retain_loss_fn

    def base_step(m):
        unlearn_steps(m, prep.preserver, prep.optimizer, prep.criteria, prep.forget_iter, prep.retain_iter,
                      o.label_to_forget, 1, ctx.num_timesteps, ctx.betas, ctx.device, ctx.runner_config,
                      ctx.runner_config.optim.grad_clip, draw_retain=True, grad_mask=prep.grad_mask,
                      log_freq=10 ** 9, grad_mode=o.grad_mode, train_modules=prep.train_modules)

    batches = draw_retain_batches(o, sctx, 10)
    res = calibrate_mu(scratch, p_unit, base_step, retain_fn, o.alpha, batches)
    res.update({"method": o.method, "seed": o.seed, "lr": o.lr, "targets": list(o.targets),
                "wall_s": time.time() - t0, "at": _now()})
    _write_json(os.path.join(o.run_dir, "mu_calibration.json"), res)
    return res


def build_per_class_ref(o: SimpleNamespace, out_dir: str, n_per_class: int = 500) -> None:
    """Per-class reference folders <out>/<c>/ with the images save_base_dataset.py
    selects (first n_per_class train images of each retained class, ToTensor,
    save_image(normalize=True)); i.e. cifar10_without_label_<l> split by class."""
    from torchvision.datasets import CIFAR10
    import torchvision.transforms as transforms
    from torchvision.utils import save_image
    data_path = o.data_path or _resolve_path("../data", prefer_ddpm=True)
    ds = CIFAR10(data_path, transform=transforms.ToTensor())
    counts: Dict[int, int] = {}
    for i, y in enumerate(ds.targets):
        if y == o.label_to_forget or counts.get(y, 0) >= n_per_class:
            continue
        os.makedirs(os.path.join(out_dir, str(y)), exist_ok=True)
        save_image(ds[i][0], os.path.join(out_dir, str(y), f"{i}.png"), normalize=True)
        counts[y] = counts.get(y, 0) + 1
    log.info(f"per-class reference written to {out_dir}: {counts}")


def stage_calibrate(o: SimpleNamespace, chash: str, runlog: RunLogger) -> dict:
    """exp calib job: mu_calibration.json (once) + a results.json (kind calib, proxy)."""
    from exp.results_io import environment_info, write_results
    t0 = time.time()
    path = os.path.join(o.run_dir, "mu_calibration.json")
    res = _read_json(path)
    if not res or res.get("seed") != o.seed or res.get("alpha") != o.alpha:
        res = run_calibration(o, build_context(o))
    ident = job_identity(o)
    env = environment_info()
    if not env.get("cluster"):
        env["cluster"] = os.environ.get("SLURM_CLUSTER_NAME", "")
    table_tags, _ = _registry_tags(o, ident["job_id"], chash)
    rec = {
        "schema": 1, "run_id": f"{ident['job_id']}@{chash}#{env.get('slurm_job_id') or os.getpid()}",
        "job_id": ident["job_id"], "setting": "ddpm", "method": o.method, "variant": o.variant,
        "seed": int(o.seed), "table_tags": table_tags, "proxy": True, "config_hash": chash,
        "resolved_config": json.loads(json.dumps(o.resolved if o.resolved is not None else
                                                 {"options": training_options(o)}, default=str)),
        **env, "started_at": res.get("at") or _now(), "finished_at": _now(), "train": None,
        "eval": {"wall_s": float(res.get("wall_s", 0.0)) + time.time() - t0, "n_samples": {},
                 "prompt_list_sha": None, "eval_seed": None},
        "metrics": {"mu_cal": float(res["mu"]), "L_P_unit": float(res["L_P_unit"]),
                    "alpha_L_retain_mean": float(res["alpha_L_retain_mean"])},
        "status": "complete", "kind": ((o.resolved or {}).get("job") or {}).get("kind", "calib"),
        "row": ident["row"],
    }
    write_results(o.run_dir, rec)
    runlog.summary(**rec["metrics"])
    return rec


# --------------------------------------------------------------------------- main
def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    o = resolve_options(argv)
    if o.build_per_class_ref:
        build_per_class_ref(o, o.build_per_class_ref)
        return 0
    if not o.run_dir:
        o.run_dir = os.environ.get("BARRIER_RUN_DIR")
    if not o.run_dir:
        raise SystemExit("--run_dir is required")
    os.makedirs(o.run_dir, exist_ok=True)
    chash = run_config_hash(o)
    runlog = RunLogger(o.run_dir, {"options": training_options(o), "config_hash": chash},
                       name=job_identity(o)["job_id"], group="ddpm")
    if o.calibrate_mu:
        ctx = build_context(o)
        res = run_calibration(o, ctx)
        log.info(f"mu calibration: mu={res['mu']:.6g} -> {o.run_dir}/mu_calibration.json")
        return 0
    stage = o.stage or "all"
    if stage == "calibrate":
        stage_calibrate(o, chash, runlog)
        runlog.finish()
        return 0
    if stage == "all" and o.eval_only:
        stage = "evalmerge"
    if stage in ("all", "train"):
        stage_train(o, chash, runlog)
    if o.skip_eval and stage == "all":
        runlog.finish()
        return 0
    if stage in ("all", "eval", "evalmerge"):
        n_shards = o.n_shards or 1
        shards = [o.shard or 0] if stage == "eval" else range(n_shards)
        for s in shards:
            stage_eval(o, s, n_shards)
    if stage in ("all", "merge", "evalmerge"):
        rec = stage_merge(o, chash, runlog)
        log.info(f"results: {rec['metrics']}")
    runlog.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
