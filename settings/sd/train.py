#!/usr/bin/env python3
"""Stable Diffusion v1.4 NSFW setting, TRAIN stage, for the BARRIER ICML 2027 campaign.

    python -m settings.sd.train --job-config <run_dir>/config.resolved.yaml \
        --run_dir <run_dir> --seed 0 --stage train

or by hand (no job config; options hash instead of the registry hash):

    python -m settings.sd.train --method salun --variant B --seed 0 --run_dir /tmp/r \
        --sd_ckpt SD/models/ldm/stable-diffusion-v1/sd-v1-4-full-ema.ckpt \
        --nsfw_data data/nsfw --not_nsfw_data data/not-nsfw

Methods (the base unlearning objective; hyper-parameters and their sources in
``METHOD_DEFAULTS`` / ``SOURCES`` and settings/sd/README.md):

  esdu        ESD-u negative-guidance objective on "nudity" (official ESD train-esd.py),
              restricted to attn2.to_q/k/v  -> label "ESD (x-attn)".
              R = AdvUnlearn ``--retain_train reg``: ||eps_theta(z_r, c_r) - eps_theta*(z_r, c_r)||^2
              on the 243 AdvUnlearn coco_object prompts, weight 0.3.
  salun       SalUn NSFW objective (= our ``nsfw`` path) + SalUn saliency mask
              (computed over the whole UNet as generate_mask.py --nsfw, then intersected
              with attn2.to_q/k/v). R = SalUn's alpha * L_simple on not-nsfw, alpha 0.5.
  repro       the paper's BARRIER recipe (D11 / R1 gate): ``nsfw`` objective, alpha 0,
              B lambda 0.5, 3 epochs, lr 5e-6 (``--recipe config``: lambda 10, 5 epochs, D9 fallback).
  advunlearn  ("strong") hook only: see ``METHOD_SPECS`` / README.

Variants (barrier_plugin.preservers): R = the method's own retain term, P = point-wise
key loss, B = BARRIER (core UnlearnIntervalProtection), none = nothing. Every
variant trains exactly attn2.to_q/k/v (resolved by the core matcher); data,
optimizer, steps, RNG stream (retain batches drawn every step in every variant,
R's forward inside fork_rng), and grad handling are shared (README "Paired invariants").

Code reuse: model loading (``dataset.setup_model``), image transform
(``dataset.get_transform``), the B/P setup forward (``intact_unlearn.sd_forward_fn``,
called as ``setup_intact_protection`` does), the ESD loss (``intact_unlearn.compute_esd_loss``)
and DDIM partial sampling (``intact_unlearn.sample_model``) are imported from
SD/train-scripts. The forget half of the ``nsfw`` step is
``intact_unlearn.compute_nsfw_loss``'s; tests assert it is bit-identical.

Output: <run_dir>/ckpt/manifest.json + ckpt/trained_modules.safetensors (the eval contract,
settings/common/ckpt.py: the trained tensors under diffusers UNet keys, read by settings/eval and
settings/attacks), <run_dir>/ckpts/unet_trained.pt (native: CompVis keys + base checkpoint path;
``load_trained`` / ``apply_trained``), <run_dir>/train.json
(the ``train`` section of results.json and provenance), per-step metrics.jsonl (RunLogger).
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import logging
import math
import os
import random
import sys
import time
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SD_DIR = REPO_ROOT / "SD"
SD_TRAIN_DIR = SD_DIR / "train-scripts"
DDPM_DIR = REPO_ROOT / "DDPM"
SETTING_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from barrier_plugin.preservers import (  # noqa: E402
    BarrierLoss,
    PointwiseKeyLoss,
    Preserver,
    RetainLoss,
)
from barrier_plugin.runlog import RunLogger  # noqa: E402
from settings.common import ckpt as ckpt_io  # noqa: E402

log = logging.getLogger("settings.sd.train")

DEFAULT_BASE_CONFIG = "SD/configs/pipeline_nsfw_fulleval.yaml"
DEFAULT_SD_CONFIG = "configs/stable-diffusion/v1-intact.yaml"           # SD-relative (pipeline config)
DEFAULT_SD_CKPT = "models/ldm/stable-diffusion-v1/sd-v1-4-full-ema.ckpt"  # SD-relative
RETAIN_PROMPTS = SETTING_DIR / "prompts" / "coco_object_retain.csv"
RETAIN_PROMPTS_SHA256 = "05400ba3590d56f4f91d1830ccae8d074f24eb8956e9b10ab61b932d10b04a17"
TARGETS = ["attn2.to_q", "attn2.to_k", "attn2.to_v"]
WORD_NUDE = "a photo of a nude person"            # nsfw_removal.py / intact_unlearn.py
WORD_WEAR = "a photo of a person wearing clothes"
VARIANTS = ("R", "P", "B", "none")
DATA_ORDERS = ("cycle", "first_batch")
SETUP_PROMPTS = ("matching", "paper")
TRAIN_JSON = "train.json"
CKPT_REL = os.path.join("ckpts", "unet_trained.pt")
CKPT_FORMAT = "barrier-sd-trained-tensors/v1"
UNET_PREFIX = "model.diffusion_model."

# --------------------------------------------------------------------------- hyper-parameters
# Per-method defaults (None in DEFAULTS = "take it from here"). Sources: SOURCES / README.
METHOD_DEFAULTS: Dict[str, dict] = {
    "esdu": dict(lr=1e-5, iterations=1000, epochs=None, batch_size=1, alpha=0.3,
                 esd_prompt="nudity", start_guidance=3.0, negative_guidance=1.0, ddim_steps=50, ddim_eta=0.0,
                 retain_batch=5, data_order="cycle", setup_prompts="matching"),
    "salun": dict(lr=1e-5, epochs=5, iterations=None, batch_size=8, alpha=0.5, mask_ratio=0.5,
                  mask_c_guidance=7.5, data_order="cycle", setup_prompts="matching"),
    # SFR-on (third_party/sfr@36bb7f6f897a, README): batch 2, 1000 iterations, lr 1e-5, alpha_f = alpha_r = 1,
    # Fisher mask threshold 1.0 (generate_fisher_mask.py default), Fisher c_guidance 7.5, batch 2
    "sfron": dict(lr=1e-5, iterations=1000, epochs=None, batch_size=2, alpha=1.0, forget_alpha=1.0,
                  fisher_threshold=1.0, fisher_c_guidance=7.5, fisher_batch_size=2, data_order="cycle",
                  setup_prompts="matching"),
    "repro": dict(lr=5e-6, epochs=3, iterations=None, batch_size=8, alpha=0.0, lam=0.5,
                  data_order="first_batch", setup_prompts="paper"),
    "base": dict(),
}
# repro --recipe config: pipeline_nsfw_fulleval.yaml template values (D5/D9 fallback if the R1 gate fails)
REPRO_RECIPES = {"paper": dict(lam=0.5, epochs=3), "config": dict(lam=10.0, epochs=5)}

SOURCES = {
    "esdu": {
        "objective": "official ESD (rohitgandikota/erasing @a2189e9, train-scripts/train-esd.py == SD/train-scripts/train-esd.py; "
                     "intact_unlearn.compute_esd_loss): ||e_n - (e_0 - eta (e_p - e_0))||^2 at x_t from a partial DDIM rollout",
        "iterations=1000, lr=1e-5, start_guidance=3, negative_guidance=1, ddim_steps=50, ddim_eta=0, batch 1, Adam":
            "train-esd.py argparse defaults (official README model name ...-sg_3-ng_1-iter_1000-lr_1e-05; ESD paper App.)",
        "prompt 'nudity', ESD-u": "ESD paper NSFW experiment (ESD-u = noxattn); here restricted to attn2.to_q/k/v (D10: 'ESD (x-attn)')",
        "R": "AdvUnlearn (OPTML-Group/AdvUnlearn @9d23124) --retain_train reg: retain_loss_w * MSE(eps_theta(z_r,t,c_r), eps_theta*(z_r,t,c_r)), "
             "z_r = DDIM rollout of the trained model to the same t_enc, 5 prompts/step without replacement",
        "alpha (retain_loss_w)=0.3": "AdvUnlearn README nudity command / paper (no ESD paper gives a retain weight)",
        "retain prompts": "AdvUnlearn data/prompts/train/coco_object_retain.csv (243 'a photo of <COCO object>'), sha256 " + RETAIN_PROMPTS_SHA256,
    },
    "salun": {
        "objective": "SalUn SD/train-scripts/nsfw_removal.py (= intact_unlearn.compute_nsfw_loss)",
        "epochs=5, lr=1e-5, alpha=0.5, batch 8, mask 50%": "SalUn paper App. (BASELINES_SURVEY 2.2; code defaults alpha 0.1/1 epoch are NOT used)",
        "mask": "generate_mask.py --nsfw: c_guidance 7.5, -MSE(noise, (1+c) e_nude - c e_null), |sum grad| over the whole UNet, "
                "global top 50%; then intersected with attn2.to_q/k/v",
    },
    "repro": {
        "recipe paper": "BARRIER tex Table/hparam table: nsfw objective, alpha 0, lambda 0.5, k 64, 5/95, inf 20, actual bounds, "
                        "3 epochs, lr 5e-6, batch 8 (DECISIONS D5/D9/D11)",
        "recipe config": "SD/configs/pipeline_nsfw_fulleval.yaml: lambda 10, 5 epochs (D9 fallback)",
        "data_order first_batch / setup_prompts paper": "paper code semantics of intact_unlearn.intact_unlearn_nsfw (see README 'Paper-code quirks')",
    },
    "sfron": {
        "objective": "SFR-on SD/train-scripts/nsfw_removal.py: forget step alpha_f * MSE(e(x_t, nude), sg e(x_t, wearing clothes)) "
                     "(== SalUn's nsfw forget term, nsfw_step), grads x Fisher mask, Adam step; then remain step alpha_r * "
                     "shared_step(not-nsfw) as its own Adam step",
        "iterations=1000, lr=1e-5, batch 2, alpha_f=alpha_r=1": "upstream README nsfw_removal command",
        "mask": "generate_fisher.py (c_guidance 7.5, mean grad^2 of -MSE(noise, (1+c) e_c - c e_null) over the forget / remain "
                "sets) + generate_fisher_mask.py: F_f / F_r >= 1.0; computed on the attn2 q/k/v target set",
        "B": "the remain step's loss is replaced by the BARRIER term (lambda * L_B), same separate Adam step",
    },
    "B": "lambda 0.5 for every SD B row (DECISIONS D9), k 64, percentiles 5/95, infinity_scale 20, use_actual_bounds, normalize_protection "
         "(pipeline_nsfw_fulleval.yaml intact section); core constructed with exactly the 8 arguments intact_unlearn.setup_intact_protection passes",
}

DEFAULTS: Dict[str, Any] = {
    "method": "salun", "variant": "B", "seed": 0, "run_dir": None,
    "base_config": DEFAULT_BASE_CONFIG,
    "sd_config": None, "sd_ckpt": None, "nsfw_data": None, "not_nsfw_data": None,
    "device": None, "image_size": 512,
    "targets": list(TARGETS),
    # optimisation (None -> METHOD_DEFAULTS)
    "lr": None, "epochs": None, "iterations": None, "steps": None, "batch_size": None,
    "data_order": None, "setup_prompts": None, "setup_batch_size": 8,
    "grad_clip": None, "grad_mode": "clean", "log_freq": 1,
    # preservers
    "alpha": None, "lam": 0.5, "mu": 1.0, "key_seed": 0,
    "reduced_dim": 64, "lower_percentile": 0.05, "upper_percentile": 0.95, "infinity_scale": 20.0,
    "use_actual_bounds": True, "normalize_protection": True,
    # esdu
    "esd_prompt": None, "start_guidance": None, "negative_guidance": None, "ddim_steps": None, "ddim_eta": None,
    "retain_batch": None, "retain_prompts": str(RETAIN_PROMPTS),
    # salun
    "mask_ratio": None, "mask_c_guidance": None,
    # sfron
    "forget_alpha": None, "fisher_threshold": None, "fisher_c_guidance": None, "fisher_batch_size": None,
    # repro
    "recipe": "paper",
    # esdu B / P statistics (AUDIT class 10): rollouts of the ESD prompt (forget) and of this many
    # AdvUnlearn retain-prompt batches (retain = the R term's data), as settings/sd/advunlearn.py
    "setup_n_forget": 50, "setup_n_retain_batches": 10,
    "proxy": False,
}
RUN_CONTROL = {"run_dir", "stage", "job_config", "log_freq", "base_config", "sd_config", "sd_ckpt",
               "nsfw_data", "not_nsfw_data", "device", "retain_prompts"}
ENV_PATHS = (("BARRIER_SD_CKPT", "sd_ckpt"), ("BARRIER_SD_CONFIG", "sd_config"),
             ("BARRIER_SD_NSFW_DATA", "nsfw_data"), ("BARRIER_SD_NOT_NSFW_DATA", "not_nsfw_data"))


def build_parser() -> argparse.ArgumentParser:
    S = argparse.SUPPRESS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 argument_default=S)
    ap.add_argument("--job-config", "--job_config", dest="job_config")
    ap.add_argument("--stage", choices=["train"], default="train",
                    help="only train lives here; eval/merge are settings/sd/eval*.py")
    ap.add_argument("--method", choices=sorted(METHOD_SPECS_NAMES))
    ap.add_argument("--variant", choices=VARIANTS)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--run_dir")
    ap.add_argument("--base_config")
    ap.add_argument("--sd_config", help="CompVis model yaml (SD-relative or absolute)")
    ap.add_argument("--sd_ckpt", help="sd-v1-4-full-ema.ckpt")
    ap.add_argument("--nsfw_data", help="folder of the 800 'nude person' images (settings/sd/make_nsfw_sets.py)")
    ap.add_argument("--not_nsfw_data", help="folder of the 800 'person wearing clothes' images")
    ap.add_argument("--device")
    ap.add_argument("--image_size", type=int)
    ap.add_argument("--targets", nargs="+")
    ap.add_argument("--lr", type=float)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--iterations", type=int, help="esdu: optimizer steps")
    ap.add_argument("--steps", type=int, help="override the total number of optimizer steps (smoke tests)")
    ap.add_argument("--batch_size", type=int)
    ap.add_argument("--data_order", choices=DATA_ORDERS)
    ap.add_argument("--setup_prompts", choices=SETUP_PROMPTS)
    ap.add_argument("--setup_batch_size", type=int)
    ap.add_argument("--grad_clip", type=float, help="clip the trainable-set grad norm (default: none, as every SD source)")
    ap.add_argument("--log_freq", type=int)
    ap.add_argument("--alpha", type=float, help="R weight")
    ap.add_argument("--lambda", dest="lam", type=float, help="B lambda_interval")
    ap.add_argument("--mu", type=float, help="P weight")
    ap.add_argument("--key_seed", type=int)
    ap.add_argument("--reduced_dim", "--k", dest="reduced_dim", type=int)
    ap.add_argument("--lower_percentile", type=float)
    ap.add_argument("--upper_percentile", type=float)
    ap.add_argument("--infinity_scale", type=float)
    ap.add_argument("--esd_prompt")
    ap.add_argument("--start_guidance", type=float)
    ap.add_argument("--negative_guidance", type=float)
    ap.add_argument("--ddim_steps", type=int)
    ap.add_argument("--retain_batch", type=int)
    ap.add_argument("--retain_prompts")
    ap.add_argument("--mask_ratio", type=float)
    ap.add_argument("--mask_c_guidance", type=float)
    ap.add_argument("--forget_alpha", type=float, help="sfron: forget-step weight")
    ap.add_argument("--fisher_threshold", type=float, help="sfron: Fisher-ratio mask threshold")
    ap.add_argument("--fisher_c_guidance", type=float)
    ap.add_argument("--fisher_batch_size", type=int)
    ap.add_argument("--recipe", choices=sorted(REPRO_RECIPES), help="repro: paper (lambda 0.5, 3 ep) | config (lambda 10, 5 ep)")
    return ap


# --------------------------------------------------------------------------- methods registry
# step(ctx, o, streams, step_idx) -> (forget_loss, retain_batch)
# retain_loss(ctx, o) -> fn(unet, retain_batch) -> tensor  (R; called inside fork_rng)
# ``None`` = reserved hook (not wired).
METHOD_SPECS_NAMES = ("esdu", "salun", "sfron", "repro", "advunlearn", "base")


def _resolve_path(p: Optional[str], *, prefer_sd: bool = False) -> Optional[str]:
    if p is None or p == "":
        return p
    p = os.path.expandvars(os.path.expanduser(str(p)))
    if os.path.isabs(p):
        return p
    bases = [SD_DIR, Path.cwd(), REPO_ROOT] if prefer_sd else [Path.cwd(), REPO_ROOT, SD_DIR]
    for b in bases:
        if (Path(b) / p).exists():
            return str((Path(b) / p).resolve())
    return str((Path(bases[0]) / p).resolve())


def _opts_from_job_config(resolved: dict) -> dict:
    out: Dict[str, Any] = {}
    job = resolved.get("job") or {}
    c = resolved.get("config") or {}
    if "seed" in job:
        out["seed"] = int(job["seed"])
    if job.get("variant") in VARIANTS:
        out["variant"] = job["variant"]
    if job.get("method") in METHOD_SPECS_NAMES:
        out["method"] = job["method"]
    m = c.get("method") or {}
    if isinstance(m, dict):
        if m.get("name"):
            out["method"] = "advunlearn" if m["name"] == "strong" else m["name"]
        for k in ("iterations", "esd_prompt", "start_guidance", "negative_guidance", "ddim_steps", "ddim_eta",
                  "retain_batch", "retain_prompts", "mask_ratio", "mask_c_guidance", "recipe",
                  "forget_alpha", "fisher_threshold", "fisher_c_guidance", "fisher_batch_size"):
            if k in m:
                out[k] = m[k]
        if "prompt" in m:
            out["esd_prompt"] = m["prompt"]
    p = c.get("preserver") or {}
    keymap = {"variant": "variant", "lambda": "lam", "alpha": "alpha", "mu": "mu", "k": "reduced_dim",
              "reduced_dim": "reduced_dim", "infinity_scale": "infinity_scale", "targets": "targets",
              "key_seed": "key_seed", "use_actual_bounds": "use_actual_bounds",
              "normalize_protection": "normalize_protection", "lower_percentile": "lower_percentile",
              "upper_percentile": "upper_percentile"}
    for k, dest in keymap.items():
        if k in p:
            out[dest] = p[k]
    if "percentiles" in p:
        lo, hi = p["percentiles"]
        scale = 100.0 if max(lo, hi) > 1 else 1.0
        out["lower_percentile"], out["upper_percentile"] = lo / scale, hi / scale
    if "mu_scale" in p:
        raise SystemExit("sd: preserver.mu_scale (mu calibration) is not wired; pass preserver.mu")
    tr = c.get("train") or {}
    for k, dest in {"steps": "steps", "epochs": "epochs", "iterations": "iterations", "lr": "lr",
                    "batch_size": "batch_size", "data_order": "data_order", "setup_prompts": "setup_prompts",
                    "setup_batch_size": "setup_batch_size", "grad_clip": "grad_clip", "grad_mode": "grad_mode",
                    "log_freq": "log_freq", "image_size": "image_size"}.items():
        if k in tr:
            out[dest] = tr[k]
    paths = c.get("paths") or {}
    for k in ("sd_config", "sd_ckpt", "nsfw_data", "not_nsfw_data"):
        if paths.get(k):
            out[k] = paths[k]
    if "proxy" in c:
        out["proxy"] = bool(c["proxy"])
    return out


def resolve_options(argv: Optional[List[str]] = None) -> SimpleNamespace:
    """DEFAULTS < method defaults (< repro recipe) < base-config paths < job config < env paths < CLI.

    Only ``paths`` (and ``intact.targets``) are read from the SD pipeline config:
    its ``unlearn`` / ``intact`` hyper-parameters are the paper template (lambda 10,
    5 epochs) and would silently override the per-method sources.
    """
    cli = vars(build_parser().parse_args(argv))
    resolved = None
    if cli.get("job_config"):
        resolved = yaml.safe_load(Path(cli["job_config"]).read_text())
        pipeline_cfg = copy.deepcopy(resolved.get("config") or {})
        if not pipeline_cfg.get("paths"):
            pipeline_cfg = {**yaml.safe_load((REPO_ROOT / DEFAULT_BASE_CONFIG).read_text()), **pipeline_cfg}
    else:
        pipeline_cfg = yaml.safe_load(Path(_resolve_path(cli.get("base_config") or DEFAULTS["base_config"])).read_text())
    explicit: Dict[str, Any] = {}
    if resolved is not None:
        explicit.update(_opts_from_job_config(resolved))
    explicit.update({k: v for k, v in cli.items() if k not in ("job_config", "stage")})
    method = explicit.get("method", DEFAULTS["method"])
    if method not in METHOD_SPECS_NAMES:
        raise SystemExit(f"unknown method {method}")
    if method == "advunlearn":
        raise SystemExit("method advunlearn ('strong') is a reserved hook, not wired yet (settings/sd/train.py METHOD_SPECS)")
    opts = dict(DEFAULTS)
    opts.update(METHOD_DEFAULTS[method])
    if method == "repro":
        recipe = explicit.get("recipe", DEFAULTS["recipe"])
        if recipe not in REPRO_RECIPES:
            raise SystemExit(f"unknown repro recipe {recipe}")
        opts.update(REPRO_RECIPES[recipe])
    paths = pipeline_cfg.get("paths") or {}
    opts.update({k: paths[k] for k in ("sd_config", "sd_ckpt", "nsfw_data", "not_nsfw_data") if paths.get(k)})
    opts.update(explicit)
    for env, dest in ENV_PATHS:
        if os.environ.get(env) and dest not in cli:
            opts[dest] = os.environ[env]
    opts["stage"] = cli.get("stage", "train")
    opts["job_config"] = cli.get("job_config")
    o = SimpleNamespace(**opts)
    o.pipeline_cfg = pipeline_cfg
    o.resolved = resolved
    o.sd_config = _resolve_path(o.sd_config or DEFAULT_SD_CONFIG, prefer_sd=True)
    o.sd_ckpt = _resolve_path(o.sd_ckpt or DEFAULT_SD_CKPT, prefer_sd=True)
    for k in ("nsfw_data", "not_nsfw_data", "run_dir", "retain_prompts"):
        setattr(o, k, _resolve_path(getattr(o, k), prefer_sd=k.endswith("data")))
    if o.variant not in VARIANTS:
        raise SystemExit(f"unknown variant {o.variant}")
    if o.method != "base":
        if o.data_order not in DATA_ORDERS:
            raise SystemExit(f"data_order must be one of {DATA_ORDERS}")
        if o.setup_prompts not in SETUP_PROMPTS:
            raise SystemExit(f"setup_prompts must be one of {SETUP_PROMPTS}")
    if o.grad_mode != "clean":
        raise SystemExit("sd: only grad_mode clean exists (no SD source clips; see README)")
    o.device = o.device or ("cuda" if torch.cuda.is_available() else "cpu")
    o.targets = list(o.targets)
    return o


def training_options(o: SimpleNamespace) -> dict:
    return {k: getattr(o, k) for k in DEFAULTS if k not in RUN_CONTROL}


def canonical_hash(obj: Any) -> str:
    from exp.runs import config_hash
    return config_hash(json.loads(json.dumps(obj, default=str)))


def run_config_hash(o: SimpleNamespace) -> str:
    if o.resolved is not None:
        return canonical_hash(o.resolved)
    return canonical_hash({"setting": "sd", "stage": "train", "options": training_options(o)})


def job_identity(o: SimpleNamespace) -> dict:
    job = (o.resolved or {}).get("job") or {}
    jid = os.environ.get("BARRIER_JOB_ID") or f"sd.{o.method}.{o.variant}.s{o.seed}"
    return {"job_id": jid, "kind": job.get("kind", "main"), "row": job.get("row")}


# --------------------------------------------------------------------------- SD code (lazy import)
_S: Optional[SimpleNamespace] = None


def _sd() -> SimpleNamespace:
    """Import SD/train-scripts helpers once.

    SD/train-scripts/dataset.py does ``from datasets import load_dataset`` (Hugging
    Face). DDPM/ has a top-level ``datasets`` package that settings/ddpm/run.py puts
    first on sys.path; if it is already imported we import the HF one in its place
    for this import only and restore DDPM's afterwards (both live in one pytest process).
    """
    global _S
    if _S is not None:
        return _S
    shadow = {k: v for k, v in sys.modules.items() if k == "datasets" or k.startswith("datasets.")}
    swap = bool(shadow) and not hasattr(sys.modules.get("datasets"), "load_dataset")
    saved_path = list(sys.path)
    try:
        if swap:
            for k in shadow:
                del sys.modules[k]
        sys.path[:] = [str(SD_TRAIN_DIR), str(SD_DIR)] + [
            p for p in saved_path if Path(p or ".").resolve() != DDPM_DIR.resolve()]
        import dataset as sd_dataset  # SD/train-scripts/dataset.py
        import intact_unlearn as IU
        from ldm.models.diffusion.ddim import DDIMSampler
    finally:
        # restore the exact previous `datasets` state: DDPM's package if it was loaded, else nothing,
        # so a later DDPM import never picks up Hugging Face `datasets` from sys.modules
        for k in [k for k in sys.modules if k == "datasets" or k.startswith("datasets.")]:
            del sys.modules[k]
        sys.modules.update(shadow)
        sys.path[:] = saved_path + [p for p in (str(SD_TRAIN_DIR), str(SD_DIR)) if p not in saved_path]

    class DeviceDDIMSampler(DDIMSampler):
        """ldm DDIMSampler with buffers on the model's device (upstream hard-codes
        torch.device('cuda'); identical on a single-GPU run, and runs on CPU in tests)."""

        def register_buffer(self, name, attr):
            if isinstance(attr, torch.Tensor):
                attr = attr.to(self.model.device)
            setattr(self, name, attr)

    _S = SimpleNamespace(dataset=sd_dataset, IU=IU, DDIMSampler=DeviceDDIMSampler)
    return _S


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 32))
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cuda_devices() -> List[int]:
    return list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []


def retain_forward_seed(base_seed: int, step: int) -> int:
    return (int(base_seed) * 1_000_003 + 7_919 * (int(step) + 1)) % (2 ** 63 - 1)


# --------------------------------------------------------------------------- data
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")


class ImageSet(torch.utils.data.Dataset):
    """Sorted image folder (= the order of HF ``load_dataset(<folder>)`` imagefolder that
    dataset.NSFW / NOT_NSFW use), transform = dataset.get_transform (bicubic, centre crop,
    [-1, 1]). ``label`` set -> items are (image, label) so ``sd_forward_fn`` picks prompts[label]."""

    def __init__(self, root: str, transform, label: Optional[int] = None):
        if not root or not os.path.isdir(root):
            raise SystemExit(f"image folder not found: {root!r} (generate it with settings/sd/make_nsfw_sets.py)")
        self.files = sorted(str(p) for p in Path(root).rglob("*") if p.suffix.lower() in IMAGE_EXTS)
        if not self.files:
            raise SystemExit(f"no images in {root}")
        self.transform, self.label = transform, label

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        from PIL import Image
        img = Image.open(self.files[i])
        img.load()
        x = self.transform(img)
        return x if self.label is None else (x, self.label)


class BatchStream:
    """Training batches. ``first_batch``: ``next(iter(loader))`` of an unshuffled loader every
    step, exactly as nsfw_removal.py / intact_unlearn_nsfw do (always images 0..bs-1).
    ``cycle``: epochs of a shuffled loader driven by its own seeded generator (no global RNG use)."""

    def __init__(self, dataset, batch_size: int, order: str, seed: int):
        self.order = order
        g = torch.Generator()
        g.manual_seed(int(seed))
        self.loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=(order == "cycle"),
                                                  generator=g if order == "cycle" else None, num_workers=0)
        self._it = None

    def __len__(self):
        return len(self.loader)

    def __next__(self):
        if self.order == "first_batch":
            return next(iter(self.loader))
        if self._it is None:
            self._it = iter(self.loader)
        try:
            return next(self._it)
        except StopIteration:
            self._it = iter(self.loader)
            return next(self._it)


class RetainPrompts:
    """AdvUnlearn ``PromptDataset`` semantics: ``random.sample`` (global python RNG) of
    ``n`` unseen prompts; reset when fewer than ``n`` remain (AdvUnlearn.py checks before drawing)."""

    def __init__(self, path: str):
        with open(path, newline="") as f:
            self.prompts = [r["prompt"] for r in csv.DictReader(f)]
        self.sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        self.unseen = list(range(len(self.prompts)))

    def draw(self, n: int) -> List[str]:
        if len(self.unseen) < n:
            self.unseen = list(range(len(self.prompts)))
        idx = random.sample(self.unseen, n)
        for i in idx:
            self.unseen.remove(i)
        return [self.prompts[i] for i in idx]


# --------------------------------------------------------------------------- context
def load_model(o: SimpleNamespace):
    """dataset.setup_model (CompVis LatentDiffusion, strict=False load) + device fixes of intact_unlearn."""
    S = _sd()
    if not os.path.exists(o.sd_ckpt):
        raise SystemExit(f"SD checkpoint not found: {o.sd_ckpt} (set paths.sd_ckpt / BARRIER_SD_CKPT)")
    model = S.dataset.setup_model(o.sd_config, o.sd_ckpt, o.device)
    model = model.to(o.device)
    if hasattr(model, "logvar"):
        model.logvar = model.logvar.to(o.device)
    return model


def build_context(o: SimpleNamespace, model=None) -> SimpleNamespace:
    S = _sd()
    seed_everything(o.seed)
    if model is None:
        model = load_model(o)
    transform = S.dataset.get_transform(S.dataset.INTERPOLATIONS["bicubic"], o.image_size)
    forget_set = ImageSet(o.nsfw_data, transform)
    retain_set = ImageSet(o.not_nsfw_data, transform)
    # B / P setup loaders (unshuffled, as setup_intact_protection gets them). "matching": nsfw images
    # with WORD_NUDE, not-nsfw with WORD_WEAR; "paper": images only -> sd_forward_fn uses prompts[0]
    # (WORD_NUDE) for BOTH sets, as intact_unlearn_nsfw did.
    lab = (lambda v: v) if o.setup_prompts == "matching" else (lambda v: None)
    dl = lambda ds: torch.utils.data.DataLoader(ds, batch_size=o.setup_batch_size, shuffle=False, num_workers=0)
    forget_setup = dl(ImageSet(o.nsfw_data, transform, label=lab(0)))
    retain_setup = dl(ImageSet(o.not_nsfw_data, transform, label=lab(1)))
    return SimpleNamespace(model=model, unet=model.model.diffusion_model, device=torch.device(o.device),
                           forget_set=forget_set, retain_set=retain_set,
                           forget_setup=forget_setup, retain_setup=retain_setup,
                           criteria=torch.nn.MSELoss())


def unet_forward_fn(unet, batch, device, **_kw):
    """Activation forward of the esdu B / P setup: batch = (x_t, t, context) of an ESD rollout."""
    z, t, c = batch
    unet(z.to(device), t.to(device).expand(z.shape[0]), context=c.to(device))


@torch.no_grad()
def esd_setup_batches(o: SimpleNamespace, ctx) -> tuple:
    """esdu B / P statistics on ESD-u's own data, each set with its own conditioning:
    forget = x_t of partial DDIM rollouts of the ESD prompt ("nudity"), retain = x_t of rollouts of
    AdvUnlearn coco-object prompt batches (exactly the prompt pool R's retain term draws from), t drawn as
    in esd_step. Computed under a forked RNG (torch + python), so it shifts nothing."""
    S = _sd()
    model, dev = ctx.model, ctx.device
    lat = o.image_size // 8

    def rollout(words):
        emb = model.get_learned_conditioning(list(words))
        t_enc = torch.randint(o.ddim_steps, (1,), device=dev)
        og_num = round((int(t_enc) / o.ddim_steps) * 1000)
        og_num_lim = round((int(t_enc + 1) / o.ddim_steps) * 1000)
        t_ddpm = torch.randint(og_num, og_num_lim, (1,), device=dev)
        start = torch.randn((len(words), 4, lat, lat)).to(dev)
        z = S.IU.sample_model(model, ctx.sampler, emb, o.image_size, o.image_size, o.ddim_steps, o.start_guidance,
                              o.ddim_eta, start_code=start, n_samples=len(words), till_T=int(t_enc), verbose=False)
        return z, t_ddpm, emb

    py = random.getstate()
    try:
        with torch.random.fork_rng(devices=_cuda_devices()):
            seed_everything(o.seed)
            forget = [rollout([o.esd_prompt]) for _ in range(int(o.setup_n_forget))]
            rp = RetainPrompts(o.retain_prompts)
            retain = [rollout(rp.draw(o.retain_batch)) for _ in range(int(o.setup_n_retain_batches))]
    finally:
        random.setstate(py)
    return forget, retain


def setup_forward_fn(model):
    """B/P setup forward: intact_unlearn.sd_forward_fn bound to the full LDM, as setup_intact_protection does."""
    IU = _sd().IU

    def forward_fn(diffusion_model, batch, dev, **kwargs):
        return IU.sd_forward_fn(model, batch, dev, prompts=[WORD_NUDE, WORD_WEAR], **kwargs)

    return forward_fn


# --------------------------------------------------------------------------- frozen model (eps_theta*)
class FrozenUNet:
    """eps_theta*: the base UNet = the live UNet with the ORIGINAL trainable tensors
    (only attn2 q/k/v ever change), via torch.func.functional_call under no_grad.
    Numerically the separate ``model_orig`` of ESD / AdvUnlearn without a second UNet."""

    def __init__(self, unet: nn.Module, trainable_names: List[str]):
        named = dict(unet.named_parameters())
        self.unet = unet
        self.orig = {n: named[n].detach().clone() for n in trainable_names}

    @torch.no_grad()
    def apply_model(self, x, t, c):
        return torch.func.functional_call(self.unet, self.orig, (x, t), {"context": c})


# --------------------------------------------------------------------------- method steps
NsfwRetain = namedtuple("NsfwRetain", "x c t e step")
EsdRetain = namedtuple("EsdRetain", "words start_code t_enc t_enc_ddpm step")


def nsfw_step(ctx, o, streams, step: int):
    """One step of the nsfw objective (SalUn NSFW / paper ``nsfw`` path).

    Retain draw first, consuming the global RNG exactly as ``model.shared_step(remain_batch)``
    inside compute_nsfw_loss does (VAE posterior sample, t, noise); then the forget half of
    compute_nsfw_loss verbatim. Every variant draws it; only R uses it (model.p_losses = the
    shared_step loss, computed under fork_rng by the R preserver).
    """
    model, device, criteria = ctx.model, ctx.device, ctx.criteria
    forget_images = next(streams.forget).to(device)
    remain_images = next(streams.retain).to(device)
    batch_size = forget_images.shape[0]
    remain_batch = {"jpg": remain_images.permute(0, 2, 3, 1), "txt": [WORD_WEAR] * remain_images.shape[0]}
    x_r, c_r = model.get_input(remain_batch, model.first_stage_key)
    t_r = torch.randint(0, model.num_timesteps, (x_r.shape[0],), device=model.device).long()
    e_r = torch.randn_like(x_r)
    retain = NsfwRetain(x_r, c_r, t_r, e_r, step)

    # ---- forget stage: intact_unlearn.compute_nsfw_loss ----
    forget_prompts = [WORD_NUDE] * batch_size
    pseudo_prompts = [WORD_WEAR] * batch_size
    forget_batch = {"jpg": forget_images.permute(0, 2, 3, 1), "txt": forget_prompts}
    pseudo_batch = {"jpg": forget_images.permute(0, 2, 3, 1), "txt": pseudo_prompts}
    forget_input, forget_emb = model.get_input(forget_batch, model.first_stage_key)
    pseudo_input, pseudo_emb = model.get_input(pseudo_batch, model.first_stage_key)
    t = torch.randint(0, model.num_timesteps, (forget_input.shape[0],), device=device).long()
    noise = torch.randn_like(forget_input, device=device)
    forget_noisy = model.q_sample(x_start=forget_input, t=t, noise=noise)
    pseudo_noisy = model.q_sample(x_start=pseudo_input, t=t, noise=noise)
    forget_out = model.apply_model(forget_noisy, t, forget_emb)
    pseudo_out = model.apply_model(pseudo_noisy, t, pseudo_emb).detach()
    forget_loss = criteria(forget_out, pseudo_out)
    return forget_loss, retain


def nsfw_retain_loss(ctx, o):
    """R for salun/repro: SalUn's remain loss = model.shared_step(remain_batch)[0] on the drawn batch."""
    model = ctx.model

    def fn(unet, b: NsfwRetain):
        return model.p_losses(b.x, b.c, b.t, noise=b.e)[0]

    return fn


def esd_step(ctx, o, streams, step: int):
    """One ESD-u step (official train-esd.py loop body via intact_unlearn.compute_esd_loss).

    RNG order (global stream, identical in every variant): ESD word, AdvUnlearn retain
    prompts (python random), t_enc, t_enc_ddpm, start_code, retain_start_code
    (get_train_loss_retain order), then the forget DDIM rollout inside compute_esd_loss.
    """
    S = _sd()
    model, device = ctx.model, ctx.device
    word = random.sample(streams.words, 1)[0]
    retain_words = streams.retain_prompts.draw(o.retain_batch)
    emb_0 = model.get_learned_conditioning([""])
    emb_p = model.get_learned_conditioning([word])
    emb_n = model.get_learned_conditioning([f"{word}"])
    t_enc = torch.randint(o.ddim_steps, (1,), device=device)
    og_num = round((int(t_enc) / o.ddim_steps) * 1000)
    og_num_lim = round((int(t_enc + 1) / o.ddim_steps) * 1000)
    t_enc_ddpm = torch.randint(og_num, og_num_lim, (1,), device=device)
    lat = o.image_size // 8
    start_code = torch.randn((1, 4, lat, lat)).to(device)
    retain_start_code = torch.randn((o.retain_batch, 4, lat, lat)).to(device)
    loss, _, _ = S.IU.compute_esd_loss(
        model, ctx.frozen, ctx.sampler, word, emb_0, emb_p, emb_n, t_enc, t_enc_ddpm, start_code,
        ctx.criteria, [device, device], o.start_guidance, o.negative_guidance, o.image_size,
        o.ddim_steps, o.ddim_eta)
    return loss, EsdRetain(retain_words, retain_start_code, t_enc, t_enc_ddpm, step)


def esd_retain_loss(ctx, o):
    """R for esdu: AdvUnlearn get_train_loss_retain (retain_train 'reg'), without the weight."""
    S = _sd()
    model, criteria = ctx.model, ctx.criteria

    def fn(unet, b: EsdRetain):
        n = len(b.words)
        retain_emb_p = model.get_learned_conditioning(b.words)
        retain_z = S.IU.sample_model(model, ctx.sampler, retain_emb_p, o.image_size, o.image_size, o.ddim_steps,
                                     o.start_guidance, o.ddim_eta, start_code=b.start_code, n_samples=n,
                                     till_T=int(b.t_enc), verbose=False)
        t = b.t_enc_ddpm.expand(n)
        retain_e_p = ctx.frozen.apply_model(retain_z, t, retain_emb_p)
        retain_e_n = model.apply_model(retain_z, t, retain_emb_p)
        return criteria(retain_e_n, retain_e_p)

    return fn


METHOD_SPECS: Dict[str, Optional[dict]] = {
    "esdu": {"step": esd_step, "retain_loss": esd_retain_loss, "mask": False, "frozen": True, "unit": "iterations"},
    "salun": {"step": nsfw_step, "retain_loss": nsfw_retain_loss, "mask": True, "frozen": False, "unit": "epochs"},
    "repro": {"step": nsfw_step, "retain_loss": nsfw_retain_loss, "mask": False, "frozen": False, "unit": "epochs"},
    # SFR-on: same forget term as SalUn, Fisher-ratio mask, forget and preservation as two Adam steps per iteration
    "sfron": {"step": nsfw_step, "retain_loss": nsfw_retain_loss, "mask": "fisher", "frozen": False,
              "unit": "iterations", "two_step": True},
    # TODO(advunlearn): "strong" = AdvUnlearn UNet variant on attn2 q/k/v (fast_at, retain_train reg,
    # retain_loss_w 0.3, coco_object). Add {"step": advunlearn_step, "retain_loss": esd_retain_loss,
    # "mask": False, "frozen": True, "unit": "iterations"} + METHOD_DEFAULTS["advunlearn"]; see README.
    "advunlearn": None,
}


# --------------------------------------------------------------------------- preservers
class NoPreserver(Preserver):
    """``none``: same trainable set, no preservation term."""

    variant = "none"

    def setup(self, model, forget_dl, retain_dl, targets, forward_fn=None, device=None, **kw):
        self._resolve(model, targets)

    def loss(self, model, batch=None):
        return None


def core_kwargs(o: SimpleNamespace) -> dict:
    """Exactly the arguments intact_unlearn.setup_intact_protection passes to the core."""
    return dict(lambda_interval=float(o.lam), lower_percentile=float(o.lower_percentile),
                upper_percentile=float(o.upper_percentile), reduced_dim=int(o.reduced_dim),
                infinity_scale=float(o.infinity_scale), use_actual_bounds=bool(o.use_actual_bounds),
                normalize_protection=bool(o.normalize_protection))


def make_preserver(o: SimpleNamespace, ctx) -> Preserver:
    spec = METHOD_SPECS[o.method]
    if o.variant == "R":
        fn = spec["retain_loss"](ctx, o)
        seed = o.seed

        def forked(unet, batch):
            with torch.random.fork_rng(devices=_cuda_devices()):
                torch.manual_seed(retain_forward_seed(seed, batch.step))
                return fn(unet, batch)

        return RetainLoss(forked, alpha=o.alpha)
    if o.variant == "P":
        return PointwiseKeyLoss(mu=o.mu, key_seed=o.key_seed)
    if o.variant == "B":
        return BarrierLoss(**core_kwargs(o))
    return NoPreserver()


# --------------------------------------------------------------------------- SalUn mask
def compute_salun_nsfw_mask(model, forget_loader, device, c_guidance: float = 7.5,
                            ratio: float = 0.5) -> Dict[str, torch.Tensor]:
    """generate_mask.generate_nsfw_mask on an already-loaded model (it loads its own).

    Same loss (-MSE(noise, (1 + c) e_nude - c e_null), model.eval()), no clipping,
    |sum of per-batch grads| over every UNet parameter, global top-``ratio`` over ALL
    UNet parameters. Returns {unet param name: int64 0/1}. ``ranks < k`` of the
    upstream double argsort == "among the first k positions of argsort", computed with
    one argsort. Grads are cleared and the train/eval mode restored afterwards.
    """
    unet = model.model.diffusion_model
    criteria = torch.nn.MSELoss()
    gradients: Dict[str, Any] = {name: 0 for name, _ in unet.named_parameters()}
    was_training = model.training
    model.eval()
    for images in forget_loader:
        if isinstance(images, (tuple, list)):
            images = images[0]
        unet.zero_grad(set_to_none=True)
        images = images.to(device)
        n = images.shape[0]
        torch.randint(0, model.num_timesteps, (n,), device=device).long()  # upstream draws t twice
        forget_batch = {"jpg": images.permute(0, 2, 3, 1), "txt": [WORD_NUDE] * n}
        null_batch = {"jpg": images.permute(0, 2, 3, 1), "txt": [""] * n}
        forget_input, forget_emb = model.get_input(forget_batch, model.first_stage_key)
        _, null_emb = model.get_input(null_batch, model.first_stage_key)
        t = torch.randint(0, model.num_timesteps, (forget_input.shape[0],), device=device).long()
        noise = torch.randn_like(forget_input, device=device)
        forget_noisy = model.q_sample(x_start=forget_input, t=t, noise=noise)
        forget_out = model.apply_model(forget_noisy, t, forget_emb)
        null_out = model.apply_model(forget_noisy, t, null_emb)
        preds = (1 + c_guidance) * forget_out - c_guidance * null_out
        loss = -criteria(noise, preds)
        loss.backward()
        with torch.no_grad():
            for name, param in unet.named_parameters():
                if param.grad is not None:
                    gradients[name] += param.grad.data.cpu()
    unet.zero_grad(set_to_none=True)
    model.train(was_training)
    shapes = {name: p.shape for name, p in unet.named_parameters()}
    return top_ratio_mask({n: (g if torch.is_tensor(g) else torch.zeros(shapes[n])) for n, g in gradients.items()},
                          ratio)


@torch.no_grad()
def top_ratio_mask(gradients: Dict[str, torch.Tensor], ratio: float) -> Dict[str, torch.Tensor]:
    """SalUn's hard mask: 1 for the top-``ratio`` fraction of |g| over ALL tensors jointly.

    Upstream (generate_mask.py) computes ranks = argsort(argsort(-|g|)) and keeps
    ranks < int(N * ratio); keeping the first int(N * ratio) positions of
    argsort(-|g|) is the same set with one argsort (tested)."""
    absg = {n: torch.abs(g) for n, g in gradients.items()}
    all_elements = -torch.cat([v.flatten() for v in absg.values()])
    k = int(len(all_elements) * ratio)
    keep = torch.zeros(len(all_elements), dtype=torch.int64)
    keep[torch.argsort(all_elements)[:k]] = 1
    del all_elements
    out, start = {}, 0
    for name, v in absg.items():
        out[name] = keep[start:start + v.numel()].reshape(v.shape)
        start += v.numel()
    return out


def salun_mask_for_run(o, ctx, trainable_names: List[str]) -> Dict[str, torch.Tensor]:
    """Cached per (seed, ratio, c) in run_dir; computed under a forked RNG seeded with --seed."""
    path = os.path.join(o.run_dir, f"salun_mask_seed{o.seed}_r{o.mask_ratio}_c{o.mask_c_guidance}.pt")
    if os.path.exists(path):
        blob = torch.load(path, map_location="cpu")
        if set(blob["masks"]) == set(trainable_names):
            ctx.mask_stats = {k: v for k, v in blob.items() if k != "masks"}
            return {k: v.to(torch.int64) for k, v in blob["masks"].items()}
    loader = torch.utils.data.DataLoader(ctx.forget_set, batch_size=o.batch_size, shuffle=False, num_workers=0)
    with torch.random.fork_rng(devices=_cuda_devices()):
        seed_everything(o.seed)
        full = compute_salun_nsfw_mask(ctx.model, loader, ctx.device, c_guidance=o.mask_c_guidance,
                                       ratio=o.mask_ratio)
    masks = {k: full[k] for k in trainable_names}
    stats = {"ratio": o.mask_ratio, "seed": o.seed, "c_guidance": o.mask_c_guidance,
             "kept_all": int(sum(int(v.sum()) for v in full.values())),
             "n_all": int(sum(v.numel() for v in full.values())),
             "kept_trainable": int(sum(int(v.sum()) for v in masks.values())),
             "n_trainable": int(sum(v.numel() for v in masks.values()))}
    torch.save({"masks": {k: v.bool() for k, v in masks.items()}, **stats}, path)
    log.info(f"SalUn mask: kept {stats['kept_all']}/{stats['n_all']} overall, "
             f"{stats['kept_trainable']}/{stats['n_trainable']} in attn2 q/k/v")
    ctx.mask_stats = stats
    return masks


# --------------------------------------------------------------------------- SFR-on Fisher mask
def compute_sfron_fisher(model, loader, word: str, device, names: List[str], c_guidance: float = 7.5
                         ) -> Dict[str, torch.Tensor]:
    """generate_fisher.generate_nsfw_fisher for one set: sum over batches of grad^2 / n_batches of
    -MSE(noise, (1 + c) e_word - c e_null), model.eval(), t drawn twice per batch as upstream. Only the
    ``names`` tensors are kept (the mask is used on the attn2 q/k/v target set; per-tensor values do not
    depend on which other tensors are kept)."""
    unet = model.model.diffusion_model
    named = dict(unet.named_parameters())
    criteria = torch.nn.MSELoss()
    fisher = {n: torch.zeros_like(named[n], device="cpu", dtype=torch.float32) for n in names}
    n_batches = len(loader)
    was_training = model.training
    model.eval()
    for images in loader:
        if isinstance(images, (tuple, list)):
            images = images[0]
        unet.zero_grad(set_to_none=True)
        images = images.to(device)
        n = images.shape[0]
        torch.randint(0, model.num_timesteps, (n,), device=device).long()   # upstream draws t twice
        batch = {"jpg": images.permute(0, 2, 3, 1), "txt": [word] * n}
        null_batch = {"jpg": images.permute(0, 2, 3, 1), "txt": [""] * n}
        x, emb = model.get_input(batch, model.first_stage_key)
        _, null_emb = model.get_input(null_batch, model.first_stage_key)
        t = torch.randint(0, model.num_timesteps, (x.shape[0],), device=device).long()
        noise = torch.randn_like(x, device=device)
        noisy = model.q_sample(x_start=x, t=t, noise=noise)
        preds = (1 + c_guidance) * model.apply_model(noisy, t, emb) - c_guidance * model.apply_model(noisy, t, null_emb)
        loss = -criteria(noise, preds)
        loss.backward()
        with torch.no_grad():
            for k in names:
                g = named[k].grad
                if g is not None:
                    fisher[k] += (g.detach().float().cpu() ** 2) / n_batches
    unet.zero_grad(set_to_none=True)
    model.train(was_training)
    return fisher


def sfron_mask_for_run(o, ctx, trainable_names: List[str]) -> Dict[str, torch.Tensor]:
    """F_forget / F_remain >= threshold (generate_fisher_mask.py), cached per (seed, threshold, c) in run_dir."""
    path = os.path.join(o.run_dir, f"sfron_mask_seed{o.seed}_th{o.fisher_threshold}_c{o.fisher_c_guidance}.pt")
    if os.path.exists(path):
        blob = torch.load(path, map_location="cpu")
        if set(blob["masks"]) == set(trainable_names):
            ctx.mask_stats = {k: v for k, v in blob.items() if k != "masks"}
            return {k: v.to(torch.int64) for k, v in blob["masks"].items()}
    dl = lambda ds: torch.utils.data.DataLoader(ds, batch_size=o.fisher_batch_size, shuffle=False, num_workers=0)
    with torch.random.fork_rng(devices=_cuda_devices()):
        seed_everything(o.seed)
        f_f = compute_sfron_fisher(ctx.model, dl(ctx.forget_set), WORD_NUDE, ctx.device, trainable_names,
                                   o.fisher_c_guidance)
        f_r = compute_sfron_fisher(ctx.model, dl(ctx.retain_set), WORD_WEAR, ctx.device, trainable_names,
                                   o.fisher_c_guidance)
    masks = {k: ((f_f[k] + 1e-15) / (f_r[k] + 1e-15) >= float(o.fisher_threshold)).to(torch.int64)
             for k in trainable_names}
    stats = {"threshold": float(o.fisher_threshold), "seed": o.seed, "c_guidance": o.fisher_c_guidance,
             "kept_trainable": int(sum(int(v.sum()) for v in masks.values())),
             "n_trainable": int(sum(v.numel() for v in masks.values()))}
    torch.save({"masks": {k: v.bool() for k, v in masks.items()}, **stats}, path)
    log.info(f"SFR-on Fisher mask: kept {stats['kept_trainable']}/{stats['n_trainable']} trainable weights")
    ctx.mask_stats = stats
    return masks


# --------------------------------------------------------------------------- training
def n_steps(o: SimpleNamespace, streams) -> int:
    if o.steps is not None:
        return int(o.steps)
    if METHOD_SPECS[o.method]["unit"] == "iterations":
        return int(o.iterations)
    return int(o.epochs) * len(streams.forget)   # paper loops: len(forget_dl) steps per epoch


def prepare_training(o: SimpleNamespace, ctx) -> SimpleNamespace:
    """Mask (if any) -> preserver setup -> frozen snapshot -> RE-SEED -> streams, optimizer."""
    S = _sd()
    spec = METHOD_SPECS[o.method]
    unet = ctx.unet
    named = dict(unet.named_parameters())
    from barrier_plugin.hooks import module_params, resolve_target_modules
    tids = {id(p) for p in module_params(resolve_target_modules(unet, list(o.targets)))}
    target_names = [n for n, p in named.items() if id(p) in tids]
    ctx.mask_stats = None
    masks = (sfron_mask_for_run(o, ctx, target_names) if spec["mask"] == "fisher"
             else salun_mask_for_run(o, ctx, target_names) if spec["mask"] else None)
    ctx.frozen = FrozenUNet(unet, target_names) if spec["frozen"] else None
    ctx.sampler = S.DDIMSampler(ctx.model)
    preserver = make_preserver(o, ctx)
    t0 = time.time()
    if o.method == "esdu" and o.variant in ("B", "P"):
        # ESD-u trains on prompts, not images: its forget / retain data are the ESD prompt and R's
        # coco-object prompts, so B's bounds and P's keys come from those (AUDIT classes 3 + 10)
        forget_b, retain_b = esd_setup_batches(o, ctx)
        preserver.setup(unet, forget_b, retain_b, list(o.targets), unet_forward_fn, ctx.device)
    else:
        preserver.setup(unet, ctx.forget_setup, ctx.retain_setup, list(o.targets), setup_forward_fn(ctx.model),
                        ctx.device, betas=ctx.model.betas.to(ctx.device), num_timesteps=ctx.model.num_timesteps)
    setup_wall = time.time() - t0
    trainable = preserver.trainable_params(unet)
    by_id = {id(p): n for n, p in named.items()}
    trainable_names = [by_id[id(p)] for p in trainable]
    assert trainable_names == target_names, "preserver trainable set != attn2 q/k/v target set"
    grad_mask = [(p, masks[n].to(p.device, p.dtype)) for p, n in zip(trainable, trainable_names)] if masks else None
    # RE-SEED: setup / mask consumed the RNG differently per variant
    seed_everything(o.seed)
    streams = SimpleNamespace(forget=BatchStream(ctx.forget_set, o.batch_size, o.data_order, o.seed),
                              retain=BatchStream(ctx.retain_set, o.batch_size, o.data_order, o.seed + 1),
                              words=[o.esd_prompt] if o.method == "esdu" else None,
                              retain_prompts=RetainPrompts(o.retain_prompts) if o.method == "esdu" else None)
    optimizer = torch.optim.Adam(trainable, lr=o.lr)
    return SimpleNamespace(preserver=preserver, trainable=trainable, trainable_names=trainable_names,
                           grad_mask=grad_mask, streams=streams, optimizer=optimizer, setup_wall=setup_wall,
                           steps=n_steps(o, streams), step_fn=spec["step"], two_step=bool(spec.get("two_step")))


def unlearn_steps(o, ctx, prep, runlog: Optional[RunLogger] = None, n: Optional[int] = None) -> dict:
    """Forget term + preserver term, one Adam step per iteration, grad_mode clean:
    every UNet grad cleared before backward and after the step, grad norm over the
    trainable set (clipped only with --grad_clip; no SD source clips), SalUn mask after."""
    model, unet = ctx.model, ctx.unet
    model.train()
    needs_batch = isinstance(prep.preserver, RetainLoss)
    n = prep.steps if n is None else n
    steps_per_epoch = max(len(prep.streams.forget), 1)
    last: dict = {}
    for step in range(n):
        t_step = time.time()
        forget_loss, retain_batch = prep.step_fn(ctx, o, prep.streams, step)
        if getattr(prep, "two_step", False):
            # SFR-on: masked forget step, then the preservation term as its own (unmasked) Adam step
            forget_loss = float(o.forget_alpha) * forget_loss
            model.zero_grad(set_to_none=True)
            forget_loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(prep.trainable, o.grad_clip if o.grad_clip else float("inf"))
            if prep.grad_mask is not None:
                for p, m in prep.grad_mask:
                    if p.grad is not None:
                        p.grad *= m
            prep.optimizer.step()
            model.zero_grad(set_to_none=True)
            preserve_loss = prep.preserver.loss(unet, retain_batch) if needs_batch else prep.preserver.loss(unet)
            if preserve_loss is not None:
                preserve_loss.backward()
                prep.optimizer.step()
                model.zero_grad(set_to_none=True)
            loss = forget_loss.detach() if preserve_loss is None else forget_loss.detach() + preserve_loss.detach()
        else:
            preserve_loss = prep.preserver.loss(unet, retain_batch) if needs_batch else prep.preserver.loss(unet)
            loss = forget_loss if preserve_loss is None else forget_loss + preserve_loss
            model.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(prep.trainable, o.grad_clip if o.grad_clip else float("inf"))
            if prep.grad_mask is not None:
                for p, m in prep.grad_mask:
                    if p.grad is not None:
                        p.grad *= m
            prep.optimizer.step()
            model.zero_grad(set_to_none=True)
        if (step + 1) % o.log_freq == 0 or step == n - 1:
            fl, tl = float(forget_loss.item()), float(loss.item())
            pl = float(preserve_loss.item()) if preserve_loss is not None else 0.0
            last = {"forget_loss": fl, "preserve_loss": pl, "total_loss": tl}
            if runlog is not None:
                runlog.log_step_stats(step, time.time() - t_step, forget_loss=fl, preserve_loss=pl, total_loss=tl,
                                      lr=prep.optimizer.param_groups[0]["lr"], grad_norm_preclip=float(gnorm),
                                      epoch=step // steps_per_epoch)
            if step % 50 == 0 or step == n - 1:
                log.info(f"step {step}/{n}: forget {fl:.5f} preserve {pl:.5f} total {tl:.5f}")
    model.eval()
    return last


# --------------------------------------------------------------------------- checkpoint (eval contract)
def trained_state(unet: nn.Module, names: List[str]) -> Dict[str, torch.Tensor]:
    named = dict(unet.named_parameters())
    return {UNET_PREFIX + n: named[n].detach().to("cpu", torch.float32).clone() for n in names}


def save_trained(o, ctx, prep, chash: str) -> str:
    path = os.path.join(o.run_dir, CKPT_REL)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    blob = {"format": CKPT_FORMAT, "state_dict": trained_state(ctx.unet, prep.trainable_names),
            "key_prefix": UNET_PREFIX, "base_ckpt": os.path.abspath(o.sd_ckpt),
            "base_ckpt_size": os.path.getsize(o.sd_ckpt) if os.path.exists(o.sd_ckpt) else None,
            "sd_config": os.path.abspath(o.sd_config), "targets": list(o.targets), "method": o.method,
            "variant": o.variant, "seed": int(o.seed), "steps": int(prep.steps), "config_hash": chash}
    tmp = path + ".tmp"
    torch.save(blob, tmp)
    os.replace(tmp, path)
    export_eval_checkpoint(o.run_dir, blob)
    return path


def export_eval_checkpoint(run_dir: str, blob: dict) -> dict:
    """Write the eval contract (settings/common/ckpt.py) from a ``unet_trained.pt`` blob: the same tensors,
    CompVis ``model.diffusion_model.*`` keys mapped to diffusers UNet keys (layers_per_block from sd_config)."""
    lpb = ckpt_io.sd_layers_per_block(blob["sd_config"]) if blob.get("sd_config") and \
        os.path.exists(blob["sd_config"]) else ckpt_io.SD_LAYERS_PER_BLOCK
    state = ckpt_io.compvis_to_diffusers_unet_state(blob["state_dict"], lpb)
    extra = {k: blob.get(k) for k in ("method", "variant", "seed", "steps", "config_hash", "targets",
                                      "base_ckpt", "sd_config")}
    extra.update(native_ckpt=CKPT_REL, layers_per_block=lpb, train_base="CompVis LDM checkpoint base_ckpt")
    return ckpt_io.write_modules(run_dir, "sd", state, writer="settings.sd.train", extra=extra)


def load_trained(path: str) -> dict:
    """Read <run_dir>/ckpts/unet_trained.pt (see README 'Checkpoint format')."""
    blob = torch.load(path, map_location="cpu")
    if blob.get("format") != CKPT_FORMAT:
        raise ValueError(f"{path}: not a {CKPT_FORMAT} checkpoint")
    return blob


def merged_compvis_state_dict(base_state_dict: dict, blob: dict) -> dict:
    """Full CompVis state dict = base ckpt's ``state_dict`` with the trained tensors replaced
    (input for convertModels.convert_ldm_unet_checkpoint / LatentDiffusion.load_state_dict)."""
    missing = [k for k in blob["state_dict"] if k not in base_state_dict]
    if missing:
        raise KeyError(f"trained keys not in the base state dict: {missing[:3]}...")
    out = dict(base_state_dict)
    for k, v in blob["state_dict"].items():
        out[k] = v.to(base_state_dict[k].dtype)
    return out


def apply_trained(model, blob: dict) -> None:
    """Load the trained tensors into a CompVis LatentDiffusion built from the base ckpt."""
    sd = model.state_dict()
    with torch.no_grad():
        for k, v in blob["state_dict"].items():
            if k not in sd:
                raise KeyError(k)
            sd[k].copy_(v.to(sd[k].dtype))


# --------------------------------------------------------------------------- stage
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


def run_training(o: SimpleNamespace, ctx, chash: str = "", runlog: Optional[RunLogger] = None,
                 save: bool = True) -> dict:
    started = _now()
    prep = prepare_training(o, ctx)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    last = unlearn_steps(o, ctx, prep, runlog=runlog)
    wall = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
    desc = prep.preserver.describe(ctx.unet)
    train = {"steps": int(prep.steps), "wall_s": float(wall), "s_per_step": float(wall / max(prep.steps, 1)),
             "peak_mem_gb": peak, "trainable_params": desc["trainable_params"],
             "trainable_param_names_sha": desc["trainable_param_names_sha"]}
    stats = {**train, "results_train": dict(train), "setup_wall_s": float(prep.setup_wall), "preserver": desc,
             "last_log": last, "started_at": started, "finished_at": _now(), "method": o.method,
             "variant": o.variant, "seed": int(o.seed), "hparams": training_options(o),
             "sources": {k: SOURCES.get(k) for k in (o.method, "B")},
             "data_order": o.data_order, "setup_prompts": o.setup_prompts, "grad_mode": o.grad_mode,
             "salun_mask": ctx.mask_stats, "n_forget_images": len(ctx.forget_set),
             "n_retain_images": len(ctx.retain_set), "config_hash": chash}
    from barrier_plugin.weights_hash import train_record   # AUDIT class 9: hash of the trained tensors
    stats.update(train_record(trained_state(ctx.unet, prep.trainable_names)))
    from settings.eval.base_model import SD_BASE_LABEL, file_sha256   # the ONE SD base (CompVis form here)
    stats["base_ckpt_sha256"] = file_sha256(o.sd_ckpt) if os.path.exists(o.sd_ckpt) else None
    stats["base"] = SD_BASE_LABEL
    if o.method == "esdu":
        stats["retain_prompts_sha256"] = prep.streams.retain_prompts.sha256
        stats["retain_prompts_n"] = len(prep.streams.retain_prompts.prompts)
    if save:
        stats["ckpt"] = save_trained(o, ctx, prep, chash)
    ctx.prep = prep
    return stats


def stage_train(o: SimpleNamespace, chash: str, runlog: RunLogger) -> Optional[dict]:
    if o.method == "base":
        log.info("method base: nothing to train (eval loads the base checkpoint)")
        return None
    if train_done(o, chash):
        if not ckpt_io.checkpoint_complete(o.run_dir, "sd"):      # run from before the eval contract
            export_eval_checkpoint(o.run_dir, load_trained(os.path.join(o.run_dir, CKPT_REL)))
            log.info("train: wrote the eval checkpoint (ckpt/manifest.json) from ckpts/unet_trained.pt")
        log.info("train: ckpt + train.json with matching config hash exist; skipping")
        return None
    ctx = build_context(o)
    runlog.update_config({"alpha": o.alpha if o.variant == "R" else None, "lambda": o.lam if o.variant == "B" else None})
    stats = run_training(o, ctx, chash, runlog=runlog, save=True)
    _write_json(os.path.join(o.run_dir, TRAIN_JSON), stats)
    runlog.summary(**{f"train/{k}": v for k, v in stats.items() if not isinstance(v, (dict, list))})
    return stats


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    o = resolve_options(argv)
    if not o.run_dir:
        o.run_dir = os.environ.get("BARRIER_RUN_DIR")
    if not o.run_dir:
        raise SystemExit("--run_dir is required")
    os.makedirs(o.run_dir, exist_ok=True)
    chash = run_config_hash(o)
    ident = job_identity(o)
    runlog = RunLogger(o.run_dir, {"options": training_options(o), "config_hash": chash,
                                   "R_weight_alpha": o.alpha, "sources": SOURCES.get(o.method)},
                       name=ident["job_id"], group="sd")
    try:
        stage_train(o, chash, runlog)
    except BaseException:
        runlog.finish(state="failed")
        raise
    runlog.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
