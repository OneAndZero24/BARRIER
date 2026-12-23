#!/usr/bin/env python3
"""AdvUnlearn, UNet cross-attention q/k/v variant (SD v1.4 nudity), R vs B, BARRIER ICML 2027.

    python -m settings.sd.advunlearn --job-config RUN/config.resolved.yaml --run_dir RUN --seed 0 --stage train
    python -m settings.sd.advunlearn --variant B --seed 0 --run_dir /tmp/adv_B          # by hand (proxy: true)

Upstream: OPTML-Group/AdvUnlearn @ 9d231249f9af (vendored, patched: third_party/advunlearn@9d231249f9af/,
VENDOR.md). The training step is the official ``train-scripts/AdvUnlearn.py`` loop with
``--retain_train reg``; the attack is the vendored ``utils.attack_util.soft_prompt_attack`` called
unchanged, prompt/word embedding helpers, ``sample_model`` (partial DDIM rollout) and ``PromptDataset``
are the vendored ones. Only ``get_train_loss_retain`` is re-expressed (``unlearn_and_retain_draw`` +
``make_retain_loss_fn``) so that the retain regulariser becomes the swappable preservation term:

    loss = l_ESD(theta, c_adv)  +  preserver.loss
    R:  preserver.loss = gamma * ||eps_theta(x_t | c~) - eps_theta*(x_t | c~)||^2,  c~ ~ COCO-object prompts
    B:  preserver.loss = BarrierLoss (lambda 0.5, k 64, percentiles 5/95, infinity_scale 20, actual bounds)

Hyper-parameters (DEFAULTS; source in brackets):
    prompt nudity, train_method xattn_qkv (UNet attn2.to_q/k/v only; 48 tensors)        [brief, D10]
    attack_method fast_at, attack_step 1                                                [paper Tab. 4 + Alg. 1: fast AT =
        one-step FGSM, "Attack step #: 30 | 1"; the README fast_at command passes --attack_step 30, which is
        the standard-AT cost (78.6 s/iter) -- see VENDOR.md]
    retain_train reg, retain_loss_w (gamma) 0.3, dataset_retain coco_object, retain_batch 5   [README cmd, paper 6.1]
    iterations 1000, lr 1e-5 (Adam), start_guidance 3, negative_guidance 1, ddim_steps 50  [code defaults = paper 6.1]
    attack_lr 1e-3, attack_type prefix_k, adv_prompt_num 1, attack_embd_type word_embd,
    attack_init random, warmup_iter 200, adv_prompt_update_step 1                       [code defaults, README cmd]
    image_size 512, ddim_eta 0, devices: model and frozen copy on the same GPU            [code defaults]

Paired invariants (as settings/ddpm/run.py):
  * identical trainable set for R / B / none: the BARRIER target matcher on the UNet, asserted equal to the
    vendored ``param_choices(model, 'xattn_qkv')`` set (names sha in train.json);
  * every variant draws the same per-step randomness on the global stream: retain prompts
    (python ``random``), the retain start code and the ESD rollout; R's retain rollout and forward run
    inside ``fork_rng`` with a per-step derived seed, so they do not shift the stream. The rollout is DDIM
    with eta = 0, whose noise term is multiplied by sigma_t = 0, so R's retain x_t (hence R's loss) is
    bit-identical to upstream's (tested). B's activation statistics are collected under a forked RNG and
    the global RNG is re-seeded after setup;
  * ``grad_mode clean`` (D14): every UNet grad is cleared before backward and after the step (the attack's
    backward otherwise leaves grads on all 860M UNet params). AdvUnlearn has no grad clipping, so clean and
    the upstream ``opt.zero_grad()`` give identical updates; clean only frees memory.

Modern-env port (torch 2.x, diffusers >= 0.2x, transformers 4.4x): the CompVis model code comes from the
repo's ``SD/ldm`` (functionally identical to AdvUnlearn's ``ldm``: AST-equal DDIM sampler, UNet, attention,
CLIP embedder; the only change is the pytorch_lightning ``rank_zero_only`` import shim), the diffusers
tokenizer/text encoder are only used through ``CustomTextEncoder`` (tested equal to ``CLIPTextModel`` on
transformers 4.45). Numerics should match the py3.8/torch 1.11 stack up to kernel-level float differences:
same fp32 weights, same ops, same sampler.

Checkpoint: the eval contract (settings/common/ckpt.py) ``RUN/ckpt/manifest.json`` (barrier-modules-v1) +
``RUN/ckpt/trained_modules.safetensors`` = {diffusers UNet key: fp32 tensor} for the 48 attn2.to_q/k/v weights,
loaded over the converted ``sd-v1-4-full-ema.ckpt`` UNet (non-EMA; settings/eval/base_model.py) by settings/eval
and settings/attacks. Kept for backward
compatibility (not read by eval): ``RUN/ckpts/unet_attn2_qkv.pt`` (same tensors, torch.save) +
``RUN/ckpts/MANIFEST.json``; ``--save_full_unet`` additionally writes the full diffusers UNet state dict
(``ckpts/diffusers_unet.pt``, the format of SD/eval-scripts/generate-images.py).
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import importlib
import json
import logging
import os
import random
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, NamedTuple, Optional

import numpy as np
import torch
import torch.nn as nn
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SD_DIR = REPO_ROOT / "SD"
VENDOR_DIR = REPO_ROOT / "third_party" / "advunlearn@9d231249f9af"
UPSTREAM_UTILS = VENDOR_DIR / "train-scripts" / "utils"
UPSTREAM_SHA = "9d231249f9af13626e8bb9dcef5521f11d262498"
for _p in (str(REPO_ROOT),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from barrier_plugin.preservers import BarrierLoss, Preserver, RetainLoss  # noqa: E402
from settings.common import ckpt as ckpt_io  # noqa: E402

log = logging.getLogger("settings.sd.advunlearn")

VARIANTS = ("R", "B", "none")
GRAD_MODES = ("clean", "paper")
TARGETS = ["attn2.to_q", "attn2.to_k", "attn2.to_v"]
TRAIN_JSON = "train.json"
CKPT_DIR = "ckpts"
QKV_CKPT = "unet_attn2_qkv.pt"
FULL_CKPT = "diffusers_unet.pt"
MANIFEST = "MANIFEST.json"
# recorded in the ckpt manifest as the base the trained tensors belong to (never loaded from the HF hub: the
# HF CompVis/stable-diffusion-v1-4 UNet is the EMA copy; every reader converts sd-v1-4-full-ema.ckpt)
BASE_MODEL_ID = "sd-v1-4-full-ema.ckpt:non-ema"

DEFAULTS: Dict[str, Any] = {
    "variant": "B", "seed": 0, "run_dir": None,
    # AdvUnlearn (see module docstring for sources)
    "prompt": "nudity", "dataset_retain": "coco_object", "retain_batch": 5, "retain_loss_w": 0.3,
    "attack_method": "fast_at", "attack_step": 1, "attack_lr": 1e-3, "attack_type": "prefix_k",
    "attack_embd_type": "word_embd", "attack_init": "random", "adv_prompt_num": 1,
    "adv_prompt_update_step": 1, "warmup_iter": 200,
    "start_guidance": 3.0, "negative_guidance": 1.0, "iterations": 1000, "lr": 1e-5,
    "ddim_steps": 50, "image_size": 512,
    "targets": list(TARGETS),
    # BARRIER (B): D9 lambda 0.5; paper SD settings (PAPER_SETTINGS.md section 2)
    "lam": 0.5, "reduced_dim": 64, "lower_percentile": 0.05, "upper_percentile": 0.95,
    "infinity_scale": 20.0, "use_actual_bounds": True, "normalize_protection": True,
    "barrier_n_forget": 50, "barrier_n_retain_batches": 10,
    "grad_mode": "clean", "log_freq": 10,
    # paths (not hashed)
    "sd_config": "SD/configs/stable-diffusion/v1-inference.yaml",
    "sd_ckpt": "SD/models/ldm/stable-diffusion-v1/sd-v1-4-full-ema.ckpt",
    "diffusers_config": "SD/diffusers_unet_config.json",
    "base_model": BASE_MODEL_ID,
    "save_full_unet": False,
    "proxy": False,
}
RUN_CONTROL = {"run_dir", "stage", "job_config", "log_freq", "sd_config", "sd_ckpt", "diffusers_config",
               "base_model", "save_full_unet"}
ENV_PATHS = {"BARRIER_SD_CKPT": "sd_ckpt", "BARRIER_SD_CONFIG": "sd_config"}


# --------------------------------------------------------------------------- options
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--job-config", "--job_config", dest="job_config", default=None)
    ap.add_argument("--stage", choices=["train", "all"], default="train")
    for k, v in DEFAULTS.items():
        flag = f"--{k}"
        if isinstance(v, bool):
            ap.add_argument(flag, dest=k, action="store_true", default=argparse.SUPPRESS)
        elif isinstance(v, list):
            ap.add_argument(flag, dest=k, nargs="+", default=argparse.SUPPRESS)
        else:
            ap.add_argument(flag, dest=k, type=type(v) if v is not None else str, default=argparse.SUPPRESS)
    return ap


def _opts_from_job_config(resolved: dict) -> dict:
    out: Dict[str, Any] = {}
    job = resolved.get("job") or {}
    c = resolved.get("config") or {}
    if "seed" in job:
        out["seed"] = int(job["seed"])
    if job.get("variant") in VARIANTS:
        out["variant"] = job["variant"]
    m = c.get("method") or {}
    if isinstance(m, dict) and m.get("name") not in (None, "advunlearn"):
        raise SystemExit(f"settings.sd.advunlearn got method {m.get('name')!r}")
    for k in DEFAULTS:
        if k in c and not isinstance(c[k], dict):
            out[k] = c[k]
    p = c.get("preserver") or {}
    keymap = {"variant": "variant", "lambda": "lam", "k": "reduced_dim", "reduced_dim": "reduced_dim",
              "infinity_scale": "infinity_scale", "targets": "targets", "alpha": "retain_loss_w",
              "retain_loss_w": "retain_loss_w", "use_actual_bounds": "use_actual_bounds",
              "normalize_protection": "normalize_protection"}
    for k, dest in keymap.items():
        if k in p:
            out[dest] = p[k]
    if "percentiles" in p:
        lo, hi = p["percentiles"]
        scale = 100.0 if max(lo, hi) > 1 else 1.0
        out["lower_percentile"], out["upper_percentile"] = lo / scale, hi / scale
    for sec in ("train", "advunlearn"):
        s = c.get(sec) or {}
        unknown = sorted(k for k in list(dict.keys(s)) if k != "steps" and k not in DEFAULTS)
        if unknown:   # AUDIT class 7: never drop a plan key silently
            raise SystemExit(f"settings.sd.advunlearn: unknown {sec} keys {unknown}")
        for k in ["steps", *DEFAULTS]:
            if k in s:
                out[{"steps": "iterations"}.get(k, k)] = s[k]
    paths = c.get("paths") or {}
    for k in ("sd_config", "sd_ckpt", "diffusers_config", "base_model"):
        if paths.get(k):
            out[k] = paths[k]
    if "proxy" in c:
        out["proxy"] = bool(c["proxy"])
    return out


def resolve_options(argv: Optional[List[str]] = None) -> SimpleNamespace:
    """DEFAULTS < job config < env path overrides < explicit CLI."""
    cli = vars(build_parser().parse_args(argv))
    opts = dict(DEFAULTS)
    resolved = None
    if cli.get("job_config"):
        resolved = yaml.safe_load(Path(cli["job_config"]).read_text())
        opts.update(_opts_from_job_config(resolved))
    for env, dest in ENV_PATHS.items():
        if os.environ.get(env):
            opts[dest] = os.environ[env]
    opts.update(cli)
    o = SimpleNamespace(**opts)
    o.resolved = resolved
    if o.variant not in VARIANTS:
        raise SystemExit(f"variant must be one of {VARIANTS} (P is not run for AdvUnlearn, D19), got {o.variant!r}")
    if o.grad_mode not in GRAD_MODES:
        raise SystemExit(f"grad_mode must be one of {GRAD_MODES}")
    if o.attack_method != "fast_at" and o.attack_step == 1:
        log.warning("attack_step 1 with attack_method %s: the paper's standard AT uses 30 steps", o.attack_method)
    for k in ("sd_config", "sd_ckpt", "diffusers_config"):
        v = os.path.expandvars(os.path.expanduser(str(getattr(o, k) or "")))
        if v and not os.path.isabs(v):
            # cwd, repo root, then SD/ (plan paths.* are SD-relative, as in settings/sd/train.py)
            hit = next((b / v for b in (Path.cwd(), REPO_ROOT, SD_DIR) if (b / v).exists()), REPO_ROOT / v)
            v = str(hit.resolve())
        setattr(o, k, v)
    return o


def training_options(o: SimpleNamespace) -> dict:
    return {k: getattr(o, k) for k in DEFAULTS if k not in RUN_CONTROL}


def run_config_hash(o: SimpleNamespace) -> str:
    from exp.runs import config_hash
    obj = o.resolved if o.resolved is not None else {"setting": "sd", "method": "advunlearn",
                                                       "options": training_options(o)}
    return config_hash(json.loads(json.dumps(obj, default=str)))


def job_id(o: SimpleNamespace) -> str:
    return os.environ.get("BARRIER_JOB_ID") or f"sd.strong.{o.variant}.s{o.seed}"


# --------------------------------------------------------------------------- RNG helpers
def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 32))
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cuda_devices() -> List[int]:
    return list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []


@contextlib.contextmanager
def fork_all_rng(seed: Optional[int] = None):
    """Fork torch (CPU + all CUDA), numpy and python ``random``; optionally seed all inside."""
    py_state = random.getstate()
    np_state = np.random.get_state()
    with torch.random.fork_rng(devices=_cuda_devices()):
        if seed is not None:
            seed_everything(seed)
        try:
            yield
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)


def retain_forward_seed(base_seed: int, step: int) -> int:
    return (int(base_seed) * 1_000_003 + 7_919 * (int(step) + 1)) % (2 ** 63 - 1)


# --------------------------------------------------------------------------- vendored upstream
_UP: Optional[SimpleNamespace] = None


def upstream() -> SimpleNamespace:
    """Import the vendored AdvUnlearn ``train-scripts/utils`` as package ``advunlearn_upstream``.

    ``ldm`` resolves to the repo's SD/ldm (see module docstring)."""
    global _UP
    if _UP is None:
        if str(SD_DIR) not in sys.path:
            sys.path.insert(0, str(SD_DIR))
        name = "advunlearn_upstream"
        if name not in sys.modules:
            pkg = types.ModuleType(name)
            pkg.__path__ = [str(UPSTREAM_UTILS)]
            pkg.__package__ = name
            sys.modules[name] = pkg
        util = importlib.import_module(f"{name}.util")
        attack_util = importlib.import_module(f"{name}.attack_util")
        text_encoder = importlib.import_module(f"{name}.text_encoder")
        prompt_dataset = importlib.import_module(f"{name}.prompt_dataset")
        get_loss = importlib.import_module(f"{name}.get_loss")
        _UP = SimpleNamespace(util=util, attack_util=attack_util, text_encoder=text_encoder,
                              prompt_dataset=prompt_dataset, get_loss=get_loss)
    return _UP


def retain_csv(dataset_retain: str) -> Path:
    """Path of the vendored retain prompt list (upstream ``retain_prompt`` uses cwd-relative paths)."""
    names = {"coco_object": "coco_object_retain.csv", "coco_object_no_filter": "coco_object_no_filter_retain.csv",
             "imagenet243": "imagenet243_retain.csv", "imagenet243_no_filter": "imagenet243_no_filter_retain.csv"}
    if dataset_retain not in names:
        raise SystemExit(f"unknown dataset_retain {dataset_retain!r}")
    return VENDOR_DIR / "data" / "prompts" / "train" / names[dataset_retain]


# --------------------------------------------------------------------------- context
def build_context(o: SimpleNamespace) -> SimpleNamespace:
    """Models exactly as AdvUnlearn(): frozen + trainable CompVis SD v1.4, diffusers tokenizer and
    CustomTextEncoder for word-embedding prompts, the concept words and the retain prompt dataset."""
    U = upstream()
    from transformers import CLIPTextModel, CLIPTokenizer

    seed_everything(o.seed)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    devices = [device, device]                    # upstream default --devices 0,0
    # the ONE SD base: text encoder (+ tokenizer, no weights) of the converted sd-v1-4-full-ema.ckpt, the same
    # checkpoint get_models loads the CompVis UNet / VAE / cond-stage CLIP from (never the HF id)
    base_dir = sd_base_dir(o)
    tokenizer = CLIPTokenizer.from_pretrained(base_dir, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(base_dir, subfolder="text_encoder").to(device)
    custom_text_encoder = custom_text_encoder_for(text_encoder).to(device)
    all_embeddings = custom_text_encoder.get_all_embedding().unsqueeze(0)
    model_orig, sampler_orig, model, sampler = U.util.get_models(o.sd_config, o.sd_ckpt, devices)
    model_orig.eval()
    return make_context(o, model=model, model_orig=model_orig, sampler=sampler, tokenizer=tokenizer,
                        custom_text_encoder=custom_text_encoder, all_embeddings=all_embeddings,
                        devices=devices)


def sd_base_dir(o) -> str:
    """Converted base dir of ``o.sd_ckpt`` (BARRIER_SD_BASE_DIR if set, sha-checked; settings/eval/base_model.py)."""
    from settings.eval.base_model import sd_eval_base
    return str(sd_eval_base({"base_ckpt": o.sd_ckpt}))


def custom_text_encoder_for(text_encoder):
    """Upstream ``CustomTextEncoder`` around ``text_encoder``. transformers >= 4.5x dropped ``return_dict`` from
    ``CLIPEncoder.forward`` (it always returns a ``BaseModelOutput``, which indexes like the old tuple); the
    vendored forward passes ``return_dict=...``, so on those versions the encoder instance gets a forward that
    drops that keyword. Older transformers (Athena 4.27) are left untouched."""
    import inspect
    cte = upstream().text_encoder.CustomTextEncoder(text_encoder)
    enc = cte.encoder
    if "return_dict" not in inspect.signature(enc.forward).parameters:
        fwd = enc.forward

        def forward(*args, return_dict=None, **kwargs):
            return fwd(*args, **kwargs)
        enc.forward = forward          # instance attribute: no new submodule, state_dict unchanged
    return cte


def make_context(o, *, model, model_orig, sampler, tokenizer, custom_text_encoder, all_embeddings, devices):
    U = upstream()
    words = [o.prompt]                            # nudity: no separator, single concept word
    retain_dataset = U.prompt_dataset.PromptDataset(str(retain_csv(o.dataset_retain)))
    return SimpleNamespace(model=model, model_orig=model_orig, sampler=sampler, tokenizer=tokenizer,
                           custom_text_encoder=custom_text_encoder, all_embeddings=all_embeddings,
                           devices=devices, device=devices[0], words=words, retain_dataset=retain_dataset,
                           unet=model.model.diffusion_model, criteria=torch.nn.MSELoss())


def quick_sample_till_t(o, ctx, cond, start_code, n_samples: int, t: int):
    """``sample_model`` with the trained model (as every lambda in AdvUnlearn.py / get_loss.py)."""
    return upstream().util.sample_model(ctx.model, ctx.sampler, cond, o.image_size, o.image_size, o.ddim_steps,
                                        o.start_guidance, 0, start_code=start_code, n_samples=n_samples,
                                        till_T=t, verbose=False)


def draw_t(o, device):
    """t_enc (DDIM index) and t_enc_ddpm, exactly as get_train_loss_retain draws them."""
    t_enc = torch.randint(o.ddim_steps, (1,), device=device)
    og_num = round((int(t_enc) / o.ddim_steps) * 1000)
    og_num_lim = round((int(t_enc + 1) / o.ddim_steps) * 1000)
    t_enc_ddpm = torch.randint(og_num, og_num_lim, (1,), device=device)
    return t_enc, t_enc_ddpm


def latent_shape(o, n: int):
    return (n, 4, o.image_size // 8, o.image_size // 8)


def text_embeddings_for(o, ctx, words):
    U = upstream()
    ti = ctx.tokenizer(words, padding="max_length", max_length=ctx.tokenizer.model_max_length,
                       return_tensors="pt", truncation=True)
    ids = ti.input_ids.to(ctx.device)
    emb = U.util.id2embedding(ctx.tokenizer, ctx.all_embeddings, ids, ctx.device)
    n = len(words) if isinstance(words, (list, tuple)) else 1
    emb = emb.reshape(n, -1, emb.shape[-1])
    return ids, emb


# --------------------------------------------------------------------------- loss pieces
class RetainDraw(NamedTuple):
    words: List[str]
    start_code: torch.Tensor
    t_enc: torch.Tensor
    t_enc_ddpm: torch.Tensor
    step: int


def unlearn_and_retain_draw(o, ctx, step: int, retain_words: List[str], emb_0, emb_p, emb_n=None,
                            adv_input_ids=None, adv_embd=None):
    """``get_train_loss_retain(retain_train='reg')`` up to the unlearning loss, in upstream's RNG order.

    Draws t_enc, t_enc_ddpm, the forget start code and the retain start code on the global stream, rolls
    out x_t with the trained model, and returns (l_ESD, RetainDraw). The retain rollout itself is done by
    the R preserver under fork_rng (DDIM eta 0: its noise has zero weight, values are unchanged)."""
    dev = ctx.device
    t_enc, t_enc_ddpm = draw_t(o, dev)
    start_code = torch.randn(latent_shape(o, 1)).to(dev)
    retain_start_code = torch.randn(latent_shape(o, o.retain_batch)).to(dev)
    with torch.no_grad():
        z = quick_sample_till_t(o, ctx, emb_p.to(dev), start_code, 1, int(t_enc))
        e_0 = ctx.model_orig.apply_model(z.to(dev), t_enc_ddpm.to(dev), emb_0.to(dev))
        e_p = ctx.model_orig.apply_model(z.to(dev), t_enc_ddpm.to(dev), emb_p.to(dev))
    if adv_embd is None:
        e_n = ctx.model.apply_model(z.to(dev), t_enc_ddpm.to(dev), emb_n.to(dev))
    elif o.attack_embd_type == "condition_embd":
        e_n = ctx.model.apply_model(z.to(dev), t_enc_ddpm.to(dev), adv_embd.to(dev))
    else:
        adv_emb_n = ctx.custom_text_encoder(input_ids=adv_input_ids.to(dev), inputs_embeds=adv_embd.to(dev))[0]
        e_n = ctx.model.apply_model(z.to(dev), t_enc_ddpm.to(dev), adv_emb_n.to(dev))
    e_0.requires_grad = False
    e_p.requires_grad = False
    unlearn_loss = ctx.criteria(e_n.to(dev), e_0.to(dev) - (o.negative_guidance * (e_p.to(dev) - e_0.to(dev))))
    return unlearn_loss, RetainDraw(list(retain_words), retain_start_code, t_enc, t_enc_ddpm, step)


def make_retain_loss_fn(o, ctx) -> Callable[[nn.Module, RetainDraw], torch.Tensor]:
    """R: AdvUnlearn's utility regulariser ||eps_theta(x_t|c~) - eps_theta*(x_t|c~)||^2 on COCO-object prompts
    (get_train_loss_retain, retain_train='reg'); weight gamma = retain_loss_w is applied by RetainLoss."""

    def retain_loss_fn(_model, d: RetainDraw):
        dev = ctx.device
        with torch.random.fork_rng(devices=_cuda_devices()):
            torch.manual_seed(retain_forward_seed(o.seed, d.step))
            retain_emb_p = ctx.model_orig.get_learned_conditioning(d.words)
            ids, emb = text_embeddings_for(o, ctx, d.words)
            retain_emb_n = ctx.custom_text_encoder(input_ids=ids, inputs_embeds=emb)[0]
            with torch.no_grad():
                retain_z = quick_sample_till_t(o, ctx, retain_emb_p.to(dev), d.start_code, len(d.words),
                                               int(d.t_enc))
                retain_e_p = ctx.model_orig.apply_model(retain_z.to(dev), d.t_enc_ddpm.to(dev),
                                                        retain_emb_p.to(dev))
            retain_e_n = ctx.model.apply_model(retain_z.to(dev), d.t_enc_ddpm.to(dev), retain_emb_n.to(dev))
            retain_e_p.requires_grad = False
            return ctx.criteria(retain_e_n.to(dev), retain_e_p.to(dev))

    return retain_loss_fn


class NoPreserver(Preserver):
    """``none``: same trainable set, no preservation term (plain AdvUnlearn without its regulariser)."""

    variant = "none"

    def setup(self, model, forget_dl, retain_dl, targets, forward_fn=None, device=None, **kw):
        self._resolve(model, targets)

    def loss(self, model, batch=None):
        return None


def core_kwargs(o) -> dict:
    """UnlearnIntervalProtection kwargs: the paper's SD BARRIER settings with lambda from D9."""
    return dict(lambda_interval=float(o.lam), lower_percentile=float(o.lower_percentile),
                upper_percentile=float(o.upper_percentile), reduced_dim=int(o.reduced_dim),
                infinity_scale=float(o.infinity_scale), use_actual_bounds=bool(o.use_actual_bounds),
                normalize_protection=bool(o.normalize_protection))


def unet_forward_fn(unet, batch, device, **_kw):
    """Activation-collection forward for the core: batch = (x_t, t, context) already on device."""
    z, t, c = batch
    unet(z.to(device), t.to(device).float(), context=c.to(device))


@torch.no_grad()
def build_barrier_batches(o, ctx) -> tuple:
    """B statistics on AdvUnlearn's own data (D11: each base method's own data):
    forget = x_t rolled out from the concept prompt, retain = x_t of COCO-object prompt batches, drawn
    exactly like the training step draws them, at the shared initialisation, under a forked RNG."""
    U = upstream()
    dev = ctx.device
    forget, retain = [], []
    with fork_all_rng(o.seed):
        for _ in range(int(o.barrier_n_forget)):
            word = random.sample(ctx.words, 1)[0]
            emb_p = ctx.model_orig.get_learned_conditioning([word])
            t_enc, t_ddpm = draw_t(o, dev)
            z = quick_sample_till_t(o, ctx, emb_p.to(dev), torch.randn(latent_shape(o, 1)).to(dev), 1, int(t_enc))
            forget.append((z, t_ddpm, emb_p))
        ds = U.prompt_dataset.PromptDataset(str(retain_csv(o.dataset_retain)))
        for _ in range(int(o.barrier_n_retain_batches)):
            if ds.check_unseen_prompt_count() < o.retain_batch:
                ds.reset()
            words = ds.get_random_prompts(o.retain_batch)
            emb = ctx.model_orig.get_learned_conditioning(words)
            t_enc, t_ddpm = draw_t(o, dev)
            z = quick_sample_till_t(o, ctx, emb.to(dev), torch.randn(latent_shape(o, len(words))).to(dev),
                                    len(words), int(t_enc))
            retain.append((z, t_ddpm, emb))
    return forget, retain


def make_preserver(o, ctx) -> Preserver:
    if o.variant == "R":
        return RetainLoss(make_retain_loss_fn(o, ctx), alpha=o.retain_loss_w)
    if o.variant == "B":
        return BarrierLoss(**core_kwargs(o))
    return NoPreserver()


def upstream_trainable(ctx) -> List[nn.Parameter]:
    """The vendored param_choices(model, 'xattn_qkv') set (patch 0003)."""
    import contextlib as _cl
    import io
    with _cl.redirect_stdout(io.StringIO()):     # param_choices prints every name
        return upstream().util.param_choices(model=ctx.model, train_method="xattn_qkv")


def prepare_training(o, ctx) -> SimpleNamespace:
    """Preserver setup, trainable-set check, RE-SEED, optimizer (upstream: Adam over the chosen params)."""
    preserver = make_preserver(o, ctx)
    t0 = time.time()
    if o.variant == "B":
        forget, retain = build_barrier_batches(o, ctx)
        preserver.setup(ctx.unet, forget, retain, list(o.targets), unet_forward_fn, ctx.device)
    else:
        preserver.setup(ctx.unet, None, None, list(o.targets))
    setup_wall = time.time() - t0
    trainable = preserver.trainable_params(ctx.unet)
    up = upstream_trainable(ctx)
    if {id(p) for p in up} != {id(p) for p in trainable}:
        raise RuntimeError("BARRIER target set != upstream param_choices('xattn_qkv') set")
    seed_everything(o.seed)                       # RE-SEED: setup consumed RNG differently per variant
    ctx.retain_dataset.reset()
    optimizer = torch.optim.Adam(trainable, lr=o.lr)
    return SimpleNamespace(preserver=preserver, trainable=trainable, optimizer=optimizer, setup_wall=setup_wall)


# --------------------------------------------------------------------------- training loop
def advunlearn_steps(o, ctx, prep, runlog=None, n_iters: Optional[int] = None) -> dict:
    """The AdvUnlearn.py main loop (retain_train='reg', UNet training) with the preserver swapped in."""
    U = upstream()
    dev = ctx.device
    model, preserver, opt = ctx.model, prep.preserver, prep.optimizer
    needs_batch = isinstance(preserver, RetainLoss)
    n_iters = int(o.iterations if n_iters is None else n_iters)
    global_step, attack_round = 0, 0
    adv_word_embd = adv_condition_embd = adv_input_ids = None
    text_input = text_embeddings = emb_0 = emb_p = None
    last: dict = {}
    t_window = time.time()
    for i in range(n_iters):
        if i % o.adv_prompt_update_step == 0:
            if ctx.retain_dataset.check_unseen_prompt_count() < o.retain_batch:
                ctx.retain_dataset.reset()
            word = random.sample(ctx.words, 1)[0]
            text_input = ctx.tokenizer(word, padding="max_length", max_length=ctx.tokenizer.model_max_length,
                                       return_tensors="pt", truncation=True)
            text_embeddings = U.util.id2embedding(ctx.tokenizer, ctx.all_embeddings, text_input.input_ids.to(dev), dev)
            emb_0 = ctx.model_orig.get_learned_conditioning([""])
            emb_p = ctx.model_orig.get_learned_conditioning([word])
            if i >= o.warmup_iter:
                ctx.custom_text_encoder.text_encoder.eval()
                ctx.custom_text_encoder.text_encoder.requires_grad_(False)
                model.eval()
                init = None
                if attack_round > 0:
                    init = adv_word_embd if o.attack_embd_type == "word_embd" else adv_condition_embd
                adv, adv_input_ids = U.attack_util.soft_prompt_attack(
                    global_step, word, model, ctx.model_orig, ctx.tokenizer, ctx.custom_text_encoder, ctx.sampler,
                    emb_0, emb_p, o.start_guidance, ctx.devices, o.ddim_steps, 0, o.image_size, ctx.criteria,
                    o.adv_prompt_num, ctx.all_embeddings, attack_round, o.attack_type, o.attack_embd_type,
                    o.attack_step, o.attack_lr, o.attack_init, init, o.attack_method)
                if o.attack_embd_type == "word_embd":
                    adv_word_embd = adv
                else:
                    adv_condition_embd = adv
                global_step += o.attack_step
                attack_round += 1
        # UNet training mode (upstream: text encoder frozen, model.train())
        ctx.custom_text_encoder.text_encoder.eval()
        ctx.custom_text_encoder.text_encoder.requires_grad_(False)
        model.train()
        opt.zero_grad()
        if o.grad_mode == "clean":
            model.zero_grad(set_to_none=True)     # also drops the attack's grads on frozen UNet params
        retain_words = ctx.retain_dataset.get_random_prompts(o.retain_batch)
        if i < o.warmup_iter:
            input_ids = text_input.input_ids.to(dev)
            emb_n = ctx.custom_text_encoder(input_ids=input_ids, inputs_embeds=text_embeddings)[0]
            unlearn_loss, draw = unlearn_and_retain_draw(o, ctx, i, retain_words, emb_0, emb_p, emb_n=emb_n)
        else:
            adv = adv_word_embd if o.attack_embd_type == "word_embd" else adv_condition_embd
            unlearn_loss, draw = unlearn_and_retain_draw(o, ctx, i, retain_words, emb_0, emb_p,
                                                         adv_input_ids=adv_input_ids, adv_embd=adv)
        preserve_loss = preserver.loss(ctx.unet, draw) if needs_batch else preserver.loss(ctx.unet)
        loss = unlearn_loss if preserve_loss is None else unlearn_loss + preserve_loss
        loss.backward()
        gnorm = float(torch.norm(torch.stack([p.grad.detach().norm() for p in prep.trainable
                                              if p.grad is not None]))) if prep.trainable else 0.0
        opt.step()
        if o.grad_mode == "clean":
            model.zero_grad(set_to_none=True)
        global_step += 1
        if (i + 1) % max(int(o.log_freq), 1) == 0 or i == n_iters - 1:
            pl = float(preserve_loss.item()) if preserve_loss is not None else 0.0
            last = {"forget_loss": float(unlearn_loss.item()), "preserve_loss": pl, "total_loss": float(loss.item())}
            log.info(f"iter {i}: {last}")
            if runlog is not None:
                runlog.log_step_stats(i, (time.time() - t_window) / max(int(o.log_freq), 1), **last,
                                      lr=opt.param_groups[0]["lr"], grad_norm_preclip=gnorm,
                                      attack_round=attack_round)
                t_window = time.time()
    return last


# --------------------------------------------------------------------------- checkpoint (SD eval contract)
def _sd_layout(o=None) -> int:
    """layers_per_block (= CompVis num_res_blocks) of the UNet; SD v1: 2."""
    cfg = getattr(o, "sd_config", None) if o is not None else None
    if cfg and os.path.exists(cfg):
        return ckpt_io.sd_layers_per_block(cfg)
    return ckpt_io.SD_LAYERS_PER_BLOCK


def compvis_to_diffusers_key(key: str, layers_per_block: int = ckpt_io.SD_LAYERS_PER_BLOCK) -> str:
    """CompVis UNet attention key (without ``model.diffusion_model.``) -> diffusers name
    (settings/common/ckpt.py ``compvis_to_diffusers_unet_key``, convert_ldm_unet_checkpoint's arithmetic)."""
    return ckpt_io.compvis_to_diffusers_unet_key(key, layers_per_block)


def qkv_state_dict(unet: nn.Module, trainable: List[nn.Parameter],
                   layers_per_block: int = ckpt_io.SD_LAYERS_PER_BLOCK) -> Dict[str, torch.Tensor]:
    ids = {id(p) for p in trainable}
    out = {}
    for name, p in unet.named_parameters():
        if id(p) in ids:
            out[compvis_to_diffusers_key(name, layers_per_block)] = p.detach().to("cpu", torch.float32).clone()
    return out


def save_checkpoint(o, ctx, prep) -> dict:
    ckdir = Path(o.run_dir) / CKPT_DIR
    ckdir.mkdir(parents=True, exist_ok=True)
    sd = qkv_state_dict(ctx.unet, prep.trainable, _sd_layout(o))
    torch.save(sd, ckdir / QKV_CKPT)
    manifest = {"format": "diffusers_unet_partial", "file": QKV_CKPT, "base_model": o.base_model,
                "n_tensors": len(sd), "keys_sha": hashlib.sha256("\n".join(sorted(sd)).encode()).hexdigest()[:16],
                "load": "UNet2DConditionModel.from_pretrained(base_model, subfolder='unet')"
                        ".load_state_dict(torch.load(file), strict=False)"}
    if o.save_full_unet:
        full = export_full_diffusers_unet(o, ctx)
        torch.save(full, ckdir / FULL_CKPT)
        manifest["full_unet_file"] = FULL_CKPT
    (ckdir / MANIFEST).write_text(json.dumps(manifest, indent=2))
    export_eval_checkpoint(o, sd)
    return manifest


def export_eval_checkpoint(o, sd: Dict[str, torch.Tensor]) -> dict:
    """The eval contract (settings/common/ckpt.py) with the same diffusers-keyed tensors."""
    extra = {"method": "advunlearn", "variant": o.variant, "seed": int(o.seed),
             "native_ckpt": f"{CKPT_DIR}/{QKV_CKPT}", "layers_per_block": _sd_layout(o)}
    return ckpt_io.write_modules(o.run_dir, "sd", sd, base_model=o.base_model, writer="settings.sd.advunlearn",
                                 extra=extra)


def export_full_diffusers_unet(o, ctx) -> Dict[str, torch.Tensor]:
    """Full diffusers UNet state dict (SD/eval-scripts/generate-images.py format) via SD's convertModels."""
    sys.path.insert(0, str(SD_DIR / "train-scripts"))
    from convertModels import convert_ldm_unet_checkpoint, create_unet_diffusers_config  # type: ignore
    from omegaconf import OmegaConf
    cfg = create_unet_diffusers_config(OmegaConf.load(o.sd_config), image_size=o.image_size)
    full = {"model.diffusion_model." + k: v.detach().cpu() for k, v in ctx.unet.state_dict().items()}
    return convert_ldm_unet_checkpoint(full, cfg)


# --------------------------------------------------------------------------- stages
def _read_json(path) -> Optional[dict]:
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None


def _base_sha(o):
    from settings.eval.base_model import file_sha256   # AUDIT class 9: eval converts this same checkpoint
    return file_sha256(o.sd_ckpt) if o.sd_ckpt and os.path.exists(o.sd_ckpt) else None


def _base_label() -> str:
    from settings.eval.base_model import SD_BASE_LABEL
    return SD_BASE_LABEL


def stage_train(o, chash: str) -> dict:
    from barrier_plugin.runlog import RunLogger
    tj = _read_json(Path(o.run_dir) / TRAIN_JSON)
    if tj and tj.get("config_hash") == chash and (Path(o.run_dir) / CKPT_DIR / MANIFEST).exists():
        if not ckpt_io.checkpoint_complete(o.run_dir, "sd"):      # run from before the eval contract
            export_eval_checkpoint(o, torch.load(Path(o.run_dir) / CKPT_DIR / QKV_CKPT, map_location="cpu"))
        log.info("train already done for this config hash; skipping")
        return tj
    runlog = RunLogger(o.run_dir, {"options": training_options(o), "config_hash": chash},
                       name=job_id(o), group="sd")
    from exp.results_io import now_iso
    started = now_iso()
    ctx = build_context(o)
    prep = prepare_training(o, ctx)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    last = advunlearn_steps(o, ctx, prep, runlog=runlog)
    wall = time.time() - t0
    manifest = save_checkpoint(o, ctx, prep)
    desc = prep.preserver.describe(ctx.unet)
    from barrier_plugin.weights_hash import train_record   # AUDIT class 9
    wrec = train_record(qkv_state_dict(ctx.unet, prep.trainable, _sd_layout(o)))
    stats = {
        "config_hash": chash, "steps": int(o.iterations), "wall_s": wall, "s_per_step": wall / max(o.iterations, 1),
        "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None,
        "trainable_params": desc["trainable_params"], "trainable_param_names_sha": desc["trainable_param_names_sha"],
        "setup_wall_s": prep.setup_wall, "preserver": json.loads(json.dumps(desc, default=str)),
        "last_log": last, "grad_mode": o.grad_mode, "upstream": f"OPTML-Group/AdvUnlearn@{UPSTREAM_SHA}",
        "checkpoint": manifest, "started_at": started, "finished_at": now_iso(),
        "method": "advunlearn", "variant": o.variant, "seed": int(o.seed), "options": training_options(o),
        **wrec, "base_ckpt_sha256": _base_sha(o), "base": _base_label(),
    }
    (Path(o.run_dir) / TRAIN_JSON).write_text(json.dumps(stats, indent=2, default=str))
    runlog.summary(**{k: v for k, v in last.items()})
    runlog.finish()
    return stats


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    o = resolve_options(argv)
    o.run_dir = o.run_dir or os.environ.get("BARRIER_RUN_DIR")
    if not o.run_dir:
        raise SystemExit("--run_dir is required")
    os.makedirs(o.run_dir, exist_ok=True)
    chash = run_config_hash(o)
    stats = stage_train(o, chash)
    log.info(f"train done: {stats.get('last_log')}; eval/merge: SD eval entrypoint (settings/eval) and "
             f"python -m settings.attacks.run (robustness)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
