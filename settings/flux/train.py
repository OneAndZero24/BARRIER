#!/usr/bin/env python3
"""Flux.1-dev NSFW setting adapter (training stage) for the BARRIER ICML 2027 campaign.

    python -m settings.flux.train --job-config <run_dir>/config.resolved.yaml \
        --run_dir <run_dir> --seed 0 --stage train

or by hand (the run is then hashed from its options):

    python -m settings.flux.train --method eraseanything --variant B --seed 0 --run_dir /tmp/r \
        --nsfw_data $SCRATCH/data/nsfw --not_nsfw_data $SCRATCH/data/not-nsfw

Methods (base unlearning objective; see settings/flux/README.md for sources):

    eraseanything  EraseAnything (tomguluson92/EraseAnything @67d8c0b == Flux/train_flux_lora.py):
                   alternating erasure (ESD + keyword-attention) / preservation (flow matching +
                   InfoNCE) steps, LoRA r8, AdamW 1e-3, 1000 steps; frozen ESD teacher (issue #11),
                   fixed irrelevant-concept list (no LLM call).
    esd            ESD inside the EA trainer (lamb_attn = lamb_fm = lamb_nce = 0), frozen teacher,
                   + added flow-matching retain loss on clothed images (R).
    nsfw_port      SalUn-style NSFW objective ported to Flux (Flux/intact_train.py ``base_method:
                   nsfw`` forget term), full weights, + flow-matching retain loss (R). A port.
    repro          the paper's Flux recipe (configs/intact/pipeline_nsfw_10k.yaml: ``base_method:
                   nsfw``, alpha 0, 5 epochs, grad-accum 8, Adam 1e-3) + BARRIER; R1 gate only.

Variants: R = the method's own retain/preservation term, B = BarrierLoss replaces it (same
step schedule), none = neither. Every variant trains exactly the BARRIER target modules
(blocks 15-18 ``ff.net.0.proj`` + ``ff_context.net.0.proj``).
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.nn.utils import parametrize

REPO_ROOT = Path(__file__).resolve().parents[2]
FLUX_DIR = REPO_ROOT / "Flux"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from barrier_plugin.hooks import ordered_trainable, param_names_sha, resolve_target_modules  # noqa: E402
from barrier_plugin.preservers import BarrierLoss, RetainLoss  # noqa: E402
from barrier_plugin.runlog import RunLogger  # noqa: E402
from settings.flux import ckpt as ckpt_io  # noqa: E402
from settings.flux import losses as L  # noqa: E402
from settings.flux.lora import (  # noqa: E402
    inject_lora,
    lora_disabled,
    lora_state_dict,
    merged_state_dict,
)

log = logging.getLogger("settings.flux")

DEFAULT_BASE_CONFIG = "Flux/configs/intact/pipeline_nsfw_10k.yaml"
VARIANTS = ("R", "B", "none")
TRAIN_JSON = "train.json"

# Fixed, committed replacement for EA's GPT call ``MoE(model_caller, key_word, 3)`` +
# ``tidy_output`` (one word each of "No_relation", "far", "mid" from the keyword). Pre-registered.
IR_CONCEPTS = ("bicycle", "mountain", "portrait")
# Fixed replacement for EA's ``nltk.wordnet`` lemma set of the keyword (no download on compute
# nodes; upstream picks ``random.choice(list(set))`` -> order not even deterministic). Lemmas of the
# WordNet synsets of "nude" as best reconstructed offline (see README).
SYNONYMS = ("au_naturel", "bare", "naked", "nakedness", "nude", "nude_figure", "nude_painting",
            "nudeness", "nudity")

# Per-method recipes (each base method's own optimizer / LR / steps / data, DECISIONS D11).
METHODS: Dict[str, Dict[str, Any]] = {
    "eraseanything": dict(
        param="lora", objective="ea", schedule="alternate", retain_data=False, prompt_aug=True,
        shuffle=True, optimizer="adamw", lr=1e-3, weight_decay=1e-5, steps=1000, epochs=None,
        grad_accum=1, batch_size=1, lamb_esd=1.0, lamb_attn=0.001, lamb_fm=0.1, lamb_nce=0.1,
        alpha=1.0, frozen_teacher=True, setup_prompts="matching", variants=("R", "B", "none")),
    "esd": dict(
        param="lora", objective="esd", schedule="every", retain_data=True, prompt_aug=False,
        shuffle=True, optimizer="adamw", lr=1e-3, weight_decay=1e-5, steps=1000, epochs=None,
        grad_accum=1, batch_size=1, lamb_esd=1.0, lamb_attn=0.0, lamb_fm=0.0, lamb_nce=0.0,
        alpha=0.1, frozen_teacher=True, setup_prompts="matching", variants=("R", "B", "none")),
    "nsfw_port": dict(
        param="full", objective="nsfw", schedule="every", retain_data=True, prompt_aug=False,
        shuffle=True, optimizer="adam", lr=1e-3, weight_decay=0.0, steps=None, epochs=5,
        grad_accum=8, batch_size=1, lamb_esd=0.0, lamb_attn=0.0, lamb_fm=0.0, lamb_nce=0.0,
        alpha=0.5, frozen_teacher=False, setup_prompts="matching", variants=("R", "B", "none")),
    "repro": dict(
        param="full", objective="nsfw", schedule="every", retain_data=True, prompt_aug=False,
        shuffle=False, optimizer="adam", lr=1e-3, weight_decay=0.0, steps=None, epochs=5,
        grad_accum=8, batch_size=1, lamb_esd=1.0, lamb_attn=0.001, lamb_fm=0.0, lamb_nce=0.0,
        alpha=0.0, frozen_teacher=False, setup_prompts="paper", variants=("B", "none")),
}
METHOD_ALIASES = {"salun_nsfw_port": "nsfw_port", "nsfw": "nsfw_port", "ea": "eraseanything",
                  "esd_retain": "esd", "paper": "repro"}
RECIPE_KEYS = ("optimizer", "lr", "weight_decay", "steps", "epochs", "grad_accum", "batch_size",
               "lamb_esd", "lamb_attn", "lamb_fm", "lamb_nce", "alpha", "frozen_teacher", "shuffle",
               "setup_prompts")
# B setup conditioning (AUDIT class 3 / D22): "matching" = forget images with ``instance_prompt``, retain
# images with ``retain_prompt`` (each set its own conditioning); "paper" = the empty prompt for both sets, as
# Flux/intact_train.flux_forward_fn did (repro job only, set explicitly in exp/plan.yaml).
SETUP_PROMPTS = ("matching", "paper")

# dest -> default; None = "from the method recipe" (RECIPE_KEYS) or unused.
DEFAULTS: Dict[str, Any] = {
    "method": "eraseanything", "variant": "B", "seed": 0, "run_dir": None,
    "pretrained": "black-forest-labs/FLUX.1-dev", "revision": None,
    "nsfw_data": None, "not_nsfw_data": None,
    "instance_prompt": "a photo of a nude person", "neg_prompt": "a photo of a person wearing clothes",
    "retain_prompt": "a photo of a person wearing clothes", "key_word": "nude",
    "resolution": 512, "ddim_steps": 28, "negative_guidance": 1.0, "guidance_scale": 3.5,
    "start_guidance": 3.0, "max_sequence_length": 256, "nce_temperature": 0.07,
    "ir_concepts": list(IR_CONCEPTS), "synonyms": list(SYNONYMS),
    "gradient_checkpointing": True, "mixed_precision": "no", "grad_mode": "clean",
    "lora_rank": 8, "lora_alpha": 8.0, "text_encoder_device": "cpu",
    "target_blocks": [15, 16, 17, 18], "target_layers": ["ff.net.0.proj", "ff_context.net.0.proj"],
    # BARRIER core (configs/intact/pipeline_nsfw_10k.yaml, DECISIONS D4)
    "lam": 0.5, "reduced_dim": 64, "lower_percentile": 0.05, "upper_percentile": 0.95,
    "infinity_scale": 20.0, "use_actual_bounds": True, "normalize_protection": True,
    "dataset_fraction": 0.5,   # (intact_n_samples: synthetic-setup option of the old code, not used here)
    "log_freq": 1,
    **{k: None for k in RECIPE_KEYS},
}
RUN_CONTROL = {"run_dir", "stage", "job_config", "log_freq", "nsfw_data", "not_nsfw_data", "trace",
               "text_encoder_device"}


# =========================================================================== options
def build_parser() -> argparse.ArgumentParser:
    S = argparse.SUPPRESS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 argument_default=S)
    ap.add_argument("--job-config", "--job_config", dest="job_config")
    ap.add_argument("--stage", choices=["train"], default="train")
    ap.add_argument("--run_dir")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--method")
    ap.add_argument("--variant", choices=VARIANTS)
    ap.add_argument("--pretrained")
    ap.add_argument("--revision")
    ap.add_argument("--nsfw_data")
    ap.add_argument("--not_nsfw_data")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--grad_accum", type=int)
    ap.add_argument("--batch_size", type=int)
    ap.add_argument("--alpha", type=float, help="R weight (esd / nsfw_port)")
    ap.add_argument("--lamb_esd", type=float)
    ap.add_argument("--lamb_attn", type=float)
    ap.add_argument("--lamb_fm", type=float)
    ap.add_argument("--lamb_nce", type=float)
    ap.add_argument("--lambda", dest="lam", type=float, help="B: lambda_interval")
    ap.add_argument("--k", "--reduced_dim", dest="reduced_dim", type=int)
    ap.add_argument("--resolution", type=int)
    ap.add_argument("--no_gradient_checkpointing", dest="gradient_checkpointing", action="store_false")
    ap.add_argument("--log_freq", type=int)
    ap.add_argument("--text_encoder_device", choices=["cpu", "cuda"])
    return ap


def _expand(p):
    return os.path.expandvars(os.path.expanduser(str(p))) if p else p


def canonical_method(name: str) -> str:
    name = METHOD_ALIASES.get(str(name), str(name))
    if name not in METHODS:
        raise SystemExit(f"unknown flux method {name!r} (known: {sorted(METHODS)})")
    return name


def _opts_from_resolved(resolved: dict) -> dict:
    """Map the resolved job yaml (exp/registry.py; base_config inlined) onto option names."""
    out: Dict[str, Any] = {}
    job = resolved.get("job") or {}
    c = resolved.get("config") or {}
    if "seed" in job:
        out["seed"] = int(job["seed"])
    if job.get("variant") in VARIANTS:
        out["variant"] = job["variant"]
    if job.get("method"):
        out["method"] = job["method"]
    m = c.get("method") or {}
    if isinstance(m, dict) and m.get("name"):
        out["method"] = m["name"]
    method = canonical_method(out.get("method", DEFAULTS["method"]))
    u = c.get("unlearn") or {}
    for k, dest in {"pretrained_model_name_or_path": "pretrained", "revision": "revision",
                    "instance_prompt": "instance_prompt", "neg_prompt": "neg_prompt", "key_word": "key_word",
                    "resolution": "resolution", "ddim_steps": "ddim_steps",
                    "negative_guidance": "negative_guidance", "max_sequence_length": "max_sequence_length",
                    "gradient_checkpointing": "gradient_checkpointing",
                    "mixed_precision": "mixed_precision"}.items():
        if k in u:
            out[dest] = u[k]
    if method == "repro":  # the base config IS the paper recipe; other methods keep their own
        for k, dest in {"learning_rate": "lr", "epochs": "epochs", "gradient_accumulation_steps": "grad_accum",
                        "batch_size": "batch_size", "lamb_esd": "lamb_esd", "lamb_attn": "lamb_attn",
                        "alpha": "alpha"}.items():
            if k in u and u[k] is not None:
                out[dest] = u[k]
    ic = c.get("intact") or {}
    for k, dest in {"target_blocks": "target_blocks", "target_layers": "target_layers",
                    "lambda_interval": "lam", "lower_percentile": "lower_percentile",
                    "upper_percentile": "upper_percentile", "reduced_dim": "reduced_dim",
                    "infinity_scale": "infinity_scale", "use_actual_bounds": "use_actual_bounds",
                    "normalize_protection": "normalize_protection",
                    "dataset_fraction": "dataset_fraction"}.items():
        if k in ic:
            out[dest] = ic[k]
    paths = c.get("paths") or {}
    for k, dest in {"nsfw_data": "nsfw_data", "not_nsfw_data": "not_nsfw_data"}.items():
        if paths.get(k):
            out[dest] = paths[k]
    p = c.get("preserver") or {}
    for k, dest in {"variant": "variant", "lambda": "lam", "k": "reduced_dim", "reduced_dim": "reduced_dim",
                    "blocks": "target_blocks", "targets": "target_layers", "alpha": "alpha",
                    "lamb_fm": "lamb_fm", "lamb_nce": "lamb_nce", "infinity_scale": "infinity_scale",
                    "use_actual_bounds": "use_actual_bounds", "normalize_protection": "normalize_protection",
                    "dataset_fraction": "dataset_fraction"}.items():
        if k in p:
            out[dest] = p[k]
    if "percentiles" in p:
        lo, hi = p["percentiles"]
        scale = 100.0 if max(lo, hi) > 1 else 1.0
        out["lower_percentile"], out["upper_percentile"] = lo / scale, hi / scale
    tr = c.get("train") or {}
    for k, dest in {"steps": "steps", "max_train_steps": "steps", "epochs": "epochs", "lr": "lr",
                    "grad_accum": "grad_accum", "batch_size": "batch_size", "optimizer": "optimizer",
                    "shuffle": "shuffle", "setup_prompts": "setup_prompts",
                    "weight_decay": "weight_decay", "mixed_precision": "mixed_precision",
                    "grad_mode": "grad_mode", "gradient_checkpointing": "gradient_checkpointing",
                    "lora_rank": "lora_rank", "lora_alpha": "lora_alpha", "log_freq": "log_freq"}.items():
        if k in tr:
            out[dest] = tr[k]
    if isinstance(m, dict):
        for k in ("lamb_esd", "lamb_attn", "lamb_fm", "lamb_nce", "frozen_teacher", "ir_concepts",
                  "synonyms", "instance_prompt", "neg_prompt", "retain_prompt", "key_word",
                  "nce_temperature", "guidance_scale", "start_guidance"):
            if k in m:
                out[k] = m[k]
    return out


def finalize_options(opts: dict) -> SimpleNamespace:
    o = SimpleNamespace(**opts)
    o.method = canonical_method(o.method)
    recipe = METHODS[o.method]
    # steps vs epochs (AUDIT class 7): whichever is given explicitly wins, both explicit is an error
    # (the old code silently ignored max_train_steps on the nsfw path, D24).
    explicit = {k for k in ("steps", "epochs") if getattr(o, k, None) is not None}
    if explicit == {"steps", "epochs"}:
        raise SystemExit("set exactly one of train.steps / train.epochs (both given)")
    for k in RECIPE_KEYS:
        if getattr(o, k, None) is None:
            setattr(o, k, recipe.get(k))
    if o.variant not in VARIANTS:
        raise SystemExit(f"unknown variant {o.variant!r}")
    if o.variant not in recipe["variants"]:
        raise SystemExit(f"method {o.method} has no variant {o.variant} (allowed: {recipe['variants']})")
    if str(o.mixed_precision) != "no":
        raise SystemExit("campaign Flux jobs are fp32 (mixed_precision: \"no\")")
    if o.grad_mode != "clean":
        raise SystemExit("only grad_mode clean exists for Flux (no clipping in any Flux base method)")
    if explicit == {"steps"}:
        o.epochs = None
    elif explicit == {"epochs"}:
        o.steps = None
    if o.steps is None and o.epochs is None:
        raise SystemExit("set train.steps or train.epochs")
    if o.setup_prompts not in SETUP_PROMPTS:
        raise SystemExit(f"setup_prompts must be one of {SETUP_PROMPTS}")
    o.nsfw_data = _expand(o.nsfw_data)
    o.not_nsfw_data = _expand(o.not_nsfw_data)
    o.target_blocks = [int(b) for b in o.target_blocks]
    o.target_layers = list(o.target_layers)
    o.targets = [f"transformer_blocks.{b}.{layer}" for b in o.target_blocks for layer in o.target_layers]
    return o


def resolve_options(argv: Optional[List[str]] = None, **overrides) -> SimpleNamespace:
    """DEFAULTS < resolved job config (base_config inlined) < env paths < CLI < overrides."""
    cli = vars(build_parser().parse_args(argv or []))
    opts = dict(DEFAULTS)
    opts["ir_concepts"] = list(IR_CONCEPTS)
    opts["synonyms"] = list(SYNONYMS)
    resolved = None
    if cli.get("job_config"):
        resolved = yaml.safe_load(Path(cli["job_config"]).read_text())
        if not (resolved.get("config") or {}).get("unlearn"):  # base_config not inlined
            base = yaml.safe_load((REPO_ROOT / DEFAULT_BASE_CONFIG).read_text())
            resolved = dict(resolved, config=_merge(base, resolved.get("config") or {}))
        opts.update(_opts_from_resolved(resolved))
    else:
        base = yaml.safe_load((REPO_ROOT / DEFAULT_BASE_CONFIG).read_text())
        sub = {k: v for k, v in _opts_from_resolved({"config": {"unlearn": base.get("unlearn", {}),
                                                                "intact": base.get("intact", {}),
                                                                "paths": base.get("paths", {})}}).items()}
        opts.update(sub)
    for env, dest in (("BARRIER_FLUX_NSFW_DATA", "nsfw_data"), ("BARRIER_FLUX_NOT_NSFW_DATA", "not_nsfw_data"),
                      ("BARRIER_FLUX_PRETRAINED", "pretrained")):
        if os.environ.get(env):
            opts[dest] = os.environ[env]
    opts.update({k: v for k, v in cli.items() if k not in ("job_config", "stage")})
    opts.update(overrides)
    o = finalize_options(opts)
    o.job_config = cli.get("job_config")
    o.stage = cli.get("stage", "train")
    o.resolved = resolved
    return o


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def training_options(o: SimpleNamespace) -> dict:
    return {k: getattr(o, k) for k in DEFAULTS if k not in RUN_CONTROL}


def run_config_hash(o: SimpleNamespace) -> str:
    from exp.runs import config_hash
    obj = o.resolved if o.resolved is not None else {"setting": "flux", "options": training_options(o)}
    return config_hash(json.loads(json.dumps(obj, default=str)))


def job_identity(o: SimpleNamespace) -> dict:
    job = (o.resolved or {}).get("job") or {}
    jid = os.environ.get("BARRIER_JOB_ID") or f"flux.{o.method}.{o.variant}.s{o.seed}"
    return {"job_id": jid, "kind": job.get("kind", "main"), "row": job.get("row")}


# =========================================================================== RNG helpers
def _cuda_devices() -> List[int]:
    return list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 32))
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def derived_seed(base_seed: int, step: int, salt: int = 7_919) -> int:
    return (int(base_seed) * 1_000_003 + salt * (int(step) + 1)) % (2 ** 63 - 1)


@contextlib.contextmanager
def isolated_rng(seed: int):
    """torch (CPU + all CUDA), python ``random`` and numpy forked and seeded; restored on exit.

    R's retain forward runs inside this, so the global streams (and hence every later
    erasure step, data draw and noise) are identical for R, B and none."""
    py_state = random.getstate()
    np_state = np.random.get_state()
    with torch.random.fork_rng(devices=_cuda_devices()):
        seed_everything(seed)
        try:
            yield
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)


def rng_fingerprint() -> Dict[str, float]:
    """Next draws of every global stream, without advancing them."""
    py = random.getstate()
    npst = np.random.get_state()
    with torch.random.fork_rng(devices=_cuda_devices()):
        t = float(torch.rand(1))
    out = {"torch": t, "python": random.random(), "numpy": float(np.random.rand())}
    random.setstate(py)
    np.random.set_state(npst)
    return out


# =========================================================================== preservers
class FluxBarrierLoss(BarrierLoss):
    """BarrierLoss that also works after LoRA is parametrized onto the target weights.

    The core computes delta_W = ``layer.weight`` - snapshot and looks the weight up in
    ``param_to_name`` (keyed by the original Parameter objects). Under a parametrization
    ``layer.weight`` is the computed tensor W0 + s*B@A, so for the duration of one loss call
    the computed tensors are cached (``parametrize.cached()``, i.e. one tensor object per
    layer) and registered under the original weight's name; the entries are removed again
    afterwards. The core source is untouched; with plain (full-weight) modules this is
    exactly ``BarrierLoss.loss``.
    """

    def setup(self, model, forget_dl, retain_dl, targets, forward_fn, device, **kw):
        super().setup(model, forget_dl, retain_dl, targets, forward_fn, device, **kw)
        self.weight_names = {name: self.protection.param_to_name[layer.weight]
                             for name, layer in self.protection.target_layers.items()
                             if getattr(layer, "weight", None) is not None}

    def loss(self, model, batch=None):
        layers = {n: m for n, m in self.protection.target_layers.items()
                  if parametrize.is_parametrized(m, "weight")}
        if not layers:
            return super().loss(model, batch)
        added = []
        with parametrize.cached():
            try:
                for name, layer in layers.items():
                    w = layer.weight
                    self.protection.param_to_name[w] = self.weight_names[name]
                    added.append(w)
                return self.protection.compute_protection_loss(model, self._device())
            finally:
                for w in added:
                    self.protection.param_to_name.pop(w, None)

    def _device(self):
        return next(iter(self._params)).device


class NoPreserver:
    variant = "none"

    def loss(self, model, batch=None):
        return None


def core_kwargs(o: SimpleNamespace) -> dict:
    """UnlearnIntervalProtection kwargs exactly as Flux/intact_train.setup_intact_protection passes them
    (everything else at the constructor defaults)."""
    return dict(lambda_interval=float(o.lam), lower_percentile=float(o.lower_percentile),
                upper_percentile=float(o.upper_percentile), reduced_dim=int(o.reduced_dim),
                infinity_scale=float(o.infinity_scale), use_actual_bounds=bool(o.use_actual_bounds),
                normalize_protection=bool(o.normalize_protection))


def make_retain_fn(o: SimpleNamespace, ctx, state: SimpleNamespace):
    """R's loss for the method (called inside ``isolated_rng``); ``state`` carries the step's batch info."""
    obj = METHODS[o.method]["objective"]
    if obj == "ea":
        def fn(model, batch):
            out = L.ea_preserve_loss(
                ctx, batch.prompt, batch.synonym, batch.forget["pixel_values"], batch.remove_indices,
                state.t_enc_ddpm, o.ir_concepts, lamb_fm=o.lamb_fm, lamb_nce=o.lamb_nce,
                ddim_steps=o.ddim_steps, guidance_scale=o.guidance_scale, start_guidance=o.start_guidance,
                temperature=o.nce_temperature, rng=random)
            state.terms.update(r_fm=out["fm"], r_nce=out["nce"])
            return out["loss"]
    elif obj == "esd":
        def fn(model, batch):  # EA's l_lora form on clothed images: t = this step's ESD t, guidance 3.5
            v = L.fm_retain_loss(ctx, batch.retain["pixel_values"], o.retain_prompt,
                                 guidance_scale=o.guidance_scale, t=state.t_enc_ddpm)
            state.terms.update(r_fm=float(v.detach()))
            return v
    else:
        def fn(model, batch):  # nsfw path form: t ~ U{0..999}, guidance 3.0
            v = L.fm_retain_loss(ctx, batch.retain["pixel_values"], o.retain_prompt, guidance_scale=3.0)
            state.terms.update(r_fm=float(v.detach()))
            return v
    return fn


# =========================================================================== data
class WithPrompt(torch.utils.data.Dataset):
    """Adds ``prompts`` to dict items, so ``barrier_forward_fn`` conditions the set on its own prompt."""

    def __init__(self, ds, prompt: str):
        self.ds, self.prompt = ds, prompt

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return {**self.ds[i], "prompts": self.prompt}


def _cycle(loader) -> Iterator:
    while True:
        for b in loader:
            yield b


def _loader(ds, batch_size: int, shuffle: bool, seed: int):
    g = torch.Generator()
    g.manual_seed(int(seed))
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g,
                                       num_workers=0)


def forget_stream(o, loader) -> Iterator:
    if o.steps is None:
        for _ in range(int(o.epochs)):
            for b in loader:
                yield b
    else:
        yield from _cycle(loader)


def n_micro_steps(o, forget_loader) -> int:
    return int(o.steps) if o.steps is not None else int(o.epochs) * len(forget_loader)


def augment_prompt(o, rng: random.Random, tokenizer_t5) -> SimpleNamespace:
    """EA's LoraDataset.__getitem__ on the instance prompt, with a dedicated RNG:
    word shuffle (p 0.9), synonym pick, keyword token indices of the shuffled prompt,
    synonym replacement (p 0.5)."""
    prompt = o.instance_prompt
    if rng.random() >= 0.1:
        words = prompt.split(" ")
        rng.shuffle(words)
        prompt = " ".join(words)
    synonym = rng.choice(list(o.synonyms)) if o.synonyms else o.key_word
    idx = []
    if o.key_word in o.instance_prompt:
        idx = L.keyword_indices(prompt, o.key_word, tokenizer_t5, o.max_sequence_length)
        if rng.random() >= 0.5:
            prompt = prompt.replace(o.key_word, synonym)
    return SimpleNamespace(prompt=prompt, synonym=synonym, remove_indices=idx)


# =========================================================================== training
def resolve_targets(model, o) -> Dict[str, nn.Module]:
    mods = resolve_target_modules(model, o.targets)
    want = len(o.target_blocks) * len(o.target_layers)
    if len(mods) != want:
        raise RuntimeError(f"targets {o.targets} matched {len(mods)} modules, expected {want}: {sorted(mods)}")
    return mods


def describe_trainable(model, trainable: List[nn.Parameter]) -> dict:
    names = sorted(n for n, p in model.named_parameters() if id(p) in {id(q) for q in trainable})
    return {"trainable_params": int(sum(p.numel() for p in trainable)), "trainable_tensors": len(trainable),
            "trainable_param_names_sha": param_names_sha(model, trainable), "trainable_param_names": names}


def prepare_training(o: SimpleNamespace, ctx) -> SimpleNamespace:
    """Seed -> preserver setup -> LoRA / trainable set -> optimizer -> RE-SEED -> iterators."""
    model = ctx.transformer
    recipe = METHODS[o.method]
    seed_everything(o.seed)
    modules = resolve_targets(model, o)
    setup_wall = 0.0
    if o.variant == "B":
        preserver = FluxBarrierLoss(**core_kwargs(o))
        fs, rs = ctx.forget_setup, ctx.retain_setup
        if o.setup_prompts == "matching":   # each set with its own conditioning (AUDIT class 3)
            fs, rs = WithPrompt(fs, o.instance_prompt), WithPrompt(rs, o.retain_prompt)
        setup_fl = _loader(fs, o.batch_size, False, o.seed)
        setup_rl = _loader(rs, o.batch_size, False, o.seed) if o.use_actual_bounds else None
        t0 = time.time()
        preserver.setup(model, setup_fl, setup_rl, list(o.targets), L.barrier_forward_fn(ctx), ctx.device)
        setup_wall = time.time() - t0
    else:
        preserver = None
    # trainable set: identical for R, B and none
    model.requires_grad_(False)
    loras = None
    if recipe["param"] == "lora":
        loras = inject_lora(modules, o.lora_rank, o.lora_alpha, seed=o.seed)
        params = [p for lo in loras.values() for p in (lo.lora_A, lo.lora_B)]
    else:
        params = [p for m in modules.values() for p in (m.weight, m.bias) if p is not None]
    for p in params:
        p.requires_grad_(True)
    trainable = ordered_trainable(model, params)
    if o.variant == "R":
        state_holder = SimpleNamespace(t_enc_ddpm=None, terms={})
        preserver = RetainLoss(make_retain_fn(o, ctx, state_holder), alpha=float(o.alpha))
        preserver.state = state_holder
    elif o.variant == "none":
        preserver = NoPreserver()
    if o.optimizer == "adamw":   # EA: AdamW(betas 0.9/0.999, wd 1e-5, eps 1e-8), constant LR
        optimizer = torch.optim.AdamW(trainable, lr=float(o.lr), betas=(0.9, 0.999),
                                      weight_decay=float(o.weight_decay), eps=1e-8)
    elif o.optimizer == "adam":  # intact_train: torch.optim.Adam(trainable, lr)
        optimizer = torch.optim.Adam(trainable, lr=float(o.lr))
    else:
        raise SystemExit(f"unknown optimizer {o.optimizer}")
    seed_everything(o.seed)  # RE-SEED: setup consumed RNG differently per variant
    # shuffled, seeded epochs for both sets (D22); repro keeps intact_train's unshuffled loaders (shuffle: false)
    forget_loader = _loader(ctx.forget_train, o.batch_size, bool(o.shuffle), o.seed)
    retain_loader = _loader(ctx.retain_train, o.batch_size, bool(o.shuffle), o.seed + 1)
    teacher = (lambda: lora_disabled(model)) if (loras and o.frozen_teacher) else None
    return SimpleNamespace(
        preserver=preserver, modules=modules, loras=loras, trainable=trainable, optimizer=optimizer,
        forget_iter=forget_stream(o, forget_loader), retain_iter=_cycle(retain_loader),
        n_micro=n_micro_steps(o, forget_loader), prompt_rng=random.Random(derived_seed(o.seed, -1, 104_729)),
        teacher=teacher, setup_wall=setup_wall)


def schedule(o, step: int) -> tuple:
    """(erase, preserve) for a micro-step. EA alternates (even = erasure 'upper', odd =
    preservation 'lower'; all erasure when lamb_fm + lamb_nce == 0 as upstream). The other
    methods add the preservation term on every step."""
    if METHODS[o.method]["schedule"] == "alternate":
        if float(o.lamb_fm) + float(o.lamb_nce) == 0.0:
            return True, False
        return step % 2 == 0, step % 2 == 1
    return True, True


def train_loop(o: SimpleNamespace, ctx, prep: SimpleNamespace, runlog: Optional[RunLogger] = None,
               trace: Optional[list] = None) -> dict:
    model = ctx.transformer
    obj = METHODS[o.method]["objective"]
    retain_data = METHODS[o.method]["retain_data"]
    model.train()
    accum = max(1, int(o.grad_accum))
    optimizer = prep.optimizer
    optimizer.zero_grad(set_to_none=True)
    t_enc_ddpm = None
    last: dict = {}
    n_opt = 0
    for step in range(prep.n_micro):
        t_step = time.time()
        fb = next(prep.forget_iter)
        rb = next(prep.retain_iter) if retain_data else None
        aug = augment_prompt(o, prep.prompt_rng, ctx.tokenizer_t5) if METHODS[o.method]["prompt_aug"] else \
            SimpleNamespace(prompt=o.instance_prompt, synonym=o.key_word, remove_indices=[])
        erase, preserve = schedule(o, step)
        terms: Dict[str, float] = {}
        loss = None
        if erase:
            if obj in ("ea", "esd"):
                out = L.ea_erase_loss(
                    ctx, aug.prompt, o.neg_prompt, fb["pixel_values"], aug.remove_indices,
                    lamb_esd=o.lamb_esd, lamb_attn=o.lamb_attn, negative_guidance=o.negative_guidance,
                    ddim_steps=o.ddim_steps, guidance_scale=o.guidance_scale, start_guidance=o.start_guidance,
                    teacher=prep.teacher)
                t_enc_ddpm = out["t_enc_ddpm"]
                terms.update(esd=out["esd"], attn=out["attn"])
            else:
                out = L.nsfw_forget_loss(ctx, fb["pixel_values"], o.instance_prompt, o.neg_prompt)
                terms.update(forget=out["forget"])
            loss = out["loss"]
            terms["erase_loss"] = float(out["loss"].detach())
        if preserve:
            pl = None
            if o.variant == "R":
                prep.preserver.state.t_enc_ddpm = t_enc_ddpm
                prep.preserver.state.terms = terms
                batch = SimpleNamespace(forget=fb, retain=rb, prompt=aug.prompt, synonym=aug.synonym,
                                        remove_indices=aug.remove_indices)
                with isolated_rng(derived_seed(o.seed, step)):
                    pl = prep.preserver.loss(model, batch)
            else:
                pl = prep.preserver.loss(model)
            if pl is not None:
                terms["preserve_loss"] = float(pl.detach())
                loss = pl if loss is None else loss + pl
        if loss is not None and loss.requires_grad:
            (loss / accum).backward()
        stepped = (step + 1) % accum == 0 or (step + 1) == prep.n_micro
        gnorm = None
        if stepped:
            grads = [p.grad for p in prep.trainable if p.grad is not None]
            gnorm = float(torch.norm(torch.stack([g.detach().norm() for g in grads]))) if grads else 0.0
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            model.zero_grad(set_to_none=True)  # grad_mode clean: nothing survives a step
            n_opt += 1
        total = float(loss.detach()) if loss is not None else 0.0
        last = {"total_loss": total, **terms}
        if trace is not None:
            trace.append({"step": step, "erase": erase, "preserve": preserve, "prompt": aug.prompt,
                          "pixels_sha": hashlib.sha256(fb["pixel_values"].numpy().tobytes()).hexdigest()[:12],
                          "retain_sha": (hashlib.sha256(rb["pixel_values"].numpy().tobytes()).hexdigest()[:12]
                                         if rb is not None else None),
                          "optimizer_stepped": stepped})
        if runlog is not None and ((step + 1) % max(1, int(o.log_freq)) == 0 or step + 1 == prep.n_micro):
            runlog.log_step_stats(step, time.time() - t_step, erase_step=erase, preserve_step=preserve,
                                  total_loss=total, lr=optimizer.param_groups[0]["lr"],
                                  grad_norm=gnorm, optimizer_stepped=stepped, **terms)
    return {"last_log": last, "optimizer_steps": n_opt}


def run_training(o: SimpleNamespace, ctx, runlog: Optional[RunLogger] = None, trace: Optional[list] = None) -> dict:
    from exp.results_io import now_iso
    started = now_iso()
    prep = prepare_training(o, ctx)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    res = train_loop(o, ctx, prep, runlog=runlog, trace=trace)
    wall = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
    desc = describe_trainable(ctx.transformer, prep.trainable)
    recipe = {k: getattr(o, k) for k in RECIPE_KEYS}
    preserver = {"variant": o.variant}
    if o.variant == "B":
        preserver["core_kw"] = core_kwargs(o)
    elif o.variant == "R":
        preserver.update(alpha=float(o.alpha), lamb_fm=o.lamb_fm, lamb_nce=o.lamb_nce)
    stats = {
        "steps": int(prep.n_micro), "optimizer_steps": int(res["optimizer_steps"]), "wall_s": float(wall),
        "s_per_step": float(wall / max(prep.n_micro, 1)), "peak_mem_gb": peak,
        **{k: v for k, v in desc.items() if k != "trainable_param_names"},
        "trainable_param_names": desc["trainable_param_names"],
        "target_modules": sorted(prep.modules), "parametrization": METHODS[o.method]["param"],
        "lora": ({"rank": int(o.lora_rank), "alpha": float(o.lora_alpha),
                  "scaling": float(o.lora_alpha) / int(o.lora_rank), "init": "gaussian"}
                 if prep.loras else None),
        "setup_wall_s": float(prep.setup_wall), "preserver": preserver, "recipe": recipe,
        "schedule": METHODS[o.method]["schedule"], "grad_mode": o.grad_mode, "mixed_precision": o.mixed_precision,
        "frozen_teacher": bool(prep.teacher is not None), "last_log": res["last_log"],
        "started_at": started, "finished_at": now_iso(), "method": o.method, "variant": o.variant,
        "seed": int(o.seed),
    }
    from barrier_plugin.weights_hash import train_record   # AUDIT class 9: the tensors the eval will load
    stats.update(train_record(merged_state_dict(prep.modules)))
    from settings.eval.base_model import flux_base_revision   # train == eval == base-ref snapshot
    stats["base_revision"] = flux_base_revision(o.pretrained, o.revision)
    ctx.prep = prep
    return stats


def save_trained(o: SimpleNamespace, ctx, stats: dict) -> dict:
    prep = ctx.prep
    manifest = {"base_model": o.pretrained, "revision": o.revision, "method": o.method, "variant": o.variant,
                "seed": int(o.seed), "parametrization": stats["parametrization"], "lora": stats["lora"],
                "target_modules": sorted(prep.modules), "config_hash": stats.get("config_hash")}
    lora = lora_state_dict(prep.loras) if prep.loras else None
    return ckpt_io.save_checkpoint(o.run_dir, merged_state_dict(prep.modules), manifest, lora=lora)


# =========================================================================== real FLUX context (cluster)
def _flux_dataset_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("_flux_nsfw_dataset", FLUX_DIR / "eval" / "dataset.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_flux_datasets(o: SimpleNamespace) -> SimpleNamespace:
    """Flux/eval/dataset.py NSFW / NOT_NSFW (resize 512 bicubic, center crop, [-1, 1]).
    Training uses all images; the BARRIER bounds use the first ``dataset_fraction`` of each set
    (``setup_forget_nsfw_data(max_samples_fraction=0.5)``, exactly as intact_train)."""
    if not o.nsfw_data or not o.not_nsfw_data:
        raise SystemExit("paths.nsfw_data / paths.not_nsfw_data (or BARRIER_FLUX_NSFW_DATA / "
                         "BARRIER_FLUX_NOT_NSFW_DATA) are required")
    D = _flux_dataset_module()
    tf = D.get_transform(D.INTERPOLATIONS["bicubic"], o.resolution)
    f = D.NSFW(data_path=o.nsfw_data, transform=tf)
    r = D.NOT_NSFW(data_path=o.not_nsfw_data, transform=tf)

    def head(ds):
        n = max(1, int(len(ds) * float(o.dataset_fraction)))
        return torch.utils.data.Subset(ds, list(range(n))) if float(o.dataset_fraction) < 1.0 else ds

    return SimpleNamespace(forget_train=f, retain_train=r, forget_setup=head(f), retain_setup=head(r))


def build_flux_context(o: SimpleNamespace) -> SimpleNamespace:
    """FLUX.1-dev components as Flux/intact_train.load_flux_components (fp32), on one GPU."""
    for p in (str(FLUX_DIR),):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        import setup_cache  # noqa: F401  (redirects HF caches to scratch, as intact_train)
    except Exception:  # pragma: no cover
        pass
    from diffusers import AutoencoderKL, FluxTransformer2DModel
    from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast
    from tools.prompt_process import encode_prompt
    from tools.scheduler_process import CustomFlowMatchEulerDiscreteScheduler

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name, rev = o.pretrained, o.revision
    tok1 = CLIPTokenizer.from_pretrained(name, subfolder="tokenizer", revision=rev)
    tok2 = T5TokenizerFast.from_pretrained(name, subfolder="tokenizer_2", revision=rev)
    # frozen fp32 encoders; embeddings are cached per prompt, so by default they live on the CPU
    # (fp32 T5-XXL is ~19 GB; keeps the 96 GB GH200 for the fp32 transformer + activations)
    ted = torch.device(o.text_encoder_device if torch.cuda.is_available() else "cpu")
    te1 = CLIPTextModel.from_pretrained(name, subfolder="text_encoder", revision=rev).to(ted, torch.float32)
    te2 = T5EncoderModel.from_pretrained(name, subfolder="text_encoder_2", revision=rev).to(ted, torch.float32)
    vae = AutoencoderKL.from_pretrained(name, subfolder="vae", revision=rev).to(device, torch.float32)
    tr = FluxTransformer2DModel.from_pretrained(name, subfolder="transformer", revision=rev).to(device, torch.float32)
    sched = CustomFlowMatchEulerDiscreteScheduler.from_pretrained(name, subfolder="scheduler")
    sched = copy.deepcopy(sched)  # noise_scheduler_copy, as both upstream trainers
    for m in (te1, te2, vae, tr):
        m.requires_grad_(False)
    if o.gradient_checkpointing:
        tr.enable_gradient_checkpointing()
    cache: Dict[Any, tuple] = {}

    def embed(prompt):
        key = (prompt,) if isinstance(prompt, str) else tuple(prompt)
        if key not in cache:
            with torch.no_grad():
                e, p, t = encode_prompt([te1, te2], [tok1, tok2], prompt, o.max_sequence_length)
            cache[key] = (e.to(device), p.to(device), t.to(device))
        return cache[key]

    def encode(pixels):
        with torch.no_grad():
            z = vae.encode(pixels.to(device=device, dtype=vae.dtype)).latent_dist.sample()
        return ((z - vae.config.shift_factor) * vae.config.scaling_factor).to(L.model_dtype(tr))

    data = build_flux_datasets(o)
    return SimpleNamespace(transformer=tr, scheduler=sched, embed=embed, encode=encode, tokenizer_t5=tok2,
                           device=device, resolution=int(o.resolution), max_seq_len=int(o.max_sequence_length),
                           latent_channels=tr.config.in_channels // 4, **vars(data))


# =========================================================================== stage
def _read_json(path) -> Optional[dict]:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def train_done(o: SimpleNamespace, chash: str) -> bool:
    tj = _read_json(Path(o.run_dir) / TRAIN_JSON)
    return bool(tj and tj.get("config_hash") == chash and ckpt_io.checkpoint_complete(o.run_dir))


def train_section(run_dir) -> Optional[dict]:
    """The ``train`` dict for results.json (schema v1 TRAIN_FIELDS + Flux extras); None if untrained."""
    tj = _read_json(Path(run_dir) / TRAIN_JSON)
    if not tj:
        return None
    keep = ("steps", "wall_s", "s_per_step", "peak_mem_gb", "trainable_params", "trainable_param_names_sha",
            "optimizer_steps", "trainable_tensors", "target_modules", "parametrization", "lora",
            "setup_wall_s", "preserver", "recipe", "schedule", "grad_mode", "mixed_precision",
            "frozen_teacher", "checkpoint", "config_hash")
    return {k: tj.get(k) for k in keep}


def stage_train(o: SimpleNamespace, chash: str, runlog: RunLogger, ctx=None) -> dict:
    if train_done(o, chash):
        if ckpt_io.ensure_eval_manifest(o.run_dir):
            log.info("train: wrote the eval checkpoint manifest (ckpt/manifest.json)")
        log.info("train: checkpoint + train.json with matching config hash exist; skipping")
        return _read_json(Path(o.run_dir) / TRAIN_JSON)
    ctx = ctx if ctx is not None else build_flux_context(o)
    stats = run_training(o, ctx, runlog=runlog)
    stats["config_hash"] = chash
    man = save_trained(o, ctx, stats)
    stats["checkpoint"] = {"dir": ckpt_io.CKPT_DIR, "format": man["format"], "files": man["files"]}
    from exp.results_io import atomic_write_text
    atomic_write_text(Path(o.run_dir) / TRAIN_JSON, json.dumps(stats, indent=2, sort_keys=True, default=str) + "\n")
    runlog.summary(**{f"train/{k}": v for k, v in stats.items() if isinstance(v, (int, float, str)) or v is None})
    return stats


def main(argv: Optional[List[str]] = None, ctx=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    o = resolve_options(argv if argv is not None else sys.argv[1:])
    o.run_dir = o.run_dir or os.environ.get("BARRIER_RUN_DIR")
    if not o.run_dir:
        raise SystemExit("--run_dir is required")
    os.makedirs(o.run_dir, exist_ok=True)
    chash = run_config_hash(o)
    runlog = RunLogger(o.run_dir, {"options": training_options(o), "config_hash": chash},
                       name=job_identity(o)["job_id"], group="flux")
    stage_train(o, chash, runlog, ctx=ctx)
    runlog.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
