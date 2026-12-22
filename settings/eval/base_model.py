"""Identity of the base model the evals / attacks / base references run on (AUDIT class 9, base-model part).

SD trains on the CompVis ``sd-v1-4-full-ema.ckpt`` (its live ``model.diffusion_model.*`` = NON-EMA weights;
the EMA copy lives under ``model_ema.*``). The HF ``CompVis/stable-diffusion-v1-4`` UNet is the EMA copy, so
loading the trained attn2 tensors over the HF UNet evaluates a model whose 99.x% non-target weights were never
trained. Every SD eval / attack / base-ref therefore builds its UNet, VAE and text encoder by converting the
SAME CompVis checkpoint (``BARRIER_SD_CKPT``) with diffusers' converter, ``extract_ema=False``; the converted
pipeline is cached once per checkpoint sha256 under ``<cache>/sd_base/<sha16>/`` with a manifest, and a cache
whose manifest lacks the sha or names another one is rebuilt (never reused).

Flux: the identity is the FLUX.1-dev HF snapshot commit (``BARRIER_FLUX_REVISION`` or resolved from the HF
cache); train, eval and base-ref must agree.

``base_id`` (sha256 of the SD checkpoint file / Flux commit) enters the image fingerprint, so generated images
and base-ref images from another base never match (paired metrics refuse them) and merges compare it with the
trained run's ``train.json``.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
SD_INFERENCE_CONFIG = REPO_ROOT / "SD" / "configs" / "stable-diffusion" / "v1-inference.yaml"
BASE_MANIFEST = "BARRIER_BASE.json"
_SHA_MEMO: dict = {}


def _sha_cache_dir() -> Path:
    base = os.environ.get("BARRIER_EVAL_CACHE") or (
        Path(os.environ["SCRATCH"]) / ".cache" / "barrier" if os.environ.get("SCRATCH") else Path.home() / ".cache" / "barrier")
    return Path(base) / "sha256"


def file_sha256(path) -> str:
    """sha256 of a (large) file, memoised on (realpath, size, mtime) in memory and in a small sidecar cache."""
    p = Path(path).resolve()
    st = p.stat()
    key = f"{p}|{st.st_size}|{int(st.st_mtime_ns)}"
    if key in _SHA_MEMO:
        return _SHA_MEMO[key]
    side = _sha_cache_dir() / (hashlib.sha256(key.encode()).hexdigest()[:24] + ".json")
    try:
        d = json.loads(side.read_text())
        if d.get("key") == key:
            _SHA_MEMO[key] = d["sha256"]
            return d["sha256"]
    except (OSError, ValueError):
        pass
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    sha = h.hexdigest()
    _SHA_MEMO[key] = sha
    try:
        side.parent.mkdir(parents=True, exist_ok=True)
        side.write_text(json.dumps({"key": key, "sha256": sha}))
    except OSError:
        pass
    return sha


# --------------------------------------------------------------------------- SD
def sd_base_ckpt(cfg: Optional[dict] = None) -> Optional[str]:
    return (cfg or {}).get("base_ckpt") or os.environ.get("BARRIER_SD_CKPT") or None


def sd_base_id(cfg: Optional[dict] = None) -> Optional[str]:
    ck = sd_base_ckpt(cfg)
    return file_sha256(ck) if ck and os.path.exists(ck) else None


def compvis_state_dict(ckpt) -> dict:
    import torch
    sd = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    return sd.get("state_dict", sd) if isinstance(sd, dict) else sd


def convert_compvis_unet(state_dict: dict, sd_config, image_size: Optional[int] = None):
    """diffusers UNet2DConditionModel with the NON-EMA ``model.diffusion_model.*`` weights of a CompVis
    state dict (= the weights settings/sd/train.py trains from), strict load."""
    import yaml
    from diffusers import UNet2DConditionModel
    from diffusers.pipelines.stable_diffusion.convert_from_ckpt import (convert_ldm_unet_checkpoint,
                                                                        create_unet_diffusers_config)
    original = yaml.safe_load(Path(sd_config).read_text())
    if image_size is None:
        image_size = int(original["model"]["params"]["unet_config"]["params"]["image_size"]) * 8
    ucfg = create_unet_diffusers_config(original, image_size=image_size)
    conv = convert_ldm_unet_checkpoint(dict(state_dict), ucfg, extract_ema=False)
    unet = UNet2DConditionModel(**ucfg)
    unet.load_state_dict(conv, strict=True)
    return unet


def build_sd_base_dir(ckpt, cache_root, sd_config=SD_INFERENCE_CONFIG, builder=None) -> Path:
    """Converted diffusers pipeline of the CompVis checkpoint, cached per sha; stale / foreign caches rebuilt.

    ``builder(ckpt, sd_config, out_dir)`` writes the pipeline (default: diffusers'
    ``download_from_original_stable_diffusion_ckpt(..., extract_ema=False)`` + ``save_pretrained``)."""
    sha = file_sha256(ckpt)
    out = Path(cache_root) / "sd_base" / sha[:16]
    man = None
    try:
        man = json.loads((out / BASE_MANIFEST).read_text())
    except (OSError, ValueError):
        pass
    if man and man.get("base_ckpt_sha256") == sha:
        return out
    if out.exists():                       # no manifest / other sha: stale, rebuild from scratch
        shutil.rmtree(out)
    tmp = out.with_name(out.name + f".tmp{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    (builder or _default_builder)(str(ckpt), str(sd_config), tmp)
    (tmp / BASE_MANIFEST).write_text(json.dumps({"base_ckpt_sha256": sha, "source": str(Path(ckpt).resolve()),
                                                 "sd_config": str(sd_config), "extract_ema": False}, indent=2))
    os.replace(tmp, out)
    return out


def _default_builder(ckpt: str, sd_config: str, out: Path) -> None:
    from diffusers.pipelines.stable_diffusion.convert_from_ckpt import download_from_original_stable_diffusion_ckpt
    pipe = download_from_original_stable_diffusion_ckpt(ckpt, original_config_file=sd_config, extract_ema=False,
                                                        load_safety_checker=False, from_safetensors=False)
    pipe.save_pretrained(str(out))


def sd_eval_base(cfg: dict, cache_root=None) -> Path:
    """The diffusers dir every SD eval / attack / base-ref loads (converted BARRIER_SD_CKPT)."""
    ck = sd_base_ckpt(cfg)
    if not ck or not os.path.exists(ck):
        raise SystemExit("SD eval needs the training base checkpoint (BARRIER_SD_CKPT = sd-v1-4-full-ema.ckpt): "
                         "the HF CompVis/stable-diffusion-v1-4 UNet is the EMA copy, not the weights trained from")
    # never default into $HOME (10 GB quota on the clusters): $SCRATCH first
    root = (cache_root or os.environ.get("BARRIER_EVAL_CACHE")
            or (Path(os.environ["SCRATCH"]) / ".cache" / "barrier" if os.environ.get("SCRATCH")
                else Path.home() / ".cache" / "barrier"))
    return build_sd_base_dir(ck, root, cfg.get("base_sd_config") or SD_INFERENCE_CONFIG)


# --------------------------------------------------------------------------- Flux
_COMMIT_RE = re.compile(r"/snapshots/([0-9a-f]{40})(/|$)")


def flux_base_revision(base: str, revision: Optional[str] = None) -> Optional[str]:
    """HF snapshot commit of the FLUX.1-dev weights used (env BARRIER_FLUX_REVISION > a pinned 40-hex
    ``revision`` > snapshot dir of a local path > the HF cache entry of ``base``)."""
    if os.environ.get("BARRIER_FLUX_REVISION"):
        return os.environ["BARRIER_FLUX_REVISION"]
    if revision and re.fullmatch(r"[0-9a-f]{40}", str(revision)):
        return str(revision)
    if base and os.path.isdir(base):
        m = _COMMIT_RE.search(str(Path(base).resolve()))
        return m.group(1) if m else None
    try:
        from huggingface_hub import try_to_load_from_cache
        p = try_to_load_from_cache(base, "model_index.json", revision=revision)
        if isinstance(p, str):
            m = _COMMIT_RE.search(p)
            return m.group(1) if m else None
    except Exception:
        pass
    return None


def base_id(setting: str, cfg: dict) -> Optional[str]:
    if setting == "sd":
        return sd_base_id(cfg)
    return flux_base_revision(cfg.get("base_model_path") or cfg.get("base_model"), cfg.get("revision"))


TRAIN_BASE_KEY = {"sd": "base_ckpt_sha256", "flux": "base_revision"}
