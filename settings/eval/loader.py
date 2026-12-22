"""Loader contract between the training adapters and the shared T2I eval.

    load_pipeline(source, setting, cfg=None, device=None) -> Generator

``source`` is ``"base"`` (the unmodified base model) or a training run dir. A ``Generator`` has

    fingerprint: dict                     # everything that defines the images except the prompt/seed
    generate(prompts: list[str], seeds: list[int]) -> list[PIL.Image.Image]

and must be deterministic per (prompt, seed): the image of one prompt may not depend on which other
prompts share its batch (per-sample CPU generators, no global RNG). Per setting, ``settings/<setting>/eval.py``
implements ``load_pipeline``; tests register stand-ins with ``register_loader``.

Checkpoint contract (one format for every trainer; writer/readers in settings/common/ckpt.py):

    <run_dir>/ckpt/manifest.json         {"format": "barrier-modules-v1", "setting": "sd" | "flux",
                                          "component": "unet" | "transformer", "file": "trained_modules.safetensors",
                                          "base_model": "<HF id>", "dtype": "float32", "keys": [...], ...}
    <run_dir>/ckpt/trained_modules.safetensors   state-dict entries of the trained modules only, keys in the
                                          diffusers naming of ``component`` (e.g. "down_blocks.1.attentions.0.
                                          transformer_blocks.0.attn2.to_k.weight")

No fallbacks: a run dir without the manifest is an error naming the contract.
"""
from __future__ import annotations

import importlib
import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional, Protocol, Tuple, runtime_checkable

from settings.common.ckpt import (DEFAULT_COMPONENT, MANIFEST_FORMAT, apply_trained_modules,  # noqa: F401
                                  file_sha256, find_checkpoint, load_into, load_state_dict_file, read_modules)

log = logging.getLogger(__name__)

_LOADERS: Dict[str, Callable] = {}


@runtime_checkable
class Generator(Protocol):
    fingerprint: dict

    def generate(self, prompts: List[str], seeds: List[int]) -> list: ...


def register_loader(setting: str, fn: Callable) -> None:
    _LOADERS[setting] = fn


def load_pipeline(source: str | Path, setting: str, cfg: Optional[dict] = None, device=None) -> Generator:
    if setting not in _LOADERS:
        mod = importlib.import_module(f"settings.{setting}.eval")
        _LOADERS.setdefault(setting, mod.load_pipeline)
    return _LOADERS[setting](source, cfg or {}, device)


# --------------------------------------------------------------------------- checkpoint helpers


def load_trained_into(component, source, setting: str) -> str:
    """Apply the trained modules of run dir ``source`` (no-op for "base") over ``component``; returns the
    weights id that enters the image fingerprint. This is what settings/<setting>/eval.py calls."""
    state_file, _man, wid = weights_fingerprint(source, setting)
    if state_file is not None:
        load_into(component, source, setting)
    return wid


def weights_fingerprint(source: str | Path, setting: str) -> Tuple[Optional[Path], dict, str]:
    """(state file or None, manifest, weights id) for ``source`` ("base" -> id "base")."""
    if str(source) == "base":
        return None, {}, "base"
    path, man = find_checkpoint(source, setting)
    return path, man, f"sha256:{file_sha256(path)[:16]}"
