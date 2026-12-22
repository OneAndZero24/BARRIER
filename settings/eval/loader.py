"""Loader contract between the training adapters and the shared T2I eval.

    load_pipeline(source, setting, cfg=None, device=None) -> Generator

``source`` is ``"base"`` (the unmodified base model) or a training run dir. A ``Generator`` has

    fingerprint: dict                     # everything that defines the images except the prompt/seed
    generate(prompts: list[str], seeds: list[int]) -> list[PIL.Image.Image]

and must be deterministic per (prompt, seed): the image of one prompt may not depend on which other
prompts share its batch (per-sample CPU generators, no global RNG). Per setting, ``settings/<setting>/eval.py``
implements ``load_pipeline``; tests register stand-ins with ``register_loader``.

Checkpoint format written by training (see settings/eval/README.md, "Loader contract"):

    <run_dir>/ckpt/manifest.json         {"format": "barrier-modules-v1", "setting": "sd" | "flux",
                                          "component": "unet" | "transformer", "file": "trained_modules.safetensors",
                                          "base_model": "<HF id>", "dtype": "float32", ...}
    <run_dir>/ckpt/trained_modules.safetensors   state-dict entries of the trained modules only, keys in the
                                          diffusers naming of ``component`` (e.g. "down_blocks.1.attentions.0.
                                          transformer_blocks.0.attn2.to_k.weight")

Fallbacks accepted without a manifest: ``ckpt/trained_modules.{safetensors,pt}``; a full component
state dict is also accepted (the old ``diffusers-*.pt`` / ``*.safetensors`` files).
"""
from __future__ import annotations

import hashlib
import importlib
import json
import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional, Protocol, Tuple, runtime_checkable

log = logging.getLogger(__name__)

MANIFEST_FORMAT = "barrier-modules-v1"
DEFAULT_COMPONENT = {"sd": "unet", "flux": "transformer"}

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
def find_checkpoint(run_dir: str | Path, setting: str) -> Tuple[Path, dict]:
    """(state-dict file, manifest) of a training run. Raises FileNotFoundError with the contract."""
    ck = Path(run_dir) / "ckpt"
    man_p = ck / "manifest.json"
    if man_p.exists():
        man = json.loads(man_p.read_text())
        if man.get("format") != MANIFEST_FORMAT:
            raise ValueError(f"{man_p}: format {man.get('format')!r} != {MANIFEST_FORMAT!r}")
        if man.get("setting", setting) != setting:
            raise ValueError(f"{man_p}: setting {man.get('setting')!r} != {setting!r}")
        man.setdefault("component", DEFAULT_COMPONENT[setting])
        return ck / man.get("file", "trained_modules.safetensors"), man
    for name in ("trained_modules.safetensors", "trained_modules.pt"):
        if (ck / name).exists():
            return ck / name, {"format": "implicit", "component": DEFAULT_COMPONENT[setting], "file": name}
    raise FileNotFoundError(
        f"no checkpoint in {ck}: expected ckpt/manifest.json ({MANIFEST_FORMAT}) + the state-dict file it names, "
        "or ckpt/trained_modules.safetensors (settings/eval/README.md, 'Loader contract')")


def load_state_dict_file(path: Path) -> dict:
    if str(path).endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(str(path))
    import torch
    sd = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]
    return sd


def apply_trained_modules(component, state: dict) -> dict:
    """Load a (partial) state dict over ``component``. Every key must exist and match in shape; keys not
    in ``state`` keep the base weights. Returns {"n_keys", "n_params", "keys_sha"}."""
    own = component.state_dict()
    unknown = [k for k in state if k not in own]
    if unknown:
        raise KeyError(f"{len(unknown)} checkpoint keys not in the component, e.g. {unknown[:3]}")
    bad = [k for k, v in state.items() if tuple(v.shape) != tuple(own[k].shape)]
    if bad:
        raise ValueError(f"shape mismatch for {bad[:3]}")
    component.load_state_dict(state, strict=False)
    keys = sorted(state)
    return {"n_keys": len(keys), "n_params": int(sum(state[k].numel() for k in keys)),
            "keys_sha": hashlib.sha256("\n".join(keys).encode()).hexdigest()[:16]}


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def weights_fingerprint(source: str | Path, setting: str) -> Tuple[Optional[Path], dict, str]:
    """(state file or None, manifest, weights id) for ``source`` ("base" -> id "base")."""
    if str(source) == "base":
        return None, {}, "base"
    path, man = find_checkpoint(source, setting)
    return path, man, f"sha256:{file_sha256(path)[:16]}"
