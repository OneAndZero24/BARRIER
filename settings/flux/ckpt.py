"""Checkpoint format of settings/flux/train.py (read by the Flux eval stage).

<run_dir>/ckpt/
    trained_modules.safetensors  fp32 effective weights of the trained modules over FLUX.1-dev,
                                 diffusers transformer key names, e.g.
                                 "transformer_blocks.15.ff.net.0.proj.weight" / ".bias".
                                 LoRA methods: weight = W0 + (alpha/r) B A (merged), bias = base bias.
    lora.safetensors             LoRA methods only: "<module>.lora_A.weight" [r, d_in],
                                 "<module>.lora_B.weight" [d_out, r] (PEFT layout; scale alpha/r
                                 in checkpoint.json). Informational: the merged file is authoritative.
    checkpoint.json              manifest: format, base model + revision, method, variant, seed,
                                 parametrization, lora {rank, alpha, scaling}, keys, sha256 per file.

Loading = base FLUX.1-dev transformer + ``load_trained_modules(transformer, run_dir)``
(``load_state_dict(strict=False)`` restricted to the listed keys; any missing or unexpected
key raises).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Optional

import torch

FORMAT = "barrier-flux-trained-modules/v1"
CKPT_DIR = "ckpt"
MERGED = "trained_modules.safetensors"
LORA = "lora.safetensors"
MANIFEST = "checkpoint.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _save_tensors(sd: Dict[str, torch.Tensor], path: Path, metadata: Optional[dict] = None) -> None:
    from safetensors.torch import save_file
    tmp = path.with_name(f".{path.name}.tmp")
    save_file({k: v.contiguous() for k, v in sd.items()}, str(tmp),
              metadata={k: str(v) for k, v in (metadata or {}).items()})
    os.replace(tmp, path)


def save_checkpoint(run_dir, merged: Dict[str, torch.Tensor], manifest: dict,
                    lora: Optional[Dict[str, torch.Tensor]] = None) -> dict:
    d = Path(run_dir) / CKPT_DIR
    d.mkdir(parents=True, exist_ok=True)
    meta = {"format": FORMAT, "base_model": manifest.get("base_model", "")}
    _save_tensors(merged, d / MERGED, meta)
    files = {MERGED: _sha256(d / MERGED)}
    if lora:
        _save_tensors(lora, d / LORA, meta)
        files[LORA] = _sha256(d / LORA)
    man = dict(manifest)
    man.update({"format": FORMAT, "keys": sorted(merged), "files": files, "dtype": "float32"})
    tmp = d / f".{MANIFEST}.tmp"
    tmp.write_text(json.dumps(man, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(tmp, d / MANIFEST)
    return man


def read_manifest(run_dir) -> Optional[dict]:
    p = Path(run_dir) / CKPT_DIR / MANIFEST
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def checkpoint_complete(run_dir) -> bool:
    man = read_manifest(run_dir)
    if not man or man.get("format") != FORMAT:
        return False
    return all((Path(run_dir) / CKPT_DIR / f).exists() for f in man.get("files", {}))


def load_trained_modules(transformer: torch.nn.Module, run_dir, verify_sha: bool = False) -> dict:
    """Overwrite the trained modules of a base FLUX.1-dev transformer in place; returns the manifest."""
    from safetensors.torch import load_file
    man = read_manifest(run_dir)
    if not man or man.get("format") != FORMAT:
        raise FileNotFoundError(f"no {FORMAT} checkpoint in {run_dir}")
    path = Path(run_dir) / CKPT_DIR / MERGED
    if verify_sha and _sha256(path) != man["files"][MERGED]:
        raise RuntimeError(f"sha256 mismatch for {path}")
    sd = load_file(str(path))
    own = dict(transformer.state_dict(keep_vars=True))
    missing = [k for k in sd if k not in own]
    if missing:
        raise KeyError(f"checkpoint keys not in the transformer: {missing[:4]}")
    with torch.no_grad():
        for k, v in sd.items():
            own[k].copy_(v.to(device=own[k].device, dtype=own[k].dtype))
    return man
