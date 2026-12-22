"""Checkpoint files of settings/flux/train.py.

<run_dir>/ckpt/
    manifest.json + trained_modules.safetensors   THE eval contract (settings/common/ckpt.py,
                                 barrier-modules-v1), read by settings/eval and settings/attacks:
                                 fp32 effective weights of the trained modules over FLUX.1-dev,
                                 diffusers transformer key names, e.g.
                                 "transformer_blocks.15.ff.net.0.proj.weight" / ".bias".
                                 LoRA methods: weight = W0 + (alpha/r) B A (merged), bias = base bias.
    lora.safetensors             LoRA methods only: "<module>.lora_A.weight" [r, d_in],
                                 "<module>.lora_B.weight" [d_out, r] (PEFT layout; scale alpha/r
                                 in checkpoint.json). Informational: the merged file is authoritative.
    checkpoint.json              Flux provenance (kept for backward compatibility): format, base model +
                                 revision, method, variant, seed, parametrization, lora {rank, alpha,
                                 scaling}, keys, sha256 per file.

Loading = base FLUX.1-dev transformer + ``settings.common.ckpt.load_into(transformer, run_dir, "flux")``
(``load_trained_modules`` below is the same with the Flux manifest's sha check).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Optional

import torch

from settings.common import ckpt as common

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
    common.write_modules(run_dir, "flux", merged, base_model=manifest.get("base_model") or None,
                         writer="settings.flux.train", extra=_eval_extra(manifest))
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


def _eval_extra(manifest: dict) -> dict:
    return {k: manifest.get(k) for k in ("revision", "method", "variant", "seed", "parametrization", "lora",
                                         "target_modules", "config_hash")} | {"native_manifest": MANIFEST}


def ensure_eval_manifest(run_dir) -> bool:
    """Runs from before the eval contract: write ckpt/manifest.json for the existing merged file (not rewritten,
    so its sha, the eval weights id, is unchanged). Returns True if it wrote the manifest."""
    if common.checkpoint_complete(run_dir, "flux") or not checkpoint_complete(run_dir):
        return False
    man = read_manifest(run_dir)
    common.write_manifest(run_dir, "flux", base_model=man.get("base_model") or None, writer="settings.flux.train",
                          extra=_eval_extra(man))
    return True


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
