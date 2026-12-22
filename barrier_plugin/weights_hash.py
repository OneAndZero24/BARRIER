"""Content hash of the trained (target-module) tensors, for "eval ran on the unlearned weights" checks.

Train end records ``train.final_ckpt_sha256`` over the tensors it writes; the eval records
``eval.model_weights_sha256`` over the same tensors *read back from the evaluated model after loading*;
the merge refuses to write results.json when the two disagree (AUDIT.md class 9).

The hash is independent of key names and order: sha256 over the sorted list of per-tensor digests
(dtype | shape | bytes). Train code uses CompVis / DataParallel names, the eval loaders diffusers / plain
names; renaming does not change the multiset of tensors. It cannot see two same-shaped tensors swapped
between modules (the loaders check key sets for that).

Bytes are taken after casting to a canonical dtype. The eval may run in bf16 (Flux), so train records
the hash for every dtype an eval may use (``hashes_by_dtype``) and the merge compares the one of the
evaluated model's dtype.
"""
from __future__ import annotations

import hashlib
from typing import Dict, Iterable, Mapping, Optional

import torch

EVAL_DTYPES = ("float32", "bfloat16", "float16")


def _dtype(name) -> torch.dtype:
    return name if isinstance(name, torch.dtype) else getattr(torch, str(name))


def dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).replace("torch.", "")


def tensor_digest(t: torch.Tensor, dtype="float32") -> str:
    x = t.detach().to("cpu", _dtype(dtype)).contiguous()
    h = hashlib.sha256()
    h.update(f"{dtype_name(x.dtype)}|{tuple(x.shape)}|".encode())
    h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes() if x.numel() else b"")
    return h.hexdigest()


def weights_sha256(tensors: Mapping[str, torch.Tensor] | Iterable[torch.Tensor], dtype="float32") -> str:
    """Name- and order-independent sha256 of a set of tensors in ``dtype``."""
    vals = list(tensors.values()) if isinstance(tensors, Mapping) else list(tensors)
    if not vals:
        raise ValueError("weights_sha256: no tensors")
    digests = sorted(tensor_digest(v, dtype) for v in vals)
    return hashlib.sha256("\n".join(digests).encode()).hexdigest()


def hashes_by_dtype(tensors: Mapping[str, torch.Tensor], dtypes=EVAL_DTYPES) -> Dict[str, str]:
    return {d: weights_sha256(tensors, d) for d in dtypes}


def train_record(tensors: Mapping[str, torch.Tensor]) -> dict:
    """Fields for train.json: ``final_ckpt_sha256`` (float32) + ``final_ckpt_sha256_by_dtype``."""
    by = hashes_by_dtype(tensors)
    return {"final_ckpt_sha256": by["float32"], "final_ckpt_sha256_by_dtype": by,
            "final_ckpt_n_tensors": len(tensors)}


def loaded_tensors(component: torch.nn.Module, keys: Iterable[str]) -> Dict[str, torch.Tensor]:
    """The tensors ``keys`` as they are now inside ``component`` (after a checkpoint load)."""
    own = component.state_dict()
    missing = [k for k in keys if k not in own]
    if missing:
        raise KeyError(f"{len(missing)} keys not in the evaluated model, e.g. {missing[:3]}")
    return {k: own[k] for k in keys}


def eval_record(tensors: Mapping[str, torch.Tensor]) -> dict:
    dt = dtype_name(next(iter(tensors.values())).dtype)
    return {"model_weights_sha256": weights_sha256(tensors, dt), "model_weights_dtype": dt,
            "model_weights_n_tensors": len(tensors)}


def module_tensors(state_dict: Mapping[str, torch.Tensor], module_names: Iterable[str]) -> Dict[str, torch.Tensor]:
    """Entries of ``state_dict`` that belong to ``module_names`` (a leading ``module.`` of
    DataParallel is ignored on both sides)."""
    def strip(n: str) -> str:
        return n[len("module."):] if n.startswith("module.") else n
    mods = {strip(m) for m in module_names}
    out = {k: v for k, v in state_dict.items() if strip(k).rsplit(".", 1)[0] in mods}
    if not out:
        raise KeyError(f"no tensors of modules {sorted(mods)[:3]}... in the state dict")
    return out


class WeightsMismatch(RuntimeError):
    pass


def check_match(train: Optional[dict], ev: Optional[dict], *, base_expected: Optional[str] = None) -> None:
    """Raise WeightsMismatch unless the evaluated weights are the trained ones (or the base model's)."""
    if not ev or not ev.get("model_weights_sha256"):
        raise WeightsMismatch("eval did not record model_weights_sha256 (weights loaded by the eval are unknown)")
    if base_expected is not None:
        if ev["model_weights_sha256"] != base_expected:
            raise WeightsMismatch(f"base-ref eval weights {ev['model_weights_sha256'][:12]} != base model "
                                  f"{base_expected[:12]}")
        return
    if not train or not train.get("final_ckpt_sha256"):
        raise WeightsMismatch("train.json has no final_ckpt_sha256 (cannot prove which weights were evaluated)")
    want = (train.get("final_ckpt_sha256_by_dtype") or {}).get(ev.get("model_weights_dtype", "float32"),
                                                                train["final_ckpt_sha256"])
    if ev["model_weights_sha256"] != want:
        raise WeightsMismatch(f"evaluated weights {ev['model_weights_sha256'][:12]} ({ev.get('model_weights_dtype')}) "
                              f"!= trained checkpoint {want[:12]}: the eval did not run on this run's checkpoint")
