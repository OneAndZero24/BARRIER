"""LoRA on exactly BARRIER's Flux target modules, visible to the BARRIER core.

EraseAnything trains PEFT LoRA (rank 8, lora_alpha 8, ``init_lora_weights="gaussian"``)
with y = W0 x + b + (alpha / r) * B A x. Here the same update is expressed as a
``torch.nn.utils.parametrize`` parametrization of ``module.weight``:

    module.weight  ==  W0 + (alpha / r) * B @ A          (W0 frozen, A, B trained)

so every consumer that reads ``module.weight`` -- the Linear forward, the BARRIER
core's ``compute_protection_loss`` (delta_W = module.weight - snapshot) and the
checkpoint merge -- sees the effective weight. Mathematically identical to PEFT's
forward (W0 x + s B(A x)); only the summation order differs (fp32 rounding).

Init follows PEFT's "gaussian" mode: A ~ N(0, 1/r), B = 0, drawn from a dedicated
``torch.Generator`` so injecting LoRA never touches the global RNG stream.
"""
from __future__ import annotations

import contextlib
from typing import Dict, Iterator, List

import torch
import torch.nn as nn
from torch.nn.utils import parametrize


class LoRADelta(nn.Module):
    """Parametrization W -> W + scaling * B @ A (identity while disabled)."""

    def __init__(self, d_out: int, d_in: int, rank: int, alpha: float, *, generator: torch.Generator,
                 dtype=torch.float32, device=None):
        super().__init__()
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        a = torch.empty(self.rank, d_in, dtype=torch.float32)
        a.normal_(mean=0.0, std=1.0 / self.rank, generator=generator)
        self.lora_A = nn.Parameter(a.to(device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(d_out, self.rank, device=device, dtype=dtype))
        self.enabled = True

    def delta(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scaling

    def forward(self, W: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return W
        return W + self.delta()


def inject_lora(modules: Dict[str, nn.Module], rank: int, alpha: float, seed: int) -> Dict[str, LoRADelta]:
    """Register a LoRADelta on ``weight`` of every module (Linear only), in sorted-name order.

    The frozen base weight moves to ``module.parametrizations.weight.original``
    (same Parameter object) and gets requires_grad=False; biases are not adapted.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    out: Dict[str, LoRADelta] = {}
    for name in sorted(modules):
        mod = modules[name]
        if not isinstance(mod, nn.Linear):
            raise TypeError(f"LoRA supports nn.Linear only, {name} is {type(mod).__name__}")
        if parametrize.is_parametrized(mod, "weight"):
            raise RuntimeError(f"{name} already parametrized")
        w = mod.weight
        lora = LoRADelta(w.shape[0], w.shape[1], rank, alpha, generator=gen, dtype=w.dtype, device=w.device)
        parametrize.register_parametrization(mod, "weight", lora)
        mod.parametrizations.weight.original.requires_grad_(False)
        out[name] = lora
    return out


def lora_modules(model: nn.Module) -> List[LoRADelta]:
    return [m for m in model.modules() if isinstance(m, LoRADelta)]


@contextlib.contextmanager
def lora_disabled(model: nn.Module) -> Iterator[None]:
    """Frozen-teacher context: every LoRADelta returns W0 (the pre-trained weight)."""
    mods = lora_modules(model)
    prev = [m.enabled for m in mods]
    try:
        for m in mods:
            m.enabled = False
        yield
    finally:
        for m, p in zip(mods, prev):
            m.enabled = p


def lora_parameters(loras: Dict[str, LoRADelta]) -> List[nn.Parameter]:
    out = []
    for name in sorted(loras):
        out.extend([loras[name].lora_A, loras[name].lora_B])
    return out


@torch.no_grad()
def effective_weight(module: nn.Module) -> torch.Tensor:
    """W the module currently applies (W0 + s B A under LoRA, else the plain weight)."""
    return module.weight.detach().clone()


@torch.no_grad()
def merged_state_dict(modules: Dict[str, nn.Module]) -> Dict[str, torch.Tensor]:
    """{"<module>.weight": effective W, "<module>.bias": b} in diffusers transformer key names.

    Loading these keys into a fresh FLUX.1-dev transformer (``load_state_dict(sd,
    strict=False)``) reproduces the trained model exactly for both LoRA and
    full-weight methods.
    """
    sd = {}
    for name in sorted(modules):
        mod = modules[name]
        sd[f"{name}.weight"] = mod.weight.detach().to("cpu", torch.float32).contiguous().clone()
        if getattr(mod, "bias", None) is not None:
            sd[f"{name}.bias"] = mod.bias.detach().to("cpu", torch.float32).contiguous().clone()
    return sd


@torch.no_grad()
def lora_state_dict(loras: Dict[str, LoRADelta]) -> Dict[str, torch.Tensor]:
    sd = {}
    for name in sorted(loras):
        sd[f"{name}.lora_A.weight"] = loras[name].lora_A.detach().to("cpu", torch.float32).contiguous().clone()
        sd[f"{name}.lora_B.weight"] = loras[name].lora_B.detach().to("cpu", torch.float32).contiguous().clone()
    return sd
