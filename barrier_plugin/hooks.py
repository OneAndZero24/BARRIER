"""Target-layer resolution and retain-key statistics for the preservers.

Everything here is read-only with respect to the BARRIER core: layer matching
is delegated to ``UnlearnIntervalProtection._find_target_layers`` so that R, P
and B train exactly the same modules as the core protects.
"""
from __future__ import annotations

import hashlib
from typing import Callable, Dict, List

import torch
import torch.nn as nn

from InTAct.intact import UnlearnIntervalProtection


def resolve_target_modules(model: nn.Module, targets: List[str]) -> Dict[str, nn.Module]:
    """Return {name: module} using the core's own matcher (substring / type name).

    A throwaway protection object is used only for its ``_find_target_layers``;
    nothing is set up and no state is kept.
    """
    probe = UnlearnIntervalProtection(targets=list(targets))
    names = probe._find_target_layers(model)
    if not names:
        raise RuntimeError(f"no modules match targets {targets}")
    return {n: probe.target_layers[n] for n in names}


def module_params(modules: Dict[str, nn.Module]) -> List[nn.Parameter]:
    out = []
    for m in modules.values():
        for attr in ("weight", "bias"):
            p = getattr(m, attr, None)
            if p is not None:
                out.append(p)
    return out


def ordered_trainable(model: nn.Module, params: List[nn.Parameter]) -> List[nn.Parameter]:
    """Params in ``model.parameters()`` order (deterministic optimizer state)."""
    wanted = {id(p) for p in params}
    return [p for p in model.parameters() if id(p) in wanted]


def param_names_sha(model: nn.Module, params: List[nn.Parameter]) -> str:
    wanted = {id(p) for p in params}
    names = sorted(n for n, p in model.named_parameters() if id(p) in wanted)
    return hashlib.sha256("\n".join(names).encode()).hexdigest()[:16]


def weight_2d(module: nn.Module) -> torch.Tensor:
    """Weight as [d_out, d_in]. 1x1 convs: each spatial position is one key."""
    w = module.weight
    if isinstance(module, nn.Conv2d):
        if w.shape[2:] != (1, 1):
            raise ValueError(f"PointwiseKeyLoss supports only 1x1 convs, got {tuple(w.shape)}")
        return w.reshape(w.shape[0], w.shape[1])
    if isinstance(module, nn.Linear):
        return w
    raise TypeError(f"unsupported module type {type(module).__name__}")


def _keys_from_input(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Mirror the core's reshape in ``_collect_activations`` (raw hook)."""
    if isinstance(module, nn.Conv2d):
        b, c, h, w = x.shape
        return x.permute(0, 2, 3, 1).reshape(-1, c)
    if isinstance(module, nn.Linear):
        return x.reshape(-1, module.weight.shape[1])
    raise TypeError(f"unsupported module type {type(module).__name__}")


@torch.no_grad()
def collect_key_grams(
    model: nn.Module,
    modules: Dict[str, nn.Module],
    dataloader,
    device,
    forward_fn: Callable,
    seed: int = 0,
    **forward_kw,
) -> Dict[str, dict]:
    """Accumulate G_l = sum_i [k_i; 1][k_i; 1]^T over the retain data.

    Keys are the *inputs* of each target layer (same reshape as the core).
    The augmented 1 lets the bias update enter the point-wise loss:
    ||dW k + db||^2 = [dW db] [k;1][k;1]^T [dW db]^T.
    Accumulation is float64 on ``device``. RNG is forked and seeded so the
    diffusion timesteps / noise drawn by ``forward_fn`` are reproducible and do
    not perturb the training RNG stream.
    """
    grams: Dict[str, torch.Tensor] = {}
    counts: Dict[str, int] = {n: 0 for n in modules}

    def make_hook(name):
        def hook(mod, inp, out):
            if not inp or inp[0] is None:
                return
            k = _keys_from_input(mod, inp[0]).to(torch.float64)
            k = torch.cat([k, torch.ones(k.shape[0], 1, dtype=k.dtype, device=k.device)], dim=1)
            g = k.T @ k
            grams[name] = g if name not in grams else grams[name] + g
            counts[name] += k.shape[0]
        return hook

    was_training = model.training
    model.eval()
    hooks = [m.register_forward_hook(make_hook(n)) for n, m in modules.items()]
    devices = [torch.device(device).index] if torch.device(device).type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=[d for d in devices if d is not None]):
            torch.manual_seed(seed)
            for batch in dataloader:
                forward_fn(model, batch, device, **forward_kw)
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)

    missing = [n for n in modules if n not in grams]
    if missing:
        raise RuntimeError(f"no retain keys collected for {missing}")
    return {n: {"gram": grams[n], "n_keys": counts[n]} for n in modules}
