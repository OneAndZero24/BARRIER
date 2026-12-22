"""SEMU (Sendera et al. 2025, gmum/semu@27c5745) for the DDPM adapter, restricted to the BARRIER targets.

SEMU replaces each changed layer's weight by ``W' = W0 + U R Vh``: ``U, Vh`` are the
SVD factors of the (clipped, summed, optionally projected) forget-set gradient of
that layer, ``R`` (square, init 0) is the only trainable tensor, and after clipping
its gradient is masked to the top-left ``r x r`` block, ``r`` = number of components
reaching the explained-variance ratio gamma (``svd_utils.transform_model`` /
``svd_utils.clip_grad``). We vendor that code in ``third_party/semu@27c5745`` and
patch it (``patches/0001-*.patch``) to (a) decompose only our 17 target modules,
(b) treat 1x1 convs (q/k/v) as Linear [C_out, C_in], (c) return the factors
instead of swapping layers.

Design choice for Delta W (what P and B read). Instead of SEMU's ``CustomLinear``/
``CustomConv2d`` replacement layers, ``W' = W0 + U R Vh`` is installed with
``torch.nn.utils.parametrize`` on the *original* module objects, so

* ``module.weight`` IS the effective weight (same formula as ``CustomLinear.forward``,
  differentiable in R), and the module objects the preservers resolved at setup
  stay the same objects (parametrize swaps their class for a subclass, so
  ``isinstance(m, nn.Conv2d/nn.Linear)`` still holds);
* ``PointwiseKeyLoss`` (``weight_2d(mod) - w0``) and the core's
  ``compute_protection_loss`` (``target_layer.weight - params_snapshot``) therefore
  compute Delta W = U R Vh exactly, with gradients reaching R;
* the preservers are set up on the plain model BEFORE the parametrization is
  installed (activations are identical: R = 0 => W' = W0 bitwise).

One lookup in the core needs help: it maps ``target_layer.weight`` to its name via
the dict ``param_to_name`` built at setup (keyed by the Parameter object). The
effective weight is a fresh tensor on every access, so ``SemuDelta.forward`` tags
its output with the setup-time parameter name and :func:`patch_core_param_names`
replaces that dict with a ``dict`` subclass whose ``__missing__`` reads the tag.
Nothing in ``InTAct/`` is modified.

The trainable set (identical for R / P / B / none) is the list of R matrices; every
other parameter, including the target biases, gets ``requires_grad=False`` as in
``semu_unlearn_retrain`` (``set_requires_grad(..., include_bias=False)``).
Checkpoints are saved with the effective weights folded back into plain
``<module>.weight`` keys (:func:`materialized_state_dict`), so evaluation loads
them into an unmodified ``Conditional_Model``.
"""
from __future__ import annotations

import copy
import importlib.util
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import torch
import torch.nn as nn
from torch.nn.utils import parametrize

REPO_ROOT = Path(__file__).resolve().parents[2]
SEMU_COMMIT = "27c574524b06f2caf9b4f093ea8ea65f4b44fa1e"
SEMU_DIR = REPO_ROOT / "third_party" / "semu@27c5745" / "DDPM"
TAG = "_barrier_param_name"

# SEMU defaults (README step 2 + train.py argparse; see settings/ddpm/SEMU.md)
SEMU_DEFAULTS = {"explained_variance_ratio": 0.95, "explained_variance_ratio_attention": 1.0,
                 "use_projection_grad": True, "changed_layers_class": ["linear", "conv2d"]}


def svd_utils():
    """The vendored, patched ``svd_utils`` package (loaded by path, no sys.path change)."""
    name = "barrier_semu_svd_utils"
    if name in sys.modules:
        return sys.modules[name]
    pkg = SEMU_DIR / "svd_utils"
    spec = importlib.util.spec_from_file_location(name, pkg / "__init__.py",
                                                  submodule_search_locations=[str(pkg)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class SemuDelta(nn.Module):
    """Parametrization W -> W + U R Vh (SEMU ``CustomLinear.forward``; 1x1 convs via [C_out, C_in])."""

    def __init__(self, u: torch.Tensor, vh: torch.Tensor, n_imp_comps: torch.Tensor, weight_name: str):
        super().__init__()
        self.register_buffer("u", u)
        self.register_buffer("vh", vh)
        self.register_buffer("n_imp_comps", n_imp_comps.reshape(()))
        # SEMU: self.weight = nn.Parameter(torch.zeros((u.shape[1], vh.shape[0])))
        self.R = nn.Parameter(torch.zeros((u.shape[1], vh.shape[0]), dtype=u.dtype, device=u.device))
        self.weight_name = weight_name

    def forward(self, W: torch.Tensor) -> torch.Tensor:
        d = torch.einsum("ij,jk,kl->il", self.u, self.R, self.vh)
        out = W + d.reshape(W.shape)
        setattr(out, TAG, self.weight_name)
        return out

    def block_mask(self) -> torch.Tensor:
        """``svd_utils.clip_grad`` for a 2-D weight: keep R[:r, :r]."""
        r = int(self.n_imp_comps)
        idx = torch.arange(self.R.shape[-1], device=self.R.device)
        m = (idx.unsqueeze(-1) < r)
        m = m & m.transpose(0, 1)
        return m.to(self.R.dtype)

    def rank(self) -> int:
        return int(self.n_imp_comps)


class _EffectiveWeightNames(dict):
    """``param_to_name`` that also resolves the tagged effective weights."""

    def __missing__(self, key):
        name = getattr(key, TAG, None)
        if name is None:
            raise KeyError("untagged tensor not in param_to_name")
        return name


def patch_core_param_names(protection) -> None:
    if not isinstance(protection.param_to_name, _EffectiveWeightNames):
        protection.param_to_name = _EffectiveWeightNames(protection.param_to_name)


def full_module_names(model: nn.Module, modules: Dict[str, nn.Module]) -> Dict[str, str]:
    """{short name (core matcher, DataParallel unwrapped): name in model.named_modules()}."""
    by_id = {id(m): n for n, m in model.named_modules()}
    return {k: by_id[id(m)] for k, m in modules.items()}


def compute_factors(model: nn.Module, forget_loader, full_names: List[str], *, config, betas,
                    num_timesteps: int, cond_scale: float, device, data_transform: Callable,
                    explained_variance_ratio: float, explained_variance_ratio_attention: float,
                    use_projection_grad: bool,
                    changed_layers_class=None) -> Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """``runners.diffusion.Diffusion.generate_svd`` on a deepcopy of ``model``.

    The gradient closure is SEMU's (model.eval(), mode="test" with cond_scale,
    sum-of-squares loss averaged over the batch, clip over every parameter that
    requires grad = every Linear/Conv2d weight of the model). The patched
    ``transform_model`` then decomposes only ``full_names`` (1x1 convs as Linear).
    The caller is responsible for the RNG (fork + seed). Returns CPU factors.
    """
    su = svd_utils()
    m = copy.deepcopy(model)
    m.eval()
    grad_clip = config.optim.grad_clip

    def compute_gradients_function(x, forget_c):
        m.zero_grad(set_to_none=True)       # SEMU: optimizer.zero_grad() over model.parameters()
        n = x.size(0)
        x = x.to(device)
        x = data_transform(x)
        e = torch.randn_like(x)
        b = betas
        t = torch.randint(low=0, high=num_timesteps, size=(n // 2 + 1,)).to(device)
        t = torch.cat([t, num_timesteps - t - 1], dim=0)[:n]
        a = (1 - b).cumprod(dim=0).index_select(0, t).view(-1, 1, 1, 1)
        x = x * a.sqrt() + e * (1.0 - a).sqrt()
        output = m(x, t.float(), forget_c, cond_scale=cond_scale, mode="test")
        loss = (e - output).square().sum(dim=(1, 2, 3)).mean(dim=0)
        loss.backward()
        try:
            torch.nn.utils.clip_grad_norm_(m.parameters(), grad_clip)
        except Exception:
            pass
        return {name[: name.rfind(".")]: param.grad.clone()
                for name, param in m.named_parameters() if param.requires_grad}

    factors = su.transform_model(
        model=m, data_loader_unlearn=forget_loader, criterion=None,
        compute_gradients_function=compute_gradients_function,
        changed_layers_class=list(changed_layers_class or SEMU_DEFAULTS["changed_layers_class"]),
        explained_variance_ratio=explained_variance_ratio,
        use_projection_grad=use_projection_grad,
        explained_variance_ratio_attention=explained_variance_ratio_attention,
        changed_layers_name=list(full_names), conv1x1_as_linear=True, replace=False)
    missing = sorted(set(full_names) - set(factors))
    if missing:
        raise RuntimeError(f"SEMU: no gradient factors for {missing}")
    out = {k: (u.detach().cpu(), vh.detach().cpu(), torch.as_tensor(n).detach().cpu())
           for k, (u, vh, n) in factors.items()}
    del m
    return out


def install(model: nn.Module, modules: Dict[str, nn.Module], factors) -> List[SemuDelta]:
    """Parametrize every target module's weight with its SemuDelta; freeze all else.

    ``modules``: {short name: module} (the preserver's resolved targets);
    ``factors``: {full model name: (u, vh, n)}. Returns the SemuDelta modules in
    ``model.named_modules()`` order of their targets.
    """
    if isinstance(model, nn.DataParallel) and len(model.device_ids or []) > 1:
        raise RuntimeError("SEMU port: parametrized training is single-device only; "
                           "restrict CUDA_VISIBLE_DEVICES to one GPU")
    full = full_module_names(model, modules)
    for p in model.parameters():
        p.requires_grad_(False)
    deltas = []
    for short, mod in modules.items():
        if not isinstance(mod, (nn.Linear, nn.Conv2d)):
            raise TypeError(f"SEMU: unsupported module {short} ({type(mod).__name__})")
        if isinstance(mod, nn.Conv2d) and tuple(mod.weight.shape[2:]) != (1, 1):
            raise ValueError(f"SEMU port supports only 1x1 convs, got {short} {tuple(mod.weight.shape)}")
        u, vh, n = factors[full[short]]
        w = mod.weight
        d_out, d_in = w.shape[0], w.shape[1]
        if u.shape[0] != d_out or vh.shape[1] != d_in:
            raise ValueError(f"SEMU factors for {short}: u {tuple(u.shape)} vh {tuple(vh.shape)} vs W {tuple(w.shape)}")
        delta = SemuDelta(u.to(device=w.device, dtype=w.dtype), vh.to(device=w.device, dtype=w.dtype),
                          n.to(w.device), weight_name=f"{full[short]}.weight")
        parametrize.register_parametrization(mod, "weight", delta)
        deltas.append(delta)
    by_id = {id(m): i for i, (_, m) in enumerate(model.named_modules())}
    deltas.sort(key=lambda d: by_id[id(d)])
    return deltas


def materialized_state_dict(model: nn.Module) -> "OrderedDict[str, torch.Tensor]":
    """state_dict of the plain architecture: ``<m>.weight`` = effective weight, no parametrization keys."""
    sd = model.state_dict()
    out: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    plain = {}
    for name, mod in model.named_modules():
        if parametrize.is_parametrized(mod, "weight"):
            with torch.no_grad():
                plain[f"{name}.parametrizations.weight.original"] = (f"{name}.weight", mod.weight.detach().clone())
    for k, v in sd.items():
        if k in plain:
            nk, w = plain[k]
            out[nk] = w
        elif ".parametrizations.weight." in k:
            continue
        else:
            out[k] = v
    return out


def describe(deltas: List[SemuDelta]) -> dict:
    ranks = {d.weight_name[: -len(".weight")]: d.rank() for d in deltas}
    return {"commit": SEMU_COMMIT, "ranks": ranks,
            "r_params_total": int(sum(d.R.numel() for d in deltas)),
            "r_params_effective": int(sum(d.rank() ** 2 for d in deltas))}
