"""Preservation terms behind one interface (brief §2.3).

R  RetainLoss        the base method's own retain term (callable supplied by the
                     setting adapter), weight alpha.
P  PointwiseKeyLoss  mu * sum_l ||dW_l K_l||_F^2 / sum_l (n_l * d_out_l)
                     (AlphaEdit / MEMIT-style point-wise protection; K_l = inputs
                     of layer l on the retain data used by BARRIER's bounds).
B  BarrierLoss       thin wrapper around the untouched core
                     ``InTAct.intact.UnlearnIntervalProtection``.

All three train exactly the modules matched by the setting's BARRIER targets
(``resolve_target_modules`` delegates to the core matcher), so the trainable
parameter set is identical across variants. ``describe()`` returns what goes
into each run's results JSON (param count + names hash, hyper-parameters).

Total objective for every variant: L_erase + preserver.loss(...).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn

from InTAct.intact import UnlearnIntervalProtection

from .hooks import (
    collect_key_grams,
    module_params,
    ordered_trainable,
    param_names_sha,
    resolve_target_modules,
    weight_2d,
)


class Preserver(ABC):
    variant: str = "?"

    def __init__(self):
        self.modules: Dict[str, nn.Module] = {}
        self._params: List[nn.Parameter] = []

    # -- shared -------------------------------------------------------------
    def _resolve(self, model: nn.Module, targets: List[str]):
        self.modules = resolve_target_modules(model, targets)
        self._params = module_params(self.modules)

    def trainable_params(self, model: nn.Module) -> List[nn.Parameter]:
        if not self._params:
            raise RuntimeError("call setup() first")
        return ordered_trainable(model, self._params)

    def freeze_others(self, model: nn.Module) -> None:
        """Optional: set requires_grad=False outside the trainable set.

        Not called by default (the core keeps requires_grad untouched to not
        break gradient checkpointing; adapters pass trainable_params() to the
        optimizer instead).
        """
        keep = {id(p) for p in self._params}
        for p in model.parameters():
            p.requires_grad_(id(p) in keep)

    def describe(self, model: nn.Module) -> dict:
        ps = self.trainable_params(model)
        return {
            "variant": self.variant,
            "trainable_params": int(sum(p.numel() for p in ps)),
            "trainable_tensors": len(ps),
            "trainable_param_names_sha": param_names_sha(model, ps),
            "target_modules": sorted(self.modules),
            **self.hparams(),
        }

    # -- per variant --------------------------------------------------------
    @abstractmethod
    def setup(self, model, forget_dl, retain_dl, targets, forward_fn, device, **kw): ...

    @abstractmethod
    def loss(self, model: nn.Module, batch=None) -> torch.Tensor: ...

    def hparams(self) -> dict:
        return {}


class RetainLoss(Preserver):
    """R: ``alpha * retain_loss_fn(model, batch)`` on a retain batch."""

    variant = "R"

    def __init__(self, retain_loss_fn: Callable[[nn.Module, object], torch.Tensor], alpha: float):
        super().__init__()
        self.retain_loss_fn = retain_loss_fn
        self.alpha = float(alpha)

    def setup(self, model, forget_dl, retain_dl, targets, forward_fn=None, device=None, **kw):
        self._resolve(model, targets)

    def loss(self, model, batch=None):
        if batch is None:
            raise ValueError("RetainLoss needs a retain batch")
        return self.alpha * self.retain_loss_fn(model, batch)

    def hparams(self):
        return {"alpha": self.alpha}


class PointwiseKeyLoss(Preserver):
    """P: mu * sum_l tr(dW_l G_l dW_l^T) / sum_l (n_l * d_out_l).

    dW_l = [W_l - W_l^0, b_l - b_l^0] and G_l = sum_i [k_i;1][k_i;1]^T, so the
    numerator equals sum_l ||dW_l K_l + db_l 1^T||_F^2 exactly, without storing
    K_l. Gram matrices live on the training device in float32 after float64
    accumulation.
    """

    variant = "P"

    def __init__(self, mu: float = 1.0, key_seed: int = 0):
        super().__init__()
        self.mu = float(mu)
        self.key_seed = int(key_seed)
        self.grams: Dict[str, torch.Tensor] = {}
        self.w0: Dict[str, torch.Tensor] = {}
        self.b0: Dict[str, Optional[torch.Tensor]] = {}
        self.n_keys: Dict[str, int] = {}
        self.denom: float = 0.0

    def setup(self, model, forget_dl, retain_dl, targets, forward_fn, device, **forward_kw):
        self._resolve(model, targets)
        stats = collect_key_grams(model, self.modules, retain_dl, device, forward_fn,
                                  seed=self.key_seed, **forward_kw)
        denom = 0
        for name, mod in self.modules.items():
            w = weight_2d(mod)
            self.w0[name] = w.detach().clone()
            b = getattr(mod, "bias", None)
            self.b0[name] = b.detach().clone() if b is not None else None
            g = stats[name]["gram"]
            if b is None:  # drop the augmented row/col: no bias update exists
                g = g[:-1, :-1]
            self.grams[name] = g.to(dtype=w.dtype, device=w.device)
            self.n_keys[name] = stats[name]["n_keys"]
            denom += stats[name]["n_keys"] * w.shape[0]
        self.denom = float(denom)

    def unit_loss(self, model=None) -> torch.Tensor:
        """Loss with mu = 1 (used for calibration)."""
        total = None
        for name, mod in self.modules.items():
            dw = weight_2d(mod) - self.w0[name]
            if self.b0[name] is not None:
                dw = torch.cat([dw, (mod.bias - self.b0[name]).unsqueeze(1)], dim=1)
            term = ((dw @ self.grams[name]) * dw).sum()
            total = term if total is None else total + term
        return total / self.denom

    def loss(self, model, batch=None):
        return self.mu * self.unit_loss(model)

    def hparams(self):
        return {"mu": self.mu, "key_seed": self.key_seed,
                "n_keys": dict(self.n_keys), "denom": self.denom}


class BarrierLoss(Preserver):
    """B: the paper's BARRIER penalty, computed by the untouched core.

    ``core_kw`` are the per-setting UnlearnIntervalProtection arguments
    (lambda_interval, reduced_dim, percentiles, infinity_scale,
    use_actual_bounds, normalize_protection, region_mode, ...).
    """

    variant = "B"

    def __init__(self, **core_kw):
        super().__init__()
        self.core_kw = dict(core_kw)
        self.protection: Optional[UnlearnIntervalProtection] = None

    def setup(self, model, forget_dl, retain_dl, targets, forward_fn, device, **setup_kw):
        self._resolve(model, targets)
        self.protection = UnlearnIntervalProtection(targets=list(targets), **self.core_kw)
        remain = retain_dl if self.protection.use_actual_bounds else None
        self.protection.setup_protection(model, forget_dl, device, remain_dataloader=remain,
                                         forward_fn=forward_fn, **setup_kw)
        self.protection.freeze_non_target_params(model)
        core_ids = {id(p) for p in self.protection.get_trainable_params(model)}
        ours = {id(p) for p in self._params}
        if core_ids != ours:
            raise RuntimeError("core trainable set differs from the shared target set")

    def loss(self, model, batch=None):
        device = next(iter(self._params)).device
        return self.protection.compute_protection_loss(model, device)

    def hparams(self):
        return {"core_kw": self.core_kw}


def calibrate_mu(
    model: nn.Module,
    p_unit: PointwiseKeyLoss,
    base_step: Callable[[nn.Module], None],
    retain_loss_fn: Callable[[nn.Module, object], torch.Tensor],
    alpha: float,
    retain_batches: List,
) -> dict:
    """Brief §3.1: choose mu so mean(mu * L_P) == mean(alpha * L_retain).

    ``model`` must be a scratch copy at the shared initialisation, with
    ``p_unit`` already set up on it. ``base_step`` performs ONE optimizer
    step of the base method (R's objective) in place; L_P (batch independent)
    is then evaluated at that update and alpha * L_retain averaged over
    ``retain_batches`` (the first 10 batches of seed 0). Returns a log dict.
    """
    base_step(model)
    with torch.no_grad():
        lp = float(p_unit.unit_loss(model))
        lr = [float(alpha * retain_loss_fn(model, b)) for b in retain_batches]
    mean_r = sum(lr) / len(lr)
    if lp <= 0:
        raise RuntimeError(f"L_P is {lp} after one step; cannot calibrate mu")
    return {"mu": mean_r / lp, "L_P_unit": lp, "alpha_L_retain_mean": mean_r,
            "alpha_L_retain": lr, "n_batches": len(lr), "alpha": alpha}
