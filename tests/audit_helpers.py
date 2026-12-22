"""Shared probes of the regression tests for docs/icml2027/AUDIT.md (bug classes 1-11)."""
from __future__ import annotations

import hashlib
from typing import Iterable, List

import torch


class FrozenGradAudit:
    """Class 1 (D14): a non-trainable param must enter every backward with ``grad is None`` (no grad survives
    an optimizer step, so nothing accumulates across steps), and every clip call must cover exactly the
    trainable set. Install after the trainable set is known; call ``check()`` at the end."""

    def __init__(self, model: torch.nn.Module, trainable: Iterable[torch.nn.Parameter], monkeypatch=None):
        self.model = model
        self.trainable_ids = {id(p) for p in trainable}
        self.violations: List[str] = []
        self.n_backward_hits = 0
        self.clip_sets: List[set] = []
        self.handles = []
        for n, p in model.named_parameters():
            if id(p) in self.trainable_ids or not p.requires_grad:
                continue
            self.handles.append(p.register_hook(self._hook(n, p)))
        if monkeypatch is not None:
            real = torch.nn.utils.clip_grad_norm_

            def spy(params, max_norm, *a, **k):
                params = list(params) if not isinstance(params, torch.Tensor) else [params]
                self.clip_sets.append({id(p) for p in params})
                return real(params, max_norm, *a, **k)
            monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy)

    def _hook(self, name, p):
        def h(g):
            self.n_backward_hits += 1
            if p.grad is not None:
                self.violations.append(name)
            return g
        return h

    def check(self, *, require_clip: bool = False):
        for h in self.handles:
            h.remove()
        assert not self.violations, f"frozen grads accumulated across steps: {sorted(set(self.violations))[:5]}"
        for n, p in self.model.named_parameters():
            if id(p) not in self.trainable_ids:
                assert p.grad is None, f"{n}: non-trainable grad survives the last step"
        if require_clip:
            assert self.clip_sets, "no clip call recorded"
        for s in self.clip_sets:
            assert s == self.trainable_ids, "clip_grad_norm_ over a set other than the trainable params"


def tensor_key(x: torch.Tensor) -> str:
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


def assert_epochs_cover(batches: List[List[str]], n_items: int, batch_size: int):
    """Class 2 (D22): consecutive epochs of item keys each cover every item exactly once, and the order is
    not the same in every epoch (shuffled) -- unless the set is a single batch."""
    flat = [k for b in batches for k in b]
    epochs = [flat[i:i + n_items] for i in range(0, len(flat) - n_items + 1, n_items)]
    assert len(epochs) >= 2, "need at least two epochs of batches"
    for e in epochs:
        assert len(set(e)) == n_items, f"an epoch saw {len(set(e))}/{n_items} distinct items"
    if n_items > batch_size:
        assert len({tuple(e) for e in epochs}) > 1, "every epoch has the same order (not shuffled)"
