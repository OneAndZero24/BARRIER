"""The on-disk RunLogger must not change training numerics (CPU, tiny model).

Runs DDPM/ablation_regions.rl_unlearn_steps twice from the same seed, once
without and once with a RunLogger, and requires bit-identical parameters.
Also imports the module with `wandb` made unimportable.
"""
import json
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]


class _TinyCondModel(torch.nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 3, 3, padding=1)
        self.emb = torch.nn.Embedding(n_classes, 3)

    def forward(self, x, t, c, mode="train", cond_drop_prob=0.0):
        return self.conv(x) + self.emb(c)[:, :, None, None] + 1e-3 * t[:, None, None, None]


class _Prot:
    def compute_protection_loss(self, model, device):
        return 0.1 * (model.conv.weight ** 2).sum()


def _cfg():
    from types import SimpleNamespace as NS
    return NS(data=NS(n_classes=10, uniform_dequantization=False,
                      gaussian_dequantization=False, rescaled=True,
                      logit_transform=False))


def _run(runlog, tmp_seed=0, n_iters=7):
    import ablation_regions as ar
    torch.manual_seed(tmp_seed)
    model = _TinyCondModel()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    g = torch.Generator().manual_seed(123)
    data = [(torch.rand(4, 3, 8, 8, generator=g), torch.zeros(4, dtype=torch.long))
            for _ in range(n_iters)]
    it = iter(data)
    betas = torch.linspace(1e-4, 2e-2, 50)
    torch.manual_seed(tmp_seed + 1)
    ar.rl_unlearn_steps(model, _Prot(), opt, torch.nn.MSELoss(), it, 0,
                        n_iters, 50, betas, torch.device("cpu"), _cfg(), 1.0,
                        log_freq=2, runlog=runlog)
    return [p.detach().clone() for p in model.parameters()]


def test_rl_unlearn_steps_identical_with_runlog(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", None)
    monkeypatch.setenv("CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.syspath_prepend(str(ROOT / "DDPM"))
    try:
        import ablation_regions  # noqa: F401
    except ImportError as exc:  # missing heavy optional deps on this box
        pytest.skip(f"DDPM deps unavailable: {exc}")
    from barrier_plugin.runlog import RunLogger

    a = _run(None)
    lg = RunLogger(tmp_path / "run")
    b = _run(lg)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    recs = [json.loads(l) for l in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in recs] == [1, 3, 5]
    for r in recs:
        for k in ("forget_loss", "protection_loss", "total_loss", "lr", "step_time_s", "peak_mem_gb"):
            assert k in r
        assert r["lr"] == 1e-2
