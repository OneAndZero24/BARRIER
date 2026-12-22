"""CPU tests for barrier_plugin.preservers (toy model, no data downloads)."""
import copy

import torch
import torch.nn as nn

from barrier_plugin.preservers import (BarrierLoss, PointwiseKeyLoss, RetainLoss,
                                       calibrate_mu)


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Linear(6, 8)
        self.attn = nn.Module()
        self.attn.q = nn.Conv2d(8, 5, 1)
        self.head = nn.Linear(5, 3)

    def forward(self, x):  # x: [B, 6]
        h = torch.relu(self.enc(x))
        h = self.attn.q(h[:, :, None, None].expand(-1, -1, 2, 2))
        return self.head(h.mean(dim=(2, 3)))


def fwd(model, batch, device, **kw):
    x = batch[0] if isinstance(batch, (list, tuple)) else batch
    return model(x.to(device))


TARGETS = ["attn.q", "enc"]


def loaders(seed=0):
    g = torch.Generator().manual_seed(seed)
    forget = [torch.randn(16, 6, generator=g) + 2.0 for _ in range(4)]
    retain = [torch.randn(16, 6, generator=g) for _ in range(4)]
    return forget, retain


def test_trainable_sets_identical_across_variants():
    torch.manual_seed(0)
    m = Toy()
    forget, retain = loaders()
    r = RetainLoss(lambda mm, b: mm(b).pow(2).mean(), alpha=0.5)
    p = PointwiseKeyLoss(mu=1.0)
    b = BarrierLoss(lambda_interval=1.0, reduced_dim=3, use_actual_bounds=True)
    for v in (r, p, b):
        v.setup(m, forget, retain, TARGETS, fwd, "cpu")
    ids = [tuple(id(x) for x in v.trainable_params(m)) for v in (r, p, b)]
    assert ids[0] == ids[1] == ids[2]
    d = [v.describe(m) for v in (r, p, b)]
    assert len({x["trainable_param_names_sha"] for x in d}) == 1
    assert d[0]["trainable_params"] == 8 * 6 + 8 + 5 * 8 + 5


def test_pointwise_loss_matches_explicit_keys():
    torch.manual_seed(1)
    m = Toy()
    forget, retain = loaders(1)
    p = PointwiseKeyLoss(mu=2.0)
    p.setup(m, forget, retain, TARGETS, fwd, "cpu")
    assert float(p.loss(m)) == 0.0
    # collect explicit keys with hooks
    keys = {"enc": [], "attn.q": []}
    hs = [m.enc.register_forward_hook(lambda mod, i, o: keys["enc"].append(i[0])),
          m.attn.q.register_forward_hook(
              lambda mod, i, o: keys["attn.q"].append(i[0].permute(0, 2, 3, 1).reshape(-1, 8)))]
    with torch.no_grad():
        for b in retain:
            m(b)
    for h in hs:
        h.remove()
    w0 = {"enc": m.enc.weight.detach().clone(), "attn.q": m.attn.q.weight.detach().clone().reshape(5, 8)}
    b0 = {"enc": m.enc.bias.detach().clone(), "attn.q": m.attn.q.bias.detach().clone()}
    with torch.no_grad():
        for prm in (m.enc.weight, m.enc.bias, m.attn.q.weight, m.attn.q.bias):
            prm.add_(0.1 * torch.randn_like(prm))
    num, den = 0.0, 0
    for name, mod, W in (("enc", m.enc, m.enc.weight), ("attn.q", m.attn.q, m.attn.q.weight.reshape(5, 8))):
        K = torch.cat(keys[name]).double()
        out = K @ (W.double() - w0[name].double()).T + (mod.bias.double() - b0[name].double())
        num += float(out.pow(2).sum())
        den += K.shape[0] * W.shape[0]
    expected = 2.0 * num / den
    got = float(p.loss(m))
    assert abs(got - expected) / expected < 1e-4


def test_barrier_loss_zero_at_init_positive_after_update_and_grad_flows():
    torch.manual_seed(2)
    m = Toy()
    forget, retain = loaders(2)
    b = BarrierLoss(lambda_interval=1.0, reduced_dim=3, use_actual_bounds=True)
    b.setup(m, forget, retain, TARGETS, fwd, "cpu")
    assert float(b.loss(m)) < 1e-10
    with torch.no_grad():
        m.enc.weight.add_(0.1)
    loss = b.loss(m)
    assert float(loss) > 0
    loss.backward()
    assert m.enc.weight.grad is not None and m.enc.weight.grad.abs().sum() > 0
    assert m.head.weight.grad is None


def test_calibrate_mu():
    torch.manual_seed(3)
    m = Toy()
    forget, retain = loaders(3)
    scratch = copy.deepcopy(m)
    p = PointwiseKeyLoss(mu=1.0)
    p.setup(scratch, forget, retain, TARGETS, fwd, "cpu")
    retain_fn = lambda mm, b: mm(b).pow(2).mean()
    opt = torch.optim.SGD(p.trainable_params(scratch), lr=0.1)

    def step(mm):
        opt.zero_grad()
        (-mm(forget[0]).pow(2).mean() + 0.5 * retain_fn(mm, retain[0])).backward()
        opt.step()

    log = calibrate_mu(scratch, p, step, retain_fn, 0.5, retain[:2])
    assert log["mu"] > 0
    assert abs(log["mu"] * log["L_P_unit"] - log["alpha_L_retain_mean"]) < 1e-9
