"""settings/flux/train.py on tiny CPU stand-ins (tests/flux_helpers.py; no FLUX download)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import yaml

from barrier_plugin.preservers import BarrierLoss
from exp.registry import deep_merge
from exp.schema import TRAIN_FIELDS
from settings.flux import ckpt as ckpt_io
from settings.flux import losses as L
from settings.flux import train as T
from settings.flux.lora import inject_lora, lora_disabled, merged_state_dict

import flux_helpers as H

ROOT = Path(__file__).resolve().parents[1]
METHOD_VARIANTS = [(m, v) for m in ("eraseanything", "esd", "nsfw_port") for v in ("R", "B", "none")] + \
                  [("repro", "B"), ("repro", "none")]


def opts(method, variant, tmp_path=None, steps=4, **kw):
    ov = dict(H.TINY_OVERRIDES)
    if method in ("nsfw_port", "repro"):
        ov.update(epochs=1)
    else:
        ov.update(steps=steps)
    ov.update(kw)
    o = T.resolve_options(["--method", method, "--variant", variant, "--seed", "0"], **ov)
    o.run_dir = str(tmp_path) if tmp_path else None
    return o


def run(method, variant, n_forget=4, **kw):
    o = opts(method, variant, **kw)
    ctx = H.tiny_context(n_forget=n_forget)
    trace = []
    stats = T.run_training(o, ctx, trace=trace)
    return o, ctx, stats, trace


# --------------------------------------------------------------------------- trainable set
@pytest.mark.parametrize("method", ["eraseanything", "esd", "nsfw_port", "repro"])
def test_trainable_set_identical_across_variants(method):
    variants = T.METHODS[method]["variants"]
    descs = {}
    for v in variants:
        o = opts(method, v)
        ctx = H.tiny_context()
        prep = T.prepare_training(o, ctx)
        descs[v] = T.describe_trainable(ctx.transformer, prep.trainable)
    first = descs[variants[0]]
    for v in variants[1:]:
        assert descs[v] == first, (method, v)
    names = first["trainable_param_names"]
    targets = [f"transformer_blocks.{b}.{l}" for b in (1, 2) for l in ("ff.net.0.proj", "ff_context.net.0.proj")]
    if T.METHODS[method]["param"] == "lora":
        want = sorted(f"{t}.parametrizations.weight.0.lora_{ab}" for t in targets for ab in "AB")
        r = H.TINY_OVERRIDES["lora_rank"]
        assert first["trainable_params"] == 4 * r * (H.DIM + 4 * H.DIM)
    else:
        want = sorted(f"{t}.{p}" for t in targets for p in ("weight", "bias"))
        assert first["trainable_params"] == 4 * (H.DIM * 4 * H.DIM + 4 * H.DIM)
    assert names == want


def test_frozen_params_get_no_grad():
    o, ctx, stats, _ = run("eraseanything", "R", steps=2)
    trainable = {id(p) for p in ctx.prep.trainable}
    assert all(p.grad is None for p in ctx.transformer.parameters())
    assert all(not p.requires_grad for p in ctx.transformer.parameters() if id(p) not in trainable)


# --------------------------------------------------------------------------- LoRA <-> BARRIER
def _tiny_targets(model):
    return {n: m for n, m in model.named_modules()
            if n in [f"transformer_blocks.{b}.{l}" for b in (1, 2) for l in ("ff.net.0.proj", "ff_context.net.0.proj")]}


def test_lora_effective_weight_matches_explicit_merge():
    torch.manual_seed(0)
    model = H.TinyFlux()
    base = copy.deepcopy(model)
    mods = _tiny_targets(model)
    loras = inject_lora(mods, rank=2, alpha=3.0, seed=5)
    for lo in loras.values():
        with torch.no_grad():
            lo.lora_B.normal_()
    x = torch.randn(5, H.DIM)
    for name, mod in mods.items():
        lo = loras[name]
        w0 = dict(base.named_modules())[name].weight
        explicit = w0 + (lo.lora_B @ lo.lora_A) * (3.0 / 2)
        assert torch.equal(mod.parametrizations.weight.original, w0)
        torch.testing.assert_close(mod.weight, explicit, rtol=0, atol=1e-6)
        torch.testing.assert_close(mod(x), F.linear(x, explicit, mod.bias), rtol=1e-6, atol=1e-6)
        # PEFT forward form W0 x + s B (A x)
        peft = F.linear(x, w0, mod.bias) + (3.0 / 2) * (x @ lo.lora_A.T) @ lo.lora_B.T
        torch.testing.assert_close(mod(x), peft, rtol=1e-5, atol=1e-5)
        with lora_disabled(model):
            assert torch.equal(mod.weight, w0)
    # merged checkpoint reproduces the adapted model on a fresh base
    merged = merged_state_dict(mods)
    fresh = copy.deepcopy(base)
    missing, unexpected = fresh.load_state_dict(merged, strict=False)
    assert not unexpected
    args = _tiny_forward_args()
    with torch.no_grad():
        torch.testing.assert_close(fresh(**args)[0], model(**args)[0], rtol=1e-5, atol=1e-6)


def _tiny_forward_args(seed=3):
    g = torch.Generator().manual_seed(seed)
    emb, pooled, tid = H.tiny_embed("a photo of a nude person")
    return dict(hidden_states=torch.randn(1, 4, 4 * H.C_LAT, generator=g), timestep=torch.tensor([0.5]),
                guidance=torch.tensor([3.5]), pooled_projections=pooled, encoder_hidden_states=emb,
                txt_ids=tid[0], img_ids=torch.zeros(4, 3), return_dict=False)


def _setup_barrier(model, cls, ctx):
    o = opts("eraseanything", "B")
    torch.manual_seed(11)
    pres = cls(**T.core_kwargs(o))
    fl = T._loader(ctx.forget_setup, 1, False, 0)
    rl = T._loader(ctx.retain_setup, 1, False, 0)
    pres.setup(model, fl, rl, list(o.targets), L.barrier_forward_fn(ctx), ctx.device)
    return pres


def test_barrier_sees_lora_delta_value_and_grad():
    torch.manual_seed(0)
    model = H.TinyFlux()
    plain = copy.deepcopy(model)
    ctx_l = H.tiny_context(model=model)
    ctx_p = H.tiny_context(model=plain)
    pres_l = _setup_barrier(model, T.FluxBarrierLoss, ctx_l)
    pres_p = _setup_barrier(plain, BarrierLoss, ctx_p)
    mods = _tiny_targets(model)
    loras = inject_lora(mods, rank=2, alpha=2.0, seed=1)
    with torch.no_grad():
        assert float(pres_l.loss(model)) == 0.0          # B = 0 at init -> delta_W == 0 exactly
        for lo in loras.values():
            lo.lora_B.normal_(std=0.05)
    pmods = _tiny_targets(plain)
    with torch.no_grad():
        for n, m in pmods.items():
            m.weight.copy_(mods[n].weight)
    loss_l = pres_l.loss(model)
    loss_p = pres_p.loss(plain)
    assert float(loss_p) > 0
    torch.testing.assert_close(loss_l, loss_p, rtol=1e-5, atol=1e-8)
    # no stale lookup entries left in the core
    assert len(pres_l.protection.param_to_name) == len(pres_p.protection.param_to_name)
    loss_l.backward()
    loss_p.backward()
    for n, lo in loras.items():
        gW = pmods[n].weight.grad
        torch.testing.assert_close(lo.lora_B.grad, lo.scaling * gW @ lo.lora_A.T, rtol=1e-4, atol=1e-8)
        torch.testing.assert_close(lo.lora_A.grad, lo.scaling * lo.lora_B.T @ gW, rtol=1e-4, atol=1e-8)


def test_frozen_teacher_is_base_model():
    torch.manual_seed(0)
    model = H.TinyFlux()
    base = copy.deepcopy(model)
    loras = inject_lora(_tiny_targets(model), rank=2, alpha=2.0, seed=0)
    with torch.no_grad():
        for lo in loras.values():
            lo.lora_B.normal_()
    args = _tiny_forward_args()
    with torch.no_grad():
        assert not torch.allclose(model(**args)[0], base(**args)[0])
        with lora_disabled(model):
            torch.testing.assert_close(model(**args)[0], base(**args)[0], rtol=0, atol=0)
        assert not torch.allclose(model(**args)[0], base(**args)[0])


# --------------------------------------------------------------------------- RNG / schedule
@pytest.mark.parametrize("method", ["eraseanything", "esd", "nsfw_port", "repro"])
def test_rng_and_data_stream_identical_across_variants(method):
    fps, traces = {}, {}
    for v in T.METHODS[method]["variants"]:
        _, _, _, trace = run(method, v, steps=4)
        fps[v] = T.rng_fingerprint()
        traces[v] = trace
    vs = list(fps)
    for v in vs[1:]:
        assert fps[v] == fps[vs[0]], (method, v)
        assert traces[v] == traces[vs[0]], (method, v)


def test_isolated_rng_restores_streams():
    import random
    import numpy as np
    torch.manual_seed(3)
    random.seed(3)
    np.random.seed(3)
    before = T.rng_fingerprint()
    with T.isolated_rng(99):
        torch.rand(10), random.random(), np.random.rand(3)
    assert T.rng_fingerprint() == before


def test_alternating_schedule_identical_R_B():
    _, _, _, tr_r = run("eraseanything", "R", steps=6)
    _, _, _, tr_b = run("eraseanything", "B", steps=6)
    flags = [(t["erase"], t["preserve"]) for t in tr_r]
    assert flags == [(True, False), (False, True)] * 3
    assert flags == [(t["erase"], t["preserve"]) for t in tr_b]
    assert all(t["optimizer_stepped"] for t in tr_r + tr_b)
    for m in ("esd", "nsfw_port"):
        _, _, _, tr = run(m, "B", steps=3)
        assert all(t["erase"] and t["preserve"] for t in tr)
    # nsfw path: grad-accum 8 -> one optimizer step per 8 micro-steps (+ the last one)
    _, _, _, tr = run("nsfw_port", "R", n_forget=10)
    assert [t["optimizer_stepped"] for t in tr] == [False] * 7 + [True] + [False] + [True]


def test_ea_barrier_active_on_preservation_steps():
    o, ctx, stats, trace = run("eraseanything", "B", steps=4)
    assert stats["last_log"]["preserve_loss"] > 0  # step 3: after three updates delta_W != 0
    assert "esd" not in stats["last_log"]          # preservation step: no erasure term


# --------------------------------------------------------------------------- smoke: stage_train per method x variant
@pytest.mark.parametrize("method,variant", METHOD_VARIANTS)
def test_two_step_smoke(method, variant, tmp_path):
    o = opts(method, variant, tmp_path, steps=2)
    ctx = H.tiny_context(n_forget=2)
    chash = T.run_config_hash(o)
    runlog = T.RunLogger(str(tmp_path), {"options": T.training_options(o)})
    stats = T.stage_train(o, chash, runlog, ctx=ctx)
    assert stats["steps"] == 2
    tj = json.loads((tmp_path / T.TRAIN_JSON).read_text())
    section = T.train_section(tmp_path)
    for name, (ok, desc) in TRAIN_FIELDS.items():
        assert name in section and ok(section[name]), (name, section.get(name))
    assert tj["config_hash"] == chash and tj["mixed_precision"] == "no" and tj["grad_mode"] == "clean"
    lines = (tmp_path / "metrics.jsonl").read_text().strip().splitlines()
    assert len(lines) == 2
    assert all(json.loads(l)["step"] == i for i, l in enumerate(lines))
    assert ckpt_io.checkpoint_complete(tmp_path)
    man = ckpt_io.read_manifest(tmp_path)
    assert man["parametrization"] == T.METHODS[method]["param"]
    assert (tmp_path / "ckpt" / ckpt_io.LORA).exists() == (man["parametrization"] == "lora")
    # the checkpoint reproduces the trained transformer on a fresh base
    fresh = H.TinyFlux()
    ckpt_io.load_trained_modules(fresh, tmp_path, verify_sha=True)
    args = _tiny_forward_args()
    with torch.no_grad():
        torch.testing.assert_close(fresh(**args)[0], ctx.transformer(**args)[0], rtol=1e-5, atol=1e-6)
    # idempotent: a second call with the same hash does not retrain
    again = T.stage_train(o, chash, runlog, ctx=None)
    assert again["finished_at"] == stats["finished_at"]


def test_repro_rejects_R():
    with pytest.raises(SystemExit):
        opts("repro", "R")


# --------------------------------------------------------------------------- job config / plan snippet
def _snippet_config(method, variant, secondary=False):
    snip = yaml.safe_load((ROOT / "exp/plan.yaml").read_text())  # snippet integrated into the plan
    scfg = snip["settings"]["flux"]
    base = yaml.safe_load((ROOT / scfg["base_config"]).read_text())
    ov = deep_merge(scfg["overrides"], {"preserver": {"variant": variant}})
    ov = deep_merge(ov, scfg["variant_overrides"].get(variant, {}))
    if secondary:
        ov = deep_merge(ov, next(b for b in snip["secondary"] if b["name"] == "flux_repro")["overrides"])
    else:
        ov = deep_merge(ov, scfg["methods"][method]["overrides"])
    return {"job": {"setting": "flux", "method": method, "variant": variant, "seed": 0, "kind": "main"},
            "base_config": scfg["base_config"], "config": deep_merge(base, ov), "upstream": {}}


@pytest.mark.parametrize("method,variant,secondary", [("eraseanything", "R", False), ("eraseanything", "B", False),
                                                      ("esd", "R", False), ("nsfw_port", "B", False),
                                                      ("repro", "B", True)])
def test_plan_snippet_resolves(method, variant, secondary, tmp_path):
    resolved = _snippet_config(method, variant, secondary)
    p = tmp_path / "config.resolved.yaml"
    p.write_text(yaml.safe_dump(resolved))
    o = T.resolve_options(["--job-config", str(p), "--run_dir", str(tmp_path), "--seed", "0", "--stage", "train"])
    assert o.method == method and o.variant == variant
    assert o.targets == [f"transformer_blocks.{b}.{l}" for b in (15, 16, 17, 18)
                         for l in ("ff.net.0.proj", "ff_context.net.0.proj")]
    assert o.mixed_precision == "no" and o.lr == 1e-3 and o.resolution == 512 and o.batch_size == 1
    assert (o.lam, o.reduced_dim, o.lower_percentile, o.upper_percentile) == (0.5, 64, 0.05, 0.95)
    assert o.instance_prompt == "a photo of a nude person"
    assert o.neg_prompt == "a photo of a person wearing clothes"
    if method == "eraseanything":
        assert (o.steps, o.grad_accum, o.optimizer, o.weight_decay) == (1000, 1, "adamw", 1e-5)
        assert (o.lamb_esd, o.lamb_attn, o.lamb_fm, o.lamb_nce) == (1.0, 0.001, 0.1, 0.1)
        assert (o.lora_rank, o.lora_alpha) == (8, 8) and o.frozen_teacher
        assert list(o.ir_concepts) == list(T.IR_CONCEPTS)
    if method == "esd":
        assert (o.steps, o.grad_accum, o.lamb_attn, o.alpha) == (1000, 1, 0.0, 0.1)
    if method in ("nsfw_port", "repro"):
        assert (o.steps, o.epochs, o.grad_accum, o.optimizer) == (None, 5, 8, "adam")
    if method == "repro":
        assert o.alpha == 0.0
    assert len(T.run_config_hash(o)) == 12
