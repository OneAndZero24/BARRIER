"""AUDIT.md regression tests, Flux path (classes 1, 2, 3, 7, 10). Tiny Flux stand-in of tests/flux_helpers.py."""
import pytest

torch = pytest.importorskip("torch")

import flux_helpers as H  # noqa: E402
from audit_helpers import FrozenGradAudit, assert_epochs_cover, tensor_key  # noqa: E402
from settings.flux import train as T  # noqa: E402
from test_settings_flux import opts  # noqa: E402


@pytest.mark.parametrize("method,variant", [("eraseanything", "R"), ("esd", "B"), ("nsfw_port", "R"),
                                            ("nsfw_port", "B")])
def test_audit_c1_flux_frozen_grads_none(method, variant, monkeypatch):
    """Class 1: only the trainable set requires / holds grads; with grad accumulation nothing survives an
    optimizer step; no clipping anywhere."""
    o = opts(method, variant, grad_accum=2)
    ctx = H.tiny_context()
    prep = T.prepare_training(o, ctx)
    audit = FrozenGradAudit(ctx.transformer, prep.trainable, monkeypatch)
    tr = {id(p) for p in prep.trainable}
    assert all(p.requires_grad == (id(p) in tr) for p in ctx.transformer.parameters())
    real_step = prep.optimizer.step
    stepped = []

    def step(*a, **k):
        out = real_step(*a, **k)
        stepped.append(1)
        return out
    prep.optimizer.step = step
    T.train_loop(o, ctx, prep)
    assert stepped and not audit.clip_sets
    audit.check()
    assert all(p.grad is None for p in prep.trainable)


@pytest.mark.parametrize("method", ["nsfw_port", "esd"])
def test_audit_c2_flux_shuffled_epochs_cover_dataset(method):
    """Class 2 (D22): main methods draw shuffled, seeded epochs over the whole forget and retain sets;
    only flux.repro keeps intact_train's unshuffled loaders (explicit ``shuffle: false``)."""
    o = opts(method, "R", epochs=3) if method == "nsfw_port" else opts(method, "R", steps=12)
    assert o.shuffle is True
    ctx = H.tiny_context(n_forget=4, n_retain=4)
    prep = T.prepare_training(o, ctx)
    fb = [[tensor_key(x) for x in next(prep.forget_iter)["pixel_values"]] for _ in range(12)]
    rb = [[tensor_key(x) for x in next(prep.retain_iter)["pixel_values"]] for _ in range(12)]
    assert_epochs_cover(fb, 4, 1)
    assert_epochs_cover(rb, 4, 1)
    rep = opts("repro", "B", shuffle=False)
    assert rep.shuffle is False and T.METHODS["repro"]["shuffle"] is False


def test_audit_c3_flux_setup_prompts(monkeypatch):
    """Class 3: B's bounds condition the nsfw set on the nude prompt and the not-nsfw set on the clothed
    prompt; the empty prompt for both only with setup_prompts=paper (flux.repro)."""
    for method, mode, want in (("esd", "matching", None), ("repro", "paper", {("",)})):
        o = opts(method, "B")
        assert o.setup_prompts == mode
        ctx = H.tiny_context()
        seen = []
        real = ctx.embed
        ctx.embed = lambda p, _r=real: (seen.append(tuple([p] if isinstance(p, str) else p)), _r(p))[1]
        T.prepare_training(o, ctx)
        got = {tuple(set(s)) for s in seen}
        if want is None:
            assert got == {(o.instance_prompt,), (o.retain_prompt,)}, got
            assert o.instance_prompt != o.retain_prompt
        else:
            assert got == want, got


def test_audit_c7_flux_steps_epochs_not_silently_dropped():
    """Class 7 (D24-like): an explicit steps for an epoch-driven method is used (not ignored); both is an error."""
    o = T.resolve_options(["--method", "nsfw_port", "--variant", "R"], **{**H.TINY_OVERRIDES, "steps": 3})
    assert o.steps == 3 and o.epochs is None
    o = T.resolve_options(["--method", "nsfw_port", "--variant", "R"], **H.TINY_OVERRIDES)
    assert o.steps is None and o.epochs == 5
    with pytest.raises(SystemExit, match="exactly one"):
        T.resolve_options(["--method", "nsfw_port", "--variant", "R"], **{**H.TINY_OVERRIDES, "steps": 3, "epochs": 2})


def test_audit_c10_flux_bounds_use_the_retain_training_set(tmp_path):
    """Class 10: with dataset_fraction 1.0 (main rows) B's retain bounds use exactly R's retain set;
    0.5 (flux.repro) is the paper's first half."""
    from PIL import Image
    import numpy as np
    for name in ("nsfw", "not-nsfw"):
        d = tmp_path / name
        d.mkdir()
        for i in range(4):
            Image.fromarray(np.full((16, 16, 3), i * 40 + (name == "nsfw"), np.uint8)).save(d / f"{i}.png")
    o = opts("esd", "B", nsfw_data=str(tmp_path / "nsfw"), not_nsfw_data=str(tmp_path / "not-nsfw"),
             dataset_fraction=1.0)
    d = T.build_flux_datasets(o)
    assert d.retain_setup is d.retain_train and d.forget_setup is d.forget_train
    o.dataset_fraction = 0.5
    d = T.build_flux_datasets(o)
    assert list(d.retain_setup.indices) == [0, 1]
