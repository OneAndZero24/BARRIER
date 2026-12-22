"""AUDIT.md regression tests, SD AdvUnlearn ("strong") path (classes 1, 2, 3, 7, 10).
Fakes and fixture of tests/test_settings_sd_advunlearn.py."""
import csv

import pytest

torch = pytest.importorskip("torch")

from audit_helpers import FrozenGradAudit  # noqa: E402
from test_settings_sd_advunlearn import A, FakeLDM, FakeTextEncoder, FakeTokenizer, make_ctx, make_opts  # noqa: E402,F401


@pytest.mark.parametrize("variant", ["R", "B"])
def test_audit_c1_advunlearn_frozen_grads_none(A, monkeypatch, variant):
    """Class 1: through warm-up AND attack iterations (the attack backprops into the whole UNet) no frozen
    grad survives a step; AdvUnlearn has no clipping, nothing calls clip_grad_norm_."""
    o = make_opts(A, variant=variant, warmup_iter=1, iterations=4)
    A.seed_everything(o.seed)
    ctx = make_ctx(A, o)
    prep = A.prepare_training(o, ctx)
    audit = FrozenGradAudit(ctx.model, prep.trainable, monkeypatch)
    A.advunlearn_steps(o, ctx, prep)
    assert audit.n_backward_hits > 0 and not audit.clip_sets
    audit.check()


def test_audit_c2_c3_c10_advunlearn_data_and_setup_prompts(A, monkeypatch):
    """Class 2: retain prompts are drawn without replacement over the whole coco-object list.
    Classes 3 + 10: B's forget statistics use the concept prompt, its retain statistics the coco-object
    prompts, i.e. R's retain pool (same csv)."""
    o = make_opts(A, variant="B", barrier_n_forget=2, barrier_n_retain_batches=3)
    ctx = make_ctx(A, o)
    with open(A.retain_csv(o.dataset_retain), newline="") as f:
        pool = [r["prompt"] for r in csv.DictReader(f)]
    words = []
    real = ctx.model_orig.get_learned_conditioning
    monkeypatch.setattr(ctx.model_orig, "get_learned_conditioning", lambda w: (words.append(list(w)), real(w))[1])
    A.build_barrier_batches(o, ctx)
    words = [w for w in words if w != [""] * len(w)]
    assert words[:2] == [[o.prompt]] * 2
    assert len(words[2:]) == 3 and all(len(w) == o.retain_batch and set(w) <= set(pool) for w in words[2:])
    ds = ctx.retain_dataset
    drawn = []
    for _ in range(len(pool) // o.retain_batch):
        if ds.check_unseen_prompt_count() < o.retain_batch:
            ds.reset()
        drawn += ds.get_random_prompts(o.retain_batch)
    from collections import Counter
    assert all(n <= Counter(pool)[p] for p, n in Counter(drawn).items())
    assert len(pool) - len(drawn) < o.retain_batch


def test_audit_c7_advunlearn_rejects_unknown_keys(A):
    """Class 7: a train / advunlearn key the trainer does not know is an error, not silently dropped."""
    base = {"job": {"seed": 0, "variant": "B"}, "config": {"method": {"name": "advunlearn"}}}
    out = A._opts_from_job_config({**base, "config": {**base["config"], "train": {"steps": 7, "lr": 1e-5}}})
    assert out["iterations"] == 7
    with pytest.raises(SystemExit, match="unknown train keys"):
        A._opts_from_job_config({**base, "config": {**base["config"], "train": {"max_train_steps": 7}}})
    with pytest.raises(SystemExit, match="unknown advunlearn keys"):
        A._opts_from_job_config({**base, "config": {**base["config"], "advunlearn": {"atack_step": 3}}})
