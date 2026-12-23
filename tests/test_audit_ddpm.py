"""AUDIT.md regression tests, DDPM path (classes 1, 2, 3, 9, 10). Fixture: tests/test_settings_ddpm.py."""
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from audit_helpers import FrozenGradAudit, assert_epochs_cover, tensor_key  # noqa: E402
from test_settings_ddpm import ROOT, _opts, env  # noqa: E402,F401


@pytest.mark.parametrize("variant", ["R", "B"])
def test_audit_c1_ddpm_frozen_grads_none_and_clip_trainable(env, tmp_path, monkeypatch, variant):
    """Class 1 (D14): no frozen grad enters a backward non-None; clip covers exactly the trainable set."""
    R = env["R"]
    o = _opts(env, tmp_path, "--variant", variant, "--n_iters", "3")
    assert o.grad_mode == "clean"
    ctx = R.build_context(o)
    prep = R.prepare_training(o, ctx)
    audit = FrozenGradAudit(ctx.model, prep.trainable, monkeypatch)
    R.unlearn_steps(ctx.model, prep.preserver, prep.optimizer, prep.criteria, prep.forget_iter, prep.retain_iter,
                    0, 3, ctx.num_timesteps, ctx.betas, ctx.device, ctx.runner_config,
                    ctx.runner_config.optim.grad_clip, draw_retain=o.draw_retain, grad_mode=o.grad_mode)
    assert audit.n_backward_hits > 0
    audit.check(require_clip=True)


def test_audit_c2_ddpm_shuffled_epochs_cover_dataset(env, tmp_path):
    """Class 2 (D22): forget / retain iterators run shuffled epochs over every sample (no first-batch loop);
    the real get_forget_dataset builds shuffle=True loaders."""
    import inspect
    import sys
    R = env["R"]
    src = inspect.getsource(sys.modules["datasets"].get_forget_dataset)
    assert src.count("shuffle=True") == 2
    o = _opts(env, tmp_path, "--variant", "B", "--n_iters", "1")
    ctx = R.build_context(o)
    prep = R.prepare_training(o, ctx)
    for it, n in ((prep.forget_iter, 8), (prep.retain_iter, 24)):
        batches = [[tensor_key(x) for x in next(it)[0]] for _ in range(3 * n // 4)]
        assert_epochs_cover(batches, n, 4)


def test_audit_c3_c10_ddpm_setup_conditioning_and_retain_data(env, tmp_path, monkeypatch):
    """Class 3: B's forget batches are conditioned on the forget label only, retain batches never on it.
    Class 10: B's bounds, P's keys and R's retain batches come from the same retain dataset."""
    R = env["R"]
    from barrier_plugin import preservers as PR
    seen_ds = {}
    for cls in (PR.BarrierLoss, PR.PointwiseKeyLoss):
        real = cls.setup

        def spy(self, model, forget_dl, retain_dl, *a, _real=real, **k):
            seen_ds[type(self).__name__] = (forget_dl.dataset, retain_dl.dataset)
            return _real(self, model, forget_dl, retain_dl, *a, **k)
        monkeypatch.setattr(cls, "setup", spy)
    labels = []
    o = _opts(env, tmp_path / "B", "--variant", "B", "--n_iters", "1")
    ctx = R.build_context(o)
    h = ctx.model.module.register_forward_pre_hook(lambda m, args: labels.append(args[2].detach().clone()))
    R.prepare_training(o, ctx)
    h.remove()
    assert labels
    kinds = {("forget" if bool((y == 0).all()) else "retain" if bool((y != 0).all()) else "mixed") for y in labels}
    assert kinds == {"forget", "retain"}, kinds
    po = _opts(env, tmp_path / "P", "--variant", "P", "--n_iters", "1")
    R.prepare_training(po, R.build_context(po))
    ro = _opts(env, tmp_path / "R", "--variant", "R", "--n_iters", "1")
    rctx = R.build_context(ro)
    spied = {}
    real_cycle = env["D"].cycle
    monkeypatch.setattr(env["D"], "cycle", lambda dl: (spied.setdefault(len(spied), dl), real_cycle(dl))[1])
    R.prepare_training(ro, rctx)

    def ds_hash(ds):
        return tensor_key(torch.stack([ds[i][0] for i in range(len(ds))]))
    r_retain = ds_hash(spied[1].dataset)                    # prepare_training: cycle(forget), cycle(retain)
    assert spied[1] is rctx.remain_loader
    assert ds_hash(seen_ds["BarrierLoss"][1]) == ds_hash(seen_ds["PointwiseKeyLoss"][1]) == r_retain
    assert ds_hash(seen_ds["BarrierLoss"][0]) != r_retain


def test_audit_c10_ddpm_class_indices():
    """Class 10: airplane = label 0 everywhere; it never enters the FID items or the FID reference."""
    from exp.registry import expand
    from settings.ddpm import run as R
    assert R.CIFAR10_CLASSES[0] == "airplane"
    src = (ROOT / "DDPM" / "save_base_dataset.py").read_text()
    assert "*except* from this class label" in src and "_without_label_" in src
    for j in expand():
        if j.setting == "ddpm" and "train" in j.stages:
            assert j.resolved["config"]["data"]["forget_label"] == 0, j.job_id
    o = R.SimpleNamespace(label_to_forget=0, eval_seed=1234)
    assert {c for k, c, s in R.eval_items(o) if k == "fid"} == set(range(1, 10))
    assert {c for k, c, s in R.eval_items(o) if k == "clf"} == set(range(10))


def test_audit_c9_ddpm_merge_fails_when_eval_weights_differ(env, tmp_path, monkeypatch):
    """Class 9: train.json final_ckpt_sha256 == eval model_weights_sha256 (in results.json); the merge refuses
    a run whose evaluated checkpoint is not the trained one; trained and base outputs differ."""
    R = env["R"]
    import pipeline
    monkeypatch.setattr(pipeline, "classifier_eval", lambda *a, **k: {"classifier/acc_forgotten": 0.5})
    monkeypatch.setattr(pipeline, "classifier_eval_remaining",
                        lambda *a, **k: (0.5, {f"classifier/acc_class_{c}": 0.5 for c in range(1, 10)}))
    import settings.eval.fid_backend as fb
    monkeypatch.setattr(fb, "compute_fid", lambda *a, **k: {
        "fid": 1.0, "n_samples": 9, "n_ref": 9, "backend": "test", "tf32": False})
    rd = tmp_path / "run"
    argv = ["--base_config", env["pipe_cfg"], "--run_dir", str(rd), "--batch_size", "4", "--reduced_dim", "8",
            "--method", "rl", "--variant", "B", "--n_iters", "2", "--eval_n_clf", "1", "--eval_n_fid", "1"]
    assert R.main(argv) == 0
    from exp.results_io import load_results
    rec = load_results(rd)
    assert rec["eval"]["model_weights_sha256"] == rec["train"]["final_ckpt_sha256"]
    trained = torch.load(rd / "ckpts" / "ckpt.pth", map_location="cpu")[0]
    base = torch.load(Path(env["base"]) / "ckpts" / "ckpt.pth", map_location="cpu")[0]
    _, rc, _ = R.eval_runner(R.resolve_options(argv))
    m1, m2 = (torch.nn.DataParallel(env["D"].Conditional_Model(rc)) for _ in range(2))
    m1.load_state_dict(trained)
    m2.load_state_dict(base)
    x = torch.randn(2, 3, 8, 8, generator=torch.Generator().manual_seed(0))
    t, y = torch.tensor([3.0, 7.0]), torch.tensor([0, 0])
    with torch.no_grad():
        assert not torch.equal(m1.eval()(x, t, y, mode="train"), m2.eval()(x, t, y, mode="train"))
    tj = json.loads((rd / "train.json").read_text())
    tj["final_ckpt_sha256"] = "0" * 64
    tj["final_ckpt_sha256_by_dtype"] = {"float32": "0" * 64}
    (rd / "train.json").write_text(json.dumps(tj))
    with pytest.raises(SystemExit, match="trained checkpoint"):
        R.main(argv + ["--stage", "merge"])
