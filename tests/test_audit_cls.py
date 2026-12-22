"""AUDIT.md regression tests, CLS path (classes 1, 2, 9, 10). Fixture: tests/test_settings_cls.py."""
import json

import pytest

torch = pytest.importorskip("torch")

from audit_helpers import FrozenGradAudit, assert_epochs_cover, tensor_key  # noqa: E402
from test_settings_cls import R, _opts, env  # noqa: E402,F401


@pytest.mark.parametrize("variant", ["R", "B"])
def test_audit_c1_cls_frozen_grads_none(env, tmp_path, monkeypatch, variant):
    """Class 1: grads of non-trainable params are None after each step (CLS never clips)."""
    o = _opts(env, tmp_path, "--variant", variant)
    dev = torch.device("cpu")
    model = R.load_base_model(o, 100, dev)
    prep = R.prepare_training(o, model, env.data, dev)
    audit = FrozenGradAudit(model, prep.trainable, monkeypatch)
    R.unlearn_steps(model, prep.preserver, prep.optimizer, prep.forget_iter, prep.retain_iter, 4, 100, dev,
                    draw_retain=o.draw_retain, bn_mode=o.bn_mode)
    assert audit.n_backward_hits > 0
    audit.check()


def test_audit_c2_c10_cls_shuffled_epochs_and_shared_retain(env, tmp_path, monkeypatch):
    """Class 2: shuffled epochs over the whole forget / retain sets. Class 10: B's bounds, P's keys and R's
    retain batches use the same retain set, which holds no forget-class sample."""
    from barrier_plugin import preservers as PR
    seen = {}
    for cls in (PR.BarrierLoss, PR.PointwiseKeyLoss, PR.RetainLoss):
        real = cls.setup

        def spy(self, model, forget_dl, retain_dl, *a, _real=real, **k):
            seen[type(self).__name__] = retain_dl
            return _real(self, model, forget_dl, retain_dl, *a, **k)
        monkeypatch.setattr(cls, "setup", spy)
    dev = torch.device("cpu")
    for v in ("R", "P", "B"):
        o = _opts(env, tmp_path / v, "--variant", v)
        prep = R.prepare_training(o, R.load_base_model(o, 100, dev), env.data, dev)
        if v == "B":
            for it, ds in ((prep.forget_iter, env.data.forget_train), (prep.retain_iter, env.data.retain_train)):
                n = len(ds)
                batches = [[tensor_key(x) for x in next(it)[0]] for _ in range(2 * -(-n // 4) + 1)]
                if n % 4 == 0:
                    assert_epochs_cover(batches, n, 4)
                else:
                    assert len({k for b in batches for k in b}) == n
    assert {k: v.dataset for k, v in seen.items()} == {k: env.data.retain_train for k in seen}
    assert set(seen) == {"BarrierLoss", "PointwiseKeyLoss", "RetainLoss"}
    fi = R.fine_class_names(R.load_superclasses()).index("maple_tree")
    assert R.data_index("maple_tree") == fi
    marked = R.SimpleNamespace(data=torch.arange(6), targets=torch.tensor([3, -fi - 1, 5, -fi - 1, 0, 2]))
    import copy

    class DS:
        def __init__(self):
            self.data, self.targets = copy.deepcopy(marked.data), copy.deepcopy(marked.targets)
    forget, retain = R._split_marked(DS())
    assert (forget.targets == fi).all() and (retain.targets != fi).all() and len(forget.targets) == 2


def test_audit_c9_cls_merge_fails_when_eval_weights_differ(env, tmp_path):
    """Class 9: results.json carries model_weights_sha256 == final_ckpt_sha256; a mismatch fails the merge;
    the unlearned checkpoint predicts differently from the base model."""
    from exp.results_io import load_results
    rd = tmp_path / "run"
    argv = ["--run_dir", str(rd), "--base_ckpt", env.base, "--batch_size", "4", "--reduced_dim", "4",
            "--epochs", "1", "--variant", "B", "--lr", "0.5"]
    assert R.main(argv) == 0
    rec = load_results(rd)
    assert rec["eval"]["model_weights_sha256"] == rec["train"]["final_ckpt_sha256"]
    ref = tmp_path / "ref"
    assert R.main(["--run_dir", str(ref), "--base_ckpt", env.base, "--method", "base"]) == 0
    assert load_results(ref)["eval"]["model_weights_sha256"] != rec["eval"]["model_weights_sha256"]
    o = _opts(env, rd)
    trained = R.build_model(o)
    trained.load_state_dict(torch.load(rd / "ckpts" / "ckpt.pth")["state_dict"])
    base = R.load_base_model(o, 100, torch.device("cpu"))
    x = env.data.test.tensors[0][:16]
    assert not torch.equal(trained.eval()(x), base.eval()(x))
    tj = json.loads((rd / "train.json").read_text())
    tj["final_ckpt_sha256"] = tj["final_ckpt_sha256_by_dtype"]["float32"] = "f" * 64
    (rd / "train.json").write_text(json.dumps(tj))
    with pytest.raises(SystemExit, match="trained checkpoint"):
        R.main(argv + ["--stage", "merge"])
