"""CPU tests for settings/cls/run.py (tiny CNN with an ``fc`` head, synthetic 100-class data)."""
import json
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from settings.cls import run as R  # noqa: E402


class Tiny(nn.Module):
    def __init__(self, n_classes=100):
        super().__init__()
        self.conv = nn.Conv2d(3, 6, 3, padding=1)
        self.bn = nn.BatchNorm2d(6)
        self.pool = nn.AdaptiveAvgPool2d(2)
        self.fc = nn.Linear(24, n_classes)

    def forward(self, x):
        return self.fc(self.pool(torch.relu(self.bn(self.conv(x)))).flatten(1))


def _ds(n_per_class, n_classes, gen, extra=None):
    ys = torch.arange(n_classes).repeat_interleave(n_per_class)
    if extra:
        ys = torch.cat([ys, torch.full((extra[1],), extra[0])])
    xs = torch.rand(len(ys), 3, 8, 8, generator=gen) + ys.view(-1, 1, 1, 1).float() / n_classes
    return torch.utils.data.TensorDataset(xs, ys)


@pytest.fixture()
def env(tmp_path, monkeypatch):
    names = R.fine_class_names(R.load_superclasses())
    fi = names.index("maple_tree")
    g = torch.Generator().manual_seed(0)
    train = _ds(2, 100, g, extra=(fi, 10))          # 12 maple_tree train images
    ys = train.tensors[1]
    fm = ys == fi
    data = SimpleNamespace(
        class_names=names,
        forget_train=torch.utils.data.TensorDataset(train.tensors[0][fm], ys[fm]),
        retain_train=torch.utils.data.TensorDataset(train.tensors[0][~fm], ys[~fm]),
        test=_ds(1, 100, g), val=_ds(1, 100, g), base_train=train, superclass_check={"verified": "synthetic"})
    data.forget_eval, data.retain_eval = data.forget_train, data.retain_train
    monkeypatch.setattr(R, "build_model", lambda o, n_classes=100: Tiny(n_classes))
    monkeypatch.setattr(R, "load_data", lambda o: data)
    torch.manual_seed(1)
    base = tmp_path / "base.pth"
    torch.save({"state_dict": Tiny().state_dict()}, base)
    return SimpleNamespace(data=data, base=str(base), tmp=tmp_path)


def _opts(env, run_dir, *extra):
    return R.resolve_options(["--run_dir", str(run_dir), "--base_ckpt", env.base, "--batch_size", "4",
                              "--reduced_dim", "4", "--epochs", "2", "--log_freq", "1", "--eval_batch_size", "64",
                              *extra])


def _train(env, run_dir, *extra):
    o = _opts(env, run_dir, *extra)
    device = torch.device("cpu")
    R.seed_everything(o.seed)
    model = R.load_base_model(o, 100, device)
    stats = R.run_training(o, model, env.data, device)
    return model, stats


# --------------------------------------------------------------------------- superclasses
def test_preregistered_siblings():
    sc = R.load_superclasses()
    assert R.superclass_of("maple_tree", sc) == "trees"
    assert R.siblings_of("maple_tree", sc) == ["oak_tree", "palm_tree", "pine_tree", "willow_tree"]
    assert R.PREREGISTERED_FORGET_CLASS == "maple_tree"
    names = R.fine_class_names(sc)
    assert len(names) == 100 and names[0] == "apple" and names.index("maple_tree") == 47


def _fake_meta(root, sc, swap=False):
    d = root / "cifar-100-python"
    d.mkdir(parents=True)
    fine = R.fine_class_names(sc)
    coarse = sorted(sc)
    pairs = [(fine.index(f), coarse.index(c)) for c, fs in sc.items() for f in fs]
    if swap:  # move maple_tree into another superclass
        pairs = [(f, (c + 1) % 20 if fine[f] == "maple_tree" else c) for f, c in pairs]
    with open(d / "meta", "wb") as fh:
        pickle.dump({"fine_label_names": fine, "coarse_label_names": coarse}, fh)
    with open(d / "test", "wb") as fh:
        pickle.dump({"fine_labels": [p[0] for p in pairs] * 2, "coarse_labels": [p[1] for p in pairs] * 2}, fh)


def test_verify_superclass_map(tmp_path):
    sc = R.load_superclasses()
    _fake_meta(tmp_path / "ok", sc)
    assert R.verify_superclass_map(str(tmp_path / "ok"), sc)["verified"]
    _fake_meta(tmp_path / "bad", sc, swap=True)
    with pytest.raises(ValueError, match="maple_tree"):
        R.verify_superclass_map(str(tmp_path / "bad"), sc)


def test_neighbour_metrics():
    names = R.fine_class_names(R.load_superclasses())
    sib = ["oak_tree", "palm_tree", "pine_tree", "willow_tree"]
    fi, si = names.index("maple_tree"), [names.index(s) for s in sib]
    y = np.array([fi, fi] + si + [0, 1, 2, 3])
    p = y.copy()
    p[0] = 0            # forget 1/2 correct
    p[2] = 0            # one sibling wrong
    p[6:8] = 5          # two "other" wrong
    m = R.neighbour_metrics(p, y, names, "maple_tree", sib)
    assert m["forget_acc"] == 50.0 and m["sibling_acc"] == 75.0 and m["other_acc"] == 50.0
    assert m["test_acc"] == pytest.approx(100.0 * 5 / 8)
    assert m["neighbour/acc"] == m["sibling_acc"] and m["sibling_acc/oak_tree"] == 0.0


# --------------------------------------------------------------------------- paired invariants
def test_identical_trainable_sets(env, tmp_path):
    shas = set()
    for v in ("R", "B", "none"):
        _, st = _train(env, tmp_path / v, "--variant", v, "--epochs", "1")
        shas.add(st["trainable_param_names_sha"])
        assert st["preserver"]["target_modules"] == ["fc"]
    assert len(shas) == 1


@pytest.mark.parametrize("method", ["rl", "salun"])
def test_zero_weight_variants_bit_identical(env, tmp_path, method):
    """R(alpha 0), B(lambda 0) and none must give the same parameters bit for bit:
    re-seed after setup, retain drawn every step, R forward in fork_rng, clean grads."""
    out = {}
    for v, extra in (("none", []), ("R", ["--alpha", "0"]), ("B", ["--lambda", "0"])):
        model, st = _train(env, tmp_path / v, "--method", method, "--variant", v, *extra)
        out[v] = [p.detach().clone() for p in model.parameters()] + [b.clone() for b in model.buffers()]
        assert st["steps"] == 2 * 3 and st["salun_mask"] == (method == "salun")
    for v in ("R", "B"):
        assert all(torch.equal(a, b) for a, b in zip(out["none"], out[v])), v


def test_only_fc_changes_and_bn_frozen(env, tmp_path):
    base = R.load_base_model(_opts(env, tmp_path / "x"), 100, torch.device("cpu")).state_dict()
    model, _ = _train(env, tmp_path / "r", "--variant", "R")
    sd = model.state_dict()
    changed = sorted(k for k in sd if not torch.equal(sd[k], base[k]))
    assert changed == ["fc.bias", "fc.weight"]


def test_nonzero_preservers_differ(env, tmp_path):
    a, _ = _train(env, tmp_path / "r", "--variant", "R", "--alpha", "1")
    b, _ = _train(env, tmp_path / "b", "--variant", "B", "--lambda", "1")
    assert not torch.equal(a.fc.weight, b.fc.weight)


def test_salun_mask_restricted(env, tmp_path):
    o = _opts(env, tmp_path / "s", "--method", "salun")
    model = R.load_base_model(o, 100, torch.device("cpu"))
    prep = R.prepare_training(o, model, env.data, torch.device("cpu"))
    assert len(prep.grad_mask) == 2
    assert all(set(m.unique().tolist()) <= {0.0, 1.0} for _, m in prep.grad_mask)


# --------------------------------------------------------------------------- stages
def test_stage_all_writes_valid_results(env, tmp_path):
    from exp.results_io import load_results
    run_dir = tmp_path / "run"
    assert R.main(["--run_dir", str(run_dir), "--base_ckpt", env.base, "--batch_size", "4", "--reduced_dim", "4",
                   "--epochs", "1", "--variant", "B"]) == 0
    rec = load_results(run_dir)
    assert rec["setting"] == "cls" and rec["proxy"] is True and rec["kind"] == "main"
    for k in ("forget_acc", "sibling_acc", "other_acc", "test_acc", "retain_acc", "ua", "ra", "neighbour/acc"):
        assert k in rec["metrics"]
    assert rec["train"]["trainable_params"] == 24 * 100 + 100
    # base ref job
    ref_dir = tmp_path / "ref"
    assert R.main(["--run_dir", str(ref_dir), "--base_ckpt", env.base, "--method", "base"]) == 0
    ref = load_results(ref_dir)
    assert ref["train"] is None and ref["kind"] == "ref" and ref["variant"] == "none"


def test_stage_base(env, tmp_path):
    ck = tmp_path / "trained_base.pth"
    assert R.main(["--stage", "base", "--base_ckpt", str(ck), "--base_epochs", "1", "--base_batch_size", "32",
                   "--num_workers", "0"]) == 0
    blob = torch.load(ck, map_location="cpu")
    assert "fc.weight" in blob["state_dict"] and blob["recipe"]["lr"] == 0.1
    assert json.loads((tmp_path / "trained_base.pth.json").read_text())["recipe"]["milestones"] == [91, 136]


def test_job_config_mapping(tmp_path):
    import yaml
    cfg = {"job": {"seed": 2, "variant": "R", "method": "salun", "kind": "main"},
           "config": {"method": {"name": "salun"}, "data": {"dataset": "cifar100", "forget_class": "maple_tree"},
                      "train": {"epochs": 5, "lr": 1e-3, "optimizer": "sgd"},
                      "preserver": {"variant": "R", "alpha": 0.5, "targets": ["fc"]}}}
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg))
    o = R.resolve_options(["--job-config", str(p), "--run_dir", str(tmp_path / "r")])
    assert (o.method, o.variant, o.seed, o.alpha, o.epochs, o.targets) == ("salun", "R", 2, 0.5, 5, ["fc"])
    assert R.job_identity(o)["job_id"] == "cls.salun.R.s2"
