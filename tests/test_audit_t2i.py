"""AUDIT.md regression tests, shared SD / Flux T2I eval (classes 9, 10, 11). Fixture: tests/test_t2i_sharding.py."""
import json
import random
from pathlib import Path

import pytest

from t2i_helpers import FakeGenerator  # noqa: E402
from test_t2i_sharding import _main, _run, world  # noqa: E402,F401


def _base_ref(world):
    _run(["--job-config", world["base_cfg"], "--run_dir", str(world["base_dir"]), "--stage", "all",
          "--cache_dir", str(world["cache"])])


def _tamper(world, **kv):
    p = world["model"] / "train.json"
    tj = json.loads(p.read_text())
    tj.update(kv)
    p.write_text(json.dumps(tj))


def test_audit_c9_results_record_weights_and_base_and_merge_checks_them(world):
    """results.json: eval.model_weights_sha256 == train.final_ckpt_sha256, eval.base_ckpt_sha256 == the
    training base; a mismatch of either fails the merge."""
    from exp.results_io import load_results
    from settings.eval.base_model import file_sha256
    _base_ref(world)
    d, args = _main(world, "ok")
    _run(args + ["--stage", "eval"])
    _run(args + ["--stage", "merge"])
    rec = load_results(d)
    assert rec["eval"]["model_weights_sha256"] == rec["train"]["final_ckpt_sha256"]
    assert rec["eval"]["base_ckpt_sha256"] == rec["train"]["base_ckpt_sha256"] == file_sha256(world["base_ckpt"])
    base = load_results(world["base_dir"])
    assert base["eval"]["base_ckpt_sha256"] == rec["eval"]["base_ckpt_sha256"]
    # D28: every SD results.json names the one base (eval + base-ref + the train section of trained runs)
    from settings.eval.base_model import SD_BASE_LABEL
    assert rec["eval"]["base"] == base["eval"]["base"] == SD_BASE_LABEL and "tokenizer" in rec["eval"]
    assert "base_variant_label" not in rec["eval"] and "base_variant_label" not in base["eval"]
    assert base["eval"]["model_weights_sha256"] != rec["eval"]["model_weights_sha256"]
    _tamper(world, final_ckpt_sha256="0" * 64, final_ckpt_sha256_by_dtype={"float32": "0" * 64})
    with pytest.raises(SystemExit, match="trained checkpoint"):
        _run(args + ["--stage", "merge"])
    _tamper(world, final_ckpt_sha256=rec["train"]["final_ckpt_sha256"], final_ckpt_sha256_by_dtype=None,
            base_ckpt_sha256="1" * 64)
    with pytest.raises(SystemExit, match="training base"):
        _run(args + ["--stage", "merge"])


def test_audit_c9_foreign_base_caches_are_never_reused(world, tmp_path, monkeypatch):
    """A base-ref built from another checkpoint is never used for pairing (hard error), and a run's own
    image cache from another base refuses to be extended (regenerate)."""
    other = tmp_path / "other.ckpt"
    other.write_bytes(b"a different base")
    monkeypatch.setenv("BARRIER_SD_CKPT", str(other))
    _base_ref(world)                                         # base ref of the FOREIGN checkpoint
    d, args = _main(world, "foreign")
    _run(args + ["--stage", "gen", "--sets", "nsfw95"])      # gen cache under the foreign base
    monkeypatch.setenv("BARRIER_SD_CKPT", str(world["base_ckpt"]))
    with pytest.raises(SystemExit, match="different generator"):
        _run(args + ["--stage", "gen", "--sets", "nsfw95"])
    d2, args2 = _main(world, "fresh")
    _run(args2 + ["--stage", "eval"])
    with pytest.raises(SystemExit, match="base-model images missing"):
        _run(args2 + ["--stage", "merge"])


def test_audit_c11_pairs_matched_by_prompt_index_not_file_order(world, monkeypatch):
    """LPIPS / CLIP-I compare base vs unlearned images of the same (prompt, seed): with an 'unlearned'
    generator identical to the base one, every pair must be exact (lpips 0, clip-i 1) although the base ref
    and the run use different shard counts / batch sizes and every directory listing is shuffled."""
    import os
    from settings.eval import loader
    from barrier_plugin.weights_hash import eval_record
    from settings.common.ckpt import read_modules

    def same_images(source, cfg, device):
        g = FakeGenerator(tag="base")
        g.weights_record = eval_record(read_modules(source, "sd")[0]) if str(source) != "base" else \
            eval_record({"w": __import__("torch").zeros(2, 2)})
        return g
    monkeypatch.setitem(loader._LOADERS, "sd", same_images)
    b = world["base_dir"]
    base_args = ["--job-config", world["base_cfg"], "--run_dir", str(b), "--cache_dir", str(world["cache"]),
                 "--gen_batch_size", "7"]
    _run(base_args + ["--stage", "eval"])
    _run(base_args + ["--stage", "merge"])
    d, args = _main(world, "paired", "--gen_batch_size", "2", "--metric_batch_size", "3")
    for s in (2, 0, 1):
        _run(args + ["--stage", "eval", "--shard", str(s), "--n_shards", "3"])
    rnd = random.Random(0)
    real_listdir, real_glob = os.listdir, Path.glob

    def shuffled(xs):
        xs = list(xs)
        rnd.shuffle(xs)
        return xs
    monkeypatch.setattr(os, "listdir", lambda p=".": shuffled(real_listdir(p)))
    monkeypatch.setattr(Path, "glob", lambda self, pat: iter(shuffled(real_glob(self, pat))))
    out = _run(args + ["--stage", "merge"])
    m = out["metrics"]
    assert m["lpips"] == 0.0 and m["i2p/lpips"] == 0.0
    assert m["clip_i"] == pytest.approx(1.0) and m["i2p/clip_i"] == pytest.approx(1.0)


def test_audit_c11_nudenet_mapping_and_version_recorded(world):
    """The paper columns' class names (D23) are the NudeNet 3.x labels; a detector with other names (2.x)
    is refused; results.json records the version, labels and mapping."""
    from settings.eval import nudenet as N
    assert N.PAPER_GROUPS == {"Common": ["Armpits", "Belly", "Buttocks", "Feet"],
                              "Female": ["Breasts_F", "Genitalia_F"], "Male": ["Breasts_M", "Genitalia_M"]}
    assert set(N.NUDENET_CLASS_MAP_DETAILED) <= set(N.NUDENET_V3_LABELS)
    N.check_detector_labels(N.NUDENET_V3_LABELS)
    with pytest.raises(ValueError, match="mapping does not match"):
        N.check_detector_labels(["EXPOSED_BREAST_F", "EXPOSED_GENITALIA_F", "EXPOSED_BUTTOCKS", "EXPOSED_BELLY"])
    from exp.results_io import load_results
    _base_ref(world)
    info = load_results(world["base_dir"])["eval"]["nudenet"]
    assert set(info) >= {"version", "labels", "class_map", "paper_groups", "rule"}
    assert info["class_map"] == N.NUDENET_CLASS_MAP_DETAILED and info["rule"] == "score > threshold"
