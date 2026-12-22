import json

import pytest
import yaml

from exp import runs
from exp.registry import expand, load_plan
from exp.results_io import InvalidResults, load_results, write_results
from exp.schema import validate

from exp_helpers import make_record, write_run


@pytest.fixture(scope="module")
def job():
    return {j.job_id: j for j in expand(load_plan())}["ddpm.rl.B.s0"]


def test_config_hash_stable_and_order_independent():
    a = {"b": 1, "a": {"y": [1, 2], "x": 0.5}}
    b = {"a": {"x": 0.5, "y": [1, 2]}, "b": 1}
    assert runs.config_hash(a) == runs.config_hash(b)
    assert len(runs.config_hash(a)) == 12 and all(c in "0123456789abcdef" for c in runs.config_hash(a))
    assert runs.canonical_json(a) == '{"a":{"x":0.5,"y":[1,2]},"b":1}'
    assert runs.config_hash({**a, "b": 2}) != runs.config_hash(a)
    assert runs.config_hash({"a": (1, 2)}) == runs.config_hash({"a": [1, 2]})


def test_config_hash_pinned():
    # changing the canonical form would silently orphan every existing run dir
    import hashlib
    expected = hashlib.sha256(b'{"a":1,"b":[true,null,"x"]}').hexdigest()[:12]
    assert runs.config_hash({"b": [True, None, "x"], "a": 1}) == expected


def test_registry_hash_reproducible(job):
    again = {j.job_id: j for j in expand(load_plan())}["ddpm.rl.B.s0"]
    assert again.config_hash == job.config_hash == runs.config_hash(job.resolved)
    # the yaml written to the run dir hashes back to the same value
    assert runs.config_hash(yaml.safe_load(yaml.safe_dump(job.resolved))) == job.config_hash


def test_run_dir_layout(tmp_path, job):
    rdir = runs.run_dir(tmp_path, job.setting, job.job_id, job.config_hash)
    assert rdir == tmp_path / "ddpm" / "ddpm.rl.B.s0" / job.config_hash
    runs.init_run_dir(rdir, job.resolved, job.config_hash)
    for sub in ("logs", "samples", "stages"):
        assert (rdir / sub).is_dir()
    assert yaml.safe_load((rdir / "config.resolved.yaml").read_text()) == job.resolved
    with pytest.raises(ValueError):
        runs.init_run_dir(rdir.parent / "000000000000", job.resolved, "000000000000")


def test_idempotent_stage_skip(tmp_path, job):
    rdir = runs.run_dir(tmp_path, job.setting, job.job_id, job.config_hash)
    runs.init_run_dir(rdir, job.resolved, job.config_hash)
    assert not runs.stage_done(rdir, "train", job.config_hash)
    assert runs.main(["is-done", "--run-dir", str(rdir), "--stage", "train", "--config-hash", job.config_hash]) == 1
    runs.mark_stage(rdir, "train", job.config_hash)
    assert runs.stage_done(rdir, "train", job.config_hash)
    assert runs.main(["is-done", "--run-dir", str(rdir), "--stage", "train", "--config-hash", job.config_hash]) == 0
    # a marker written for another config hash does not count
    assert not runs.stage_done(rdir, "train", "ffffffffffff")
    (rdir / "stages" / "eval.0.done").write_text(json.dumps({"config_hash": "ffffffffffff"}))
    assert not runs.stage_done(rdir, "eval.0", job.config_hash)
    # merge/DONE requires a valid results.json with the same hash
    (rdir / "DONE").write_text(json.dumps({"config_hash": job.config_hash}))
    assert not runs.is_complete(rdir, job.config_hash)
    write_results(rdir, make_record(job, {"ua": 1.0}))
    assert runs.main(["finalize", "--run-dir", str(rdir), "--config-hash", job.config_hash]) == 0
    assert runs.is_complete(rdir, job.config_hash)
    assert runs.job_state(rdir, job.config_hash, queued=True) == "done"


def test_job_state_transitions(tmp_path, job):
    rdir = runs.run_dir(tmp_path, job.setting, job.job_id, job.config_hash)
    assert runs.job_state(rdir, job.config_hash, False) == "missing"
    runs.append_submission(rdir, {"final_id": "1"})
    assert runs.job_state(rdir, job.config_hash, True) == "running"
    assert runs.job_state(rdir, job.config_hash, False) == "failed"
    runs.mark_blocked(rdir, "x")
    assert runs.job_state(rdir, job.config_hash, False) == "blocked"


def test_results_io_validates_and_is_atomic(tmp_path, job):
    rec = make_record(job, {"ua": 90.0})
    assert validate(rec) == []
    write_results(tmp_path, rec)
    assert load_results(tmp_path)["metrics"]["ua"] == 90.0
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    bad = dict(rec, metrics={"ua": float("nan")})
    with pytest.raises(InvalidResults):
        write_results(tmp_path, bad)
    for broken in (dict(rec, status="running"), dict(rec, config_hash="xyz"), dict(rec, extra=1),
                   {k: v for k, v in rec.items() if k != "eval"}, dict(rec, seed="0")):
        assert validate(broken)


def test_used_gpu_hours(tmp_path, job):
    rdir = write_run(tmp_path, job, {"ua": 1.0}, train_wall_s=3600, eval_wall_s=1800)
    assert runs.used_gpu_hours(rdir) == pytest.approx(1.5)
