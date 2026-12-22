"""CPU-only tests for barrier_plugin.runlog (no wandb needed)."""
import csv
import importlib
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from barrier_plugin import runlog  # noqa: E402
from barrier_plugin.runlog import RunLogger, wandb_shim  # noqa: E402


def _lines(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def test_log_appends_jsonl_with_step_and_time(tmp_path):
    lg = RunLogger(tmp_path / "run", {"lr": 1e-4, "nested": {"k": 32}})
    lg.log(step=0, loss=1.5, protection_loss=0.25, lr=1e-4)
    lg.log(step=1, loss=1.0)
    lg.log(note="no step")
    recs = _lines(tmp_path / "run" / "metrics.jsonl")
    assert [r["step"] for r in recs] == [0, 1, None]
    assert recs[0]["protection_loss"] == 0.25 and recs[0]["lr"] == 1e-4
    assert all(isinstance(r["t"], float) for r in recs)
    cfg = json.loads((tmp_path / "run" / "runlog_config.json").read_text())
    assert cfg["nested"]["k"] == 32


def test_tensor_and_numpy_scalars_serialise(tmp_path):
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    lg = RunLogger(tmp_path)
    lg.log(step=3, a=torch.tensor(2.5), b=np.float32(0.5), c=np.int64(7))
    rec = _lines(tmp_path / "metrics.jsonl")[0]
    assert rec["a"] == 2.5 and rec["b"] == 0.5 and rec["c"] == 7


def test_log_step_stats(tmp_path):
    lg = RunLogger(tmp_path)
    lg.log_step_stats(5, 0.123, peak_mem_gb=1.5, loss=2.0)
    lg.log_step_stats(6, 0.2)
    recs = _lines(tmp_path / "metrics.jsonl")
    assert recs[0] == {**recs[0], "step": 5, "step_time_s": 0.123, "peak_mem_gb": 1.5, "loss": 2.0}
    assert "peak_mem_gb" in recs[1]  # None on CPU, a float on CUDA


def test_summary_merges_atomically(tmp_path):
    lg = RunLogger(tmp_path)
    lg.summary(UA=0.9)
    lg.summary(FID=12.5, UA=0.95)
    s = json.loads((tmp_path / "summary.json").read_text())
    assert s == {"UA": 0.95, "FID": 12.5}
    assert not [p for p in os.listdir(tmp_path) if p.endswith(".tmp")]
    # a second logger on the same dir (e.g. another process) keeps old keys
    RunLogger(tmp_path).summary(TA=0.8)
    assert json.loads((tmp_path / "summary.json").read_text()) == {"UA": 0.95, "FID": 12.5, "TA": 0.8}


def test_save_image_grid_tensor_and_paths(tmp_path):
    torch = pytest.importorskip("torch")
    PIL = pytest.importorskip("PIL.Image")
    lg = RunLogger(tmp_path)
    p = lg.save_image_grid("samples/0_airplane", torch.rand(4, 3, 8, 8), nrow=2)
    assert p.endswith("samples/samples__0_airplane.png") and os.path.exists(p)
    files = []
    for i in range(3):
        f = tmp_path / f"img{i}.png"
        PIL.new("RGB", (6, 6), (i * 40, 0, 0)).save(f)
        files.append(str(f))
    p2 = lg.save_image_grid("from_paths", files, nrow=8)
    with PIL.open(p2) as im:
        assert im.size[0] > im.size[1]  # 3 images in one row


def test_log_table(tmp_path):
    lg = RunLogger(tmp_path)
    p = lg.log_table("comparison/nude", [{"index": 0, "prompt": "a"}, {"index": 1, "extra": 2}])
    rows = list(csv.DictReader(open(p)))
    assert rows[0]["prompt"] == "a" and rows[1]["extra"] == "2"
    assert Path(p).parent.name == "tables"


def test_finish_and_context_manager(tmp_path):
    with RunLogger(tmp_path / "ok") as lg:
        lg.log(step=0, x=1)
    assert json.loads((tmp_path / "ok" / "run_info.json").read_text())["state"] == "finished"
    lg.finish()  # idempotent
    with pytest.raises(ValueError):
        with RunLogger(tmp_path / "bad"):
            raise ValueError("boom")
    assert json.loads((tmp_path / "bad" / "run_info.json").read_text())["state"] == "failed"


def test_shim_routes_everything_and_never_raises(tmp_path):
    PIL = pytest.importorskip("PIL.Image")
    wandb = wandb_shim(new=True)
    run = wandb.init(project="p", entity="e", group="g", tags=["t"], config={"a": {"b": 1}},
                     reinit=True, settings=object(), totally_unknown_kwarg=3)
    assert dict(wandb.config) == {"a": {"b": 1}}
    assert isinstance(run.id, str) and wandb.run.id == run.id
    wandb.config.update({"c": 2}, allow_val_change=True)
    # logged before the run dir is known -> buffered
    wandb.log({"train/loss": 1.0, "train/step": 0})
    wandb.set_run_dir(str(tmp_path))
    img = tmp_path / "x.png"
    PIL.new("RGB", (4, 4)).save(img)
    wandb.log({"samples/0_cls": [wandb.Image(str(img), caption="c")]})
    t = wandb.Table(columns=["index", "img"])
    t.add_data(0, wandb.Image(str(img)))
    wandb.log({"comparison/x": t}, step=10, commit=True)
    wandb.summary.update({"UA": 0.5})
    wandb.summary["FID"] = 3.0
    art = wandb.Artifact(name="m", type="model", metadata={"UA": 0.5})
    art.add_file(str(img))
    art.whatever_method(1, 2)
    wandb.log_artifact(art)
    wandb.define_metric("x", step_metric="y")
    wandb.watch(None)
    wandb.log(None)
    wandb.log({"bad": object()})
    wandb.finish()
    wandb.finish()

    recs = _lines(tmp_path / "metrics.jsonl")
    assert recs[0]["train/loss"] == 1.0 and recs[0]["step"] == 0
    assert any(r.get("comparison/x", {}).get("_type") == "table" and r["step"] == 10 for r in recs)
    assert (tmp_path / "samples" / "samples__0_cls.png").exists()
    rows = list(csv.DictReader(open(tmp_path / "tables" / "comparison__x.csv")))
    assert rows[0]["img"] == str(img)
    assert json.loads((tmp_path / "summary.json").read_text()) == {"UA": 0.5, "FID": 3.0}
    arts = _lines(tmp_path / "artifacts.jsonl")
    assert arts[0]["name"] == "m" and arts[0]["files"] == [str(img)]
    info = json.loads((tmp_path / "run_info.json").read_text())
    assert info["group"] == "g" and info["state"] == "finished" and info["id"] == run.id
    assert json.loads((tmp_path / "runlog_config.json").read_text())["c"] == 2


def test_shim_fallback_dir_on_finish(tmp_path, monkeypatch):
    monkeypatch.setenv("BARRIER_RUN_DIR", str(tmp_path / "fb"))
    wandb = wandb_shim(new=True)
    wandb.init(config={})
    wandb.log({"x": 1})
    wandb.finish()
    assert _lines(tmp_path / "fb" / "metrics.jsonl")[0]["x"] == 1


def test_get_wandb_without_wandb_installed(monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", None)  # import wandb -> ImportError
    monkeypatch.delenv("WANDB_MODE", raising=False)
    assert runlog.is_shim(runlog.get_wandb())
    monkeypatch.setenv("WANDB_MODE", "disabled")
    assert runlog.is_shim(runlog.get_wandb())
    assert runlog.is_shim(runlog.get_wandb(enabled=False))


def test_local_runs_reader(tmp_path):
    a = RunLogger(tmp_path / "runs" / "a", {"intact": {"remain_fraction": 0.5}}, group="g1")
    a.summary(FID=10.0)
    a.finish()
    b = RunLogger(tmp_path / "runs" / "b", {}, group="g2")
    b.summary(FID=20.0)
    legacy = tmp_path / "runs" / "legacy"
    legacy.mkdir()
    (legacy / "metrics.json").write_text(json.dumps({"FID": 30.0}))
    runs = list(runlog.iter_local_runs(str(tmp_path)))
    assert sorted(r.summary["FID"] for r in runs) == [10.0, 20.0, 30.0]
    g1 = list(runlog.iter_local_runs(str(tmp_path), group="g1", states=["finished"]))
    assert len(g1) == 1 and g1[0].config["intact"]["remain_fraction"] == 0.5
    assert list(runlog.iter_local_runs(str(tmp_path), group="g2", states=["finished"])) == []
