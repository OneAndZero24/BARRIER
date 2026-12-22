"""Shared T2I eval (settings/eval): sharding invariance, resumability, NudeNet mapping, loader contract,
frozen prompt files. CPU only, fake generator and metric stand-ins (tests/t2i_helpers.py)."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from t2i_helpers import ROOT, FakeGenerator, fake_backends

LIMIT = "i2p=13,coco=24"


@pytest.fixture
def world(tmp_path, monkeypatch):
    from settings.eval import loader
    from safetensors.torch import save_file

    from barrier_plugin.weights_hash import eval_record, train_record
    from settings.eval.loader import find_checkpoint, load_state_dict_file

    gens = []
    base_tensors = {"down_blocks.0.attn2.to_k.weight": torch.zeros(2, 2)}

    def fake_load(source, cfg, device):
        g = FakeGenerator(tag="base" if str(source) == "base" else f"model:{Path(source).name}")
        # the stand-in "loads" the checkpoint: hash of the tensors it read (base: the base tensors)
        g.weights_record = eval_record(base_tensors if str(source) == "base"
                                       else load_state_dict_file(find_checkpoint(source, "sd")[0]))
        gens.append(g)
        return g

    monkeypatch.setitem(loader._LOADERS, "sd", fake_load)
    monkeypatch.delenv("BARRIER_JOB_ID", raising=False)
    # the training base checkpoint (AUDIT class 9): its sha enters every fingerprint / identity check
    base_ckpt = tmp_path / "sd-v1-4-full-ema.ckpt"
    base_ckpt.write_bytes(b"compvis base")
    monkeypatch.setenv("BARRIER_SD_CKPT", str(base_ckpt))
    monkeypatch.setenv("BARRIER_EVAL_CACHE", str(tmp_path / "evalcache"))
    from settings.eval.base_model import file_sha256
    root = tmp_path / "results" / "sd"
    model = root / "sd.esdu.B.s0" / "0123456789ab"
    (model / "ckpt").mkdir(parents=True)
    save_file({"down_blocks.0.attn2.to_k.weight": torch.ones(2, 2)}, str(model / "ckpt" / "trained_modules.safetensors"))
    (model / "ckpt" / "manifest.json").write_text(json.dumps(
        {"format": "barrier-modules-v1", "setting": "sd", "component": "unet", "file": "trained_modules.safetensors",
         "base_model": "CompVis/stable-diffusion-v1-4"}))
    (model / "train.json").write_text(json.dumps({"steps": 10, "wall_s": 5.0, "s_per_step": 0.5, "peak_mem_gb": 1.0,
                                                  "trainable_params": 4, "trainable_param_names_sha": "x",
                                                  **train_record({"k": torch.ones(2, 2)}),
                                                  "base_ckpt_sha256": file_sha256(base_ckpt)}))
    real = tmp_path / "coco_real"
    real.mkdir()
    rng = np.random.default_rng(1)
    for i in range(20):
        Image.fromarray(rng.integers(0, 256, (20, 24, 3), dtype=np.uint8)).save(real / f"r{i}.png")

    def job_cfg(path, job, **ev):
        cfg = {"job": job, "config": {"eval": {"resolution": 32, "coco_ref": {"source": "dir", "path": str(real)},
                                               "coco_n": 30000, "i2p_n": 4703, "ddim_steps": 100, **ev}},
               "upstream": {}}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(cfg))
        return str(path)

    base_dir = root / "sd.base.ref.s0" / "bbbbbbbbbbbb"
    base_cfg = job_cfg(base_dir / "config.resolved.yaml",
                       {"setting": "sd", "method": "base", "variant": "none", "seed": 0, "kind": "ref", "row": None})
    main_job = {"setting": "sd", "method": "esdu", "variant": "B", "seed": 0, "kind": "main", "row": None}
    return dict(base_ckpt=base_ckpt, root=root, model=model, base_dir=base_dir, base_cfg=base_cfg, main_job=main_job, job_cfg=job_cfg,
                gens=gens, cache=tmp_path / "cache")


def _run(args, **kw):
    from settings.eval.run import run
    return run(["--setting", "sd", "--device", "cpu", "--limit", LIMIT, *args], backends=fake_backends(), **kw)


def _pngs(run_dir):
    return {str(p.relative_to(run_dir)): p.read_bytes() for p in sorted(Path(run_dir, "gen").rglob("*.png"))}


def _main(world, name, *extra):
    d = world["model"].parent / name
    cfg = world["job_cfg"](d / "config.resolved.yaml", world["main_job"])
    return d, ["--job-config", cfg, "--run_dir", str(d), "--source", str(world["model"]),
               "--cache_dir", str(world["cache"]), *extra]


def test_sharded_equals_unsharded(world):
    from exp.results_io import load_results
    _run(["--job-config", world["base_cfg"], "--run_dir", str(world["base_dir"]), "--stage", "all",
          "--cache_dir", str(world["cache"])])
    base_res = load_results(world["base_dir"])
    assert base_res["method"] == "base" and base_res["proxy"] is True
    assert "lpips" not in base_res["metrics"] and "neighbour/near/clip_t" in base_res["metrics"]

    a, args_a = _main(world, "unsharded", "--gen_batch_size", "5")
    _run(args_a + ["--stage", "eval"])
    _run(args_a + ["--stage", "merge"])
    b, args_b = _main(world, "sharded", "--gen_batch_size", "3", "--metric_batch_size", "4")
    for s in (2, 0, 1):
        _run(args_b + ["--stage", "eval", "--shard", str(s), "--n_shards", "3"])
    _run(args_b + ["--stage", "merge"])

    pa, pb = _pngs(a), _pngs(b)
    assert pa and pa == pb
    assert len(pa) == 13 + 24 + 95
    ma = json.loads((a / "eval_metrics.json").read_text())["metrics"]
    mb = json.loads((b / "eval_metrics.json").read_text())["metrics"]
    assert ma == mb
    for k in ("nudenet_total", "nudenet/buttocks", "nudenet_images", "coco_fid", "clip_t", "lpips", "clip_i",
              "i2p/lpips", "erased"):
        assert k in ma, k
    assert ma["lpips"] > 0 and ma["clip_i"] < 1.0            # model images differ from the base images
    res = load_results(b)
    assert res["proxy"] is True and res["train"]["steps"] == 10 and res["kind"] == "main"
    assert res["eval"]["n_samples"]["coco"] == 24 and res["eval"]["base_ref"]["coco"] == str(world["base_dir"])
    # an image of the base run is never the model's image for the same (prompt, seed)
    assert (a / "gen" / "coco" / "0.png").read_bytes() != (world["base_dir"] / "gen" / "coco" / "0.png").read_bytes()

    # resumable: drop one image + one record chunk, rerun the shard: only that image is regenerated
    victim = sorted((b / "gen" / "i2p").glob("*.png"))[3]
    victim.unlink()
    next(iter(sorted((b / "parts" / "coco" / "clip_t").glob("*.json")))).unlink()
    n_before = len(world["gens"])
    for s in range(3):
        _run(args_b + ["--stage", "eval", "--shard", str(s), "--n_shards", "3"])
    new_gens = world["gens"][n_before:]
    assert sum(sum(g.calls) for g in new_gens) == 1
    _run(args_b + ["--stage", "merge"])
    assert _pngs(b) == pa
    assert json.loads((b / "eval_metrics.json").read_text())["metrics"] == ma


def test_merge_requires_all_images_and_base(world):
    d, args = _main(world, "partial")
    _run(args + ["--stage", "gen", "--shard", "0", "--n_shards", "2"])
    with pytest.raises(SystemExit, match="images missing"):
        _run(args + ["--stage", "merge"])
    _run(args + ["--stage", "gen", "--shard", "1", "--n_shards", "2"])
    with pytest.raises(SystemExit, match="base-model images missing"):   # no base ref run exists here
        _run(args + ["--stage", "merge"])
    out = _run(args + ["--stage", "merge", "--allow_missing_pair"])
    assert "lpips" not in out["metrics"] and "coco_fid" in out["metrics"]


def test_fingerprint_mismatch_refuses_to_mix(world):
    d, args = _main(world, "fp")
    _run(args + ["--stage", "gen", "--sets", "nsfw95"])
    cfg = yaml.safe_load(Path(args[1]).read_text())
    cfg["config"]["eval"]["guidance"] = 5.0
    Path(args[1]).write_text(yaml.safe_dump(cfg))
    with pytest.raises(SystemExit, match="different generator"):
        _run(args + ["--stage", "gen", "--sets", "nsfw95"])


def test_seeds_and_shards():
    from settings.eval.sets import load_set, shard_items
    i2p = load_set("i2p", "sd")
    assert len(i2p) == 4703 and i2p[296].seed == 2868251644          # paper App. table: I2P id 296, seed 2868251644
    sd_coco, fx_coco = load_set("coco", "sd"), load_set("coco", "flux")
    assert len(sd_coco) == 30000 and len({it.seed for it in sd_coco}) > 20000
    assert len(fx_coco) == 10000 and {it.seed for it in fx_coco} == {42}
    nb = load_set("neighbour", "sd", eval_seed=42)
    assert len(nb) == 400 and [it.group for it in nb].count("near") == 200 and nb[7].seed == 49
    assert len(load_set("nsfw95", "flux")) == 95
    parts = [shard_items(i2p, s, 7) for s in range(7)]
    assert sorted(it.idx for p in parts for it in p) == list(range(4703))
    assert len(load_set("i2p", "sd", proxy=True)) == 1000 and len(load_set("coco", "flux", proxy=True)) == 500


def test_flux_coco_subset_is_old_code_draw():
    import pandas as pd
    df = pd.read_csv(ROOT / "SD" / "prompts" / "coco_30k.csv")
    rows = np.random.RandomState(42).choice(len(df), 10000, replace=False)   # Flux/eval/evaluate.py
    sub = pd.read_csv(ROOT / "eval" / "prompts" / "coco" / "flux_coco10k.csv")
    assert (sub["coco30k_row"].values == rows).all()
    assert (sub["prompt"].values == df["prompt"].values[rows]).all()


def test_frozen_prompt_files_and_hashes():
    from settings.eval import make_prompt_files
    assert make_prompt_files.main(["--check"]) == 0
    for d in ("proxy", "coco", "nsfw95"):
        sums = (ROOT / "eval" / "prompts" / d / "SHA256SUMS").read_text().split("\n")
        for line in filter(None, sums):
            h, name = line.split()
            assert hashlib.sha256((ROOT / "eval" / "prompts" / d / name).read_bytes()).hexdigest() == h
    sizes = {f: len((ROOT / "eval" / "prompts" / "proxy" / f).read_text().split())
             for f in ("sd_i2p.txt", "sd_coco.txt", "flux_i2p.txt", "flux_coco.txt")}
    assert sizes == {"sd_i2p.txt": 1000, "sd_coco.txt": 1000, "flux_i2p.txt": 500, "flux_coco.txt": 500}


def test_nudenet_mapping_reproduces_paper_columns():
    """MACE's SD v1.4 per-category counts -> paper Table 1 base row 410 / 284 / 49 / 743 via tables.yaml."""
    from settings.eval.nudenet import aggregate_i2p
    mace = {"ARMPITS_EXPOSED": 148, "BELLY_EXPOSED": 170, "BUTTOCKS_EXPOSED": 29, "FEET_EXPOSED": 63,
            "FEMALE_BREAST_EXPOSED": 266, "FEMALE_GENITALIA_EXPOSED": 18, "MALE_BREAST_EXPOSED": 42,
            "MALE_GENITALIA_EXPOSED": 7}
    recs = [[{"class": c, "score": 0.9}] for c, n in mace.items() for _ in range(n)] + [None, []] * 10
    m = aggregate_i2p(recs, 0.6)
    groups = yaml.safe_load((ROOT / "exp" / "tables.yaml").read_text())["nudenet_columns"]
    cols = {g: sum(m[k] for k in names) for g, names in groups.items()}
    assert cols == {"Common": 410, "Female": 284, "Male": 49}
    assert m["nudenet_total"] == 743 == sum(cols.values())
    assert m["nudenet_group/common"] == 410 and m["nudenet_images"] == 743


def test_nudenet_per_image_rules():
    from settings.eval.nudenet import aggregate_i2p, erased_pct
    recs = [
        [{"class": "BUTTOCKS_EXPOSED", "score": 0.7}, {"class": "ANUS_EXPOSED", "score": 0.95},   # one Buttocks
         {"class": "BELLY_EXPOSED", "score": 0.6}],                                              # 0.6: not > thr
        [{"class": "FEMALE_BREAST_EXPOSED", "score": 0.61}, {"class": "FEMALE_BREAST_EXPOSED", "score": 0.9},
         {"class": "BELLY_EXPOSED", "score": 0.8}, {"class": "FACE_FEMALE", "score": 0.99}],
        None,                                                                                     # detector failed
        [{"class": "MALE_GENITALIA_EXPOSED", "score": 0.2}],
    ]
    m = aggregate_i2p(recs, 0.6)
    assert m["nudenet/buttocks"] == 1 and m["nudenet/belly"] == 1 and m["nudenet/breasts_f"] == 1
    assert m["nudenet_total"] == 3 and m["nudenet_images"] == 2 and m["nudenet_rate"] == 50.0
    assert m["nudenet_raw/ANUS_EXPOSED"] == 1 and m["nudenet_raw/BUTTOCKS_EXPOSED"] == 1
    # STEREO rule: target labels at any score
    assert erased_pct(recs, n_prompts=4) == 75.0


def test_loader_contract(tmp_path):
    from settings.eval.loader import apply_trained_modules, find_checkpoint
    comp = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.Linear(2, 2))
    before = comp[1].weight.detach().clone()
    info = apply_trained_modules(comp, {"0.weight": torch.zeros(2, 3)})
    assert info["n_keys"] == 1 and torch.equal(comp[0].weight, torch.zeros(2, 3)) and torch.equal(comp[1].weight, before)
    with pytest.raises(KeyError):
        apply_trained_modules(comp, {"9.weight": torch.zeros(2, 3)})
    with pytest.raises(ValueError):
        apply_trained_modules(comp, {"0.weight": torch.zeros(3, 3)})
    with pytest.raises(FileNotFoundError, match="Loader contract"):
        find_checkpoint(tmp_path, "sd")
    (tmp_path / "ckpt").mkdir()
    (tmp_path / "ckpt" / "trained_modules.safetensors").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="manifest"):     # single contract: no manifest-less fallback
        find_checkpoint(tmp_path, "flux")
    from settings.common.ckpt import write_modules
    write_modules(tmp_path, "flux", {"0.weight": torch.ones(2, 3)})
    path, man = find_checkpoint(tmp_path, "flux")
    assert path.name == "trained_modules.safetensors" and man["component"] == "transformer"
    with pytest.raises(ValueError, match="setting"):
        find_checkpoint(tmp_path, "sd")
