"""CPU tests for settings/ddpm/run.py (tiny Conditional_Model, synthetic tensors, no downloads).

The equivalence test is the point: for method rl / variant B / alpha 0 /
draw_retain false the adapter's training loop must be bit-identical to
DDPM/ablation_regions.rl_unlearn_steps on the same protection setup, seed and data.
"""
import copy
import json
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
TINY_TARGETS = ["attn.0.q", "attn.0.k", "attn.0.v", "attn_1.q", "attn_1.k", "attn_1.v",
                "attn.1.q", "attn.1.k", "attn.1.v", "cemb.dense.0", "cemb.dense.1"]


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    """Tiny model config + pipeline config + base ckpt + synthetic loaders."""
    tmp = tmp_path_factory.mktemp("ddpm")
    os.environ.setdefault("CACHE_ROOT", str(tmp / "cache"))
    try:
        from settings.ddpm import run as R
        D = R._ddpm()
    except ImportError as exc:  # pragma: no cover - heavy deps missing on this box
        pytest.skip(f"DDPM deps unavailable: {exc}")

    mc = yaml.safe_load((ROOT / "DDPM/configs/cifar10_intact.yml").read_text())
    mc["data"].update(image_size=8, num_workers=0)
    mc["model"].update(ch=128, ch_mult=[1, 1], num_res_blocks=2, attn_resolutions=[4])
    mc["diffusion"]["num_diffusion_timesteps"] = 20
    model_cfg = tmp / "tiny_model.yml"
    model_cfg.write_text(yaml.safe_dump(mc))

    # base checkpoint: [state_dict of DataParallel(model)]
    torch.manual_seed(123)
    model = torch.nn.DataParallel(D.Conditional_Model(D.dict2namespace(mc)))
    ckpt_dir = tmp / "base" / "ckpts"
    ckpt_dir.mkdir(parents=True)
    torch.save([model.state_dict()], ckpt_dir / "ckpt.pth")

    pc = yaml.safe_load((ROOT / "DDPM/configs/pipeline_fulleval.yaml").read_text())
    pc["model_config"] = str(model_cfg)
    pc["timesteps"] = 5
    pc["paths"].update(pretrained_ckpt_folder=str(tmp / "base"), classifier_ckpt=str(tmp / "clf.pth"),
                       ref_dataset_dir=str(tmp / "ref"))
    pipe_cfg = tmp / "tiny_pipeline.yaml"
    pipe_cfg.write_text(yaml.safe_dump(pc))

    g = torch.Generator().manual_seed(7)
    forget = (torch.rand(8, 3, 8, 8, generator=g), torch.zeros(8, dtype=torch.long))
    remain = (torch.rand(24, 3, 8, 8, generator=g), torch.arange(24) % 9 + 1)

    def fake_get_forget_dataset(args, config, label):
        from torch.utils.data import DataLoader, TensorDataset
        bs = config.training.batch_size
        return (DataLoader(TensorDataset(*remain), batch_size=bs, shuffle=True, num_workers=0),
                DataLoader(TensorDataset(*forget), batch_size=bs, shuffle=True, num_workers=0))

    import runners.diffusion as rd
    saved = (D.get_forget_dataset, rd.get_forget_dataset)
    D.get_forget_dataset = rd.get_forget_dataset = fake_get_forget_dataset
    yield dict(R=R, D=D, tmp=tmp, pipe_cfg=str(pipe_cfg), mc=mc, base=str(tmp / "base"))
    D.get_forget_dataset, rd.get_forget_dataset = saved


def _opts(env, run_dir, *extra):
    R = env["R"]
    return R.resolve_options(["--base_config", env["pipe_cfg"], "--run_dir", str(run_dir),
                              "--batch_size", "4", "--reduced_dim", "8", "--log_freq", "2", *extra])


def _params(model):
    return [p.detach().clone() for p in model.parameters()]


# --------------------------------------------------------------------------- equivalence
@pytest.mark.parametrize("grad_mode", ["paper", "clean"])
def test_rl_B_alpha0_bit_identical_to_ablation_regions(env, tmp_path, grad_mode):
    R, D = env["R"], env["D"]
    ar = D.ar
    o = _opts(env, tmp_path / "a", "--method", "rl", "--variant", "B", "--alpha", "0", "--lambda", "2",
              "--n_iters", "5", "--no_draw_retain", "--grad_mode", grad_mode)
    ctx = R.build_context(o)
    R.run_training(o, ctx, save=False)
    ours = _params(ctx.model)

    # reference: ablation_regions.main's protection construction + rl_unlearn_steps
    from InTAct.intact import UnlearnIntervalProtection
    ctx2 = R.build_context(o)
    tc = ctx2.runner_config.training
    ic = dict(lambda_interval=2.0, region_mode="two_corner", normalize_region=True, region_random_seed=0,
              reduced_dim=8, use_actual_bounds=True, interval_mode="full", include_db=False,
              include_mean=True, include_res=True, sign_flip_frac=0.0, sign_flip_seed=o.seed,
              uniform_margin=False)
    for k, v in ic.items():
        setattr(tc, k, v)
    protection = UnlearnIntervalProtection(
        targets=tc.targets, lambda_interval=tc.lambda_interval, lower_percentile=tc.lower_percentile,
        upper_percentile=tc.upper_percentile, reduced_dim=tc.reduced_dim, infinity_scale=tc.infinity_scale,
        use_actual_bounds=tc.use_actual_bounds, normalize_protection=tc.normalize_protection,
        skip_svd=getattr(tc, "skip_svd", False), skip_interval=getattr(tc, "skip_interval", False),
        remove_top_directions=False, decomp_method="svd", region_mode=tc.region_mode,
        normalize_region=tc.normalize_region, region_random_seed=tc.region_random_seed,
        interval_mode=tc.interval_mode, include_db=tc.include_db, include_mean=tc.include_mean,
        include_res=tc.include_res, sign_flip_frac=tc.sign_flip_frac, sign_flip_seed=tc.sign_flip_seed,
        uniform_margin=tc.uniform_margin)
    ar.setup_protection(protection, ctx2.runner, ctx2.model, ctx2.forget_loader, ctx2.remain_loader)
    protection.freeze_non_target_params(ctx2.model)
    trainable = protection.get_trainable_params(ctx2.model)
    R.seed_everything(o.seed)  # the adapter's re-seed after setup
    forget_iter = D.cycle(ctx2.forget_loader)
    opt = D.get_optimizer(ctx2.runner_config, trainable)
    ar.rl_unlearn_steps(ctx2.model, protection, opt, torch.nn.MSELoss(), forget_iter, 0, 5,
                        ctx2.num_timesteps, ctx2.betas, ctx2.device, ctx2.runner_config,
                        ctx2.runner_config.optim.grad_clip, log_freq=100, grad_mode=grad_mode)
    ref = _params(ctx2.model)
    assert len(ours) == len(ref)
    assert all(torch.equal(a, b) for a, b in zip(ours, ref))
    # and the run actually changed the targets
    base = _params(R.build_context(o).model)
    assert any(not torch.equal(a, b) for a, b in zip(ours, base))


# --------------------------------------------------------------------------- paired invariants
@pytest.mark.parametrize("method", ["rl", "salun"])
def test_trainable_sets_and_rng_stream_identical_across_variants(env, tmp_path, method):
    R = env["R"]
    shas, draws, counts = {}, {}, {}
    for v in ("R", "P", "B", "none"):
        o = _opts(env, tmp_path / v, "--method", method, "--variant", v, "--n_iters", "3",
                  "--alpha", "1e-3", "--lambda", "2", "--mu", "1.0")
        ctx = R.build_context(o)
        stats = R.run_training(o, ctx, save=False)
        draws[v] = torch.rand(4)
        shas[v] = stats["trainable_param_names_sha"]
        counts[v] = stats["trainable_params"]
        assert stats["preserver"]["variant"] == v
        assert len(stats["preserver"]["target_modules"]) == 17
    assert len(set(shas.values())) == 1 and len(set(counts.values())) == 1
    assert all(torch.equal(draws["R"], d) for d in draws.values())


def test_retain_forward_fork_rng_isolated(env, tmp_path):
    R = env["R"]
    o = _opts(env, tmp_path, "--variant", "R")
    ctx = R.build_context(o)
    fn = R.make_retain_loss_fn(ctx.runner_config, ctx.betas, base_seed=0)
    x = torch.rand(4, 3, 8, 8) * 2 - 1
    batch = R.RetainBatch(x, torch.tensor([1, 2, 3, 4]), torch.randn_like(x), torch.tensor([1, 5, 9, 13]), 0)
    ctx.model.train()
    torch.manual_seed(99)
    before = torch.random.get_rng_state()
    l1 = fn(ctx.model, batch)
    assert torch.equal(torch.random.get_rng_state(), before)
    l2 = fn(ctx.model, batch)
    assert torch.equal(l1, l2)  # per-step seed -> deterministic dropout masks
    l3 = fn(ctx.model, batch._replace(step=1))
    assert not torch.equal(l1, l3)


def test_saliency_mask_matches_generate_mask(env, tmp_path, monkeypatch):
    R, D = env["R"], env["D"]
    from argparse import Namespace
    config = D.dict2namespace(copy.deepcopy(env["mc"]))
    config.training.batch_size = 4
    config.training.gamma, config.training.lmbda = 1, 10  # only logged by generate_mask
    args = Namespace(ckpt_folder=env["base"], label_to_forget=0, cond_scale=2.0)
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(5)
    D.Diffusion(args, config).generate_mask()
    ref = torch.load(tmp_path / "results/cifar10/mask/0/with_0.5.pt")

    torch.manual_seed(5)
    _, forget_loader = D.get_forget_dataset(args, config, 0)
    runner = D.Diffusion(args, config)
    model = R.load_base_model(config, env["base"], torch.device("cpu"))
    ours = R.compute_saliency_mask(model, forget_loader, config, runner.betas, runner.num_timesteps, 2.0,
                                   torch.device("cpu"), ratio=0.5)
    assert set(ours) == set(ref)
    assert all(torch.equal(ours[k], ref[k]) for k in ref)
    assert all(p.grad is None for p in model.parameters())


def test_restrict_to_forget_subspace(env, tmp_path):
    R = env["R"]
    o = _opts(env, tmp_path, "--variant", "B", "--lambda", "2", "--restrict_to_forget_subspace", "--n_iters", "3")
    assert o.lam == 0.0
    ctx = R.build_context(o)
    w0 = {n: p.detach().clone() for n, p in ctx.model.named_parameters()}
    R.run_training(o, ctx, save=False)
    proj = ctx.prep.projector
    moved = 0
    named = dict(ctx.model.named_parameters())
    inv = {id(p): n for n, p in named.items()}
    for _, w, P, _ in proj.items:
        d = (w - w0[inv[id(w)]]).reshape(w.shape[0], -1)
        moved += int(d.abs().sum() > 0)
        assert torch.allclose(d - d @ P, torch.zeros_like(d), atol=1e-6)
    assert moved > 0
    for b, _ in proj.biases:
        assert torch.equal(b, w0[inv[id(b)]])


# --------------------------------------------------------------------------- job config mapping
def test_job_config_mapping(env, tmp_path):
    R = env["R"]
    from exp.registry import expand, load_plan
    by_id = {j.job_id: j for j in expand(load_plan())}
    expect = {
        "ddpm.rl.B.s0": dict(method="rl", variant="B", lam=2.0, n_iters=1000, lr=1e-4, batch_size=128,
                             reduced_dim=32, lower_percentile=0.05, upper_percentile=0.95, draw_retain=True),
        "ddpm.salun.R.s1": dict(method="salun", variant="R", alpha=1e-3, seed=1, n_iters=1000),
        "ddpm.repro.B.s0": dict(method="rl", variant="B", lam=2.0, n_iters=3000, draw_retain=False),
        "ddpm.rl.abl-restricted.s2": dict(variant="B", lam=0.0, restrict_to_forget_subspace=True, seed=2),
        "ddpm.rl.abl-cemb_only.s0": dict(targets=["cemb.dense.1"]),
        "ddpm.rl.abl-svd_only.s0": dict(skip_interval=True, lam=10.0),
        "ddpm.rl.abl-ia_only.s0": dict(skip_svd=True),
        "ddpm.rl.abl-uniform.s0": dict(uniform_margin=True),
        "ddpm.rl.abl-centre_only.s0": dict(interval_mode="centre_only"),
    }
    for jid, want in expect.items():
        job = by_id[jid]
        p = tmp_path / f"{jid}.yaml"
        p.write_text(yaml.safe_dump(job.resolved, sort_keys=True))
        o = R.resolve_options(["--job-config", str(p), "--run_dir", str(tmp_path / jid)])
        for k, v in want.items():
            assert getattr(o, k) == v, (jid, k, getattr(o, k), v)
        assert o.eval_seed == 1234 and o.eval_n_fid == 5000 and o.eval_n_clf == 500 and o.cond_scale == 2.0
        assert len(o.targets) == (1 if "cemb" in jid else 11)
        assert R.run_config_hash(o) == job.config_hash
        assert "settings.ddpm.run" in job.entrypoint.get("train", "settings.ddpm.run")
    # semu: exp.stub until settings/ddpm/PLAN_SNIPPET_semu.yaml is integrated into exp/plan.yaml
    assert any(s in by_id["ddpm.semu.B.s0"].entrypoint["train"] for s in ("exp.stub", "settings.ddpm.run"))


# --------------------------------------------------------------------------- end to end (tiny)
def test_end_to_end_train_eval_merge(env, tmp_path, monkeypatch):
    R = env["R"]
    import pipeline
    calls = {"fid": 0}

    def fake_clf(sample_path, dataset, label, ckpt, device):
        return {"classifier/acc_forgotten": 0.25}

    def fake_rem(class_samples_dir, label, n_classes, ckpt, device):
        det = {f"classifier/acc_class_{c}": c / 10 for c in range(1, 10)}
        return sum(det.values()) / 9, det

    def fake_fid(ref_dir, sample_dir, cache_dir=None, inc=None):
        calls["fid"] += 1
        # per-class FID folders read in place (no flat link folder, D38)
        assert isinstance(sample_dir, list) and len(sample_dir) == 9
        files = [f for d in sample_dir for f in os.listdir(d) if f.endswith(".png")]
        assert len(files) == 9 * 2
        return {"fid": 12.5, "n_samples": len(files), "n_ref": 9, "backend": "test", "tf32": False}

    monkeypatch.setattr(pipeline, "classifier_eval", fake_clf)
    monkeypatch.setattr(pipeline, "classifier_eval_remaining", fake_rem)
    import settings.eval.fid_backend as fb
    monkeypatch.setattr(fb, "compute_fid", fake_fid)   # DDPM merge uses the fp32 backend (FID_EQUIVALENCE.md)
    rd = tmp_path / "run"
    argv = ["--base_config", env["pipe_cfg"], "--run_dir", str(rd), "--batch_size", "4", "--reduced_dim", "8",
            "--method", "salun", "--variant", "B", "--n_iters", "2", "--log_freq", "1",
            "--eval_n_clf", "2", "--eval_n_fid", "2"]
    assert R.main(argv) == 0
    from exp.results_io import load_results
    rec = load_results(rd)
    assert rec["metrics"]["ua"] == 75.0 and rec["metrics"]["fid"] == 12.5
    assert rec["metrics"]["ra/automobile"] == pytest.approx(10.0)
    assert rec["train"]["steps"] == 2 and rec["train"]["trainable_param_names_sha"]
    assert rec["eval"]["eval_seed"] == 1234 and rec["eval"]["n_samples"]["fid"] == 18
    assert rec["proxy"] is True  # manual run (no job config)
    lines = [json.loads(l) for l in (rd / "metrics.jsonl").read_text().splitlines()]
    assert {"forget_loss", "preserve_loss", "total_loss", "lr", "step_time_s"} <= set(lines[0])
    assert list(rd.glob("saliency_mask_seed0_*.pt"))
    # idempotent: second call trains nothing, samples nothing, recomputes no FID
    mtime = (rd / "ckpts" / "ckpt.pth").stat().st_mtime_ns
    assert R.main(argv) == 0
    assert (rd / "ckpts" / "ckpt.pth").stat().st_mtime_ns == mtime and calls["fid"] == 1


def test_eval_sharding_does_not_change_samples(env, tmp_path):
    """Per-call eval seeding: sharded (3 shards) == unsharded samples, bitwise."""
    import shutil
    R = env["R"]
    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        (d / "ckpts").mkdir(parents=True)
        shutil.copy(Path(env["base"]) / "ckpts" / "ckpt.pth", d / "ckpts" / "ckpt.pth")
    common = ["--base_config", env["pipe_cfg"], "--eval_n_clf", "1", "--eval_n_fid", "2", "--stage", "eval"]
    R.main(common + ["--run_dir", str(a), "--n_shards", "1"])
    for s in range(3):
        R.main(common + ["--run_dir", str(b), "--n_shards", "3", "--shard", str(s)])
    fa = sorted(p.relative_to(a) for p in a.rglob("*.png"))
    fb = sorted(p.relative_to(b) for p in b.rglob("*.png"))
    assert fa == fb and len(fa) == 10 * 1 + 9 * 2
    assert all((a / f).read_bytes() == (b / f).read_bytes() for f in fa)


# --------------------------------------------------------------------------- real checkpoint (opt-in)
@pytest.mark.skipif(not os.environ.get("BARRIER_SLOW_TESTS"), reason="set BARRIER_SLOW_TESTS=1 (loads DDPM.pth, 618 MB)")
def test_real_ddpm_targets_17_modules(env):
    R, D = env["R"], env["D"]
    if not (ROOT / "DDPM.pth").exists():
        pytest.skip("DDPM.pth missing")
    mc = yaml.safe_load((ROOT / "DDPM/configs/cifar10_intact.yml").read_text())
    model = R.load_base_model(D.dict2namespace(mc), str(ROOT / "DDPM.pth"), torch.device("cpu"))
    from barrier_plugin.hooks import resolve_target_modules
    mods = resolve_target_modules(model, TINY_TARGETS)
    assert len(mods) == 17 and not any("up.1.attn.2" in n for n in mods)


def test_calibrate_mu_writes_json(env, tmp_path):
    R = env["R"]
    rd = tmp_path / "cal"
    assert R.main(["--base_config", env["pipe_cfg"], "--run_dir", str(rd), "--batch_size", "4",
                   "--method", "salun", "--variant", "P", "--alpha", "1e-3", "--calibrate_mu"]) == 0
    res = json.loads((rd / "mu_calibration.json").read_text())
    assert res["mu"] > 0 and res["n_batches"] == 10 and res["alpha"] == 1e-3
    assert not (rd / "ckpts" / "ckpt.pth").exists()  # calibration never trains the real run


@pytest.mark.parametrize("impl", ["adapter", "ablation_regions"])
def test_clean_grad_mode_clears_frozen_grads_and_clips_trainable_only(env, tmp_path, monkeypatch, impl):
    R, D = env["R"], env["D"]
    o = _opts(env, tmp_path, "--variant", "B", "--n_iters", "2", "--grad_mode", "clean", "--no_draw_retain")
    ctx = R.build_context(o)
    prep = R.prepare_training(o, ctx)
    trainable = {id(p) for p in prep.trainable}
    assert 0 < len(trainable) < len(list(ctx.model.parameters()))
    seen = []
    real = torch.nn.utils.clip_grad_norm_

    def spy(params, max_norm, *a, **k):
        params = list(params)
        seen.append({id(p) for p in params})
        return real(params, max_norm, *a, **k)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy)
    # stale grads on frozen params (as left by the paper mode) must be cleared
    for p in ctx.model.parameters():
        if id(p) not in trainable:
            p.grad = torch.ones_like(p)
    if impl == "adapter":
        R.unlearn_steps(ctx.model, prep.preserver, prep.optimizer, prep.criteria, prep.forget_iter,
                        prep.retain_iter, 0, 2, ctx.num_timesteps, ctx.betas, ctx.device, ctx.runner_config,
                        1.0, draw_retain=False, grad_mode="clean")
    else:
        D.ar.rl_unlearn_steps(ctx.model, prep.preserver.protection, prep.optimizer, prep.criteria,
                              prep.forget_iter, 0, 2, ctx.num_timesteps, ctx.betas, ctx.device,
                              ctx.runner_config, 1.0, grad_mode="clean")
    assert seen and all(s == trainable for s in seen)
    for p in ctx.model.parameters():  # frozen grads never survive a clean step
        if id(p) not in trainable:
            assert p.grad is None or not p.grad.any()
    # paper mode: clip over model.parameters() and the frozen grads accumulate
    seen.clear()
    D.ar.rl_unlearn_steps(ctx.model, prep.preserver.protection, prep.optimizer, prep.criteria,
                          prep.forget_iter, 0, 2, ctx.num_timesteps, ctx.betas, ctx.device,
                          ctx.runner_config, 1.0, grad_mode="paper")
    assert all(len(s) == len(list(ctx.model.parameters())) for s in seen)


# --------------------------------------------------------------------------- D15 grids
def test_proxy_profile_and_grid_job_mapping(env, tmp_path):
    R = env["R"]
    o = _opts(env, tmp_path, "--eval_profile", "proxy")
    assert o.eval_n_fid == 100 and o.eval_n_clf == 500 and o.proxy and o.eval_seed == 1234
    from exp.registry import expand, load_plan
    by_id = {j.job_id: j for j in expand(load_plan(), selection={})}
    for jid, want in {"ddpm.rl.P.grid-mu_scale-0-3.s0": dict(mu_scale=0.3, variant="P"),
                      "ddpm.salun.B.grid-lambda-30.s0": dict(lam=30.0, variant="B", method="salun"),
                      "ddpm.rl.R.grid-alpha-0-0001.s0": dict(alpha=1e-4, variant="R")}.items():
        job = by_id[jid]
        p = tmp_path / f"{jid}.yaml"
        p.write_text(yaml.safe_dump(job.resolved, sort_keys=True))
        o = R.resolve_options(["--job-config", str(p), "--run_dir", str(tmp_path / jid)])
        for k, v in want.items():
            assert getattr(o, k) == v, (jid, k)
        assert o.eval_profile == "proxy" and o.eval_n_fid == 100 and o.proxy and o.grad_mode == "clean"
        assert o.n_iters == 1000 and o.draw_retain and o.eval_seed == 1234
        assert R.run_config_hash(o) == job.config_hash
    assert "ddpm.rl.calib.s0" in by_id["ddpm.rl.P.grid-mu_scale-0-3.s0"].depends_on


def _fake_layout(tmp_path, job, h="b" * 12):
    rd = tmp_path / "root" / "ddpm" / job / h
    rd.mkdir(parents=True)
    return rd


def test_mu_from_upstream_calibration(env, tmp_path):
    R = env["R"]
    rd = _fake_layout(tmp_path, "ddpm.rl.P.grid-x.s0")
    cal = tmp_path / "root" / "ddpm" / "ddpm.rl.calib.s0" / ("a" * 12)
    cal.mkdir(parents=True)
    (cal / "mu_calibration.json").write_text(json.dumps({"mu": 2.0}))
    o = _opts(env, rd, "--variant", "P", "--mu_scale", "0.3")
    o.resolved = {"upstream": {"ddpm.rl.calib.s0": "a" * 12}}
    R.resolve_mu(o)
    assert o.mu == pytest.approx(0.6) and o.mu_cal == 2.0


def test_reuse_ckpt_from_selected_grid_run(env, tmp_path):
    R = env["R"]
    from barrier_plugin.runlog import RunLogger
    src = _fake_layout(tmp_path, "ddpm.rl.B.grid-lambda-5.s0", h="c" * 12)
    (src / "ckpts").mkdir()
    (src / "ckpts" / "ckpt.pth").write_bytes(b"weights")
    o = _opts(env, tmp_path / "root" / "ddpm" / "ddpm.rl.B.s0" / ("d" * 12), "--variant", "B", "--lambda", "5")
    tj = {"steps": o.n_iters, "grad_mode": "clean", "draw_retain": True, "config_hash": "c" * 12,
          "preserver": {"core_kw": {"lambda_interval": 5.0}}, "finished_at": "t"}
    (src / "train.json").write_text(json.dumps(tj))
    o.resolved = {"upstream": {"ddpm.rl.B.grid-lambda-5.s0": "c" * 12}}
    o.reuse_ckpt_from = {"job_id": "ddpm.rl.B.grid-lambda-5.s0"}
    os.makedirs(o.run_dir)
    R.stage_train(o, "d" * 12, RunLogger(o.run_dir))
    out = json.loads((Path(o.run_dir) / "train.json").read_text())
    assert (Path(o.run_dir) / "ckpts" / "ckpt.pth").read_bytes() == b"weights"
    assert out["config_hash"] == "d" * 12 and out["reused_from"]["config_hash"] == "c" * 12
    assert R.train_done(o, "d" * 12)
    o2 = copy.copy(o)
    o2.lam = 2.0
    o2.run_dir = str(tmp_path / "root" / "ddpm" / "ddpm.rl.B.s0" / ("e" * 12))
    os.makedirs(o2.run_dir)
    with pytest.raises(SystemExit):   # the reused run's value must equal the frozen one
        R.reuse_checkpoint(o2, "e" * 12)


def test_calibrate_stage_writes_valid_results(env, tmp_path):
    R = env["R"]
    rd = tmp_path / "calib"
    assert R.main(["--base_config", env["pipe_cfg"], "--run_dir", str(rd), "--batch_size", "4",
                   "--method", "rl", "--variant", "P", "--alpha", "1e-3", "--stage", "calibrate"]) == 0
    from exp.results_io import load_results
    rec = load_results(rd)
    assert rec["kind"] == "calib" and rec["proxy"] and rec["train"] is None
    assert rec["metrics"]["mu_cal"] == json.loads((rd / "mu_calibration.json").read_text())["mu"] > 0


# --------------------------------------------------------------------------- SEMU (settings/ddpm/semu.py)
def _semu_parametrized(ctx):
    from torch.nn.utils import parametrize
    return {n: m for n, m in ctx.model.named_modules() if parametrize.is_parametrized(m, "weight")}


def test_semu_trainable_set_and_rng_stream_identical_across_variants(env, tmp_path):
    R = env["R"]
    shas, draws, counts, names = {}, {}, {}, {}
    for v in ("R", "P", "B", "none"):
        o = _opts(env, tmp_path / v, "--method", "semu", "--variant", v, "--n_iters", "3",
                  "--alpha", "1e-3", "--lambda", "2", "--mu", "1.0")
        ctx = R.build_context(o)
        stats = R.run_training(o, ctx, save=False)
        draws[v] = torch.rand(4)
        shas[v] = stats["trainable_param_names_sha"]
        counts[v] = stats["trainable_params"]
        trainable = [n for n, p in ctx.model.named_parameters() if p.requires_grad]
        names[v] = trainable
        assert len(trainable) == 17 and all(n.endswith("parametrizations.weight.0.R") for n in trainable)
        assert [id(p) for p in ctx.prep.trainable] == [id(p) for p in ctx.model.parameters() if p.requires_grad]
        assert len(_semu_parametrized(ctx)) == 17 and len(stats["semu"]["ranks"]) == 17
        assert stats["preserver"]["variant"] == v
        # dropout off outside the SEMU layers (svd_utils.train_phase)
        assert not ctx.model.training and all(m.training for m in ctx.prep.train_modules)
    assert len(set(shas.values())) == 1 and len(set(counts.values())) == 1
    assert all(n == names["R"] for n in names.values())
    assert all(torch.equal(draws["R"], d) for d in draws.values())


@pytest.mark.parametrize("variant", ["B", "P"])
def test_semu_preserver_zero_at_init_then_positive_with_grads_on_R(env, tmp_path, variant):
    R = env["R"]
    o = _opts(env, tmp_path, "--method", "semu", "--variant", variant, "--lambda", "2", "--mu", "1.0")
    ctx = R.build_context(o)
    prep = R.prepare_training(o, ctx)
    pres = prep.preserver
    assert float(pres.loss(ctx.model)) == 0.0
    w0 = {n: m.weight.detach().clone() for n, m in pres.modules.items()}
    # one real step (the preserver term is 0 at init, so this is SEMU's own forget step)
    R.unlearn_steps(ctx.model, pres, prep.optimizer, prep.criteria, prep.forget_iter, prep.retain_iter,
                    0, 1, ctx.num_timesteps, ctx.betas, ctx.device, ctx.runner_config, 1.0,
                    grad_mask=prep.grad_mask, train_modules=prep.train_modules)
    assert any(not torch.equal(m.weight, w0[n]) for n, m in pres.modules.items())
    for d in prep.semu_deltas:  # svd_utils.clip_grad: nothing outside the r x r block moves
        assert torch.all(d.R.detach()[d.block_mask() == 0] == 0)
    loss = pres.loss(ctx.model)
    assert float(loss) > 0
    ctx.model.zero_grad(set_to_none=True)
    loss.backward()
    assert any(d.R.grad is not None and d.R.grad.abs().sum() > 0 for d in prep.semu_deltas)
    assert all(p.grad is None for p in ctx.model.parameters() if not p.requires_grad)


def test_semu_delta_w_is_u_r_vh(env, tmp_path):
    """Delta W read by the preservers = U R Vh (1x1 convs as [C_out, C_in])."""
    R = env["R"]
    o = _opts(env, tmp_path, "--method", "semu", "--variant", "none")
    ctx = R.build_context(o)
    prep = R.prepare_training(o, ctx)
    from barrier_plugin.hooks import weight_2d
    for d in prep.semu_deltas:
        with torch.no_grad():
            d.R.normal_()
    mods = _semu_parametrized(ctx)
    assert len(mods) == 17
    for n, m in mods.items():
        d = m.parametrizations.weight[0]
        w0 = m.parametrizations.weight.original
        got = weight_2d(m) - w0.reshape(w0.shape[0], -1)
        assert torch.allclose(got, d.u @ d.R @ d.vh, atol=1e-5)
        assert getattr(m.weight, "_barrier_param_name") == f"{n}.weight"


def test_semu_smoke_3_steps_ckpt_loads_into_plain_model(env, tmp_path):
    R, D = env["R"], env["D"]
    rd = tmp_path / "run"
    assert R.main(["--base_config", env["pipe_cfg"], "--run_dir", str(rd), "--batch_size", "4",
                   "--reduced_dim", "8", "--method", "semu", "--variant", "B", "--lambda", "2",
                   "--lr", "1e-3", "--n_iters", "3", "--log_freq", "1", "--skip_eval"]) == 0
    tj = json.loads((rd / "train.json").read_text())
    assert tj["steps"] == 3 and tj["semu"]["r_params_effective"] > 0 and tj["preserver"]["variant"] == "B"
    assert list(rd.glob("semu_svd_seed0_*.pt"))
    lines = [json.loads(l) for l in (rd / "metrics.jsonl").read_text().splitlines()]
    assert len([l for l in lines if "forget_loss" in l]) == 3
    o = _opts(env, rd, "--method", "semu")
    cfg = D.dict2namespace(copy.deepcopy(env["mc"]))
    base = R.load_base_model(cfg, env["base"], torch.device("cpu"))
    trained = R.load_base_model(cfg, str(rd), torch.device("cpu"))  # strict load into the plain model
    from barrier_plugin.hooks import resolve_target_modules
    tgt = {id(m.weight) for m in resolve_target_modules(trained, list(o.targets)).values()}
    changed = False
    for (n, p), (_, q) in zip(trained.named_parameters(), base.named_parameters()):
        if id(p) in tgt:
            changed |= not torch.equal(p, q)
        else:  # target biases and every non-target param stay frozen (SEMU)
            assert torch.equal(p, q), n
    assert changed


def test_semu_calibrate_mu(env, tmp_path):
    R = env["R"]
    rd = tmp_path / "cal"
    assert R.main(["--base_config", env["pipe_cfg"], "--run_dir", str(rd), "--batch_size", "4",
                   "--method", "semu", "--variant", "P", "--alpha", "1e-3", "--lr", "1e-3", "--calibrate_mu"]) == 0
    res = json.loads((rd / "mu_calibration.json").read_text())
    assert res["mu"] > 0 and res["n_batches"] == 10 and res["method"] == "semu"


def test_semu_job_config_mapping(env, tmp_path):
    R = env["R"]
    resolved = {"job": {"seed": 0, "variant": "B", "method": "semu"},
                "config": {"method": {"name": "semu", "explained_variance_ratio": 0.9,
                                      "explained_variance_ratio_attention": 1.0, "use_projection_grad": False},
                           "train": {"lr": 1e-3, "batch_size": 64, "steps": 1000}}}
    p = tmp_path / "job.yaml"
    p.write_text(yaml.safe_dump(resolved))
    o = R.resolve_options(["--job-config", str(p), "--run_dir", str(tmp_path / "r")])
    assert (o.method, o.semu_gamma, o.semu_gamma_attn, o.semu_projection_grad) == ("semu", 0.9, 1.0, False)
    assert (o.lr, o.batch_size, o.n_iters) == (1e-3, 64, 1000)
    assert "semu_gamma" not in R.training_options(R.resolve_options(["--method", "rl", "--run_dir", str(tmp_path)]))
    with pytest.raises(SystemExit):
        R.resolve_options(["--method", "semu", "--variant", "B", "--restrict_to_forget_subspace",
                           "--run_dir", str(tmp_path)])
