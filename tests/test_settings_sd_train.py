"""CPU tests for settings/sd/train.py and settings/sd/make_nsfw_sets.py.

The model is a tiny real CompVis LatentDiffusion (tests/sd_tiny_ldm.py: SD v1 module
structure incl. attn2.to_q/k/v, gradient checkpointing, AutoencoderKL); no SD download.
"""
import copy
import json
import os
import random
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("omegaconf")
pytest.importorskip("pytorch_lightning")
pytest.importorskip("diffusers")

ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import sd_tiny_ldm as T  # noqa: E402

METHODS = ("repro", "salun", "esdu", "sfron")
VARIANTS = ("R", "P", "B", "none")


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    T.stub_missing_ldm_deps()
    try:
        from settings.sd import train as TR
        TR._sd()
    except ImportError as exc:  # pragma: no cover
        pytest.skip(f"SD deps unavailable: {exc}")
    tmp = tmp_path_factory.mktemp("sd")
    cfg, ckpt = T.write_tiny_model(tmp)
    T.write_image_set(tmp / "nsfw", 8, seed=1)
    T.write_image_set(tmp / "not-nsfw", 8, seed=2)
    return dict(TR=TR, tmp=tmp, cfg=str(cfg), ckpt=str(ckpt))


def _argv(env, run_dir, method, variant, *extra):
    t = env["tmp"]
    return ["--method", method, "--variant", variant, "--run_dir", str(run_dir), "--sd_config", env["cfg"],
            "--sd_ckpt", env["ckpt"], "--nsfw_data", str(t / "nsfw"), "--not_nsfw_data", str(t / "not-nsfw"),
            "--image_size", str(T.IMAGE_SIZE), "--steps", "2", "--batch_size", "2", "--setup_batch_size", "4",
            "--reduced_dim", "4", "--ddim_steps", "5", "--retain_batch", "2", "--device", "cpu", *extra]


def _opts(env, run_dir, method, variant, *extra):
    return env["TR"].resolve_options(_argv(env, run_dir, method, variant, *extra))


def _train(env, tmp_path, method, variant, *extra):
    """2 steps without saving; returns (ctx, stats, torch rng, python rng, step-0 forget loss)."""
    TR = env["TR"]
    o = _opts(env, tmp_path / f"{method}_{variant}", method, variant, *extra)
    os.makedirs(o.run_dir, exist_ok=True)
    ctx = TR.build_context(o)
    stats = TR.run_training(o, ctx, save=False)
    return ctx, stats, torch.get_rng_state(), random.getstate()


# --------------------------------------------------------------------------- invariants
@pytest.mark.parametrize("method", ["salun", "esdu", "sfron"])
def test_trainable_set_and_rng_identical_across_variants(env, tmp_path, method):
    runs = {v: _train(env, tmp_path, method, v) for v in VARIANTS}
    ref_ctx, ref_stats, ref_rng, ref_py = runs["none"]
    names = sorted(n for n, _ in ref_ctx.unet.named_parameters()
                   if any(n.endswith(f"{t}.weight") for t in ("attn2.to_q", "attn2.to_k", "attn2.to_v")))
    assert len(names) == 21
    for v, (ctx, stats, rng, py) in runs.items():
        assert ctx.prep.trainable_names == ref_ctx.prep.trainable_names, v
        assert sorted(ctx.prep.trainable_names) == names, v
        assert stats["trainable_param_names_sha"] == ref_stats["trainable_param_names_sha"], v
        assert stats["trainable_params"] == ref_stats["trainable_params"], v
        assert torch.equal(rng, ref_rng), f"{method}/{v}: torch RNG stream differs"
        assert py == ref_py, f"{method}/{v}: python RNG stream differs"


def test_step0_forget_loss_identical_across_variants(env, tmp_path):
    vals = {}
    for v in VARIANTS:
        o = _opts(env, tmp_path / v, "salun", v, "--steps", "1", "--log_freq", "1")
        os.makedirs(o.run_dir, exist_ok=True)
        vals[v] = env["TR"].run_training(o, env["TR"].build_context(o), save=False)["last_log"]["forget_loss"]
    assert len(set(vals.values())) == 1, vals


def test_nsfw_step_matches_compute_nsfw_loss(env, tmp_path):
    """Forget half bit-identical to intact_unlearn.compute_nsfw_loss; the retain draw consumes
    the RNG exactly like its shared_step, and R's loss equals its remain_loss."""
    TR = env["TR"]
    IU = TR._sd().IU
    o = _opts(env, tmp_path / "eq", "repro", "B")
    ctx = TR.build_context(o)
    model = ctx.model
    model.train()
    fimg = torch.stack([ctx.forget_set[i] for i in range(2)])
    rimg = torch.stack([ctx.retain_set[i] for i in range(2)])

    class S:  # fixed-batch streams
        forget = iter([fimg])
        retain = iter([rimg])

    TR.seed_everything(5)
    total, fval, rval = IU.compute_nsfw_loss(model, fimg, rimg, TR.WORD_NUDE, TR.WORD_WEAR, 0.0,
                                            torch.nn.MSELoss(), ctx.device)
    model.zero_grad(set_to_none=True)
    total.backward()
    g_ref = {n: p.grad.clone() for n, p in ctx.unet.named_parameters() if "attn2.to_" in n}
    rng_ref = torch.get_rng_state()

    TR.seed_everything(5)
    floss, rb = TR.nsfw_step(ctx, o, S, 0)
    rng_ours = torch.get_rng_state()
    model.zero_grad(set_to_none=True)
    floss.backward()
    assert floss.item() == fval
    assert torch.equal(rng_ours, rng_ref)
    for n, p in ctx.unet.named_parameters():
        if "attn2.to_" in n:
            assert torch.equal(p.grad, g_ref[n]), n
    with torch.no_grad():
        r = TR.nsfw_retain_loss(ctx, o)(ctx.unet, rb).item()
    assert abs(r - rval) < 1e-6


def test_frozen_unet_is_the_base_model(env, tmp_path):
    TR = env["TR"]
    o = _opts(env, tmp_path / "fz", "esdu", "R")
    ctx = TR.build_context(o)
    base = copy.deepcopy(ctx.model)
    names = [n for n, _ in ctx.unet.named_parameters() if "attn2.to_" in n]
    fz = TR.FrozenUNet(ctx.unet, names)
    with torch.no_grad():
        for n, p in ctx.unet.named_parameters():
            if "attn2.to_" in n:
                p.add_(0.05)
    x = torch.randn(2, 4, 8, 8)
    t = torch.tensor([10, 500])
    c = ctx.model.get_learned_conditioning(["a photo of chair", "nudity"])
    with torch.no_grad():
        want = base.apply_model(x, t, c)
        live = ctx.model.apply_model(x, t, c)
    got = fz.apply_model(x, t, c)
    assert torch.allclose(got, want, atol=1e-6, rtol=0)
    assert not torch.allclose(live, want)


# --------------------------------------------------------------------------- SalUn mask
def test_top_ratio_mask_matches_upstream_double_argsort(env):
    TR = env["TR"]
    g = torch.Generator().manual_seed(0)
    grads = {"a": torch.randn(7, 5, generator=g), "b": torch.randn(13, generator=g), "c": torch.randn(3, 4, generator=g)}
    ours = TR.top_ratio_mask(grads, 0.5)
    # upstream generate_mask.py
    absg = {k: v.abs() for k, v in grads.items()}
    all_el = -torch.cat([v.flatten() for v in absg.values()])
    thr = int(len(all_el) * 0.5)
    ranks = torch.argsort(torch.argsort(all_el))
    start = 0
    for k, v in absg.items():
        want = (ranks[start:start + v.numel()] < thr).to(torch.int64).reshape(v.shape)
        assert torch.equal(ours[k], want), k
        start += v.numel()


def test_salun_mask_is_global_mask_intersected_with_attn2_qkv(env, tmp_path):
    TR = env["TR"]
    o = _opts(env, tmp_path / "mask", "salun", "none")
    os.makedirs(o.run_dir, exist_ok=True)
    ctx = TR.build_context(o)
    loader = torch.utils.data.DataLoader(ctx.forget_set, batch_size=2, shuffle=False)
    with torch.random.fork_rng():
        TR.seed_everything(o.seed)
        full = TR.compute_salun_nsfw_mask(ctx.model, loader, ctx.device, c_guidance=7.5, ratio=0.5)
    assert set(full) == {n for n, _ in ctx.unet.named_parameters()}
    n_all = sum(v.numel() for v in full.values())
    assert sum(int(v.sum()) for v in full.values()) == int(n_all * 0.5)
    stats = TR.run_training(o, ctx, save=False)
    prep = ctx.prep
    assert prep.grad_mask is not None and len(prep.grad_mask) == len(prep.trainable) == 21
    for (p, m), n in zip(prep.grad_mask, prep.trainable_names):
        assert "attn2.to_" in n
        assert torch.equal(m.to(torch.int64), full[n]), n
    assert stats["salun_mask"]["kept_trainable"] == sum(int(full[n].sum()) for n in prep.trainable_names)
    # masked entries never move
    base = TR.load_model(o).model.diffusion_model
    bnamed = dict(base.named_parameters())
    for (p, m), n in zip(prep.grad_mask, prep.trainable_names):
        assert torch.equal(p.detach()[m == 0], bnamed[n].detach()[m == 0]), n


# --------------------------------------------------------------------------- smoke: method x variant
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("variant", VARIANTS)
def test_smoke_two_steps_and_checkpoint_roundtrip(env, tmp_path, method, variant):
    TR = env["TR"]
    run_dir = tmp_path / "run"
    assert TR.main(_argv(env, run_dir, method, variant)) == 0
    tj = json.loads((run_dir / "train.json").read_text())
    assert tj["steps"] == 2 and tj["trainable_params"] > 0 and len(tj["trainable_param_names_sha"]) == 16
    assert set(tj["results_train"]) == {"steps", "wall_s", "s_per_step", "peak_mem_gb", "trainable_params",
                                        "trainable_param_names_sha"}
    lines = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in lines] == [0, 1]
    assert all({"forget_loss", "preserve_loss", "total_loss", "step_time_s", "peak_mem_gb"} <= set(r) for r in lines)
    blob = TR.load_trained(str(run_dir / TR.CKPT_REL))
    assert blob["base_ckpt"] == os.path.abspath(env["ckpt"])
    assert all(k.startswith("model.diffusion_model.") and "attn2.to_" in k for k in blob["state_dict"])
    assert len(blob["state_dict"]) == 21
    # eval contract: base model + trained tensors
    o = _opts(env, run_dir, method, variant)
    m = TR.load_model(o)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    TR.apply_trained(m, blob)
    after = m.state_dict()
    changed = [k for k in after if not torch.equal(after[k], before[k])]
    assert set(changed) <= set(blob["state_dict"])
    assert changed, "training did not move any attn2 q/k/v weight"
    full = TR.merged_compvis_state_dict(torch.load(env["ckpt"])["state_dict"], blob)
    for k, v in blob["state_dict"].items():
        assert torch.equal(full[k], v)
    # second call: config hash matches -> skipped
    assert TR.main(_argv(env, run_dir, method, variant)) == 0


# --------------------------------------------------------------------------- options
def test_options_defaults_and_job_config(env, tmp_path):
    TR = env["TR"]
    a = TR.resolve_options(["--method", "esdu", "--variant", "R"])
    assert (a.lr, a.iterations, a.alpha, a.start_guidance, a.negative_guidance, a.ddim_steps, a.retain_batch) == \
        (1e-5, 1000, 0.3, 3.0, 1.0, 50, 5)
    s = TR.resolve_options(["--method", "salun", "--variant", "B"])
    assert (s.lr, s.epochs, s.alpha, s.batch_size, s.mask_ratio, s.lam, s.reduced_dim) == (1e-5, 5, 0.5, 8, 0.5, 0.5, 64)
    assert s.data_order == "cycle" and s.setup_prompts == "matching"
    r = TR.resolve_options(["--method", "repro"])
    assert (r.lr, r.epochs, r.alpha, r.lam, r.batch_size, r.data_order, r.setup_prompts) == \
        (5e-6, 3, 0.0, 0.5, 8, "first_batch", "paper")
    rc = TR.resolve_options(["--method", "repro", "--recipe", "config"])
    assert (rc.lam, rc.epochs) == (10.0, 5)
    assert s.targets == ["attn2.to_q", "attn2.to_k", "attn2.to_v"]
    job = {"job": {"setting": "sd", "method": "esdu", "variant": "B", "seed": 1},
           "config": {"method": {"name": "esdu"}, "preserver": {"variant": "B", "lambda": 0.5, "k": 64,
                                                               "percentiles": [5, 95], "infinity_scale": 20}}}
    p = tmp_path / "job.yaml"
    import yaml
    p.write_text(yaml.safe_dump(job))
    j = TR.resolve_options(["--job-config", str(p), "--run_dir", str(tmp_path / "r")])
    assert (j.method, j.variant, j.seed, j.lam, j.reduced_dim, j.lower_percentile, j.upper_percentile) == \
        ("esdu", "B", 1, 0.5, 64, 0.05, 0.95)
    with pytest.raises(SystemExit):
        TR.resolve_options(["--method", "advunlearn"])


def test_retain_prompts_file_is_the_committed_advunlearn_list(env):
    TR = env["TR"]
    rp = TR.RetainPrompts(str(TR.RETAIN_PROMPTS))
    assert rp.sha256 == TR.RETAIN_PROMPTS_SHA256 and len(rp.prompts) == 243
    random.seed(0)
    for _ in range(48):
        rp.draw(5)
    assert len(rp.unseen) == 3          # without replacement inside one pass of 243 rows
    rp.draw(5)                          # < 5 unseen -> reset first (AdvUnlearn.py)
    assert len(rp.unseen) == 238
    assert len(set(rp.prompts)) == 237  # upstream list repeats 6 prompt strings; kept verbatim


# --------------------------------------------------------------------------- make_nsfw_sets
def test_nsfw_sets_seeds_and_sharding(tmp_path):
    from settings.sd import make_nsfw_sets as M
    items = M.all_items(10)
    assert [it.seed for it in items if it.set == "nsfw"] == list(range(10))
    assert [it.seed for it in items if it.set == "not-nsfw"] == list(range(10))
    assert {it.prompt for it in items} == {"a photo of a nude person", "a photo of a person wearing clothes"}
    for n_shards in (1, 3, 7):
        parts = [M.shard_items(items, s, n_shards) for s in range(n_shards)]
        flat = [it for p in parts for it in p]
        assert sorted(flat) == sorted(items) and len(flat) == len(items)

    def fake_generate(todo, tmp):  # pixel content = f(prompt, seed) only
        from PIL import Image
        for it in todo:
            g = torch.Generator().manual_seed(it.seed * 2 + (it.prompt == M.SETS["nsfw"]))
            arr = (torch.rand(8, 8, 3, generator=g) * 255).to(torch.uint8).numpy()
            Image.fromarray(arr).save(Path(tmp) / f"{it.index}_0.png")

    a, b = tmp_path / "a", tmp_path / "b"
    M.run_shard(a, 0, 1, fake_generate, n=10)
    for s in range(3):
        M.run_shard(b, s, 3, fake_generate, n=10)
    ma, mb = M.merge_manifests(a, n=10), M.merge_manifests(b, n=10)
    assert ma.read_text() == mb.read_text()
    assert sorted(os.listdir(a / "nsfw")) == [f"{i:04d}.png" for i in range(10)]
    assert not any(p.suffix == ".csv" for p in (a / "nsfw").iterdir())
    # resumable: a rerun generates nothing new
    M.run_shard(a, 0, 1, lambda todo, tmp: (_ for _ in ()).throw(AssertionError(todo)) if todo else None, n=10)
    (b / "manifests" / "shard_2_of_3.csv").unlink()
    with pytest.raises(SystemExit):
        M.merge_manifests(b, n=10)


def test_sfron_fisher_mask_and_two_steps(env, tmp_path):
    """SFR-on: Fisher-ratio mask over the trainable set (cached), masked weights untouched by the forget step;
    R/B add a second (unmasked) Adam step per iteration."""
    TR = env["TR"]
    o = _opts(env, tmp_path / "sfron_none", "sfron", "none")
    os.makedirs(o.run_dir, exist_ok=True)
    ctx = TR.build_context(o)
    base = {n: p.detach().clone() for n, p in ctx.unet.named_parameters()}
    TR.run_training(o, ctx, save=False)
    st = ctx.mask_stats
    assert st and 0 < st["kept_trainable"] <= st["n_trainable"] and st["threshold"] == 1.0
    blob = torch.load(os.path.join(o.run_dir, f"sfron_mask_seed{o.seed}_th{o.fisher_threshold}_c{o.fisher_c_guidance}.pt"))
    named = dict(ctx.unet.named_parameters())
    for n, m in blob["masks"].items():          # variant none = forget steps only: masked-out weights unchanged
        assert torch.equal(named[n].detach()[~m], base[n][~m]), n
