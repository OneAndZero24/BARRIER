"""End-to-end checks of the single checkpoint contract (settings/common/ckpt.py) on CPU, tiny models, no downloads.

For every trainer (SD esdu / salun / repro, AdvUnlearn, Flux eraseanything / esd / nsfw_port / repro) and the attack
runner: train 2 steps -> the trainer writes ckpt/manifest.json + ckpt/trained_modules.safetensors -> the eval loader
(settings/sd/eval.py ``load_unet``, settings/flux/eval.py ``load_transformer``: ``from_pretrained`` of a saved tiny
diffusers base + the contract) -> the loaded trained entries equal the trained tensors exactly, every other entry
equals the base. SD also checks CompVis <-> diffusers (against diffusers' own converter). Last: eval finds the
training run through the job config's ``upstream`` (exp/registry.py + exp/runs.py layout).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
pytest.importorskip("safetensors")
yaml = pytest.importorskip("yaml")

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

from settings.common import ckpt as C  # noqa: E402

PREFIX = C.COMPVIS_UNET_PREFIX


def _convert():
    from diffusers.pipelines.stable_diffusion.convert_from_ckpt import (convert_ldm_unet_checkpoint,
                                                                         create_unet_diffusers_config)
    return convert_ldm_unet_checkpoint, create_unet_diffusers_config


def compvis_unet_to_diffusers(cv_state: dict, ldm_cfg: dict, image_size: int):
    """(diffusers config, diffusers state dict) of a CompVis UNet state dict via diffusers' converter."""
    convert, make_cfg = _convert()
    dcfg = make_cfg(ldm_cfg, image_size=image_size)
    full = {k: v for k, v in cv_state.items() if k.startswith(PREFIX)}     # UNet part of an LDM state dict
    return dcfg, convert(dict(full), dcfg)          # the converter pops from its input


def save_diffusers_unet(dcfg: dict, state: dict, base_dir: Path) -> Path:
    unet = diffusers.UNet2DConditionModel(**dcfg)
    unet.load_state_dict(state, strict=True)
    unet.save_pretrained(str(base_dir / "unet"))
    return base_dir


def assert_loaded(loaded: dict, base: dict, trained: dict):
    """Trained entries == trained tensors exactly; every other entry == base exactly; training moved something."""
    assert set(trained) <= set(loaded)
    for k, v in loaded.items():
        ref = trained[k] if k in trained else base[k]
        assert torch.equal(v, ref.to(v.dtype)), k
    assert any(not torch.equal(trained[k].to(base[k].dtype), base[k]) for k in trained), "training moved nothing"


def assert_manifest(run_dir: Path, setting: str, n_keys: int, writer: str) -> dict:
    man = json.loads((run_dir / "ckpt" / "manifest.json").read_text())
    assert (man["format"], man["setting"], man["file"], man["dtype"]) == \
        ("barrier-modules-v1", setting, "trained_modules.safetensors", "float32")
    assert man["component"] == {"sd": "unet", "flux": "transformer"}[setting]
    assert man["n_keys"] == n_keys and man["writer"] == writer
    assert man["sha256"] == C.file_sha256(run_dir / "ckpt" / "trained_modules.safetensors")
    return man


# =========================================================================== SD key mapping vs diffusers' converter
@pytest.fixture(scope="module")
def ldm():
    import sd_tiny_ldm as T
    T.stub_missing_ldm_deps()
    try:
        from settings.sd import train as TR
        TR._sd()                                  # SD/ (ldm) on sys.path
        from ldm.modules.diffusionmodules.openaimodel import UNetModel
    except ImportError as exc:  # pragma: no cover
        pytest.skip(f"SD deps unavailable: {exc}")
    return dict(T=T, TR=TR, UNetModel=UNetModel)


def _sd_v1_tiny_width_cfg() -> dict:
    """SD v1 UNet layout (4 levels, 2 res blocks, 16 SpatialTransformers) at toy width."""
    cfg = yaml.safe_load((ROOT / "SD/configs/stable-diffusion/v1-inference.yaml").read_text())
    cfg["model"]["params"]["unet_config"]["params"].update(model_channels=32, context_dim=16, use_checkpoint=False)
    return cfg


@pytest.mark.parametrize("layout", ["sd_v1", "test_tiny"])
def test_compvis_diffusers_mapping_matches_diffusers_converter(ldm, layout):
    cfg = _sd_v1_tiny_width_cfg() if layout == "sd_v1" else ldm["T"].tiny_config()
    torch.manual_seed(0)
    cv = ldm["UNetModel"](**cfg["model"]["params"]["unet_config"]["params"])
    cv_state = {PREFIX + k: v for k, v in cv.state_dict().items()}
    _, df_state = compvis_unet_to_diffusers(cv_state, cfg, 64)
    lpb = C.sd_layers_per_block(cfg)
    qkv = {k: v for k, v in cv_state.items() if any(f".attn2.{t}.weight" in k for t in ("to_q", "to_k", "to_v"))}
    assert (lpb, len(qkv)) == ((2, 48) if layout == "sd_v1" else (1, 21))
    mapped = C.compvis_to_diffusers_unet_state(qkv, lpb)
    assert len(mapped) == len(qkv)
    for k, v in mapped.items():
        assert torch.equal(df_state[k], v), k
    back = C.diffusers_to_compvis_unet_state(mapped, lpb)
    assert set(back) == set(qkv) and all(torch.equal(back[k], qkv[k]) for k in qkv)
    if layout == "sd_v1":       # the 16 attn2 blocks of SD v1: 6 down, 1 mid, 9 up
        blocks = {k.split(".transformer_blocks")[0] for k in mapped}
        assert len(blocks) == 16 and sum(b.startswith("down_blocks") for b in blocks) == 6
        assert sum(b.startswith("up_blocks") for b in blocks) == 9 and "mid_block.attentions.0" in blocks
    with pytest.raises(KeyError):
        C.compvis_to_diffusers_unet_key(PREFIX + "input_blocks.1.0.in_layers.0.weight", lpb)


# =========================================================================== SD trainer (esdu / salun / repro)
@pytest.fixture(scope="module")
def sd_env(ldm, tmp_path_factory):
    T = ldm["T"]
    tmp = tmp_path_factory.mktemp("sd_contract")
    cfg, ckpt = T.write_tiny_model(tmp)
    T.write_image_set(tmp / "nsfw", 8, seed=1)
    T.write_image_set(tmp / "not-nsfw", 8, seed=2)
    base_ldm = torch.load(ckpt)["state_dict"]
    dcfg, df_state = compvis_unet_to_diffusers(base_ldm, T.tiny_config(), T.IMAGE_SIZE)
    base_dir = save_diffusers_unet(dcfg, df_state, tmp / "base_diffusers")
    return dict(ldm, tmp=tmp, cfg=str(cfg), ckpt=str(ckpt), base_ldm=base_ldm, dcfg=dcfg, base_dir=base_dir)


def _sd_argv(env, run_dir, method, variant):
    t = env["tmp"]
    return ["--method", method, "--variant", variant, "--run_dir", str(run_dir), "--sd_config", env["cfg"],
            "--sd_ckpt", env["ckpt"], "--nsfw_data", str(t / "nsfw"), "--not_nsfw_data", str(t / "not-nsfw"),
            "--image_size", str(env["T"].IMAGE_SIZE), "--steps", "2", "--batch_size", "2", "--setup_batch_size", "4",
            "--reduced_dim", "4", "--ddim_steps", "5", "--retain_batch", "2", "--device", "cpu"]


def _train_sd(env, run_dir, method, variant="B") -> dict:
    TR = env["TR"]
    assert TR.main(_sd_argv(env, run_dir, method, variant)) == 0
    return TR.load_trained(str(run_dir / TR.CKPT_REL))


@pytest.mark.parametrize("method", ["esdu", "salun", "repro"])
def test_sd_trainer_writes_contract_and_eval_loads_it(sd_env, tmp_path, method):
    from settings.sd.eval import load_unet
    TR = sd_env["TR"]
    run_dir = tmp_path / "run"
    blob = _train_sd(sd_env, run_dir, method)
    man = assert_manifest(run_dir, "sd", 21, "settings.sd.train")
    assert man["base_model"] == "CompVis/stable-diffusion-v1-4" and man["layers_per_block"] == 1
    trained = C.compvis_to_diffusers_unet_state(blob["state_dict"], 1)
    assert sorted(trained) == man["keys"]

    unet, wid = load_unet(str(sd_env["base_dir"]), str(run_dir))
    base_unet, wid0 = load_unet(str(sd_env["base_dir"]), "base")
    assert wid == "sha256:" + man["sha256"][:16] and wid0 == "base"
    loaded = unet.state_dict()
    assert_loaded(loaded, base_unet.state_dict(), trained)

    # CompVis <-> diffusers: the trained CompVis LDM (base ckpt + unet_trained.pt) through diffusers' converter
    # equals the eval-loaded UNet entry for entry; and the contract maps back onto the CompVis tensors.
    merged = TR.merged_compvis_state_dict(sd_env["base_ldm"], blob)
    _, conv = compvis_unet_to_diffusers(merged, sd_env["T"].tiny_config(), sd_env["T"].IMAGE_SIZE)
    assert set(conv) == set(loaded) and all(torch.equal(conv[k], loaded[k]) for k in loaded)
    state, _ = C.read_modules(run_dir, "sd", verify_sha=True)
    back = C.diffusers_to_compvis_unet_state(state, 1)
    assert set(back) == set(blob["state_dict"]) and all(torch.equal(back[k], blob["state_dict"][k]) for k in back)

    # run from before the contract: the skipped re-run writes the same contract from ckpts/unet_trained.pt
    sha = man["sha256"]
    (run_dir / "ckpt" / "manifest.json").unlink()
    (run_dir / "ckpt" / "trained_modules.safetensors").unlink()
    assert TR.main(_sd_argv(sd_env, run_dir, method, "B")) == 0
    assert C.read_manifest(run_dir)["sha256"] == sha


# =========================================================================== AdvUnlearn
@pytest.fixture(scope="module")
def adv(ldm):
    try:
        from settings.sd import advunlearn as A
        A.upstream()
    except ImportError as exc:  # pragma: no cover
        pytest.skip(f"AdvUnlearn deps unavailable: {exc}")
    import test_settings_sd_advunlearn as AT
    return A, AT


def _compvis_fake_ldm(ldm, AT, unet_params):
    """test_settings_sd_advunlearn.FakeLDM with a real (tiny) CompVis UNetModel, so the names are CompVis's."""
    torch.manual_seed(1234)
    model = AT.FakeLDM(AT.FakeTextEncoder(), AT.FakeTokenizer())
    model.model.diffusion_model = ldm["UNetModel"](**unet_params)
    with torch.no_grad():                         # zero-init output convs would make eps constant
        for p in model.model.diffusion_model.parameters():
            if p.dim() > 1 and p.abs().sum() == 0:
                p.normal_(0, 0.02)
    return model


def test_advunlearn_writes_contract_and_eval_loads_it(ldm, adv, tmp_path):
    import copy
    from settings.sd.eval import load_unet
    A, AT = adv
    T = ldm["T"]
    cfg = T.tiny_config()
    params = dict(cfg["model"]["params"]["unet_config"]["params"], context_dim=AT.D_CTX, use_checkpoint=False)
    cfg["model"]["params"]["unet_config"]["params"] = params
    cfg_path = tmp_path / "tiny_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    run_dir = tmp_path / "run"
    o = AT.make_opts(A, variant="R", run_dir=str(run_dir), sd_config=str(cfg_path), iterations=2, warmup_iter=1,
                     ddim_steps=2)
    model = _compvis_fake_ldm(ldm, AT, params)
    base_cv = {k: v.clone() for k, v in model.model.diffusion_model.state_dict().items()}
    A.seed_everything(o.seed)
    tok, te = model._tok, model._te[0]
    ctx = A.make_context(o, model=model, model_orig=copy.deepcopy(model), sampler=AT.FakeSampler(model),
                         tokenizer=tok, custom_text_encoder=te, all_embeddings=te.get_all_embedding().unsqueeze(0),
                         devices=["cpu", "cpu"])
    prep = A.prepare_training(o, ctx)
    A.advunlearn_steps(o, ctx, prep)
    A.save_checkpoint(o, ctx, prep)
    assert (run_dir / "ckpts" / "MANIFEST.json").exists() and (run_dir / "ckpts" / A.QKV_CKPT).exists()
    man = assert_manifest(run_dir, "sd", 21, "settings.sd.advunlearn")
    assert man["layers_per_block"] == 1

    trained_cv = {PREFIX + n: p.detach().clone() for n, p in ctx.unet.named_parameters()
                  if any(f".attn2.{t}.weight" in n for t in ("to_q", "to_k", "to_v"))}
    trained = C.compvis_to_diffusers_unet_state(trained_cv, 1)
    assert sorted(trained) == man["keys"]
    assert all(torch.equal(v, trained[k]) for k, v in torch.load(run_dir / "ckpts" / A.QKV_CKPT).items())

    dcfg, df_state = compvis_unet_to_diffusers({PREFIX + k: v for k, v in base_cv.items()}, cfg, 64)
    base_dir = save_diffusers_unet(dcfg, df_state, tmp_path / "base")
    unet, _ = load_unet(str(base_dir), str(run_dir))
    base_unet, _ = load_unet(str(base_dir), "base")
    assert_loaded(unet.state_dict(), base_unet.state_dict(), trained)


# =========================================================================== Flux
FLUX_CASES = [("eraseanything", "B"), ("esd", "R"), ("nsfw_port", "B"), ("repro", "B")]


def _tiny_diffusers_flux(seed=0):
    import flux_helpers as H
    torch.manual_seed(seed)
    return diffusers.FluxTransformer2DModel(
        patch_size=1, in_channels=4 * H.C_LAT, num_layers=3, num_single_layers=1, attention_head_dim=H.DIM,
        num_attention_heads=1, joint_attention_dim=H.TXT_DIM, pooled_projection_dim=H.POOL_DIM,
        guidance_embeds=True, axes_dims_rope=(2, 2, 4))


@pytest.mark.parametrize("method,variant", FLUX_CASES)
def test_flux_trainer_writes_contract_and_eval_loads_it(tmp_path, method, variant):
    import flux_helpers as H
    from settings.flux import ckpt as flux_ckpt
    from settings.flux import train as FT
    from settings.flux.eval import load_transformer
    from settings.flux.lora import merged_state_dict
    ov = dict(H.TINY_OVERRIDES, **({"epochs": 1} if method in ("nsfw_port", "repro") else {"steps": 2}))
    o = FT.resolve_options(["--method", method, "--variant", variant, "--seed", "0"], **ov)
    o.run_dir = str(tmp_path / "run")
    ctx = H.tiny_context(n_forget=2)
    stats = FT.stage_train(o, FT.run_config_hash(o), FT.RunLogger(o.run_dir, {}), ctx=ctx)
    assert stats["steps"] == 2
    run_dir = Path(o.run_dir)
    trained = {k: v.detach().clone() for k, v in merged_state_dict(ctx.prep.modules).items()}
    assert len(trained) == 8                     # 2 blocks x (ff, ff_context) x (weight, bias)
    man = assert_manifest(run_dir, "flux", 8, "settings.flux.train")
    assert sorted(trained) == man["keys"] and man["method"] == method
    assert man["parametrization"] == FT.METHODS[method]["param"]
    assert flux_ckpt.checkpoint_complete(run_dir)          # native checkpoint.json kept

    base_dir = tmp_path / "base"
    _tiny_diffusers_flux().save_pretrained(str(base_dir / "transformer"))
    tr, wid = load_transformer(str(base_dir), str(run_dir))
    base_tr, wid0 = load_transformer(str(base_dir), "base")
    assert wid.startswith("sha256:") and wid0 == "base"
    assert_loaded(tr.state_dict(), base_tr.state_dict(), trained)

    # run from before the contract: the skipped re-run writes ckpt/manifest.json from checkpoint.json
    sha = man["sha256"]
    (run_dir / "ckpt" / "manifest.json").unlink()
    FT.stage_train(o, FT.run_config_hash(o), FT.RunLogger(o.run_dir, {}), ctx=None)
    assert C.read_manifest(run_dir)["sha256"] == sha


# =========================================================================== attack runner
def test_attack_runner_loads_the_contract(sd_env, tmp_path):
    """SD: the job config's upstream training run -> materialised full UNet == eval-loaded UNet.
    Flux: the generator weights are the contract file of the upstream run."""
    from settings.attacks import generators as G
    from settings.attacks import run as R
    from settings.sd.eval import load_unet
    root = tmp_path / "results" / "sd"
    train_dir = root / "sd.esdu.B.s0" / "aaaaaaaaaaaa"
    _train_sd(sd_env, train_dir, "esdu")
    run = root / "sd.esdu.B.s0.attack" / "bbbbbbbbbbbb"
    run.mkdir(parents=True)
    jc = {"job": {"seed": 0, "variant": "B", "setting": "sd", "method": "esdu", "kind": "attack"},
          "config": {"method": {"name": "esdu"}, "attack": {"protocol": "stereo", "n_prompts": 95}},
          "upstream": {"sd.esdu.B.s0": "aaaaaaaaaaaa"}}
    (run / "config.resolved.yaml").write_text(yaml.safe_dump(jc))
    o = R.resolve_options(["--job-config", str(run / "config.resolved.yaml"), "--run_dir", str(run),
                           "--base_model", str(sd_env["base_dir"]), "--device", "cpu"])
    assert Path(o.target) == train_dir.resolve()
    shard = R.Shard(o, 0, 1, gen_factory=None, scorer=None,
                    unet_factory=lambda man, out: G.materialize_full_unet(man, out, o.base_model))
    full = torch.load(shard.target_for_generation())
    unet, _ = load_unet(str(sd_env["base_dir"]), str(train_dir))
    ref = unet.state_dict()
    assert set(full) == set(ref) and all(torch.equal(full[k], ref[k]) for k in ref)

    # no checkpoint -> clear error naming the contract
    empty = root / "sd.salun.B.s0" / "cccccccccccc"
    empty.mkdir(parents=True)
    o2 = R.resolve_options(["--setting", "sd", "--target", str(empty), "--method", "salun", "--run_dir",
                            str(tmp_path / "r2"), "--base_model", str(sd_env["base_dir"])])
    with pytest.raises(SystemExit, match="manifest"):
        R.Shard(o2, 0, 1, gen_factory=None, scorer=None, unet_factory=lambda m, out: out).target_unet()

    # Flux: weights = the contract's file (not "any .safetensors": lora.safetensors sits next to it)
    fdir = tmp_path / "flux_run"
    C.write_modules(fdir, "flux", {"transformer_blocks.1.ff.net.0.proj.weight": torch.ones(32, 8)})
    (fdir / "ckpt" / "lora.safetensors").write_bytes(b"")
    o3 = R.resolve_options(["--setting", "flux", "--target", str(fdir), "--method", "eraseanything",
                            "--run_dir", str(tmp_path / "r3")])
    w = R.Shard(o3, 0, 1, gen_factory=None, scorer=None).target_for_generation()
    assert Path(w) == fdir / "ckpt" / "trained_modules.safetensors"
    fresh = _tiny_diffusers_flux()
    before = {k: v.clone() for k, v in fresh.state_dict().items()}
    C.apply_trained_modules(fresh, C.load_state_dict_file(w))
    after = fresh.state_dict()
    for k in after:
        want = torch.ones(32, 8) if k == "transformer_blocks.1.ff.net.0.proj.weight" else before[k]
        assert torch.equal(after[k], want), k


# =========================================================================== eval <- exp upstream resolution
@pytest.mark.parametrize("setting,method", [("sd", "esdu"), ("flux", "eraseanything")])
def test_eval_finds_training_ckpt_through_upstream(tmp_path, monkeypatch, setting, method):
    """Run dirs laid out by exp (results_root/<setting>/<job_id>/<hash>/, config.resolved.yaml from the real plan):
    the main job evaluates its own run, the neighbour job the upstream training run of its job config (not a
    sibling run of the same job id with another hash), refs the base model; paired metrics find
    {setting}.base.ref.s0's images through the same upstream."""
    from exp import runs
    from exp.registry import expand, load_plan
    from settings.eval import pipeline as P
    from settings.eval.run import make_ctx
    monkeypatch.delenv("BARRIER_JOB_ID", raising=False)
    for k in ("BARRIER_SD_BASE_REF", "BARRIER_FLUX_BASE_REF", "BARRIER_COCO_REF_DIR"):
        monkeypatch.delenv(k, raising=False)
    jobs = {j.job_id: j for j in expand(load_plan(), selection={})}
    main = jobs[f"{setting}.{method}.B.s0"]
    nb = jobs[f"{setting}.{method}.B.s0.neighbour"]
    ref = jobs[f"{setting}.base.ref.s0"]
    assert nb.resolved["upstream"] == {main.job_id: main.config_hash, ref.job_id: ref.config_hash}
    root = tmp_path / "results"
    dirs = {j.job_id: runs.init_run_dir(runs.run_dir(root, setting, j.job_id, j.config_hash), j.resolved,
                                        j.config_hash) for j in (main, nb, ref)}
    C.write_modules(dirs[main.job_id], setting, {"w": torch.ones(2)}, writer="test")
    decoy = runs.run_dir(root, setting, main.job_id, "0" * 12)       # same job id, other config hash
    C.write_modules(decoy, setting, {"w": torch.zeros(2)}, writer="test")

    def ctx_of(job):
        d = dirs[job.job_id]
        return make_ctx(["--setting", setting, "--job-config", str(d / "config.resolved.yaml"), "--run_dir", str(d),
                         "--stage", "eval"], backends=object())[1]

    c_main, c_nb, c_ref = ctx_of(main), ctx_of(nb), ctx_of(ref)
    assert Path(c_main.source) == dirs[main.job_id]
    assert Path(c_nb.source).resolve() == dirs[main.job_id].resolve()
    assert c_ref.source == "base"
    assert (c_main.job["job_id"], c_nb.job["job_id"], c_ref.job["job_id"]) == (main.job_id, nb.job_id, ref.job_id)
    assert c_nb.sets == ["neighbour"] and c_nb.job["kind"] == "neighbour"
    # the neighbour job's model weights are the upstream training run's checkpoint
    path, _, wid = P.weights_fingerprint(c_nb.source, setting)
    assert path.resolve() == (dirs[main.job_id] / "ckpt" / "trained_modules.safetensors").resolve()
    assert wid == "sha256:" + C.read_manifest(dirs[main.job_id])["sha256"][:16]
    assert c_nb.fingerprint()["weights"] == wid
    # paired metrics: the base ref job's images (same generator settings, weights "base") are found
    P.check_fingerprint(c_ref, "neighbour")
    got = P.base_gen_dir(c_nb, "neighbour")
    assert got is not None and got.resolve() == (dirs[ref.job_id] / "gen" / "neighbour").resolve()
    P.check_fingerprint(c_ref, "coco")
    got = P.base_gen_dir(c_main, "coco")
    assert got is not None and got.resolve() == (dirs[ref.job_id] / "gen" / "coco").resolve()
    # main job without a checkpoint: loading fails with the contract, it does not guess another run
    os.remove(dirs[main.job_id] / "ckpt" / "manifest.json")
    with pytest.raises(FileNotFoundError, match="manifest"):
        P.weights_fingerprint(ctx_of(main).source, setting)
