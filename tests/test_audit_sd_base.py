"""D28: ONE SD base (the non-EMA UNet + VAE + text encoder of sd-v1-4-full-ema.ckpt) for every SD method,
eval, attack, training-set generation and base reference.

Tiny layout: a CompVis checkpoint with a CLIP cond stage and a different ``model_ema.*`` copy
(sd_tiny_ldm.write_tiny_clip_model) and its converted diffusers dir (sd_tiny_ldm.tiny_convert_builder, diffusers'
own converter functions, cached + manifested by settings/eval/base_model.py) = the tiny stand-in for the
converted sd-v1-4-full-ema.ckpt. Every entrypoint's model must hold exactly those UNet / VAE / text-encoder
tensors, and with BARRIER_SD_CKPT set no code path may call ``from_pretrained`` on the HF id (the guard raises).
"""
import csv
import importlib.util
import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("omegaconf")
pytest.importorskip("pytorch_lightning")
pytest.importorskip("diffusers")
pytest.importorskip("transformers")

import sd_tiny_ldm as T  # noqa: E402
from audit_helpers import tensor_key  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HF = "CompVis/stable-diffusion-v1-4"


# ----------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def base(tmp_path_factory):
    T.stub_missing_ldm_deps()
    try:
        from settings.sd import train as TR
        TR._sd()
    except ImportError as exc:  # pragma: no cover
        pytest.skip(f"SD deps unavailable: {exc}")
    from diffusers import AutoencoderKL, UNet2DConditionModel
    from transformers import CLIPTextModel
    from settings.eval.base_model import build_sd_base_dir, file_sha256
    tmp = tmp_path_factory.mktemp("sd_base")
    cfg, ckpt = T.write_tiny_clip_model(tmp)
    T.write_image_set(tmp / "nsfw", 4, seed=1)
    T.write_image_set(tmp / "not-nsfw", 4, seed=2)
    cache = tmp / "cache"
    d = build_sd_base_dir(ckpt, cache, sd_config=cfg, builder=T.tiny_convert_builder)
    ref = {"unet": UNet2DConditionModel.from_pretrained(d, subfolder="unet").state_dict(),
           "vae": AutoencoderKL.from_pretrained(d, subfolder="vae").state_dict(),
           "text_encoder": CLIPTextModel.from_pretrained(d, subfolder="text_encoder").state_dict()}
    return dict(TR=TR, tmp=tmp, cfg=str(cfg), ckpt=str(ckpt), dir=d, cache=cache, ref=ref, sha=file_sha256(ckpt))


@pytest.fixture
def single_base(base, monkeypatch):
    """BARRIER_SD_CKPT / BARRIER_SD_BASE_DIR set; ``from_pretrained`` on the HF id raises everywhere."""
    from diffusers import DiffusionPipeline, ModelMixin
    from transformers import PreTrainedModel, PreTrainedTokenizerBase
    monkeypatch.setenv("BARRIER_SD_CKPT", base["ckpt"])
    monkeypatch.setenv("BARRIER_SD_BASE_DIR", str(base["dir"]))
    monkeypatch.setenv("BARRIER_EVAL_CACHE", str(base["cache"]))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    calls = []
    for cls in (ModelMixin, DiffusionPipeline, PreTrainedModel, PreTrainedTokenizerBase):
        func = cls.__dict__["from_pretrained"].__func__

        def guard(c, path, *a, _f=func, **k):
            calls.append(str(path))
            if HF in str(path):
                raise AssertionError(f"{c.__name__}.from_pretrained({path!r}) with BARRIER_SD_CKPT set")
            return _f(c, path, *a, **k)
        monkeypatch.setattr(cls, "from_pretrained", classmethod(guard))
    return dict(base, calls=calls)


def _multiset(state: dict, prefix: str = "", drop=("position_ids",)) -> list:
    return sorted(tensor_key(v) for k, v in state.items() if k.startswith(prefix) and not k.endswith(drop))


def assert_same(state: dict, ref: dict, what: str):
    """Exact key + tensor equality (diffusers naming on both sides)."""
    keys = [k for k in ref if not k.endswith("position_ids")]
    assert sorted(k for k in state if not k.endswith("position_ids")) == sorted(keys), what
    for k in keys:
        assert torch.equal(state[k].detach().cpu().float(), ref[k].float()), f"{what}: {k}"


def assert_compvis_is_base(model, ref: dict, what: str):
    """A CompVis LatentDiffusion holds exactly the base's UNet / VAE / text-encoder tensors (renamed)."""
    sd = model.state_dict()
    assert _multiset(sd, "model.diffusion_model.") == _multiset(ref["unet"]), f"{what}: UNet"
    assert _multiset(sd, "first_stage_model.") == _multiset(ref["vae"]), f"{what}: VAE"
    assert _multiset(sd, "cond_stage_model.transformer.") == _multiset(ref["text_encoder"]), f"{what}: text encoder"


# ----------------------------------------------------------------------------- the base itself
def test_d28_tiny_converted_base_is_the_non_ema_ckpt(base):
    """The stand-in base dir = the checkpoint's live (non-EMA) UNet, its VAE and its CLIP text encoder."""
    sd = torch.load(base["ckpt"], map_location="cpu")["state_dict"]
    assert _multiset(base["ref"]["unet"]) == _multiset(sd, "model.diffusion_model.")
    assert _multiset(base["ref"]["unet"]) != _multiset(sd, "model_ema.")
    assert _multiset(base["ref"]["vae"]) == _multiset(sd, "first_stage_model.")
    assert _multiset(base["ref"]["text_encoder"]) == _multiset(sd, "cond_stage_model.transformer.")
    man = json.loads((base["dir"] / "BARRIER_BASE.json").read_text())
    assert man["base_ckpt_sha256"] == base["sha"] and man["extract_ema"] is False


def test_d28_base_dir_env_is_sha_checked(base, tmp_path, monkeypatch):
    from settings.eval.base_model import resolve_sd_base, sd_eval_base
    monkeypatch.setenv("BARRIER_SD_CKPT", base["ckpt"])
    monkeypatch.setenv("BARRIER_EVAL_CACHE", str(base["cache"]))
    monkeypatch.delenv("BARRIER_SD_BASE_DIR", raising=False)
    assert sd_eval_base() == base["dir"]                          # per-sha cache, reused
    monkeypatch.setenv("BARRIER_SD_BASE_DIR", str(base["dir"]))
    assert sd_eval_base() == base["dir"]
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "BARRIER_BASE.json").write_text(json.dumps({"base_ckpt_sha256": "0" * 64}))
    monkeypatch.setenv("BARRIER_SD_BASE_DIR", str(foreign))
    with pytest.raises(SystemExit, match="converted from"):
        sd_eval_base()
    with pytest.raises(SystemExit, match="EMA"):
        resolve_sd_base(HF)


# ----------------------------------------------------------------------------- training entries
@pytest.mark.parametrize("method", ["esdu", "salun", "repro"])
def test_d28_sd_train_builds_the_single_base(single_base, tmp_path, method):
    """settings/sd/train.py (esdu, salun, repro): the CompVis model = the base's UNet / VAE / text encoder."""
    b = single_base
    TR = b["TR"]
    argv = ["--method", method, "--variant", "B", "--run_dir", str(tmp_path / "run"), "--sd_config", b["cfg"],
            "--sd_ckpt", b["ckpt"], "--nsfw_data", str(b["tmp"] / "nsfw"), "--not_nsfw_data",
            str(b["tmp"] / "not-nsfw"), "--image_size", str(T.IMAGE_SIZE), "--device", "cpu"]
    o = TR.resolve_options(argv)
    ctx = TR.build_context(o)
    assert_compvis_is_base(ctx.model, b["ref"], f"sd.{method}")
    assert not any(HF in c for c in b["calls"])


def test_d28_advunlearn_builds_the_single_base(single_base, tmp_path):
    """settings/sd/advunlearn.py: trained + frozen CompVis models and the diffusers text encoder of the
    adversarial prompts all = the base; tokenizer from the converted dir."""
    try:
        from settings.sd import advunlearn as A
        A.upstream()
    except ImportError as exc:  # pragma: no cover
        pytest.skip(f"AdvUnlearn deps unavailable: {exc}")
    b = single_base
    o = A.resolve_options(["--run_dir", str(tmp_path / "run"), "--sd_config", b["cfg"]])
    assert o.sd_ckpt == b["ckpt"]                                  # BARRIER_SD_CKPT
    ctx = A.build_context(o)
    assert_compvis_is_base(ctx.model, b["ref"], "advunlearn model")
    assert_compvis_is_base(ctx.model_orig, b["ref"], "advunlearn model_orig")
    assert_same(ctx.custom_text_encoder.text_encoder.state_dict(), b["ref"]["text_encoder"], "advunlearn text encoder")
    assert str(b["dir"]) in b["calls"] and not any(HF in c for c in b["calls"])


# ----------------------------------------------------------------------------- eval entry
def test_d28_sd_eval_builds_the_single_base(single_base, monkeypatch):
    """settings/sd/eval.py (every SD eval, base ref, neighbour eval): UNet / VAE / text encoder = the base,
    both from BARRIER_SD_BASE_DIR and from the per-sha cache; results record base + sha + tokenizer."""
    from settings.eval.base_model import SD_BASE_LABEL, sd_base_record
    from settings.eval.pipeline import eval_config
    from settings.sd.eval import load_pipeline
    b = single_base
    cfg = eval_config("sd")
    for env_dir in (True, False):
        if not env_dir:
            monkeypatch.delenv("BARRIER_SD_BASE_DIR")
        gen = load_pipeline("base", cfg, "cpu")
        assert_same(gen.unet.state_dict(), b["ref"]["unet"], "eval unet")
        assert_same(gen.vae.state_dict(), b["ref"]["vae"], "eval vae")
        assert_same(gen.text_encoder.state_dict(), b["ref"]["text_encoder"], "eval text encoder")
    assert not any(HF in c for c in b["calls"])
    rec = sd_base_record(cfg)
    assert rec["base_ckpt_sha256"] == b["sha"] and rec["base"] == SD_BASE_LABEL and "tokenizer" in rec


# ----------------------------------------------------------------------------- attack entries
def test_d28_attacks_build_the_single_base(single_base, tmp_path, monkeypatch):
    """settings/attacks: full UNets, the SD generator (generate-images.py), UD and CCE all use the converted
    base dir; the HF id is refused as a base; attack results record the base."""
    from settings.attacks import generators as G
    from settings.attacks import protocol as P
    from settings.attacks import run as R
    from settings.attacks.cce import CCERunner
    from settings.attacks.ud import UDRunner
    b = single_base
    monkeypatch.setattr(P.NudeNetScorer, "_make_detector", staticmethod(lambda: object()))
    o = R.resolve_options(["--run_dir", str(tmp_path / "run"), "--setting", "sd", "--method", "base",
                           "--device", "cpu"])
    R.default_components(o)
    assert o.base_model == str(b["dir"])
    full = torch.load(G.materialize_full_unet(None, tmp_path / "u.pt", o.base_model))
    assert_same(full, b["ref"]["unet"], "attack full unet")
    assert G.load_target_unet(None).state_dict().keys() == b["ref"]["unet"].keys()
    assert UDRunner(tmp_path / "ud", tmp_path / "u.pt").base_dir == str(b["dir"])
    assert UDRunner(tmp_path / "ud", tmp_path / "u.pt").env()["BARRIER_SD_BASE_DIR"] == str(b["dir"])
    assert CCERunner(tmp_path / "cce", None).base_model == str(b["dir"])
    gen = G.SDGenerator(None, device="cpu", ddim_steps=2, image_size=T.IMAGE_SIZE)
    assert gen.base_model == str(b["dir"])
    imgs = gen.generate([{"case_number": 0, "prompt": "a photo", "evaluation_seed": 1}], tmp_path / "gen")
    assert imgs[0][0].exists()
    for bad in (lambda: G.SDGenerator(None, base_model=HF), lambda: G.load_target_unet(None, HF),
                lambda: CCERunner(tmp_path / "c", None, base_model=HF).base_model,
                lambda: R.resolve_options(["--run_dir", str(tmp_path / "r"), "--setting", "sd", "--base_model", HF])):
        with pytest.raises(SystemExit, match="EMA"):
            bad()
    rec = R.attack_base_record(o)
    assert rec["base_ckpt_sha256"] == b["sha"] and rec["base"].startswith("SD v1.4 non-EMA")
    assert not any(HF in c for c in b["calls"])


def test_d28_ud_vendored_dataset_loads_the_base_dir(single_base, tmp_path, monkeypatch):
    """UD patch 0003: the x0-dataset generator builds its VAE / tokenizer / text encoder / UNet from
    BARRIER_SD_BASE_DIR (run for real on the tiny base); unset = error, never the HF id."""
    b = single_base
    path = ROOT / "third_party" / "diffusion-mu-attack@5a3e5d37fb87" / "src" / "execs" / "generate_dataset.py"
    spec = importlib.util.spec_from_file_location("ud_generate_dataset", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    prompts = tmp_path / "p.csv"
    with open(prompts, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case_number", "prompt", "evaluation_seed"])
        w.writeheader()
        w.writerow({"case_number": 0, "prompt": "a photo", "evaluation_seed": 3})
    mod.generate_images(str(prompts), str(tmp_path / "ds"), device="cpu", image_size=T.IMAGE_SIZE, ddim_steps=2,
                        num_samples=1, cache_dir=str(tmp_path / "hub"), concept="nudity")
    assert (tmp_path / "ds" / "nudity" / "imgs" / "0_0.png").exists()
    assert {c for c in b["calls"]} == {str(b["dir"])}
    monkeypatch.delenv("BARRIER_SD_BASE_DIR")
    with pytest.raises(SystemExit, match="BARRIER_SD_BASE_DIR"):
        mod.generate_images(str(prompts), str(tmp_path / "ds2"), device="cpu", concept="nudity")


# ----------------------------------------------------------------------------- training images
def test_d28_nsfw_training_sets_come_from_the_single_base(single_base, tmp_path):
    """settings/sd/make_nsfw_sets.py generates D_f / D_r with the converted base (real run through
    SD/eval-scripts/generate-images.py on the tiny base); the manifest records sha + base label."""
    from settings.eval.base_model import SD_BASE_LABEL
    from settings.sd import make_nsfw_sets as M
    b = single_base
    out = tmp_path / "sets"
    assert M.main(["--out_dir", str(out), "--n", "1", "--device", "cpu", "--image_size", str(T.IMAGE_SIZE),
                   "--ddim_steps", "2"]) == 0
    with open(out / "manifests" / "shard_0_of_1.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 and {r["base_ckpt_sha256"] for r in rows} == {b["sha"]}
    assert {r["base_model"] for r in rows} == {SD_BASE_LABEL}
    assert set(b["calls"]) == {str(b["dir"])}
    with pytest.raises(SystemExit):
        M.main(["--out_dir", str(out), "--n", "1", "--base_model_path", HF])


# ----------------------------------------------------------------------------- the one EMA exception
def test_d28_ema_reference_is_the_only_hf_ema_job(single_base, tmp_path, monkeypatch):
    """sd.base_ema.ref.s0 is the only job with eval.base_override (hf_ema, label ema_reference, kind ref, R1, P1,
    tags [repro], not a table row); the override is refused anywhere else; it loads the HF UNet only."""
    from exp.registry import expand
    from settings.eval import base_model as BM
    from settings.eval.pipeline import eval_config
    from settings.sd import eval as SE
    jobs = [j for j in expand() if ((j.resolved.get("config") or {}).get("eval") or {}).get("base_override")]
    assert [j.job_id for j in jobs] == ["sd.base_ema.ref.s0"]
    j = jobs[0]
    ev = j.resolved["config"]["eval"]
    assert (j.kind, j.priority, j.ring, j.table_tags, j.row) == ("ref", "P1", "R1", ("repro",), "diag:base_ema")
    assert ev["base_override"] == "hf_ema" and ev["base_variant_label"] == "ema_reference" and ev["sets"] == ["coco"]
    ok = {"base_override": "hf_ema", "base_variant_label": "ema_reference"}
    assert BM.check_base_override(ok, "sd", "ref", "base") == "hf_ema"
    for args in (("flux", "ref", "base"), ("sd", "main", "esdu"), ("sd", "attack", "base"), ("sd", "neighbour", "esdu")):
        with pytest.raises(SystemExit, match="only for"):
            BM.check_base_override(ok, *args)
    with pytest.raises(SystemExit, match="base_variant_label"):
        BM.check_base_override({"base_override": "hf_ema"}, "sd", "ref", "base")
    with pytest.raises(SystemExit, match="only"):
        BM.check_base_override({"base_override": "ema", "base_variant_label": "ema_reference"}, "sd", "ref", "base")
    # the eval entry refuses it for a main job's resolved config
    from settings.eval.run import make_ctx
    jc = tmp_path / "config.resolved.yaml"
    import yaml
    jc.write_text(yaml.safe_dump({"job": {"job_id": "sd.esdu.B.s0", "method": "esdu", "variant": "B", "seed": 0,
                                          "kind": "main"}, "config": {"eval": ok}}))
    with pytest.raises(SystemExit, match="only for"):
        make_ctx(["--setting", "sd", "--job-config", str(jc), "--run_dir", str(tmp_path / "r"), "--device", "cpu"],
                 backends=object())
    # the EMA reference: HF UNet only (spy), converted VAE / text encoder; distinct base id; labelled record
    seen = []
    monkeypatch.setattr(SE, "load_unet", lambda base, source, dtype=None: (
        seen.append((base, source)), (__import__("diffusers").UNet2DConditionModel.from_pretrained(
            single_base["dir"], subfolder="unet"), "base"))[1])
    cfg = eval_config("sd", {"config": {"eval": ok}})
    gen = SE.load_pipeline("base", cfg, "cpu")
    assert seen == [(BM.HF_SD_ID, "base")]
    assert_same(gen.vae.state_dict(), single_base["ref"]["vae"], "ema-ref vae")
    assert_same(gen.text_encoder.state_dict(), single_base["ref"]["text_encoder"], "ema-ref text encoder")
    with pytest.raises(SystemExit, match="base model only"):
        SE.load_pipeline(str(tmp_path), cfg, "cpu")
    assert BM.base_id("sd", cfg) != BM.base_id("sd", eval_config("sd")) == single_base["sha"]
    rec = BM.sd_base_record(cfg)
    assert rec["base_variant_label"] == "ema_reference" and rec["base_unet"] == BM.HF_SD_ID
    assert rec["base_ckpt_sha256"] == single_base["sha"]
