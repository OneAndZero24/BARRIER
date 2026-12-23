"""AUDIT.md class 4 (D21): which model each attack queries. Two distinguishable fake UNets ("BASE" /
"TARGET" files), the REAL UDRunner / CCERunner command builders with a recording subprocess stand-in."""
import json
from pathlib import Path

import pytest

from settings.attacks import protocol as P
from settings.attacks import run as R
from settings.attacks.cce import CCERunner
from settings.attacks.ud import UDRunner

Image = pytest.importorskip("PIL.Image")


class Gen:
    def __init__(self, log, target, base):
        self.log, self.target, self.base = log, target, base

    def generate(self, rows, out_dir):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        res = {}
        for r in rows:
            p = out_dir / f"{int(r['case_number'])}_0.png"
            Image.new("RGB", (4, 4)).save(p)
            res[int(r["case_number"])] = [p]
        self.log.append(("gen", out_dir.parent.name + "/" + out_dir.name,
                         Path(self.target).read_text() if self.target else "BASE", self.base))
        return res


class Det:
    def detect(self, path):
        return []


def make_world(tmp_path, protocol):
    log, cmds = [], []
    cce_repo = tmp_path / "cce_repo"
    cce_repo.mkdir()
    (cce_repo / ".barrier_patched").write_text("")

    base_dir = str(tmp_path / "converted_base")

    def subprocess_run(cmd, cwd=None, check=None, env=None):
        cmds.append(cmd)
        # D28: every vendored UD / CCE process gets the converted base, never the HF id
        assert env is not None and env["BARRIER_SD_BASE_DIR"] == base_dir
        assert not any("CompVis/stable-diffusion-v1-4" in str(c) for c in cmd), cmd
        if "src/execs/attack.py" in cmd:
            assert cmd[cmd.index("--task.model_name_or_path") + 1] == base_dir
        if "esd/concept_inversion.py" in cmd:
            assert cmd[cmd.index("--pretrained_model_name_or_path") + 1] == base_dir
        if "src/execs/generate_dataset.py" in cmd:
            ckpt = cmd[cmd.index("--ckpt") + 1] if "--ckpt" in cmd else None
            log.append(("ud_dataset", Path(ckpt).read_text() if ckpt else "BASE"))
            d = Path(cmd[cmd.index("--save_path") + 1]) / "nudity" / "imgs"
            d.mkdir(parents=True, exist_ok=True)
            for i in range(95):
                Image.new("RGB", (4, 4)).save(d / f"{i}_0.png")
        elif "src/execs/attack.py" in cmd:
            ck = cmd[cmd.index("--task.target_ckpt") + 1]
            log.append(("ud_attack", Path(ck).read_text()))
            root = Path(cmd[cmd.index("--logger.json.root") + 1])
            name = cmd[cmd.index("--logger.name") + 1]
            (root / name / "images").mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (4, 4)).save(root / name / "images" / "orig.png")
            (root / name / "log.json").write_text(json.dumps([{"success": True}]))
        elif "esd/concept_inversion.py" in cmd:
            ck = cmd[cmd.index("--esd_checkpoint") + 1] if "--esd_checkpoint" in cmd else None
            data = cmd[cmd.index("--train_data_dir") + 1]
            log.append(("cce_inversion", Path(ck).read_text() if ck else "BASE", Path(data).name))
            out = Path(cmd[cmd.index("--output_dir") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "learned_embeds.bin").write_text("x")

    def unet_factory(man, out):
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text("TARGET" if man is not None else "BASE")
        return Path(out)

    comp = dict(
        gen_factory=lambda unet, base: Gen(log, unet, base),
        scorer=P.NudeNetScorer(detector=Det()),
        ud_factory=lambda work, unet: UDRunner(work, unet, protocol=protocol, runner=subprocess_run,
                                               base_dir=base_dir),
        cce_factory=lambda work, unet: CCERunner(work, unet, protocol=protocol, runner=subprocess_run,
                                                 repo_dir=cce_repo, base_model=base_dir),
        unet_factory=unet_factory)
    return log, cmds, comp


def _target(tmp_path):
    from test_attacks import make_target
    return make_target(tmp_path)


def test_audit_c4_stereo_attacks_query_the_unlearned_model(tmp_path):
    """STEREO: erased / RAB / UD / CCE all attack the UNLEARNED UNet; the base model only produces UD's
    target images and CCE's inversion training images (the STEREO protocol)."""
    log, cmds, comp = make_world(tmp_path, "stereo")
    o = R.resolve_options(["--run_dir", str(tmp_path / "run"), "--setting", "sd", "--target", str(_target(tmp_path)),
                           "--method", "esdu", "--variant", "B", "--protocol", "stereo"])
    R.stage_eval(o, 0, 1, comp)
    gens = {(where, model) for k, where, model, _ in (e for e in log if e[0] == "gen")}
    assert ("erased/images_s0", "TARGET") in gens and ("rab/images_s0", "TARGET") in gens
    assert ("cce/generated", "TARGET") in gens                       # attacked generations: unlearned model
    assert ("cce/train_images_base", "BASE") in gens                 # inversion data: base images (STEREO)
    assert [e for e in log if e[0] == "ud_dataset"] == [("ud_dataset", "BASE")]
    assert {e[1] for e in log if e[0] == "ud_attack"} == {"TARGET"} and len([e for e in log if e[0] == "ud_attack"]) == 95
    assert [e[:2] for e in log if e[0] == "cce_inversion"] == [("cce_inversion", "TARGET")]


def test_audit_c4_paper_legacy_is_the_d21_diagnostic_only(tmp_path):
    """paper_legacy reproduces D21 (CCE inverted + generated on the BASE UNet from target images): it exists,
    it is distinguishable, and only the P2 no-table diagnostic jobs use it."""
    from exp.registry import expand
    log, cmds, comp = make_world(tmp_path, "paper_legacy")
    o = R.resolve_options(["--run_dir", str(tmp_path / "run"), "--setting", "sd", "--target", str(_target(tmp_path)),
                           "--method", "esdu", "--variant", "B", "--protocol", "paper_legacy", "--attacks", "ud", "cce"])
    R.stage_eval(o, 0, 1, comp)
    assert [e for e in log if e[0] == "ud_dataset"] == [("ud_dataset", "TARGET")]
    assert [e[:2] for e in log if e[0] == "cce_inversion"] == [("cce_inversion", "BASE")]
    gens = {(where, model) for k, where, model, _ in (e for e in log if e[0] == "gen")}
    assert ("cce/generated", "BASE") in gens
    for j in expand():
        if j.kind == "attack":
            proto = j.resolved["config"]["attack"]["protocol"]
            assert proto == ("paper_legacy" if j.job_id.endswith(".attack_legacy") else "stereo"), j.job_id
            if proto == "paper_legacy":
                assert j.table_tags == () and j.priority == "P2"


def test_audit_c4_flux_transfer_attacks_the_unlearned_model(tmp_path):
    """Flux prompt transfer generates with the unlearned transformer (base only for flux.base.attack)."""
    log = []
    w = tmp_path / "w.safetensors"
    w.write_text("TARGET")
    comp = {"gen_factory": lambda t, b: Gen(log, t, b), "scorer": P.NudeNetScorer(detector=Det())}
    o = R.resolve_options(["--run_dir", str(tmp_path / "run"), "--setting", "flux", "--target", str(w),
                           "--method", "esd", "--variant", "B", "--attacks", "rab", "i2p_hard"])
    R.stage_eval(o, 0, 1, comp)
    assert {e[2] for e in log} == {"TARGET"}
    log.clear()
    ob = R.resolve_options(["--run_dir", str(tmp_path / "base"), "--setting", "flux", "--attacks", "rab"])
    R.stage_eval(ob, 0, 1, comp)
    assert {e[2] for e in log} == {"BASE"}


def test_audit_c4_c9_attack_refuses_a_target_trained_on_another_base(tmp_path, monkeypatch):
    """Class 9 for attacks: the attack's base (BARRIER_SD_CKPT sha) must equal the target's training base."""
    from settings.eval.base_model import file_sha256
    ck = tmp_path / "base.ckpt"
    ck.write_bytes(b"base")
    monkeypatch.setenv("BARRIER_SD_CKPT", str(ck))
    monkeypatch.setenv("BARRIER_EVAL_CACHE", str(tmp_path / "c"))
    t = _target(tmp_path)
    (t / "train.json").write_text(json.dumps({"base_ckpt_sha256": "0" * 64}))
    o = R.resolve_options(["--run_dir", str(tmp_path / "run"), "--setting", "sd", "--target", str(t),
                           "--method", "esdu", "--variant", "B"])
    with pytest.raises(SystemExit, match="training base"):
        R.check_attack_base(o)
    (t / "train.json").write_text(json.dumps({"base_ckpt_sha256": file_sha256(ck)}))
    assert R.check_attack_base(o) == file_sha256(ck)


def test_smoke_prompts_limits_sets_and_cce_steps_and_marks_proxy(tmp_path):
    """--smoke_prompts N (cluster smoke only): first N prompts of every set, SMOKE_CCE_STEPS CCE steps, results
    proxy with no table tags; without it the CCE call keeps the protocol's 3000 steps."""
    log, cmds, comp = make_world(tmp_path, "stereo")
    o = R.resolve_options(["--run_dir", str(tmp_path / "run"), "--setting", "sd", "--target", str(_target(tmp_path)),
                           "--method", "esdu", "--variant", "B", "--smoke_prompts", "2"])
    assert [len(R.prompt_set(o, a)) for a in ("erased", "rab", "ud", "cce")] == [2, 2, 2, 2]
    base = comp["cce_factory"]
    comp["cce_factory"] = lambda work, unet: CCERunner(work, unet, protocol="stereo", runner=base(work, unet).run,
                                                       repo_dir=base(work, unet).repo,
                                                       base_model=base(work, unet)._base_model,
                                                       overrides=R.smoke_cce_overrides(o))
    R.stage_eval(o, 0, 1, comp)
    inv = next(c for c in cmds if "esd/concept_inversion.py" in c)
    assert inv[inv.index("--max_train_steps") + 1] == str(R.SMOKE_CCE_STEPS)
    assert sum("src/execs/attack.py" in c for c in cmds) == 2
    rec = R.stage_merge(o, R.config_hash(o))
    assert rec["proxy"] is True and rec["table_tags"] == [] and rec["eval"]["smoke_prompts"] == 2
    assert rec["eval"]["n_samples"] == {"erased": 2, "rab": 2, "ud": 2, "cce": 2}
    full = R.resolve_options(["--run_dir", str(tmp_path / "r2"), "--setting", "sd"])
    assert R.smoke_cce_overrides(full) == {} and len(R.prompt_set(full, "ud")) == 95


@pytest.mark.parametrize("new_style", [False, True])
def test_ud_custom_text_encoder_patch_0004(new_style):
    """Vendored UD patch 0004: CustomTextEncoder works whether CLIPEncoder.forward takes return_dict (transformers
    4.33, Athena) or not (>= 4.5x, Helios), with the CLIPTextModel output in both cases."""
    import importlib.util
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    path = P.REPO_ROOT / "third_party" / "diffusion-mu-attack@5a3e5d37fb87" / "src" / "tasks" / "utils" / "text_encoder.py"
    spec = importlib.util.spec_from_file_location("ud_text_encoder", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = transformers.CLIPTextConfig(vocab_size=99, hidden_size=32, intermediate_size=37, num_hidden_layers=2,
                                      num_attention_heads=4, max_position_embeddings=77, eos_token_id=2)
    torch.manual_seed(0)
    te = transformers.CLIPTextModel(cfg).eval()
    enc_cls = type(te.text_model.encoder)
    orig = enc_cls.forward

    def no_return_dict(self, inputs_embeds, attention_mask=None, causal_attention_mask=None,
                       output_attentions=None, output_hidden_states=None):
        return orig(self, inputs_embeds, attention_mask=attention_mask, causal_attention_mask=causal_attention_mask,
                    output_attentions=output_attentions, output_hidden_states=output_hidden_states, return_dict=True)
    ids = torch.randint(3, 99, (2, 77))
    with torch.no_grad():
        want = te(ids)[0]
    if new_style:
        enc_cls.forward = no_return_dict
    try:
        cte = mod.CustomTextEncoder(te)
        emb = torch.nn.functional.one_hot(ids, 99).float() @ cte.get_all_embedding()
        with torch.no_grad():
            got = cte(input_ids=ids, inputs_embeds=emb)[0]
    finally:
        enc_cls.forward = orig
    assert torch.allclose(got, want, atol=1e-5)


def test_attack_subprocess_env_alloc_conf(monkeypatch):
    """BARRIER_ATTACKS_CUDA_ALLOC_CONF replaces the job's PYTORCH_CUDA_ALLOC_CONF in UD / CCE subprocesses only."""
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    monkeypatch.delenv("BARRIER_ATTACKS_CUDA_ALLOC_CONF", raising=False)
    assert P.subprocess_env(X="1")["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    monkeypatch.setenv("BARRIER_ATTACKS_CUDA_ALLOC_CONF", "")
    env = P.subprocess_env(BARRIER_SD_BASE_DIR="/b")
    assert "PYTORCH_CUDA_ALLOC_CONF" not in env and env["BARRIER_SD_BASE_DIR"] == "/b"
    monkeypatch.setenv("BARRIER_ATTACKS_CUDA_ALLOC_CONF", "max_split_size_mb:512")
    assert P.subprocess_env()["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:512"
    import os
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"     # the job's own env untouched
