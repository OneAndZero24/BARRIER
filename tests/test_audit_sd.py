"""AUDIT.md regression tests, SD v1.4 train + eval-base path (classes 1, 2, 3, 9, 10).
Tiny real CompVis LDM: fixture of tests/test_settings_sd_train.py."""
import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from audit_helpers import FrozenGradAudit, assert_epochs_cover, tensor_key  # noqa: E402
from test_settings_sd_train import T, _argv, _opts, env  # noqa: E402,F401


@pytest.mark.parametrize("method", ["salun", "esdu"])
@pytest.mark.parametrize("variant", ["R", "B"])
def test_audit_c1_sd_frozen_grads_none_and_clip_trainable(env, tmp_path, monkeypatch, method, variant):
    """Class 1: non-trainable grads are None after each step; the clip covers exactly attn2 q/k/v."""
    TR = env["TR"]
    o = _opts(env, tmp_path, method, variant, "--grad_clip", "1.0", "--steps", "3")
    os.makedirs(o.run_dir, exist_ok=True)
    ctx = TR.build_context(o)
    prep = TR.prepare_training(o, ctx)
    audit = FrozenGradAudit(ctx.model, prep.trainable, monkeypatch)
    TR.unlearn_steps(o, ctx, prep)
    assert audit.n_backward_hits > 0
    audit.check(require_clip=True)


def test_audit_c2_sd_shuffled_epochs_cover_dataset(env, tmp_path):
    """Class 2 (D22): ``cycle`` = shuffled, seeded epochs over all images; ``first_batch`` (repro only) is the
    paper's images-0..bs-1 loop; esdu's retain prompts are drawn without replacement over the whole list."""
    TR = env["TR"]
    o = _opts(env, tmp_path, "salun", "B")
    ctx = TR.build_context(o)
    # class 10: R's retain batches (retain_set) and B / P's retain setup images are the same files
    assert ctx.retain_set.files == ctx.retain_setup.dataset.files
    assert ctx.forget_set.files == ctx.forget_setup.dataset.files
    prep = TR.prepare_training(o, ctx)
    assert prep.streams.forget.order == "cycle" and prep.streams.retain.loader.dataset is ctx.retain_set
    for ds in (ctx.forget_set, ctx.retain_set):
        s = TR.BatchStream(ds, 2, "cycle", 0)
        batches = [[tensor_key(x) for x in next(s)] for _ in range(3 * len(ds) // 2)]
        assert_epochs_cover(batches, len(ds), 2)
        s2 = TR.BatchStream(ds, 2, "cycle", 0)
        assert [[tensor_key(x) for x in next(s2)] for _ in range(4)] == batches[:4]      # seeded
        fb = TR.BatchStream(ds, 2, "first_batch", 0)
        assert len({tuple(tensor_key(x) for x in next(fb)) for _ in range(4)}) == 1      # the D22 quirk
    rp = TR.RetainPrompts(str(TR.RETAIN_PROMPTS))
    drawn = [p for _ in range(len(rp.prompts) // 5) for p in rp.draw(5)]
    from collections import Counter
    pool = Counter(rp.prompts)                 # (the list has a few duplicate strings)
    assert len(drawn) == 5 * (len(rp.prompts) // 5)
    assert all(n <= pool[p] for p, n in Counter(drawn).items())           # without replacement
    assert sum(pool.values()) - len(drawn) < 5                            # one pass covers the list


def test_audit_c3_sd_setup_prompts_match_each_set(env, tmp_path, monkeypatch):
    """Class 3 (D22): B / P setup conditions the nsfw set on the nude prompt and the not-nsfw set on the
    clothed prompt ("matching"); "paper" (repro only) uses the nude prompt for both."""
    TR = env["TR"]
    IU = TR._sd().IU
    real = IU.sd_forward_fn
    for mode, want in (("matching", {TR.WORD_NUDE, TR.WORD_WEAR}), ("paper", {TR.WORD_NUDE})):
        seen = []

        def spy(model, batch, dev, prompts=None, **k):
            labels = batch[1].tolist() if isinstance(batch, (list, tuple)) and len(batch) == 2 else None
            seen.append([prompts[i] for i in labels] if labels is not None else [prompts[0]] * len(batch))
            return real(model, batch, dev, prompts=prompts, **k)
        monkeypatch.setattr(IU, "sd_forward_fn", spy)
        o = _opts(env, tmp_path / mode, "repro" if mode == "paper" else "salun", "B", "--setup_prompts", mode)
        os.makedirs(o.run_dir, exist_ok=True)
        TR.prepare_training(o, TR.build_context(o))
        assert {p for b in seen for p in b} == want
        if mode == "matching":   # every batch is homogeneous: nsfw batches nude, not-nsfw batches clothed
            assert all(len(set(b)) == 1 for b in seen)


def test_audit_c3_c10_sd_esdu_setup_uses_esd_and_retain_prompts(env, tmp_path, monkeypatch):
    """Classes 3 + 10: esdu's B bounds come from rollouts of the ESD prompt (forget) and of the coco-object
    retain prompts, the same pool R's retain term draws from (not from the nsfw / not-nsfw images)."""
    TR = env["TR"]
    words = []
    o = _opts(env, tmp_path, "esdu", "B", "--setup_batch_size", "2")
    o.setup_n_forget, o.setup_n_retain_batches = 2, 2
    os.makedirs(o.run_dir, exist_ok=True)
    ctx = TR.build_context(o)
    ctx.sampler = TR._sd().DDIMSampler(ctx.model)
    real = ctx.model.get_learned_conditioning
    monkeypatch.setattr(ctx.model, "get_learned_conditioning", lambda w: (words.append(list(w)), real(w))[1])
    forget, retain = TR.esd_setup_batches(o, ctx)
    words = [w for w in words if w != [""] * len(w)]          # sample_model's unconditional embedding
    pool = set(TR.RetainPrompts(o.retain_prompts).prompts)
    assert words[:2] == [[o.esd_prompt]] * 2
    assert all(set(w) <= pool and len(w) == o.retain_batch for w in words[2:4])
    assert len(forget) == 2 and len(retain) == 2 and retain[0][0].shape[0] == o.retain_batch
    rng = torch.get_rng_state()
    TR.esd_setup_batches(o, ctx)
    assert torch.equal(rng, torch.get_rng_state())           # forked RNG: shifts nothing


def test_audit_c9_sd_eval_base_is_the_training_checkpoint(env, tmp_path):
    """Class 9: the eval UNet is converted from the SAME CompVis checkpoint the run trained from (non-EMA
    weights): every non-target tensor equals the training base; the trained attn2 tensors load on top and
    their hash equals train.json final_ckpt_sha256; the output differs from the base model's."""
    TR = env["TR"]
    from barrier_plugin.weights_hash import eval_record
    from settings.common.ckpt import read_modules, apply_trained_modules
    from settings.eval.base_model import convert_compvis_unet, file_sha256
    run_dir = tmp_path / "run"
    assert TR.main(_argv(env, run_dir, "salun", "B", "--lr", "1e-2")) == 0
    tj = json.loads((run_dir / "train.json").read_text())
    assert tj["base_ckpt_sha256"] == file_sha256(env["ckpt"])
    sd = torch.load(env["ckpt"], map_location="cpu")["state_dict"]
    # an EMA copy with other values must NOT be what eval loads (training trains model.diffusion_model.*)
    ema = {"model_ema." + k[len("model."):].replace(".", ""): v + 1.0 for k, v in sd.items()
           if k.startswith("model.diffusion_model.")}
    base_unet = convert_compvis_unet({**sd, **ema}, env["cfg"], image_size=T.IMAGE_SIZE)
    from settings.common import ckpt as C
    lpb = C.sd_layers_per_block(env["cfg"])
    compvis = {k[len("model.diffusion_model."):]: v for k, v in sd.items() if k.startswith("model.diffusion_model.")}
    conv_sd = base_unet.state_dict()
    attn = [k for k in compvis if "attn" in k and "transformer_blocks" in k]
    for k in attn:                                   # same tensors under the converted names
        assert torch.equal(conv_sd[C.compvis_to_diffusers_unet_key(k, lpb)], compvis[k]), k
    # every converted tensor is a non-EMA training-base tensor (bytes equal, possibly renamed / reshaped)
    assert sorted(tensor_key(v) for v in conv_sd.values()) == sorted(tensor_key(v) for v in compvis.values())
    trained, _ = read_modules(run_dir, "sd")
    unet = convert_compvis_unet(sd, env["cfg"], image_size=T.IMAGE_SIZE)
    apply_trained_modules(unet, trained)
    rec = eval_record({k: unet.state_dict()[k] for k in trained})
    assert rec["model_weights_sha256"] == tj["final_ckpt_sha256"]
    for k, v in unet.state_dict().items():           # non-target tensors == training base
        if k not in trained:
            assert torch.equal(v, conv_sd[k]), k
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 4, T.IMAGE_SIZE // 8, T.IMAGE_SIZE // 8, generator=g)
    c = torch.randn(1, 77, T.CTX_DIM, generator=g)
    with torch.no_grad():
        assert not torch.equal(unet(x, 10, encoder_hidden_states=c).sample,
                               base_unet(x, 10, encoder_hidden_states=c).sample)


def test_audit_c9_sd_base_cache_rebuilt_when_stale_or_foreign(tmp_path):
    """Class 9: the converted-base cache is keyed and checked by the checkpoint sha; a cache without a
    manifest or with another sha is rebuilt, never reused."""
    from settings.eval.base_model import BASE_MANIFEST, build_sd_base_dir, file_sha256
    ck = tmp_path / "base.ckpt"
    ck.write_bytes(b"weights-v1")
    calls = []

    def builder(ckpt, cfg, out):
        calls.append(ckpt)
        (Path(out) / "unet").mkdir()
        (Path(out) / "unet" / "w").write_text(Path(ckpt).read_text())
    d = build_sd_base_dir(ck, tmp_path / "cache", builder=builder)
    assert json.loads((d / BASE_MANIFEST).read_text())["base_ckpt_sha256"] == file_sha256(ck)
    assert build_sd_base_dir(ck, tmp_path / "cache", builder=builder) == d and len(calls) == 1   # reuse
    (d / BASE_MANIFEST).unlink()                                                              # stale
    build_sd_base_dir(ck, tmp_path / "cache", builder=builder)
    assert len(calls) == 2
    (d / BASE_MANIFEST).write_text(json.dumps({"base_ckpt_sha256": "0" * 64}))                # foreign
    build_sd_base_dir(ck, tmp_path / "cache", builder=builder)
    assert len(calls) == 3 and (d / "unet" / "w").read_text() == "weights-v1"
