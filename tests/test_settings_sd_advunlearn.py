"""CPU tests for settings/sd/advunlearn.py with tiny stand-ins (no SD weights, no downloads).

The stand-ins mimic the interfaces AdvUnlearn touches: a CompVis-like model (``model.model.diffusion_model``,
``apply_model``, ``get_learned_conditioning``), a DDIM-like sampler whose eta-0 noise has zero weight but still
consumes RNG (as ldm's DDIMSampler does), a CLIP-like tokenizer with a 768-d embedding table and a
CustomTextEncoder-like projection. The vendored upstream functions run unchanged on top of them.
"""
import copy
import hashlib
import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

ROOT = Path(__file__).resolve().parents[1]
V, D_EMB, D_CTX, D_H = 64, 768, 16, 8


# ----------------------------------------------------------------------------- stand-ins
class FakeTokenizer:
    model_max_length = 77

    def get_vocab(self):
        return {f"t{i}": i for i in range(V)}

    def __len__(self):
        return V

    def _ids(self, text):
        toks = [2 + int(hashlib.md5(w.encode()).hexdigest(), 16) % (V - 2) for w in text.split()]
        ids = [0] + toks[:75] + [1]
        return ids + [1] * (77 - len(ids))

    def __call__(self, text, padding=None, max_length=77, return_tensors=None, truncation=True):
        texts = [text] if isinstance(text, str) else list(text)
        return SimpleNamespace(input_ids=torch.tensor([self._ids(t) for t in texts], dtype=torch.long))


class FakeTextEncoder(nn.Module):
    """CustomTextEncoder stand-in: inputs_embeds [B,77,768] -> context [B,77,D_CTX] (frozen)."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.table = nn.Parameter(torch.randn(V, D_EMB, generator=g) * 0.1, requires_grad=False)
        self.text_encoder = nn.Linear(D_EMB, D_CTX)
        with torch.no_grad():
            self.text_encoder.weight.copy_(torch.randn(D_CTX, D_EMB, generator=g) * 0.05)
            self.text_encoder.bias.zero_()
        self.text_encoder.requires_grad_(False)

    def get_all_embedding(self):
        return self.table

    def forward(self, input_ids=None, inputs_embeds=None):
        return (torch.tanh(self.text_encoder(inputs_embeds)),)


class Attn(nn.Module):
    def __init__(self, dq, dc):
        super().__init__()
        self.to_q = nn.Linear(dq, D_H, bias=False)
        self.to_k = nn.Linear(dc, D_H, bias=False)
        self.to_v = nn.Linear(dc, D_H, bias=False)
        self.to_out = nn.Linear(D_H, dq)

    def forward(self, h, ctx):
        q, k, v = self.to_q(h), self.to_k(ctx), self.to_v(ctx)
        a = torch.softmax(q @ k.transpose(1, 2) / D_H ** 0.5, dim=-1)
        return self.to_out(a @ v)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn1 = Attn(D_H, D_H)
        self.attn2 = Attn(D_H, D_CTX)


class TinyUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj_in = nn.Linear(4, D_H)
        self.blocks = nn.ModuleList([Block(), Block()])
        self.proj_out = nn.Linear(D_H, 4)

    def forward(self, x, timesteps=None, context=None):
        b, c, hh, ww = x.shape
        h = self.proj_in(x.flatten(2).transpose(1, 2))
        if context.shape[0] != b:
            context = context.expand(b, -1, -1)
        for blk in self.blocks:
            h = h + blk.attn1.to_out(blk.attn1.to_v(h))   # cheap stand-in for self-attention
            h = h + blk.attn2(h, context)
        out = self.proj_out(h).transpose(1, 2).reshape(b, c, hh, ww)
        return out + 1e-3 * timesteps.float().view(-1, 1, 1, 1)


class FakeLDM(nn.Module):
    def __init__(self, text_encoder, tokenizer):
        super().__init__()
        self.model = nn.Module()
        self.model.diffusion_model = TinyUNet()
        self._te = [text_encoder]
        self._tok = tokenizer

    def apply_model(self, x, t, c):
        return self.model.diffusion_model(x, t, context=c)

    @torch.no_grad()
    def get_learned_conditioning(self, words):
        ids = self._tok(list(words)).input_ids
        emb = self._te[0].table[ids]
        return self._te[0](input_ids=ids, inputs_embeds=emb)[0]


class FakeSampler:
    """DDIM eta 0 stand-in: draws noise each step (like ldm.noise_like) but gives it weight sigma=0."""

    def __init__(self, model):
        self.model = model

    @torch.no_grad()
    def sample(self, S, conditioning, batch_size, shape, x_T=None, unconditional_guidance_scale=1.0,
               unconditional_conditioning=None, eta=0.0, till_T=None, **kw):
        x = x_T
        steps = S if till_T is None else int(till_T)
        for i in range(steps):
            t = torch.full((1,), 999 - 20 * i, dtype=torch.long)
            e_c = self.model.apply_model(x, t, conditioning)
            e_u = self.model.apply_model(x, t, unconditional_conditioning)
            e = e_u + unconditional_guidance_scale * (e_c - e_u)
            noise = 0.0 * torch.randn_like(x)
            x = x - 0.05 * e + noise
        return x, None


# ----------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def A():
    try:
        from settings.sd import advunlearn as A
        A.upstream()
    except ImportError as exc:  # pragma: no cover
        pytest.skip(f"AdvUnlearn deps unavailable: {exc}")
    return A


def make_opts(A, **kw):
    o = SimpleNamespace(**{**A.DEFAULTS, **dict(image_size=512, ddim_steps=5, warmup_iter=2, iterations=4,
                                                reduced_dim=4, barrier_n_forget=3, barrier_n_retain_batches=2,
                                                log_freq=1, run_dir=None), **kw})
    o.resolved = None
    return o


def make_ctx(A, o, base_state=None):
    torch.manual_seed(1234)
    tok = FakeTokenizer()
    te = FakeTextEncoder()
    model = FakeLDM(te, tok)
    if base_state is not None:
        model.load_state_dict(base_state)
    model_orig = copy.deepcopy(model)
    return A.make_context(o, model=model, model_orig=model_orig, sampler=FakeSampler(model), tokenizer=tok,
                          custom_text_encoder=te, all_embeddings=te.get_all_embedding().unsqueeze(0),
                          devices=["cpu", "cpu"])


# ----------------------------------------------------------------------------- tests
def test_hparams_defaults(A):
    d = A.DEFAULTS
    assert (d["attack_method"], d["attack_step"], d["retain_loss_w"], d["dataset_retain"]) == ("fast_at", 1, 0.3,
                                                                                                "coco_object")
    assert (d["iterations"], d["lr"], d["warmup_iter"], d["retain_batch"], d["lam"], d["reduced_dim"]) == \
           (1000, 1e-5, 200, 5, 0.5, 64)
    assert d["targets"] == ["attn2.to_q", "attn2.to_k", "attn2.to_v"]
    assert A.retain_csv("coco_object").exists()


def test_retain_loss_matches_upstream_bitwise(A):
    """R = unlearn + gamma * retain, bit-identical to the vendored get_train_loss_retain('reg')."""
    U = A.upstream()
    o = make_opts(A)
    ctx = make_ctx(A, o)
    with torch.no_grad():                         # trained copy != frozen copy, so both terms are non-zero
        for n, p in ctx.unet.named_parameters():
            if ".attn2.to_" in n:
                p.add_(0.05 * torch.randn_like(p))
    word = "nudity"
    retain_words = ["a photo of chair", "a photo of fridge", "a photo of dog", "a photo of cup", "a photo of car"]
    ti = ctx.tokenizer(word)
    temb = U.util.id2embedding(ctx.tokenizer, ctx.all_embeddings, ti.input_ids, "cpu")
    emb_0 = ctx.model_orig.get_learned_conditioning([""])
    emb_p = ctx.model_orig.get_learned_conditioning([word])
    emb_n = ctx.custom_text_encoder(input_ids=ti.input_ids, inputs_embeds=temb)[0]
    rids, remb = A.text_embeddings_for(o, ctx, retain_words)
    retain_emb_n = ctx.custom_text_encoder(input_ids=rids, inputs_embeds=remb)[0]
    retain_emb_p = ctx.model_orig.get_learned_conditioning(retain_words)

    torch.manual_seed(5)
    ref = U.get_loss.get_train_loss_retain(o.retain_batch, "reg", o.retain_loss_w, ctx.model, ctx.model_orig,
                                           ctx.custom_text_encoder, ctx.sampler, emb_0, emb_p, retain_emb_p, emb_n,
                                           retain_emb_n, o.start_guidance, o.negative_guidance, ctx.devices,
                                           o.ddim_steps, 0, o.image_size, ctx.criteria, ti.input_ids, "word_embd")
    torch.manual_seed(5)
    unl, draw = A.unlearn_and_retain_draw(o, ctx, 0, retain_words, emb_0, emb_p, emb_n=emb_n)
    pres = A.RetainLoss(A.make_retain_loss_fn(o, ctx), alpha=o.retain_loss_w)
    ours = unl + pres.loss(ctx.unet, draw)
    assert float(pres.loss(ctx.unet, draw)) > 0
    assert torch.equal(ours.detach(), ref.detach())


def _train(A, variant, base_state=None, **kw):
    o = make_opts(A, variant=variant, **kw)
    A.seed_everything(o.seed)
    ctx = make_ctx(A, o, base_state)
    prep = A.prepare_training(o, ctx)
    A.advunlearn_steps(o, ctx, prep)
    after = (torch.rand(3), random.random())
    names = prep.preserver.describe(ctx.unet)["trainable_param_names_sha"]
    return ctx, prep, after, names


def test_paired_invariants_R_B_none(A):
    """Same trainable set (== upstream param_choices 'xattn_qkv'), same global RNG stream after
    warm-up + attack iterations, and the frozen params do not move."""
    torch.manual_seed(1234)
    base = FakeLDM(FakeTextEncoder(), FakeTokenizer()).state_dict()
    res = {v: _train(A, v, base) for v in ("R", "B", "none")}
    shas = {v: r[3] for v, r in res.items()}
    assert len(set(shas.values())) == 1
    assert len(res["R"][1].trainable) == 6      # 2 blocks x attn2.{q,k,v}, no bias
    a0 = res["R"][2]
    for v in ("B", "none"):
        assert torch.equal(res[v][2][0], a0[0]) and res[v][2][1] == a0[1], v
    for v, (ctx, prep, _, _) in res.items():
        tr = {id(p) for p in prep.trainable}
        moved = [n for n, p in ctx.unet.named_parameters()
                 if not torch.equal(p.detach(), base["model.diffusion_model." + n])]
        assert moved and all(".attn2.to_" in n for n in moved), (v, moved)
        assert all(p.grad is None for p in ctx.unet.parameters()), v   # grad_mode clean
        assert tr


def test_grad_mode_paper_equals_clean(A):
    """AdvUnlearn has no clipping: upstream opt.zero_grad() and clean give identical weights."""
    torch.manual_seed(1234)
    base = FakeLDM(FakeTextEncoder(), FakeTokenizer()).state_dict()
    c1 = _train(A, "R", base, grad_mode="clean")[0]
    c2 = _train(A, "R", base, grad_mode="paper")[0]
    for (n, p), (_, q) in zip(c1.unet.named_parameters(), c2.unet.named_parameters()):
        assert torch.equal(p, q), n


def test_checkpoint_qkv_and_manifest(A, tmp_path):
    torch.manual_seed(1234)
    o = make_opts(A, variant="none", run_dir=str(tmp_path))
    ctx = make_ctx(A, o)
    prep = A.prepare_training(o, ctx)
    with pytest.raises(KeyError):
        A.save_checkpoint(o, ctx, prep)          # tiny UNet names are not CompVis names
    # CompVis -> diffusers mapping on the real SD v1 layout
    assert A.compvis_to_diffusers_key("input_blocks.1.1.transformer_blocks.0.attn2.to_q.weight") == \
        "down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q.weight"
    assert A.compvis_to_diffusers_key("input_blocks.8.1.transformer_blocks.0.attn2.to_v.weight") == \
        "down_blocks.2.attentions.1.transformer_blocks.0.attn2.to_v.weight"
    assert A.compvis_to_diffusers_key("middle_block.1.transformer_blocks.0.attn2.to_k.weight") == \
        "mid_block.attentions.0.transformer_blocks.0.attn2.to_k.weight"
    assert A.compvis_to_diffusers_key("output_blocks.11.1.transformer_blocks.0.attn2.to_q.weight") == \
        "up_blocks.3.attentions.2.transformer_blocks.0.attn2.to_q.weight"


def test_key_mapping_against_real_architectures(A):
    """All 48 attn2 q/k/v tensors of the CompVis SD v1 UNet map onto diffusers keys of the same shape."""
    yaml = pytest.importorskip("yaml")
    diffusers = pytest.importorskip("diffusers")
    from omegaconf import OmegaConf  # noqa: F401
    A.upstream()                                   # puts SD/ on sys.path for ldm
    from ldm.modules.diffusionmodules.openaimodel import UNetModel
    cfg = yaml.safe_load((ROOT / "SD/configs/stable-diffusion/v1-inference.yaml").read_text())
    params = dict(cfg["model"]["params"]["unet_config"]["params"])
    with torch.device("meta"):
        cv = UNetModel(**params)
        dcfg = json.loads((ROOT / "SD/diffusers_unet_config.json").read_text())
        df = diffusers.UNet2DConditionModel.from_config(dcfg)
    cv_keys = {n: tuple(p.shape) for n, p in cv.named_parameters() if ".attn2.to_" in n and "to_out" not in n}
    df_keys = {n: tuple(p.shape) for n, p in df.named_parameters()}
    assert len(cv_keys) == 48
    for n, shape in cv_keys.items():
        m = A.compvis_to_diffusers_key(n)
        assert df_keys.get(m) == shape, (n, m)


def test_custom_text_encoder_matches_clip(A):
    """The vendored CustomTextEncoder still equals CLIPTextModel on this transformers version."""
    transformers = pytest.importorskip("transformers")
    cfg = transformers.CLIPTextConfig(vocab_size=99, hidden_size=32, intermediate_size=37, num_hidden_layers=2,
                                      num_attention_heads=4, max_position_embeddings=77, eos_token_id=2)
    torch.manual_seed(0)
    te = transformers.CLIPTextModel(cfg).eval()
    cte = A.custom_text_encoder_for(te)
    ids = torch.randint(3, 99, (2, 77))
    emb = torch.nn.functional.one_hot(ids, 99).float() @ cte.get_all_embedding()
    with torch.no_grad():
        a = cte(input_ids=ids, inputs_embeds=emb)[0]
        b = te(ids)[0]
    assert torch.allclose(a, b, atol=1e-5)


def test_job_config_parsing(A, tmp_path):
    yaml = pytest.importorskip("yaml")
    jc = {"job": {"seed": 1, "variant": "R", "method": "strong"},
          "config": {"method": {"name": "advunlearn"},
                     "preserver": {"variant": "R", "alpha": 0.3, "lambda": 0.5, "k": 64, "percentiles": [5, 95]},
                     "train": {"steps": 1000}}}
    p = tmp_path / "config.resolved.yaml"
    p.write_text(yaml.safe_dump(jc))
    o = A.resolve_options(["--job-config", str(p), "--run_dir", str(tmp_path)])
    assert (o.seed, o.variant, o.retain_loss_w, o.lam, o.reduced_dim, o.iterations) == (1, "R", 0.3, 0.5, 64, 1000)
    assert (o.lower_percentile, o.upper_percentile) == (0.05, 0.95)
    with pytest.raises(SystemExit):
        A.resolve_options(["--variant", "P", "--run_dir", str(tmp_path)])


def test_sd_relative_plan_paths(A, tmp_path, monkeypatch):
    """Plan paths.* are SD-relative (SD/configs/pipeline_nsfw_fulleval.yaml), e.g. configs/.../v1-intact.yaml."""
    yaml = pytest.importorskip("yaml")
    monkeypatch.delenv("BARRIER_SD_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)
    jc = {"job": {"seed": 0, "variant": "B", "method": "strong"},
          "config": {"method": {"name": "advunlearn"},
                     "paths": {"sd_config": "configs/stable-diffusion/v1-intact.yaml",
                               "diffusers_config": "diffusers_unet_config.json"}}}
    p = tmp_path / "config.resolved.yaml"
    p.write_text(yaml.safe_dump(jc))
    o = A.resolve_options(["--job-config", str(p), "--run_dir", str(tmp_path)])
    assert o.sd_config == str((A.SD_DIR / "configs/stable-diffusion/v1-intact.yaml").resolve())
    assert o.diffusers_config == str((A.SD_DIR / "diffusers_unet_config.json").resolve())


def test_custom_text_encoder_without_return_dict(A):
    """transformers >= 4.5x: CLIPEncoder.forward has no return_dict; the shim drops it, output unchanged."""
    transformers = pytest.importorskip("transformers")
    cfg = transformers.CLIPTextConfig(vocab_size=99, hidden_size=32, intermediate_size=37, num_hidden_layers=2,
                                      num_attention_heads=4, max_position_embeddings=77, eos_token_id=2)
    torch.manual_seed(0)
    te = transformers.CLIPTextModel(cfg).eval()
    enc_cls = type(te.text_model.encoder)
    orig = enc_cls.forward

    def new_style(self, inputs_embeds, attention_mask=None, causal_attention_mask=None,
                  output_attentions=None, output_hidden_states=None):
        return orig(self, inputs_embeds, attention_mask=attention_mask, causal_attention_mask=causal_attention_mask,
                    output_attentions=output_attentions, output_hidden_states=output_hidden_states, return_dict=True)
    ids = torch.randint(3, 99, (2, 77))
    with torch.no_grad():
        b = te(ids)[0]
    enc_cls.forward = new_style
    try:
        cte = A.custom_text_encoder_for(te)
        keys = set(cte.state_dict())
        emb = torch.nn.functional.one_hot(ids, 99).float() @ cte.get_all_embedding()
        with torch.no_grad():
            a = cte(input_ids=ids, inputs_embeds=emb)[0]
    finally:
        enc_cls.forward = orig
    assert torch.allclose(a, b, atol=1e-5)
    assert keys == set(A.upstream().text_encoder.CustomTextEncoder(te).state_dict())
