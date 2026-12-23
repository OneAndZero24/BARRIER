"""Tiny CompVis LatentDiffusion for CPU tests of settings/sd (no SD download).

The model is the real ``ldm.models.diffusion.ddpm.LatentDiffusion`` with the
SD v1 structure (UNetModel + SpatialTransformer, so the module names
``...attn2.to_q/k/v`` are the real ones, gradient checkpointing on, AutoencoderKL
with 3 downsamplings) at toy width; only the CLIP text encoder is replaced by
``TinyTextEncoder`` (hash tokens -> fixed embedding, 77 tokens).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.nn as nn
import yaml

CTX_DIM = 16
IMAGE_SIZE = 64          # pixels; latents are IMAGE_SIZE // 8


class TinyTextEncoder(nn.Module):
    """Deterministic stand-in for FrozenCLIPEmbedder: encode(list[str]) -> [B, 77, CTX_DIM]."""

    def __init__(self, vocab: int = 97, dim: int = CTX_DIM, max_length: int = 77, device: str = "cpu"):
        super().__init__()
        g = torch.Generator().manual_seed(1234)
        self.emb = nn.Parameter(torch.randn(vocab, dim, generator=g), requires_grad=False)
        self.vocab, self.max_length, self.device = vocab, max_length, device

    def _ids(self, text: str):
        ids = [1] + [int(hashlib.md5(w.encode()).hexdigest(), 16) % (self.vocab - 3) + 3
                     for w in text.lower().split()][: self.max_length - 2] + [2]
        return ids + [0] * (self.max_length - len(ids))

    def forward(self, text):
        ids = torch.tensor([self._ids(t) for t in text], device=self.emb.device)
        return self.emb[ids]

    def encode(self, text):
        return self(text)


def tiny_config() -> dict:
    return {"model": {
        "target": "ldm.models.diffusion.ddpm.LatentDiffusion",
        "params": {
            "linear_start": 0.00085, "linear_end": 0.0120, "num_timesteps_cond": 1, "log_every_t": 200,
            "timesteps": 1000, "first_stage_key": "jpg", "cond_stage_key": "txt", "image_size": IMAGE_SIZE // 8,
            "channels": 4, "cond_stage_trainable": False, "conditioning_key": "crossattn",
            "monitor": "val/loss_simple_ema", "scale_factor": 0.18215, "use_ema": False,
            "unet_config": {"target": "ldm.modules.diffusionmodules.openaimodel.UNetModel", "params": {
                "image_size": IMAGE_SIZE // 8, "in_channels": 4, "out_channels": 4, "model_channels": 32,
                "attention_resolutions": [1, 2], "num_res_blocks": 1, "channel_mult": [1, 2], "num_heads": 2,
                "use_spatial_transformer": True, "transformer_depth": 1, "context_dim": CTX_DIM,
                "use_checkpoint": True, "legacy": False}},
            "first_stage_config": {"target": "ldm.models.autoencoder.AutoencoderKL", "params": {
                "embed_dim": 4, "monitor": "val/rec_loss",
                "ddconfig": {"double_z": True, "z_channels": 4, "resolution": IMAGE_SIZE, "in_channels": 3,
                             "out_ch": 3, "ch": 32, "ch_mult": [1, 1, 1, 1], "num_res_blocks": 1,
                             "attn_resolutions": [], "dropout": 0.0},
                "lossconfig": {"target": "torch.nn.Identity"}}},
            "cond_stage_config": {"target": "sd_tiny_ldm.TinyTextEncoder"},
        }}}


def write_tiny_model(tmp: Path, seed: int = 0):
    """Write tiny_config.yaml + tiny.ckpt ({'state_dict', 'global_step'} like sd-v1-4-full-ema.ckpt)."""
    from ldm.util import instantiate_from_config
    from omegaconf import OmegaConf
    cfg_path = Path(tmp) / "tiny_config.yaml"
    cfg_path.write_text(yaml.safe_dump(tiny_config()))
    torch.manual_seed(seed)
    model = instantiate_from_config(OmegaConf.load(cfg_path).model)
    # non-zero output convs (zero_module init would make the UNet output constant)
    with torch.no_grad():
        for n, p in model.model.diffusion_model.named_parameters():
            if p.abs().sum() == 0 and p.dim() > 1:
                p.normal_(0, 0.02)
    ckpt = Path(tmp) / "tiny.ckpt"
    torch.save({"state_dict": model.state_dict(), "global_step": 0}, ckpt)
    return cfg_path, ckpt


def write_image_set(root: Path, n: int, seed: int, size: int = IMAGE_SIZE) -> Path:
    from PIL import Image
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    for i in range(n):
        arr = (torch.rand(size, size, 3, generator=g) * 255).to(torch.uint8).numpy()
        Image.fromarray(arr).save(root / f"{i:04d}.png")
    return root


def stub_missing_ldm_deps() -> list:
    """Insert placeholder modules for optional ldm imports absent on CPU test boxes.

    ``ldm.models.autoencoder`` imports taming's VectorQuantizer2 at module level
    (only VQModel uses it; SD v1 uses AutoencoderKL). Returns the stubbed names.
    """
    import importlib.util
    import sys
    import types
    stubbed = []
    if "taming" not in sys.modules and importlib.util.find_spec("taming") is None:
        names = ["taming", "taming.modules", "taming.modules.vqvae", "taming.modules.vqvae.quantize"]
        for n in names:
            sys.modules[n] = types.ModuleType(n)

        class VectorQuantizer2(nn.Module):  # pragma: no cover - never instantiated
            def __init__(self, *a, **k):
                raise RuntimeError("taming stub: VQModel is not available in tests")

        sys.modules["taming.modules.vqvae.quantize"].VectorQuantizer2 = VectorQuantizer2
        stubbed += names
    return stubbed


# --------------------------------------------------------------------------- tiny CLIP-conditioned SD (D28)
# FrozenCLIPEmbedder at toy width (a real transformers CLIPTextModel under ``cond_stage_model.transformer``,
# a real CLIPTokenizer on a tiny character vocab), so the CompVis checkpoint carries UNet + VAE + CLIP text
# encoder exactly like sd-v1-4-full-ema.ckpt and diffusers' own converters produce the tiny "converted base".
CLIP_CHARS = "abcdefghijklmnopqrstuvwxyz"


def write_tiny_tokenizer_files(d: Path) -> Path:
    import json
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    vocab = {"<|startoftext|>": 0, "<|endoftext|>": 1}
    for c in CLIP_CHARS:
        vocab[c] = len(vocab)
        vocab[c + "</w>"] = len(vocab)
    (d / "vocab.json").write_text(json.dumps(vocab))
    (d / "merges.txt").write_text("#version: 0.2\n")
    return d


def tiny_clip_tokenizer():
    import tempfile
    from transformers import CLIPTokenizer
    d = write_tiny_tokenizer_files(Path(tempfile.mkdtemp(prefix="tiny_clip_tok_")))
    return CLIPTokenizer(str(d / "vocab.json"), str(d / "merges.txt"), model_max_length=77)


def tiny_clip_config():
    from transformers import CLIPTextConfig
    return CLIPTextConfig(vocab_size=2 + 2 * len(CLIP_CHARS), hidden_size=CTX_DIM, intermediate_size=32,
                          num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=77,
                          bos_token_id=0, eos_token_id=1, pad_token_id=1)


class TinyCLIPEmbedder(nn.Module):
    """ldm FrozenCLIPEmbedder at toy width (same attribute names: tokenizer, transformer, device)."""

    def __init__(self, device: str = "cpu", max_length: int = 77):
        super().__init__()
        from transformers import CLIPTextModel
        torch.manual_seed(4321)
        self.tokenizer = tiny_clip_tokenizer()
        self.transformer = CLIPTextModel(tiny_clip_config())
        self.device, self.max_length = device, max_length
        self.transformer.eval().requires_grad_(False)

    def forward(self, text):
        enc = self.tokenizer(list(text), truncation=True, max_length=self.max_length, padding="max_length",
                             return_tensors="pt")
        return self.transformer(input_ids=enc["input_ids"].to(self.transformer.device)).last_hidden_state

    def encode(self, text):
        return self(text)


def write_tiny_clip_model(tmp: Path, seed: int = 0):
    """tiny_clip_config.yaml + tiny_clip.ckpt (UNet + VAE + CLIP cond stage + a DIFFERENT ``model_ema.*`` copy,
    as in sd-v1-4-full-ema.ckpt: the live ``model.diffusion_model.*`` tensors are the non-EMA ones)."""
    from ldm.util import instantiate_from_config
    from omegaconf import OmegaConf
    cfg = tiny_config()
    cfg["model"]["params"]["cond_stage_config"] = {"target": "sd_tiny_ldm.TinyCLIPEmbedder"}
    cfg_path = Path(tmp) / "tiny_clip_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    torch.manual_seed(seed)
    model = instantiate_from_config(OmegaConf.load(cfg_path).model)
    with torch.no_grad():
        for n, p in model.model.diffusion_model.named_parameters():
            if p.abs().sum() == 0 and p.dim() > 1:
                p.normal_(0, 0.02)
    sd = model.state_dict()
    ema = {"model_ema." + k[len("model."):].replace(".", ""): v + 1.0 for k, v in sd.items()
           if k.startswith("model.diffusion_model.")}
    ckpt = Path(tmp) / "tiny_clip.ckpt"
    torch.save({"state_dict": {**sd, **ema}, "global_step": 0}, ckpt)
    return cfg_path, ckpt


def tiny_convert_builder(ckpt: str, sd_config: str, out: Path) -> None:
    """The tiny stand-in for diffusers' download_from_original_stable_diffusion_ckpt(extract_ema=False):
    the same converter functions on the toy configs -> unet / vae / text_encoder / tokenizer subfolders."""
    from diffusers import AutoencoderKL
    from diffusers.pipelines.stable_diffusion.convert_from_ckpt import (convert_ldm_clip_checkpoint,
                                                                        convert_ldm_vae_checkpoint,
                                                                        create_vae_diffusers_config)
    from transformers import CLIPTextModel
    from settings.eval.base_model import compvis_state_dict, convert_compvis_unet
    sd = compvis_state_dict(ckpt)
    original = yaml.safe_load(Path(sd_config).read_text())
    out = Path(out)
    convert_compvis_unet(sd, sd_config, image_size=IMAGE_SIZE).save_pretrained(str(out / "unet"))
    vcfg = create_vae_diffusers_config(original, image_size=IMAGE_SIZE)
    vae = AutoencoderKL(**vcfg)
    vae.load_state_dict(convert_ldm_vae_checkpoint(sd, vcfg), strict=True)
    vae.save_pretrained(str(out / "vae"))
    te = convert_ldm_clip_checkpoint(sd, text_encoder=CLIPTextModel(tiny_clip_config()))
    te.save_pretrained(str(out / "text_encoder"))
    tiny_clip_tokenizer().save_pretrained(str(out / "tokenizer"))
