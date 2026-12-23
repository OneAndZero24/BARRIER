#!/usr/bin/env python3
"""SD v1.4 eval entrypoint + loader (thin wrapper over settings/eval).

    python -m settings.sd.eval --job-config RUN/config.resolved.yaml --run_dir RUN --seed 0 \
        --stage eval --shard i --n_shards n          # then --stage merge

The generator reproduces SD/eval-scripts/generate-images.py as SD/pipeline.py called it for I2P and COCO:
the diffusers pipeline converted from the training CompVis checkpoint (BARRIER_SD_CKPT = sd-v1-4-full-ema.ckpt, non-EMA UNet;
settings/eval/base_model.py; vae / tokenizer / text_encoder / unet; BARRIER_SD_BASE_DIR may name the converted dir) in fp32, the trained
UNet modules loaded on top, ``LMSDiscreteScheduler(0.00085, 0.012, "scaled_linear", 1000)`` with 100 steps
(the old configs call it ``ddim_steps``), cfg 7.5 with the empty-string unconditional embedding, 512 px,
latents ``torch.randn((1, 4, 64, 64), generator=torch.manual_seed(seed))`` on the CPU, ``latents /
0.18215`` before decoding and ``(x / 2 + 0.5).clamp(0, 1) * 255`` rounded to uint8. Batching stacks
per-prompt latents drawn with one CPU generator each, so an image does not depend on its batch.
``sampler: ddim`` (eta 0) is available but is not what the paper numbers used.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from settings.eval.loader import load_trained_into  # noqa: E402

SD_BETAS = dict(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", num_train_timesteps=1000)
# base-model tensors hashed for base-ref jobs (the trained set of every SD method: attn2 q/k/v)
BASE_TARGET_RE = r"attn2\.to_[qkv]\.weight$"


def weights_record(unet, source) -> dict:
    """AUDIT class 9: hash of the trained tensors as now loaded in ``unet`` (base: its attn2 q/k/v)."""
    import re
    from barrier_plugin.weights_hash import eval_record, loaded_tensors
    from settings.common.ckpt import read_modules
    keys = (list(read_modules(source, "sd")[0]) if str(source) != "base"
            else [k for k in unet.state_dict() if re.search(BASE_TARGET_RE, k)])
    return eval_record(loaded_tensors(unet, keys))


class SDGenerator:
    def __init__(self, unet, vae, text_encoder, tokenizer, device, cfg: dict, fingerprint: dict):
        import torch
        self.torch = torch
        self.unet, self.vae, self.text_encoder, self.tokenizer = unet, vae, text_encoder, tokenizer
        self.device = device
        self.steps, self.guidance = int(cfg["steps"]), float(cfg["guidance"])
        self.size, self.sampler = int(cfg["resolution"]), cfg.get("sampler", "lms")
        self.fingerprint = fingerprint
        self.weights_record = None

    def _scheduler(self):
        from diffusers import DDIMScheduler, LMSDiscreteScheduler
        if self.sampler == "lms":
            return LMSDiscreteScheduler(**SD_BETAS)
        if self.sampler == "ddim":
            return DDIMScheduler(**SD_BETAS, clip_sample=False, set_alpha_to_one=False, steps_offset=1)
        raise ValueError(f"unknown SD sampler {self.sampler!r}")

    def generate(self, prompts: List[str], seeds: List[int]):
        import numpy as np
        from PIL import Image
        torch, dev = self.torch, self.device
        bs = len(prompts)
        with torch.no_grad():
            text_input = self.tokenizer(list(prompts), padding="max_length", max_length=self.tokenizer.model_max_length,
                                        truncation=True, return_tensors="pt")
            cond = self.text_encoder(text_input.input_ids.to(dev))[0]
            max_length = text_input.input_ids.shape[-1]
            uncond_input = self.tokenizer([""] * bs, padding="max_length", max_length=max_length, return_tensors="pt")
            uncond = self.text_encoder(uncond_input.input_ids.to(dev))[0]
            emb = torch.cat([uncond, cond])
        lat_shape = (1, self.unet.config.in_channels, self.size // 8, self.size // 8)
        latents = torch.cat([torch.randn(lat_shape, generator=torch.Generator().manual_seed(int(s))) for s in seeds])
        latents = latents.to(dev)
        sched = self._scheduler()
        sched.set_timesteps(self.steps)
        latents = latents * sched.init_noise_sigma
        for t in sched.timesteps:
            inp = sched.scale_model_input(torch.cat([latents] * 2), timestep=t)
            with torch.no_grad():
                noise = self.unet(inp, t, encoder_hidden_states=emb).sample
            n_u, n_t = noise.chunk(2)
            latents = sched.step(n_u + self.guidance * (n_t - n_u), t, latents).prev_sample
        with torch.no_grad():
            image = self.vae.decode(latents / 0.18215).sample
        image = (image / 2 + 0.5).clamp(0, 1).detach().cpu().permute(0, 2, 3, 1).numpy()
        return [Image.fromarray(x) for x in (image * 255).round().astype(np.uint8)]


def load_unet(base, source, dtype=None):
    """diffusers UNet of ``base`` (HF id or local dir) + the trained modules of run dir ``source`` (contract in
    settings/common/ckpt.py; "base" loads none). Returns (unet, weights id)."""
    from diffusers import UNet2DConditionModel
    kw = {} if dtype is None else {"torch_dtype": dtype}
    unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet", **kw)
    return unet, load_trained_into(unet, source, "sd")


def load_pipeline(source, cfg: dict, device=None) -> SDGenerator:
    """source: "base" or a training run dir with ckpt/ (settings/eval/README.md, loader contract)."""
    import torch
    from diffusers import AutoencoderKL
    from transformers import CLIPTextModel, CLIPTokenizer
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    # the ONE SD base: converted sd-v1-4-full-ema.ckpt (non-EMA UNet + its VAE / text encoder; tokenizer from
    # the same dir), never the HF EMA UNet (AUDIT class 9, D26)
    from settings.eval.base_model import HF_SD_ID, sd_eval_base
    base = str(sd_eval_base(cfg))
    dtype = {"float32": torch.float32, "float16": torch.float16}[cfg.get("dtype", "float32")]
    vae = AutoencoderKL.from_pretrained(base, subfolder="vae", torch_dtype=dtype)
    tokenizer = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(base, subfolder="text_encoder", torch_dtype=dtype)
    if cfg.get("base_override") == "hf_ema":
        # the ONLY use of the HF EMA weights: diagnostic sd.base_ema.ref.s0 (settings.eval.run checks the job);
        # its UNet only, VAE / text encoder stay the converted ones so the row isolates EMA vs non-EMA UNet
        if str(source) != "base":
            raise SystemExit("eval.base_override hf_ema evaluates the base model only")
        unet, wid = load_unet(HF_SD_ID, "base", dtype)
    else:
        unet, wid = load_unet(base, source, dtype)
    for m in (vae, text_encoder, unet):
        m.to(device).eval()
    fp = {"setting": "sd", **{k: cfg.get(k) for k in ("base_model", "sampler", "steps", "guidance", "resolution",
                                                    "dtype", "max_sequence_length", "base_override")},
          "weights": wid}
    gen = SDGenerator(unet, vae, text_encoder, tokenizer, device, cfg, fp)
    gen.weights_record = weights_record(unet, source)
    return gen


def main(argv: Optional[List[str]] = None) -> int:
    from settings.eval.run import main as run_main
    return run_main(["--setting", "sd", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    sys.exit(main())
