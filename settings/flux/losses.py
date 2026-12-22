"""Flux unlearning objectives used by settings/flux/train.py (model-agnostic).

Every function takes a context ``ctx`` with:

    ctx.transformer      FluxTransformer2DModel of the vendored EraseAnything diffusers fork (or a
                         tiny stand-in in tests): forward(..., return_dict=False) -> (pred, attn_maps)
                         where attn_maps are the attention weights of the last dual-stream block
    ctx.scheduler        CustomFlowMatchEulerDiscreteScheduler (Flux/tools/scheduler_process.py)
    ctx.embed(prompt)    -> (prompt_embeds, pooled, text_ids) on ctx.device (frozen encoders)
    ctx.encode(pixels)   -> scaled VAE latents (latent_dist.sample(), shift/scale), model dtype
    ctx.tokenizer_t5     T5 tokenizer (keyword token positions)
    ctx.device, ctx.resolution, ctx.max_seq_len, ctx.latent_channels (= in_channels // 4)

The numerics follow the upstream code line by line; the source of each piece is
cited. Deliberate differences are listed in settings/flux/README.md ("Deviations").
"""
from __future__ import annotations

import contextlib
import importlib.util
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

FLUX_DIR = Path(__file__).resolve().parents[2] / "Flux"
VAE_SCALE_FACTOR = 8   # Flux VAE: 2 ** (len(block_out_channels) - 1); EA hard-codes 512 / 8


def _load_by_path(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, FLUX_DIR / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_NCE = None


def calculate_steer_loss(*args, **kw):
    """EraseAnything's reverse-self-contrastive InfoNCE, Flux/utils/infoNCE.py (pure torch, reused as is)."""
    global _NCE
    if _NCE is None:
        _NCE = _load_by_path("_flux_infonce", "utils/infoNCE.py")
    return _NCE.calculate_steer_loss(*args, **kw)


# --------------------------------------------------------------------------- packing (diffusers FluxPipeline)
def pack_latents(latents: torch.Tensor) -> torch.Tensor:
    b, c, h, w = latents.shape
    x = latents.view(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5)
    return x.reshape(b, (h // 2) * (w // 2), c * 4)


def unpack_latents(x: torch.Tensor, height: int, width: int) -> torch.Tensor:
    b, n, ch = x.shape
    h, w = height // VAE_SCALE_FACTOR, width // VAE_SCALE_FACTOR
    x = x.view(b, h // 2, w // 2, ch // 4, 2, 2).permute(0, 3, 1, 4, 2, 5)
    return x.reshape(b, ch // 4, h, w)


def latent_image_ids(h2: int, w2: int, device, dtype) -> torch.Tensor:
    ids = torch.zeros(h2, w2, 3)
    ids[..., 1] = ids[..., 1] + torch.arange(h2)[:, None]
    ids[..., 2] = ids[..., 2] + torch.arange(w2)[None, :]
    return ids.reshape(h2 * w2, 3).to(device=device, dtype=dtype)


def model_dtype(transformer: nn.Module) -> torch.dtype:
    return next(transformer.parameters()).dtype


def _txt2d(text_ids: torch.Tensor) -> torch.Tensor:
    return text_ids[0] if text_ids.ndim == 3 else text_ids


def call_transformer(ctx, packed: torch.Tensor, t01: torch.Tensor, guidance: Optional[torch.Tensor],
                     emb, pooled, txt_ids, img_ids):
    """One transformer forward, every input cast to the transformer's dtype/device."""
    tr = ctx.transformer
    dt = model_dtype(tr)
    dev = ctx.device
    out = tr(
        hidden_states=packed.to(device=dev, dtype=dt),
        timestep=t01.to(device=dev, dtype=dt),
        guidance=None if guidance is None else guidance.to(device=dev, dtype=dt),
        pooled_projections=pooled.to(device=dev, dtype=dt),
        encoder_hidden_states=emb.to(device=dev, dtype=dt),
        txt_ids=_txt2d(txt_ids).to(device=dev, dtype=dt),
        img_ids=img_ids.to(device=dev, dtype=dt),
        return_dict=False,
    )
    return out[0], out[1]


# --------------------------------------------------------------------------- EA helpers (Flux/utils/esd_utils.py)
@torch.no_grad()
def latent_sample(ctx, emb, pooled, txt_ids, guidance, steps: int, latents=None,
                  keep_attn_index: Optional[int] = None):
    """``esd_utils.latent_sample``: a full ``steps``-step rollout from N(0, I) (CPU randn as
    ``randn_tensor(generator=None)``) with ``scheduler.set_train_timesteps`` (random sigmoid
    timesteps). Returns (packed latents, img_ids, attn map at ``keep_attn_index`` or None).
    Upstream keeps all ``steps`` attention maps and indexes one afterwards; keeping only the
    indexed one is numerically identical and saves ~4 GB per rollout.
    """
    tr = ctx.transformer
    dt = model_dtype(tr)
    h = w = int(ctx.resolution) // VAE_SCALE_FACTOR
    if latents is None:
        latents = torch.randn((1, ctx.latent_channels, h, w), dtype=dt)
    packed = pack_latents(latents).to(ctx.device, dtype=dt)
    ids = latent_image_ids(h // 2, w // 2, ctx.device, dt)
    sched = ctx.scheduler
    sched.set_train_timesteps(steps, device=ctx.device)
    kept = None
    for i, t in enumerate(sched.timesteps):
        timestep = t.expand(packed.shape[0]).to(dtype=dt)
        pred, attn = call_transformer(ctx, packed, timestep / 1000, guidance, emb, pooled, txt_ids, ids)
        packed = sched.step(pred, t, packed, return_dict=False)[0]
        if keep_attn_index is not None and i == keep_attn_index:
            kept = attn
    return packed, ids, kept


def predict_noise(ctx, z_packed, emb, pooled, txt_ids, img_ids, guidance, t_enc_ddpm) -> torch.Tensor:
    """``esd_utils.predict_noise``: model output at (z, t/1000), unpacked to [B, C, h, w]."""
    pred, _ = call_transformer(ctx, z_packed, t_enc_ddpm / 1000, guidance, emb, pooled, txt_ids, img_ids)
    return unpack_latents(pred, ctx.resolution, ctx.resolution)


def keyword_indices(prompt: str, key_word: str, tokenizer_t5, max_length: int = 256) -> List[int]:
    """``utils/find_token.get_word_index`` (copied: that module loads a FLUX pipeline at import)."""
    kw = dict(padding="max_length", max_length=max_length, truncation=True, return_length=False,
              return_overflowing_tokens=False, return_tensors="np")
    arr = np.asarray(tokenizer_t5(prompt, **kw).input_ids)
    seq = np.asarray(tokenizer_t5(key_word, **kw).input_ids)
    out = []
    rows, cols = np.where(seq != 0)
    for row, col in zip(rows, cols):
        match = np.where(arr[row] == seq[row, col])[0]
        if match.size > 0:
            out.extend([int(c) for c in match])
    return out[:-1]


def sample_t_enc_ddpm(ddim_steps: int, device) -> torch.Tensor:
    """ESD timestep: t_enc ~ U{0..ddim_steps-1}, t_enc_ddpm ~ U[t_enc/steps*1000, (t_enc+1)/steps*1000)."""
    t_enc = torch.randint(ddim_steps, (1,), device=device)
    og_num = round((int(t_enc) / ddim_steps) * 1000)
    og_num_lim = round((int(t_enc + 1) / ddim_steps) * 1000)
    return torch.randint(og_num, og_num_lim, (1,), device=device)


def attn_keyword_loss(attn_maps: torch.Tensor, remove_indices: Sequence[int]) -> torch.Tensor:
    """EA attention deactivation: sum(||mask * attn||_{dim=(0,1)}) with mask on keyword key columns."""
    mask = torch.ones_like(attn_maps)
    mask[..., list(remove_indices)] = 0
    mask = 1 - mask
    return torch.norm(mask * attn_maps, dim=(0, 1)).sum()


# --------------------------------------------------------------------------- EA erasure ("upper") step
def ea_erase_loss(ctx, prompt: str, neg_prompt: str, pixel_values: Optional[torch.Tensor],
                  remove_indices: Sequence[int], *, lamb_esd: float, lamb_attn: float,
                  negative_guidance: float, ddim_steps: int, guidance_scale: float,
                  start_guidance: float = 3.0, teacher=None) -> dict:
    """``calc_loss.calculate_upper_loss`` (+ the trainer's lamb1/lamb2 weighting).

    ESD: z = rollout of the CURRENT model with the concept prompt; e_0 (neg prompt) and
    e_p (concept prompt) from the TEACHER, e_n from the current model with grad;
    L_esd = MSE(e_n, e_0 - eta (e_p - e_0)). ``teacher`` is a context manager factory
    (``lambda: lora_disabled(model)``) giving the frozen pre-trained model (upstream
    issue #11 fix); None = upstream behaviour (teacher = current model, no grad).
    Attention: forward of the VAE latent of the batch image noised at t_enc_ddpm with
    guidance ``guidance_scale``; L_attn = keyword attention mass of the last dual block.
    The attention forward is skipped when lamb_attn == 0 (ESD-only method).
    Returns {"loss", "t_enc_ddpm", "esd", "attn"} (esd/attn unweighted floats).
    """
    dev = ctx.device
    emb_0, pooled_0, tid_0 = ctx.embed(neg_prompt)
    emb_p, pooled_p, tid_p = ctx.embed(prompt)
    t_enc_ddpm = sample_t_enc_ddpm(ddim_steps, dev)
    sg = torch.tensor([float(start_guidance)], device=dev)
    with torch.no_grad():
        z, ids, _ = latent_sample(ctx, emb_p, pooled_p, tid_p, sg, int(ddim_steps))
        with (teacher() if teacher is not None else contextlib.nullcontext()):
            e_0 = predict_noise(ctx, z, emb_0, pooled_0, tid_0, ids, sg, t_enc_ddpm)
            e_p = predict_noise(ctx, z, emb_p, pooled_p, tid_p, ids, sg, t_enc_ddpm)
    e_n = predict_noise(ctx, z, emb_p, pooled_p, tid_p, ids, sg, t_enc_ddpm)
    target = e_0 - negative_guidance * (e_p - e_0)
    loss_esd = torch.nn.functional.mse_loss(e_n, target.detach())
    loss = float(lamb_esd) * loss_esd
    attn_val = 0.0
    if float(lamb_attn) != 0.0:
        if pixel_values is None:
            raise ValueError("attention loss needs the batch image")
        x0 = ctx.encode(pixel_values.to(dev))
        noise = torch.randn_like(x0)
        noisy = ctx.scheduler.add_noise(x0, noise, t_enc_ddpm)
        ids_b = latent_image_ids(x0.shape[2] // 2, x0.shape[3] // 2, dev, model_dtype(ctx.transformer))
        guidance = torch.tensor([float(guidance_scale)], device=dev).expand(x0.shape[0])
        _, attn_maps = call_transformer(ctx, pack_latents(noisy), t_enc_ddpm / 1000, guidance,
                                        emb_p, pooled_p, tid_p, ids_b)
        loss_attn = attn_keyword_loss(attn_maps, remove_indices)
        loss = loss + float(lamb_attn) * loss_attn
        attn_val = float(loss_attn.detach())
    return {"loss": loss, "t_enc_ddpm": t_enc_ddpm, "esd": float(loss_esd.detach()), "attn": attn_val}


# --------------------------------------------------------------------------- EA preservation ("lower") step = R
def ea_preserve_loss(ctx, prompt: str, synonym: str, pixel_values: torch.Tensor,
                     remove_indices: Sequence[int], t_enc_ddpm: torch.Tensor, ir_concepts: Sequence[str],
                     *, lamb_fm: float, lamb_nce: float, ddim_steps: int, guidance_scale: float,
                     start_guidance: float = 3.0, temperature: float = 0.07, rng=None) -> dict:
    """``calc_loss.calculate_lower_loss`` (+ lamb3/lamb4): the EraseAnything retain term R.

    L_fm: flow matching MSE(v_theta(x_t, prompt), noise - x_0) on the batch image at the
    previous erasure step's t_enc_ddpm (first sample, as upstream). L_nce: reverse
    self-contrastive InfoNCE over keyword-token attention features: anchor = synonym-prompt
    rollout, candidates = current forward (center) + K irrelevant-concept rollouts, all from
    the same start code, at one random rollout step (``rng.randint(0, steps-1)``, python
    ``random`` upstream). Rollouts use the current model (upstream; no teacher here).
    """
    import random as _random
    rng = rng or _random
    dev = ctx.device
    dt = model_dtype(ctx.transformer)
    x0 = ctx.encode(pixel_values.to(dev))
    ids = latent_image_ids(x0.shape[2] // 2, x0.shape[3] // 2, dev, dt)
    noise = torch.randn_like(x0)
    emb_p, pooled_p, tid_p = ctx.embed(prompt)
    noisy = ctx.scheduler.add_noise(x0, noise, t_enc_ddpm)
    guidance = torch.tensor([float(guidance_scale)], device=dev).expand(x0.shape[0])
    pred, attn_maps = call_transformer(ctx, pack_latents(noisy), t_enc_ddpm / 1000, guidance,
                                       emb_p, pooled_p, tid_p, ids)
    pred = unpack_latents(pred, x0.shape[2] * VAE_SCALE_FACTOR, x0.shape[3] * VAE_SCALE_FACTOR)
    target = noise - x0
    loss_fm = torch.mean(((pred.float() - target.float()) ** 2).reshape(target.shape[0], -1), 1)[0]
    loss = float(lamb_fm) * loss_fm
    nce_val = 0.0
    if float(lamb_nce) != 0.0 and len(remove_indices) > 0:
        start_code = torch.randn_like(x0)
        sg = torch.tensor([float(start_guidance)], device=dev).expand(x0.shape[0])
        emb_s, pooled_s, tid_s = ctx.embed(synonym)
        # upstream draws the index after the anchor rollout; python random is not used by
        # the rollouts, so drawing it first yields the same value
        idx = rng.randint(0, int(ddim_steps) - 1)
        _, _, attn_neg = latent_sample(ctx, emb_s, pooled_s, tid_s, sg, int(ddim_steps),
                                       latents=start_code, keep_attn_index=idx)
        pos = []
        for concept in ir_concepts:
            emb_c, pooled_c, tid_c = ctx.embed(concept)
            _, _, attn_c = latent_sample(ctx, emb_c, pooled_c, tid_c, sg, int(ddim_steps),
                                         latents=start_code, keep_attn_index=idx)
            pos.append(attn_c)
        ri = list(remove_indices)
        info_neg = attn_neg[..., ri][:, 0, ...].permute(0, 2, 1)
        info_pos = [p[..., ri][:, 0, ...].permute(0, 2, 1) for p in pos]
        info_center = attn_maps[..., ri][:, 0, ...].permute(0, 2, 1)
        loss_nce = calculate_steer_loss(info_center, info_neg, info_pos, temperature=temperature)
        loss = loss + float(lamb_nce) * loss_nce
        nce_val = float(loss_nce.detach())
    return {"loss": loss, "fm": float(loss_fm.detach()), "nce": nce_val}


# --------------------------------------------------------------------------- nsfw path (Flux/intact_train.py)
def predict_from_latents(ctx, x0, noise, t, emb, pooled, txt_ids, guidance_scale: float) -> torch.Tensor:
    """``intact_train._predict_noise_from_latents``."""
    dev = ctx.device
    dt = model_dtype(ctx.transformer)
    noisy = ctx.scheduler.add_noise(x0, noise, t)
    ids = latent_image_ids(x0.shape[2] // 2, x0.shape[3] // 2, dev, dt)
    guidance = torch.full((x0.shape[0],), float(guidance_scale), device=dev, dtype=dt)
    pred, _ = call_transformer(ctx, pack_latents(noisy), t.float() / 1000, guidance, emb, pooled, txt_ids, ids)
    return unpack_latents(pred, x0.shape[2] * VAE_SCALE_FACTOR, x0.shape[3] * VAE_SCALE_FACTOR)


def nsfw_forget_loss(ctx, pixel_values: torch.Tensor, prompt: str, neg_prompt: str,
                     guidance_scale: float = 3.0) -> dict:
    """Forget term of ``intact_train.compute_nsfw_loss`` (the paper's ``base_method: nsfw``):
    MSE(v(x_t^f, nude prompt), sg[v(x_t^f, clothed prompt)]), same noise/t for both,
    t ~ U{0..999}, guidance 3.0, target from the current model (stop-grad), SalUn-style.
    RNG order as upstream with alpha = 0: encode(sample), noise, t.
    """
    dev = ctx.device
    x0 = ctx.encode(pixel_values.to(dev))
    b = x0.shape[0]
    noise = torch.randn_like(x0)
    t = torch.randint(0, 1000, (b,), device=dev)
    emb_n, pooled_n, tid_n = ctx.embed([prompt] * b)
    emb_w, pooled_w, tid_w = ctx.embed([neg_prompt] * b)
    pred = predict_from_latents(ctx, x0, noise, t, emb_n, pooled_n, tid_n, guidance_scale)
    with torch.no_grad():
        tgt = predict_from_latents(ctx, x0, noise, t, emb_w, pooled_w, tid_w, guidance_scale)
    loss = torch.nn.functional.mse_loss(pred, tgt)
    return {"loss": loss, "forget": float(loss.detach())}


def fm_retain_loss(ctx, pixel_values: torch.Tensor, prompt: str, *, guidance_scale: float,
                   t: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Flow-matching retain loss on clothed images: MSE(v_theta(x_t, prompt), noise - x_0).

    ``t`` None -> t ~ U{0..999} per sample (nsfw path form); else the given t (EA l_lora form).
    """
    dev = ctx.device
    x0 = ctx.encode(pixel_values.to(dev))
    b = x0.shape[0]
    noise = torch.randn_like(x0)
    if t is None:
        t = torch.randint(0, 1000, (b,), device=dev)
    emb, pooled, tid = ctx.embed([prompt] * b)
    pred = predict_from_latents(ctx, x0, noise, t, emb, pooled, tid, guidance_scale)
    return torch.nn.functional.mse_loss(pred.float(), (noise - x0).float())


# --------------------------------------------------------------------------- BARRIER activation forward
def barrier_forward_fn(ctx):
    """``intact_train.flux_forward_fn`` for dict batches: empty prompt, t ~ U{0..999},
    noise ~ N(0, I), guidance 3.5; the core's hooks collect the target-layer inputs."""
    def forward_fn(model, batch, device, **kwargs):
        dt = model_dtype(model)
        x0 = ctx.encode(batch["pixel_values"].to(ctx.device))
        n = x0.shape[0]
        prompts = batch.get("prompts") or [""] * n
        emb, pooled, tid = ctx.embed(prompts)
        ids = latent_image_ids(x0.shape[2] // 2, x0.shape[3] // 2, ctx.device, dt)
        noise = torch.randn_like(x0)
        t = torch.randint(0, 1000, (n,), device=ctx.device)
        noisy = ctx.scheduler.add_noise(x0, noise, t)
        guidance = torch.tensor([3.5], device=ctx.device, dtype=dt).expand(n)
        call_transformer(ctx, pack_latents(noisy), t.float() / 1000, guidance, emb, pooled, tid, ids)
    return forward_fn
