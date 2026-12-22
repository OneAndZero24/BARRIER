"""Tiny CPU stand-ins for the FLUX.1-dev components used by settings/flux (no download).

TinyFlux mirrors the interface the adapter relies on: ``transformer_blocks.{i}.ff.net.0.proj``
and ``ff_context.net.0.proj`` Linear modules, ``config.in_channels``, ``.device`` and
``forward(hidden_states, timestep, guidance, pooled_projections, encoder_hidden_states,
txt_ids, img_ids, return_dict=False) -> (pred, attn_maps of the last dual block)``.
"""
from __future__ import annotations

import hashlib
import math
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

C_LAT = 4          # latent channels -> in_channels 16
DIM = 8
HEADS = 2
TXT_DIM = 8
POOL_DIM = 6
SEQ = 8            # max_sequence_length in tests
RES = 32           # 32 px -> 4x4 latent -> 4 packed tokens


class _GELUProj(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.proj = nn.Linear(d, h)

    def forward(self, x):
        return F.gelu(self.proj(x), approximate="tanh")


class _FF(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.ModuleList([_GELUProj(d, 4 * d), nn.Dropout(0.0), nn.Linear(4 * d, d)])

    def forward(self, x):
        for m in self.net:
            x = m(x)
        return x


class _Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.to_q, self.to_k, self.to_v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.add_q_proj, self.add_k_proj, self.add_v_proj = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.to_out, self.to_add_out = nn.Linear(d, d), nn.Linear(d, d)
        self.ff = _FF(d)
        self.ff_context = _FF(d)

    def _split(self, x):
        b, n, d = x.shape
        return x.view(b, n, self.heads, d // self.heads).transpose(1, 2)

    def forward(self, h, e, temb):
        h = h + temb[:, None]
        e = e + temb[:, None]
        q = self._split(torch.cat([self.add_q_proj(e), self.to_q(h)], 1))
        k = self._split(torch.cat([self.add_k_proj(e), self.to_k(h)], 1))
        v = self._split(torch.cat([self.add_v_proj(e), self.to_v(h)], 1))
        attn = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]), dim=-1)
        o = (attn @ v).transpose(1, 2).reshape(h.shape[0], -1, h.shape[-1])
        ne = e.shape[1]
        e = e + self.to_add_out(o[:, :ne])
        h = h + self.to_out(o[:, ne:])
        h = h + self.ff(h)
        e = e + self.ff_context(e)
        return e, h, attn


class TinyFlux(nn.Module):
    def __init__(self, n_blocks=3, seed=0):
        super().__init__()
        g = torch.manual_seed(seed)  # noqa: F841 (deterministic init; tests re-seed afterwards)
        self.config = SimpleNamespace(in_channels=4 * C_LAT, guidance_embeds=True)
        self.x_embedder = nn.Linear(4 * C_LAT, DIM)
        self.context_embedder = nn.Linear(TXT_DIM, DIM)
        self.time_embed = nn.Linear(2 + POOL_DIM, DIM)
        self.transformer_blocks = nn.ModuleList([_Block(DIM, HEADS) for _ in range(n_blocks)])
        self.proj_out = nn.Linear(DIM, 4 * C_LAT)
        self.gradient_checkpointing = False

    @property
    def device(self):
        return next(self.parameters()).device

    def enable_gradient_checkpointing(self):
        self.gradient_checkpointing = True

    def forward(self, hidden_states, timestep, guidance, pooled_projections, encoder_hidden_states,
                txt_ids, img_ids, return_dict=False):
        b = hidden_states.shape[0]
        t = timestep.reshape(-1).expand(b)
        gd = (guidance.reshape(-1).expand(b) if guidance is not None else torch.zeros(b)) / 10.0
        temb = self.time_embed(torch.cat([t[:, None], gd[:, None], pooled_projections.expand(b, -1)], 1))
        h = self.x_embedder(hidden_states)
        e = self.context_embedder(encoder_hidden_states.expand(b, -1, -1))
        attn = None
        for blk in self.transformer_blocks:
            e, h, attn = blk(h, e, temb)
        return (self.proj_out(h), attn)


class TinyScheduler:
    """CustomFlowMatchEulerDiscreteScheduler semantics: linear add_noise, random sigmoid train timesteps."""

    def add_noise(self, x, noise, t):
        t01 = (t / 1000).to(dtype=x.dtype)
        while t01.ndim < x.ndim:
            t01 = t01.unsqueeze(-1)
        return (1 - t01) * x + t01 * noise

    def set_train_timesteps(self, n, device):
        s = torch.sigmoid(torch.randn((n,), device=device))
        self.timesteps, _ = torch.sort((1 - s) * 1000, descending=True)
        self.sigmas = torch.cat([self.timesteps / 1000, torch.zeros(1)])
        self._i = 0

    def step(self, pred, t, x, return_dict=False):
        s, s1 = self.sigmas[self._i], self.sigmas[self._i + 1]
        self._i += 1
        return (x + (s1 - s) * pred,)


class TinyTokenizer:
    """Word-level stand-in for T5TokenizerFast (eos 1, pad 0)."""

    def __call__(self, text, padding="max_length", max_length=SEQ, truncation=True, return_tensors="np", **kw):
        ids = [2 + int(hashlib.sha256(w.encode()).hexdigest(), 16) % 997 for w in text.split(" ") if w]
        ids = (ids + [1])[:max_length]
        ids = ids + [0] * (max_length - len(ids))
        return SimpleNamespace(input_ids=np.asarray([ids], dtype=np.int64))


def _prompt_tensor(prompt: str, shape):
    g = torch.Generator().manual_seed(int(hashlib.sha256(prompt.encode()).hexdigest()[:12], 16))
    return torch.randn(shape, generator=g)


def tiny_embed(prompt):
    prompts = [prompt] if isinstance(prompt, str) else list(prompt)
    emb = torch.stack([_prompt_tensor("e:" + p, (SEQ, TXT_DIM)) for p in prompts])
    pooled = torch.stack([_prompt_tensor("p:" + p, (POOL_DIM,)) for p in prompts])
    return emb, pooled, torch.zeros(len(prompts), SEQ, 3)


_PROJ = torch.Generator().manual_seed(1234)
_W_VAE = torch.randn(C_LAT, 3, generator=_PROJ)


def tiny_encode(pixels):
    """avg-pool 8x + fixed channel map + 0.1 * N(0, I) (latent_dist.sample uses the global RNG)."""
    x = F.avg_pool2d(pixels.float(), 8)
    z = torch.einsum("oc,bchw->bohw", _W_VAE, x)
    return z + 0.1 * torch.randn_like(z)


class DictImages(torch.utils.data.Dataset):
    def __init__(self, n, seed):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.rand(n, 3, RES, RES, generator=g) * 2 - 1

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return {"pixel_values": self.x[i]}


def tiny_context(n_forget=4, n_retain=4, n_setup=3, seed=0, model=None):
    model = model if model is not None else TinyFlux(seed=seed)
    return SimpleNamespace(
        transformer=model, scheduler=TinyScheduler(), embed=tiny_embed, encode=tiny_encode,
        tokenizer_t5=TinyTokenizer(), device=torch.device("cpu"), resolution=RES, max_seq_len=SEQ,
        latent_channels=C_LAT, forget_train=DictImages(n_forget, 10), retain_train=DictImages(n_retain, 20),
        forget_setup=DictImages(n_setup, 30), retain_setup=DictImages(n_setup, 40))


TINY_OVERRIDES = dict(target_blocks=[1, 2], resolution=RES, max_sequence_length=SEQ, ddim_steps=3,
                      reduced_dim=2, lora_rank=2, lora_alpha=2.0)
