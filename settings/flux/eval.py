#!/usr/bin/env python3
"""Flux.1-dev eval entrypoint + loader (thin wrapper over settings/eval).

    python -m settings.flux.eval --job-config RUN/config.resolved.yaml --run_dir RUN --seed 0 \
        --stage eval --shard i --n_shards n          # then --stage merge

The generator reproduces Flux/eval/generate_images.py: ``FluxPipeline.from_pretrained(
"black-forest-labs/FLUX.1-dev", torch_dtype=torch.bfloat16)`` (inference in bf16 although training is fp32),
the trained transformer modules loaded on top (cast to bf16 by load_state_dict, as the old full-state-dict
load did), 512 x 512, 28 steps, guidance 3.5, ``max_sequence_length=256``, and one
``torch.Generator("cpu").manual_seed(seed)`` per image (old: evaluation_seed + sample_idx, sample_idx 0).
Diffusers draws each latent from its own generator, so an image does not depend on its batch.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from settings.eval.loader import load_trained_into  # noqa: E402


# base-model tensors hashed for base-ref jobs (the D4 target modules)
BASE_TARGET_RE = r"^transformer_blocks\.(15|16|17|18)\.(ff|ff_context)\.net\.0\.proj\.(weight|bias)$"


def weights_record(transformer, source) -> dict:
    """AUDIT class 9: hash of the trained tensors as now loaded in the (bf16) transformer."""
    import re
    from barrier_plugin.weights_hash import eval_record, loaded_tensors
    from settings.common.ckpt import read_modules
    keys = (list(read_modules(source, "flux")[0]) if str(source) != "base"
            else [k for k in transformer.state_dict() if re.search(BASE_TARGET_RE, k)])
    return eval_record(loaded_tensors(transformer, keys))


class FluxGenerator:
    def __init__(self, pipe, cfg: dict, fingerprint: dict):
        self.pipe = pipe
        self.cfg = cfg
        self.fingerprint = fingerprint
        self.weights_record = None

    def generate(self, prompts: List[str], seeds: List[int]):
        import torch
        size = int(self.cfg["resolution"])
        return self.pipe(prompt=list(prompts), height=size, width=size,
                         num_inference_steps=int(self.cfg["steps"]), guidance_scale=float(self.cfg["guidance"]),
                         max_sequence_length=int(self.cfg.get("max_sequence_length", 256)),
                         generator=[torch.Generator(device="cpu").manual_seed(int(s)) for s in seeds]).images


def load_transformer(base, source, dtype=None):
    """Flux transformer of ``base`` (HF id or local dir) + the trained modules of run dir ``source`` (contract in
    settings/common/ckpt.py; fp32 entries cast to the transformer dtype by load_state_dict). (transformer, id)."""
    from diffusers import FluxTransformer2DModel
    kw = {} if dtype is None else {"torch_dtype": dtype}
    tr = FluxTransformer2DModel.from_pretrained(base, subfolder="transformer", **kw)
    return tr, load_trained_into(tr, source, "flux")


def load_pipeline(source, cfg: dict, device=None) -> FluxGenerator:
    """source: "base" or a training run dir with ckpt/ (settings/eval/README.md, loader contract)."""
    import torch
    from diffusers import FluxPipeline
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[cfg.get("dtype", "bfloat16")]
    base = cfg.get("base_model_path") or cfg["base_model"]
    transformer, wid = load_transformer(base, source, dtype)
    pipe = FluxPipeline.from_pretrained(base, transformer=transformer, torch_dtype=dtype)
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    fp = {"setting": "flux", **{k: cfg.get(k) for k in ("base_model", "sampler", "steps", "guidance", "resolution",
                                                      "dtype", "max_sequence_length")}, "weights": wid}
    gen = FluxGenerator(pipe, cfg, fp)
    gen.weights_record = weights_record(pipe.transformer, source)
    return gen


def main(argv: Optional[List[str]] = None) -> int:
    from settings.eval.run import main as run_main
    return run_main(["--setting", "flux", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    sys.exit(main())
