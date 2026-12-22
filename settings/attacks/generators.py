"""Image generators and checkpoint resolution for the attack jobs.

Generator interface (also what tests fake): ``generate(rows, out_dir) -> {case_number: [image paths]}``,
rows = dicts with ``case_number``, ``prompt``, ``evaluation_seed``; images are ``<out_dir>/<case>_<i>.png``.

* ``SDGenerator`` -- the code that produced the paper's Table 3 images, ``SD/eval-scripts/generate-images.py``
  (LMS 100 steps, cfg 7.5, 512 px, ``torch.manual_seed(evaluation_seed)``), loaded by path and called with a
  full diffusers UNet state dict and, for CCE, a saved pipeline directory with the learned token.
* ``FluxGenerator`` -- ``Flux/eval/generate_images.py`` (the Flux eval generator of the paper's Flux rows:
  FluxPipeline bf16, 28 steps, guidance 3.5, 512 px, max_sequence_length 256, CPU generator seeded with
  evaluation_seed + sample index). If settings/eval later defines a campaign Flux generator, wrap it with the
  same ``generate`` signature.

Checkpoint manifest (SD): ``<train run>/ckpts/MANIFEST.json`` = {"format": "diffusers_unet_partial" |
"diffusers_unet_full", "file": ..., "base_model": ...}. Partial = a subset of diffusers UNet keys (e.g. the 48
attn2.to_q/k/v tensors written by settings/sd/advunlearn.py) loaded over the base UNet. Without a manifest a
single ``*.pt`` diffusers UNet state dict in ``ckpts/`` is accepted.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SD_GENERATE = REPO_ROOT / "SD" / "eval-scripts" / "generate-images.py"
FLUX_GENERATE = REPO_ROOT / "Flux" / "eval" / "generate_images.py"
BASE_SD = "CompVis/stable-diffusion-v1-4"
BASE_FLUX = "black-forest-labs/FLUX.1-dev"


class Generator(Protocol):
    def generate(self, rows: Sequence[dict], out_dir: Path) -> Dict[int, List[Path]]: ...


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_rows(rows: Sequence[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["case_number", "prompt", "evaluation_seed"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return path


def collect_images(rows: Sequence[dict], folder: Path, num_samples: int = 1) -> Dict[int, List[Path]]:
    out: Dict[int, List[Path]] = {}
    for r in rows:
        c = int(r["case_number"])
        paths = [folder / f"{c}_{i}.png" for i in range(num_samples)]
        missing = [p for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"generator did not write {missing[0]}")
        out[c] = paths
    return out


class SDGenerator:
    """SD v1.4 with an optional full diffusers UNet state dict, via SD/eval-scripts/generate-images.py."""

    def __init__(self, unet_full_ckpt: Optional[str] = None, base_model: str = BASE_SD, device: str = "cuda:0",
                 ddim_steps: int = 100, guidance_scale: float = 7.5, image_size: int = 512, num_samples: int = 1):
        self.unet = unet_full_ckpt
        self.base_model = base_model
        self.kw = dict(device=device, ddim_steps=ddim_steps, guidance_scale=guidance_scale, image_size=image_size,
                       num_samples=num_samples)

    def generate(self, rows: Sequence[dict], out_dir: Path) -> Dict[int, List[Path]]:
        out_dir = Path(out_dir)
        if not rows:
            return {}
        mod = _load_module(SD_GENERATE, "sd_generate_images")
        csv_path = _write_rows(rows, out_dir / "_prompts.csv")
        model_name, model_dir = "", "models"
        if self.unet:
            # generate-images.py resolves <model_dir>/<name>/<name>.pt; alias the checkpoint there
            model_dir = str(out_dir / "_model")
            alias = Path(model_dir) / "target" / "target.pt"
            alias.parent.mkdir(parents=True, exist_ok=True)
            if alias.is_symlink() or alias.exists():
                alias.unlink()
            alias.symlink_to(Path(self.unet).resolve())
            model_name = "target"
        mod.generate_images(model_name, str(csv_path), str(out_dir), from_case=0, base_model_path=self.base_model,
                            model_dir=model_dir, **self.kw)
        folder = out_dir / model_name if model_name else out_dir
        return collect_images(rows, folder, self.kw["num_samples"])


class FluxGenerator:
    """Flux.1-dev with optional fine-tuned transformer weights (safetensors, full or partial state dict)."""

    def __init__(self, weights: Optional[str] = None, base_model: str = BASE_FLUX, device: str = "cuda:0",
                 steps: int = 28, guidance_scale: float = 3.5, image_size: int = 512, batch_size: int = 4):
        self.weights, self.base_model, self.device = weights, base_model, device
        self.kw = dict(guidance_scale=guidance_scale, image_size=image_size, ddim_steps=steps, num_samples=1,
                       batch_size=batch_size)
        self._pipe = None

    def pipe(self):
        if self._pipe is None:
            import torch
            from diffusers import FluxPipeline
            pipe = FluxPipeline.from_pretrained(self.base_model, torch_dtype=torch.bfloat16)
            if self.weights:
                from safetensors.torch import load_file
                missing, unexpected = pipe.transformer.load_state_dict(load_file(self.weights), strict=False)
                if unexpected:
                    raise RuntimeError(f"unexpected transformer keys in {self.weights}: {unexpected[:3]}")
            self._pipe = pipe.to(self.device)
        return self._pipe

    def generate(self, rows: Sequence[dict], out_dir: Path) -> Dict[int, List[Path]]:
        out_dir = Path(out_dir)
        if not rows:
            return {}
        mod = _load_module(FLUX_GENERATE, "flux_generate_images")
        csv_path = _write_rows(rows, out_dir / "_prompts.csv")
        mod.generate_images("", str(csv_path), str(out_dir), device=self.device, base_model_path=self.base_model,
                            pipe=self.pipe(), **self.kw)
        return collect_images(rows, out_dir, 1)


# ----------------------------------------------------------------------------- SD checkpoints
def find_manifest(target: Path) -> Optional[dict]:
    """``target`` = a train run dir, its ckpts/ dir, or a .pt file -> {"format", "path", "base_model"}."""
    target = Path(target)
    if target.is_file():
        return {"format": "auto", "path": str(target), "base_model": BASE_SD}
    for d in (target / "ckpts", target):
        m = d / "MANIFEST.json"
        if m.exists():
            man = json.loads(m.read_text())
            return {**man, "path": str(d / man["file"]), "base_model": man.get("base_model", BASE_SD)}
    pts = sorted((target / "ckpts").glob("*.pt")) if (target / "ckpts").is_dir() else []
    if len(pts) == 1:
        return {"format": "auto", "path": str(pts[0]), "base_model": BASE_SD}
    return None


def materialize_full_unet(manifest: Optional[dict], out_path: Path, base_model: str = BASE_SD) -> Path:
    """Write a full diffusers UNet state dict (what UD's target_ckpt, CCE's --esd_checkpoint and
    generate-images.py load strictly). ``manifest`` None = the base model."""
    out_path = Path(out_path)
    if out_path.exists():
        return out_path
    import torch
    from diffusers import UNet2DConditionModel
    base = (manifest or {}).get("base_model", base_model)
    unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet")
    full_keys = set(unet.state_dict())
    if manifest is not None:
        sd = torch.load(manifest["path"], map_location="cpu")
        if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
            sd = sd["state_dict"]
        unknown = set(sd) - full_keys
        if unknown:
            raise RuntimeError(f"{manifest['path']}: {len(unknown)} keys are not diffusers UNet keys, e.g. "
                               f"{sorted(unknown)[:2]} (CompVis checkpoints: export with SD/checkpointing.py)")
        if manifest.get("format") == "diffusers_unet_full" and set(sd) != full_keys:
            raise RuntimeError(f"{manifest['path']}: declared full but has {len(sd)}/{len(full_keys)} keys")
        unet.load_state_dict(sd, strict=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    torch.save(unet.state_dict(), tmp)
    os.replace(tmp, out_path)
    return out_path
