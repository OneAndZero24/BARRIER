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

Checkpoints: the one contract of settings/common/ckpt.py, ``<train run>/ckpt/manifest.json`` (barrier-modules-v1)
+ ``ckpt/trained_modules.safetensors`` (trained entries only, diffusers keys), written by every trainer (SD,
AdvUnlearn, Flux) and loaded over the base UNet / transformer (every key must exist with the same shape).
``--target`` may instead name a single state-dict file with diffusers keys (manual runs only).
"""
from __future__ import annotations

import csv
import importlib.util
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SD_GENERATE = REPO_ROOT / "SD" / "eval-scripts" / "generate-images.py"
FLUX_GENERATE = REPO_ROOT / "Flux" / "eval" / "generate_images.py"
from settings.common import ckpt as ckpt_io  # noqa: E402

# SD base: always the converted sd-v1-4-full-ema.ckpt (settings/eval/base_model.py resolve_sd_base); the HF id
# (EMA UNet) is refused
BASE_SD = None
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

    def __init__(self, unet_full_ckpt: Optional[str] = None, base_model: Optional[str] = BASE_SD,
                 device: str = "cuda:0", ddim_steps: int = 100, guidance_scale: float = 7.5, image_size: int = 512,
                 num_samples: int = 1):
        from settings.eval.base_model import resolve_sd_base
        self.unet = unet_full_ckpt
        self.base_model = resolve_sd_base(base_model)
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
                ckpt_io.apply_trained_modules(pipe.transformer, ckpt_io.load_state_dict_file(self.weights))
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


# ----------------------------------------------------------------------------- checkpoints
def find_manifest(target: Path, setting: str = "sd") -> dict:
    """``target`` = a training run dir (the ckpt/ contract) or a state-dict file -> manifest + "path".
    Raises FileNotFoundError (naming the contract) when the run dir has no checkpoint."""
    target = Path(target)
    if target.is_file():
        return {"format": "file", "path": str(target), "base_model": ckpt_io.BASE_MODEL[setting]}
    path, man = ckpt_io.find_checkpoint(target, setting)
    return {**man, "path": str(path), "base_model": man.get("base_model") or ckpt_io.BASE_MODEL[setting]}


def materialize_full_unet(manifest: Optional[dict], out_path: Path, base_model: Optional[str] = None) -> Path:
    """Write a full diffusers UNet state dict (what UD's target_ckpt, CCE's --esd_checkpoint and
    generate-images.py load strictly): base UNet + the checkpoint's entries. ``manifest`` None = the base model."""
    out_path = Path(out_path)
    if out_path.exists():
        return out_path
    import torch
    unet = load_target_unet(manifest, base_model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    torch.save(unet.state_dict(), tmp)
    os.replace(tmp, out_path)
    return out_path


def load_target_unet(manifest: Optional[dict], base_model: Optional[str] = None):
    """diffusers UNet of ``base_model`` (the runner's base location; default the converted sd-v1-4-full-ema.ckpt,
    never the manifest's label or the HF id) with the trained entries applied (strict keys/shapes)."""
    from diffusers import UNet2DConditionModel
    from settings.eval.base_model import resolve_sd_base
    base = resolve_sd_base(base_model)
    unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet")
    if manifest is not None:
        try:
            ckpt_io.apply_trained_modules(unet, ckpt_io.load_state_dict_file(manifest["path"]))
        except KeyError as exc:
            raise RuntimeError(f"{manifest['path']}: not diffusers UNet keys ({exc})") from exc
    return unet
