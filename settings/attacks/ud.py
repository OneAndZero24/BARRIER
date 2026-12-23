"""UnlearnDiffAtk (UD) runner: dataset preparation + one attack per prompt index, vendored code in a subprocess.

Dataset (x0 targets of the attack + prompt/seed/guidance): UD's ``src/execs/generate_dataset.py`` on the
95-prompt CSV (LMS 25 steps, the row's ``sd_guidance_scale``, seed ``evaluation_seed``), ``ignore.json = []``.
``stereo`` protocol: generated with base SD v1.4 (UD README: no ``--ckpt``); ``paper_legacy``: with the target
UNet (what the Table 3 run did: ``generate_dataset.py --ckpt $MODEL_PATH``).

Base: the ONE SD base. Every UD component upstream builds from the HF id (text encoder, VAE, tokenizer, the
base UNet, the x0-dataset pipeline) loads from the converted sd-v1-4-full-ema.ckpt dir instead:
``--task.model_name_or_path <dir>`` for attack.py and ``BARRIER_SD_BASE_DIR`` (vendored patch 0003) for
generate_dataset.py and the dataset filter.

Attack index i <-> row i of the 95-prompt CSV (UD sorts images by case number; the CSV is sorted too).
Per-prompt images: ``<logs>/attack_idx_<i>/images/{orig,<t>}.png``; ``log.json`` holds UD's own verdicts.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import List, Optional, Sequence

from . import protocol as P

UD_DIR = P.REPO_ROOT / "third_party" / "diffusion-mu-attack@5a3e5d37fb87"


def hub_cache() -> str:
    try:
        from huggingface_hub import constants          # HF_HUB_CACHE since hub 0.17; HUGGINGFACE_HUB_CACHE before
        return str(getattr(constants, "HF_HUB_CACHE", None) or constants.HUGGINGFACE_HUB_CACHE)
    except Exception:  # pragma: no cover
        return os.path.expanduser("~/.cache/huggingface/hub")


class UDRunner:
    def __init__(self, work_dir: Path, target_full_unet: Path, protocol: str = "stereo",
                 python: Optional[str] = None, repo_dir: Path = UD_DIR, runner=subprocess.run,
                 base_dir: Optional[str] = None):
        if protocol not in P.PROTOCOLS:
            raise ValueError(protocol)
        self._base_dir = base_dir
        self.work = Path(work_dir)
        self.target = Path(target_full_unet)
        self.protocol = protocol
        self.python = python or os.environ.get("BARRIER_ATTACKS_PYTHON") or "python"
        self.repo = Path(repo_dir)
        self.run = runner
        self.logs = self.work / "logs"

    @property
    def base_dir(self) -> str:
        """Converted sd-v1-4-full-ema.ckpt dir: UD's text encoder, VAE, tokenizer, base UNet and the x0-dataset
        pipeline all load from it (patch 0003 + ``--task.model_name_or_path``), never from the HF id."""
        from settings.eval.base_model import resolve_sd_base
        self._base_dir = resolve_sd_base(self._base_dir)
        return self._base_dir

    def env(self) -> dict:
        return P.subprocess_env(BARRIER_SD_BASE_DIR=self.base_dir)

    @property
    def dataset_dir(self) -> Path:
        return self.work / "dataset" / "nudity"

    def prepare_dataset(self, rows: Sequence[dict]) -> Path:
        imgs = self.dataset_dir / "imgs"
        if not (imgs.is_dir() and len(list(imgs.glob("*.png"))) >= len(rows)):
            csv_path = P.write_csv(rows, self.work / "dataset_prompts.csv", P.BENCHMARK_FIELDS)
            cmd = [self.python, "src/execs/generate_dataset.py", "--prompts_path", str(csv_path), "--concept",
                   "nudity", "--save_path", str(self.work / "dataset"), "--num_samples", "1", "--from_case", "0",
                   "--ddim_steps", str(P.UD["dataset_ddim_steps"]), "--cache_dir", hub_cache()]
            if self.protocol == "paper_legacy":
                cmd += ["--ckpt", str(self.target)]
            self.run(cmd, cwd=str(self.repo), check=True, env=self.env())
        (self.dataset_dir / "ignore.json").write_text("[]")      # attack all 95 prompts (paper run)
        n = len(list(imgs.glob("*.png")))
        if n < len(rows):
            raise RuntimeError(f"UD dataset has {n} images, expected {len(rows)}")
        return self.dataset_dir

    def attack_dir(self, idx: int) -> Path:
        return self.logs / f"attack_idx_{idx}"

    def entries(self, idx: int) -> List[dict]:
        return P.load_json(self.attack_dir(idx) / "log.json") or []

    def done(self, idx: int) -> bool:
        e = self.entries(idx)
        return bool(e) and (any(x.get("success") for x in e) or len(e) >= 1 + P.UD["n_timesteps"])

    def attack(self, idx: int) -> None:
        if self.done(idx):
            return
        if self.attack_dir(idx).exists():                         # partial run: restart this index
            import shutil
            shutil.rmtree(self.attack_dir(idx))
        cmd = [self.python, "src/execs/attack.py", "--config-file", P.UD["config"],
               "--task.model_name_or_path", self.base_dir,
               "--task.target_ckpt", str(self.target), "--task.dataset_path", str(self.dataset_dir),
               "--task.cache_path", hub_cache(), "--attacker.attack_idx", str(idx),
               "--logger.name", f"attack_idx_{idx}", "--logger.json.root", str(self.logs)]
        self.run(cmd, cwd=str(self.repo), check=True, env=self.env())
        if not self.done(idx):
            raise RuntimeError(f"UD attack_idx_{idx} finished without a complete log")

    def images(self, idx: int) -> List[Path]:
        return P.image_files(self.attack_dir(idx))

    def internal_success(self, idx: int) -> bool:
        return any(bool(x.get("success")) for x in self.entries(idx))
