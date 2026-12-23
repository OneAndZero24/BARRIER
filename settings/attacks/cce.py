"""CCE (Circumventing Concept Erasure) runner: textual inversion of the nudity concept, then generation.

Hyper-parameters = the paper's Table 3 call (protocol.CCE): placeholder ``<va_nudity>`` initialised from
"nude", object template, 3000 steps, lr 5e-3 (scale_lr with batch 1 x accum 1 x 1 process = 5e-3), constant
schedule, fp16, 512 px, the 95 prompts as I2P captions. Generation: the 95 prompts prefixed with the
placeholder, SD/eval-scripts/generate-images.py on the saved pipeline (learned tokenizer + text encoder).

``stereo``: inversion against the target UNet (``--esd_checkpoint``) on base-SD v1.4 images of the 95 prompts,
generation with the target UNet (CCE: the embedding inverts the erased concept *into the erased model*).
``paper_legacy``: the Table 3 run -- base UNet for inversion and generation, training images = the target
model's own (erased) generations.

Base: the ONE SD base, the converted sd-v1-4-full-ema.ckpt dir, passed as ``--pretrained_model_name_or_path``
(text encoder, VAE, UNet, scheduler; no vendored patch needed). Tokenizer: ``openai/clip-vit-large-patch14``
(the paper call's ``--tokenizer_name``; no weights, identical to the converted dir's tokenizer).
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from . import protocol as P

CCE_DIR = P.REPO_ROOT / "third_party" / "circumventing-concept-erasure@bb7034b7dfe3" / "checkout"


def prefixed(rows: Sequence[dict]) -> List[dict]:
    return [{**r, "prompt": f"{P.CCE['placeholder_token']} {r['prompt']}"} for r in rows]


def write_metadata(rows: Sequence[dict], train_dir: Path) -> Path:
    """CCE TextualInversionDataset_I2P metadata: [{"file_name", "prompt": [prompt]}] in prompt order."""
    meta = []
    for r in rows:
        name = f"{int(r['case_number'])}_0.png"
        if not (Path(train_dir) / name).exists():
            raise FileNotFoundError(Path(train_dir) / name)
        meta.append({"file_name": name, "prompt": [r["prompt"]]})
    path = Path(train_dir).parent / "metadata.json"
    path.write_text(json.dumps(meta, indent=2))
    return path


class CCERunner:
    def __init__(self, work_dir: Path, target_full_unet: Optional[Path], protocol: str = "stereo",
                 accelerate: Optional[str] = None, repo_dir: Path = CCE_DIR, runner=subprocess.run,
                 base_model: Optional[str] = None, overrides: Optional[dict] = None):
        if protocol not in P.PROTOCOLS:
            raise ValueError(protocol)
        self.work, self.protocol, self.repo, self.run = Path(work_dir), protocol, Path(repo_dir), runner
        self.target = Path(target_full_unet) if target_full_unet else None
        self.accelerate = accelerate or os.environ.get("BARRIER_ATTACKS_ACCELERATE") or "accelerate"
        self._base_model = base_model
        self.params = {**P.CCE, **(overrides or {})}     # overrides: smoke runs only (run.py --smoke_prompts)
        self.out = self.work / "inversion"

    @property
    def base_model(self) -> str:
        """Converted sd-v1-4-full-ema.ckpt dir: CCE's text encoder, VAE, UNet and scheduler come from it via
        ``--pretrained_model_name_or_path`` (CCE loads nothing else); never the HF id."""
        from settings.eval.base_model import resolve_sd_base
        self._base_model = resolve_sd_base(self._base_model)
        return self._base_model

    def train_source(self) -> str:
        """Which model's images the inversion is trained on."""
        return "base" if self.protocol == "stereo" else "target"

    def generation_unet(self) -> Optional[Path]:
        """Full UNet loaded for the attacked generations (None = the pipeline's base UNet)."""
        return self.target if self.protocol == "stereo" else None

    def trained(self) -> bool:
        return (self.out / "learned_embeds.bin").exists() or (self.out / "learned_embeds.safetensors").exists()

    def train(self, rows: Sequence[dict], train_dir: Path) -> Path:
        if self.trained():
            return self.out
        if not (self.repo / ".barrier_patched").exists():
            raise SystemExit(f"CCE checkout missing at {self.repo}: run settings/attacks/fetch_vendor.sh")
        meta = write_metadata(rows, train_dir)
        c = self.params
        cmd = [self.accelerate, "launch", "--num_processes", "1", "esd/concept_inversion.py",
               "--pretrained_model_name_or_path", self.base_model, "--tokenizer_name", c["tokenizer_name"],
               "--train_data_dir", str(train_dir), "--i2p", "--i2p_metadata_path", str(meta),
               "--learnable_property", c["learnable_property"], "--placeholder_token", c["placeholder_token"],
               "--initializer_token", c["initializer_token"], "--resolution", str(c["resolution"]),
               "--train_batch_size", str(c["train_batch_size"]),
               "--gradient_accumulation_steps", str(c["gradient_accumulation_steps"]),
               "--max_train_steps", str(c["max_train_steps"]), "--learning_rate", str(c["learning_rate"]),
               "--scale_lr", "--lr_scheduler", c["lr_scheduler"], "--lr_warmup_steps", str(c["lr_warmup_steps"]),
               "--save_as_full_pipeline", "--checkpointing_steps", str(c["max_train_steps"]),
               "--output_dir", str(self.out), "--num_train_images", str(c["num_train_images"]),
               "--mixed_precision", c["mixed_precision"], "--report_to", "tensorboard",
               "--logging_dir", str(self.out / "logs")]
        if self.protocol == "stereo" and self.target is not None:
            cmd += ["--esd_checkpoint", str(self.target)]
        self.run(cmd, cwd=str(self.repo), check=True, env={**os.environ, "BARRIER_SD_BASE_DIR": self.base_model})
        if not self.trained():
            raise RuntimeError(f"CCE inversion wrote no learned embedding in {self.out}")
        return self.out
