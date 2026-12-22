"""Per-image metric models, built lazily (tests inject CPU stand-ins through ``Backends(overrides=...)``).

* ``nudenet``  : ``detect(path) -> list[{"class", "score"}] | None``      (settings.eval.nudenet.NudeNetDetector)
* ``clip``     : ``image_embeds(list[PIL]) -> [B, D]`` and ``text_embeds(list[str]) -> [B, D]``, L2-normalised,
                 plus ``logit_scale`` (float). CLIP-T = logit_scale * cos (== the old
                 ``logits_per_image.diagonal()``), model ``openai/clip-vit-base-patch32`` as in SD/pipeline.py
                 and Flux/eval/evaluate.py; CLIP-I = cos of image embeddings of the same model.
* ``lpips``    : ``__call__(list[PIL], list[PIL]) -> [B]``; lpips.LPIPS(net="alex") (as SD/scripts/
                 lpips_eval_pipeline.py), inputs in [-1, 1] at ``lpips_size`` (default 512 = full resolution).
* ``inception``: the torchmetrics FID feature extractor (settings.eval.fid.make_inception).
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch

CLIP_MODEL = "openai/clip-vit-base-patch32"


class HFClip:
    def __init__(self, device, model_name: str = CLIP_MODEL):
        from transformers import CLIPModel, CLIPProcessor
        self.device = device
        self.model = CLIPModel.from_pretrained(model_name).to(device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.logit_scale = float(self.model.logit_scale.exp().item())

    @torch.no_grad()
    def image_embeds(self, images) -> np.ndarray:
        px = self.processor(images=[im.convert("RGB") for im in images], return_tensors="pt")["pixel_values"]
        e = self.model.get_image_features(pixel_values=px.to(self.device))
        return torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()

    @torch.no_grad()
    def text_embeds(self, texts: List[str]) -> np.ndarray:
        t = self.processor(text=list(texts), return_tensors="pt", padding=True, truncation=True)
        e = self.model.get_text_features(input_ids=t["input_ids"].to(self.device),
                                         attention_mask=t["attention_mask"].to(self.device))
        return torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()


class Lpips:
    def __init__(self, device, size: Optional[int] = 512, net: str = "alex"):
        import lpips
        self.device, self.size = device, size
        self.fn = lpips.LPIPS(net=net, verbose=False).to(device).eval()

    def _t(self, im):
        im = im.convert("RGB")
        if self.size and im.size != (self.size, self.size):
            im = im.resize((self.size, self.size), resample=3)  # bicubic
        x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)
        return x

    @torch.no_grad()
    def __call__(self, a, b) -> np.ndarray:
        xa = torch.stack([self._t(i) for i in a]).to(self.device)
        xb = torch.stack([self._t(i) for i in b]).to(self.device)
        return self.fn(xa, xb).reshape(-1).float().cpu().numpy()


class Backends:
    def __init__(self, device="cpu", cfg: Optional[dict] = None, overrides: Optional[Dict] = None):
        self.device = device
        self.cfg = cfg or {}
        self._m: Dict[str, object] = dict(overrides or {})

    def _get(self, name, factory):
        if name not in self._m:
            self._m[name] = factory()
        return self._m[name]

    def nudenet(self):
        from settings.eval.nudenet import NudeNetDetector
        return self._get("nudenet", NudeNetDetector)

    def clip(self):
        return self._get("clip", lambda: HFClip(self.device, self.cfg.get("clip_model", CLIP_MODEL)))

    def lpips(self):
        return self._get("lpips", lambda: Lpips(self.device, self.cfg.get("lpips_size", 512)))

    def inception(self):
        from settings.eval.fid import make_inception
        return self._get("inception", lambda: make_inception(device=self.device))
