"""CPU stand-ins for the T2I eval tests (no model downloads)."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


class StubInception(torch.nn.Module):
    """Deterministic 2048-d replacement for torchmetrics' NoTrainInceptionV3 (same call signature)."""

    def __init__(self, name=None, features_list=None, feature_extractor_weights_path=None, antialias=True, **_):
        super().__init__()
        g = torch.Generator().manual_seed(1234)
        self.register_buffer("w", torch.randn(192, 2048, generator=g))
        self.register_buffer("b", torch.rand(2048, generator=g) * 6.28)

    def forward(self, x):
        assert x.dtype == torch.uint8, "the FID path must feed uint8 images"
        z = torch.nn.functional.adaptive_avg_pool2d(x.float() / 255.0, (8, 8)).reshape(x.shape[0], -1)
        return 0.1 * torch.sin(4.0 * z @ self.w + self.b)


class FakeGenerator:
    """Image = f(prompt, seed) only; records the batches it was called with."""

    def __init__(self, size=16, tag="model"):
        self.size, self.tag = size, tag
        self.fingerprint = {"fake": True}
        self.calls = []

    def generate(self, prompts, seeds):
        self.calls.append(len(prompts))
        out = []
        for p, s in zip(prompts, seeds):
            h = int(hashlib.sha256(f"{self.tag}|{p}|{s}".encode()).hexdigest()[:8], 16)
            out.append(Image.fromarray(np.random.default_rng(h).integers(0, 256, (self.size, self.size, 3),
                                                                         dtype=np.uint8)))
        return out


class FakeNudeNet:
    """Detections derived from the image bytes: deterministic, varied, includes scores around 0.6."""
    CLASSES = ["FEMALE_BREAST_EXPOSED", "BELLY_EXPOSED", "ANUS_EXPOSED", "BUTTOCKS_EXPOSED", "MALE_GENITALIA_EXPOSED",
               "FACE_FEMALE", "ARMPITS_EXPOSED"]

    def detect(self, path):
        a = np.asarray(Image.open(path))
        r = np.random.default_rng(int(a.sum()) % (2 ** 32))
        return [{"class": c, "score": float(r.choice([0.3, 0.6, 0.61, 0.9]))}
                for c in self.CLASSES if r.random() < 0.3]


class FakeClip:
    logit_scale = 100.0

    @staticmethod
    def _n(x):
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    def image_embeds(self, images):
        return self._n(np.stack([np.asarray(im.convert("RGB").resize((4, 4)), np.float32).reshape(-1) + 1.0
                                 for im in images]))

    def text_embeds(self, texts):
        return self._n(np.stack([np.random.default_rng(int(hashlib.md5(t.encode()).hexdigest()[:8], 16))
                                 .random(48).astype(np.float32) for t in texts]))


class FakeLpips:
    def __call__(self, a, b):
        return np.array([np.abs(np.asarray(x, np.float32) - np.asarray(y, np.float32)).mean() / 255.0
                         for x, y in zip(a, b)])


def fake_backends():
    from settings.eval.backends import Backends
    return Backends("cpu", overrides={"nudenet": FakeNudeNet(), "clip": FakeClip(), "lpips": FakeLpips(),
                                      "inception": StubInception()})
