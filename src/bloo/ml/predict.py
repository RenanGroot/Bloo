"""Inference on single-cell images."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

from bloo.ml.dataset import build_transforms
from bloo.ml.model import load_checkpoint, pick_device


@dataclass
class Prediction:
    label: str
    confidence: float
    probabilities: dict[str, float]
    source: str = ""

    def is_uncertain(self, threshold: float) -> bool:
        return self.confidence < threshold


class Predictor:
    def __init__(self, model_path: str | Path, device: str = "auto", tta: bool = False):
        self.device = pick_device(device)
        self.model, self.meta = load_checkpoint(model_path, self.device)
        self.classes: list[str] = self.meta["classes"]
        self.transform = build_transforms(self.meta["img_size"], train=False,
                                          mean=self.meta["mean"], std=self.meta["std"])
        self.tta = tta

    @torch.inference_mode()
    def predict_images(self, images: list[Image.Image], batch_size: int = 32,
                       sources: list[str] | None = None) -> list[Prediction]:
        out: list[Prediction] = []
        for i in range(0, len(images), batch_size):
            chunk = images[i:i + batch_size]
            x = torch.stack([self.transform(im.convert("RGB")) for im in chunk]).to(self.device)
            logits = self.model(x)
            if self.tta:  # average over flips: cheap and usually +0.5–1 % accuracy
                logits = (logits + self.model(torch.flip(x, [3])) + self.model(torch.flip(x, [2]))) / 3
            probs = logits.softmax(1).cpu()
            for j, p in enumerate(probs):
                k = int(p.argmax())
                out.append(Prediction(
                    label=self.classes[k],
                    confidence=float(p[k]),
                    probabilities={c: float(v) for c, v in zip(self.classes, p, strict=True)},
                    source=sources[i + j] if sources else "",
                ))
        return out

    def predict_paths(self, paths: list[str | Path], batch_size: int = 32) -> list[Prediction]:
        out: list[Prediction] = []
        for i in range(0, len(paths), batch_size):
            chunk = paths[i:i + batch_size]
            imgs = []
            for p in chunk:
                with Image.open(p) as im:
                    imgs.append(im.convert("RGB"))
            out.extend(self.predict_images(imgs, batch_size, sources=[str(p) for p in chunk]))
        return out


def differential(preds: list[Prediction], threshold: float = 0.0) -> dict[str, int]:
    """Count predictions per class, ignoring those below ``threshold``."""
    return dict(Counter(p.label for p in preds if p.confidence >= threshold))
