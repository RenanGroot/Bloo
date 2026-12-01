"""Model factory and checkpoint (de)serialisation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

ARCHITECTURES = ("efficientnet_b0", "resnet18", "resnet50", "mobilenet_v3_large", "convnext_tiny")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_model(arch: str, num_classes: int, pretrained: bool = True, dropout: float = 0.3) -> nn.Module:
    from torchvision import models

    if arch not in ARCHITECTURES:
        raise ValueError(f"Arquitetura desconhecida {arch!r}. Opções: {', '.join(ARCHITECTURES)}")
    weights = "DEFAULT" if pretrained else None
    m = getattr(models, arch)(weights=weights)

    if arch.startswith("resnet"):
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, num_classes))
    elif arch.startswith("efficientnet") or arch.startswith("mobilenet"):
        last = m.classifier[-1]
        m.classifier[-1] = nn.Linear(last.in_features, num_classes)
        for layer in m.classifier:
            if isinstance(layer, nn.Dropout):
                layer.p = dropout
    elif arch.startswith("convnext"):
        last = m.classifier[-1]
        m.classifier[-1] = nn.Linear(last.in_features, num_classes)
    return m


def head_parameters(model: nn.Module, arch: str):
    """Parameters of the classification head (trained alone during warm-up)."""
    return (model.fc if arch.startswith("resnet") else model.classifier).parameters()


def save_checkpoint(path: str | Path, model: nn.Module, arch: str, classes: list[str], img_size: int,
                    metrics: dict[str, Any] | None = None, extra: dict[str, Any] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format": "bloo-wbc-classifier",
        "version": 1,
        "arch": arch,
        "classes": list(classes),
        "img_size": img_size,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "state_dict": model.state_dict(),
        "metrics": metrics or {},
        **(extra or {}),
    }, path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[nn.Module, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt.get("format") != "bloo-wbc-classifier":
        raise ValueError(f"{path} não é um modelo Bloo válido.")
    model = build_model(ckpt["arch"], len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    return model, meta


def pick_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
