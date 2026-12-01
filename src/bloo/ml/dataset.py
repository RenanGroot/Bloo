"""Dataset discovery and PyTorch datasets.

Works with the Kaggle *White Blood Cells Dataset*
(https://www.kaggle.com/datasets/masoudnickparvar/white-blood-cells-dataset)
without assuming an exact layout: every directory whose name maps to a WBC class
(see :func:`bloo.ml.classes.match_class`) is treated as a class folder, and the
split is taken from the closest ancestor named like ``train``/``val``/``test``
(``Test-A`` and ``Test-B`` stay separate splits). When no validation split
exists, a stratified slice of the training data is held out.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from bloo.ml.classes import WBC_CLASSES, match_class, normalize

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class Sample:
    path: Path
    label: str
    split: str


def _split_of(rel_parts: tuple[str, ...]) -> str:
    for part in reversed(rel_parts):
        n = normalize(part)
        if n.startswith("train"):
            return "train"
        if n.startswith("val") or n.startswith("valid"):
            return "val"
        if n.startswith("test"):
            # keep "test-a", "test_b" ... distinct
            return n.replace("_", "-").replace(" ", "-")
    return "all"


def discover(root: str | Path) -> list[Sample]:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Pasta do dataset não encontrada: {root}")
    samples: list[Sample] = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in IMAGE_EXTS or not path.is_file():
            continue
        rel = path.relative_to(root).parts[:-1]
        label = None
        label_idx = -1
        for i in range(len(rel) - 1, -1, -1):
            label = match_class(rel[i])
            if label:
                label_idx = i
                break
        if not label:
            continue
        samples.append(Sample(path, label, _split_of(rel[:label_idx])))
    if not samples:
        raise RuntimeError(
            f"Nenhuma imagem encontrada em {root}. Esperado: pastas por classe ({', '.join(WBC_CLASSES)})."
        )
    return samples


def make_splits(samples: list[Sample], val_fraction: float = 0.15, test_fraction: float = 0.15,
                seed: int = 42) -> dict[str, list[Sample]]:
    """Group samples by split, creating val (and test) splits when missing."""
    by_split: dict[str, list[Sample]] = defaultdict(list)
    for s in samples:
        by_split[s.split].append(s)

    rng = random.Random(seed)
    if "all" in by_split:  # no split folders at all -> split everything
        pool = by_split.pop("all")
        by_split["train"].extend(pool)
        if not any(k.startswith("test") for k in by_split):
            test, rest = _stratified_take(by_split["train"], test_fraction, rng, "test")
            by_split["test"], by_split["train"] = test, rest
    if "val" not in by_split and "train" in by_split:
        val, rest = _stratified_take(by_split["train"], val_fraction, rng, "val")
        by_split["val"], by_split["train"] = val, rest
    return dict(by_split)


def _stratified_take(samples: list[Sample], fraction: float, rng: random.Random, split_name: str):
    per_class: dict[str, list[Sample]] = defaultdict(list)
    for s in samples:
        per_class[s.label].append(s)
    taken, rest = [], []
    for items in per_class.values():
        items = items[:]
        rng.shuffle(items)
        k = max(1, round(len(items) * fraction)) if len(items) > 1 else 0
        taken.extend(Sample(s.path, s.label, split_name) for s in items[:k])
        rest.extend(items[k:])
    return taken, rest


def summary(splits: dict[str, list[Sample]]) -> str:
    classes = sorted({s.label for v in splits.values() for s in v})
    header = f"{'split':<10}" + "".join(f"{c:>12}" for c in classes) + f"{'total':>10}"
    lines = [header, "-" * len(header)]
    for name in sorted(splits, key=lambda n: (n != "train", n != "val", n)):
        cnt = Counter(s.label for s in splits[name])
        lines.append(f"{name:<10}" + "".join(f"{cnt.get(c, 0):>12}" for c in classes) + f"{len(splits[name]):>10}")
    return "\n".join(lines)


# ---------------------------------------------------------------- torch parts
def build_transforms(img_size: int = 224, train: bool = True,
                     mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    from torchvision import transforms as T

    if train:
        # Cells have no canonical orientation and staining varies a lot between
        # labs/microscopes, so rotations and colour jitter are strong priors.
        return T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(180),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.04),
            T.RandomApply([T.GaussianBlur(3)], p=0.2),
            T.ToTensor(),
            T.Normalize(mean, std),
        ])
    return T.Compose([
        T.Resize(img_size),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


class WBCDataset:
    """Minimal ``torch.utils.data.Dataset`` over a list of :class:`Sample`."""

    def __init__(self, samples: list[Sample], classes: list[str], transform=None):
        self.samples = samples
        self.classes = classes
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        from PIL import Image

        s = self.samples[idx]
        with Image.open(s.path) as im:
            img = im.convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.class_to_idx[s.label]

    def targets(self) -> list[int]:
        return [self.class_to_idx[s.label] for s in self.samples]
