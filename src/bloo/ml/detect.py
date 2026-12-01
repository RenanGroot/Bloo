"""Experimental: locate white blood cells in a whole smear field image.

The classifier is trained on single-cell crops, so to count a whole microscope
field we first need candidate crops. In Romanowsky-type stains (Wright, Giemsa,
May-Grünwald-Giemsa, Leishman) leukocyte nuclei are the most purple/violet
structures in the field: red and blue channels high, green low. Red cells are
pink (lower purple score) and platelets are tiny, so a colour score + Otsu
threshold + morphology + area filter gives reasonable candidates without
needing a labelled detection dataset.

This is a heuristic. Tune ``min_area_frac``/``max_area_frac`` for your
magnification, and always review the result visually.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass
class Detection:
    x: int
    y: int
    w: int
    h: int
    area: int

    @property
    def box(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.x + self.w, self.y + self.h


def purple_score(rgb: np.ndarray) -> np.ndarray:
    """Higher for dark violet nuclei, low for pink RBCs and pale background.

    ``(B - G)`` captures the blue/violet hue of chromatin and ``255 - mean``
    its darkness; RBCs are pink (B ≈ G) and lighter, so they score low.
    """
    f = rgb.astype(np.float32)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    return np.clip((b - g) + 0.5 * (255.0 - (r + g + b) / 3.0), 0, 255)


def detect_cells(image: Image.Image, min_area_frac: float = 0.0015, max_area_frac: float = 0.25,
                 padding: float = 0.6, close_frac: float = 0.02, min_score: float = 90) -> list[Detection]:
    """Return square boxes (with ``padding`` around the nucleus) for WBC candidates."""
    import cv2

    rgb = np.asarray(image.convert("RGB"))
    h, w = rgb.shape[:2]
    area = h * w
    score = purple_score(rgb)
    score = cv2.GaussianBlur(score, (0, 0), sigmaX=max(1.0, min(h, w) / 300))
    score8 = score.astype(np.uint8)
    otsu, _ = cv2.threshold(score8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Otsu adapts to the stain intensity; the absolute floor stops it from
    # picking RBCs/background in fields without any leukocyte.
    _, mask = cv2.threshold(score8, max(otsu, min_score), 255, cv2.THRESH_BINARY)

    k = max(3, int(round(np.sqrt(area) * close_frac)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # merge lobes of segmented nuclei

    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out: list[Detection] = []
    for i in range(1, n):
        x, y, bw, bh, a = (int(v) for v in stats[i])
        if not (min_area_frac * area <= a <= max_area_frac * area):
            continue
        side = int(max(bw, bh) * (1 + padding))
        cx, cy = x + bw // 2, y + bh // 2
        x0, y0 = max(0, cx - side // 2), max(0, cy - side // 2)
        x1, y1 = min(w, x0 + side), min(h, y0 + side)
        out.append(Detection(x0, y0, x1 - x0, y1 - y0, a))
    return sorted(out, key=lambda d: (d.y, d.x))


def crop(image: Image.Image, det: Detection) -> Image.Image:
    return image.crop(det.box)


def annotate(image: Image.Image, detections: list[Detection], labels: list[str] | None = None,
             colors: dict[str, str] | None = None) -> Image.Image:
    from PIL import ImageDraw

    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    lw = max(2, min(img.size) // 250)
    for i, d in enumerate(detections):
        label = labels[i] if labels else ""
        color = (colors or {}).get(label, "#00e5ff")
        draw.rectangle(d.box, outline=color, width=lw)
        if label:
            draw.text((d.x + lw + 2, d.y + lw + 2), label, fill=color)
    return img
