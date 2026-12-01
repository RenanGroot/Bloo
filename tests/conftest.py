import numpy as np
import pytest
from PIL import Image

from bloo.ml.classes import WBC_CLASSES

# Each fake class gets a distinct dominant colour so a tiny model can learn it.
_COLORS = {
    "Basophil": (90, 40, 140), "Eosinophil": (230, 140, 60), "Lymphocyte": (60, 60, 200),
    "Monocyte": (120, 170, 170), "Neutrophil": (220, 120, 200),
}


def _make_image(color, rng, size=48):
    arr = np.clip(np.array(color) + rng.normal(0, 12, (size, size, 3)), 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


@pytest.fixture(scope="session")
def fake_dataset(tmp_path_factory):
    """Layout mimicking the Kaggle dataset: Train/<Class>/ and Test-A/<class>/ (lower case)."""
    root = tmp_path_factory.mktemp("wbc")
    rng = np.random.default_rng(0)
    for split, n, case in (("Train", 12, str), ("Test-A", 4, str.lower)):
        for cls in WBC_CLASSES:
            d = root / split / case(cls)
            d.mkdir(parents=True)
            for i in range(n):
                _make_image(_COLORS[cls], rng).save(d / f"{cls}_{i}.jpg")
    (root / "README.txt").write_text("not an image")
    return root
