import pytest

from bloo.ml.classes import match_class

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")


@pytest.mark.parametrize("name,expected", [
    ("neutrophil", "Neutrophil"), ("Basophils", "Basophil"), ("Polynucléaire éosinophile", "Eosinophil"),
    ("Monócito", "Monocyte"), ("LINFÓCITOS", "Lymphocyte"), ("Linfócito atípico", None), ("Bastonete", None),
    ("Blasto", None), ("Train", None),
])
def test_match_class(name, expected):
    assert match_class(name) == expected


def test_discover_and_splits(fake_dataset):
    from bloo.ml import dataset as ds

    samples = ds.discover(fake_dataset)
    assert len(samples) == 5 * 16
    splits = ds.make_splits(samples, val_fraction=0.25)
    assert set(splits) == {"train", "val", "test-a"}
    assert len(splits["test-a"]) == 20
    assert len(splits["val"]) == 15 and len(splits["train"]) == 45
    assert {s.split for s in splits["val"]} == {"val"}
    assert "Basophil" in ds.summary(splits)


def test_train_evaluate_predict_end_to_end(fake_dataset, tmp_path):
    from bloo.ml.metrics import evaluate
    from bloo.ml.predict import Predictor, differential
    from bloo.ml.train import TrainConfig, train

    ckpt = tmp_path / "m.pt"
    res = train(TrainConfig(data=str(fake_dataset), out=str(ckpt), arch="resnet18", pretrained=False,
                            img_size=48, epochs=3, batch_size=8, lr=3e-3, workers=0, device="cpu",
                            patience=0), log=lambda *_: None)
    assert ckpt.exists() and res["best_epoch"] >= 1

    results = evaluate(str(ckpt), str(fake_dataset), out_dir=str(tmp_path / "rep"), device="cpu",
                       log=lambda *_: None)
    assert results["test-a"]["n"] == 20
    assert (tmp_path / "rep" / "confusion_test-a.png").exists()

    pred = Predictor(ckpt, device="cpu", tta=True)
    imgs = sorted((fake_dataset / "Test-A").rglob("*.jpg"))[:6]
    preds = pred.predict_paths(imgs)
    assert len(preds) == 6
    assert all(abs(sum(p.probabilities.values()) - 1) < 1e-4 for p in preds)
    assert sum(differential(preds).values()) == 6


def test_detect_finds_purple_blobs():
    import numpy as np
    from PIL import Image, ImageDraw

    from bloo.ml.detect import annotate, detect_cells

    img = Image.new("RGB", (400, 300), (235, 200, 200))  # pinkish background
    d = ImageDraw.Draw(img)
    for x, y in ((60, 60), (250, 80), (150, 200)):
        d.ellipse((x, y, x + 40, y + 40), fill=(110, 40, 150))  # violet nuclei
    for x in range(0, 400, 30):  # pale RBC-like discs
        d.ellipse((x, 260, x + 20, 280), fill=(220, 130, 140))
    dets = detect_cells(img)
    assert len(dets) == 3
    out = annotate(img, dets, ["a", "b", "c"])
    assert out.size == img.size
    assert detect_cells(Image.new("RGB", (100, 100), (240, 240, 240))) == []
    assert np.asarray(out).shape == (300, 400, 3)
