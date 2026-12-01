"""Classification metrics and evaluation reports."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def compute_metrics(y_true: list[int], y_pred: list[int], classes: list[str]) -> dict:
    k = len(classes)
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(y_true, y_pred, strict=True):
        cm[t, p] += 1
    per_class = {}
    f1s = []
    for i, c in enumerate(classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        support = int(cm[i, :].sum())
        per_class[c] = {"precision": float(prec), "recall": float(rec), "f1": float(f1), "support": support}
        if support:
            f1s.append(f1)
    n = int(cm.sum())
    return {
        "accuracy": float(np.trace(cm) / n) if n else 0.0,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "n": n,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "classes": list(classes),
    }


def format_report(m: dict) -> str:
    lines = [f"{'classe':<12}{'precisão':>10}{'recall':>10}{'f1':>10}{'n':>8}", "-" * 50]
    for c, v in m["per_class"].items():
        lines.append(f"{c:<12}{v['precision']:>10.3f}{v['recall']:>10.3f}{v['f1']:>10.3f}{v['support']:>8}")
    lines += ["-" * 50, f"acurácia {m['accuracy']:.4f}   F1 macro {m['macro_f1']:.4f}   n={m['n']}"]
    return "\n".join(lines)


def plot_confusion_matrix(m: dict, path: str | Path, title: str = "Matriz de confusão") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.array(m["confusion_matrix"], dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    classes = m["classes"]
    fig, ax = plt.subplots(figsize=(6, 5), dpi=120)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predito")
    ax.set_ylabel("Verdadeiro")
    ax.set_title(title)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{int(cm[i, j])}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def evaluate(model_path: str, data: str, splits: list[str] | None = None, out_dir: str | None = None,
             batch_size: int = 64, device: str = "auto", tta: bool = False, log=print) -> dict[str, dict]:
    """Evaluate a checkpoint on one or more dataset splits (default: every test split)."""
    from bloo.ml import dataset as ds
    from bloo.ml.predict import Predictor

    predictor = Predictor(model_path, device=device, tta=tta)
    all_splits = ds.make_splits(ds.discover(data))
    names = splits or sorted(k for k in all_splits if k.startswith("test")) or ["val"]
    results = {}
    out = Path(out_dir) if out_dir else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    for name in names:
        if name not in all_splits:
            log(f"Split {name!r} não existe. Disponíveis: {', '.join(sorted(all_splits))}")
            continue
        samples = [s for s in all_splits[name] if s.label in predictor.classes]
        preds = predictor.predict_paths([s.path for s in samples], batch_size=batch_size)
        y_true = [predictor.classes.index(s.label) for s in samples]
        y_pred = [predictor.classes.index(p.label) for p in preds]
        m = compute_metrics(y_true, y_pred, predictor.classes)
        results[name] = m
        log(f"\n== {name} ==\n{format_report(m)}")
        if out:
            (out / f"metrics_{name}.json").write_text(json.dumps(m, indent=2))
            plot_confusion_matrix(m, out / f"confusion_{name}.png", f"Matriz de confusão — {name}")
    return results
