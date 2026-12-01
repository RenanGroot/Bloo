"""Fine-tune a CNN on single-cell WBC images."""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from bloo.ml import dataset as ds
from bloo.ml.classes import WBC_CLASSES
from bloo.ml.metrics import compute_metrics
from bloo.ml.model import build_model, head_parameters, pick_device, save_checkpoint


@dataclass
class TrainConfig:
    data: str
    out: str = "models/bloo_wbc.pt"
    arch: str = "efficientnet_b0"
    img_size: int = 224
    epochs: int = 15
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    warmup_epochs: int = 1        # epochs training only the head
    patience: int = 5             # early stopping on val macro-F1
    balanced_sampling: bool = True
    pretrained: bool = True
    val_fraction: float = 0.15
    workers: int = 4
    device: str = "auto"
    seed: int = 42
    limit_per_class: int = 0      # >0: use only N images per class (quick experiments)


def _limit(samples, n, seed):
    if n <= 0:
        return samples
    rng = np.random.default_rng(seed)
    out = []
    for c in sorted({s.label for s in samples}):
        items = [s for s in samples if s.label == c]
        idx = rng.permutation(len(items))[:n]
        out.extend(items[i] for i in idx)
    return out


def run_epoch(model, loader, device, criterion, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total_loss, y_true, y_pred = 0.0, [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=scaler is not None):
                logits = model(x)
                loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            total_loss += loss.item() * x.size(0)
            y_true.extend(y.tolist())
            y_pred.extend(logits.argmax(1).tolist())
    n = max(1, len(y_true))
    return total_loss / n, y_true, y_pred


def train(cfg: TrainConfig, log=print) -> dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = pick_device(cfg.device)

    splits = ds.make_splits(ds.discover(cfg.data), val_fraction=cfg.val_fraction, seed=cfg.seed)
    splits["train"] = _limit(splits["train"], cfg.limit_per_class, cfg.seed)
    splits["val"] = _limit(splits["val"], cfg.limit_per_class, cfg.seed)
    log(ds.summary(splits))

    present = {s.label for s in splits["train"]}
    classes = [c for c in WBC_CLASSES if c in present]
    train_set = ds.WBCDataset(splits["train"], classes, ds.build_transforms(cfg.img_size, True))
    val_set = ds.WBCDataset([s for s in splits["val"] if s.label in present], classes,
                            ds.build_transforms(cfg.img_size, False))

    sampler = None
    if cfg.balanced_sampling:
        # Basophils/eosinophils are rare: oversample so every class is seen equally.
        targets = train_set.targets()
        freq = Counter(targets)
        weights = [1.0 / freq[t] for t in targets]
        sampler = WeightedRandomSampler(weights, num_samples=len(targets), replacement=True)

    pin = device.type == "cuda"
    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, sampler=sampler, shuffle=sampler is None,
                              num_workers=cfg.workers, pin_memory=pin, drop_last=len(train_set) > cfg.batch_size)
    val_loader = DataLoader(val_set, batch_size=cfg.batch_size * 2, shuffle=False,
                            num_workers=cfg.workers, pin_memory=pin)

    model = build_model(cfg.arch, len(classes), pretrained=cfg.pretrained).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    out = Path(cfg.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []
    best_f1, best_epoch, bad_epochs = -1.0, 0, 0

    # ---- stage 1: warm up the new head with the backbone frozen
    if cfg.warmup_epochs > 0 and cfg.pretrained:
        for p in model.parameters():
            p.requires_grad = False
        for p in head_parameters(model, cfg.arch):
            p.requires_grad = True
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr * 3)
        for e in range(cfg.warmup_epochs):
            t0 = time.time()
            tl, _, _ = run_epoch(model, train_loader, device, criterion, opt, scaler)
            vl, yt, yp = run_epoch(model, val_loader, device, criterion)
            m = compute_metrics(yt, yp, classes)
            log(f"[warm-up {e + 1}/{cfg.warmup_epochs}] loss {tl:.4f} | val loss {vl:.4f} "
                f"acc {m['accuracy']:.4f} f1 {m['macro_f1']:.4f} ({time.time() - t0:.0f}s)")
        for p in model.parameters():
            p.requires_grad = True

    # ---- stage 2: fine-tune everything
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs))
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        tl, yt_tr, yp_tr = run_epoch(model, train_loader, device, criterion, opt, scaler)
        vl, yt, yp = run_epoch(model, val_loader, device, criterion)
        sched.step()
        m = compute_metrics(yt, yp, classes)
        train_acc = float(np.mean(np.array(yt_tr) == np.array(yp_tr))) if yt_tr else 0.0
        history.append({"epoch": epoch, "train_loss": tl, "train_acc": train_acc, "val_loss": vl,
                        "val_acc": m["accuracy"], "val_macro_f1": m["macro_f1"]})
        improved = m["macro_f1"] > best_f1
        log(f"[{epoch:>2}/{cfg.epochs}] loss {tl:.4f} acc {train_acc:.4f} | val loss {vl:.4f} "
            f"acc {m['accuracy']:.4f} f1 {m['macro_f1']:.4f} ({time.time() - t0:.0f}s)"
            + ("  * melhor" if improved else ""))
        if improved:
            best_f1, best_epoch, bad_epochs = m["macro_f1"], epoch, 0
            save_checkpoint(out, model, cfg.arch, classes, cfg.img_size,
                            metrics={"val": m, "epoch": epoch}, extra={"config": asdict(cfg)})
        else:
            bad_epochs += 1
            if cfg.patience and bad_epochs >= cfg.patience:
                log(f"Early stopping: sem melhora há {cfg.patience} épocas.")
                break

    out.with_suffix(".history.json").write_text(json.dumps(history, indent=2))
    log(f"Melhor modelo: época {best_epoch}, F1 macro (val) = {best_f1:.4f} -> {out}")
    return {"best_epoch": best_epoch, "best_val_macro_f1": best_f1, "checkpoint": str(out), "history": history}
