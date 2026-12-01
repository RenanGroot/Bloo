"""Command line interface: ``bloo <command>``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from bloo import __version__


def cmd_gui(args) -> int:
    try:
        from bloo.gui.app import run
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        print(f"Interface gráfica indisponível ({exc}). Instale com: pip install 'bloo[gui]'", file=sys.stderr)
        return 1
    return run(template=args.template, model=args.model)


def cmd_dataset_info(args) -> int:
    from bloo.ml import dataset as ds

    splits = ds.make_splits(ds.discover(args.data), val_fraction=args.val_fraction)
    print(ds.summary(splits))
    return 0


def cmd_train(args) -> int:
    from bloo.ml.train import TrainConfig, train

    cfg = TrainConfig(
        data=args.data, out=args.out, arch=args.arch, img_size=args.img_size, epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr, warmup_epochs=args.warmup_epochs, patience=args.patience,
        balanced_sampling=not args.no_balance, pretrained=not args.no_pretrained, workers=args.workers,
        device=args.device, seed=args.seed, limit_per_class=args.limit_per_class,
    )
    train(cfg)
    return 0


def cmd_evaluate(args) -> int:
    from bloo.ml.metrics import evaluate

    evaluate(args.model, args.data, splits=args.split, out_dir=args.out, batch_size=args.batch_size,
             device=args.device, tta=args.tta)
    return 0


def _collect_images(inputs: list[str]) -> list[Path]:
    from bloo.ml.dataset import IMAGE_EXTS

    paths: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            paths.extend(sorted(q for q in p.rglob("*") if q.suffix.lower() in IMAGE_EXTS))
        elif p.is_file():
            paths.append(p)
        else:
            print(f"Ignorado (não encontrado): {item}", file=sys.stderr)
    return paths


def _print_differential(counts: dict[str, int], uncertain: int = 0) -> None:
    from bloo.ml.classes import PT_BR_NAMES

    total = sum(counts.values())
    print(f"\n{'Classe':<14}{'N':>6}{'%':>8}")
    for c, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"{PT_BR_NAMES.get(c, c):<14}{n:>6}{100 * n / total if total else 0:>8.1f}")
    print(f"{'Total':<14}{total:>6}")
    if uncertain:
        print(f"\n{uncertain} célula(s) abaixo do limiar de confiança ficaram fora da contagem — revise-as.")


def cmd_predict(args) -> int:
    from bloo.ml.predict import Predictor, differential

    paths = _collect_images(args.images)
    if not paths:
        print("Nenhuma imagem encontrada.", file=sys.stderr)
        return 1
    predictor = Predictor(args.model, device=args.device, tta=args.tta)
    preds = predictor.predict_paths(paths, batch_size=args.batch_size)
    rows = []
    for p in preds:
        flag = "  ?" if p.is_uncertain(args.threshold) else ""
        print(f"{p.source}\t{p.label}\t{p.confidence:.3f}{flag}")
        rows.append({"image": p.source, "label": p.label, "confidence": round(p.confidence, 4),
                     **{f"p_{k}": round(v, 4) for k, v in p.probabilities.items()}})
    counts = differential(preds, args.threshold)
    _print_differential(counts, sum(p.is_uncertain(args.threshold) for p in preds))
    if args.csv:
        import csv

        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nCSV salvo em {args.csv}")
    return 0


def cmd_detect(args) -> int:
    from PIL import Image

    from bloo.ml import detect
    from bloo.ml.predict import Predictor, differential

    image = Image.open(args.image).convert("RGB")
    dets = detect.detect_cells(image, min_area_frac=args.min_area, max_area_frac=args.max_area)
    print(f"{len(dets)} leucócito(s) candidato(s) encontrado(s).")
    labels = None
    if args.model and dets:
        predictor = Predictor(args.model, device=args.device, tta=args.tta)
        preds = predictor.predict_images([detect.crop(image, d) for d in dets])
        labels = [f"{p.label} {p.confidence:.0%}" for p in preds]
        _print_differential(differential(preds, args.threshold),
                            sum(p.is_uncertain(args.threshold) for p in preds))
    if args.out:
        detect.annotate(image, dets, labels).save(args.out)
        print(f"Imagem anotada salva em {args.out}")
    if args.crops:
        out = Path(args.crops)
        out.mkdir(parents=True, exist_ok=True)
        for i, d in enumerate(dets):
            detect.crop(image, d).save(out / f"{Path(args.image).stem}_cell{i:03d}.png")
        print(f"{len(dets)} recorte(s) salvos em {out}")
    return 0


def cmd_report(args) -> int:
    from bloo.core.export import export, to_text
    from bloo.core.session import CountingSession

    session = CountingSession.load(args.session)
    if args.out:
        print(f"Exportado: {export(session, args.out)}")
    else:
        print(to_text(session))
    return 0


def cmd_templates(args) -> int:
    from bloo.core.template import Template, list_builtin_templates

    for p in list_builtin_templates():
        t = Template.load(p)
        keys = " ".join(f"{e.shortcut}={e.name}" for e in t.elements)
        print(f"{p.name}\n  {t.title} (máx. {t.max_count})\n  {keys}\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bloo", description="Bloo — contador de leucócitos manual e assistido por IA")
    p.add_argument("--version", action="version", version=f"bloo {__version__}")
    sub = p.add_subparsers(dest="command")

    g = sub.add_parser("gui", help="abre a interface gráfica (padrão)")
    g.add_argument("--template", help="template JSON de contagem")
    g.add_argument("--model", help="modelo .pt para classificação automática")
    g.set_defaults(func=cmd_gui)

    d = sub.add_parser("dataset-info", help="mostra a distribuição de classes do dataset")
    d.add_argument("--data", required=True)
    d.add_argument("--val-fraction", type=float, default=0.15)
    d.set_defaults(func=cmd_dataset_info)

    t = sub.add_parser("train", help="treina o classificador de leucócitos")
    t.add_argument("--data", required=True, help="pasta do dataset (ex.: data/wbc)")
    t.add_argument("--out", default="models/bloo_wbc.pt")
    t.add_argument("--arch", default="efficientnet_b0",
                   choices=["efficientnet_b0", "resnet18", "resnet50", "mobilenet_v3_large", "convnext_tiny"])
    t.add_argument("--img-size", type=int, default=224)
    t.add_argument("--epochs", type=int, default=15)
    t.add_argument("--batch-size", type=int, default=32)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--warmup-epochs", type=int, default=1)
    t.add_argument("--patience", type=int, default=5)
    t.add_argument("--no-balance", action="store_true", help="desliga a amostragem balanceada por classe")
    t.add_argument("--no-pretrained", action="store_true", help="não usa pesos ImageNet")
    t.add_argument("--limit-per-class", type=int, default=0, help="usa só N imagens por classe (teste rápido)")
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--device", default="auto")
    t.add_argument("--seed", type=int, default=42)
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("evaluate", help="avalia um modelo nos splits de teste")
    e.add_argument("--model", required=True)
    e.add_argument("--data", required=True)
    e.add_argument("--split", action="append", help="split a avaliar (repetível); padrão: todos os test*")
    e.add_argument("--out", default="reports", help="pasta para métricas e matrizes de confusão")
    e.add_argument("--batch-size", type=int, default=64)
    e.add_argument("--tta", action="store_true", help="test-time augmentation (flips)")
    e.add_argument("--device", default="auto")
    e.set_defaults(func=cmd_evaluate)

    pr = sub.add_parser("predict", help="classifica imagens de células isoladas e calcula o diferencial")
    pr.add_argument("images", nargs="+", help="arquivos ou pastas")
    pr.add_argument("--model", required=True)
    pr.add_argument("--threshold", type=float, default=0.7, help="confiança mínima para entrar na contagem")
    pr.add_argument("--csv", help="salva as predições em CSV")
    pr.add_argument("--batch-size", type=int, default=32)
    pr.add_argument("--tta", action="store_true")
    pr.add_argument("--device", default="auto")
    pr.set_defaults(func=cmd_predict)

    de = sub.add_parser("detect", help="(experimental) localiza e classifica leucócitos em um campo da lâmina")
    de.add_argument("image")
    de.add_argument("--model", help="se informado, classifica cada célula detectada")
    de.add_argument("--out", help="salva a imagem anotada")
    de.add_argument("--crops", help="pasta para salvar os recortes de cada célula")
    de.add_argument("--min-area", type=float, default=0.0015, help="área mínima do núcleo (fração da imagem)")
    de.add_argument("--max-area", type=float, default=0.25, help="área máxima do núcleo (fração da imagem)")
    de.add_argument("--threshold", type=float, default=0.7)
    de.add_argument("--tta", action="store_true")
    de.add_argument("--device", default="auto")
    de.set_defaults(func=cmd_detect)

    r = sub.add_parser("report", help="gera relatório a partir de uma sessão salva (.bloo.json)")
    r.add_argument("session")
    r.add_argument("--out", help="arquivo .csv, .json ou .txt (padrão: imprime na tela)")
    r.set_defaults(func=cmd_report)

    tp = sub.add_parser("templates", help="lista os templates incluídos")
    tp.set_defaults(func=cmd_templates)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        args = parser.parse_args(["gui", *(argv or [])])
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
