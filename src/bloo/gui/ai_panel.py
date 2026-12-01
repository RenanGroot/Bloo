"""AI-assisted counting: classify cell crops or a whole smear field, review, add to count."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt, QThread, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from bloo.gui.widgets import pil_to_pixmap
from bloo.ml.classes import PT_BR_NAMES

DISCARD = "— descartar —"
IMAGE_FILTER = "Imagens (*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp)"


class InferenceWorker(QThread):
    done = Signal(object)    # list[(PIL.Image, Prediction)], annotated image or None
    failed = Signal(str)

    def __init__(self, predictor, paths: list[str] | None = None, field_image: str | None = None):
        super().__init__()
        self.predictor, self.paths, self.field_image = predictor, paths, field_image

    def run(self) -> None:
        try:
            from PIL import Image

            if self.field_image:
                from bloo.ml import detect

                img = Image.open(self.field_image).convert("RGB")
                dets = detect.detect_cells(img)
                crops = [detect.crop(img, d) for d in dets]
                preds = self.predictor.predict_images(crops, sources=[f"célula {i + 1}" for i in range(len(dets))])
                labels = [f"{i + 1}: {p.label}" for i, p in enumerate(preds)]
                annotated = detect.annotate(img, dets, labels)
                self.done.emit((list(zip(crops, preds, strict=True)), annotated))
            else:
                crops = []
                for p in self.paths or []:
                    with Image.open(p) as im:
                        crops.append(im.convert("RGB"))
                preds = self.predictor.predict_images(crops, sources=[Path(p).name for p in self.paths])
                self.done.emit((list(zip(crops, preds, strict=True)), None))
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class AiPanel(QWidget):
    add_to_count = Signal(dict)  # {ml_label: n}
    status = Signal(str)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.predictor = None
        self.worker: InferenceWorker | None = None
        self.results: list = []
        self._reviewed: set[int] = set()
        self._pending_counts: dict[str, int] = {}

        self.model_label = QLabel("Nenhum modelo carregado.")
        load_btn = QPushButton("Carregar modelo…")
        load_btn.clicked.connect(self.choose_model)
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0, 1)
        self.threshold.setSingleStep(0.05)
        self.threshold.setValue(0.70)
        self.threshold.setToolTip("Predições abaixo desta confiança ficam marcadas para revisão")
        self.threshold.valueChanged.connect(self._refresh_status_column)
        self.tta = QCheckBox("TTA")
        self.tta.setToolTip("Média das predições com a imagem espelhada (mais lento, um pouco mais preciso)")
        self.tta.toggled.connect(lambda on: setattr(self.predictor, "tta", on) if self.predictor else None)

        top = QHBoxLayout()
        top.addWidget(self.model_label, 1)
        top.addWidget(QLabel("Confiança mínima:"))
        top.addWidget(self.threshold)
        top.addWidget(self.tta)
        top.addWidget(load_btn)

        self.cells_btn = QPushButton("Classificar imagens de células…")
        self.cells_btn.clicked.connect(self.choose_cells)
        self.folder_btn = QPushButton("Classificar pasta…")
        self.folder_btn.clicked.connect(self.choose_folder)
        self.field_btn = QPushButton("Analisar campo da lâmina… (experimental)")
        self.field_btn.clicked.connect(self.choose_field)
        actions = QHBoxLayout()
        for b in (self.cells_btn, self.folder_btn, self.field_btn):
            actions.addWidget(b)
        actions.addStretch(1)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Imagem", "Classe", "Confiança", "Situação"])
        self.table.setIconSize(QSize(64, 64))
        self.table.verticalHeader().setDefaultSectionSize(70)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.preview = QLabel("A imagem anotada do campo aparece aqui.")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumWidth(200)
        splitter = QSplitter()
        splitter.addWidget(self.table)
        splitter.addWidget(self.preview)
        splitter.setSizes([600, 400])

        self.summary = QLabel()
        self.add_btn = QPushButton("Adicionar à contagem")
        self.add_btn.setEnabled(False)
        self.add_btn.clicked.connect(self._emit_add)
        bottom = QHBoxLayout()
        bottom.addWidget(self.summary, 1)
        bottom.addWidget(self.add_btn)

        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addLayout(actions)
        lay.addWidget(splitter, 1)
        lay.addLayout(bottom)
        self._set_busy(False)

    # -------------------------------------------------------------- model
    def choose_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Modelo Bloo", "models", "Modelo PyTorch (*.pt *.pth)")
        if path:
            self.load_model(path)

    def load_model(self, path: str) -> bool:
        try:
            from bloo.ml.predict import Predictor

            self.predictor = Predictor(path, tta=self.tta.isChecked())
        except ImportError:
            QMessageBox.warning(self, "Bloo", "PyTorch não instalado. Use: pip install 'bloo[ml]'")
            return False
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Bloo", f"Não foi possível carregar o modelo:\n{exc}")
            return False
        meta = self.predictor.meta
        f1 = meta.get("metrics", {}).get("val", {}).get("macro_f1")
        info = f"{Path(path).name} · {meta['arch']} · {len(meta['classes'])} classes"
        if f1 is not None:
            info += f" · F1 val {f1:.3f}"
        self.model_label.setText(info)
        self.status.emit(f"Modelo carregado: {info}")
        self._set_busy(False)
        return True

    # ---------------------------------------------------------- inference
    def choose_cells(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Imagens de células", "", IMAGE_FILTER)
        if paths:
            self._start(InferenceWorker(self.predictor, paths=paths))

    def choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Pasta com imagens de células")
        if folder:
            from bloo.ml.dataset import IMAGE_EXTS

            paths = sorted(str(p) for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_EXTS)
            if not paths:
                QMessageBox.information(self, "Bloo", "Nenhuma imagem encontrada na pasta.")
                return
            self._start(InferenceWorker(self.predictor, paths=paths))

    def choose_field(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Campo da lâmina", "", IMAGE_FILTER)
        if path:
            self._start(InferenceWorker(self.predictor, field_image=path))

    def _start(self, worker: InferenceWorker) -> None:
        self.worker = worker
        worker.done.connect(self._on_done)
        worker.failed.connect(self._on_failed)
        worker.finished.connect(lambda: self._set_busy(False))
        self._set_busy(True)
        self.status.emit("Classificando…")
        worker.start()

    def _set_busy(self, busy: bool) -> None:
        ready = self.predictor is not None and not busy
        for b in (self.cells_btn, self.folder_btn, self.field_btn):
            b.setEnabled(ready)
        self.add_btn.setEnabled(not busy and bool(self.results))

    def _on_failed(self, msg: str) -> None:
        QMessageBox.critical(self, "Bloo", f"Erro na classificação:\n{msg}")

    def _on_done(self, payload) -> None:
        self.results, annotated = payload
        if annotated is not None:
            pix = pil_to_pixmap(annotated)
            self.preview.setPixmap(pix.scaled(self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                              Qt.TransformationMode.SmoothTransformation))
        else:
            self.preview.setText("—")
        self._fill_table()
        self.status.emit(f"{len(self.results)} célula(s) classificada(s).")

    # ------------------------------------------------------------- review
    def _fill_table(self) -> None:
        classes = self.predictor.classes
        self.table.setRowCount(0)
        for row, (img, pred) in enumerate(self.results):
            self.table.insertRow(row)
            thumb = img.copy()
            thumb.thumbnail((96, 96))
            item = QTableWidgetItem(QIcon(pil_to_pixmap(thumb)), pred.source)
            item.setToolTip("\n".join(f"{PT_BR_NAMES.get(c, c)}: {v:.1%}" for c, v in
                                      sorted(pred.probabilities.items(), key=lambda kv: -kv[1])))
            self.table.setItem(row, 0, item)
            combo = QComboBox()
            for c in classes:
                combo.addItem(PT_BR_NAMES.get(c, c), c)
            combo.addItem(DISCARD, None)
            combo.setCurrentIndex(classes.index(pred.label))
            combo.currentIndexChanged.connect(lambda _i, r=row: self._mark_reviewed(r))
            self.table.setCellWidget(row, 1, combo)
            self.table.setItem(row, 2, QTableWidgetItem(f"{pred.confidence:.1%}"))
            self.table.setItem(row, 3, QTableWidgetItem(""))
        self._reviewed = set()
        self._refresh_status_column()

    def _mark_reviewed(self, row: int) -> None:
        self._reviewed.add(row)
        self._refresh_status_column()

    def _row_label(self, row: int) -> str | None:
        """Class to count for ``row`` or None (discarded / needs review)."""
        combo: QComboBox = self.table.cellWidget(row, 1)
        label = combo.currentData()
        if label is None:
            return None
        _, pred = self.results[row]
        if row in self._reviewed or not pred.is_uncertain(self.threshold.value()):
            return label
        return None

    def _refresh_status_column(self, *_):
        if not self.results:
            self.summary.setText("")
            return
        counts: dict[str, int] = {}
        pending = 0
        for row, (_img, _pred) in enumerate(self.results):
            label = self._row_label(row)
            combo: QComboBox = self.table.cellWidget(row, 1)
            if combo.currentData() is None:
                text = "descartada"
            elif label is None:
                text, pending = "⚠ revisar", pending + 1
            elif row in self._reviewed:
                text = "✓ revisada"
            else:
                text = "✓"
            self.table.item(row, 3).setText(text)
            if label:
                counts[label] = counts.get(label, 0) + 1
        parts = ", ".join(f"{PT_BR_NAMES.get(k, k)}: {v}" for k, v in sorted(counts.items()))
        msg = f"Prontas para contar: {sum(counts.values())} ({parts or '—'})"
        if pending:
            msg += f"  ·  {pending} com baixa confiança — confirme a classe para incluí-las"
        self.summary.setText(msg)
        self._pending_counts = counts
        self.add_btn.setEnabled(bool(counts))

    def _emit_add(self) -> None:
        counts = self._pending_counts
        if counts:
            self.add_to_count.emit(dict(counts))
            self.results = []
            self.table.setRowCount(0)
            self.summary.setText("Adicionado à contagem.")
            self.add_btn.setEnabled(False)
