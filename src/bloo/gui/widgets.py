"""Reusable widgets: element card, distribution bar and image helpers."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPixmap
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from bloo.core.session import ElementStats
from bloo.core.template import CellType


def pil_to_pixmap(img) -> QPixmap:
    img = img.convert("RGB")
    data = img.tobytes("raw", "RGB")
    qimg = QImage(data, img.width, img.height, img.width * 3, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def readable_text_color(hex_color: str) -> str:
    c = QColor(hex_color)
    luminance = 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()
    return "#111111" if luminance > 150 else "#ffffff"


class ElementCard(QFrame):
    """One cell type: name, shortcut, count, percentage. Left click +1, right click −1."""

    clicked = Signal(str, int)  # element name, delta

    def __init__(self, element: CellType, parent: QWidget | None = None):
        super().__init__(parent)
        self.element = element
        self.setObjectName("ElementCard")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumSize(150, 130)
        tip = element.description or element.name
        if element.ref_min is not None or element.ref_max is not None:
            tip += f"\nReferência: {element.ref_min if element.ref_min is not None else '–'}"
            tip += f"–{element.ref_max if element.ref_max is not None else '–'} %"
        tip += "\nClique: +1 · Clique direito: −1"
        self.setToolTip(tip)

        self.key_label = QLabel(element.shortcut.upper() or "·")
        self.key_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.key_label.setFixedSize(28, 28)
        self.key_label.setStyleSheet(
            f"background:{element.color}; color:{readable_text_color(element.color)};"
            "border-radius:6px; font-weight:bold; font-size:14px;"
        )
        self.name_label = QLabel(element.name + ("" if element.counts_in_total else " *"))
        self.name_label.setWordWrap(True)
        self.name_label.setStyleSheet("font-weight:600;")
        top = QHBoxLayout()
        top.addWidget(self.key_label)
        top.addWidget(self.name_label, 1)

        self.count_label = QLabel("0")
        self.count_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        f = QFont()
        f.setPointSize(30)
        f.setBold(True)
        self.count_label.setFont(f)

        self.pct_label = QLabel("0.0 %")
        self.pct_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.detail_label = QLabel("")
        self.detail_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.detail_label.setStyleSheet("color: palette(mid); font-size: 11px;")

        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(self.count_label, 1)
        lay.addWidget(self.pct_label)
        lay.addWidget(self.detail_label)
        self._set_border(False)

    def _set_border(self, highlight: bool) -> None:
        width = 3 if highlight else 1
        color = self.element.color if highlight else "palette(mid)"
        self.setStyleSheet(
            f"#ElementCard {{ border:{width}px solid {color}; border-left:6px solid {self.element.color};"
            "border-radius:8px; }"
        )

    def flash(self) -> None:
        from PySide6.QtCore import QTimer

        self._set_border(True)
        QTimer.singleShot(150, lambda: self._set_border(False))

    def update_stats(self, st: ElementStats, unit: str = "") -> None:
        self.count_label.setText(str(st.count))
        flag = {"H": "  ▲", "L": "  ▼"}.get(st.flag, "")
        self.pct_label.setText(f"{st.percent:.1f} %{flag}")
        color = {"H": "#d32f2f", "L": "#1976d2"}.get(st.flag, "")
        self.pct_label.setStyleSheet(f"color:{color}; font-weight:600;" if color else "")
        abs_txt = f"{st.absolute:.2f} {unit}".strip()
        self.detail_label.setText(f"IC95% {st.ci_low:.0f}–{st.ci_high:.0f} %  ·  {abs_txt}")

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.element.name, +1)
        elif event.button() == Qt.MouseButton.RightButton:
            self.clicked.emit(self.element.name, -1)


class DistributionBar(QWidget):
    """Horizontal stacked bar showing the current differential."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMinimumHeight(28)
        self._parts: list[tuple[str, str, int]] = []

    def set_parts(self, parts: list[tuple[str, str, int]]) -> None:
        self._parts = parts
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.setPen(QColor(128, 128, 128, 120))
        p.setBrush(QColor(128, 128, 128, 30))
        p.drawRoundedRect(rect, 6, 6)
        total = sum(n for _, _, n in self._parts)
        if not total:
            return
        x = rect.left()
        p.setPen(Qt.PenStyle.NoPen)
        for _name, color, n in self._parts:
            if not n:
                continue
            w = rect.width() * n / total
            seg = QRectF(x, rect.top(), w, rect.height())
            p.setBrush(QColor(color))
            p.drawRect(seg)
            if w > 40:
                p.setPen(QColor(readable_text_color(color)))
                p.drawText(seg, Qt.AlignmentFlag.AlignCenter, f"{100 * n / total:.0f}%")
                p.setPen(Qt.PenStyle.NoPen)
            x += w
