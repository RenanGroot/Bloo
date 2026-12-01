"""Manual counting view (the heart of the original cellcounter, improved)."""

from __future__ import annotations

from datetime import datetime

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from bloo.core.session import SOURCE_MANUAL, CountingSession
from bloo.gui.sound import Sounds
from bloo.gui.widgets import DistributionBar, ElementCard


def key_to_char(event) -> str:
    key = event.key()
    if Qt.Key.Key_A <= key <= Qt.Key.Key_Z or Qt.Key.Key_0 <= key <= Qt.Key.Key_9:
        return chr(key).lower()
    return (event.text() or "").lower()


class CounterView(QWidget):
    changed = Signal()            # any count change
    completed = Signal()          # max_count reached
    counting_toggled = Signal(bool)

    def __init__(self, session: CountingSession, sounds: Sounds, parent: QWidget | None = None):
        super().__init__(parent)
        self.sounds = sounds
        self.counting = False
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.sample_edit = QLineEdit()
        self.sample_edit.setPlaceholderText("Identificação da amostra")
        self.conc_spin = QDoubleSpinBox()
        self.conc_spin.setDecimals(2)
        self.conc_spin.setRange(0, 1e9)
        self.conc_spin.setToolTip("Contagem total (ex.: leucócitos totais) para calcular valores absolutos")
        self.start_btn = QPushButton()
        self.start_btn.setCheckable(True)
        self.start_btn.setMinimumWidth(170)
        self.start_btn.toggled.connect(self.set_counting)

        header = QHBoxLayout()
        header.addWidget(QLabel("Amostra:"))
        header.addWidget(self.sample_edit, 2)
        self.conc_label = QLabel()
        header.addWidget(self.conc_label)
        header.addWidget(self.conc_spin, 1)
        header.addWidget(self.start_btn)

        self.title_label = QLabel()
        self.title_label.setStyleSheet("font-size:18px; font-weight:700;")
        self.progress = QProgressBar()
        self.progress.setTextVisible(True)
        self.dist_bar = DistributionBar()
        self.hint = QLabel()
        self.hint.setStyleSheet("color: palette(mid);")
        self.hint.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.grid = QGridLayout()
        self.grid.setSpacing(10)

        lay = QVBoxLayout(self)
        lay.addLayout(header)
        lay.addWidget(self.title_label)
        lay.addWidget(self.progress)
        lay.addLayout(self.grid, 1)
        lay.addWidget(self.dist_bar)
        lay.addWidget(self.hint)

        self.cards: dict[str, ElementCard] = {}
        self.set_session(session)
        self.sample_edit.textChanged.connect(self._meta_changed)
        self.conc_spin.valueChanged.connect(self._meta_changed)

    # ------------------------------------------------------------ session
    def set_session(self, session: CountingSession) -> None:
        self.session = session
        self.set_counting(False)
        tpl = session.template
        while self.grid.count():
            item = self.grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.cards.clear()
        cols = 5 if len(tpl.elements) <= 5 else 4 if len(tpl.elements) <= 8 else 6
        for i, el in enumerate(tpl.elements):
            card = ElementCard(el)
            card.clicked.connect(self._card_clicked)
            self.grid.addWidget(card, i // cols, i % cols)
            self.cards[el.name] = card

        self.title_label.setText(tpl.title)
        self.conc_label.setText(f"Total ({tpl.unit}):" if tpl.unit else "Concentração:")
        for w in (self.sample_edit, self.conc_spin):
            w.blockSignals(True)
        self.sample_edit.setText(session.sample_id)
        self.conc_spin.setValue(session.concentration)
        for w in (self.sample_edit, self.conc_spin):
            w.blockSignals(False)
        self.progress.setMaximum(max(1, tpl.max_count))
        self.refresh()

    def _meta_changed(self, *_):
        self.session.sample_id = self.sample_edit.text().strip()
        self.session.concentration = self.conc_spin.value()
        self.refresh()
        self.changed.emit()

    # ----------------------------------------------------------- counting
    def set_counting(self, on: bool) -> None:
        if on and self.session.is_complete:
            on = False
        self.counting = on
        self.start_btn.blockSignals(True)
        self.start_btn.setChecked(on)
        self.start_btn.blockSignals(False)
        self.start_btn.setText("■  Parar (Enter)" if on else "▶  Iniciar contagem (Enter)")
        # Like the original app, editing is locked while counting so keystrokes only count cells.
        self.sample_edit.setEnabled(not on)
        self.conc_spin.setEnabled(not on)
        if on:
            self.setFocus()
            self.session.finished_at = None
        keys = "  ".join(f"[{e.shortcut.upper()}] {e.name}" for e in self.session.template.elements if e.shortcut)
        self.hint.setText(
            f"Contando — {keys}   ·   Shift+tecla: −1   ·   Ctrl+Z: desfazer" if on
             else "Pressione Enter ou clique em Iniciar para contar com o teclado. Cliques nos cartões também contam."
        )
        self.counting_toggled.emit(on)

    def apply(self, name: str, delta: int, source: str = SOURCE_MANUAL) -> bool:
        ok = self.session.increment(name, delta, source) if delta > 0 else self.session.decrement(name, -delta, source)
        if ok:
            self.cards[name].flash()
            self.sounds.play("click" if delta > 0 else "undo")
            self._after_change()
        return ok

    def undo(self) -> None:
        ev = self.session.undo()
        if ev:
            self.cards[ev.element].flash()
            self.sounds.play("undo")
            self._after_change(check_complete=False)

    def _after_change(self, check_complete: bool = True) -> None:
        self.refresh()
        self.changed.emit()
        if check_complete and self.session.is_complete and not self.session.finished_at:
            self.session.finished_at = datetime.now().isoformat(timespec="seconds")
            self.set_counting(False)
            self.sounds.play("done")
            self.completed.emit()

    def _card_clicked(self, name: str, delta: int) -> None:
        self.apply(name, delta)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.set_counting(not self.counting)
            return
        if self.counting and not event.isAutoRepeat():
            ch = key_to_char(event)
            el = self.session.template.by_shortcut(ch) if ch else None
            if el is not None:
                shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
                self.apply(el.name, -1 if shift else +1)
                return
        super().keyPressEvent(event)

    # ------------------------------------------------------------ display
    def refresh(self) -> None:
        s = self.session
        unit = s.template.unit
        stats = s.stats()
        for st in stats:
            self.cards[st.name].update_stats(st, unit)
        mx = s.template.max_count
        self.progress.setValue(min(s.total, max(1, mx)))
        self.progress.setFormat(f"{s.total} / {mx} células" + ("  ✓ concluído" if s.is_complete else ""))
        self.dist_bar.set_parts([(e.name, e.color, s.counts[e.name])
                                 for e in s.template.elements if e.counts_in_total])
