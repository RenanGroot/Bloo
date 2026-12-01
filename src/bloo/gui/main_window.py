"""Main window: menus, tabs, autosave, AI → counter integration."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QFileDialog,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from bloo import __version__
from bloo.core.export import export, to_text
from bloo.core.session import SOURCE_AI, CountingSession
from bloo.core.template import Template, default_template, list_builtin_templates
from bloo.gui.ai_panel import AiPanel
from bloo.gui.counter_view import CounterView
from bloo.gui.sound import Sounds
from bloo.ml.classes import PT_BR_NAMES

AUTOSAVE = Path.home() / ".bloo" / "autosave.bloo.json"


class MainWindow(QMainWindow):
    def __init__(self, template: Template | None = None, model_path: str | None = None):
        super().__init__()
        self.setWindowTitle(f"Bloo {__version__} — contador de leucócitos")
        self.resize(1100, 760)
        self.sounds = Sounds()

        self.counter = CounterView(CountingSession(template or default_template()), self.sounds)
        self.counter.changed.connect(self._autosave)
        self.counter.completed.connect(self._on_completed)
        self.counter.counting_toggled.connect(self._on_counting_toggled)

        self.notes = QPlainTextEdit()
        self.notes.setPlaceholderText("Observações morfológicas (anisocitose, granulações tóxicas, …)")
        self.notes.setMaximumHeight(70)
        self.notes.textChanged.connect(lambda: setattr(self.counter.session, "notes", self.notes.toPlainText()))

        counter_tab = QWidget()
        lay = QVBoxLayout(counter_tab)
        lay.addWidget(self.counter, 1)
        lay.addWidget(self.notes)

        self.ai = AiPanel()
        self.ai.add_to_count.connect(self._add_ai_counts)
        self.ai.status.connect(lambda m: self.statusBar().showMessage(m, 6000))

        self.tabs = QTabWidget()
        self.tabs.addTab(counter_tab, "Contagem")
        self.tabs.addTab(self.ai, "IA — classificação automática")
        self.setCentralWidget(self.tabs)
        self._build_menus()
        self.statusBar().showMessage("Pronto. Enter inicia/para a contagem.")

        if model_path:
            self.ai.load_model(model_path)
        self.counter.setFocus()

    # -------------------------------------------------------------- menus
    def _build_menus(self) -> None:
        def act(menu, text, slot, shortcut=None):
            a = QAction(text, self)
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
            a.triggered.connect(slot)
            menu.addAction(a)
            return a

        m = self.menuBar().addMenu("&Arquivo")
        act(m, "Nova contagem", self.new_count, "Ctrl+N")
        act(m, "Abrir template…", self.open_template, "Ctrl+O")
        builtin = m.addMenu("Templates incluídos")
        for p in list_builtin_templates():
            try:
                title = Template.load(p).title
            except Exception:  # noqa: BLE001
                continue
            act(builtin, title, lambda _=False, path=p: self.load_template(path))
        m.addSeparator()
        act(m, "Abrir sessão…", self.open_session, "Ctrl+Shift+O")
        act(m, "Salvar sessão…", self.save_session, "Ctrl+S")
        act(m, "Recuperar última sessão", self.recover_autosave)
        act(m, "Exportar resultado…", self.export_result, "Ctrl+E")
        m.addSeparator()
        act(m, "Sair", self.close, "Ctrl+Q")

        e = self.menuBar().addMenu("&Editar")
        act(e, "Desfazer última contagem", self.counter.undo, "Ctrl+Z")
        act(e, "Zerar contagem", self.reset_count)
        self.sound_action = act(e, "Som", lambda on: setattr(self.sounds, "enabled", on))
        self.sound_action.setCheckable(True)
        self.sound_action.setChecked(True)

        ia = self.menuBar().addMenu("&IA")
        act(ia, "Carregar modelo…", self.ai.choose_model)
        act(ia, "Abrir painel de IA", lambda: self.tabs.setCurrentWidget(self.ai), "Ctrl+I")

        h = self.menuBar().addMenu("Aj&uda")
        act(h, "Atalhos", self.show_shortcuts, "F1")
        act(h, "Sobre o Bloo", self.show_about)

    # ------------------------------------------------------------ actions
    def _confirm_discard(self) -> bool:
        s = self.counter.session
        if not s.history:
            return True
        return QMessageBox.question(self, "Bloo", "Descartar a contagem atual?") == QMessageBox.StandardButton.Yes

    def new_count(self) -> None:
        if self._confirm_discard():
            self.counter.set_session(CountingSession(self.counter.session.template))
            self.notes.clear()

    def load_template(self, path) -> None:
        try:
            tpl = Template.load(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Bloo", f"Template inválido:\n{exc}")
            return
        if self._confirm_discard():
            self.counter.set_session(CountingSession(tpl))
            self.notes.clear()
            self.statusBar().showMessage(f"Template: {tpl.title}", 5000)

    def open_template(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Abrir template", "", "Template JSON (*.json)")
        if path:
            self.load_template(path)

    def _set_session(self, session: CountingSession) -> None:
        self.counter.set_session(session)
        self.notes.setPlainText(session.notes)

    def open_session(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Abrir sessão", "", "Sessão Bloo (*.bloo.json *.json)")
        if path:
            try:
                self._set_session(CountingSession.load(path))
            except Exception as exc:  # noqa: BLE001
                QMessageBox.critical(self, "Bloo", f"Sessão inválida:\n{exc}")

    def save_session(self) -> None:
        s = self.counter.session
        default = f"{s.sample_id or 'contagem'}.bloo.json"
        path, _ = QFileDialog.getSaveFileName(self, "Salvar sessão", default, "Sessão Bloo (*.bloo.json)")
        if path:
            s.save(path)
            self.statusBar().showMessage(f"Sessão salva em {path}", 5000)

    def recover_autosave(self) -> None:
        if not AUTOSAVE.exists():
            QMessageBox.information(self, "Bloo", "Nenhuma sessão salva automaticamente.")
            return
        if self._confirm_discard():
            self._set_session(CountingSession.load(AUTOSAVE))

    def export_result(self) -> None:
        s = self.counter.session
        path, flt = QFileDialog.getSaveFileName(
            self, "Exportar", s.sample_id or "resultado",
            "CSV (*.csv);;Relatório de texto (*.txt);;JSON (*.json)")
        if not path:
            return
        if not Path(path).suffix:
            path += {"CSV": ".csv", "Rel": ".txt", "JSO": ".json"}.get(flt[:3], ".csv")
        try:
            export(s, path)
            self.statusBar().showMessage(f"Exportado: {path}", 5000)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Bloo", str(exc))

    def reset_count(self) -> None:
        if self._confirm_discard():
            self.counter.session.reset()
            self.counter.set_session(self.counter.session)

    # ---------------------------------------------------------- callbacks
    def _autosave(self) -> None:
        try:
            AUTOSAVE.parent.mkdir(parents=True, exist_ok=True)
            self.counter.session.save(AUTOSAVE)
        except OSError:
            pass

    def _on_counting_toggled(self, on: bool) -> None:
        self.statusBar().showMessage("Contando…" if on else "Contagem pausada.", 3000)
        if on:
            self.tabs.setCurrentIndex(0)

    def _on_completed(self) -> None:
        self._autosave()
        dlg = QMessageBox(self)
        dlg.setWindowTitle("Contagem concluída")
        dlg.setText(f"{self.counter.session.template.max_count} células contadas.")
        dlg.setDetailedText(to_text(self.counter.session))
        dlg.setStandardButtons(QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Save)
        if dlg.exec() == QMessageBox.StandardButton.Save:
            self.export_result()

    def _add_ai_counts(self, counts: dict) -> None:
        session = self.counter.session
        added, unmapped, overflow = 0, {}, 0
        for label, n in counts.items():
            el = session.template.by_ml_label(label)
            if el is None:
                unmapped[label] = n
                continue
            before = session.counts[el.name]
            session.increment(el.name, n, source=SOURCE_AI)
            got = session.counts[el.name] - before
            added += got
            overflow += n - got
        self.counter._after_change()
        msg = f"{added} célula(s) adicionada(s) pela IA."
        if unmapped:
            msg += " Sem elemento correspondente no template: " + ", ".join(
                f"{PT_BR_NAMES.get(k, k)} ({v})" for k, v in unmapped.items())
        if overflow:
            msg += f" {overflow} ignorada(s): limite de {session.template.max_count} atingido."
        self.statusBar().showMessage(msg, 10000)
        self.tabs.setCurrentIndex(0)

    def show_shortcuts(self) -> None:
        els = "\n".join(f"  {e.shortcut.upper()}  →  {e.name}" for e in self.counter.session.template.elements)
        QMessageBox.information(self, "Atalhos", (
            "Enter — iniciar/parar contagem\n"
            "Tecla do elemento — +1   ·   Shift+tecla — −1\n"
            "Clique no cartão — +1   ·   Clique direito — −1\n"
            "Ctrl+Z — desfazer · Ctrl+S — salvar · Ctrl+E — exportar\n"
            "Ctrl+I — painel de IA · F1 — esta ajuda\n\n" + els))

    def show_about(self) -> None:
        QMessageBox.about(self, "Sobre o Bloo", (
            f"<b>Bloo {__version__}</b><br>Contador de leucócitos manual e assistido por IA.<br><br>"
            "Inspirado no <a href='https://github.com/dridk/cellcounter'>cellcounter</a> de dridk (MIT).<br>"
            "Modelo treinado no White Blood Cells Dataset (Kaggle).<br><br>"
            "<i>Ferramenta de apoio — não substitui a análise de um profissional habilitado.</i>"))

    def closeEvent(self, event) -> None:  # noqa: N802
        self._autosave()
        super().closeEvent(event)
