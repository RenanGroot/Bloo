"""GUI entry point."""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from bloo.core.template import Template
from bloo.gui.main_window import MainWindow


def run(template: str | None = None, model: str | None = None) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("Bloo")
    app.setStyle("Fusion")
    win = MainWindow(Template.load(template) if template else None, model)
    win.show()
    return app.exec()
