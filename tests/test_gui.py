import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_keyboard_counting_and_ai_merge(app, tmp_path, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    import bloo.gui.main_window as mw

    monkeypatch.setattr(mw, "AUTOSAVE", tmp_path / "auto.bloo.json")
    win = mw.MainWindow()
    win.sounds.enabled = False
    view = win.counter
    QTest.keyClick(view, Qt.Key.Key_Z)  # not counting yet -> ignored
    assert view.session.total == 0
    QTest.keyClick(view, Qt.Key.Key_Return)
    assert view.counting
    for _ in range(3):
        QTest.keyClick(view, Qt.Key.Key_Z)
    QTest.keyClick(view, Qt.Key.Key_V)
    QTest.keyClick(view, Qt.Key.Key_Z, Qt.KeyboardModifier.ShiftModifier)
    assert view.session.counts["Neutrófilo"] == 2 and view.session.counts["Linfócito"] == 1
    assert (tmp_path / "auto.bloo.json").exists()

    win._add_ai_counts({"Monocyte": 4, "Neutrophil": 1})
    assert view.session.counts["Monócito"] == 4 and view.session.counts["Neutrófilo"] == 3
    assert view.session.source_breakdown()["Monócito"]["ai"] == 4
    win.close()
