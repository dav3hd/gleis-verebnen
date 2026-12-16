from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtCore = pytest.importorskip("PySide6.QtCore")
from PySide6.QtWidgets import QApplication  # noqa: E402

import gui  # noqa: E402
from make_demo import EXAMPLE_META, make  # noqa: E402


@pytest.fixture(scope="module")
def app() -> QApplication:
    return QApplication.instance() or QApplication([])


@pytest.fixture
def settings(tmp_path: Path) -> QtCore.QSettings:
    """Eigene Einstellungsdatei je Test – die echte Benutzerkonfiguration bleibt unberührt."""
    return QtCore.QSettings(str(tmp_path / "gui.ini"), QtCore.QSettings.IniFormat)


def test_scan_folder_pairs_and_orphans(tmp_path: Path) -> None:
    for n in ("a.meta", "a.laz", "b.meta", "c.LAZ", "d.meta", "d.LAZ", "notes.txt"):
        (tmp_path / n).write_text("x")
    es = {e.name: e for e in gui.scan_folder(tmp_path)}
    assert set(es) == {"a", "b", "c", "d"}
    assert es["a"].ok and es["d"].ok                      # Endung unabhängig von Groß-/Kleinschreibung
    assert not es["b"].ok and "laz" in es["b"].problem
    assert not es["c"].ok and "meta" in es["c"].problem


def _wait(app: QApplication, w: gui.MainWindow, timeout: float = 120) -> None:
    t0 = time.time()
    while w.thread is not None and w.thread.isRunning() or w.worker is not None:
        app.processEvents()
        time.sleep(0.02)
        assert time.time() - t0 < timeout, "Zeitüberschreitung"
    app.processEvents()


def test_gui_batch(app: QApplication, settings: QtCore.QSettings, tmp_path: Path) -> None:
    src = tmp_path / "in"
    make(src, "Sek_A", mast=True)
    make(src, "Sek_B", EXAMPLE_META.replace("26749.5999", "26752.6000"), seed=2)
    (src / "Sek_C.meta").write_text(EXAMPLE_META)          # ohne LAZ -> nicht auswertbar
    (src / "Sek_D.meta").write_text(EXAMPLE_META.replace("4477050", "377050"))  # falsches KS
    make(tmp_path / "tmp", "Sek_D")
    (tmp_path / "tmp" / "Sek_D.laz").rename(src / "Sek_D.laz")

    w = gui.MainWindow(settings)
    w.load_folder(src)
    assert w.table.rowCount() == 4
    assert [e.ok for e in w.entries] == [True, True, False, True]
    w.g_denoise.setChecked(True)
    w.g_eng.setChecked(True)
    w.o_png.setChecked(True)
    w.o_dxf.setChecked(False)
    w.start()
    _wait(app, w)

    assert set(w.results) == {0, 1, 3}
    assert w.table.item(0, gui.C_STATUS).text() == "OK"
    assert w.table.item(0, gui.C_ENG).text() == "1"            # Mast
    assert w.table.item(1, gui.C_ENG).text() == "0"
    assert w.table.item(3, gui.C_STATUS).text().startswith("Fehler")
    assert "Koordinatensystem" in w.table.item(3, gui.C_STATUS).text()
    out = src / "auswertung"
    assert (out / "zusammenfassung.json").exists()
    assert (out / "Gls4_km_26749.600_E01.csv").exists()

    w.table.selectRow(0)
    w._show_selected()
    assert w.eng_table.rowCount() == 1 and w.eng_table.item(0, 1).text() == "rechts"
    assert w.chk_table.rowCount() >= 8
    assert w.image.pixmap() is not None and not w.image.pixmap().isNull()

    # nur abgewählte Sektionen werden nicht ausgewertet
    w._check_all(False)
    assert w.selected_jobs() == []
    w.close()


def test_invalid_profile_settings(app: QApplication, settings: QtCore.QSettings) -> None:
    w = gui.MainWindow(settings)
    w.g_eng.setChecked(True)
    w.pr_hmin.setValue(3.0)
    w.pr_hmax.setValue(2.0)
    with pytest.raises(ValueError):
        w.build_options()
    w.close()                                   # speichert die ungültigen Werte …
    w2 = gui.MainWindow(settings)               # … beim nächsten Start werden sie zurückgesetzt
    assert (w2.pr_hmin.value(), w2.pr_hmax.value()) == (0.00, 5.00)
    w2.build_options()
    w2.close()


def test_settings_roundtrip(app: QApplication, settings: QtCore.QSettings, tmp_path: Path) -> None:
    w = gui.MainWindow(settings)
    w.pr_hw.setValue(2.35)
    w.alpha_src.setCurrentIndex(w.alpha_src.findData("rails"))
    w.g_denoise.setChecked(False)
    w.close()
    w2 = gui.MainWindow(settings)
    assert w2.pr_hw.value() == pytest.approx(2.35)
    assert w2.alpha_src.currentData() == "rails" and not w2.g_denoise.isChecked()
    w2.close()


def test_default_settings_are_valid(app: QApplication, settings: QtCore.QSettings) -> None:
    w = gui.MainWindow(settings)
    opt = w.build_options()
    assert opt.engstellen and opt.denoise and opt.half_width is None
    assert opt.eng_modus == "schnitt" and opt.eng_schnitt == pytest.approx(0.25)
    assert opt.eng_params.simplify == pytest.approx(0.03) and opt.lue_vorlage is None
    assert len(opt.eng_params.profile) == 8          # gestuftes Profil (Schienenbereich ausgeblendet)
    w.close()


def test_gui_lue_ausgabe(app: QApplication, settings: QtCore.QSettings, tmp_path: Path) -> None:
    from test_lue import _vorlage
    src = tmp_path / "in"
    make(src, "Sek_A", mast=True)
    w = gui.MainWindow(settings)
    w.load_folder(src)
    w.g_eng.setChecked(True)
    w.o_png.setChecked(False)
    w.lue_file.setText(str(_vorlage(tmp_path / "v.lue")))
    w.lue_art.setText("Mast")
    w.start()
    _wait(app, w)
    out = src / "auswertung"
    assert (out / "Gls4_km_26749.600_E01.lue").exists()
    assert (out / "engstellen_gesamt.lue").exists()
    kopf = (out / "engstellen_gesamt.lue").read_text(encoding="cp1252").splitlines()[0]
    assert "Mast" in kopf
    w.lue_file.setText(str(tmp_path / "fehlt.lue"))
    with pytest.raises(ValueError):
        w.build_options()
    w.close()
