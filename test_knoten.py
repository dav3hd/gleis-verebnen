"""Tests für den Knoten-/Kantensatz (knoten.py) und den Knoten-Editor."""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import numpy as np
import pytest

import knoten as K
import lue as L
from test_lue import _vorlage


def _kette(n: int = 4) -> K.KnotenSatz:
    return K.KnotenSatz([[1.5 + 0.1 * i, 0.3, 0.0] for i in range(n)], [(i, i + 1) for i in range(n - 1)])


def test_einfuegen_teilt_kante() -> None:
    ks = _kette()
    neu = ks.einfuegen_nach(1)
    assert neu == 2 and len(ks.knoten) == 5
    assert ks.knoten[2][:2] == pytest.approx([1.65, 0.3])
    assert ks.kanten == [(0, 1), (1, 2), (2, 3), (3, 4)]


def test_einfuegen_am_ende_und_frei() -> None:
    ks = _kette(2)
    neu = ks.einfuegen_nach(1)                       # keine Kante 1-2 -> 5 cm daneben, angeschlossen
    assert ks.knoten[neu][0] == pytest.approx(1.65) and (1, 2) in ks.kanten
    neu2 = ks.einfuegen_nach(0, (2.0, 1.0, 0.1), verbinden=False)
    assert neu2 == 1 and ks.knoten[1] == [2.0, 1.0, 0.1]
    assert ks.kanten == [(0, 2), (2, 3)]             # alte Kanten korrekt verschoben, 1 ist frei
    assert "Knoten ohne Kante: 2" in " ".join(ks.pruefen())


def test_loeschen_mit_und_ohne_nachbarn() -> None:
    ks = _kette()
    ks.loeschen([1])
    assert ks.kanten == [(0, 1), (1, 2)] and len(ks.knoten) == 3
    ks2 = _kette()
    ks2.loeschen([1], nachbarn_verbinden=False)
    assert ks2.kanten == [(1, 2)]
    assert ks2.komponenten() == [1, 2, 2]
    ks3 = _kette(5)
    ks3.loeschen([1, 3])                             # mehrere auf einmal
    assert ks3.kanten == [(0, 1), (1, 2)] and len(ks3.knoten) == 3


def test_verbinden_und_kanten() -> None:
    ks = _kette()
    assert ks.verbinden(3, 0) and (0, 3) in ks.kanten
    assert not ks.verbinden(0, 3) and not ks.verbinden(2, 2) and not ks.verbinden(0, 9)
    ks.kanten_loeschen([0])
    assert (0, 1) not in ks.kanten
    k = ks.kanten.index((2, 3))
    ks.kante_setzen(k, 3, 1)
    assert (1, 3) in ks.kanten
    with pytest.raises(ValueError):
        ks.kante_setzen(0, 1, 1)
    with pytest.raises(ValueError):
        ks.setze(0, 0, float("nan"))


def test_lue_mit_beliebigen_kanten(tmp_path: Path) -> None:
    v = L.LueVorlage.from_file(_vorlage(tmp_path / "v.lue"))
    kn = [(1.5, 0.0, 100.0), (1.5, 0.3, 100.0), (2.6, 0.4, 100.0), (2.0, 0.35, 100.0)]
    o = L.LueObjekt(95.001, 105.001, kn, "R", 0, 1.0, 2.0, kanten=[(1, 2), (2, 4), (4, 3), (1, 3)])
    f = tmp_path / "k.lue"
    L.write_lue(f, [o], v, heute=date(2026, 1, 1))
    assert L.read_lue_kanten(f)[0] == [(1, 2), (2, 4), (4, 3), (1, 3)]
    with pytest.raises(ValueError):
        L.lue_lines([L.LueObjekt(0, 1, kn, "R", 0, 0, 0, kanten=[(1, 5)])], v)


def test_objekt_aus_engstelle_verbindet_ketten_nicht() -> None:
    from types import SimpleNamespace as NS
    meta = NS(chainage=100.0, f=lambda k: 0.0, vec=lambda k: np.zeros(3), get=lambda k: None)
    frame = NS(t=np.array([1.0, 0.0, 0.0]), c=np.zeros(3))
    e = NS(ketten=[np.array([[2.6, 1.0], [2.3, 1.0]]), np.array([[2.3, 2.0], [2.6, 2.0]])],
           ketten_s=[np.zeros(2), np.zeros(2)], seite="rechts", nr=3)
    o = L.objekt_aus_engstelle(meta, frame, e, 5.0)
    assert o.nr == 3 and len(o.kanten) == 2          # keine Kante zwischen den Ketten
    assert o.knoten[0][0] == pytest.approx(2.6) and o.kanten == [(1, 2), (3, 4)]


# ---------------------------------------------------------------------- GUI
@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtCore")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_editor_end_to_end(app, tmp_path: Path, monkeypatch) -> None:
    import json

    import knoten_editor
    meldungen: list = []
    monkeypatch.setattr(knoten_editor.QMessageBox, "warning", lambda *a, **k: meldungen.append(a))
    monkeypatch.setattr(knoten_editor.QMessageBox, "information", lambda *a, **k: meldungen.append(a))

    from PySide6 import QtCore

    import gui
    from make_demo import make
    from test_gui import _wait
    src = tmp_path / "in"
    make(src, "Sek_A", mast=True)
    st = QtCore.QSettings(str(tmp_path / "gui.ini"), QtCore.QSettings.IniFormat)
    w = gui.MainWindow(st)
    w.load_folder(src)
    w.g_eng.setChecked(True)
    w.o_png.setChecked(False)
    w.lue_file.setText(str(_vorlage(tmp_path / "v.lue")))
    w.start()
    _wait(app, w)
    w.table.selectRow(0)
    w._show_selected()
    ed = w.knoten_bearbeiten(0)
    assert ed is not None and ed.res.eng_punkte is not None and len(ed.res.eng_punkte) > 100
    n0 = len(ed.ks.knoten)
    assert ed.t_kn.rowCount() == n0 and ed.ks.ist_kantenzug()
    assert not hasattr(ed, "t_ka")

    ed.t_kn.item(0, 1).setText("2,123")            # Komma erlaubt
    assert ed.ks.knoten[0][0] == pytest.approx(2.123)
    hg0 = ed.ks.knoten[0][1]
    ed.t_kn.item(0, 2).setText("abc")              # ungültig -> Meldung, Wert bleibt
    assert len(meldungen) == 1 and ed.ks.knoten[0][1] == hg0
    assert ed.t_kn.item(0, 2).text() == f"{hg0:.3f}"
    ed.waehle_knoten([0])
    ed.knoten_einfuegen()
    assert len(ed.ks.knoten) == n0 + 1
    ed.waehle_knoten([0, n0])
    ed.verbinden()                                 # nicht benachbart -> Hinweis, keine Kante
    assert (0, n0) not in ed.ks.kanten and len(meldungen) == 2
    ed.waehle_knoten([n0])
    ed.einrasten()
    assert min(np.hypot(*(ed.res.eng_punkte - ed.ks.knoten[n0][:2]).T)) < 1e-9
    ed.rueckgaengig()
    assert ed.speichern()
    assert not ed.geaendert

    out = src / "auswertung"
    kn = L.read_lue_knoten(out / "Gls4_km_26749.600_E01.lue")[0]
    ka = L.read_lue_kanten(out / "Gls4_km_26749.600_E01.lue")[0]
    assert len(kn) == n0 + 1 and kn[0][0] == pytest.approx(2.123)
    assert (1, 2) in ka                            # eingefügter Knoten 2 im Zug
    assert len(L.read_lue_knoten(out / "engstellen_gesamt.lue")[0]) == n0 + 1
    csv = np.loadtxt(out / "Gls4_km_26749.600_E01.csv", delimiter=",", comments="#")
    assert len(csv) == n0 + 1 and csv[0, 2] == pytest.approx(2.123)
    kanten = np.loadtxt(out / "Gls4_km_26749.600_E01_kanten.csv", delimiter=",", comments="#", ndmin=2)
    assert len(kanten) == len(ka)
    rep = json.loads((out / "Gls4_km_26749.600.json").read_text())
    o = rep["engstellen"]["objekte"][0]
    assert o["anzahl_knoten"] == n0 + 1 and "bearbeitet" in o and len(o["kanten_bearbeitet"]) == len(ka)
    assert "manuell bearbeitet" in w.eng_table.item(0, 7).text()
    import kor as KOR
    kp = KOR.read_kor(out / "engstellen.kor")
    assert [p[0] for p in kp] == list(range(1000, 1000 + n0 + 2))     # Gleispunkt + bearbeitete Knoten

    # erneut öffnen -> bearbeiteter Stand
    ed.close()
    ed2 = w.knoten_bearbeiten(0)
    assert len(ed2.ks.knoten) == n0 + 1
    ed2.close()
    w.close()


def test_editor_punkte_setzen(app, tmp_path: Path, monkeypatch) -> None:
    """Zeichenmodus: Klicks in die Grafik setzen verbundene Knoten, Klick auf Knoten verbindet."""
    from types import SimpleNamespace as NS

    from matplotlib.backend_bases import MouseEvent

    import knoten_editor
    punkte = np.array([[2.0, 1.0], [2.0, 1.5]])
    res = NS(report={"station_m": 100.0, "name": "Test",
                     "engstellen": {"profil": [[-2.6, 0], [2.6, 0], [2.6, 5], [-2.6, 5]],
                                    "objekte": [{"nr": 1, "seite": "rechts",
                                                 "knoten": [[{"QG": 1.6, "HG": 0.0, "s": 0.0},
                                                             {"QG": 1.6, "HG": 0.3, "s": 0.0}]]}]}},
             lue_objekte=[], eng_punkte=punkte, lue_vorlage=None)
    ed = knoten_editor.KnotenEditor(res, 1)
    ed.resize(900, 600)
    ed.show()
    app.processEvents()
    ed.ax.set_xlim(1.0, 3.0)
    ed.ax.set_ylim(-0.5, 2.0)
    ed.canvas.draw()

    def klick(q: float, h: float, button: int = 1) -> None:
        x, y = ed.ax.transData.transform((q, h))
        MouseEvent("button_press_event", ed.canvas, x, y, button=button)._process()
        MouseEvent("button_release_event", ed.canvas, x, y, button=button)._process()

    ed.b_setzen.setChecked(True)
    ed.waehle_knoten([1])
    klick(2.2, 0.31)                                  # frei -> neuer Knoten 3, verbunden mit 2
    assert len(ed.ks.knoten) == 3 and ed.ks.knoten[2][:2] == pytest.approx([2.2, 0.31], abs=2e-3)
    assert (1, 2) in ed.ks.kanten and ed.ausgewaehlte_knoten() == [2]
    klick(2.003, 1.002)                               # nahe Messpunkt -> eingerastet
    assert ed.ks.knoten[3][:2] == [2.0, 1.0] and (2, 3) in ed.ks.kanten
    klick(1.6, 0.0)                                   # vorhandener Knoten 1 (nicht Nachbar) -> Lage übernommen
    assert len(ed.ks.knoten) == 5 and ed.ks.knoten[4][:2] == [1.6, 0.0] and (3, 4) in ed.ks.kanten
    assert ed.ks.ist_kantenzug()
    klick(2.5, 2.0 - 0.6, button=3)                   # Rechtsklick: Linie beenden
    assert ed.ausgewaehlte_knoten() == []
    klick(2.5, 1.4)                                   # neue, freie Linie
    assert len(ed.ks.knoten) == 6 and all(5 not in k for k in ed.ks.kanten)
    ed.c_snap.setChecked(False)
    klick(2.9, 1.4)
    assert (5, 6) in ed.ks.kanten
    n = len(ed.ks.knoten)
    ed.rueckgaengig()
    assert len(ed.ks.knoten) == n - 1
    ed.b_setzen.setChecked(False)
    klick(2.9, 0.0)                                   # außerhalb des Modus: einfacher Klick setzt nichts
    assert len(ed.ks.knoten) == n - 1
    ed.geaendert = False
    ed.close()


def test_speichern_mit_windows_kodierter_csv(tmp_path: Path) -> None:
    """Unter Windows wurden Engstellen-CSVs in cp1252 geschrieben ('ß' = 0xDF); Speichern muss trotzdem gehen."""
    import verebnen as V
    from make_demo import make
    make(tmp_path / "in", mast=True)
    opt = V.Options(out_dir=tmp_path / "out", engstellen=True, write_dxf=False, write_png=False)
    import engstellen as E
    opt.eng_params = E.EngstellenParams()
    meta = next((tmp_path / "in").glob("*.meta"))
    res = V.process_pair(meta, meta.with_suffix(".laz"), opt)
    csv = Path(res.report["outputs"]["engstellen"][0])
    raw = csv.read_bytes()
    assert "Maßgebender".encode("utf-8") in raw                    # jetzt immer UTF-8 geschrieben
    csv.write_bytes(raw.decode("utf-8").encode("cp1252"))           # Altbestand wie unter Windows
    assert b"Ma\xdfgebender" in csv.read_bytes()
    nr = res.report["engstellen"]["objekte"][0]["nr"]
    ks = K.KnotenSatz.aus_report_objekt(res.report["engstellen"]["objekte"][0])
    ks.einfuegen_nach(0)
    files = K.speichern(ks, res, nr)
    assert csv in files
    txt = csv.read_bytes().decode("utf-8")                         # wieder sauberes UTF-8
    assert "Maßgebender Punkt" in txt and "manuell bearbeitet" in txt
    assert len(np.loadtxt(csv, delimiter=",", comments="#")) == len(ks.knoten)


def test_profil_und_meta_in_windows_kodierung(tmp_path: Path) -> None:
    import engstellen as E
    import verebnen as V
    from make_demo import EXAMPLE_META
    f = tmp_path / "profil.txt"
    f.write_bytes("# Profil für Bahnsteig, Maße in m\n-2.6 0\n2.6 0\n2.6 5\n-2.6 5\n".encode("cp1252"))
    assert len(E.load_profile(str(f))) == 4
    m = tmp_path / "x.meta"
    m.write_bytes(("# Gleis Süd\n" + EXAMPLE_META).encode("cp1252"))
    assert V.parse_meta(m).track_name


def test_kennwerte() -> None:
    import engstellen as E
    pr = E.rect_profile()
    ks = K.KnotenSatz([[2.8, 1.0, 0.0], [2.3, 1.0, 0.0], [2.3, 2.0, 0.0], [2.8, 2.0, 0.0]], [(0, 1), (1, 2), (2, 3)])
    kw = K.kennwerte(ks, pr)
    assert kw["seite"] == "rechts" and kw["ragt_ein"]
    assert kw["einragtiefe_m"] == pytest.approx(0.30, abs=1e-6)
    assert kw["kleinster_seitenabstand"]["abstand_gleisachse_m"] == pytest.approx(2.30)
    assert kw["niedrigster_punkt"]["HG"] == pytest.approx(1.0)
    aussen = K.KnotenSatz([[2.7, 1.0, 0.0], [2.9, 1.0, 0.0]], [(0, 1)])
    assert not K.kennwerte(aussen, pr)["ragt_ein"]
    quer = K.KnotenSatz([[-1.0, 4.8, 0.0], [1.0, 4.8, 0.0]], [(0, 1)])
    assert K.kennwerte(quer, pr)["seite"] == "überspannend"


def test_engstelle_loeschen_und_neu_in_gui(app, tmp_path: Path, monkeypatch) -> None:
    import json

    from PySide6 import QtCore

    import gui
    import knoten_editor
    import kor as KOR
    from make_demo import make
    from test_gui import _wait
    monkeypatch.setattr(knoten_editor.QMessageBox, "warning", lambda *a, **k: None)
    src = tmp_path / "in"
    make(src, "Sek_A", mast=True)
    w = gui.MainWindow(QtCore.QSettings(str(tmp_path / "gui.ini"), QtCore.QSettings.IniFormat))
    w.load_folder(src)
    w.g_eng.setChecked(True)
    w.o_png.setChecked(False)
    w.lue_file.setText(str(_vorlage(tmp_path / "v.lue")))
    w.start()
    _wait(app, w)
    w.table.selectRow(0)
    w._show_selected()
    out = src / "auswertung"
    stem = "Gls4_km_26749.600"
    assert (out / f"{stem}_E01.csv").exists() and (out / f"{stem}_E01.lue").exists()

    # löschen
    w.eng_table.selectRow(0)
    w.engstellen_loeschen(bestaetigt=True)
    assert not (out / f"{stem}_E01.csv").exists() and not (out / f"{stem}_E01.lue").exists()
    assert w.eng_table.rowCount() == 0 and w.table.item(0, gui.C_ENG).text() == "0"
    assert [p[0] for p in KOR.read_kor(out / "engstellen.kor")] == [1000]         # nur Gleispunkt
    rep = json.loads((out / f"{stem}.json").read_text(encoding="utf-8"))
    assert rep["engstellen"]["objekte"] == [] and rep["engstellen"]["geloescht"] == [1]
    assert not (out / "engstellen_gesamt.lue").exists()                           # veraltete Datei entfernt

    # neue Engstelle anlegen, aber verwerfen
    ed = w.engstelle_neu()
    assert ed.neu and ed.b_setzen.isChecked() and w.eng_table.rowCount() == 1
    ed.close()
    assert w.eng_table.rowCount() == 0

    # neue Engstelle zeichnen und speichern -> E02 (Nummer 1 wird nicht wiederverwendet)
    ed = w.engstelle_neu()
    assert ed.nr == 2
    assert not ed.speichern()                              # < 2 Knoten
    for q, h in [(2.2, 0.5), (2.2, 1.5), (2.7, 1.5)]:
        sel = ed.ausgewaehlte_knoten()
        ed._merken()
        neu = ed.ks.einfuegen_nach(sel[-1] if sel else None, (q, h, 0.0), verbinden=bool(sel))
        ed._refresh(auswahl=[neu])
    assert ed.ks.kanten == [(0, 1), (1, 2)]
    assert ed.speichern()
    ed.close()
    assert w.eng_table.rowCount() == 1 and w.eng_table.item(0, 0).text() == "E02"
    assert w.eng_table.item(0, 1).text() == "rechts" and w.eng_table.item(0, 2).text() == "2.200"
    assert w.table.item(0, gui.C_ENG).text() == "1"
    kn = L.read_lue_knoten(out / f"{stem}_E02.lue")[0]
    assert [k[:2] for k in kn] == [(2.2, 0.5), (2.2, 1.5), (2.7, 1.5)] and all(k[3] == "R" for k in kn)
    assert L.read_lue_kanten(out / "engstellen_gesamt.lue")[0] == [(1, 2), (2, 3)]
    assert [p[0] for p in KOR.read_kor(out / "engstellen.kor")] == [1000, 1001, 1002, 1003]
    csv = np.loadtxt(out / f"{stem}_E02.csv", delimiter=",", comments="#")
    assert csv.shape == (3, 6)
    o = json.loads((out / f"{stem}.json").read_text(encoding="utf-8"))["engstellen"]["objekte"][0]
    assert o["nr"] == 2 and o["einragtiefe_m"] == pytest.approx(0.40, abs=1e-6) and o["seite"] == "rechts"
    w.close()


def test_text_zu_punkten() -> None:
    assert K.text_zu_punkten("1.5\t0.3\t0.1\n2.0\t0.4\t0\n") == [[1.5, 0.3, 0.1], [2.0, 0.4, 0.0]]
    assert K.text_zu_punkten("QG;HG\n1,5;0,3\n") == [[1.5, 0.3, 0.0]]                 # Excel deutsch
    assert K.text_zu_punkten("3\t1,5\t0,3\t0,1") == [[1.5, 0.3, 0.1]]                # mit Nr
    csv = "# Gleis: X\n# Kette,Knoten,QG,HG,s,Station\n1,1,2.6000,1.0000,0.0100,100.0100\n"
    assert K.text_zu_punkten(csv) == [[2.6, 1.0, 0.01]]                               # Engstellen-CSV
    assert K.text_zu_punkten("1.5 0.3") == [[1.5, 0.3, 0.0]]
    assert K.text_zu_punkten("irgendein Text") == []
    with pytest.raises(ValueError):
        K.text_zu_punkten("1\t2\t3\t4\t5")


def test_block_einfuegen_und_auszug() -> None:
    ks = _kette(4)                                    # 0-1-2-3
    pk, kk = ks.auszug([3, 1, 2])
    assert pk == [ks.knoten[1], ks.knoten[2], ks.knoten[3]] and kk == [(0, 1), (1, 2)]
    neu = ks.block_einfuegen(0, [[9, 9, 0], [8, 8, 0]], [])
    assert neu == [1, 2] and ks.knoten[1][:2] == [9, 9]
    assert ks.kanten == [(0, 1), (2, 3), (3, 4), (4, 5)]  # eingespleißt, Block intern nicht verbunden
    neu = ks.block_einfuegen(None, [[7, 7], [6, 6], [5, 5]])
    assert neu == [6, 7, 8] and (6, 7) in ks.kanten and (7, 8) in ks.kanten and ks.knoten[6][2] == 0.0


def test_editor_kopieren_einfuegen_zoom(app, tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace as NS

    from matplotlib.backend_bases import MouseEvent
    from PySide6.QtWidgets import QApplication

    import knoten_editor
    monkeypatch.setattr(knoten_editor.QMessageBox, "information", lambda *a, **k: None)

    def res_mit(knoten: list) -> NS:
        return NS(report={"station_m": 100.0, "name": "T",
                          "engstellen": {"profil": [[-2.6, 0], [2.6, 0], [2.6, 5], [-2.6, 5]],
                                         "objekte": [{"nr": 1, "seite": "rechts",
                                                      "knoten": [[{"QG": q, "HG": h, "s": 0.0}
                                                                  for q, h in knoten]]}]}},
                  lue_objekte=[], eng_punkte=None, lue_vorlage=None)

    a = knoten_editor.KnotenEditor(res_mit([(1.6, 0.0), (1.6, 0.3), (2.6, 0.4)]), 1)
    b = knoten_editor.KnotenEditor(res_mit([(-2.0, 1.0), (-2.0, 2.0)]), 1)
    a.waehle_knoten([1, 2])
    a.kopieren()
    assert QApplication.clipboard().text().splitlines()[0] == "1.6000\t0.3000\t0.0000"
    b.waehle_knoten([0])
    b.einfuegen()
    assert len(b.ks.knoten) == 4 and b.ks.knoten[1][:2] == [1.6, 0.3] and b.ks.knoten[2][:2] == [2.6, 0.4]
    assert b.ks.kanten == [(0, 1), (1, 2), (2, 3)]    # Block in den Zug eingespleißt
    assert b.ausgewaehlte_knoten() == [1, 2]
    b.rueckgaengig()
    assert len(b.ks.knoten) == 2
    QApplication.clipboard().setText("QG;HG\n2,1;3,0\n2,2;3,1\n2,3;3,2\n")       # z. B. aus Excel
    b.waehle_knoten([])
    b.einfuegen()
    assert len(b.ks.knoten) == 5 and (2, 3) in b.ks.kanten and (3, 4) in b.ks.kanten
    QApplication.clipboard().setText("kein Inhalt")
    b.einfuegen()
    assert len(b.ks.knoten) == 5

    # Mausrad-Zoom um den Mauszeiger
    a.show()
    app.processEvents()
    a.ax.set_xlim(0, 4)
    a.ax.set_ylim(-1, 3)
    a.canvas.draw()
    box0 = a.ax.get_window_extent()
    spannen0 = (np.ptp(a.ax.get_xlim()), np.ptp(a.ax.get_ylim()))
    x, y = a.ax.transData.transform((1.0, 1.0))
    MouseEvent("scroll_event", a.canvas, x, y, button="up", step=1)._process()
    a.canvas.draw()
    # Punkt unter dem Mauszeiger bleibt stehen, Ausschnitt um Faktor 1.25 kleiner, Achsenrahmen unverändert
    assert a.ax.transData.inverted().transform((x, y)) == pytest.approx([1.0, 1.0], abs=1e-6)
    assert np.ptp(a.ax.get_xlim()) == pytest.approx(spannen0[0] / 1.25, rel=1e-3)
    assert np.ptp(a.ax.get_ylim()) == pytest.approx(spannen0[1] / 1.25, rel=1e-3)
    box1 = a.ax.get_window_extent()
    assert (box1.width, box1.height) == pytest.approx((box0.width, box0.height))
    MouseEvent("scroll_event", a.canvas, x, y, button="down", step=1)._process()
    a.canvas.draw()
    assert np.ptp(a.ax.get_xlim()) == pytest.approx(spannen0[0], rel=1e-3)
    xl = a.ax.get_xlim()
    a._draw()                                          # Neuzeichnen behält den Zoom
    a.canvas.draw()
    assert a.ax.get_xlim() == pytest.approx(xl)
    # gleicher Maßstab in QG und HG
    bb = a.ax.get_window_extent()
    assert np.ptp(a.ax.get_xlim()) / bb.width == pytest.approx(np.ptp(a.ax.get_ylim()) / bb.height, rel=1e-3)
    for e in (a, b):
        e.geaendert = False
        e.close()


def test_editor_schmales_objekt_fuellt_flaeche(app) -> None:
    """Schmales, hohes Objekt: der Achsenrahmen nutzt die ganze Grafikfläche (Ausschnitt wird erweitert)."""
    from types import SimpleNamespace as NS

    import knoten_editor
    kn = [(2.3, 0.0), (2.3, 4.5), (2.35, 4.5)]
    res = NS(report={"station_m": 1.0, "name": "Mast",
                     "engstellen": {"profil": [[-2.6, 0], [2.6, 0], [2.6, 5], [-2.6, 5]],
                                    "objekte": [{"nr": 1, "seite": "rechts",
                                                 "knoten": [[{"QG": q, "HG": h, "s": 0.0} for q, h in kn]]}]}},
             lue_objekte=[], eng_punkte=None, lue_vorlage=None)
    ed = knoten_editor.KnotenEditor(res, 1)
    ed.resize(980, 600)
    ed.show()
    app.processEvents()
    ed._refresh(view=True)
    ed.canvas.draw()
    box = ed.ax.get_window_extent()
    flaeche = ed.canvas.figure.bbox
    assert box.width > 0.7 * flaeche.width                        # nicht mehr nur ein schmaler Streifen
    assert ed.ax.get_ylim()[0] <= 0.0 and ed.ax.get_ylim()[1] >= 4.5
    ed.close()


def test_einfuegen_zwischen_markiertem_und_folgendem() -> None:
    # Kette 0-1-2-3; Klickpunkt nach Knoten 1 -> zwischen 1 und 2, alte Kante 1-2 entfällt
    ks = _kette(4)
    neu = ks.einfuegen_nach(1, (9.0, 9.0, 0.0))
    assert neu == 2 and ks.knoten[2][:2] == [9.0, 9.0]
    assert ks.kanten == [(0, 1), (1, 2), (2, 3), (3, 4)]
    # nicht fortlaufend nummeriert: Kette 0-3-1-2 (z. B. nach Einfügen per Strg+V)
    ks = K.KnotenSatz([[0, 0, 0], [2, 0, 0], [3, 0, 0], [1, 0, 0]], [(0, 3), (1, 3), (1, 2)])
    assert ks.nachfolger(0) == 3 and ks.nachfolger(3) is None and ks.nachfolger(1) == 2
    neu = ks.einfuegen_nach(0)                        # Mitte zwischen 0 und seinem Folgeknoten (jetzt Nr. 4)
    assert neu == 1 and ks.knoten[1][:2] == [0.5, 0.0]
    assert (0, 3) not in ks.kanten and sorted(ks.kanten) == [(0, 1), (1, 4), (2, 3), (2, 4)]
    # Kettenende: nur anschließen
    ks = _kette(3)
    neu = ks.einfuegen_nach(2, (5.0, 5.0, 0.0))
    assert neu == 3 and ks.kanten == [(0, 1), (1, 2), (2, 3)]


def test_als_kantenzug() -> None:
    ks = _kette(4)
    neu, h = ks.als_kantenzug()
    assert neu.knoten == ks.knoten and neu.kanten == ks.kanten and h == []
    ks = K.KnotenSatz([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], [(0, 3), (1, 3), (1, 2)])
    neu, h = ks.als_kantenzug()
    assert neu.ist_kantenzug() and len(neu.kanten) == 3 and [p[0] for p in neu.knoten] == [0, 3, 1, 2]
    ring = K.KnotenSatz([[0, 0, 0], [1, 0, 0], [1, 1, 0]], [(0, 1), (1, 2), (0, 2)])
    neu, h = ring.als_kantenzug()
    assert neu.ist_kantenzug() and len(neu.knoten) == 4 and len(neu.kanten) == 3 and h


def test_verschieben_umkehren_verbindung() -> None:
    ks = _kette(5)                                    # 0-1-2-3-4
    werte = [p[0] for p in ks.knoten]
    assert ks.verschieben([1, 2], 1) == [2, 3]
    assert [p[0] for p in ks.knoten] == [werte[i] for i in (0, 3, 1, 2, 4)] and ks.kanten == _kette(5).kanten
    assert ks.verschieben([0], -1) == [0]            # am Anfang: nichts
    ks = _kette(5)
    ks.setze_verbindung(2, False)
    assert not ks.verbunden(2) and ks.verbunden(1)
    ks.setze_verbindung(2, True)
    assert ks.kanten == _kette(5).kanten
    ks.umkehren([1, 2, 3])
    assert [p[0] for p in ks.knoten] == [werte[i] for i in (0, 3, 2, 1, 4)]


def test_editor_reihenfolge(app) -> None:
    from types import SimpleNamespace as NS

    from PySide6.QtCore import Qt

    import knoten_editor
    res = NS(report={"station_m": 100.0, "name": "T",
                     "engstellen": {"profil": [[-2.6, 0], [2.6, 0], [2.6, 5], [-2.6, 5]],
                                    "objekte": [{"nr": 1, "seite": "rechts",
                                                 "knoten": [[{"QG": 1.6 + i / 10, "HG": i / 10, "s": 0.0}
                                                             for i in range(4)]]}]}},
             lue_objekte=[], eng_punkte=None, lue_vorlage=None)
    ed = knoten_editor.KnotenEditor(res, 1)
    assert ed.t_kn.columnCount() == 5 and not (ed.t_kn.item(3, 4).flags() & Qt.ItemIsUserCheckable)
    assert all(ed.t_kn.item(i, 4).checkState() == Qt.Checked for i in range(3))
    ed.waehle_knoten([0])
    ed.verschieben(1)
    assert ed.ausgewaehlte_knoten() == [1] and ed.ks.knoten[1][:2] == [1.6, 0.0]
    ed.rueckgaengig()
    assert ed.ks.knoten[0][:2] == [1.6, 0.0]
    ed.t_kn.item(1, 4).setCheckState(Qt.Unchecked)       # Zug zwischen 2 und 3 trennen
    assert ed.ks.kanten == [(0, 1), (2, 3)]
    ed.waehle_knoten([1, 2])
    ed.verbinden(True)
    assert ed.ks.kanten == [(0, 1), (1, 2), (2, 3)]
    ed.waehle_knoten([0])
    ed.umkehren()                                        # ganzer Zug
    assert [p[0] for p in ed.ks.knoten] == pytest.approx([1.9, 1.8, 1.7, 1.6])
    ed.geaendert = False
    ed.close()
