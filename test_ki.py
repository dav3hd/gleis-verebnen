"""Tests der KI-Erkennung mit synthetischen Bahnsteigen und Personen (benötigt PyTorch, sonst übersprungen)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import engstellen as E
import ki_merkmale as M
from test_gui import app  # noqa: F401  (Qt-Fixture)

torch = pytest.importorskip("torch")


def _bahnsteig(rng: np.random.Generator, kante: float, hoehe: float, person: bool,
               seite: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    """Bahnsteig (Vorderkante bei |QG| = kante, Oberfläche HG = hoehe), optional eine Person davor."""
    teile = []
    n = 6000
    h = rng.uniform(0.0, hoehe, n)                          # Vorderkante
    teile.append((kante + rng.normal(0, 0.003, n), h, rng.uniform(-0.25, 0.25, n)))
    q = rng.uniform(kante, 3.0, 2 * n)                      # Oberfläche
    teile.append((q, hoehe + 0.02 * (q - kante) + rng.normal(0, 0.003, 2 * n), rng.uniform(-0.25, 0.25, 2 * n)))
    if person:                                              # schmal in s, steht vor der Kante
        m = 4000
        pq = kante - 0.25 + rng.normal(0, 0.06, m)
        teile.append((pq, rng.uniform(hoehe + 0.05, hoehe + 1.7, m), rng.normal(0.05, 0.05, m)))
    qg, hg, s = (np.concatenate(x) for x in zip(*teile))
    ref = [(np.array([[seite * kante, 0.0], [seite * kante, hoehe], [seite * 2.58, hoehe + 0.02 * (2.58 - kante)]]),
            [(0, 1), (1, 2)])]
    return seite * qg, hg, s, ref


@pytest.fixture(scope="module")
def modell(tmp_path_factory) -> Path:
    import ki_modell as KM
    rng = np.random.default_rng(1)
    p = E.EngstellenParams()
    bsp = []
    for i in range(8):
        qg, hg, s, ref = _bahnsteig(rng, rng.uniform(1.55, 1.75), rng.uniform(0.3, 0.6), person=i % 2 == 0,
                                    seite=1 if i % 4 < 2 else -1)
        b = M.beispiel(qg, hg, s, p, ref)
        bsp.append({"name": f"b{i}", "x": b["x"], "y": b["y"], "w": b["w"], "zelle": float(b["fenster"][2])})
    ziel = tmp_path_factory.mktemp("ki") / "m.pt"
    erg = KM.trainieren(bsp, ziel, epochen=25, batch=4, groesse=192, basis=8, val_anteil=0.0,
                        schritte_je_epoche=6, wunsch="cpu")
    assert ziel.exists() and ziel.with_suffix(".json").exists() and erg["parameter"] < 200_000
    return ziel


def test_merkmale_und_zielmaske() -> None:
    rng = np.random.default_rng(0)
    qg, hg, s, ref = _bahnsteig(rng, 1.6, 0.4, person=True)
    p = E.EngstellenParams()
    b = M.beispiel(qg, hg, s, p, ref)
    assert b["x"].shape[0] == len(M.KANAELE) and b["x"].shape[1:] == b["y"].shape == b["w"].shape
    q0, h0, c = b["fenster"]
    jj, ii = np.nonzero(b["y"])
    assert len(jj) and np.all(q0 + (ii + 0.5) * c > 1.55)             # Person (QG ~1.35) ist nie positiv
    assert not np.any(b["y"] & (1 - b["w"]))                          # positiv nur auf belegten Zellen
    # derselbe Merkmalsstapel in Training und Anwendung
    r = E.raster(qg, hg, p, s)
    assert np.allclose(M.merkmale(r, p.profile), b["x"].astype(np.float32), atol=2e-3)


def test_unet_form() -> None:
    import ki_modell as KM
    netz = KM.UNet(len(M.KANAELE), basis=8)
    x = np.zeros((len(M.KANAELE), 101, 77), np.float32)                # beliebige Größe -> wird aufgefüllt
    assert KM.wahrscheinlichkeit(netz.eval(), x).shape == (101, 77)


def test_ki_blendet_person_aus(modell: Path) -> None:
    rng = np.random.default_rng(99)
    qg, hg, s, _ = _bahnsteig(rng, 1.65, 0.45, person=True)
    regel = E.detect(qg, hg, E.EngstellenParams(), s=s)
    ki = E.detect(qg, hg, E.EngstellenParams(ki_modell=str(modell)), s=s)
    assert len(regel["engstellen"]) == 2                                # Person + Bahnsteig
    assert len(ki["engstellen"]) == 1 and ki["ki"]["zellen_behalten"] < ki["ki"]["zellen_belegt"]
    e = ki["engstellen"][0]
    assert e.kleinster_seitenabstand[0] == pytest.approx(1.65, abs=0.02)
    # andere Seite (gespiegelt) ebenso
    qg, hg, s, _ = _bahnsteig(rng, 1.6, 0.35, person=True, seite=-1)
    assert len(E.detect(qg, hg, E.EngstellenParams(ki_modell=str(modell)), s=s)["engstellen"]) == 1


def test_modell_rasterweite_muss_passen(modell: Path) -> None:
    rng = np.random.default_rng(3)
    qg, hg, s, _ = _bahnsteig(rng, 1.6, 0.4, person=False)
    with pytest.raises(ValueError, match="Rasterweite"):
        E.detect(qg, hg, E.EngstellenParams(cell=0.02, ki_modell=str(modell)), s=s)


def test_cli_export_train_bewerten(tmp_path: Path, monkeypatch) -> None:
    """Ganzer Ablauf mit Demo-Sektionen; Referenz = automatische Engstellen aus dem JSON-Bericht."""
    import ki
    import verebnen as V
    from make_demo import make
    src = tmp_path / "in"
    make(src, "Sek_A", mast=True)
    aus = tmp_path / "aus"
    assert V.main([str(src), "-o", str(aus), "--engstellen", "--no-png", "--no-dxf", "--no-kor"]) == 0
    assert ki.main(["export", str(src), "--ziel", str(tmp_path / "t"), "--berichte", str(aus)]) == 1  # nichts bearbeitet
    assert ki.main(["export", str(src), "--ziel", str(tmp_path / "t"), "--berichte", str(aus),
                    "--auch-unbearbeitet"]) == 0
    assert list((tmp_path / "t").glob("*.npz"))
    assert ki.main(["train", str(tmp_path / "t"), "--modell", str(tmp_path / "m.pt"), "--epochen", "2",
                    "--basis", "8", "--ausschnitt", "128", "--geraet", "cpu"]) == 0
    assert ki.main(["bewerten", str(src), "--modell", str(tmp_path / "m.pt"), "--berichte", str(aus),
                    "--auch-unbearbeitet", "--csv", str(tmp_path / "b.csv")]) == 0
    zeilen = (tmp_path / "b.csv").read_text(encoding="utf-8").splitlines()
    assert zeilen[0].startswith("sektion;verfahren") and len(zeilen) == 3
    # Anwendung über verebnen.py
    assert V.main([str(src), "-o", str(tmp_path / "aus2"), "--engstellen", "--no-png", "--no-dxf",
                   "--eng-ki", str(tmp_path / "m.pt")]) == 0


def test_gui_ki_einstellung(app, tmp_path: Path, modell: Path) -> None:
    from PySide6 import QtCore

    import gui
    st = QtCore.QSettings(str(tmp_path / "gui.ini"), QtCore.QSettings.IniFormat)
    w = gui.MainWindow(st)
    w.in_edit.setText(str(tmp_path))
    w.g_eng.setChecked(True)
    w.eng_ki.setText(str(modell))
    w.eng_ki_schwelle.setValue(0.4)
    opt = w.build_options()
    assert opt.eng_params.ki_modell == str(modell) and opt.eng_params.ki_schwelle == pytest.approx(0.4)
    w.eng_ki.setText(str(tmp_path / "fehlt.pt"))
    with pytest.raises(ValueError, match="nicht gefunden"):
        w.build_options()
    w.eng_ki.setText("")
    assert w.build_options().eng_params.ki_modell is None
    w.close()
