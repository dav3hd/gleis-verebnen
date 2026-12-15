from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import engstellen as E
import verebnen as V
from make_demo import make


def _rect(q0: float, q1: float, h0: float, h1: float, step: float = 0.005) -> np.ndarray:
    """Dicht gefülltes Rechteck inklusive Eckpunkten."""
    qq, hh = np.meshgrid(np.arange(q0, q1 + step / 2, step), np.arange(h0, h1 + step / 2, step))
    return np.column_stack([qq.ravel(), hh.ravel()])


@pytest.fixture(scope="module")
def szene() -> dict:
    rng = np.random.default_rng(5)
    teile = {
        "boden": _rect(-3.5, 3.5, -0.3, 0.0, 0.02),           # unter Profil-Unterkante -> ignoriert
        "kasten": _rect(2.30, 2.80, 1.00, 2.00),              # rechts, ragt 30 cm ein
        "aussen": _rect(2.70, 2.90, 3.00, 3.50),              # rechts, ragt NICHT ein (2.70 > 2.60)
        "pfosten": _rect(-2.50, -2.40, 0.05, 4.00),           # links, ragt ein
        "traeger": _rect(-1.00, 1.00, 4.80, 4.85),            # über dem Gleis
        "einzel": np.array([[0.5, 2.5]]),                     # Einzelpunkt -> kein Objekt
    }
    pts = np.vstack(list(teile.values()))
    pts = pts + rng.normal(0, 0.0005, pts.shape)
    return E.detect(pts[:, 0], pts[:, 1])


def test_anzahl_und_seiten(szene: dict) -> None:
    eng = szene["engstellen"]
    assert [e.seite for e in eng] == ["links", "überspannend", "rechts"]
    assert szene["objekte_gesamt"] == 4        # kasten, aussen, pfosten, traeger (einzel/boden nicht)


def test_kasten_knoten_an_ecken(szene: dict) -> None:
    kasten = szene["engstellen"][2]
    knoten = np.vstack(kasten.ketten)
    for ecke in [(2.30, 1.00), (2.30, 2.00), (2.80, 1.00), (2.80, 2.00)]:
        assert np.min(np.hypot(*(knoten - ecke).T)) < 0.015, ecke
    assert kasten.einragtiefe == pytest.approx(0.30, abs=0.01)
    assert kasten.massgebender_punkt[0] == pytest.approx(2.30, abs=0.005)
    assert kasten.einrastabstand_max <= 0.03
    assert abs(kasten.kleinster_seitenabstand[0]) == pytest.approx(2.30, abs=0.005)
    assert kasten.niedrigster_punkt[1] == pytest.approx(1.00, abs=0.005)


def test_pfosten_kante_zum_gleis(szene: dict) -> None:
    pf = szene["engstellen"][0]
    knoten = np.vstack(pf.ketten)
    # die gleiszugewandte Kante liegt bei QG = -2.40
    assert np.any(np.abs(knoten[:, 0] + 2.40) < 0.01)
    assert pf.einragtiefe == pytest.approx(0.20, abs=0.01)


def test_traeger_unterkante(szene: dict) -> None:
    tr = szene["engstellen"][1]
    assert tr.massgebender_punkt[1] == pytest.approx(4.80, abs=0.01)
    knoten = np.vstack(tr.ketten)
    assert np.min(knoten[:, 1]) == pytest.approx(4.80, abs=0.01)


def test_leere_eingabe() -> None:
    r = E.detect(np.array([]), np.array([]))
    assert r["engstellen"] == [] and r["punkte_fenster"] == 0


def test_profil_aus_datei(tmp_path: Path) -> None:
    f = tmp_path / "profil.txt"
    f.write_text("# QG HG\n-2.6;0.05\n2.6;0.05\n2.6,5.0\n-2.6 5.0\n")
    np.testing.assert_allclose(E.load_profile(str(f)), E.rect_profile())


def test_end_to_end_engstellen(tmp_path: Path) -> None:
    make(tmp_path / "in", mast=True, noise_points=60)
    rc = V.main([str(tmp_path / "in"), "-o", str(tmp_path / "out"), "--denoise", "--engstellen"])
    assert rc == 0
    rep = json.loads((tmp_path / "out" / "Gls4_km_26749.600.json").read_text())
    assert rep["all_checks_ok"]
    objs = rep["engstellen"]["objekte"]
    assert len(objs) == 1 and objs[0]["seite"] == "rechts"
    assert objs[0]["massgebender_punkt"]["QG"] == pytest.approx(2.00, abs=0.01)   # Ausleger
    assert objs[0]["kleinster_seitenabstand"]["abstand_gleisachse_m"] == pytest.approx(2.00, abs=0.01)
    assert objs[0]["kleinster_seitenabstand"]["HG"] == pytest.approx(4.60, abs=0.11)
    csv = tmp_path / "out" / "Gls4_km_26749.600_E01.csv"
    assert csv.exists()
    d = np.loadtxt(csv, delimiter=",", comments="#")
    assert d.shape[1] == 4 and len(d) == objs[0]["anzahl_knoten"]
    # Ausleger-Unterkante (QG 2.00…2.30, HG 4.50) muss als Knoten vorkommen
    assert np.any((np.abs(d[:, 3] - 4.50) < 0.01) & (np.abs(d[:, 2] - 2.00) < 0.015))
