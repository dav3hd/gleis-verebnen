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
    # Kette wird auf das Profil (QG <= 2.60) zugeschnitten: Ecken am Gleis + Austrittspunkte am Profilrand
    for ecke in [(2.30, 1.00), (2.30, 2.00), (2.60, 1.00), (2.60, 2.00)]:
        assert np.min(np.hypot(*(knoten - ecke).T)) < 0.015, ecke
    assert knoten[:, 0].max() <= 2.60 + 1e-6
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
    np.testing.assert_allclose(E.load_profile(str(f)), E.rect_profile(h_min=0.05, h_min_gleis=0.05))


def test_profil_gestuft() -> None:
    pr = E.rect_profile()
    assert len(pr) == 8
    assert pr[:, 1].min() == 0.0 and pr[:, 0].min() == -2.6 and pr[:, 1].max() == 5.0
    # im Gleisbereich |QG| < 1.00 liegt die Unterkante bei 0.05 (Schienen ausgeblendet)
    from matplotlib.path import Path as MPath
    path = MPath(pr)
    assert not path.contains_point((0.75, 0.02)) and path.contains_point((1.5, 0.02))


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
    assert d.shape[1] == 6 and len(d) == objs[0]["anzahl_knoten"]
    # Ausleger-Unterkante (QG 2.00…2.30, HG 4.50) muss als Knoten vorkommen
    assert np.any((np.abs(d[:, 3] - 4.50) < 0.01) & (np.abs(d[:, 2] - 2.00) < 0.015))


def test_generalisierung_einseitig() -> None:
    # Treppenkante mit 1-Zellen-Zacken; freie Seite oben (Zeile klein)
    free = np.zeros((40, 60), dtype=bool)
    free[:20, :] = True
    q = np.arange(60)
    pts = np.column_stack([20 + (q % 2) * 0.0, q]).astype(float)
    pts[30, 0] = 17.0             # Spitze zur freien Seite muss erhalten bleiben
    idx = E.simplify_one_sided(pts, free, tol=3.0, eps=0.7)
    assert 30 in idx and idx[0] == 0 and idx[-1] == 59
    pts2 = pts.copy()
    pts2[30, 0] = 22.0            # Delle zur Objektseite (2 Zellen < tol) darf entfallen
    assert list(E.simplify_one_sided(pts2, free, tol=3.0, eps=0.7)) == [0, 59]


def test_zuschneiden_auf_profil() -> None:
    poly = E.rect_profile(half_width=2.6, h_min=0.0, h_max=5.0, gleis_halbbreite=0.0)
    kette = np.array([[2.0, 1.0], [3.0, 1.0], [3.0, 2.0], [2.0, 2.0]])
    s = np.array([0.0, 1.0, 2.0, 3.0])
    teile = E.clip_to_polygon(kette, s, poly)
    assert len(teile) == 2
    np.testing.assert_allclose(teile[0][0], [[2.0, 1.0], [2.6, 1.0]], atol=1e-9)
    assert teile[0][1][-1] == pytest.approx(0.6)
    np.testing.assert_allclose(teile[1][0], [[2.6, 2.0], [2.0, 2.0]], atol=1e-9)


def test_schnittmodus_ignoriert_objekt_ausserhalb() -> None:
    kasten = _rect(2.30, 2.80, 1.00, 2.00)
    person = _rect(1.90, 2.20, 0.0, 1.80)
    pts = np.vstack([kasten, person])
    s = np.r_[np.zeros(len(kasten)), np.full(len(person), 3.5)]
    V_opt = V.Options(out_dir=Path("."))
    assert V_opt.eng_modus == "schnitt"
    sel = np.abs(s) <= V_opt.eng_schnitt
    r = E.detect(pts[sel, 0], pts[sel, 1], s=s[sel])
    assert len(r["engstellen"]) == 1
    assert r["engstellen"][0].kleinster_seitenabstand[0] == pytest.approx(2.30, abs=0.01)


def test_verdeckte_rueckseite_wird_ignoriert() -> None:
    """Hohlprofil-Mast (Vorder-/Rückwand + Kappe) im Profil: nur die gleisseitige Kante zählt."""
    rng = np.random.default_rng(3)
    teile = [_rect(2.30, 2.32, 0.0, 4.0),          # Vorderwand
             _rect(2.52, 2.54, 0.0, 4.0),          # Rückwand (noch im Profil |QG| <= 2.60)
             _rect(2.30, 2.54, 3.98, 4.0)]         # Kappe oben
    pts = np.vstack(teile) + rng.normal(0, 0.0005, (sum(len(t) for t in teile), 2))
    sicht = E.detect(pts[:, 0], pts[:, 1])["engstellen"]
    alle = E.detect(pts[:, 0], pts[:, 1], E.EngstellenParams(nur_sichtbar=False))["engstellen"]
    assert len(sicht) == 1
    kn = np.vstack(sicht[0].ketten)
    assert kn[:, 0].min() == pytest.approx(2.30, abs=0.01)
    assert not np.any((kn[:, 0] > 2.33) & (kn[:, 1] < 3.9))      # keine Knoten an der verdeckten Rückseite
    kn_alle = np.vstack(alle[0].ketten)
    assert np.any((kn_alle[:, 0] > 2.53) & (kn_alle[:, 1] < 3.9))  # ohne Sichtprüfung: Rückseite bei 2.54
    assert len(kn) < len(kn_alle)


def test_generalisierung_richtung() -> None:
    """Vereinfachung: Linie darf VOR der Kante liegen (einspringende Ecken); zur Gleisseite: HINTER vorstehenden
    Punkten (Engstelle kleiner). Kante bei QG 1.80, Buckel 2,5 cm zum Gleis, Einbuchtung 2,5 cm vom Gleis weg."""
    rng = np.random.default_rng(0)

    def kante(h: np.ndarray) -> np.ndarray:
        e = np.full_like(h, 1.8)
        e[np.abs(h - 1.0) < 0.15] = 1.775
        e[np.abs(h - 2.0) < 0.15] = 1.825
        return e

    h = rng.uniform(0.2, 3.0, 400_000)
    q = rng.uniform(0, 0.6, h.size) + kante(h)
    hh = np.linspace(0.5, 2.7, 3000)

    def abweichung(**kw) -> tuple[int, float, float]:
        k = E.detect(q, h, E.EngstellenParams(**kw))["engstellen"][0].ketten[0]
        f = k[k[:, 0] < 1.9]
        f = f[np.argsort(f[:, 1])]
        lq = np.interp(hh, f[:, 1], f[:, 0])
        return len(k), float((lq - kante(hh)).max()), float((kante(hh) - lq).max())

    n0, hinter0, vor0 = abweichung()
    assert hinter0 < 0.008 and 0.015 < vor0 < 0.03          # Standard: nur vor der Kante großzügig
    n1, hinter1, _ = abweichung(simplify=0.01)
    assert n1 > n0 and hinter1 < 0.008                       # kleinere Vereinfachung: Ecken bekommen Knoten
    n2, hinter2, _ = abweichung(simplify_gleisseite=0.03)
    assert n2 < n0 and hinter2 > 0.02                        # größere Gleisseite: Buckel gekappt, Engstelle kleiner
