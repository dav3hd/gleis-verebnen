"""Tests für die .kor-Ausgabe und die Rücktransformation."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import kor as KOR
import verebnen as V
from make_demo import make


def _report(name: str, station: float, objekte: list, cant: str = "0.0031", zl: float = 1.0, zr: float = 1.003) -> dict:
    t = np.array([0.6, 0.8, 0.0])
    n = np.array([0.8, -0.6, 0.0])
    v = np.cross(n, t)
    return {"name": name, "track": "Gls3", "station_m": station,
            "frame": {"origin": np.array([1000.0, 2000.0, 100.0]), "t": t, "n": n, "v": v},
            "alpha": {"value_rad": 0.002},
            "meta": {"Cant_m": cant, "Gauge_m": "1.4365", "LeftRail_m": f"0;0;{zl}", "RightRail_m": f"0;0;{zr}"},
            "engstellen": {"objekte": objekte}}


def _obj(nr: int, punkte: list) -> dict:
    return {"nr": nr, "knoten": [[{"QG": q, "HG": h, "s": s} for q, h, s in punkte]]}


def test_to_world_umkehrung() -> None:
    rng = np.random.default_rng(1)
    t = np.array([0.6, 0.8, 0.01]); t /= np.linalg.norm(t)
    n = np.array([t[1], -t[0], 0.0]); n /= np.linalg.norm(n)
    fr = V.Frame(c=np.array([4.4e6, 5.7e6, 96.0]), t=t, n=n, v=np.cross(n, t))
    qg, hg, s = rng.uniform(-3, 3, 50), rng.uniform(0, 5, 50), rng.uniform(-5, 5, 50)
    xyz = V.to_world(fr.c, fr.t, fr.n, fr.v, 0.05, qg, hg, s)
    q2, h2, s2 = V.transform(fr, xyz, 0.05)
    np.testing.assert_allclose(np.c_[q2, h2, s2], np.c_[qg, hg, s], atol=1e-8)


def test_nummern_text_und_reihenfolge(tmp_path: Path) -> None:
    reps = [
        _report("B", 200.0, [_obj(1, [(-2.6, 1.0, 0.1), (-2.3, 1.0, 0.0)])], cant="0.0", zr=1.0),
        _report("A", 100.0, [_obj(2, [(2.0, 1.0, 0.0), (2.6, 1.0, 0.0)]),
                             _obj(1, [(2.6, 0.4, 0.0), (1.6, 0.3, 0.0), (1.6, 0.0, 0.0)])]),
        _report("C", 300.0, []),
    ]
    f = tmp_path / "x.kor"
    assert KOR.write_kor(f, reps) == 3
    raw = f.read_bytes()
    assert raw.endswith(b"\r\n")
    pkt = KOR.read_kor(f)
    nr = [p[0] for p in pkt]
    # Profil A (Station 100) zuerst; E01 vor E02; E01 beginnt am gleisnächsten Ende (umgedreht)
    assert nr == [1000, 1001, 1002, 1003, 1004, 1005, 2000, 2001, 2002, 3000]
    assert pkt[0][1:4] == (1000.0, 2000.0, 100.0)
    assert pkt[0][4] == "-iueb-3.1-sp1436.5"                  # rechte Schiene höher -> negativ
    assert pkt[6][4] == "-iueb0-sp1436.5"
    # 1001 = (QG 1.6, HG 0.0): horizontal 1.6 m rechts der Gleismitte
    d = np.array(pkt[1][1:4]) - np.array(pkt[0][1:4])
    assert math.hypot(d[0], d[1]) == pytest.approx(1.6, abs=1e-3)
    assert np.dot(d[:2], [0.8, -0.6]) > 0                     # rechts
    # Profilebene: alle Punkte s = 0, d. h. senkrecht zu t
    for p in pkt[1:6]:
        assert np.dot(np.array(p[1:4]) - pkt[0][1:4], [0.6, 0.8, 0.0]) == pytest.approx(0.0, abs=1e-4)   # Datei auf 0,1 mm gerundet
    # nur Profile mit Engstelle, s behalten
    KOR.write_kor(f, reps, nur_mit_engstellen=True, s_behalten=True)
    pkt = KOR.read_kor(f)
    assert [p[0] for p in pkt][-1] == 2002
    assert np.dot(np.array(pkt[-1][1:4]) - pkt[-3][1:4], [0.6, 0.8, 0.0]) == pytest.approx(0.1, abs=1e-4)


def test_bearbeitete_knoten_und_grenze() -> None:
    o = _obj(1, [(1.0, 1.0, 0.0), (2.0, 1.0, 0.0)])
    o["knoten_bearbeitet"] = [{"Nr": 1, "QG": 2.5, "HG": 1.0, "s": 0.0}]
    assert KOR.engstellen_knoten(o) == [(2.5, 1.0, 0.0)]
    big = _report("X", 1.0, [_obj(1, [(1.0, float(i), 0.0) for i in range(1000)])])
    with pytest.raises(ValueError):
        KOR.kor_zeilen([big])


def test_cli_kor(tmp_path: Path) -> None:
    make(tmp_path / "in", mast=True)
    make(tmp_path / "in", "Sek_B", seed=2)
    assert V.main([str(tmp_path / "in"), "-o", str(tmp_path / "out"), "--engstellen", "--no-dxf", "--no-png"]) == 0
    pkt = KOR.read_kor(tmp_path / "out" / "engstellen.kor")
    gleis = [p for p in pkt if p[0] % 1000 == 0]
    assert [p[0] for p in gleis] == [1000, 2000]
    assert sum(1 for p in pkt if p[0] // 1000 == 1) > 1 or sum(1 for p in pkt if p[0] // 1000 == 2) > 1
    assert all(p[4].startswith("-iueb") and "-sp" in p[4] for p in pkt)
    assert V.main([str(tmp_path / "in"), "-o", str(tmp_path / "out2"), "--engstellen", "--no-dxf", "--no-png",
                   "--no-kor"]) == 0
    assert not (tmp_path / "out2" / "engstellen.kor").exists()
