"""Tests für den .lue-Schreiber mit einer synthetischen Vorlage (keine echten Projektdaten)."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pytest

import lue as L


def _vorlage(path: Path) -> Path:
    kopf = list(" " * 416)
    kopf[0:4] = "1003"
    kopf[193:197] = "Test"
    k = "".join(kopf)
    a = "2603" + " " * 86
    c = "3003" + " " * 6 + "CODE".ljust(261)
    n = "4003" + " " * 47
    s = "5003" + " " * 28
    path.write_bytes(("\r\n".join([k, a, c, n, s]) + "\r\n").encode("cp1252"))
    return path


def test_format_km_roundtrip() -> None:
    assert L.format_km(26715.0) == "102670015.000"
    assert L.format_km(26714.999) == "102670014.999"
    for m in (0.0, 123.456, 26715.001, 99999.5):
        assert L.parse_km(L.format_km(m)) == pytest.approx(m, abs=5e-4)


def test_schreiben_und_lesen(tmp_path: Path) -> None:
    v = L.LueVorlage.from_file(_vorlage(tmp_path / "v.lue"))
    o = L.LueObjekt(km_beginn=26710.001, km_ende=26720.001,
                    knoten=[(1.563, -0.008, 26715.0), (1.554, 0.302, 26715.0), (2.576, 0.465, 26714.999)],
                    seite="R", ueberhoehung_mm=-76, rechtswert=4512345.678, hochwert=5612345.123,
                    messdatum=date(2025, 3, 1), objektart="Bstg")
    o2 = L.LueObjekt(26720.001, 26730.001, [(-1.6, 0.0, 26725.0), (-2.6, 0.4, 26725.1)], "L", 0, 1.0, 2.0)
    f = tmp_path / "out.lue"
    L.write_lue(f, [o, o2], v, heute=date(2026, 1, 2))
    raw = f.read_bytes()
    assert raw.endswith(b"\r\n") and b"\n" not in raw.replace(b"\r\n", b"")
    lines = raw.decode("cp1252").split("\r\n")[:-1]
    # 2 Objekte x (Kopf, Aufnahme, Code) + 5 Knoten + 3 Segmente
    assert len(lines) == 6 + 5 + 3
    assert [len(x) for x in lines[:3]] == [416, 90, 271]
    assert all(len(x) == 51 for x in lines if x.startswith("4003"))
    kopf = lines[0]
    assert kopf[slice(*L.FELDER["kopf_km_beginn"])] == "102670010.001"
    assert kopf[slice(*L.FELDER["kopf_knotenzahl"])].strip() == "3"
    assert kopf[slice(*L.FELDER["kopf_ueberhoehung"])].strip() == "-76"
    assert kopf[slice(*L.FELDER["kopf_messdatum"])] == "01032025"
    assert lines[1][slice(*L.FELDER["aufn_km_ende"])] == "102670020.001"
    kn = L.read_lue_knoten(f)
    assert list(kn) == [0, 1]
    assert kn[0][0] == (1.563, -0.008, 26715.0, "R")
    assert kn[1][1] == (2.6, 0.4, 26725.1, "L")      # QG als Betrag + Seitenkennung


def test_vorlage_unvollstaendig(tmp_path: Path) -> None:
    f = tmp_path / "x.lue"
    f.write_text("1003 nur Kopf\r\n")
    with pytest.raises(ValueError):
        L.LueVorlage.from_file(f)


def test_zu_wenige_knoten(tmp_path: Path) -> None:
    v = L.LueVorlage.from_file(_vorlage(tmp_path / "v.lue"))
    with pytest.raises(ValueError):
        L.lue_lines([L.LueObjekt(0, 1, [(1, 1, 0)], "R", 0, 0, 0)], v)


def test_end_to_end_lue(tmp_path: Path) -> None:
    import json
    import verebnen as V
    from make_demo import make
    make(tmp_path / "in", mast=True)
    vorlage = _vorlage(tmp_path / "v.lue")
    rc = V.main([str(tmp_path / "in"), "-o", str(tmp_path / "out"), "--engstellen", "--no-dxf",
                 "--lue-vorlage", str(vorlage)])
    assert rc == 0
    einzel = sorted((tmp_path / "out").glob("*_E*.lue"))
    assert len(einzel) == 1
    gesamt = L.read_lue_knoten(tmp_path / "out" / "engstellen_gesamt.lue")
    assert len(gesamt) == 1 and len(gesamt[0]) >= 2
    assert all(k[3] == "R" for k in gesamt[0])
    assert np.min([k[0] for k in gesamt[0]]) == pytest.approx(2.00, abs=0.02)
