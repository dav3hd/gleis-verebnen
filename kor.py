""".kor-Ausgabe der Engstellen (ASCII, eine Zeile je Punkt).

Aufbau je Zeile:  Nummer  X  Y  Z  Text

Punktnummern: Profil k (1, 2, 3 …) erhält den Tausenderblock k·1000.
  k·1000      Gleispunkt (Gleismitte SOK = TrackCenter)
  k·1000 + i  i-ter Punkt der Engstellenzeichnung im Profil (i = 1 … 999)
Text:  -iueb<Ist-Überhöhung [mm]>-sp<Ist-Spurweite [mm]>  (aus Cant_m / Gauge_m der .meta)

X, Y, Z sind Weltkoordinaten (System der Punktwolke), aus QG/HG zurückgerechnet. Standardmäßig liegen
die Punkte in der Profilebene (s = 0); mit `s_behalten` an der tatsächlichen Lage des Messpunkts.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from verebnen import to_world

MAX_PUNKTE = 999


def ist_ueberhoehung_mm(meta: dict[str, str]) -> float | None:
    """Ist-Überhöhung aus Cant_m [mm]; negativ, wenn die rechte Schiene höher liegt (wie in der .lue)."""
    try:
        u = abs(float(meta["Cant_m"])) * 1000.0
        zl = float(meta["LeftRail_m"].split(";")[2])
        zr = float(meta["RightRail_m"].split(";")[2])
    except (KeyError, ValueError, IndexError):
        return None
    return -u if zr > zl else u


def ist_spurweite_mm(meta: dict[str, str]) -> float | None:
    """Ist-Spurweite aus Gauge_m [mm]."""
    try:
        return float(meta["Gauge_m"]) * 1000.0
    except (KeyError, ValueError):
        return None


def _zahl(x: float | None) -> str:
    """Zahl für den Text: ganze Zahlen ohne Nachkommastelle, sonst eine; fehlender Wert -> '?'."""
    if x is None:
        return "?"
    return f"{x:.1f}".rstrip("0").rstrip(".") if abs(x - round(x)) > 1e-9 else f"{round(x):d}"


def profil_text(meta: dict[str, str]) -> str:
    return f"-iueb{_zahl(ist_ueberhoehung_mm(meta))}-sp{_zahl(ist_spurweite_mm(meta))}"


def engstellen_knoten(o: dict[str, Any]) -> list[tuple[float, float, float]]:
    """Knoten (QG, HG, s) einer Engstelle in Zeichnungsreihenfolge: bearbeiteter Stand, sonst die
    erkannten Ketten, beginnend am gleisnächsten Ende (wie in der .lue)."""
    if "knoten_bearbeitet" in o:
        return [(k["QG"], k["HG"], k.get("s", 0.0)) for k in o["knoten_bearbeitet"]]
    kn = [(k["QG"], k["HG"], k.get("s", 0.0)) for kette in o["knoten"] for k in kette]
    if kn and abs(kn[0][0]) > abs(kn[-1][0]):
        kn.reverse()
    return kn


def profil_zeilen(report: dict[str, Any], profil_nr: int, s_behalten: bool = False) -> list[str]:
    """Zeilen eines Profils: Gleispunkt k·1000, danach alle Engstellenknoten k·1000+1, +2, …"""
    fr = report["frame"]
    alpha = float(report["alpha"]["value_rad"])
    meta = report["meta"]
    text = profil_text(meta)
    base = profil_nr * 1000
    punkte: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)]          # Gleispunkt
    eng = report.get("engstellen") or {}
    for o in sorted(eng.get("objekte", []), key=lambda x: x["nr"]):
        punkte += engstellen_knoten(o)
    if len(punkte) - 1 > MAX_PUNKTE:
        raise ValueError(f"{report['name']}: {len(punkte) - 1} Engstellenpunkte, im Tausenderblock "
                         f"sind höchstens {MAX_PUNKTE} möglich")
    # QG/HG (und s) mit dem Gleissystem aus dem Bericht in Weltkoordinaten zurückrechnen
    p = np.array(punkte, dtype=np.float64)
    s = p[:, 2] if s_behalten else np.zeros(len(p))
    xyz = to_world(fr["origin"], fr["t"], fr["n"], fr["v"], alpha, p[:, 0], p[:, 1], s)
    xyz[0] = np.asarray(fr["origin"], dtype=np.float64)                    # exakt TrackCenter
    return [f"{base + i:<10d}{x:15.4f}{y:15.4f}{z:11.4f}   {text}" for i, (x, y, z) in enumerate(xyz)]


def sortierte_reports(reports: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Profile in Stationierungsfolge (Gleis, Station)."""
    return sorted(reports, key=lambda r: (str(r.get("track", "")), float(r["station_m"])))


def kor_zeilen(reports: list[dict[str, Any]], nur_mit_engstellen: bool = False,
               s_behalten: bool = False) -> list[str]:
    """Alle Profile nach Station sortiert und fortlaufend nummeriert (k = 1, 2, …)."""
    out: list[str] = []
    k = 0
    for rep in sortierte_reports(reports):
        objs = (rep.get("engstellen") or {}).get("objekte", [])
        if nur_mit_engstellen and not objs:
            continue
        k += 1
        out += profil_zeilen(rep, k, s_behalten)
    return out


def write_kor(path: str | Path, reports: list[dict[str, Any]], nur_mit_engstellen: bool = False,
              s_behalten: bool = False) -> int:
    """Schreibt die .kor (CRLF, cp1252). Rückgabe: Anzahl Profile."""
    lines = kor_zeilen(reports, nur_mit_engstellen, s_behalten)
    Path(path).write_bytes(("\r\n".join(lines) + "\r\n").encode("cp1252", errors="replace") if lines else b"")
    return sum(1 for ln in lines if int(ln.split()[0]) % 1000 == 0)


def read_kor(path: str | Path) -> list[tuple[int, float, float, float, str]]:
    """Liest eine .kor (Nummer, X, Y, Z, Text) – für Tests und Kontrollen."""
    out = []
    for ln in Path(path).read_text(encoding="cp1252").splitlines():
        if ln.strip():
            f = ln.split(None, 4)
            out.append((int(f[0]), float(f[1]), float(f[2]), float(f[3]), f[4] if len(f) > 4 else ""))
    return out
