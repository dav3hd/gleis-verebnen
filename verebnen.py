#!/usr/bin/env python3
"""Gleisquerschnitt aus einer LAZ-Punktwolke ins gedrehte Gleiskoordinatensystem (QG/HG) verebnen.

Ablauf je Querschnitt (Paar <name>.meta / <name>.laz):
    1. .meta lesen (Schlüssel=Wert, Vektoren mit ';')
    2. Gleisachsensystem t/n/v am Ursprung c = TrackCenter_m aufbauen
    3. Punkte transformieren: d = p - c; s = d·t; q = d·n; h = d·v
    4. Filtern auf |s| <= Halbbreite (Standard SectionLength_m / 2)
    5. Drehung um den Überhöhungswinkel α:  QG = q cosα + h sinα;  HG = -q sinα + h cosα
    5b. optional (--denoise): Rasterfilter in QG/HG, vereinzelte Punkte als Rauschen markieren/entfernen
    5c. optional (--engstellen): Objekte, die in das Bezugsprofil einragen, mit Knoten der Kante
    6. Kontrollen + Ausgabe (CSV, DXF, PNG, JSON, optional LAZ)

Alle Rechnungen in float64; c wird vor jeder weiteren Operation abgezogen.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("verebnen")

# Toleranzen der Kontrollen
TOL_RAIL_M = 0.001          # Schienenpunkte QG/HG
TOL_GAUGE_M = 0.001         # |R-L| gegen Gauge_m
TOL_PERP_M = 0.001          # t·(R-L)
TOL_AZIMUTH_RAD = 5e-4      # DirectionVector ist nur 4-stellig gerundet (~1e-4 rad)
BBOX_MARGIN_M = 0.01        # Toleranz der Bounding-Box-Prüfung


# ----------------------------------------------------------------------------- Meta
# Inhalt der .meta-Datei (Schlüssel=Wert). f() liest eine Zahl, vec() einen 3D-Vektor "x;y;z".
@dataclass
class Meta:
    raw: dict[str, str]
    source: Path | None = None

    def f(self, key: str) -> float:
        return float(self.raw[key])

    def vec(self, key: str) -> np.ndarray:
        parts = [p for p in self.raw[key].split(";") if p.strip()]
        v = np.array([float(p) for p in parts], dtype=np.float64)
        if v.shape != (3,):
            raise ValueError(f"{key}: 3 Komponenten erwartet, erhalten {len(v)}")
        return v

    def get(self, key: str, default: str | None = None) -> str | None:
        return self.raw.get(key, default)

    @property
    def track_name(self) -> str:
        return self.raw.get("TrackName") or self.raw.get("AnalysisName") or "Gleis"

    @property
    def chainage(self) -> float:
        return self.f("Chainage_m")


REQUIRED_KEYS = ("Chainage_m", "TrackCenter_m", "LeftRail_m", "RightRail_m", "DirectionVector_m")


def lies_text(path: str | Path) -> str:
    """Textdatei lesen: UTF-8 (mit/ohne BOM), sonst Windows-1252 (ältere/unter Windows erzeugte Dateien)."""
    data = Path(path).read_bytes()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def parse_meta(path_or_text: str | Path) -> Meta:
    """Liest eine .meta-Datei (oder deren Text). Kommentare mit '#' werden ignoriert."""
    src: Path | None = None
    if isinstance(path_or_text, Path) or (isinstance(path_or_text, str) and "=" not in path_or_text):
        src = Path(path_or_text)
        text = lies_text(src)
    else:
        text = str(path_or_text)
    raw: dict[str, str] = {}
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if "=" not in line:
            log.warning("Meta Zeile %d ohne '=' ignoriert: %r", lineno, line)
            continue
        k, v = line.split("=", 1)
        raw[k.strip()] = v.strip()
    missing = [k for k in REQUIRED_KEYS if k not in raw]
    if missing:
        raise ValueError(f"Meta {src or ''}: fehlende Schlüssel {missing}")
    return Meta(raw=raw, source=src)


# ----------------------------------------------------------------------------- Frame
# Gleisachsensystem am TrackCenter: t = entlang des Gleises, n = waagerecht nach rechts, v = nach oben.
@dataclass
class Frame:
    c: np.ndarray   # Ursprung (TrackCenter)
    t: np.ndarray   # Stationierungsrichtung (3D)
    n: np.ndarray   # horizontal, nach rechts
    v: np.ndarray   # nach oben, senkrecht zu t
    direction_source: str = "vector"


def _unit(x: np.ndarray) -> np.ndarray:
    nrm = float(np.linalg.norm(x))
    if nrm == 0.0:
        raise ValueError("Nullvektor kann nicht normiert werden")
    return x / nrm


def build_frame(meta: Meta, direction_source: str = "vector") -> Frame:
    """Baut das Achsensystem. direction_source: 'vector' (DirectionVector_m) oder
    'angles' (AzimuthAngle_rad/VerticalAngle_rad, höhere Stellenzahl)."""
    c = meta.vec("TrackCenter_m")
    # t: Stationierungsrichtung aus dem Richtungsvektor oder aus Azimut + Längsneigung
    if direction_source == "vector":
        t = _unit(meta.vec("DirectionVector_m"))
    elif direction_source == "angles":
        az, va = meta.f("AzimuthAngle_rad"), meta.f("VerticalAngle_rad")
        t = _unit(np.array([math.sin(az) * math.cos(va), math.cos(az) * math.cos(va), math.sin(va)]))
    else:
        raise ValueError(f"unbekannte direction_source {direction_source!r}")
    n = _unit(np.array([t[1], -t[0], 0.0]))     # waagerecht, 90° rechts von t
    v = _unit(np.cross(n, t))                   # senkrecht auf t und n, zeigt nach oben
    # Plausibilität: n muss von der linken zur rechten Schiene zeigen
    lr = meta.vec("RightRail_m") - meta.vec("LeftRail_m")
    if float(np.dot(n, lr)) <= 0.0:
        raise ValueError(
            "n zeigt nicht von LeftRail zu RightRail (n·(R-L) <= 0) – "
            "Richtungsvektor oder Schienenzuordnung prüfen")
    return Frame(c=c, t=t, n=n, v=v, direction_source=direction_source)


# ----------------------------------------------------------------------------- Transformation
def to_track(frame: Frame, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weltkoordinaten (N,3) -> (s, q, h). c wird zuerst abgezogen."""
    d = np.asarray(pts, dtype=np.float64) - frame.c
    return d @ frame.t, d @ frame.n, d @ frame.v


def rotate_cant(q: np.ndarray, h: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    ca, sa = math.cos(alpha), math.sin(alpha)
    return q * ca + h * sa, -q * sa + h * ca


def transform(frame: Frame, pts: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weltkoordinaten (N,3) -> (QG, HG, s)."""
    s, q, h = to_track(frame, pts)
    qg, hg = rotate_cant(q, h, alpha)
    return qg, hg, s


def to_world(c: np.ndarray, t: np.ndarray, n: np.ndarray, v: np.ndarray, alpha: float,
             qg: np.ndarray, hg: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Umkehrung von transform: (QG, HG, s) -> Weltkoordinaten (N,3)."""
    qg, hg, s = (np.atleast_1d(np.asarray(x, dtype=np.float64)) for x in (qg, hg, s))
    ca, sa = math.cos(alpha), math.sin(alpha)
    q = qg * ca - hg * sa
    h = qg * sa + hg * ca
    return (np.asarray(c, dtype=np.float64) + s[:, None] * np.asarray(t, dtype=np.float64)
            + q[:, None] * np.asarray(n, dtype=np.float64) + h[:, None] * np.asarray(v, dtype=np.float64))


@dataclass
class AlphaResult:
    alpha: float
    source: str
    raw_value: float
    sign: int
    rail_hg_plus: tuple[float, float]
    rail_hg_minus: tuple[float, float]
    note: str = ""


def determine_alpha(meta: Meta, frame: Frame, source: str = "meta", quiet: bool = False) -> AlphaResult:
    """Bestimmt α aus der gewählten Quelle und wählt das Vorzeichen so, dass beide
    Schienenpunkte HG ≈ 0 liefern (rechte Schiene höher -> α > 0 dreht sie nach unten)."""
    # Schienenpunkte ins (noch ungedrehte) Gleissystem: daran wird das Vorzeichen geprüft
    rails = np.vstack([meta.vec("LeftRail_m"), meta.vec("RightRail_m")])
    _, q, h = to_track(frame, rails)
    # Betrag von α aus der gewählten Quelle
    if source == "meta":
        raw = meta.f("InclinationCw_rad")
    elif source == "rails":
        raw = math.atan((h[1] - h[0]) / (q[1] - q[0]))
    elif source == "cant":
        raw = math.asin(meta.f("Cant_m") / meta.f("CantBase_m"))
    else:
        raise ValueError(f"unbekannte alpha-source {source!r}")

    def resid(a: float) -> tuple[float, float]:
        _, hg = rotate_cant(q, h, a)
        return float(hg[0]), float(hg[1])

    # beide Vorzeichen ausprobieren: richtig ist das, bei dem beide Schienen auf HG ≈ 0 landen
    rp, rm = resid(abs(raw)), resid(-abs(raw))
    ep, em = max(map(abs, rp)), max(map(abs, rm))
    note = ""
    if abs(ep - em) < 1e-6:  # Schienen praktisch gleich hoch -> Vorzeichen nicht bestimmbar
        sign = 1 if raw >= 0 else -1
        note = "Schienenhöhen gleich (<1 µm Unterschied) – Vorzeichen aus Quelle übernommen"
    else:
        sign = 1 if ep < em else -1
    alpha = sign * abs(raw)
    (log.debug if quiet else log.info)("α = %+.6f rad (Quelle %s, Rohwert %+.6f, Vorzeichen %+d; |HG|max Schienen: +α %.4f mm, -α %.4f mm)",
             alpha, source, raw, sign, ep * 1e3, em * 1e3)
    return AlphaResult(alpha, source, raw, sign, rp, rm, note)


# ----------------------------------------------------------------------------- Rauschfilter
NOISE_CLASS = 7  # ASPRS "Low Point (Noise)"


def grid_neighbor_counts(x: np.ndarray, y: np.ndarray, cell: float) -> np.ndarray:
    """Anzahl Nachbarpunkte je Punkt in der eigenen und den 8 angrenzenden Rasterzellen
    (Zellgröße = cell), ohne den Punkt selbst.

    Vollständig vektorisiert, O(N log N) über np.unique/searchsorted auf belegten Zellen;
    die 3x3-Nachbarschaft vermeidet die Randeffekte einer reinen Zellbelegung (Quadtree).
    Der Suchbereich deckt einen Kreis mit Radius `cell` vollständig ab (max. ~2,8·cell diagonal).
    """
    if cell <= 0:
        raise ValueError("Zellgröße muss > 0 sein")
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size == 0:
        return np.zeros(0, dtype=np.int64)
    # Idee: Punkte in Zellen einsortieren, je Zelle zählen, dann für jede Zelle die Zählungen der
    # 3x3 Nachbarzellen aufsummieren (Suche der Nachbarzelle per binärer Suche in den sortierten Zellnummern).
    ix = np.floor((x - x.min()) / cell).astype(np.int64) + 1   # +1: Rand für Nachbar -1
    iy = np.floor((y - y.min()) / cell).astype(np.int64) + 1
    w = int(iy.max()) + 2                                         # kein Überlauf iy±1 in Nachbarspalte
    cells, inv, cnt = np.unique(ix * w + iy, return_inverse=True, return_counts=True)
    total = np.zeros(cells.size, dtype=np.int64)
    last = cells.size - 1
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            nb = cells + dx * w + dy
            pos = np.minimum(np.searchsorted(cells, nb), last)
            hit = cells[pos] == nb
            total[hit] += cnt[pos[hit]]
    return total[inv.reshape(-1)] - 1


def grid_noise_mask(x: np.ndarray, y: np.ndarray, cell: float, min_neighbors: int) -> np.ndarray:
    """True = Rauschen (weniger als min_neighbors Nachbarn in der 3x3-Zellnachbarschaft)."""
    return grid_neighbor_counts(x, y, cell) < min_neighbors


# ----------------------------------------------------------------------------- LAZ / Kontrollen
def read_crs(las: Any) -> dict[str, Any]:
    """Koordinatensystem aus dem LAZ-Kopf (nur zur Information im Bericht)."""
    info: dict[str, Any] = {"wkt": None, "epsg": None, "name": None, "vlrs": []}
    for vlr in list(las.header.vlrs) + list(getattr(las, "evlrs", None) or []):
        info["vlrs"].append(f"{vlr.user_id}/{vlr.record_id}: {vlr.description}".strip())
    try:
        crs = las.header.parse_crs()
    except Exception as exc:  # pyproj fehlt oder VLR defekt
        info["error"] = str(exc)
        crs = None
    if crs is not None:
        info["name"] = crs.name
        if crs.is_engineering or crs.name in ("LENGTHUNIT", "unnamed", "unknown"):
            info["name"] = "lokales System (LOCAL_CS/ENGCRS, kein Landeskoordinatensystem hinterlegt)"
        info["epsg"] = crs.to_epsg()
        info["wkt"] = crs.to_wkt()
    return info


def check_bbox(las: Any, c: np.ndarray, margin: float = BBOX_MARGIN_M) -> dict[str, Any]:
    """Liegt der TrackCenter in der Punktwolke? Sonst passen .meta und LAZ nicht zusammen."""
    mins = np.asarray(las.header.mins, dtype=np.float64)
    maxs = np.asarray(las.header.maxs, dtype=np.float64)
    inside = bool(np.all(c >= mins - margin) and np.all(c <= maxs + margin))
    return {"mins": mins.tolist(), "maxs": maxs.tolist(), "track_center": c.tolist(), "inside": inside}


def _check(name: str, value: float, expected: float, tol: float, unit: str) -> dict[str, Any]:
    dev = value - expected
    ok = abs(dev) <= tol
    if not ok:
        log.warning("Kontrolle %s überschritten: %.6f (erwartet %.6f, Abw. %.6f %s, Tol. %g)",
                    name, value, expected, dev, unit, tol)
    return {"name": name, "value": value, "expected": expected, "deviation": dev,
            "tolerance": tol, "unit": unit, "ok": ok}


def validate(meta: Meta, frame: Frame, alpha: float) -> list[dict[str, Any]]:
    """Kontrollen: Schienen müssen nach der Transformation bei QG = ±Spurweite/2, HG = 0, s = 0 liegen."""
    L, R = meta.vec("LeftRail_m"), meta.vec("RightRail_m")
    gauge = meta.f("Gauge_m") if meta.get("Gauge_m") else float(np.linalg.norm(R - L))
    qg, hg, s = transform(frame, np.vstack([L, R]), alpha)
    checks = [
        _check("LeftRail_QG", float(qg[0]), -gauge / 2, TOL_RAIL_M, "m"),
        _check("LeftRail_HG", float(hg[0]), 0.0, TOL_RAIL_M, "m"),
        _check("RightRail_QG", float(qg[1]), gauge / 2, TOL_RAIL_M, "m"),
        _check("RightRail_HG", float(hg[1]), 0.0, TOL_RAIL_M, "m"),
        _check("LeftRail_s", float(s[0]), 0.0, TOL_RAIL_M, "m"),
        _check("RightRail_s", float(s[1]), 0.0, TOL_RAIL_M, "m"),
        _check("Spurweite_|R-L|", float(np.linalg.norm(R - L)), gauge, TOL_GAUGE_M, "m"),
        _check("Rechtwinkligkeit_t·(R-L)", float(np.dot(frame.t, R - L)), 0.0, TOL_PERP_M, "m"),
    ]
    if meta.get("AzimuthAngle_rad"):
        az = math.atan2(frame.t[0], frame.t[1])
        exp = meta.f("AzimuthAngle_rad")
        d = (az - exp + math.pi) % (2 * math.pi) - math.pi  # auf [-π, π) wickeln
        checks.append(_check("Azimut", exp + d, exp, TOL_AZIMUTH_RAD, "rad"))
    return checks


# ----------------------------------------------------------------------------- Writer
def base_name(meta: Meta) -> str:
    """Dateiname-Stamm aller Ausgaben einer Sektion, z. B. 'Gls4_km_26749.600'."""
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in meta.track_name)
    return f"{safe}_{meta.chainage:.3f}"


def header_lines(meta: Meta, alpha: AlphaResult, frame: Frame, laz_path: Path, half_width: float,
                 denoise: str | None = None) -> list[str]:
    lines = [
        f"Gleis: {meta.track_name} ({meta.get('AnalysisName', '')})",
        f"Station: {meta.chainage:.4f} m",
        f"alpha: {alpha.alpha:+.6f} rad ({math.degrees(alpha.alpha):+.5f}°) Quelle={alpha.source} "
        f"Rohwert={alpha.raw_value:+.6f} Vorzeichen={alpha.sign:+d}",
        f"Ursprung (TrackCenter): {frame.c[0]:.4f};{frame.c[1]:.4f};{frame.c[2]:.4f}",
        f"t: {frame.t[0]:.7f};{frame.t[1]:.7f};{frame.t[2]:.7f} (Quelle {frame.direction_source})",
        f"Filter: |s| <= {half_width:.4f} m",
        f"Quelldateien: {meta.source} | {laz_path}",
        "QG nach rechts in Stationierungsrichtung, HG nach oben im gedrehten Gleissystem, s Abstand zur Profilebene",
    ]
    if denoise:
        lines.append(denoise)
    return lines


def write_csv(path: Path, header: list[str], cols: dict[str, np.ndarray]) -> None:
    names = list(cols)
    fmts = []
    for k in names:
        fmts.append("%.4f" if k in ("QG", "HG", "s") else "%d")
    data = np.column_stack([cols[k] for k in names])
    hdr = "\n".join(header) + "\n" + ",".join(names)
    np.savetxt(path, data, delimiter=",", fmt=fmts, header=hdr, comments="# ", encoding="utf-8")


def write_dxf(path: Path, qg: np.ndarray, hg: np.ndarray, rails_qg: np.ndarray, rails_hg: np.ndarray,
              title: str, noise: np.ndarray | None = None, eng: dict[str, Any] | None = None) -> None:
    """2D-DXF in QG/HG: Punkte, Schienen, Ursprung, optional Bezugsprofil und Engstellen-Linien."""
    import ezdxf
    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 6  # Meter
    doc.layers.add("PUNKTE", color=8)
    doc.layers.add("SCHIENEN", color=1)
    doc.layers.add("URSPRUNG", color=5)
    doc.layers.add("TEXT", color=7)
    doc.layers.add("RAUSCHEN", color=30)
    msp = doc.modelspace()
    flags = noise.tolist() if noise is not None else [False] * len(qg)
    for x, y, nz in zip(qg.tolist(), hg.tolist(), flags):
        msp.add_point((x, y), dxfattribs={"layer": "RAUSCHEN" if nz else "PUNKTE"})
    for name, x, y in zip(("L", "R"), rails_qg.tolist(), rails_hg.tolist()):
        msp.add_point((x, y), dxfattribs={"layer": "SCHIENEN"})
        msp.add_circle((x, y), 0.01, dxfattribs={"layer": "SCHIENEN"})
        msp.add_text(name, height=0.03, dxfattribs={"layer": "SCHIENEN"}).set_placement((x, y + 0.03))
    msp.add_point((0.0, 0.0), dxfattribs={"layer": "URSPRUNG"})
    msp.add_line((-0.05, 0), (0.05, 0), dxfattribs={"layer": "URSPRUNG"})
    msp.add_line((0, -0.05), (0, 0.05), dxfattribs={"layer": "URSPRUNG"})
    msp.add_text(title, height=0.05, dxfattribs={"layer": "TEXT"}).set_placement((0.0, -0.3))
    if eng is not None:
        doc.layers.add("PROFIL", color=1, linetype="DASHED" if "DASHED" in doc.linetypes else "Continuous")
        doc.layers.add("ENGSTELLEN", color=30)
        msp.add_lwpolyline([tuple(v) for v in eng["profil"]], close=True, dxfattribs={"layer": "PROFIL"})
        for e in eng["engstellen"]:
            for kette in e.ketten:
                msp.add_lwpolyline([tuple(v) for v in kette.tolist()], dxfattribs={"layer": "ENGSTELLEN"})
                for v in kette.tolist():
                    msp.add_point(tuple(v), dxfattribs={"layer": "ENGSTELLEN"})
            x, y = e.ketten[0][0].tolist() if e.ketten else e.massgebender_punkt
            msp.add_text(f"E{e.nr:02d}", height=0.05, dxfattribs={"layer": "ENGSTELLEN"}).set_placement((x, y))
    doc.saveas(path)


def write_png(path: Path, qg: np.ndarray, hg: np.ndarray, rails_qg: np.ndarray, rails_hg: np.ndarray,
              title: str, rgb: np.ndarray | None = None, noise: np.ndarray | None = None,
              eng: dict[str, Any] | None = None) -> None:
    """Kontrollbild: Punkte (ggf. in RGB), Rauschen, Schienen, Profil, Engstellen."""
    import matplotlib
    matplotlib.use("Agg")                      # ohne Bildschirm zeichnen
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 7), dpi=150)
    keep = np.ones(len(qg), dtype=bool) if noise is None else ~noise
    color: Any = "#5f6b7a" if rgb is None else rgb[keep]
    ax.scatter(qg[keep], hg[keep], s=0.6, c=color, linewidths=0, rasterized=True,
               label=f"Punkte ({int(keep.sum())})")
    if noise is not None and noise.any():
        ax.scatter(qg[noise], hg[noise], s=6, marker="x", c="#e07b00", linewidths=0.6, rasterized=True,
                   label=f"Rauschen ({int(noise.sum())})")
    ax.plot(rails_qg, rails_hg, "o", ms=7, mfc="none", mec="#c0392b", mew=1.6, label="Schienenpunkte L/R")
    for x, y, t in zip(rails_qg, rails_hg, ("L", "R")):
        ax.annotate(t, (x, y), xytext=(4, 6), textcoords="offset points", color="#c0392b")
    ax.plot([0], [0], "+", ms=12, mew=1.6, color="#1f4e8c", label="Ursprung (Gleismitte SOK)")
    if eng is not None:
        P = np.vstack([eng["profil"], eng["profil"][0]])
        ax.plot(P[:, 0], P[:, 1], "--", color="#c0392b", lw=1.0, label="Bezugsprofil")
        palette = ["#e07b00", "#2a9d55", "#8e44ad", "#1f78b4", "#b15928", "#d6336c"]
        for e in eng["engstellen"]:
            col = palette[(e.nr - 1) % len(palette)]
            for i, kette in enumerate(e.ketten):
                ax.plot(kette[:, 0], kette[:, 1], "-o", ms=3, lw=1.2, color=col,
                        label=f"E{e.nr:02d} {e.seite}, {sum(len(k) for k in e.ketten)} Knoten" if i == 0 else None)
    ax.axhline(0, color="#999999", lw=0.5, zorder=0)
    ax.axvline(0, color="#999999", lw=0.5, zorder=0)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("QG [m]  (rechts in Stationierungsrichtung)")
    ax.set_ylabel("HG [m]")
    ax.set_title(title)
    ax.grid(True, lw=0.3, alpha=0.5)
    from matplotlib.lines import Line2D
    handles, labels = ax.get_legend_handles_labels()
    handles[0] = Line2D([], [], ls="none", marker="o", ms=3, color="#5f6b7a")
    ax.legend(handles, labels, loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_laz(path: Path, las: Any, mask: np.ndarray, qg: np.ndarray, hg: np.ndarray, s: np.ndarray,
              noise: np.ndarray | None = None) -> None:
    """LAZ mit X = QG, Y = HG, Z = s und allen übrigen Attributen der Quelle (z. B. für CloudCompare)."""
    import copy
    import laspy
    header = laspy.LasHeader(point_format=copy.deepcopy(las.header.point_format), version=las.header.version)
    header.scales = np.array([0.0001, 0.0001, 0.0001])
    header.offsets = np.array([0.0, 0.0, 0.0])
    out = laspy.LasData(header)
    out.points = laspy.ScaleAwarePointRecord.zeros(int(mask.sum()), header=header)
    for dim in las.point_format.dimension_names:
        if dim in ("X", "Y", "Z"):
            continue
        out[dim] = np.asarray(las[dim])[mask]
    out.x, out.y, out.z = qg, hg, s
    if noise is not None and noise.any():
        cls = np.asarray(out.classification).copy()
        cls[noise] = NOISE_CLASS
        out.classification = cls
    out.write(path)


def write_engstelle_csv(path: Path, meta: Meta, e: Any, eng: dict[str, Any], laz_path: Path) -> None:
    """Knoten eines Engstellen-Objekts (QG/HG im gedrehten Gleissystem, Ursprung SOK Gleismitte)."""
    hdr = [
        f"Gleis: {meta.track_name}",
        f"Station: {meta.chainage:.4f} m",
        f"Engstelle: E{e.nr:02d} ({e.seite})",
        f"Einragtiefe in Bezugsprofil: {e.einragtiefe:.4f} m; Punkte im Profil: {e.punkte_im_profil}",
        f"Maßgebender Punkt (größte Einragtiefe): QG {e.massgebender_punkt[0]:+.4f} HG {e.massgebender_punkt[1]:+.4f}",
        f"Kleinster Seitenabstand zur Gleisachse: {abs(e.kleinster_seitenabstand[0]):.4f} m "
        f"(QG {e.kleinster_seitenabstand[0]:+.4f} HG {e.kleinster_seitenabstand[1]:+.4f})",
        f"Niedrigster Punkt im Profil: QG {e.niedrigster_punkt[0]:+.4f} HG {e.niedrigster_punkt[1]:+.4f}",
        "Bezugsprofil (QG HG): " + "; ".join(f"{a:+.3f} {b:+.3f}" for a, b in eng["profil"]),
        f"Max. Einrastabstand Knoten -> Messpunkt: {e.einrastabstand_max * 1000:.1f} mm",
        f"Quelle: {laz_path}",
    ] + ([f"Hinweis: {e.hinweis}"] if e.hinweis else [])
    ks_all = e.ketten_s or [np.zeros(len(k)) for k in e.ketten]
    rows = [(ki + 1, ni + 1, a, b, sv, meta.chainage + sv) for ki, (k, ks) in enumerate(zip(e.ketten, ks_all))
            for ni, ((a, b), sv) in enumerate(zip(k, ks))]
    data = np.array(rows, dtype=np.float64).reshape(-1, 6)
    np.savetxt(path, data, delimiter=",", fmt=["%d", "%d", "%.4f", "%.4f", "%.4f", "%.4f"],
               header="\n".join(hdr) + "\nKette,Knoten,QG,HG,s,Station", comments="# ", encoding="utf-8")


def write_json(path: Path, report: dict[str, Any]) -> None:
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")


def _json_default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


# ----------------------------------------------------------------------------- Ablauf
# Options: alle Einstellungen eines Laufs (aus Kommandozeile oder GUI).
# SectionResult: Ergebnis einer Sektion (Bericht, Fehler, .lue-Objekte, Messpunkte für den Knoten-Editor).
@dataclass
class Options:
    out_dir: Path
    half_width: float | None = None
    alpha_source: str = "meta"
    direction_source: str = "vector"
    laz_out: bool = False
    write_dxf: bool = True
    write_png: bool = True
    denoise: bool = False
    denoise_cell: float = 0.03
    denoise_min: int = 3
    denoise_drop: bool = False
    engstellen: bool = False
    eng_params: Any = None   # engstellen.EngstellenParams
    eng_modus: str = "schnitt"     # 'schnitt': nur |s| <= eng_schnitt; 'huelle': ganze Sektion
    eng_schnitt: float = 0.25      # halbe Schnittbreite um die Station [m]
    lue_vorlage: Path | None = None  # Vorlage-.lue; ohne Vorlage keine .lue-Ausgabe
    lue_objektart: str | None = None
    kor: bool = True                # engstellen.kor (Standardausgabe der Engstellen)
    kor_s_behalten: bool = False    # Punkte an tatsächlicher Lage statt in der Profilebene (s = 0)
    kor_nur_engstellen: bool = False  # Profile ohne Engstelle weglassen


@dataclass
class SectionResult:
    name: str
    ok: bool
    report: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    lue_objekte: list[Any] = field(default_factory=list)
    eng_punkte: np.ndarray | None = None   # Messpunkte (QG, HG) im Engstellen-Fenster, für den Knoten-Editor
    lue_vorlage: Path | None = None


EDITOR_MAX_PUNKTE = 200_000


def process_pair(meta_path: Path, laz_path: Path, opt: Options) -> SectionResult:
    """Wertet eine Sektion (.meta + .laz) vollständig aus und schreibt alle Ausgaben."""
    import laspy
    # --- 1. Meta lesen, Gleissystem und Überhöhungswinkel bestimmen
    meta = parse_meta(meta_path)
    name = base_name(meta)
    log.info("=== %s  (%s, %s)", name, meta_path.name, laz_path.name)
    frame = build_frame(meta, opt.direction_source)
    alpha = determine_alpha(meta, frame, opt.alpha_source)

    # --- 2. Punktwolke lesen und prüfen, ob sie zur .meta passt
    las = laspy.read(laz_path)
    crs = read_crs(las)
    log.info("CRS: %s (EPSG %s)", crs.get("name") or "nicht im Header", crs.get("epsg"))
    bbox = check_bbox(las, frame.c)
    if not bbox["inside"]:
        raise RuntimeError(
            f"TrackCenter {frame.c.tolist()} liegt nicht in der Bounding Box der Punktwolke "
            f"{bbox['mins']} – {bbox['maxs']}. Vermutlich falsches Koordinatensystem "
            f"(Meta vs. LAZ, z. B. GK4 vs. UTM32) oder falsches Dateipaar.")

    # --- 3. Transformation ins Gleissystem und Filter auf die Sektionslänge |s| <= Halbbreite
    pts = np.column_stack([np.asarray(las.x, dtype=np.float64),
                           np.asarray(las.y, dtype=np.float64),
                           np.asarray(las.z, dtype=np.float64)])
    qg_all, hg_all, s_all = transform(frame, pts, alpha.alpha)
    hw = opt.half_width if opt.half_width is not None else meta.f("SectionLength_m") / 2
    mask = np.abs(s_all) <= hw
    qg, hg, s = qg_all[mask], hg_all[mask], s_all[mask]
    n_total, n_kept = len(pts), int(mask.sum())
    log.info("Punkte gesamt %d, nach Filter |s|<=%.3f m: %d", n_total, hw, n_kept)
    if n_kept == 0:
        log.warning("Keine Punkte nach Filter!")

    # --- 4. optionaler Rauschfilter: Punkte mit zu wenigen Nachbarn markieren oder entfernen
    noise: np.ndarray | None = None
    denoise_info: dict[str, Any] = {"enabled": opt.denoise}
    if "classification" in las.point_format.dimension_names and n_kept:
        cls_in = np.asarray(las.classification)[mask]
        denoise_info["input_class_7_or_18"] = int(np.isin(cls_in, (7, 18)).sum())
    if opt.denoise and n_kept:
        t0 = time.perf_counter()
        counts = grid_neighbor_counts(qg, hg, opt.denoise_cell)
        noise = counts < opt.denoise_min
        dt = time.perf_counter() - t0
        n_noise = int(noise.sum())
        pct = np.percentile(counts, [1, 5, 50]).tolist()
        log.info("Rauschfilter (Raster %.3f m, min. %d Nachbarn): %d von %d Punkten (%.2f %%) als Rauschen, %s, %.3f s",
                 opt.denoise_cell, opt.denoise_min, n_noise, n_kept, 100.0 * n_noise / n_kept,
                 "entfernt" if opt.denoise_drop else f"markiert (Klasse {NOISE_CLASS})", dt)
        denoise_info.update({"cell_m": opt.denoise_cell, "min_neighbors": opt.denoise_min,
                             "mode": "drop" if opt.denoise_drop else "flag", "noise_points": n_noise,
                             "noise_percent": 100.0 * n_noise / n_kept,
                             "neighbor_count_p1_p5_p50": pct, "seconds": dt})
        if opt.denoise_drop:
            idx = np.flatnonzero(mask)
            mask = mask.copy()
            mask[idx[noise]] = False
            qg, hg, s = qg[~noise], hg[~noise], s[~noise]
            noise = None
    n_out = len(qg)

    # --- 5. optionale Engstellen-Erkennung (engstellen.detect) im Schnitt um die Station oder über die Hülle
    eng: dict[str, Any] | None = None
    eng_punkte: np.ndarray | None = None
    if opt.engstellen:
        import engstellen as E
        sel = np.ones(n_out, dtype=bool) if noise is None else ~noise   # Rauschpunkte nicht verwenden
        if opt.eng_modus == "schnitt":
            sel &= np.abs(s) <= opt.eng_schnitt
        elif opt.eng_modus != "huelle":
            raise ValueError(f"unbekannter Engstellen-Modus {opt.eng_modus!r}")
        t0 = time.perf_counter()
        eng = E.detect(qg[sel], hg[sel], opt.eng_params, s=s[sel])
        (fq0, fq1), (fh0, fh1) = eng["fenster"]["QG"], eng["fenster"]["HG"]
        qs, hs = qg[sel], hg[sel]
        win = (qs >= fq0) & (qs <= fq1) & (hs >= fh0) & (hs <= fh1)
        eng_punkte = np.column_stack([qs[win], hs[win]])     # Hintergrund-Punkte für den Knoten-Editor
        if len(eng_punkte) > EDITOR_MAX_PUNKTE:                  # zu viele: zufällige Auswahl (schneller)
            eng_punkte = eng_punkte[np.random.default_rng(0).choice(len(eng_punkte), EDITOR_MAX_PUNKTE,
                                                                    replace=False)]
        eng["modus"] = opt.eng_modus
        eng["schnitt_m"] = opt.eng_schnitt if opt.eng_modus == "schnitt" else None
        log.info("Engstellen (%s): %d Objekt(e) ragen in das Bezugsprofil (%d Objekte im Fenster, %.2f s)",
                 f"Schnitt |s| <= {opt.eng_schnitt:.2f} m" if opt.eng_modus == "schnitt" else "Hülle ganze Sektion",
                 len(eng["engstellen"]), eng["objekte_gesamt"], time.perf_counter() - t0)
        for e in eng["engstellen"]:
            log.info("  E%02d %-12s Seitenabstand %.3f m (HG %+.3f), niedrigster Punkt HG %+.3f, "
                     "Einragtiefe %.3f m, %d Knoten%s",
                     e.nr, e.seite, abs(e.kleinster_seitenabstand[0]), e.kleinster_seitenabstand[1],
                     e.niedrigster_punkt[1], e.einragtiefe, sum(len(k) for k in e.ketten),
                     f"  [{e.hinweis}]" if e.hinweis else "")

    # --- 6. Kontrollen (Schienenlage, Spurweite, Azimut)
    checks = validate(meta, frame, alpha.alpha)
    rails_qg, rails_hg, _ = transform(frame, np.vstack([meta.vec("LeftRail_m"), meta.vec("RightRail_m")]),
                                      alpha.alpha)

    # --- 7. Ausgaben schreiben: CSV (immer), DXF, PNG, LAZ, je Engstelle eine CSV
    opt.out_dir.mkdir(parents=True, exist_ok=True)
    stem = opt.out_dir / name
    hdr = header_lines(meta, alpha, frame, laz_path, hw, (
        f"Rauschfilter: Raster {opt.denoise_cell} m, min. {opt.denoise_min} Nachbarn (3x3 Zellen), "
        f"{denoise_info.get('noise_points', 0)} Punkte {'entfernt' if opt.denoise_drop else 'markiert (Spalte noise)'}"
    ) if opt.denoise else None)
    cols: dict[str, np.ndarray] = {"QG": qg, "HG": hg, "s": s}
    dims = set(las.point_format.dimension_names)
    for d in ("intensity", "classification", "red", "green", "blue"):
        if d in dims:
            cols[d] = np.asarray(las[d])[mask].astype(np.int64)
    if noise is not None:
        cols["noise"] = noise.astype(np.int64)
    outputs = {"csv": f"{stem}.csv"}
    write_csv(Path(outputs["csv"]), hdr, cols)
    title = f"{meta.track_name}  Station {meta.chainage:.3f} m   α={alpha.alpha:+.6f} rad ({alpha.source})"
    if opt.write_dxf:
        outputs["dxf"] = f"{stem}.dxf"
        write_dxf(Path(outputs["dxf"]), qg, hg, rails_qg, rails_hg, title, noise, eng)
    if opt.write_png:
        rgb = None
        if {"red", "green", "blue"} <= dims and n_out:
            rgb = np.column_stack([cols["red"], cols["green"], cols["blue"]]).astype(np.float64)
            mx = rgb.max()
            rgb = rgb / (65535.0 if mx > 255 else 255.0) if mx > 0 else None
        outputs["png"] = f"{stem}.png"
        write_png(Path(outputs["png"]), qg, hg, rails_qg, rails_hg, title, rgb, noise, eng)
    if opt.laz_out:
        outputs["laz"] = f"{stem}_QG_HG_s.laz"
        write_laz(Path(outputs["laz"]), las, mask, qg, hg, s, noise)
    if eng is not None:
        outputs["engstellen"] = []
        for e in eng["engstellen"]:
            fn = Path(f"{stem}_E{e.nr:02d}.csv")
            write_engstelle_csv(fn, meta, e, eng, laz_path)
            outputs["engstellen"].append(str(fn))
    # --- 8. optional .lue je Engstelle (nur mit Vorlage-.lue)
    lue_objekte: list[Any] = []
    if eng is not None and opt.lue_vorlage is not None and eng["engstellen"]:
        import lue as LUE
        vorlage = LUE.LueVorlage.from_file(opt.lue_vorlage)
        half = (meta.f("SectionLength_m") / 2) if meta.get("SectionLength_m") else hw
        outputs["lue"] = []
        for e in eng["engstellen"]:
            if sum(len(k) for k in e.ketten) < 2:
                log.warning("E%02d: weniger als 2 Knoten, keine .lue", e.nr)
                continue
            obj = LUE.objekt_aus_engstelle(meta, frame, e, half, opt.lue_objektart)
            fn = Path(f"{stem}_E{e.nr:02d}.lue")
            LUE.write_lue(fn, [obj], vorlage)
            lue_objekte.append(obj)
            outputs["lue"].append(str(fn))
            for hinweis in obj.hinweise:
                log.warning("E%02d: %s", e.nr, hinweis)

    # --- 9. JSON-Bericht mit allen Zwischenergebnissen (Grundlage für GUI, Editor, .kor)
    all_ok = all(c["ok"] for c in checks)
    report = {
        "name": name,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": {"meta": str(meta_path), "laz": str(laz_path)},
        "meta": meta.raw,
        "track": meta.track_name,
        "station_m": meta.chainage,
        "frame": {"origin": frame.c, "t": frame.t, "n": frame.n, "v": frame.v,
                  "direction_source": frame.direction_source},
        "alpha": {"value_rad": alpha.alpha, "value_deg": math.degrees(alpha.alpha), "source": alpha.source,
                  "raw_value_rad": alpha.raw_value, "sign": alpha.sign,
                  "rail_HG_with_plus_alpha": alpha.rail_hg_plus, "rail_HG_with_minus_alpha": alpha.rail_hg_minus,
                  "alternatives_rad": _alpha_alternatives(meta, frame), "note": alpha.note},
        "filter": {"half_width_m": hw, "points_total": n_total, "points_kept": n_kept, "points_output": n_out,
                   "s_range_all": [float(s_all.min()), float(s_all.max())] if n_total else None},
        "denoise": denoise_info,
        "engstellen": None if eng is None else {
            "fenster": eng["fenster"], "profil": eng["profil"], "punkte_fenster": eng["punkte_fenster"],
            "objekte_gesamt": eng["objekte_gesamt"],
            "modus": eng["modus"], "schnitt_m": eng["schnitt_m"],
            "parameter": {k: v for k, v in vars(opt.eng_params).items() if k != "profile"},
            "objekte": [e.to_dict() for e in eng["engstellen"]]},
        "rails_transformed": {"left": {"QG": rails_qg[0], "HG": rails_hg[0]},
                              "right": {"QG": rails_qg[1], "HG": rails_hg[1]}},
        "crs": crs,
        "bbox": bbox,
        "checks": checks,
        "all_checks_ok": all_ok,
        "outputs": outputs,
    }
    write_json(Path(f"{stem}.json"), report)
    report["outputs"]["json"] = f"{stem}.json"
    log.info("Kontrollen: %s", "alle OK" if all_ok else "WARNUNGEN – siehe Bericht")
    return SectionResult(name, all_ok, report, lue_objekte=lue_objekte, eng_punkte=eng_punkte,
                         lue_vorlage=opt.lue_vorlage)


def _alpha_alternatives(meta: Meta, frame: Frame) -> dict[str, float | None]:
    """α aus allen drei Quellen (nur zum Vergleich im Bericht)."""
    out: dict[str, float | None] = {}
    for src in ("meta", "rails", "cant"):
        try:
            out[src] = determine_alpha(meta, frame, src, quiet=True).alpha
        except (KeyError, ValueError, ZeroDivisionError):
            out[src] = None
    return out


def collect_pairs(inputs: list[Path]) -> list[tuple[Path, Path]]:
    """Akzeptiert Ordner, .meta- oder .laz-Dateien; liefert (meta, laz)-Paare."""
    pairs: list[tuple[Path, Path]] = []
    seen: set[Path] = set()
    for inp in inputs:
        metas = sorted(inp.glob("*.meta")) if inp.is_dir() else [inp.with_suffix(".meta")]
        for m in metas:
            if m in seen:
                continue
            seen.add(m)
            laz = next((m.with_suffix(e) for e in (".laz", ".LAZ", ".las", ".LAS") if m.with_suffix(e).exists()),
                       None)
            if not m.exists():
                log.error("Meta-Datei fehlt: %s", m)
            elif laz is None:
                log.error("Keine LAZ zu %s gefunden", m)
            else:
                pairs.append((m, laz))
    return pairs


def write_summary(results: list[SectionResult], out_dir: Path) -> list[dict[str, Any]]:
    """Kurzfassung aller Querschnitte als zusammenfassung.json; wird von CLI und GUI genutzt."""
    summary = [{"name": r.name, "ok": r.ok, "error": r.error,
                "station": r.report.get("station_m"), "alpha": r.report.get("alpha", {}).get("value_rad"),
                "points": r.report.get("filter", {}).get("points_output"),
                "noise": r.report.get("denoise", {}).get("noise_points"),
                "engstellen": len((r.report.get("engstellen") or {}).get("objekte", []))
                if r.report.get("engstellen") else None,
                "failed_checks": [c["name"] for c in r.report.get("checks", []) if not c["ok"]]}
               for r in results]
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "zusammenfassung.json", {"sections": summary})
    return summary


KOR_NAME = "engstellen.kor"


def write_kor_gesamt(results: list[SectionResult], out_dir: Path, opt: Options) -> Path | None:
    """Alle ausgewerteten Profile eines Laufs als .kor (Profil k -> Punktnummern k·1000 …)."""
    reps = [r.report for r in results if not r.error and r.report.get("engstellen") is not None]
    if not opt.kor or not reps:
        return None
    import kor as KOR
    fn = out_dir / KOR_NAME
    n = KOR.write_kor(fn, reps, opt.kor_nur_engstellen, opt.kor_s_behalten)
    log.info(".kor mit %d Profil(en): %s", n, fn)
    return fn


def write_lue_gesamt(results: list[SectionResult], out_dir: Path, vorlage: Path | None) -> Path | None:
    """Alle Engstellen eines Laufs in einer .lue (Objekt-Nr. fortlaufend, wie im DB-Beispiel)."""
    objs = [o for r in results for o in r.lue_objekte]
    fn = out_dir / "engstellen_gesamt.lue"
    if vorlage is None:
        return None
    if not objs:
        if fn.exists():                       # keine Engstelle (mehr): veraltete Gesamtdatei entfernen
            fn.unlink()
            log.info("Keine Engstellen – %s entfernt", fn)
        return None
    import lue as LUE
    LUE.write_lue(fn, objs, LUE.LueVorlage.from_file(vorlage))
    log.info("Gesamt-.lue mit %d Engstelle(n): %s", len(objs), fn)
    return fn


def main(argv: list[str] | None = None) -> int:
    """Kommandozeile: Argumente lesen -> Options -> alle Paare auswerten."""
    ap = parser()
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(levelname)-7s %(message)s")
    for lib in ("matplotlib", "ezdxf"):
        logging.getLogger(lib).setLevel(logging.WARNING)
    opt = optionen(a)
    return _main(a, opt)


def parser(add_help: bool = True) -> argparse.ArgumentParser:
    """Kommandozeile von verebnen.py (auch Basis für ki.py)."""
    ap = argparse.ArgumentParser(description="Gleisquerschnitt (LAZ + .meta) in QG/HG verebnen", add_help=add_help)
    ap.add_argument("inputs", nargs="+", type=Path, help="Ordner, .meta- oder .laz-Dateien")
    ap.add_argument("-o", "--out", type=Path, default=Path("ausgabe"), help="Ausgabeordner")
    ap.add_argument("--half-width", type=float, default=None,
                    help="Filter |s| <= Wert [m] (Standard: SectionLength_m/2)")
    ap.add_argument("--alpha-source", choices=("meta", "rails", "cant"), default="meta",
                    help="Quelle des Überhöhungswinkels (Standard: InclinationCw_rad)")
    ap.add_argument("--direction-source", choices=("vector", "angles"), default="vector",
                    help="t aus DirectionVector_m (Standard) oder aus Azimut/Längsneigung")
    ap.add_argument("--laz-out", action="store_true", help="zusätzlich LAZ mit X=QG, Y=HG, Z=s schreiben")
    ap.add_argument("--denoise", action="store_true",
                    help="Rasterfilter in QG/HG: vereinzelte Punkte als Rauschen markieren (Klasse 7, Spalte noise)")
    ap.add_argument("--denoise-cell", type=float, default=0.03,
                    help="Zellgröße des Rasterfilters [m] (Standard 0.03)")
    ap.add_argument("--denoise-min", type=int, default=3,
                    help="Mindestanzahl Nachbarn in der 3x3-Zellnachbarschaft (Standard 3)")
    ap.add_argument("--denoise-drop", action="store_true",
                    help="Rauschpunkte entfernen statt markieren (impliziert --denoise)")
    ap.add_argument("--engstellen", action="store_true",
                    help="Engstellen erkennen: jedes Objekt, das in das Bezugsprofil einragt, mit Knoten ausgeben")
    ap.add_argument("--profil", type=Path, default=None,
                    help="Bezugsprofil als Polygon-Datei (je Zeile 'QG HG'); Standard: Rechteck aus den folgenden Werten")
    ap.add_argument("--profil-halbbreite", type=float, default=2.60, help="Rechteckprofil |QG| [m] (Standard 2.60)")
    ap.add_argument("--profil-hmin", type=float, default=0.00,
                    help="Profil-Unterkante HG außerhalb des Gleisbereichs [m] (Standard 0.00 = SOK)")
    ap.add_argument("--profil-gleis-halbbreite", type=float, default=1.00,
                    help="Gleisbereich |QG| < Wert mit eigener Unterkante [m] (Standard 1.00)")
    ap.add_argument("--profil-hmin-gleis", type=float, default=0.05,
                    help="Profil-Unterkante im Gleisbereich [m], blendet Schienen aus (Standard 0.05)")
    ap.add_argument("--profil-hmax", type=float, default=5.00, help="Rechteckprofil Oberkante HG [m] (Standard 5.00)")
    ap.add_argument("--eng-zelle", type=float, default=0.01, help="Rasterweite Engstellen [m] (Standard 0.01)")
    ap.add_argument("--eng-modus", choices=("schnitt", "huelle"), default="schnitt",
                    help="schnitt: Kante im Schnitt an der Station (Standard); huelle: Hülle über die ganze Sektion")
    ap.add_argument("--eng-schnitt", type=float, default=0.25,
                    help="halbe Schnittbreite um die Station für --eng-modus schnitt [m] (Standard 0.25)")
    ap.add_argument("--eng-dichte", type=float, default=0.05,
                    help="Streupunkte mit weniger Nachbarn als dieser Anteil des Medians ignorieren (Standard 0.05)")
    ap.add_argument("--lue-vorlage", type=Path, default=None,
                    help="Vorlage-.lue (DB-Format); damit wird je Engstelle eine .lue und eine Gesamt-.lue geschrieben")
    ap.add_argument("--no-kor", action="store_true", help="keine engstellen.kor schreiben")
    ap.add_argument("--kor-s-behalten", action="store_true",
                    help=".kor: Punkte an ihrer tatsächlichen Lage statt in der Profilebene (s = 0)")
    ap.add_argument("--kor-nur-engstellen", action="store_true", help=".kor: Profile ohne Engstelle weglassen")
    ap.add_argument("--lue-objektart", default=None, help="Objektart im .lue-Kopf (Standard: aus der Vorlage)")
    ap.add_argument("--eng-vereinfachung", type=float, default=0.03,
                    help="Generalisierung: Linie darf so weit vor der Kante liegen, einspringende Ecken [m] (Standard 0.03)")
    ap.add_argument("--eng-vereinfachung-gleis", type=float, default=None,
                    help="Generalisierung: Linie darf so weit hinter vorstehenden Punkten liegen, macht die Engstelle kleiner [m] (Standard 0,7 x Rasterweite)")
    ap.add_argument("--eng-alle-kanten", action="store_true",
                    help="auch verdeckte Kanten (Rückseiten, Hohlräume) zeichnen; Standard: nur vom Gleis sichtbare")
    ap.add_argument("--eng-luecke", type=float, default=0.03,
                    help="Lücken bis zu diesem Radius schließen [m] (Standard 0.03)")
    ap.add_argument("--eng-ki", type=Path, default=None, metavar="MODELL.pt",
                    help="KI-Modell (aus ki.py train): filtert Personen, Bewuchs usw. vor der Kantenbildung")
    ap.add_argument("--eng-ki-schwelle", type=float, default=0.5,
                    help="KI: Mindestwahrscheinlichkeit einer Kantenzelle (Standard 0.5)")
    ap.add_argument("--no-dxf", action="store_true")
    ap.add_argument("--no-png", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    return ap


def optionen(a: argparse.Namespace) -> Options:
    """Argumente der Kommandozeile in ein Options-Objekt übersetzen (Gegenstück zu gui.build_options)."""
    opt = Options(out_dir=a.out, half_width=a.half_width, alpha_source=a.alpha_source,
                  direction_source=a.direction_source, laz_out=a.laz_out,
                  write_dxf=not a.no_dxf, write_png=not a.no_png,
                  denoise=a.denoise or a.denoise_drop, denoise_cell=a.denoise_cell,
                  denoise_min=a.denoise_min, denoise_drop=a.denoise_drop, engstellen=a.engstellen)
    if a.engstellen:
        import engstellen as E
        prof = E.load_profile(str(a.profil)) if a.profil else E.rect_profile(
            a.profil_halbbreite, a.profil_hmin, a.profil_hmax, a.profil_gleis_halbbreite, a.profil_hmin_gleis)
        opt.eng_modus, opt.eng_schnitt = a.eng_modus, a.eng_schnitt
        opt.lue_vorlage, opt.lue_objektart = a.lue_vorlage, a.lue_objektart
        opt.kor, opt.kor_s_behalten, opt.kor_nur_engstellen = not a.no_kor, a.kor_s_behalten, a.kor_nur_engstellen
        opt.eng_params = E.EngstellenParams(profile=prof, cell=a.eng_zelle, simplify=a.eng_vereinfachung,
                                            min_dichte_rel=a.eng_dichte,
                                            simplify_gleisseite=a.eng_vereinfachung_gleis,
                                            nur_sichtbar=not a.eng_alle_kanten,
                                            close_r=a.eng_luecke,
                                            ki_modell=str(a.eng_ki) if a.eng_ki else None,
                                            ki_schwelle=a.eng_ki_schwelle)
    return opt


def _main(a: argparse.Namespace, opt: Options) -> int:
    """Alle Paare auswerten, Sammeldateien schreiben, Übersicht auf der Konsole ausgeben.
    Rückgabe 0 = alles ohne Fehler, 1 = mindestens eine Sektion mit Fehler, 2 = nichts gefunden."""
    pairs = collect_pairs(a.inputs)
    if not pairs:
        log.error("Keine verarbeitbaren .meta/.laz-Paare gefunden")
        return 2
    results: list[SectionResult] = []
    for m, l in pairs:                                    # Fehler einer Sektion stoppt die anderen nicht
        try:
            results.append(process_pair(m, l, opt))
        except Exception as exc:
            log.error("%s: %s", m.name, exc)
            results.append(SectionResult(m.stem, False, error=str(exc)))

    summary = write_summary(results, opt.out_dir)
    write_lue_gesamt(results, opt.out_dir, opt.lue_vorlage)
    write_kor_gesamt(results, opt.out_dir, opt)
    print(f"\n{'Querschnitt':<28}{'Punkte':>9}  {'α [rad]':>10}  {'Engst.':>6}  Status")
    for s in summary:
        status = "FEHLER: " + s["error"] if s["error"] else ("OK" if s["ok"] else "WARNUNG " + ",".join(s["failed_checks"]))
        pts = s["points"] if s["points"] is not None else "-"
        alpha = f"{s['alpha']:+.6f}" if s["alpha"] is not None else "-"
        eng_n = s["engstellen"] if s["engstellen"] is not None else "-"
        print(f"{s['name']:<28}{pts:>9}  {alpha:>10}  {eng_n:>6}  {status}")
    return 0 if all(r.error is None for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
