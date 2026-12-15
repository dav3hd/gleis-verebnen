#!/usr/bin/env python3
"""Erzeugt synthetische Demodaten (.meta + .laz) aus der Beispiel-Meta – nur für Tests/Demo."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

from verebnen import Meta, build_frame, determine_alpha, parse_meta

EXAMPLE_META = """\
AnalysisName=Gleis_4
TrackName=Gls4_km
ReferenceGauge_m=1.4350
CantBase_m=1.5000
Chainage_m=26749.5999
SectionLength_m=3.0000
Gauge_m=1.4363
Cant_m=0.0004
InclinationCw_rad=0.000237
LeftRail_m=4477050.0589;5703146.5821;96.8936
TrackCenter_m=4477050.5056;5703147.1444;96.8938
RightRail_m=4477050.9523;5703147.7068;96.8939
AzimuthAngle_rad=-0.899466        # von Nord (Y) im Uhrzeigersinn
VerticalAngle_rad=0.000532        # Längsneigung
DirectionVector_m=-0.7830;0.6220;0.0005
"""


def profile_points(rng: np.random.Generator, n_long: int = 60) -> np.ndarray:
    """Synthetisches Profil in (QG, HG) – Gleissystem; liefert (N,2)."""
    pts = []
    # Schienenköpfe (SOK bei HG=0, 72 mm breit, außen an ±Gauge/2)
    for side in (-1, 1):
        x0 = side * 0.71815
        q = x0 + side * rng.uniform(0, 0.072, 400)
        pts.append(np.column_stack([q, rng.normal(0, 0.001, 400)]))
        # Schienensteg/-fuß
        pts.append(np.column_stack([x0 + side * 0.036 + rng.normal(0, 0.004, 300), rng.uniform(-0.172, 0, 300)]))
    # Schwelle Oberkante
    q = rng.uniform(-1.3, 1.3, 2000)
    pts.append(np.column_stack([q, -0.172 + rng.normal(0, 0.002, q.size)]))
    # Schotter mit Böschung 1:1.5
    q = rng.uniform(-4.5, 4.5, 4000)
    h = np.where(np.abs(q) < 1.6, -0.18, -0.18 - (np.abs(q) - 1.6) / 1.5)
    pts.append(np.column_stack([q, h + rng.normal(0, 0.01, q.size)]))
    return np.vstack(pts)


def make(out_dir: Path, name: str = "Gls4_26749.600", meta_text: str = EXAMPLE_META,
         seed: int = 1, crs_epsg: int | None = 31468, noise_points: int = 0,
         mast: bool = False) -> tuple[Path, Path]:
    """noise_points: zusätzliche, zufällig verstreute Einzelpunkte oberhalb des Gleises
    (QG ±4 m, HG 0.3–3 m, s ±2 m) zum Testen des Rauschfilters.
    mast: Mast rechts (Vorderkante QG +2,30 m, 15 cm tief, HG −0,2…6,0 m) mit Ausleger zum Gleis
    (Unterkante HG 4,50 m, bis QG +2,00 m) – ragt in das Profil ±2,60 m ein."""
    import laspy
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / f"{name}.meta"
    meta_path.write_text(meta_text, encoding="utf-8")
    meta = parse_meta(meta_path)
    fr = build_frame(meta)
    alpha = determine_alpha(meta, fr, "rails", quiet=True).alpha
    rng = np.random.default_rng(seed)
    prof = profile_points(rng)
    if noise_points:
        prof = np.vstack([prof, np.column_stack([rng.uniform(-4, 4, noise_points),
                                                 rng.uniform(0.3, 3.0, noise_points)])])
    # über 4 m entlang der Achse verteilen (Filter schneidet auf ±1.5 m)
    s = rng.uniform(-2.0, 2.0, len(prof))
    if mast:
        n = 60000
        mq = np.concatenate([np.full(n // 2, 2.30), rng.uniform(2.30, 2.45, n // 4), rng.uniform(2.00, 2.30, n // 4)])
        mh = np.concatenate([rng.uniform(-0.2, 6.0, n // 2), rng.uniform(-0.2, 6.0, n // 4), rng.uniform(4.50, 4.70, n // 4)])
        mh[-n // 4:][: n // 8] = 4.50                       # Ausleger-Unterkante dicht belegt
        prof = np.vstack([prof, np.column_stack([mq + rng.normal(0, 0.002, n), mh])])
        s = np.concatenate([s, rng.uniform(-0.15, 0.15, n)])
    qg, hg = prof[:, 0], prof[:, 1]
    ca, sa = math.cos(alpha), math.sin(alpha)
    q, h = qg * ca - hg * sa, qg * sa + hg * ca  # inverse Drehung
    xyz = fr.c + np.outer(s, fr.t) + np.outer(q, fr.n) + np.outer(h, fr.v)

    header = laspy.LasHeader(point_format=3, version="1.4")
    header.scales = np.array([0.0001, 0.0001, 0.0001])
    header.offsets = np.floor(xyz.min(axis=0))
    if crs_epsg:
        import pyproj
        header.add_crs(pyproj.CRS.from_epsg(crs_epsg))
    las = laspy.LasData(header)
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    las.intensity = rng.integers(100, 4000, len(xyz)).astype(np.uint16)
    las.classification = np.where(hg > -0.175, 10, 2).astype(np.uint8)
    las.red = las.green = las.blue = rng.integers(20000, 50000, len(xyz)).astype(np.uint16)
    laz_path = out_dir / f"{name}.laz"
    las.write(laz_path)
    return meta_path, laz_path


if __name__ == "__main__":
    d = Path(sys.argv[1] if len(sys.argv) > 1 else "demo_daten")
    print(make(d, noise_points=60))
    # zweiter Querschnitt für den Batch-Modus (gleiche Geometrie, andere Station/Name)
    print(make(d, "Gls4_26752.600", EXAMPLE_META.replace("26749.5999", "26752.6000"), seed=2, noise_points=60))
