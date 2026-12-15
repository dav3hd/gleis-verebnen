"""Engstellen-Erkennung im verebneten Gleisquerschnitt (QG/HG).

Eine Engstelle ist jedes einzelne Objekt, das mit mindestens einem Messpunkt in das
Bezugsprofil (Standard: Rechteck |QG| <= 2,60 m, 0,05 m < HG <= 5,00 m, d. h. Profil + 10 cm)
einragt. Für jedes Objekt werden die Knoten seiner dem Gleis zugewandten Kante ausgegeben.

Verfahren:
  1. Belegungsraster (Zellgröße `cell`) im Analysefenster = Profil + Rand.
  2. Lücken schließen (morphologisches Closing, Radius `close_r`), Objekte = Zusammenhangskomponenten.
  3. Freien Raum vom Gleis aus fluten; Konturen des freien Raums (außen + Löcher) = Hüllkurve.
  4. Konturen mit Douglas-Peucker vereinfachen; Eckpunkte dem nächstgelegenen Objekt zuordnen,
     Punkte am Fensterrand verwerfen; Ketten je Objekt bilden.
  5. Knoten auf den nächsten Messpunkt des Objekts einrasten (messgenau statt rastergenau).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


def rect_profile(half_width: float = 2.60, h_min: float = 0.05, h_max: float = 5.00) -> np.ndarray:
    """Rechteckiges Bezugsprofil als geschlossenes Polygon (QG, HG), gegen den Uhrzeigersinn."""
    return np.array([[-half_width, h_min], [half_width, h_min], [half_width, h_max],
                     [-half_width, h_max]], dtype=np.float64)


def load_profile(path: str) -> np.ndarray:
    """Profilpolygon aus Textdatei: je Zeile 'QG HG' oder 'QG;HG' oder 'QG,HG', '#' = Kommentar."""
    rows = []
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.replace(";", " ").replace(",", " ").split()
            rows.append((float(parts[0]), float(parts[1])))
    poly = np.array(rows, dtype=np.float64)
    if len(poly) < 3:
        raise ValueError(f"Profil {path}: mindestens 3 Punkte nötig")
    return poly


@dataclass
class EngstellenParams:
    profile: np.ndarray = field(default_factory=rect_profile)
    margin: float = 0.40       # Analysefenster = Profil-Bounding-Box + Rand (seitlich und oben)
    cell: float = 0.01         # Rasterweite [m]
    min_pts: int = 2           # Mindestpunkte je belegter Zelle
    close_r: float = 0.03      # Lücken schließen bis zu diesem Radius [m]
    min_obj_pts: int = 20      # kleinere Objekte gelten als Rest-Rauschen
    simplify: float = 0.01     # Douglas-Peucker-Toleranz [m]
    snap_max: float = 0.03     # max. Einrastabstand Knoten -> Messpunkt [m]


@dataclass
class Engstelle:
    nr: int
    seite: str                         # links / rechts / überspannend
    punkte: int                        # Messpunkte des Objekts im Analysefenster
    punkte_im_profil: int
    einragtiefe: float                 # max. Eindringtiefe in das Bezugsprofil [m]
    massgebender_punkt: tuple[float, float]  # Punkt mit der größten Einragtiefe (bei Gleichstand kleinstes |QG|)
    kleinster_seitenabstand: tuple[float, float]  # Punkt im Profil mit kleinstem |QG|
    niedrigster_punkt: tuple[float, float]        # Punkt im Profil mit kleinster HG
    bbox: tuple[float, float, float, float]  # QG min, HG min, QG max, HG max
    ketten: list[np.ndarray]           # Knotenketten (QG, HG) der gleiszugewandten Kante
    einrastabstand_max: float
    hinweis: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"nr": self.nr, "seite": self.seite, "punkte": self.punkte,
                "punkte_im_profil": self.punkte_im_profil, "einragtiefe_m": self.einragtiefe,
                "massgebender_punkt": {"QG": self.massgebender_punkt[0], "HG": self.massgebender_punkt[1]},
                "kleinster_seitenabstand": {"QG": self.kleinster_seitenabstand[0],
                                            "HG": self.kleinster_seitenabstand[1],
                                            "abstand_gleisachse_m": abs(self.kleinster_seitenabstand[0])},
                "niedrigster_punkt": {"QG": self.niedrigster_punkt[0], "HG": self.niedrigster_punkt[1]},
                "bbox": dict(zip(("QG_min", "HG_min", "QG_max", "HG_max"), self.bbox)),
                "knoten": [[{"QG": float(a), "HG": float(b)} for a, b in k] for k in self.ketten],
                "anzahl_knoten": int(sum(len(k) for k in self.ketten)),
                "einrastabstand_max_m": self.einrastabstand_max, "hinweis": self.hinweis}


def _inside_depth(pts: np.ndarray, poly: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(inside-Maske, Abstand zum Polygonrand) je Punkt."""
    from matplotlib.path import Path as MPath
    inside = MPath(poly).contains_points(pts)
    a, b = poly, np.roll(poly, -1, axis=0)
    ab = b - a
    t = np.clip(((pts[:, None, :] - a) * ab).sum(-1) / (ab * ab).sum(-1), 0, 1)
    proj = a + t[..., None] * ab
    dist = np.sqrt(((pts[:, None, :] - proj) ** 2).sum(-1)).min(axis=1)
    return inside, dist


def detect(qg: np.ndarray, hg: np.ndarray, p: EngstellenParams | None = None) -> dict[str, Any]:
    """Erkennt Engstellen. Rückgabe: {'engstellen': [Engstelle], 'fenster': ..., 'objekte_gesamt': n, ...}"""
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from skimage import measure

    p = p or EngstellenParams()
    poly = np.asarray(p.profile, dtype=np.float64)
    q0 = min(poly[:, 0].min(), 0.0) - p.margin
    q1 = max(poly[:, 0].max(), 0.0) + p.margin
    h0 = poly[:, 1].min()                      # Unterkante bleibt Profil-Unterkante (Gleis ausblenden)
    h1 = poly[:, 1].max() + p.margin
    qg = np.asarray(qg, dtype=np.float64)
    hg = np.asarray(hg, dtype=np.float64)
    w = (qg >= q0) & (qg < q1) & (hg > h0) & (hg < h1)
    q, h = qg[w], hg[w]
    result: dict[str, Any] = {"fenster": {"QG": [q0, q1], "HG": [h0, h1]}, "profil": poly.tolist(),
                              "punkte_fenster": int(w.sum()), "engstellen": [], "objekte_gesamt": 0}
    if q.size == 0:
        return result

    c = p.cell
    nx, ny = int(np.ceil((q1 - q0) / c)), int(np.ceil((h1 - h0) / c))
    ix = np.clip(((q - q0) / c).astype(np.int64), 0, nx - 1)
    iy = np.clip(((h - h0) / c).astype(np.int64), 0, ny - 1)
    cnt = np.zeros((ny, nx), np.int64)
    np.add.at(cnt, (iy, ix), 1)
    occ = cnt >= p.min_pts
    r = max(1, int(round(p.close_r / c)))
    disk = np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r
    occ_c = ndimage.binary_closing(np.pad(occ, r), disk)[r:-r, r:-r] | occ

    lab, nobj = ndimage.label(occ_c, structure=np.ones((3, 3)))
    pt_lab = lab[iy, ix]
    obj_npts = np.bincount(pt_lab, minlength=nobj + 1)
    small = np.flatnonzero(obj_npts < p.min_obj_pts)
    small = small[small > 0]
    if small.size:
        occ_c[np.isin(lab, small)] = False
        lab[np.isin(lab, small)] = 0
        pt_lab = lab[iy, ix]
    result["objekte_gesamt"] = int(len(np.unique(lab)) - 1)

    # freier Raum, der mit dem Gleis zusammenhängt
    fl, _ = ndimage.label(~occ_c)
    col = int(np.clip((0.0 - q0) / c, 0, nx - 1))
    seed = next((fl[j, col] for j in range(ny) if fl[j, col]), 0)
    F = fl == seed if seed else np.zeros_like(occ_c)

    # nächstes Objekt je Zelle (für Zuordnung der Konturpunkte)
    dist_cells, (ni, nj) = ndimage.distance_transform_edt(lab == 0, return_indices=True)
    near_lab = lab[ni, nj]

    chains: dict[int, list[np.ndarray]] = {}
    Fp = np.pad(F, 1)
    for cont in measure.find_contours(Fp.astype(float), 0.5):
        if len(cont) < 4:
            continue
        poly_c = measure.approximate_polygon(cont, tolerance=p.simplify / c)
        rows = np.clip(np.round(poly_c[:, 0] - 1).astype(int), 0, ny - 1)
        cols = np.clip(np.round(poly_c[:, 1] - 1).astype(int), 0, nx - 1)
        labs = np.where(dist_cells[rows, cols] <= 1.5, near_lab[rows, cols], 0)
        pq = (poly_c[:, 1] - 1 + 0.5) * c + q0
        ph = (poly_c[:, 0] - 1 + 0.5) * c + h0
        # geschlossene Kontur: so drehen, dass sie an einem Wechsel beginnt
        if len(labs) > 1 and labs[0] == labs[-1]:
            labs, pq, ph = labs[:-1], pq[:-1], ph[:-1]
            change = np.flatnonzero(labs != np.roll(labs, 1))
            if change.size:
                k = change[0]
                labs, pq, ph = np.roll(labs, -k), np.roll(pq, -k), np.roll(ph, -k)
            elif labs[0]:  # ganze Kontur gehört einem Objekt (freistehend) -> schließen
                labs, pq, ph = np.append(labs, labs[0]), np.append(pq, pq[0]), np.append(ph, ph[0])
        start = 0
        for i in range(1, len(labs) + 1):
            if i == len(labs) or labs[i] != labs[start]:
                if labs[start] and i - start >= 1:
                    chains.setdefault(int(labs[start]), []).append(np.column_stack([pq[start:i], ph[start:i]]))
                start = i

    pts_xy = np.column_stack([q, h])
    inside, depth = _inside_depth(pts_xy, poly)
    out: list[Engstelle] = []
    for k in range(1, nobj + 1):
        sel = pt_lab == k
        if not sel.any():
            continue
        ins = sel & inside
        if not ins.any():
            continue  # Objekt ragt nicht in das Profil -> keine Engstelle
        oq, oh = q[sel], h[sel]
        sub = cKDTree(pts_xy[sel])
        snapped, dmax, hinweis = [], 0.0, ""
        for ch in chains.get(k, []):
            d, j = sub.query(ch)
            keep = d <= p.snap_max
            dmax = max(dmax, float(d[keep].max())) if keep.any() else dmax
            snapped.append(np.column_stack([oq[j[keep]], oh[j[keep]]]))
        snapped = [s for s in snapped if len(s)]
        if not snapped:
            hinweis = "keine gleiszugewandte Kante sichtbar (verdeckt); Knoten = Objektumriss"
            m = np.pad(lab == k, 1)
            cont = max(measure.find_contours(m.astype(float), 0.5), key=len)
            pc = measure.approximate_polygon(cont, tolerance=p.simplify / c)
            pc_q = (pc[:, 1] - 1 + 0.5) * c + q0
            pc_h = (pc[:, 0] - 1 + 0.5) * c + h0
            d, j = sub.query(np.column_stack([pc_q, pc_h]))
            snapped = [np.column_stack([oq[j], oh[j]])]
            dmax = float(d.max())
        iq, ih, idep = q[ins], h[ins], depth[ins]
        cand = np.flatnonzero(idep >= idep.max() - 0.001)
        n_idx = int(cand[np.argmin(np.abs(iq[cand]))])
        seite = "überspannend" if oq.min() < 0 < oq.max() and oq.max() - oq.min() > 1.0 else (
            "links" if np.median(oq) < 0 else "rechts")
        out.append(Engstelle(
            nr=0, seite=seite, punkte=int(sel.sum()), punkte_im_profil=int(ins.sum()),
            einragtiefe=float(idep.max()), massgebender_punkt=(float(iq[n_idx]), float(ih[n_idx])),
            kleinster_seitenabstand=(float(iq[np.argmin(np.abs(iq))]), float(ih[np.argmin(np.abs(iq))])),
            niedrigster_punkt=(float(iq[np.argmin(ih)]), float(ih[np.argmin(ih)])),
            bbox=(float(oq.min()), float(oh.min()), float(oq.max()), float(oh.max())),
            ketten=[np.round(s, 4) for s in snapped], einrastabstand_max=dmax, hinweis=hinweis))
    # Nummerierung: links nach rechts, dann von unten nach oben
    out.sort(key=lambda e: (e.bbox[0], e.bbox[1]))
    for i, e in enumerate(out, 1):
        e.nr = i
    result["engstellen"] = out
    return result
