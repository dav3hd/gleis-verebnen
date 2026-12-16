"""Rastermerkmale und Trainingsdaten für die KI-gestützte Engstellen-Erkennung (ohne PyTorch).

Das Modell entscheidet je belegter Rasterzelle, ob sie zur gleiszugewandten Kante einer Engstelle gehört
(1) oder ignoriert werden soll (0: Person, Bewuchs, Rauschen, Rückseiten, Innenräume). Aus den behaltenen
Zellen erzeugt engstellen.detect wie bisher Kontur, Vereinfachung und Knoten.

Die Merkmale werden in Training und Anwendung mit derselben Funktion `merkmale` berechnet.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

MERKMALE_VERSION = 1
KANAELE = ("dichte", "belegt", "frei_vom_gleis", "im_profil", "qg", "hg", "s_mittel", "s_streuung")


@dataclass
class Raster:
    q0: float
    h0: float
    c: float
    cnt: np.ndarray        # Punkte je Zelle (ny, nx)
    occ: np.ndarray        # belegt (nach Lückenschluss)
    s_sum: np.ndarray
    s_sq: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return self.cnt.shape

    def zellmitten(self) -> tuple[np.ndarray, np.ndarray]:
        ny, nx = self.shape
        return self.q0 + (np.arange(nx) + 0.5) * self.c, self.h0 + (np.arange(ny) + 0.5) * self.c


def frei_vom_gleis(occ: np.ndarray, q0: float, c: float) -> np.ndarray:
    """Freie Zellen, die mit der Gleisachse (QG = 0) zusammenhängen."""
    from scipy import ndimage
    ny, nx = occ.shape
    fl, _ = ndimage.label(~occ)
    col = int(np.clip((0.0 - q0) / c, 0, nx - 1))
    seed = next((fl[j, col] for j in range(ny) if fl[j, col]), 0)
    return fl == seed if seed else np.zeros_like(occ)


def im_profil(poly: np.ndarray, r: Raster) -> np.ndarray:
    from matplotlib.path import Path as MPath
    qm, hm = r.zellmitten()
    Q, H = np.meshgrid(qm, hm)
    return MPath(poly).contains_points(np.column_stack([Q.ravel(), H.ravel()])).reshape(r.shape)


def merkmale(r: Raster, poly: np.ndarray) -> np.ndarray:
    """Merkmalsstapel (Kanäle, ny, nx) als float32, Kanäle siehe KANAELE."""
    ny, nx = r.shape
    qm, hm = r.zellmitten()
    n = np.maximum(r.cnt, 1)
    s_m = r.s_sum / n
    s_sd = np.sqrt(np.maximum(r.s_sq / n - s_m ** 2, 0.0))
    leer = r.cnt == 0
    s_m[leer] = 0.0
    s_sd[leer] = 0.0
    x = np.empty((len(KANAELE), ny, nx), np.float32)
    x[0] = np.log1p(r.cnt) / 4.0
    x[1] = r.occ
    x[2] = frei_vom_gleis(r.occ, r.q0, r.c)
    x[3] = im_profil(np.asarray(poly, float), r)
    x[4] = (qm / 3.0)[None, :]
    x[5] = (hm / 5.0)[:, None]
    x[6] = np.clip(s_m / 0.25, -4, 4)
    x[7] = np.clip(s_sd / 0.25, 0, 4)
    return x


def wirkbereich(r: Raster, poly: np.ndarray, rand: float = 0.10) -> np.ndarray:
    """Zellen im Profil plus `rand`: nur hier lernt und filtert das Modell (Referenzen enden am Profil)."""
    from scipy import ndimage
    k = max(1, int(round(rand / r.c)))
    return ndimage.binary_dilation(im_profil(np.asarray(poly, float), r), structure=np.ones((3, 3), bool),
                                   iterations=k)


# ---------------------------------------------------------------------------------------------- Zielmaske
def _abstand_zu_strecken(px: np.ndarray, py: np.ndarray, segs: np.ndarray) -> np.ndarray:
    """Kleinster Abstand der Punkte (px, py) zu den Strecken segs (k, 4: x0 y0 x1 y1)."""
    d = np.full(px.shape, np.inf)
    for x0, y0, x1, y1 in segs:
        dx, dy = x1 - x0, y1 - y0
        L2 = dx * dx + dy * dy
        t = np.zeros_like(px) if L2 == 0 else np.clip(((px - x0) * dx + (py - y0) * dy) / L2, 0, 1)
        d = np.minimum(d, np.hypot(px - (x0 + t * dx), py - (y0 + t * dy)))
    return d


def strecken(polylinien: list[tuple[np.ndarray, list[tuple[int, int]]]]) -> np.ndarray:
    """[(Knoten (n,2) QG/HG, Kanten 0-basiert)] -> Strecken (k, 4)."""
    out = []
    for kn, ka in polylinien:
        kn = np.asarray(kn, float)
        if len(kn) == 1:
            out.append([*kn[0], *kn[0]])
        out += [[*kn[a], *kn[b]] for a, b in ka]
    return np.asarray(out, float).reshape(-1, 4)


def zielmaske(r: Raster, polylinien: list[tuple[np.ndarray, list[tuple[int, int]]]],
              band: float = 0.04) -> np.ndarray:
    """1 = belegte Zelle höchstens `band` von einer Referenz-Kante entfernt, sonst 0."""
    segs = strecken(polylinien)
    y = np.zeros(r.shape, np.float32)
    if not len(segs):
        return y
    jj, ii = np.nonzero(r.occ)
    qm, hm = r.zellmitten()
    d = _abstand_zu_strecken(qm[ii], hm[jj], segs)
    y[jj[d <= band], ii[d <= band]] = 1.0
    return y


# ---------------------------------------------------------------------------------------------- Referenzen
def referenz_aus_lue(pfad: Path, station: float, halbe_laenge: float) -> list[tuple[np.ndarray, list]]:
    """Polylinien (QG/HG) aller .lue-Objekte, deren Knoten-km in der Sektion liegen."""
    import lue as L
    kn = L.read_lue_knoten(pfad)
    ka = L.read_lue_kanten(pfad)
    out = []
    for nr, punkte in kn.items():
        km = np.array([p[2] for p in punkte])
        if not np.all(np.abs(km - station) <= halbe_laenge + 0.01):
            continue
        kanten = [(a - 1, b - 1) for a, b in ka.get(nr, [])] or [(i, i + 1) for i in range(len(punkte) - 1)]
        out.append((np.array([[p[0], p[1]] for p in punkte]), kanten))
    return out


def referenz_aus_bericht(pfad: Path, nur_bearbeitet: bool = True) -> list[tuple[np.ndarray, list]]:
    """Polylinien aus einem JSON-Bericht von verebnen.py; standardmäßig nur im Editor bearbeitete Engstellen."""
    rep = json.loads(Path(pfad).read_text(encoding="utf-8"))
    out = []
    for o in (rep.get("engstellen") or {}).get("objekte", []):
        if "knoten_bearbeitet" in o:
            kn = np.array([[k["QG"], k["HG"]] for k in o["knoten_bearbeitet"]])
            out.append((kn, [(a - 1, b - 1) for a, b in o["kanten_bearbeitet"]]))
        elif not nur_bearbeitet:
            for kette in o["knoten"]:
                kn = np.array([[k["QG"], k["HG"]] for k in kette])
                out.append((kn, [(i, i + 1) for i in range(len(kn) - 1)]))
    return out


def bericht_bearbeitet(pfad: Path) -> bool:
    rep = json.loads(Path(pfad).read_text(encoding="utf-8"))
    return any("knoten_bearbeitet" in o for o in (rep.get("engstellen") or {}).get("objekte", []))


# ---------------------------------------------------------------------------------------------- Sektionen
def lade_sektion(meta_path: Path, laz_path: Path, opt: Any) -> dict[str, Any]:
    """Punkte einer Sektion wie in verebnen.process_pair vor der Engstellen-Erkennung (QG, HG, s, Station)."""
    import laspy

    import verebnen as V
    meta = V.parse_meta(meta_path)
    frame = V.build_frame(meta, opt.direction_source)
    alpha = V.determine_alpha(meta, frame, opt.alpha_source, quiet=True)
    las = laspy.read(laz_path)
    pts = np.column_stack([np.asarray(las.x, float), np.asarray(las.y, float), np.asarray(las.z, float)])
    qg, hg, s = V.transform(frame, pts, alpha.alpha)
    hw = opt.half_width if opt.half_width is not None else meta.f("SectionLength_m") / 2
    m = np.abs(s) <= hw
    qg, hg, s = qg[m], hg[m], s[m]
    if opt.denoise and len(qg):
        keep = V.grid_neighbor_counts(qg, hg, opt.denoise_cell) >= opt.denoise_min
        qg, hg, s = qg[keep], hg[keep], s[keep]
    if opt.eng_modus == "schnitt":
        m = np.abs(s) <= opt.eng_schnitt
        qg, hg, s = qg[m], hg[m], s[m]
    return {"name": V.base_name(meta), "station": float(meta.chainage), "halbe_laenge": float(hw),
            "qg": qg, "hg": hg, "s": s}


def beispiel(qg: np.ndarray, hg: np.ndarray, s: np.ndarray, p: Any,
             polylinien: list[tuple[np.ndarray, list]], band: float = 0.04) -> dict[str, np.ndarray]:
    """Ein Trainingsbeispiel: Merkmale x, Ziel y und Gewichtsmaske w (nur belegte Zellen zählen)."""
    import engstellen as E
    r = E.raster(qg, hg, p, s)
    if r is None:
        raise ValueError("keine Punkte im Engstellen-Fenster")
    x = merkmale(r, p.profile)
    y = zielmaske(r, polylinien, band)
    w = r.occ & wirkbereich(r, p.profile)
    return {"x": x.astype(np.float16), "y": y.astype(np.uint8), "w": w.astype(np.uint8),
            "fenster": np.array([r.q0, r.h0, r.c])}
