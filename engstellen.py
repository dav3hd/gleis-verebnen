"""Engstellen-Erkennung im verebneten Gleisquerschnitt (QG/HG).

Eine Engstelle ist jedes einzelne Objekt, das mit mindestens einem Messpunkt in das
Bezugsprofil (Standard: Rechteck |QG| <= 2,60 m, 0,05 m < HG <= 5,00 m, d. h. Profil + 10 cm)
einragt. Für jedes Objekt werden die Knoten seiner dem Gleis zugewandten Kante ausgegeben.

Verfahren (Funktion `detect`):
  1. Fenster = Profil + Rand; vereinzelte Streupunkte relativ zur Dichte ausblenden (`min_dichte_rel`).
  2. Belegungsraster (Zellgröße `cell`, belegt ab `min_pts` Punkten), Lücken schließen (morphologisches
     Closing, Radius `close_r`). Objekte = zusammenhängende belegte Zellen, zu kleine = Rauschen.
  3. Freien Raum vom Gleis aus fluten (Startpunkt Gleisachse QG = 0). Optional nur, was von der Achse aus
     waagerecht sichtbar ist (`nur_sichtbar`): Rückseiten und Hohlräume fallen weg.
  4. Kontur des freien Raums (Marching Squares) = gleiszugewandte Kante; Stücke dem angrenzenden Objekt
     zuordnen; jedes Stück mit dem einseitigen Douglas-Peucker vereinfachen (`simplify_one_sided`).
  5. Knoten auf den nächsten Messpunkt des Objekts einrasten (messgenau statt rastergenau, übernimmt s).
  6. Ketten auf das Bezugsprofil zuschneiden; Objekte, die nicht einragen, verwerfen; Kennwerte je Objekt.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


def rect_profile(half_width: float = 2.60, h_min: float = 0.00, h_max: float = 5.00,
                 gleis_halbbreite: float = 1.00, h_min_gleis: float | None = 0.05) -> np.ndarray:
    """Bezugsprofil als geschlossenes Polygon (QG, HG), gegen den Uhrzeigersinn.

    Rechteck |QG| <= half_width, h_min < HG <= h_max. Im Gleisbereich |QG| < gleis_halbbreite liegt die
    Unterkante bei h_min_gleis (Schienen und Kleineisen ausblenden), außerhalb bei h_min (z. B. SOK, damit
    Bahnsteigkanten ab SOK erfasst werden). h_min_gleis=None oder <= h_min ergibt ein reines Rechteck."""
    if h_min_gleis is None or h_min_gleis <= h_min or gleis_halbbreite <= 0 or gleis_halbbreite >= half_width:
        return np.array([[-half_width, h_min], [half_width, h_min], [half_width, h_max],
                         [-half_width, h_max]], dtype=np.float64)
    g = gleis_halbbreite
    return np.array([[-half_width, h_min], [-g, h_min], [-g, h_min_gleis], [g, h_min_gleis], [g, h_min],
                     [half_width, h_min], [half_width, h_max], [-half_width, h_max]], dtype=np.float64)


def load_profile(path: str) -> np.ndarray:
    """Profilpolygon aus Textdatei: je Zeile 'QG HG' oder 'QG;HG' oder 'QG,HG', '#' = Kommentar."""
    rows = []
    from verebnen import lies_text
    for line in lies_text(path).splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.replace(";", " ").replace(",", " ").split()
        rows.append((float(parts[0]), float(parts[1])))
    poly = np.array(rows, dtype=np.float64)
    if len(poly) < 3:
        raise ValueError(f"Profil {path}: mindestens 3 Punkte nötig")
    return poly


# Alle Stellschrauben der Erkennung (GUI-Reiter „Engstellen“ bzw. --eng-… in der Kommandozeile)
@dataclass
class EngstellenParams:
    profile: np.ndarray = field(default_factory=rect_profile)
    margin: float = 0.40       # Analysefenster = Profil-Bounding-Box + Rand (seitlich und oben)
    cell: float = 0.01         # Rasterweite [m]
    min_pts: int = 2           # Mindestpunkte je belegter Zelle
    close_r: float = 0.03      # Lücken schließen bis zu diesem Radius [m]
    min_obj_pts: int = 20      # kleinere Objekte gelten als Rest-Rauschen
    simplify: float = 0.03     # Generalisierung: Linie darf so weit VOR der Kante liegen (einspringende Ecken) [m]
    simplify_gleisseite: float | None = None  # Linie darf so weit HINTER vorstehenden Punkten liegen [m]; None = 0,7 · cell
    snap_max: float = 0.03     # max. Einrastabstand Knoten -> Messpunkt [m]
    min_einragtiefe: float = 0.01   # Objekte, die weniger tief einragen, sind keine Engstelle [m]
    min_dichte_rel: float = 0.05    # Punkte mit weniger Nachbarn als dieser Anteil des Medians ignorieren
    nur_sichtbar: bool = True       # nur von der Gleisachse aus (waagerecht) sichtbare Kanten
    sicht_von_oben: bool = False    # zusätzlich von oben senkrecht sichtbare Kanten zulassen
    zuschneiden: bool = True   # Knotenketten auf das Bezugsprofil zuschneiden
    ki_modell: str | None = None    # optional: trainiertes Modell (.pt), filtert die belegten Zellen vorab
    ki_schwelle: float = 0.5        # Zellen mit Wahrscheinlichkeit >= Schwelle gelten als Engstellen-Kante
    ki_band: float = 0.05           # behaltene Zellen: bis zu diesem Abstand [m] um die erkannten Kantenzellen


# Ergebnis je erkanntem Objekt; to_dict() liefert den Eintrag im JSON-Bericht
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
    ketten_s: list[np.ndarray] = field(default_factory=list)  # s je Knoten (Abstand zur Profilebene) [m]

    def to_dict(self) -> dict[str, Any]:
        return {"nr": self.nr, "seite": self.seite, "punkte": self.punkte,
                "punkte_im_profil": self.punkte_im_profil, "einragtiefe_m": self.einragtiefe,
                "massgebender_punkt": {"QG": self.massgebender_punkt[0], "HG": self.massgebender_punkt[1]},
                "kleinster_seitenabstand": {"QG": self.kleinster_seitenabstand[0],
                                            "HG": self.kleinster_seitenabstand[1],
                                            "abstand_gleisachse_m": abs(self.kleinster_seitenabstand[0])},
                "niedrigster_punkt": {"QG": self.niedrigster_punkt[0], "HG": self.niedrigster_punkt[1]},
                "bbox": dict(zip(("QG_min", "HG_min", "QG_max", "HG_max"), self.bbox)),
                "knoten": [[{"QG": float(a), "HG": float(b), "s": float(c)}
                            for (a, b), c in zip(k, ks if len(ks) == len(k) else np.zeros(len(k)))]
                           for k, ks in zip(self.ketten, self.ketten_s or [np.zeros(len(k)) for k in self.ketten])],
                "anzahl_knoten": int(sum(len(k) for k in self.ketten)),
                "einrastabstand_max_m": self.einrastabstand_max, "hinweis": self.hinweis}


def _inside_depth(pts: np.ndarray, poly: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(inside-Maske, Abstand zum Polygonrand) je Punkt."""
    from matplotlib.path import Path as MPath
    inside = MPath(poly).contains_points(pts)                 # Punkt-im-Polygon-Test
    # Abstand jedes Punkts zu jeder Polygonkante (Lotfußpunkt auf die Strecke begrenzt), davon das Minimum
    a, b = poly, np.roll(poly, -1, axis=0)
    ab = b - a
    t = np.clip(((pts[:, None, :] - a) * ab).sum(-1) / (ab * ab).sum(-1), 0, 1)
    proj = a + t[..., None] * ab
    dist = np.sqrt(((pts[:, None, :] - proj) ** 2).sum(-1)).min(axis=1)
    return inside, dist


def simplify_one_sided(pts: np.ndarray, free: np.ndarray, tol: float, eps: float) -> np.ndarray:
    """Douglas-Peucker mit unterschiedlicher Toleranz je Seite (Koordinaten in Rasterzellen, Zeile/Spalte).

    Ein weggelassener Konturpunkt darf höchstens `eps` auf der freien Seite (Gleisseite) und höchstens `tol`
    auf der Objektseite der vereinfachten Linie liegen. Die Linie liegt also höchstens `eps` hinter der echten
    Kante (zum Gleis vorspringende Ecken werden kaum gekappt) und höchstens `tol` davor (einspringende Ecken werden
    abgeschnitten). Mit kleinem `eps` liegt sie praktisch nie hinter der echten Kante,
    d. h. eine Engstelle wird durch die Generalisierung nicht kleiner. Rückgabe: Indizes der Knoten."""
    n = len(pts)
    if n <= 2:
        return np.arange(n)
    # freie Seite bestimmen: links (+1) oder rechts (-1) der Laufrichtung
    seg = np.diff(pts, axis=0)
    ln = np.hypot(seg[:, 0], seg[:, 1])
    ok = ln > 1e-9
    mid = (pts[:-1] + pts[1:])[ok] / 2
    nrm = np.column_stack([-seg[ok, 1], seg[ok, 0]]) / ln[ok, None]          # Linksnormale
    probe = np.round(mid + 0.8 * nrm).astype(int)
    probe[:, 0] = np.clip(probe[:, 0], 0, free.shape[0] - 1)
    probe[:, 1] = np.clip(probe[:, 1], 0, free.shape[1] - 1)
    sigma = 1.0 if free[probe[:, 0], probe[:, 1]].mean() >= 0.5 else -1.0
    # Douglas-Peucker ohne Rekursion: Abschnitte (a, b) auf einem Stapel abarbeiten
    keep = np.zeros(n, dtype=bool)
    keep[[0, -1]] = True                                  # Anfang und Ende bleiben immer
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        A, B = pts[a], pts[b]
        ab = B - A
        L = float(np.hypot(*ab))
        P = pts[a + 1:b]
        if L < 1e-9:
            d = np.hypot(*(P - A).T)
            viol = d - tol
        else:
            d = (ab[0] * (P[:, 1] - A[1]) - ab[1] * (P[:, 0] - A[0])) / L   # >0: links
            sd = sigma * d                                                 # >0: zur freien Seite
            # Überschreitung: auf der freien Seite zählt eps (streng), auf der Objektseite tol (großzügig)
            viol = np.maximum(sd - eps, -sd - tol)
        i = int(np.argmax(viol))
        if viol[i] > 0:                                   # schlimmster Punkt zu weit weg -> Knoten, teilen
            m = a + 1 + i
            keep[m] = True
            stack += [(a, m), (m, b)]
    return np.flatnonzero(keep)


def clip_to_polygon(chain: np.ndarray, svals: np.ndarray, poly: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Schneidet eine Knotenkette auf das Polygon zu; an Austrittsstellen wird der Schnittpunkt mit dem
    Profilrand als Knoten eingefügt (s linear interpoliert). Ergebnis: Liste von Teilketten (QG/HG, s)."""
    from matplotlib.path import Path as MPath
    path = MPath(poly)
    inside = path.contains_points(chain, radius=1e-9) | path.contains_points(chain, radius=-1e-9)
    edges = list(zip(poly, np.roll(poly, -1, axis=0)))

    def cross(p0: np.ndarray, p1: np.ndarray) -> float | None:
        best = None
        for e0, e1 in edges:
            r, s_ = p1 - p0, e1 - e0
            den = r[0] * s_[1] - r[1] * s_[0]
            if abs(den) < 1e-12:
                continue
            t = ((e0[0] - p0[0]) * s_[1] - (e0[1] - p0[1]) * s_[0]) / den
            u = ((e0[0] - p0[0]) * r[1] - (e0[1] - p0[1]) * r[0]) / den
            if 0 <= t <= 1 and 0 <= u <= 1 and (best is None or t < best):
                best = t
        return best

    # Kette durchlaufen; bei jedem Wechsel innen/außen den Schnittpunkt mit dem Profilrand einfügen
    parts: list[tuple[list, list]] = []
    cur_p: list = []
    cur_s: list = []
    for i in range(len(chain)):
        if i > 0 and inside[i] != inside[i - 1]:
            p0, p1 = chain[i - 1], chain[i]
            t = cross(p0, p1) if inside[i - 1] else cross(p1, p0)
            if t is not None:
                if inside[i - 1]:      # Austritt
                    cur_p.append(p0 + t * (p1 - p0))
                    cur_s.append(svals[i - 1] + t * (svals[i] - svals[i - 1]))
                else:                  # Eintritt (t von p1 aus gemessen)
                    cur_p.append(p1 + t * (p0 - p1))
                    cur_s.append(svals[i] + t * (svals[i - 1] - svals[i]))
            if inside[i - 1] and cur_p:
                parts.append((cur_p, cur_s))
                cur_p, cur_s = [], []
        if inside[i]:
            cur_p.append(chain[i])
            cur_s.append(svals[i])
    if cur_p:
        parts.append((cur_p, cur_s))
    return [(np.array(pp), np.array(ss)) for pp, ss in parts if len(pp) >= 2]


def _raster_intern(qg: np.ndarray, hg: np.ndarray, p: EngstellenParams, s: np.ndarray | None) -> dict[str, Any]:
    """Fenster, Dichtefilter und Belegungsraster (gemeinsam für Erkennung und KI-Merkmale)."""
    from scipy import ndimage

    # Fenster = Profil + Rand; nur Punkte darin werden betrachtet
    poly = np.asarray(p.profile, dtype=np.float64)
    q0 = min(poly[:, 0].min(), 0.0) - p.margin
    q1 = max(poly[:, 0].max(), 0.0) + p.margin
    h0 = poly[:, 1].min()                      # Unterkante bleibt Profil-Unterkante (Gleis ausblenden)
    h1 = poly[:, 1].max() + p.margin
    qg = np.asarray(qg, dtype=np.float64)
    hg = np.asarray(hg, dtype=np.float64)
    w = (qg >= q0) & (qg < q1) & (hg > h0) & (hg < h1)
    sv = np.asarray(s, dtype=np.float64)[w] if s is not None else np.zeros(int(w.sum()))
    q, h = qg[w], hg[w]
    if p.min_dichte_rel > 0 and q.size:
        # vereinzelte Streupunkte (Bewuchs, Mischpixel) relativ zur lokalen Dichte ausblenden
        from verebnen import grid_neighbor_counts
        nb = grid_neighbor_counts(q, h, 0.02)
        dense = nb >= p.min_dichte_rel * float(np.median(nb))
        q, h, sv = q[dense], h[dense], sv[dense]
    d: dict[str, Any] = {"poly": poly, "q0": q0, "q1": q1, "h0": h0, "h1": h1, "n_fenster": int(w.sum()),
                         "q": q, "h": h, "sv": sv, "raster": None}
    if q.size == 0:
        return d
    # Punkte auf Rasterzellen verteilen: Anzahl je Zelle und Summen von s / s² (für die KI-Merkmale)
    c = p.cell
    nx, ny = int(np.ceil((q1 - q0) / c)), int(np.ceil((h1 - h0) / c))
    ix = np.clip(((q - q0) / c).astype(np.int64), 0, nx - 1)
    iy = np.clip(((h - h0) / c).astype(np.int64), 0, ny - 1)
    cnt = np.zeros((ny, nx), np.int64)
    np.add.at(cnt, (iy, ix), 1)
    s_sum = np.zeros((ny, nx))
    s_sq = np.zeros((ny, nx))
    np.add.at(s_sum, (iy, ix), sv)
    np.add.at(s_sq, (iy, ix), sv * sv)
    occ = cnt >= p.min_pts                     # belegt = mindestens min_pts Punkte in der Zelle
    # Lückenschluss (closing mit Kreisscheibe Radius close_r): kleine Löcher im Objekt füllen
    r = max(1, int(round(p.close_r / c)))
    disk = np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r
    occ_c = ndimage.binary_closing(np.pad(occ, r), disk)[r:-r, r:-r] | occ
    from ki_merkmale import Raster
    d.update(ix=ix, iy=iy, nx=nx, ny=ny, raster=Raster(q0, h0, c, cnt, occ_c, s_sum, s_sq))
    return d


def raster(qg: np.ndarray, hg: np.ndarray, p: EngstellenParams | None = None,
           s: np.ndarray | None = None):
    """Belegungsraster wie in detect (ki_merkmale.Raster) oder None ohne Punkte im Fenster."""
    return _raster_intern(qg, hg, p or EngstellenParams(), s)["raster"]


def detect(qg: np.ndarray, hg: np.ndarray, p: EngstellenParams | None = None,
           s: np.ndarray | None = None) -> dict[str, Any]:
    """Erkennt Engstellen. s (optional): Abstand der Punkte zur Profilebene, wird je Knoten übernommen.
    Rückgabe: {'engstellen': [Engstelle], 'fenster': ..., 'objekte_gesamt': n, ...}"""
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from skimage import measure

    p = p or EngstellenParams()
    d = _raster_intern(qg, hg, p, s)                     # Schritt 1-2: Fenster, Dichtefilter, Raster
    poly, q0, q1, h0, h1 = d["poly"], d["q0"], d["q1"], d["h0"], d["h1"]
    q, h, sv = d["q"], d["h"], d["sv"]
    result: dict[str, Any] = {"fenster": {"QG": [q0, q1], "HG": [h0, h1]}, "profil": poly.tolist(),
                              "punkte_fenster": d["n_fenster"], "engstellen": [], "objekte_gesamt": 0}
    if d["raster"] is None:
        return result
    c, nx, ny, ix, iy = p.cell, d["nx"], d["ny"], d["ix"], d["iy"]
    occ_c = d["raster"].occ
    if p.ki_modell:
        # KI: nur belegte Zellen behalten, die das Modell als Engstellen-Kante einstuft (plus Band)
        import ki_modell
        prob = ki_modell.vorhersage(p.ki_modell, d["raster"], poly)
        # Zellen ab Schwelle, um ki_band aufgeweitet (damit Kantenzellen-Nachbarn nicht abreißen)
        k = max(1, int(round(p.ki_band / c)))
        behalten = ndimage.binary_dilation(prob >= p.ki_schwelle, structure=np.ones((3, 3), bool), iterations=k)
        from ki_merkmale import wirkbereich
        behalten |= ~wirkbereich(d["raster"], poly)        # außerhalb Profil + 10 cm filtert das Modell nicht
        result["ki"] = {"modell": str(p.ki_modell), "zellen_belegt": int(occ_c.sum()),
                        "zellen_behalten": int((occ_c & behalten).sum())}
        occ_c = occ_c & behalten

    lab, nobj = ndimage.label(occ_c, structure=np.ones((3, 3)))
    pt_lab = lab[iy, ix]                                  # Objektnummer je Messpunkt (0 = kein Objekt)
    obj_npts = np.bincount(pt_lab, minlength=nobj + 1)    # Punkte je Objekt; zu kleine Objekte entfernen
    small = np.flatnonzero(obj_npts < p.min_obj_pts)
    small = small[small > 0]
    if small.size:
        occ_c[np.isin(lab, small)] = False
        lab[np.isin(lab, small)] = 0
        pt_lab = lab[iy, ix]
    result["objekte_gesamt"] = int(len(np.unique(lab)) - 1)

    # --- Fluten: freier Raum, der mit dem Gleis zusammenhängt (Start in der Spalte QG = 0, unterste freie Zelle)
    fl, _ = ndimage.label(~occ_c)
    col = int(np.clip((0.0 - q0) / c, 0, nx - 1))
    seed = next((fl[j, col] for j in range(ny) if fl[j, col]), 0)
    F = fl == seed if seed else np.zeros_like(occ_c)
    if p.nur_sichtbar and seed:
        # Schattenbereiche (Rückseiten, Hohlräume) gehören nicht zur Lichtraumkante: frei zählt nur, was von der
        # Gleisachse aus waagerecht oder von oben senkrecht ohne Hindernis erreichbar ist.
        # waagerechte Sichtstrahlen: frei, solange in der Zeile zwischen Achse und Zelle nichts belegt ist
        vis = np.zeros_like(occ_c)
        vis[:, col:] = np.cumsum(occ_c[:, col:], axis=1) == 0
        vis[:, :col + 1] |= (np.cumsum(occ_c[:, :col + 1][:, ::-1], axis=1) == 0)[:, ::-1]
        if p.sicht_von_oben:
            vis |= (np.cumsum(occ_c[::-1], axis=0) == 0)[::-1]
        # Toleranz für raue Kanten: freier Raum bis ~3 cm Weg (nur durch freie Zellen) hinter Sichtbarem zählt mit
        k = max(2, int(round(0.03 / c)))
        vis = ndimage.binary_dilation(F & vis, structure=np.ones((3, 3), bool), iterations=k, mask=F)
        fv, _ = ndimage.label(F & vis)
        sv_ = next((fv[j, col] for j in range(ny) if fv[j, col]), 0)
        if sv_:
            F = fv == sv_

    # --- Kontur: nächstes Objekt je Zelle (für Zuordnung der Konturpunkte)
    dist_cells, (ni, nj) = ndimage.distance_transform_edt(lab == 0, return_indices=True)
    near_lab = lab[ni, nj]

    chains: dict[int, list[np.ndarray]] = {}
    Fp = np.pad(F, 1)                                     # Rand, damit Konturen am Fensterrand geschlossen sind
    # Toleranzen in Rasterzellen: eps = hinter der Kante (streng), tol = vor der Kante (großzügig)
    eps = (p.simplify_gleisseite if p.simplify_gleisseite is not None else 0.7 * c) / c
    tol = max(p.simplify / c, eps)
    # Marching Squares: Grenzlinie des freien Raums (Wert 0,5 zwischen frei = 1 und belegt = 0)
    for cont in measure.find_contours(Fp.astype(float), 0.5):
        if len(cont) < 4:
            continue
        rows = np.clip(np.round(cont[:, 0] - 1).astype(int), 0, ny - 1)
        cols = np.clip(np.round(cont[:, 1] - 1).astype(int), 0, nx - 1)
        # Objekt je Konturpunkt (0 = grenzt an kein Objekt, z. B. Fensterrand)
        labs = np.where(dist_cells[rows, cols] <= 1.5, near_lab[rows, cols], 0)
        closed = len(cont) > 2 and np.allclose(cont[0], cont[-1])
        if closed:
            cont, labs = cont[:-1], labs[:-1]
            change = np.flatnonzero(labs != np.roll(labs, 1))
            if change.size:
                k0 = change[0]
                cont, labs = np.roll(cont, -k0, axis=0), np.roll(labs, -k0)
            elif labs[0]:  # ganze Kontur gehört einem Objekt (freistehend) -> schließen
                cont, labs = np.vstack([cont, cont[:1]]), np.append(labs, labs[0])
        # Kontur in Stücke gleicher Objektnummer zerlegen, jedes Stück vereinfachen und in Meter umrechnen
        start = 0
        for i in range(1, len(labs) + 1):
            if i == len(labs) or labs[i] != labs[start]:
                if labs[start] and i - start >= 2:
                    run = cont[start:i]
                    idx = simplify_one_sided(run, Fp, tol, eps)
                    g = run[idx]
                    chains.setdefault(int(labs[start]), []).append(
                        np.column_stack([(g[:, 1] - 1 + 0.5) * c + q0, (g[:, 0] - 1 + 0.5) * c + h0]))
                start = i

    # --- je Objekt: einragend? Knoten einrasten, zuschneiden, Kennwerte
    pts_xy = np.column_stack([q, h])
    inside, depth = _inside_depth(pts_xy, poly)           # im Profil? Abstand zum Profilrand = Einragtiefe
    out: list[Engstelle] = []
    for k in range(1, nobj + 1):
        sel = pt_lab == k
        if not sel.any():
            continue
        ins = sel & inside
        if not ins.any():
            continue  # Objekt ragt nicht in das Profil -> keine Engstelle
        if float(depth[ins].max()) < p.min_einragtiefe:
            continue  # ragt nur unwesentlich ein (Rand-Rauschen)
        oq, oh, os_ = q[sel], h[sel], sv[sel]
        sub = cKDTree(pts_xy[sel])                        # Suchbaum über die Messpunkte dieses Objekts
        snapped, snapped_s, dmax, hinweis = [], [], 0.0, ""
        # Einrasten: jeder Knoten auf den nächsten Messpunkt (max. snap_max), übernimmt dessen s
        for ch in chains.get(k, []):
            d, j = sub.query(ch)
            keep = d <= p.snap_max
            dmax = max(dmax, float(d[keep].max())) if keep.any() else dmax
            snapped.append(np.column_stack([oq[j[keep]], oh[j[keep]]]))
            snapped_s.append(os_[j[keep]])
        pairs = [(a, b) for a, b in zip(snapped, snapped_s) if len(a)]
        if p.zuschneiden:
            pairs = [part for a, b in pairs for part in clip_to_polygon(a, b, poly)]
        snapped = [a for a, _ in pairs]
        snapped_s = [b for _, b in pairs]
        if not snapped:                                   # Ersatz: ganz verdecktes Objekt -> Umriss als Knoten
            hinweis = "keine gleiszugewandte Kante sichtbar (verdeckt); Knoten = Objektumriss"
            m = np.pad(lab == k, 1)
            cont = max(measure.find_contours(m.astype(float), 0.5), key=len)
            pc = measure.approximate_polygon(cont, tolerance=p.simplify / c)
            pc_q = (pc[:, 1] - 1 + 0.5) * c + q0
            pc_h = (pc[:, 0] - 1 + 0.5) * c + h0
            d, j = sub.query(np.column_stack([pc_q, pc_h]))
            snapped = [np.column_stack([oq[j], oh[j]])]
            snapped_s = [os_[j]]
            dmax = float(d.max())
        # Kennwerte aus den Punkten im Profil: maßgebend = tiefster Punkt (bei Gleichstand gleisnächster)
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
            ketten=[np.round(a, 4) for a in snapped], einrastabstand_max=dmax, hinweis=hinweis,
            ketten_s=[np.round(b, 4) for b in snapped_s]))
    # Nummerierung: links nach rechts, dann von unten nach oben
    out.sort(key=lambda e: (e.bbox[0], e.bbox[1]))
    for i, e in enumerate(out, 1):
        e.nr = i
    result["engstellen"] = out
    return result
