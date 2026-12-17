"""Ausgabe von Engstellen als .lue-Datei (ASCII-Schnittstelle der DB-Lichtraumdatenbank).

Der Satzaufbau wurde aus einer Beispieldatei abgeleitet. Die Datei hat feste Spaltenbreiten,
Windows-Zeilenenden (CRLF) und je Engstelle diese Satzarten:

    1003  Kopf        Objekt-Nr., Knotenanzahl, km Beginn, Überhöhung, Datum, Koordinaten am Beginn
    2603  Aufnahme    Objekt-Nr., Messdatum, Verfahren, km Ende
    3003  Code        Objekt-Nr., Codezeichenkette
    4003  Knoten      Objekt-Nr., Knoten-Nr., QG, HG, km, Seite  (je Knoten)
    5003  Verbindung  Objekt-Nr., Linien-Nr., k0, (k+1)01        (je Linie zwischen zwei Knoten)

Felder, deren Bedeutung aus dem Beispiel nicht hervorgeht, werden unverändert aus einer
Vorlage-.lue übernommen (z. B. Strecke, Objektart, Bearbeiter, Firma, Code in 3003).
Neu berechnet werden nur die in FELDER dokumentierten Positionen.

Annahmen, die mit weiteren Beispielen zu bestätigen sind:
  * QG wird als Betrag ausgegeben, die Seite steht im Knotensatz (R/L) und im Kopf an Position 252.
  * Kilometrierung: '1' + Hektometer (4-stellig) + Meter (8.3), z. B. 26715.000 -> '102670015.000'.
  * Engstelle gilt von Station - L/2 + 1 mm bis Station + L/2 + 1 mm (wie im Beispiel).
  * Überhöhung in mm, negativ wenn die rechte Schiene höher liegt.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

# Zeichenpositionen [von, bis) der berechneten Felder
FELDER = {
    "objekt_nr": (7, 17),          # alle Satzarten, rechtsbündig
    "kopf_knotenzahl": (19, 23),
    "kopf_km_beginn": (32, 45),
    "kopf_objektart": (193, 213),  # nur wenn ausdrücklich gesetzt, linksbündig
    "kopf_ueberhoehung": (246, 251),
    "kopf_seite": (252, 253),
    "kopf_messdatum": (259, 267),
    "kopf_auswertedatum": (267, 275),
    "kopf_datum2": (337, 345),
    "kopf_rechtswert": (381, 392),
    "kopf_hochwert": (393, 404),
    "aufn_messdatum": (21, 29),
    "aufn_km_ende": (53, 66),
    "kn_nr": (17, 21),
    "kn_qg": (21, 29),
    "kn_hg": (29, 37),
    "kn_km": (37, 50),
    "kn_seite": (50, 51),
}
KM_VERSATZ = 0.001   # Beginn/Ende einer Engstelle wie im Beispiel um 1 mm verschoben


def format_km(m: float) -> str:
    """Kilometrierung in Metern -> 13 Zeichen, z. B. 26715.0 -> '102670015.000'."""
    m = round(m, 3)
    if m < 0:
        raise ValueError("negative Kilometrierung wird nicht unterstützt")
    hm = int(m // 100)
    rest = round(m - hm * 100, 3)
    if rest >= 100.0:  # Rundungsgrenze
        hm, rest = hm + 1, 0.0
    if hm > 9999:
        raise ValueError(f"Kilometrierung {m} m zu groß für das Format")
    return f"1{hm:04d}{rest:08.3f}"


def parse_km(text: str) -> float:
    """Umkehrung von format_km."""
    return int(text[1:5]) * 100 + float(text[5:13])


def _put(line: str, key: str, text: str, left: bool = False) -> str:
    """Schreibt `text` an die Spaltenposition des Felds `key` in die Zeile (feste Breite, rechts-/linksbündig)."""
    a, b = FELDER[key]
    w = b - a
    if len(text) > w:
        raise ValueError(f"Feld {key}: '{text}' passt nicht in {w} Zeichen")
    text = text.ljust(w) if left else text.rjust(w)
    line = line.ljust(b)
    return line[:a] + text + line[b:]


# Je Satzart die erste Zeile aus der Vorlage-.lue; nicht berechnete Felder werden daraus unverändert übernommen
@dataclass
class LueVorlage:
    kopf: str
    aufnahme: str
    code: str
    knoten: str
    linie: str
    quelle: str = ""

    @classmethod
    def from_file(cls, path: str | Path) -> "LueVorlage":
        lines = Path(path).read_text(encoding="cp1252").splitlines()
        first: dict[str, str] = {}
        for ln in lines:
            if len(ln) >= 4 and ln[:4] in ("1003", "2603", "3003", "4003", "5003") and ln[:4] not in first:
                first[ln[:4]] = ln
        missing = [k for k in ("1003", "2603", "3003", "4003", "5003") if k not in first]
        if missing:
            raise ValueError(f"Vorlage {path}: Satzarten fehlen: {missing}")
        return cls(first["1003"], first["2603"], first["3003"], first["4003"], first["5003"], str(path))


# Eine Engstelle in .lue-Form: km-Bereich, Knoten (QG, HG, km), Seite, Überhöhung, Kanten
@dataclass
class LueObjekt:
    km_beginn: float
    km_ende: float
    knoten: list[tuple[float, float, float]]  # (QG, HG, km) – QG mit Vorzeichen (rechts positiv)
    seite: str                                # 'R' oder 'L'
    ueberhoehung_mm: int
    rechtswert: float
    hochwert: float
    messdatum: date | None = None
    objektart: str | None = None
    hinweise: list[str] = field(default_factory=list)
    kanten: list[tuple[int, int]] | None = None  # Kanten (von, bis), Knoten 1-basiert; None = Kette 1-2-3-…
    nr: int | None = None                         # Nr. der Engstelle in der Sektion (E01 -> 1)

    def kanten_oder_kette(self) -> list[tuple[int, int]]:
        if self.kanten is not None:
            return list(self.kanten)
        return [(i, i + 1) for i in range(1, len(self.knoten))]


def lue_lines(objekte: list[LueObjekt], v: LueVorlage, heute: date | None = None) -> list[str]:
    """Alle Zeilen der .lue: je Objekt Kopf (1003), Aufnahme (2603), Code (3003), Knoten (4003), Kanten (5003)."""
    heute = heute or date.today()
    out: list[str] = []
    for nr, o in enumerate(objekte):
        idx = str(nr)
        n = len(o.knoten)
        if n < 2:
            raise ValueError("eine Engstelle braucht mindestens 2 Knoten")
        # Satz 1003: Kopf aus der Vorlage, berechnete Felder überschreiben
        k = v.kopf
        k = _put(k, "objekt_nr", idx)
        k = _put(k, "kopf_knotenzahl", str(n))
        k = _put(k, "kopf_km_beginn", format_km(o.km_beginn))
        if o.objektart:
            k = _put(k, "kopf_objektart", o.objektart[:20], left=True)
        k = _put(k, "kopf_ueberhoehung", str(int(o.ueberhoehung_mm)))
        k = _put(k, "kopf_seite", o.seite)
        if o.messdatum:
            k = _put(k, "kopf_messdatum", o.messdatum.strftime("%d%m%Y"))
        k = _put(k, "kopf_auswertedatum", heute.strftime("%d%m%Y"))
        k = _put(k, "kopf_datum2", heute.strftime("%d%m%Y"))
        k = _put(k, "kopf_rechtswert", f"{o.rechtswert:.3f}")
        k = _put(k, "kopf_hochwert", f"{o.hochwert:.3f}")
        out.append(k.ljust(len(v.kopf)))

        # Satz 2603: Aufnahme (Messdatum, km Ende) und 3003: Code (unverändert aus der Vorlage)
        a = _put(v.aufnahme, "objekt_nr", idx)
        if o.messdatum:
            a = _put(a, "aufn_messdatum", o.messdatum.strftime("%d%m%Y"))
        a = _put(a, "aufn_km_ende", format_km(o.km_ende))
        out.append(a.ljust(len(v.aufnahme)))

        out.append(_put(v.code, "objekt_nr", idx).ljust(len(v.code)))

        # Satz 4003: ein Knoten je Zeile (QG als Betrag, Seite R/L)
        base = v.knoten[:FELDER["objekt_nr"][0]]
        for i, (qg, hg, km) in enumerate(o.knoten, 1):
            ln = base
            ln = _put(ln, "objekt_nr", idx)
            ln = _put(ln, "kn_nr", str(i))
            ln = _put(ln, "kn_qg", f"{abs(qg):.3f}")
            ln = _put(ln, "kn_hg", f"{hg:.3f}")
            ln = _put(ln, "kn_km", format_km(km))
            ln = _put(ln, "kn_seite", o.seite)
            out.append(ln)

        lbase = v.linie[:FELDER["objekt_nr"][0]]
        for i, (von, bis) in enumerate(o.kanten_oder_kette(), 1):
            if not (1 <= von <= n and 1 <= bis <= n) or von == bis:
                raise ValueError(f"ungültige Kante {von}-{bis} bei {n} Knoten")
            # Satz 5003: Kante-Nr, Von-Knoten, '0', Bis-Knoten, '01' (Kennungen wie im Beispiel)
            out.append(f"{lbase}{idx:>10}{i:4d}{von:4d}0{bis:4d}01")
    return out


def write_lue(path: str | Path, objekte: list[LueObjekt], v: LueVorlage, heute: date | None = None) -> None:
    """Schreibt die .lue mit Windows-Zeilenenden und Windows-Zeichensatz (wie das DB-Beispiel)."""
    text = "\r\n".join(lue_lines(objekte, v, heute)) + "\r\n"
    Path(path).write_bytes(text.encode("cp1252", errors="replace"))


def read_lue_knoten(path: str | Path) -> dict[int, list[tuple[float, float, float, str]]]:
    """Liest die Knoten (QG, HG, km, Seite) je Objekt aus einer .lue-Datei."""
    res: dict[int, list[tuple[float, float, float, str]]] = {}
    for ln in Path(path).read_text(encoding="cp1252").splitlines():
        if ln.startswith("4003"):
            a, b = FELDER["objekt_nr"]
            res.setdefault(int(ln[a:b]), []).append((
                float(ln[slice(*FELDER["kn_qg"])]), float(ln[slice(*FELDER["kn_hg"])]),
                parse_km(ln[slice(*FELDER["kn_km"])]), ln[slice(*FELDER["kn_seite"])]))
    return res


def read_lue_kanten(path: str | Path) -> dict[int, list[tuple[int, int]]]:
    """Liest die Kanten (von, bis; Knoten 1-basiert) je Objekt aus einer .lue-Datei."""
    res: dict[int, list[tuple[int, int]]] = {}
    a, b = FELDER["objekt_nr"]
    for ln in Path(path).read_text(encoding="cp1252").splitlines():
        if ln.startswith("5003"):
            res.setdefault(int(ln[a:b]), []).append((int(ln[b + 4:b + 8]), int(ln[b + 9:b + 13])))
    return res


def objekt_aus_engstelle(meta: object, frame: object, e: object, half_len: float,
                         objektart: str | None = None) -> LueObjekt:
    """Baut ein LueObjekt aus einer erkannten Engstelle (engstellen.Engstelle) und der Sektion."""
    import numpy as np

    station = meta.chainage
    # Gültigkeitsbereich der Engstelle: ganze Sektion, um 1 mm verschoben (wie im Beispiel)
    km0 = station - half_len + KM_VERSATZ
    km1 = station + half_len + KM_VERSATZ
    # Lage (Rechts-/Hochwert) am Beginn: TrackCenter, waagerecht entlang t um (km0 - Station) verschoben
    th = np.array([frame.t[0], frame.t[1]])
    th = th / np.linalg.norm(th)
    p0 = frame.c[:2] + (km0 - station) * th
    # alle Ketten in Reihenfolge zu einer Knotenliste (Engstellen haben meist genau eine Kette)
    knoten: list[tuple[float, float, float]] = []
    kanten: list[tuple[int, int]] = []          # nur innerhalb einer Kette, Ketten nicht verbinden
    for k, ks in zip(e.ketten, e.ketten_s or [np.zeros(len(k)) for k in e.ketten]):
        start = len(knoten)
        for (qg, hg), s in zip(k, ks):
            knoten.append((float(qg), float(hg), station + float(s)))
        kanten += [(i + 1, i + 2) for i in range(start, len(knoten) - 1)]
    # Reihenfolge wie im Beispiel: vom gleisnächsten unteren Punkt nach außen
    if knoten and abs(knoten[0][0]) > abs(knoten[-1][0]):
        knoten.reverse()
        n = len(knoten)
        kanten = sorted((n + 1 - b, n + 1 - a) for a, b in kanten)
    seite = "L" if e.seite == "links" else "R"
    hinweise = []
    if e.seite == "überspannend":
        hinweise.append("überspannendes Objekt: Seite in der .lue ist 'R' (Annahme, prüfen)")
    # Überhöhung: Betrag aus Cant_m, negativ wenn die rechte Schiene höher liegt (wie im Beispiel)
    try:
        u = round(abs(meta.f("Cant_m")) * 1000)
        dz = meta.vec("RightRail_m")[2] - meta.vec("LeftRail_m")[2]
        u = -u if dz > 0 else u
    except KeyError:
        u = 0
    md = None                                   # Messdatum aus der .meta, falls vorhanden
    dt = meta.get("DateTimeUTC")
    if dt:
        try:
            md = date.fromisoformat(dt.strip()[:10])
        except ValueError:
            md = None
    return LueObjekt(km_beginn=km0, km_ende=km1, knoten=knoten, seite=seite, ueberhoehung_mm=int(u),
                     rechtswert=float(p0[0]), hochwert=float(p0[1]), messdatum=md, objektart=objektart,
                     hinweise=hinweise, kanten=kanten, nr=int(e.nr))


def azimut_gon(t: object) -> float:
    """Richtungswinkel aus t in gon (0..400), nur zur Information."""
    return (math.degrees(math.atan2(t[0], t[1])) / 0.9) % 400.0
