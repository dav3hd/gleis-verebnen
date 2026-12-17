"""Bearbeitbarer Knoten-/Kantensatz einer Engstelle (ohne Qt, damit testbar).

Knoten: (QG, HG, s) im gedrehten Gleissystem, QG mit Vorzeichen (rechts positiv), s = Abstand zur
Profilebene (km = Station + s). Kanten: Paare von Knotenindizes (0-basiert intern, 1-basiert nach außen).

Aufbau:
  KnotenSatz        das Datenmodell des Knoten-Editors (Knoten + Kanten) mit allen Bearbeitungsschritten
  kennwerte()       Seite, Einragtiefe usw. aus den bearbeiteten Knoten neu berechnen
  neue_engstelle(), engstelle_loeschen(), speichern()
                    Engstellen anlegen/löschen und den bearbeiteten Stand in CSV, .lue und JSON zurückschreiben
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class KnotenSatz:
    knoten: list[list[float]] = field(default_factory=list)      # [[QG, HG, s], ...]
    kanten: list[tuple[int, int]] = field(default_factory=list)  # [(i, j), ...] 0-basiert, i < j

    # ------------------------------------------------------------------ Aufbau
    @classmethod
    def aus_lue_objekt(cls, obj: Any, station: float) -> "KnotenSatz":
        """Aus einem .lue-Objekt (km der Knoten -> s = km - Station)."""
        kn = [[float(q), float(h), float(km) - station] for q, h, km in obj.knoten]
        return cls(kn, [_norm(a - 1, b - 1) for a, b in obj.kanten_oder_kette()])

    @classmethod
    def aus_report_objekt(cls, o: dict[str, Any]) -> "KnotenSatz":
        """Aus dem JSON-/Report-Eintrag einer Engstelle (Ketten -> Kanten innerhalb jeder Kette)."""
        if "knoten_bearbeitet" in o:
            kn = [[k["QG"], k["HG"], k.get("s", 0.0)] for k in o["knoten_bearbeitet"]]
            return cls(kn, [_norm(a - 1, b - 1) for a, b in o["kanten_bearbeitet"]])
        kn: list[list[float]] = []
        ka: list[tuple[int, int]] = []
        for kette in o["knoten"]:
            start = len(kn)
            kn += [[k["QG"], k["HG"], k.get("s", 0.0)] for k in kette]
            ka += [(i, i + 1) for i in range(start, len(kn) - 1)]
        return cls(kn, ka)

    def kopie(self) -> "KnotenSatz":
        return copy.deepcopy(self)

    # ------------------------------------------------------------------ Bearbeiten
    def setze(self, i: int, spalte: int, wert: float) -> None:
        if not np.isfinite(wert):
            raise ValueError("Wert ist keine Zahl")
        self.knoten[i][spalte] = float(wert)

    def nachfolger(self, i: int) -> int | None:
        """Folgender Knoten von i entlang einer Kante: bevorzugt i+1, sonst der nächsthöhere verbundene
        Nachbar; None, wenn i ein Kettenende ist (kein verbundener Nachbar mit höherer Nummer)."""
        nb = sorted(b if a == i else a for a, b in self.kanten if i in (a, b))
        hoeher = [j for j in nb if j > i]
        if i + 1 in nb:
            return i + 1
        return hoeher[0] if hoeher else None

    def einfuegen_nach(self, i: int | None, punkt: tuple[float, float, float] | None = None,
                       verbinden: bool = True) -> int:
        """Fügt einen Knoten hinter Knoten i ein (Nummer i+1) und gibt seinen Index zurück.

        Mit `verbinden` (Standard) wird er zwischen i und dessen folgenden Knoten (siehe `nachfolger`)
        gesetzt: die Kante i–Folgeknoten wird durch i–neu und neu–Folgeknoten ersetzt. Ist i ein Kettenende,
        wird der neue Knoten nur an i angeschlossen. Ohne `punkt` liegt er in der Mitte der geteilten Kante,
        am Kettenende 5 cm neben i. Ohne `verbinden` bleibt er unverbunden."""
        n = len(self.knoten)
        if i is None or n == 0 or i >= n:                  # ohne Auswahl: am Ende anhängen
            i = n - 1
        neu = i + 1
        folge = self.nachfolger(i) if (verbinden and i >= 0) else None
        # Lage: Mitte der geteilten Kante, am Kettenende 5 cm nach außen, sonst Ursprung
        if punkt is None:
            if folge is not None:
                punkt = tuple((np.array(self.knoten[i]) + np.array(self.knoten[folge])) / 2)
            elif i >= 0:
                q, h, s = self.knoten[i]
                punkt = (q + (0.05 if q >= 0 else -0.05), h, s)
            else:
                punkt = (0.0, 0.0, 0.0)
        if folge is not None:
            self.kanten.remove(_norm(i, folge))
        # Indizes >= neu verschieben
        self.kanten = [(a + (a >= neu), b + (b >= neu)) for a, b in self.kanten]
        self.knoten.insert(neu, [float(punkt[0]), float(punkt[1]), float(punkt[2])])
        if i >= 0 and verbinden:
            self.kanten.append((i, neu))
            if folge is not None:
                self.kanten.append((neu, folge + (folge >= neu)))
        self._aufraeumen()
        return neu

    def loeschen(self, indizes: list[int], nachbarn_verbinden: bool = True) -> None:
        """Löscht Knoten. Hat ein gelöschter Knoten genau zwei Nachbarn, werden diese verbunden."""
        for i in sorted(set(indizes), reverse=True):       # von hinten, damit Indizes gültig bleiben
            if not 0 <= i < len(self.knoten):
                continue
            nb = [b if a == i else a for a, b in self.kanten if i in (a, b)]
            self.kanten = [(a, b) for a, b in self.kanten if i not in (a, b)]
            if nachbarn_verbinden and len(nb) == 2:
                self.kanten.append(_norm(*nb))
            del self.knoten[i]
            self.kanten = [(a - (a > i), b - (b > i)) for a, b in self.kanten]   # Indizes nachrücken
        self._aufraeumen()

    def block_einfuegen(self, nach: int | None, punkte: list[list[float]],
                        kanten_lokal: list[tuple[int, int]] | None = None) -> list[int]:
        """Fügt mehrere Knoten hinter Index `nach` ein (None: am Ende). `kanten_lokal` verbindet die
        eingefügten Knoten untereinander (Indizes 0…k-1); None = als Kette in Reihenfolge.
        Rückgabe: Indizes der neuen Knoten."""
        if not punkte:
            return []
        n = len(self.knoten)
        start = n if nach is None else nach + 1
        k = len(punkte)
        # in einen durchgehenden Zug eingefügt: Block wird eingespleißt (vorher–Block–nachher)
        spleissen = nach is not None and (nach, nach + 1) in self.kanten
        if spleissen:
            self.kanten.remove((nach, nach + 1))
        self.kanten = [(a + k * (a >= start), b + k * (b >= start)) for a, b in self.kanten]
        for j, p in enumerate(punkte):
            self.knoten.insert(start + j, [float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 0.0])
        lokal = [(i, i + 1) for i in range(k - 1)] if kanten_lokal is None else kanten_lokal
        self.kanten += [(start + a, start + b) for a, b in lokal if 0 <= a < k and 0 <= b < k and a != b]
        if spleissen:
            self.kanten += [(nach, start), (start + k - 1, start + k)]
        self._aufraeumen()
        return list(range(start, start + k))

    # ------------------------------------------------------------------ Kantenzug-Form
    # Im Editor gilt: Kanten verbinden nur in der Tabelle aufeinanderfolgende Knoten (i, i+1). Die Reihenfolge
    # ist damit der Kantenzug; eine fehlende Kante i–(i+1) trennt zwei Züge.
    def ist_kantenzug(self) -> bool:
        return all(b == a + 1 for a, b in self.kanten)

    def als_kantenzug(self) -> tuple["KnotenSatz", list[str]]:
        """Bringt beliebige Kanten in Kantenzug-Form. Bereits passende Sätze bleiben unverändert.
        Verzweigungen und Ringe werden aufgelöst, indem der Knoten am Anfang des nächsten Zugs wiederholt wird.
        Rückgabe: (neuer Satz, Hinweise)."""
        if self.ist_kantenzug():
            return self.kopie(), []
        n = len(self.knoten)
        nb: dict[int, list[int]] = {i: [] for i in range(n)}
        for a, b in self.kanten:
            nb[a].append(b)
            nb[b].append(a)
        # Vorgehen: je zusammenhängender Gruppe Kanten ablaufen; Start bevorzugt an einem Ende (nur eine
        # offene Kante). Jede abgelaufene Kante wird verbraucht; was übrig bleibt, wird ein weiterer Zug.
        offen = {_norm(a, b) for a, b in self.kanten}
        zuege: list[list[int]] = []
        besucht: set[int] = set()
        hinweise: list[str] = []
        for start0 in range(n):
            if start0 in besucht:
                continue
            # Komponente
            komp, stack = set(), [start0]
            while stack:
                x = stack.pop()
                if x not in komp:
                    komp.add(x)
                    stack += nb[x]
            besucht |= komp
            while True:
                kandidaten = [x for x in sorted(komp) if any(_norm(x, y) in offen for y in nb[x])]
                if not kandidaten:
                    break
                grad1 = [x for x in kandidaten if sum(_norm(x, y) in offen for y in nb[x]) == 1]
                x = (grad1 or kandidaten)[0]
                zug = [x]
                while True:
                    weiter = sorted(y for y in nb[x] if _norm(x, y) in offen)
                    if not weiter:
                        break
                    y = weiter[0]
                    offen.discard(_norm(x, y))
                    zug.append(y)
                    x = y
                zuege.append(zug)
            if not any(start0 in z or any(k in z for k in komp) for z in zuege):
                zuege.append([start0])                    # einzelner Knoten ohne Kante
        # Züge hintereinander in einen neuen Satz schreiben; Knoten in mehreren Zügen werden wiederholt
        neu = KnotenSatz()
        gesehen: set[int] = set()
        doppelt: list[int] = []
        for zug in sorted(zuege, key=min):
            start = len(neu.knoten)
            for k in zug:
                if k in gesehen:
                    doppelt.append(k + 1)
                gesehen.add(k)
                neu.knoten.append(list(self.knoten[k]))
            neu.kanten += [(i, i + 1) for i in range(start, len(neu.knoten) - 1)]
        if doppelt:
            hinweise.append("Verzweigung/Ring aufgelöst, Knoten doppelt: " + ", ".join(map(str, sorted(set(doppelt)))))
        hinweise.append("Kanten in Kantenzug-Form gebracht, Knoten neu nummeriert")
        return neu, hinweise

    def verbunden(self, i: int) -> bool:
        """Ist Knoten i mit dem nächsten (i+1) verbunden?"""
        return (i, i + 1) in self.kanten

    def setze_verbindung(self, i: int, an: bool) -> None:
        """Kante i–(i+1) setzen oder entfernen (Haken „→ nächster“ im Editor)."""
        if not 0 <= i < len(self.knoten) - 1:
            return
        if an and (i, i + 1) not in self.kanten:
            self.kanten.append((i, i + 1))
        elif not an and (i, i + 1) in self.kanten:
            self.kanten.remove((i, i + 1))
        self._aufraeumen()

    def verschieben(self, indizes: list[int], richtung: int) -> list[int]:
        """Verschiebt die Knoten um eine Position nach oben (-1) oder unten (+1) in der Reihenfolge.
        Die Verbindungen bleiben an ihrer Position im Zug, die Knoten wandern also durch den Kantenzug.
        Rückgabe: neue Indizes der verschobenen Knoten (unverändert, wenn am Rand)."""
        sel = sorted(set(i for i in indizes if 0 <= i < len(self.knoten)))
        if not sel or richtung not in (-1, 1):
            return sel
        if (richtung < 0 and sel[0] == 0) or (richtung > 0 and sel[-1] == len(self.knoten) - 1):
            return sel
        # nur die Knotenwerte tauschen; die Kanten bleiben an ihrer Position (Zeile i–i+1)
        for i in (sel if richtung < 0 else sel[::-1]):
            j = i + richtung
            self.knoten[i], self.knoten[j] = self.knoten[j], self.knoten[i]
        return [i + richtung for i in sel]

    def umkehren(self, indizes: list[int]) -> list[int]:
        """Kehrt die Reihenfolge jedes zusammenhängenden markierten Abschnitts um (samt Verbindungen darin).
        Ein einzelner markierter Knoten steht für seinen ganzen Kantenzug."""
        sel = sorted(set(i for i in indizes if 0 <= i < len(self.knoten)))
        if len(sel) == 1:                                 # ganzer Zug des Knotens
            a = b = sel[0]
            while a > 0 and self.verbunden(a - 1):
                a -= 1
            while b < len(self.knoten) - 1 and self.verbunden(b):
                b += 1
            sel = list(range(a, b + 1))
        # Auswahl in zusammenhängende Blöcke zerlegen; je Block Knoten und innere Kanten spiegeln
        bloecke: list[tuple[int, int]] = []
        for i in sel:
            if bloecke and i == bloecke[-1][1] + 1:
                bloecke[-1] = (bloecke[-1][0], i)
            else:
                bloecke.append((i, i))
        for a, b in bloecke:
            self.knoten[a:b + 1] = self.knoten[a:b + 1][::-1]
            innen = {(i, i + 1) for i in range(a, b)}
            gespiegelt = {(a + b - 1 - i, a + b - i) for (i, _) in self.kanten if (i, i + 1) in innen and _ == i + 1}
            self.kanten = [e for e in self.kanten if e not in innen] + sorted(gespiegelt)
        self._aufraeumen()
        return sel

    def auszug(self, indizes: list[int]) -> tuple[list[list[float]], list[tuple[int, int]]]:
        """Knoten (in Indexfolge) und die Kanten zwischen ihnen, neu nummeriert 0…k-1."""
        idx = sorted(set(i for i in indizes if 0 <= i < len(self.knoten)))
        pos = {i: j for j, i in enumerate(idx)}
        return ([list(self.knoten[i]) for i in idx],
                [(pos[a], pos[b]) for a, b in self.kanten if a in pos and b in pos])

    def verbinden(self, i: int, j: int) -> bool:
        """Neue Kante i–j; False, wenn sie schon existiert oder ungültig ist."""
        n = len(self.knoten)
        if i == j or not (0 <= i < n and 0 <= j < n) or _norm(i, j) in self.kanten:
            return False
        self.kanten.append(_norm(i, j))
        self._aufraeumen()
        return True

    def kanten_loeschen(self, nummern: list[int]) -> None:
        """Kanten nach ihrer Nummer in der Liste entfernen."""
        for k in sorted(set(nummern), reverse=True):
            if 0 <= k < len(self.kanten):
                del self.kanten[k]

    def kante_setzen(self, k: int, von: int, bis: int) -> None:
        """Kante k auf von–bis ändern (mit Prüfung auf Gültigkeit und Doppelte)."""
        n = len(self.knoten)
        if von == bis or not (0 <= von < n and 0 <= bis < n):
            raise ValueError(f"Kante muss zwei verschiedene Knoten 1…{n} verbinden")
        e = _norm(von, bis)
        if e in self.kanten and self.kanten.index(e) != k:
            raise ValueError(f"Kante {von + 1}–{bis + 1} existiert bereits")
        self.kanten[k] = e
        self._aufraeumen()

    def _aufraeumen(self) -> None:
        """Kanten normieren (kleinerer Index zuerst), Schleifen und Doppelte entfernen, sortieren."""
        seen: list[tuple[int, int]] = []
        for a, b in self.kanten:
            e = _norm(a, b)
            if a != b and e not in seen:
                seen.append(e)
        self.kanten = sorted(seen)

    # ------------------------------------------------------------------ Auswertung
    def komponenten(self) -> list[int]:
        """Komponenten-Nr. (1-basiert, nach erstem Knoten) je Knoten."""
        n = len(self.knoten)
        parent = list(range(n))                            # Union-Find: Vertreter je Gruppe

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for a, b in self.kanten:
            parent[find(a)] = find(b)
        nr: dict[int, int] = {}
        return [nr.setdefault(find(i), len(nr) + 1) for i in range(n)]

    def pruefen(self) -> list[str]:
        """Hinweise (keine Fehler) zum aktuellen Stand."""
        out = []
        n = len(self.knoten)
        if n < 2:
            out.append("mindestens 2 Knoten nötig (.lue)")
        grad = np.zeros(n, dtype=int)
        for a, b in self.kanten:
            grad[a] += 1
            grad[b] += 1
        iso = [str(i + 1) for i in range(n) if grad[i] == 0]
        if iso and n > 1:
            out.append("Knoten ohne Kante: " + ", ".join(iso))
        if n:
            pts = np.round(np.array(self.knoten)[:, :2], 4)
            _, inv, cnt = np.unique(pts, axis=0, return_inverse=True, return_counts=True)
            dup = [str(i + 1) for i in range(n) if cnt[inv.ravel()[i]] > 1]
            if dup:
                out.append("gleiche Lage: Knoten " + ", ".join(dup))
        return out

    def als_dict(self) -> dict[str, Any]:
        """Bearbeiteter Stand für den JSON-Bericht (Nummern 1-basiert wie in der .lue)."""
        return {"knoten_bearbeitet": [{"Nr": i + 1, "QG": q, "HG": h, "s": s}
                                      for i, (q, h, s) in enumerate(self.knoten)],
                "kanten_bearbeitet": [[a + 1, b + 1] for a, b in self.kanten]}


def _zahl(text: str) -> float:
    """Zahl aus Text, Dezimalkomma erlaubt."""
    return float(text.strip().replace(",", "."))


def als_text(punkte: list[list[float]]) -> str:
    """Knoten als Text für die Zwischenablage: QG, HG, s je Zeile, tabulatorgetrennt (auch für Excel)."""
    return "".join(f"{q:.4f}\t{h:.4f}\t{s:.4f}\n" for q, h, s in punkte)


def text_zu_punkten(text: str) -> list[list[float]]:
    """Liest Knoten aus Text (Zwischenablage, Excel, CSV der Engstellen).

    Trennung Tabulator, Semikolon, Komma (nur bei Dezimalpunkt) oder Leerzeichen; Dezimalkomma erlaubt.
    Spalten: 2 = QG HG · 3 = QG HG s · 4 = Nr QG HG s · 6 = Kette Knoten QG HG s Station (Engstellen-CSV).
    Kopf- und Kommentarzeilen werden übersprungen."""
    out: list[list[float]] = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        # Trennzeichen erkennen (Reihenfolge wichtig: Komma kann auch Dezimalzeichen sein)
        if "\t" in ln:
            f = ln.split("\t")
        elif ";" in ln:
            f = ln.split(";")
        elif "," in ln and "." in ln:
            f = ln.split(",")
        else:
            f = ln.split()
        f = [x for x in (x.strip() for x in f) if x]
        try:
            v = [_zahl(x) for x in f]
        except ValueError:
            continue                                   # Kopfzeile o. Ä.
        if len(v) == 2:
            out.append([v[0], v[1], 0.0])
        elif len(v) == 3:
            out.append(v)
        elif len(v) == 4:
            out.append(v[1:])
        elif len(v) == 6:
            out.append(v[2:5])
        else:
            raise ValueError(f"Zeile mit {len(v)} Werten nicht erkannt: {ln!r} "
                             "(erwartet QG HG [s], Nr QG HG s oder Engstellen-CSV)")
    return out


def _norm(a: int, b: int) -> tuple[int, int]:
    """Kante als (kleinerer, größerer) Index."""
    return (a, b) if a <= b else (b, a)


# ---------------------------------------------------------------------- Kennwerte
def kennwerte(ks: KnotenSatz, profil: np.ndarray) -> dict[str, Any]:
    """Seite, Einragtiefe, kleinster Seitenabstand und niedrigster Punkt aus Knoten und Kanten
    (Kanten im 1-cm-Abstand abgetastet). Für manuell erfasste oder bearbeitete Engstellen."""
    from engstellen import _inside_depth
    kn = np.array(ks.knoten, dtype=np.float64).reshape(-1, 3)[:, :2]
    # Prüfpunkte: alle Knoten plus Punkte im 1-cm-Abstand auf jeder Kante
    pts = [kn]
    for a, b in ks.kanten:
        n = max(2, int(np.ceil(np.hypot(*(kn[b] - kn[a])) / 0.01)) + 1)
        pts.append(kn[a] + np.linspace(0, 1, n)[:, None] * (kn[b] - kn[a]))
    pts = np.vstack(pts)
    q = kn[:, 0]
    seite = "rechts" if q.min() >= 0 else "links" if q.max() <= 0 else "überspannend"
    inside, dist = _inside_depth(pts, np.asarray(profil, dtype=np.float64))
    ref = pts[inside] if inside.any() else pts
    tief = float(dist[inside].max()) if inside.any() else 0.0
    mp = pts[inside][int(np.argmax(dist[inside]))] if inside.any() else ref[int(np.argmin(np.abs(ref[:, 0])))]
    ks_pt = ref[int(np.argmin(np.abs(ref[:, 0])))]
    low = ref[int(np.argmin(ref[:, 1]))]
    return {"seite": seite, "einragtiefe_m": tief,
            "massgebender_punkt": {"QG": float(mp[0]), "HG": float(mp[1])},
            "kleinster_seitenabstand": {"QG": float(ks_pt[0]), "HG": float(ks_pt[1]),
                                        "abstand_gleisachse_m": float(abs(ks_pt[0]))},
            "niedrigster_punkt": {"QG": float(low[0]), "HG": float(low[1])},
            "bbox": {"QG_min": float(q.min()), "HG_min": float(kn[:, 1].min()),
                     "QG_max": float(q.max()), "HG_max": float(kn[:, 1].max())},
            "ragt_ein": bool(inside.any()),
            "kennwerte_aus": "Knoten (manuell)"}


# ---------------------------------------------------------------------- Engstellen anlegen / löschen
def _stem(rep: dict[str, Any]) -> Path:
    """Dateistamm der Sektion (Pfad des JSON-Berichts ohne Endung)."""
    return Path(rep["outputs"]["json"][:-len(".json")])


def _naechste_nr(rep: dict[str, Any]) -> int:
    """Nächste freie Engstellen-Nummer; gelöschte Nummern werden nicht wiederverwendet."""
    eng = rep["engstellen"]
    nrs = [o["nr"] for o in eng["objekte"]] + list(eng.get("geloescht", []))
    return max(nrs, default=0) + 1


def neue_engstelle(res: Any) -> int:
    """Legt eine leere, manuell zu erfassende Engstelle im Ergebnis an (noch ohne Dateien).
    Gespeichert wird sie erst mit `speichern` (mindestens 2 Knoten); vorher `verwerfen` möglich."""
    rep = res.report
    if rep.get("engstellen") is None:
        raise ValueError("Sektion wurde ohne Engstellen-Erkennung ausgewertet")
    nr = _naechste_nr(rep)
    rep["engstellen"]["objekte"].append({
        "nr": nr, "seite": "–", "punkte": 0, "punkte_im_profil": 0, "einragtiefe_m": None,
        "massgebender_punkt": None, "kleinster_seitenabstand": None, "niedrigster_punkt": None,
        "bbox": None, "knoten": [], "anzahl_knoten": 0, "einrastabstand_max_m": None,
        "hinweis": "manuell erfasst", "neu": True})
    rep["engstellen"]["objekte"].sort(key=lambda o: o["nr"])
    return nr


def verwerfen_falls_neu(res: Any, nr: int) -> bool:
    """Entfernt eine angelegte, aber nie gespeicherte Engstelle wieder."""
    objs = res.report["engstellen"]["objekte"]
    o = next((x for x in objs if x["nr"] == nr), None)
    if o is not None and o.get("neu") and "bearbeitet" not in o:
        objs.remove(o)
        return True
    return False


def _bericht_schreiben(rep: dict[str, Any]) -> Path | None:
    """JSON-Bericht der Sektion neu schreiben (ohne den Eintrag auf sich selbst)."""
    fj = Path(rep["outputs"]["json"])
    if not fj.parent.exists():
        return None
    from verebnen import write_json
    rep_file = dict(rep)
    rep_file["outputs"] = {k: v for k, v in rep["outputs"].items() if k != "json"}
    write_json(fj, rep_file)
    return fj


def engstelle_loeschen(res: Any, nr: int) -> list[Path]:
    """Löscht Engstelle E<nr> einer Sektion: Eintrag im Bericht und ihre Dateien (CSV, Kanten-CSV, .lue).
    Die Nummer wird nicht wiederverwendet. Rückgabe: entfernte Dateien."""
    rep = res.report
    eng = rep["engstellen"]
    o = next(x for x in eng["objekte"] if x["nr"] == nr)
    eng["objekte"].remove(o)
    if not o.get("neu") or "bearbeitet" in o:
        eng.setdefault("geloescht", []).append(nr)
    res.lue_objekte[:] = [lo for lo in res.lue_objekte if getattr(lo, "nr", None) != nr]
    stem = _stem(rep)
    weg: list[Path] = []
    for suffix in (f"_E{nr:02d}.csv", f"_E{nr:02d}_kanten.csv", f"_E{nr:02d}.lue"):
        f = Path(f"{stem}{suffix}")
        if f.exists():
            f.unlink()
            weg.append(f)
    for key in ("engstellen", "lue"):
        if key in rep["outputs"]:
            rep["outputs"][key] = [x for x in rep["outputs"][key] if not str(x).endswith(
                (f"_E{nr:02d}.csv", f"_E{nr:02d}.lue"))]
    _bericht_schreiben(rep)
    return weg


def _neues_lue_objekt(res: Any, nr: int, ks: KnotenSatz, seite: str) -> Any:
    """LueObjekt für eine manuell erfasste Engstelle aus den Sektionsdaten des Berichts."""
    from types import SimpleNamespace as NS

    import lue as LUE
    from verebnen import Meta
    rep = res.report
    meta = Meta(dict(rep["meta"]))
    fr = rep["frame"]
    frame = NS(t=np.asarray(fr["t"], dtype=np.float64), c=np.asarray(fr["origin"], dtype=np.float64))
    half = float(meta.raw.get("SectionLength_m", 0) or 0) / 2 or float(rep["filter"]["half_width_m"])
    kn = np.array(ks.knoten, dtype=np.float64).reshape(-1, 3)
    e = NS(ketten=[kn[:, :2]], ketten_s=[kn[:, 2]], seite=seite, nr=nr)
    return LUE.objekt_aus_engstelle(meta, frame, e, half)


# ---------------------------------------------------------------------- Speichern
def speichern(ks: KnotenSatz, res: Any, nr: int) -> list[Path]:
    """Schreibt die bearbeitete Engstelle E<nr> einer Sektion zurück:
    <stem>_E<nr>.csv (Knoten), <stem>_E<nr>_kanten.csv, <stem>_E<nr>.lue (falls Vorlage) und den JSON-Bericht.
    Aktualisiert `res` (Report und lue_objekte). Rückgabe: geschriebene Dateien."""
    if len(ks.knoten) < 2:
        raise ValueError("Eine Engstelle braucht mindestens 2 Knoten")
    rep = res.report
    station = float(rep["station_m"])
    objs = rep["engstellen"]["objekte"]
    o = next(x for x in objs if x["nr"] == nr)
    stem = _stem(rep)
    written: list[Path] = []
    kw = kennwerte(ks, np.asarray(rep["engstellen"]["profil"], dtype=np.float64))

    # Knoten-CSV: Kopf der bisherigen Datei übernehmen
    fn = Path(f"{stem}_E{nr:02d}.csv")
    hdr: list[str] = []
    if fn.exists():
        from verebnen import lies_text
        for ln in lies_text(fn).splitlines():
            if not ln.startswith("#"):
                break
            if not ln.startswith("# Kette,") and not ln.startswith("# manuell bearbeitet"):
                hdr.append(ln[2:] if ln.startswith("# ") else ln[1:])
    if not hdr:
        hdr = [f"Gleis: {rep.get('track', '')}", f"Station: {station:.4f} m",
               f"Engstelle: E{nr:02d} ({kw['seite']}), manuell erfasst"]
    stamp = datetime.now().isoformat(timespec="seconds")
    hdr += [f"manuell bearbeitet: {stamp}; Knoten-Nr. wie in der .lue, Kanten in _E{nr:02d}_kanten.csv"]
    komp = ks.komponenten()
    data = np.array([(komp[i], i + 1, q, h, s, station + s) for i, (q, h, s) in enumerate(ks.knoten)],
                    dtype=np.float64).reshape(-1, 6)
    np.savetxt(fn, data, delimiter=",", fmt=["%d", "%d", "%.4f", "%.4f", "%.4f", "%.4f"],
               header="\n".join(hdr) + "\nKette,Knoten,QG,HG,s,Station", comments="# ", encoding="utf-8")
    written.append(fn)

    # Kanten-CSV (Von/Bis als Knotennummern)
    fk = Path(f"{stem}_E{nr:02d}_kanten.csv")
    np.savetxt(fk, np.array([(k + 1, a + 1, b + 1) for k, (a, b) in enumerate(ks.kanten)],
                            dtype=np.int64).reshape(-1, 3),
               delimiter=",", fmt="%d", header="Kante,Von,Bis (Knoten-Nr. wie in der .lue)", comments="# ",
               encoding="utf-8")
    written.append(fk)

    # .lue (nur mit Vorlage): vorhandenes Objekt aktualisieren oder neu anlegen
    lo_idx = next((i for i, lo in enumerate(res.lue_objekte) if getattr(lo, "nr", None) == nr), None)
    if res.lue_vorlage is not None:
        import lue as LUE
        if lo_idx is None:                       # neue oder bisher ohne .lue: aus Sektionsdaten anlegen
            res.lue_objekte.append(_neues_lue_objekt(res, nr, ks, kw["seite"]))
            res.lue_objekte.sort(key=lambda x: getattr(x, "nr", 0) or 0)
            lo_idx = next(i for i, lo in enumerate(res.lue_objekte) if getattr(lo, "nr", None) == nr)
        lo = replace(res.lue_objekte[lo_idx], knoten=[(q, h, station + s) for q, h, s in ks.knoten],
                     kanten=[(a + 1, b + 1) for a, b in ks.kanten],
                     seite="L" if kw["seite"] == "links" else "R")
        res.lue_objekte[lo_idx] = lo
        fl = Path(f"{stem}_E{nr:02d}.lue")
        LUE.write_lue(fl, [lo], LUE.LueVorlage.from_file(res.lue_vorlage))
        written.append(fl)

    # Bericht: bearbeitete Knoten/Kanten, neu berechnete Kennwerte, Zeitstempel
    o.update(ks.als_dict())
    o.update(kw)
    o["bearbeitet"] = stamp
    o["anzahl_knoten"] = len(ks.knoten)
    for key, f in (("engstellen", fn), ("lue", Path(f"{stem}_E{nr:02d}.lue"))):
        if f in written and str(f) not in rep["outputs"].setdefault(key, []):
            rep["outputs"][key].append(str(f))
    fj = _bericht_schreiben(rep)
    if fj is not None:
        written.append(fj)
    return written
