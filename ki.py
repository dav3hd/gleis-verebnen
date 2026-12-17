#!/usr/bin/env python3
"""KI-gestützte Engstellen-Erkennung: Trainingsdaten exportieren, Modell trainieren, Ergebnis bewerten.

  python ki.py export   EINGABE... --ziel training/ --lue manuell.lue [--berichte auswertung/]
  python ki.py train    training/ --modell engstellen_ki.pt [--epochen 60]
  python ki.py bewerten EINGABE... --modell engstellen_ki.pt --lue manuell.lue [--csv bewertung.csv]

Referenzen (Lernziel) sind manuell erfasste Engstellen: .lue-Dateien (Zuordnung über die km der Knoten) und/oder
JSON-Berichte von verebnen.py mit im Knoten-Editor bearbeiteten Engstellen. Die Engstellen-Parameter
(Profil, Rasterweite, Schnitt, --denoise …) sind dieselben wie bei verebnen.py und müssen in Export, Bewertung
und späterer Anwendung übereinstimmen.
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np

import ki_merkmale as M
import verebnen as V

log = logging.getLogger("ki")


# ---------------------------------------------------------------------------------------------- Referenzen
def referenzen(sek: dict[str, Any], lue: list[Path], berichte: Path | None,
               auch_unbearbeitet: bool) -> tuple[list, str]:
    """Referenz-Polylinien einer Sektion aus allen .lue-Dateien und ggf. dem JSON-Bericht sammeln;
    zweiter Rückgabewert = Namen der Quellen fürs Protokoll."""
    poly: list = []
    quellen = []
    for f in lue:
        r = M.referenz_aus_lue(f, sek["station"], sek["halbe_laenge"])
        if r:
            poly += r
            quellen.append(f.name)
    if berichte is not None:
        f = berichte / f"{sek['name']}.json"
        if f.exists() and (auch_unbearbeitet or M.bericht_bearbeitet(f)):
            poly += M.referenz_aus_bericht(f, nur_bearbeitet=not auch_unbearbeitet)
            quellen.append(f.name)
    return poly, ", ".join(quellen)


def _sektionen(a: argparse.Namespace, opt: V.Options):
    """Alle Sektionen der Eingabe nacheinander laden: liefert (Punkte, Referenzen, Quelle)."""
    for meta, laz in V.collect_pairs(a.inputs):
        try:
            sek = M.lade_sektion(meta, laz, opt)
        except Exception as exc:                               # noqa: BLE001 - Sektion überspringen
            log.error("%s: %s", meta.name, exc)
            continue
        poly, quelle = referenzen(sek, a.lue, a.berichte, a.auch_unbearbeitet)
        yield sek, poly, quelle


def cmd_export(a: argparse.Namespace, opt: V.Options) -> int:
    """ki.py export: je Sektion mit Referenz eine <name>.npz (Merkmale x, Ziel y, Gewicht w) schreiben."""
    a.ziel.mkdir(parents=True, exist_ok=True)
    n = 0
    for sek, poly, quelle in _sektionen(a, opt):
        if not poly and not a.ohne_referenz_negativ:
            log.info("%s: keine Referenz, übersprungen", sek["name"])
            continue
        try:
            b = M.beispiel(sek["qg"], sek["hg"], sek["s"], opt.eng_params, poly, a.band)
        except ValueError as exc:
            log.warning("%s: %s", sek["name"], exc)
            continue
        np.savez_compressed(a.ziel / f"{sek['name']}.npz", **b)
        n += 1
        log.info("%s: %d Referenz-Linie(n) aus %s, %d von %d belegten Zellen positiv", sek["name"], len(poly),
                 quelle or "-", int(b["y"].sum()), int(b["w"].sum()))
    log.info("%d Trainingsbeispiele in %s", n, a.ziel)
    return 0 if n else 1


def cmd_train(a: argparse.Namespace) -> int:
    """ki.py train: alle .npz laden und das Modell trainieren (PyTorch erst hier nötig)."""
    import ki_modell as KM
    bsp = KM.lade_beispiele(a.beispiele)
    erg = KM.trainieren(bsp, a.modell, epochen=a.epochen, batch=a.batch, groesse=a.ausschnitt, lr=a.lr,
                        basis=a.basis, val_anteil=a.val_anteil, wunsch=a.geraet, seed=a.seed)
    log.info("Modell gespeichert: %s (%.0f s auf %s)", erg["modell"], erg["sekunden"], erg["geraet"])
    return 0


# ---------------------------------------------------------------------------------------------- Bewertung
def _abstaende(von: np.ndarray, nach: np.ndarray, schritt: float = 0.01) -> np.ndarray:
    """Abstände entlang der Strecken `von` (alle `schritt` m abgetastet) zur nächsten Strecke in `nach`."""
    if not len(von) or not len(nach):
        return np.array([])
    pts = []
    # Strecken in Punkte im Abstand `schritt` zerlegen, dann je Punkt der Abstand zur anderen Linie
    for x0, y0, x1, y1 in von:
        n = max(1, int(np.hypot(x1 - x0, y1 - y0) / schritt))
        t = np.linspace(0, 1, n + 1)
        pts.append(np.column_stack([x0 + t * (x1 - x0), y0 + t * (y1 - y0)]))
    p = np.vstack(pts)
    return M._abstand_zu_strecken(p[:, 0], p[:, 1], nach)


def vergleich(engstellen: list, ref: list) -> dict[str, float]:
    """Automatische Linien mit der Referenz vergleichen, in beide Richtungen:
    ref->auto groß = Referenz verfehlt (Engstelle fehlt/zu klein); auto->ref groß = Linie ohne Referenz."""
    auto = [(k, [(i, i + 1) for i in range(len(k) - 1)]) for e in engstellen for k in e.ketten]
    sa, sr = M.strecken(auto), M.strecken(ref)
    d_ra, d_ar = _abstaende(sr, sa), _abstaende(sa, sr)
    mm = lambda d, f: round(1000 * float(f(d)), 1) if len(d) else float("nan")  # noqa: E731
    return {"engstellen": len(engstellen), "knoten": sum(len(k) for k, _ in auto),
            "knoten_ref": sum(len(k) for k, _ in ref),
            "ref_zu_auto_median_mm": mm(d_ra, np.median), "ref_zu_auto_max_mm": mm(d_ra, np.max),
            "auto_zu_ref_median_mm": mm(d_ar, np.median), "auto_zu_ref_max_mm": mm(d_ar, np.max),
            # Anteil der automatischen Linie, der weiter als 5 cm von jeder Referenz entfernt liegt (Fehlalarme)
            "auto_fern_anteil": round(float((d_ar > 0.05).mean()), 3) if len(d_ar) else float("nan")}


def cmd_bewerten(a: argparse.Namespace, opt: V.Options) -> int:
    import copy

    import engstellen as E
    # zwei Parametersätze: gleiche Einstellungen, einmal ohne und einmal mit KI-Modell
    p_regel = copy.copy(opt.eng_params)
    p_regel.ki_modell = None
    p_ki = copy.copy(opt.eng_params)
    p_ki.ki_modell = str(a.modell)
    zeilen = []
    for sek, poly, _ in _sektionen(a, opt):
        if not poly:
            continue
        for art, p in (("regeln", p_regel), ("ki", p_ki)):
            eng = E.detect(sek["qg"], sek["hg"], p, s=sek["s"])
            zeilen.append({"sektion": sek["name"], "verfahren": art, **vergleich(eng["engstellen"], poly)})
    if not zeilen:
        log.error("keine Sektion mit Referenz gefunden")
        return 1
    # Tabelle auf der Konsole, darunter Mittelwerte je Verfahren
    spalten = list(zeilen[0])
    print("  ".join(f"{s:>12}" if i > 1 else f"{s:<24}" if i == 0 else f"{s:<8}" for i, s in enumerate(spalten)))
    for z in zeilen:
        print("  ".join(f"{str(z[s]):>12}" if i > 1 else f"{z[s]:<24}" if i == 0 else f"{z[s]:<8}"
                        for i, s in enumerate(spalten)))
    def mittel(werte: list[float]) -> float:
        """Mittelwert ohne nan (nan = Sektion ohne Linie; Achtung: fällt dadurch aus dem Mittel)."""
        w = [x for x in werte if x == x]
        return float(np.mean(w)) if w else float("nan")

    for art in ("regeln", "ki"):
        zz = [z for z in zeilen if z["verfahren"] == art]
        print(f"Mittel {art:<7}: Ref->Auto Median {mittel([z['ref_zu_auto_median_mm'] for z in zz]):.1f} mm, "
              f"Max {mittel([z['ref_zu_auto_max_mm'] for z in zz]):.1f} mm, "
              f"Fehlalarm-Anteil {mittel([z['auto_fern_anteil'] for z in zz]):.3f}, "
              f"Knoten {sum(z['knoten'] for z in zz)} (Referenz {sum(z['knoten_ref'] for z in zz)})")
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=spalten, delimiter=";")
            w.writeheader()
            w.writerows(zeilen)
    return 0


# ---------------------------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    # gemeinsame Optionen: alle Optionen von verebnen.py (basis) und die Referenz-Quellen (ref)
    basis = V.parser(add_help=False)
    ref = argparse.ArgumentParser(add_help=False)
    ref.add_argument("--lue", type=Path, nargs="*", default=[], help="manuell erfasste .lue-Datei(en)")
    ref.add_argument("--berichte", type=Path, default=None,
                     help="Ordner mit JSON-Berichten von verebnen.py (im Editor bearbeitete Engstellen)")
    ref.add_argument("--auch-unbearbeitet", action="store_true",
                     help="auch nicht bearbeitete (automatische) Engstellen aus den Berichten als Referenz")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # drei Unterbefehle: export, train, bewerten
    sub = ap.add_subparsers(dest="befehl", required=True)
    e = sub.add_parser("export", parents=[basis, ref], help="Trainingsbeispiele (.npz) erzeugen")
    e.add_argument("--ziel", type=Path, required=True, help="Ordner für die Trainingsbeispiele")
    e.add_argument("--band", type=float, default=0.04,
                   help="belegte Zellen bis zu diesem Abstand [m] von der Referenz-Kante sind positiv")
    e.add_argument("--ohne-referenz-negativ", action="store_true",
                   help="Sektionen ohne Referenz als 'keine Engstelle' mitnehmen (nur wenn vollständig geprüft)")
    t = sub.add_parser("train", help="Modell trainieren")
    t.add_argument("beispiele", type=Path, help="Ordner mit .npz aus 'export'")
    t.add_argument("--modell", type=Path, default=Path("engstellen_ki.pt"))
    t.add_argument("--epochen", type=int, default=60)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--ausschnitt", type=int, default=256, help="Kantenlänge der Trainingsausschnitte [Zellen]")
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--basis", type=int, default=16, help="Kanäle der ersten Stufe (Modellgröße)")
    t.add_argument("--val-anteil", type=float, default=0.15)
    t.add_argument("--geraet", default="auto", help="auto, cuda, cuda:1 oder cpu")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("-v", "--verbose", action="store_true")
    b = sub.add_parser("bewerten", parents=[basis, ref], help="Regeln und KI mit den Referenzen vergleichen")
    b.add_argument("--modell", type=Path, required=True)
    b.add_argument("--csv", type=Path, default=None, help="Ergebnis zusätzlich als CSV (;-getrennt)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(levelname)-7s %(message)s")
    if a.befehl == "train":
        return cmd_train(a)
    # export/bewerten: Engstellen-Optionen wie verebnen.py; das KI-Modell selbst setzt nur 'bewerten' ein
    a.engstellen = True
    if a.eng_ki and a.befehl == "export":
        log.warning("--eng-ki wird beim Export ignoriert")
    a.eng_ki = None
    opt = V.optionen(a)
    return cmd_export(a, opt) if a.befehl == "export" else cmd_bewerten(a, opt)


if __name__ == "__main__":
    sys.exit(main())
