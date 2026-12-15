# gleis-verebnen

Verebnet einen Gleisquerschnitt aus einer LAZ-Punktwolke anhand der zugehörigen `.meta`-Datei
ins gedrehte Gleiskoordinatensystem (QG/HG), bezogen auf die Station des Gleispunktes (`Chainage_m`).

## Installation
```
pip install -r requirements.txt
```

## GUI
```
python gui.py            # oder unter Windows: start_gui.bat
python gui.py <ordner>   # Ordner direkt laden
```
- **Eingabeordner wählen:** Alle Paare `<name>.meta` / `<name>.laz` mit gleichem Namen werden als Sektionen
  gelistet. Dateien ohne Partner erscheinen rot mit Hinweis und werden übersprungen.
- **Einstellungen links:** Verebnung, Rauschfilter, Engstellen (Profil als Rechteck oder Polygon-Datei),
  Ausgaben. Die Einstellungen und der letzte Ordner werden beim Schließen gespeichert.
- **Auswerten:** Alle angehakten Sektionen laufen im Hintergrund nacheinander. Ein Fehler in einer Sektion
  stoppt den Stapel nicht. „Abbrechen“ hält nach der aktuellen Sektion an.
- **Ergebnisse je Sektion** (Zeile anklicken): Kontrollplot, Engstellen-Tabelle (Seitenabstand, Einragtiefe,
  Knoten), Kontrollen und Protokoll. Ausgabe standardmäßig in `<Eingabeordner>/auswertung`.
- Die Auswertung nutzt denselben Rechenkern wie die Kommandozeile (`verebnen.process_pair`).

## Aufruf (Kommandozeile)
```
python verebnen.py <ordner | datei.meta | datei.laz ...> -o ausgabe \
    [--half-width 1.5] [--alpha-source meta|rails|cant] [--direction-source vector|angles] [--laz-out] \
    [--denoise [--denoise-cell 0.03] [--denoise-min 3] [--denoise-drop]] \
    [--engstellen [--profil datei.txt | --profil-halbbreite 2.60 --profil-hmin 0.05 --profil-hmax 5.00]]
```
Ein Ordner wird im Batch-Modus verarbeitet (alle Paare `<name>.meta` / `<name>.laz`).

## Transformation
- Ursprung c = `TrackCenter_m`; t = normierter `DirectionVector_m`, n = (t_y, −t_x, 0) normiert (nach rechts), v = n × t
- d = p − c; s = d·t; q = d·n; h = d·v; Filter |s| ≤ `SectionLength_m`/2
- QG = q·cos α + h·sin α; HG = −q·sin α + h·cos α
- α aus `InclinationCw_rad` (Standard), aus den Schienenpunkten oder aus `asin(Cant_m/CantBase_m)`;
  das Vorzeichen wird so gewählt, dass beide Schienenpunkte HG ≈ 0 ergeben.

## Rauschfilter (`--denoise`)
Läuft nach der Verebnung in der QG/HG-Ebene. Längs laufende Objekte (Fahrdraht, Kabel, Geländer) fallen dort
auf einen dichten Fleck zusammen und bleiben erhalten; vereinzelte Streupunkte bleiben vereinzelt.

- Rasterfilter, Zellgröße `--denoise-cell` (Standard 0.03 m): für jeden Punkt werden die Punkte in der eigenen
  und den 8 Nachbarzellen gezählt (ohne den Punkt selbst). Weniger als `--denoise-min` (Standard 3) → Rauschen.
  Die 3x3-Nachbarschaft vermeidet die Randeffekte einer reinen Zellbelegung (Quadtree).
- Vollständig vektorisiert mit numpy, keine weitere Abhängigkeit: ca. 0.1 s für 1 Mio. Punkte.
- Standard: **markieren** statt löschen. Spalte `noise` in der CSV, Layer `RAUSCHEN` in der DXF,
  orange im PNG, `classification = 7` in der Ausgabe-LAZ. `--denoise-drop` entfernt die Punkte stattdessen.
- Der JSON-Bericht (`denoise`) enthält Anzahl, Anteil, Laufzeit und die Perzentile 1/5/50 % der
  Nachbarzahlen. Daran lassen sich die Parameter auf die Punktdichte abstimmen. Ebenfalls gezählt
  werden Punkte, die im Eingangs-LAZ schon als Klasse 7/18 (Rauschen) markiert sind.

## Engstellen (`--engstellen`)
Als Engstelle gilt **jedes einzelne Objekt**, das mit mindestens einem Messpunkt in das Bezugsprofil einragt.
Standard ist ein Rechteck |QG| ≤ 2,60 m, 0,05 m < HG ≤ 5,00 m (Profil + 10 cm). Mit `--profil` lässt sich
ein beliebiges Polygon laden (je Zeile `QG HG`, Trennung Leerzeichen, `;` oder `,`).

Verfahren (`engstellen.py`):
1. Belegungsraster mit 1 cm Zellen im Analysefenster (Profil + 40 cm seitlich und oben), Lücken bis 3 cm schließen.
2. Objekte = zusammenhängende belegte Bereiche; Objekte unter 20 Punkten gelten als Rest-Rauschen.
3. Freien Raum vom Gleis aus fluten; seine Kontur ist die gleiszugewandte Kante aller Objekte.
4. Kontur mit Douglas-Peucker vereinfachen (`--eng-vereinfachung`, 1 cm), Eckpunkte je Objekt zu
   Knotenketten zusammenfassen und auf den nächsten Messpunkt einrasten.
5. Ein Objekt, das vom Gleis aus vollständig verdeckt ist, wird trotzdem gemeldet; seine Knoten sind dann
   der Objektumriss (Hinweis im Bericht).

Ausgaben je Objekt: `<Gleis>_<Station>_E01.csv` (Kette, Knoten, QG, HG) mit Kopf (Seite, Einragtiefe,
kleinster Seitenabstand zur Gleisachse, niedrigster Punkt, Bezugsprofil). Dazu Layer `ENGSTELLEN`/`PROFIL`
in der DXF, Darstellung im PNG und Abschnitt `engstellen` im JSON-Bericht. Rauschpunkte aus `--denoise`
werden nicht verwendet.

**Offen:** Ausgabe als `.lue`-Datei (DB-Lichtraumdatenbank). Das Format ist nicht öffentlich dokumentiert;
der Writer folgt, sobald eine Beispieldatei oder die Spezifikation vorliegt.

## Kontrollen
Schienenpunkte QG ≈ ∓Gauge/2, HG ≈ 0 (1 mm); |R−L| ≈ Gauge; t·(R−L) ≈ 0; Azimut aus t ≈ `AzimuthAngle_rad`;
CRS aus dem LAZ-Header; Abbruch, wenn TrackCenter außerhalb der Bounding Box liegt (falsches Koordinatensystem).

## Ausgaben je Querschnitt (`<TrackName>_<Station>`)
CSV (QG, HG, s, intensity, classification, RGB), DXF (Layer PUNKTE/SCHIENEN/URSPRUNG), PNG-Kontrollplot,
JSON-Bericht, optional LAZ mit X=QG, Y=HG, Z=s. Dazu `zusammenfassung.json` für den Batch.

## Tests / Demo
```
pytest test_verebnen.py test_engstellen.py test_gui.py
python make_demo.py demo_daten && python verebnen.py demo_daten -o ausgabe --laz-out --denoise
```
`make_demo.py` erzeugt synthetische Querschnitte aus der Beispiel-Meta, inklusive verstreuter Rauschpunkte über dem Gleis.
