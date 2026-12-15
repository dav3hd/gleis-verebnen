# gleis-verebnen

Verebnet einen Gleisquerschnitt aus einer LAZ-Punktwolke anhand der zugehörigen `.meta`-Datei
ins gedrehte Gleiskoordinatensystem (QG/HG), bezogen auf die Station des Gleispunktes (`Chainage_m`).

## Installation
```
pip install -r requirements.txt
```

## Aufruf
```
python verebnen.py <ordner | datei.meta | datei.laz ...> -o ausgabe \
    [--half-width 1.5] [--alpha-source meta|rails|cant] [--direction-source vector|angles] [--laz-out]
```
Ein Ordner wird im Batch-Modus verarbeitet (alle Paare `<name>.meta` / `<name>.laz`).

## Transformation
- Ursprung c = `TrackCenter_m`; t = normierter `DirectionVector_m`, n = (t_y, −t_x, 0) normiert (nach rechts), v = n × t
- d = p − c; s = d·t; q = d·n; h = d·v; Filter |s| ≤ `SectionLength_m`/2
- QG = q·cos α + h·sin α; HG = −q·sin α + h·cos α
- α aus `InclinationCw_rad` (Standard), aus den Schienenpunkten oder aus `asin(Cant_m/CantBase_m)`;
  das Vorzeichen wird so gewählt, dass beide Schienenpunkte HG ≈ 0 ergeben.

## Kontrollen
Schienenpunkte QG ≈ ∓Gauge/2, HG ≈ 0 (1 mm); |R−L| ≈ Gauge; t·(R−L) ≈ 0; Azimut aus t ≈ `AzimuthAngle_rad`;
CRS aus dem LAZ-Header; Abbruch, wenn TrackCenter außerhalb der Bounding Box liegt (falsches Koordinatensystem).

## Ausgaben je Querschnitt (`<TrackName>_<Station>`)
CSV (QG, HG, s, intensity, classification, RGB), DXF (Layer PUNKTE/SCHIENEN/URSPRUNG), PNG-Kontrollplot,
JSON-Bericht, optional LAZ mit X=QG, Y=HG, Z=s. Dazu `zusammenfassung.json` für den Batch.

## Tests / Demo
```
pytest
python make_demo.py demo_daten && python verebnen.py demo_daten -o ausgabe --laz-out
```
`make_demo.py` erzeugt synthetische Querschnitte aus der Beispiel-Meta.
