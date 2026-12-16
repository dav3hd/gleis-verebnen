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
- **Einstellungen links:** Verebnung, Rauschfilter, Engstellen (gestuftes Profil oder Polygon-Datei, Modus
  Schnitt/Hülle, Generalisierung, LUE-Vorlage), Ausgaben. Die Einstellungen und der letzte Ordner werden beim Schließen gespeichert.
- **Auswerten:** Alle angehakten Sektionen laufen im Hintergrund nacheinander. Ein Fehler in einer Sektion
  stoppt den Stapel nicht. „Abbrechen“ hält nach der aktuellen Sektion an.
- **Ergebnisse je Sektion** (Zeile anklicken): Kontrollplot, Engstellen-Tabelle (Seitenabstand, Einragtiefe,
  Knoten), Kontrollen und Protokoll. Ausgabe standardmäßig in `<Eingabeordner>/auswertung`.
- Die Auswertung nutzt denselben Rechenkern wie die Kommandozeile (`verebnen.process_pair`).
- **Knoten-Editor** (Reiter Engstellen → „Knoten bearbeiten …“ oder Doppelklick auf eine Engstelle):
  eigenes Fenster mit Kantenzug-Tabelle und Kontrollgrafik mit den Messpunkten des Schnitts.
  - **Kantenzug-Modell:** Die Reihenfolge der Tabellenzeilen ist die Reihenfolge im Kantenzug. Kanten gibt es
    nur zwischen aufeinanderfolgenden Zeilen; die Spalte „→ nächster“ zeigt per Haken, ob Zeile i mit Zeile
    i+1 verbunden ist. Ohne Haken endet ein Zug, die nächste Zeile beginnt einen neuen (in der Grafik grün
    umrandet). Eine eigene Kantentabelle gibt es daher nicht mehr.
  - Beim Öffnen werden ältere Sätze mit beliebigen Kanten in diese Form gebracht. Verzweigungen und Ringe
    werden aufgelöst, indem der betroffene Knoten am Anfang des nächsten Zugs wiederholt wird (Hinweis in
    der Infozeile).
  - Werte direkt in der Tabelle ändern (Komma oder Punkt).
  - *▲ / ▼* (Alt+↑ / Alt+↓): markierte Knoten in der Reihenfolge verschieben. Die Haken bleiben an ihrer
    Position, d. h. der Knoten wandert im Zug.
  - *Umkehren*: Reihenfolge der markierten Knoten umkehren; ein einzelner markierter Knoten steht für seinen
    ganzen Zug (z. B. damit ein Zug am Gleis beginnt).
  - *Verbinden / Trennen*: Kanten zwischen markierten aufeinanderfolgenden Zeilen setzen bzw. entfernen; bei
    einer einzelnen Zeile zur nächsten. Nicht benachbarte Knoten zuerst mit ▲/▼ nebeneinander bringen.
  - *Knoten einfügen*: hinter dem markierten Knoten. Liegt dort eine Kante, wird sie in der Mitte geteilt.
  - *Knoten löschen*: Die Nachbarn werden auf Wunsch verbunden.
  - *Einrasten*: markierte Knoten auf den nächsten Messpunkt setzen.
  - Grafik: Klick wählt einen Knoten, Strg+Klick mehrere, Ziehen verschiebt. Doppelklick setzt einen neuen
    Knoten. Zoom und Verschieben über die Werkzeugleiste.
  - **Einfügen nach dem markierten Knoten** (Knopf, Doppelklick, „Punkte setzen“): Der neue Knoten kommt
    zwischen den markierten und den folgenden Knoten; die alte Kante wird durch zwei neue ersetzt. Am Zugende
    wird der neue Knoten nur angehängt. Der Knopf setzt ihn in die Mitte der Kante, Klicks an die Klickstelle.
  - **„Punkte setzen“ (Zeichenmodus):** Jeder Klick in die Grafik setzt einen Knoten und verbindet ihn mit dem
    vorherigen. Eine gepunktete Vorschau-Linie zeigt die nächste Kante. Ein Klick auf einen vorhandenen
    Knoten setzt die Linie dort fort (ohne Markierung), verbindet ihn, wenn er in der Tabelle direkt
    benachbart ist, und übernimmt sonst seine Lage als neuen Knoten im Zug (z. B. Ring schließen). Rechtsklick beendet die Linie, der nächste Klick
    beginnt eine neue. Esc beendet den Modus. Mit „an Messpunkt einrasten“ springt ein Klick bis 15 Pixel
    neben einem Messpunkt auf diesen. Neue Knoten liegen in der Profilebene (s = 0).
  - **Kopieren/Einfügen:** Strg+C kopiert die markierten Knoten samt der Kanten zwischen ihnen; Strg+V (im
    selben oder einem anderen Editor-Fenster) fügt sie hinter dem markierten Knoten ein, mit denselben Kanten; ein durchgehender
    Zug wird dabei aufgetrennt und der Block eingespleißt.
    Text aus Excel oder einer Engstellen-CSV geht auch: je Zeile `QG HG [s]`, `Nr QG HG s` oder die sechs
    CSV-Spalten, getrennt durch Tabulator, Semikolon oder Leerzeichen, Dezimalkomma erlaubt; solche Zeilen
    werden als Kette verbunden.
  - **Mausrad:** Zoom um den Mauszeiger; „Zurück“/„Home“ der Werkzeugleiste stellen die Ansicht wieder her.
  - Rückgängig (Strg+Z), Zurücksetzen.
  - *Speichern* überschreibt `_E01.csv`, `_E01.lue` und `engstellen_gesamt.lue` und schreibt
    `_E01_kanten.csv` (Kante, Von, Bis). Im JSON-Bericht stehen `knoten_bearbeitet`/`kanten_bearbeitet`;
    die automatisch erkannten Knoten bleiben dort erhalten. Die Knoten-Nr. entspricht der .lue.
  - In der .lue werden beliebige Kanten als Satz 5003 (Kante-Nr, Von, Bis) geschrieben.
- **Engstellen löschen / neu anlegen** (Reiter Engstellen):
  - *Engstelle löschen*: löscht die markierte(n) Engstelle(n) einer Sektion; Strg+A markiert alle.
    Die Dateien `_E01.csv`, `_E01_kanten.csv` und `_E01.lue` werden entfernt, `.kor` und Gesamt-`.lue`
    neu geschrieben. Im JSON-Bericht stehen die gelöschten Nummern unter `geloescht`; sie werden nicht
    wieder vergeben.
  - *Neue Engstelle …*: legt in der markierten Sektion eine leere Engstelle mit der nächsten freien Nummer an
    und öffnet den Knoten-Editor im Modus „Punkte setzen“. Wird das Fenster ohne Speichern geschlossen,
    verschwindet die Engstelle wieder. Beim Speichern (mindestens 2 Knoten) werden CSV, Kanten-CSV, JSON,
    `.kor` und, mit LUE-Vorlage, `.lue` geschrieben.
  - Bei manuell erfassten oder bearbeiteten Engstellen werden Seite, Einragtiefe, kleinster Seitenabstand
    und niedrigster Punkt aus den gezeichneten Knoten und Kanten berechnet (`kennwerte_aus` im Bericht).

## Aufruf (Kommandozeile)
```
python verebnen.py <ordner | datei.meta | datei.laz ...> -o ausgabe \
    [--half-width 1.5] [--alpha-source meta|rails|cant] [--direction-source vector|angles] [--laz-out] \
    [--denoise [--denoise-cell 0.03] [--denoise-min 3] [--denoise-drop]] \
    [--engstellen [--profil datei.txt | --profil-halbbreite 2.60 --profil-hmin 0.00 --profil-hmax 5.00
                   --profil-gleis-halbbreite 1.00 --profil-hmin-gleis 0.05]
                  [--eng-modus schnitt|huelle] [--eng-schnitt 0.25] [--eng-vereinfachung 0.03]
                  [--eng-dichte 0.05] [--eng-vereinfachung-gleis 0.02] [--eng-alle-kanten] [--no-kor] [--kor-s-behalten] [--kor-nur-engstellen]
                  [--lue-vorlage vorlage.lue [--lue-objektart Bstg]]]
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
Als Engstelle gilt **jedes einzelne Objekt**, das in das Bezugsprofil einragt (Profil + 10 cm).
Standard-Profil: |QG| ≤ 2,60 m, HG 0,00 … 5,00 m. Im Gleisbereich |QG| < 1,00 m beginnt es erst bei 0,05 m,
damit die Schienen nicht als Engstelle zählen. Mit `--profil` lässt sich ein beliebiges Polygon laden
(je Zeile `QG HG`, Trennung Leerzeichen, `;` oder `,`).

**Modus** (`--eng-modus`):
- `schnitt` (Standard): Es werden nur Punkte mit |s| ≤ `--eng-schnitt` (0,25 m) um die Station verwendet.
  Das entspricht der manuellen Auswertung (Knoten-km ≈ Station). Personen oder Objekte, die woanders in der
  10-m-Sektion stehen, werden dadurch nicht erfasst.
- `huelle`: alle Punkte der Sektion (Hüllkurve).

Verfahren (`engstellen.py`):
1. Belegungsraster mit 1 cm Zellen im Analysefenster (Profil + 40 cm seitlich und oben).
   Dünn besetzte Bereiche (weniger Nachbarn als `--eng-dichte` × Median, Standard 5 %) werden ignoriert,
   damit Streupunkte über der Bahnsteigoberfläche keine Engstelle bilden. Lücken bis 3 cm werden geschlossen.
2. Objekte = zusammenhängende belegte Bereiche; Objekte unter 20 Punkten gelten als Rest-Rauschen.
3. Freien Raum vom Gleis aus fluten; seine Kontur ist die gleiszugewandte Kante aller Objekte.
4. **Einseitige Generalisierung** (Douglas-Peucker):
   - `--eng-vereinfachung` (3 cm): So weit darf die Linie **vor** der gemessenen Kante liegen (zum Gleis hin).
     Einspringende Ecken werden bis zu diesem Maß abgeschnitten. Das ist sicher, die Engstelle wird eher größer.
     Sollen Ecken genauer getroffen werden: 0,01–0,015.
   - `--eng-vereinfachung-gleis` (Standard 0,7 Rasterzellen = 7 mm): So weit darf die Linie **hinter** zum Gleis
     vorstehenden Messpunkten liegen. Vorspringende Ecken und Buckel unter diesem Maß bekommen keinen Knoten.
     Ein größerer Wert spart Knoten, **macht die Engstelle aber um bis zu diesen Betrag kleiner**. Zacken durch
     Streupunkte besser mit `--eng-dichte` (0,1–0,2) oder `--denoise` vermeiden.
5. **Nur sichtbare Kanten** (Standard): Es zählt nur freier Raum, der von der Gleisachse aus waagerecht ohne
   Hindernis erreichbar ist (mit 3 cm Toleranz für raue Kanten). Rückseiten von Masten/Signalen, die noch im
   Profil liegen, und Hohlräume in Gittermasten erzeugen so keine Knoten mehr. `--eng-alle-kanten` schaltet das ab.
6. Knoten auf den nächsten Messpunkt einrasten (mit seinem s), Ketten auf das Profil zuschneiden.
   Am Profilrand wird ein Schnittpunkt-Knoten eingefügt.
7. Ein Objekt, das vom Gleis aus vollständig verdeckt ist, wird trotzdem gemeldet. Seine Knoten sind dann
   der Objektumriss (Hinweis im Bericht).

Ausgaben je Objekt: `<Gleis>_<Station>_E01.csv` (Kette, Knoten, QG, HG, s, Station). Der Kopf enthält Seite,
Einragtiefe, kleinsten Seitenabstand zur Gleisachse, niedrigsten Punkt und Bezugsprofil. Dazu kommen die Layer
`ENGSTELLEN`/`PROFIL` in der DXF, die Darstellung im PNG und der Abschnitt `engstellen` im JSON-Bericht.
Rauschpunkte aus `--denoise` werden nicht verwendet.

**Knotenzahl einstellen** (gemessen an einem Gittermast und zwei Bahnsteigkanten):

| Einstellung | Mast | Bahnsteig 1 / 2 | Abstand zu Handknoten (Bahnsteig) |
|---|---|---|---|
| Standard (Vereinfachung 3 cm, Gleisseite auto) | 19 + 3 | 11 / 5 | Median 12–13 mm |
| Vereinfachung 5 cm, Gleisseite 2 cm | 10 + 3 | 7 / 3 | Median 12–22 mm |
| ohne Sichtprüfung (alter Stand), Standard | 102 + 7 | 11 / 5 | |

Für Signale und Masten (manuell ca. 10–15 Knoten) reduziert Vereinfachung 0,05 m und zur Gleisseite 0,02 m die
Knoten stark. Die Linie darf dann aber bis zu 2 cm hinter vorstehenden Messpunkten liegen, die Engstelle wird
dort also bis zu 2 cm kleiner gezeichnet. Wer das nicht will, lässt „zur Gleisseite“ auf auto und erhöht nur die
Vereinfachung. Rasterweite und Lückenschluss erst danach erhöhen, sie vergröbern auch die Lage der Kante.

### `.kor`-Ausgabe (Standard, `engstellen.kor`)
Alle ausgewerteten Profile eines Laufs stehen in einer ASCII-Datei, eine Zeile je Punkt:
```
Nummer      X (Rechtswert)  Y (Hochwert)   Z (Höhe)   Text
1000         4477079.5858   5703127.7326    96.8824   -iueb-3.1-sp1436.5
1001         4477080.6367   5703128.8997    96.8874   -iueb-3.1-sp1436.5
```
- **Nummern:** Profil k (in Stationierungsfolge 1, 2, 3 …) erhält den Block k·1000. k·1000 ist der Gleispunkt
  (Gleismitte SOK = `TrackCenter_m`), k·1000 + i der i-te Punkt der Engstellenzeichnung (höchstens 999).
  Mehrere Engstellen eines Profils werden nacheinander durchnummeriert (E01, E02 …). Jede Kette beginnt am
  gleisnächsten Ende, bearbeitete Engstellen in der Reihenfolge des Knoten-Editors.
- **X, Y, Z:** Weltkoordinaten im System der Punktwolke, aus QG/HG zurückgerechnet. Standardmäßig liegen die
  Punkte in der Profilebene (s = 0); `--kor-s-behalten` setzt sie an die tatsächliche Lage des Messpunkts.
- **Text:** `-iueb<Ist-Überhöhung>-sp<Ist-Spurweite>` in mm, aus `Cant_m` und `Gauge_m` der .meta.
  Die Überhöhung ist negativ, wenn die rechte Schiene höher liegt.
- Profile ohne Engstelle erscheinen nur mit dem Gleispunkt; `--kor-nur-engstellen` lässt sie weg.
  `--no-kor` schaltet die Ausgabe ab.
- Nach dem Speichern im Knoten-Editor wird die .kor neu geschrieben.

### `.lue`-Ausgabe (optional, `--lue-vorlage`)
Mit einer Vorlage-`.lue` wird je Engstelle eine Datei `<Gleis>_<Station>_E01.lue` geschrieben, dazu
`engstellen_gesamt.lue` mit allen Engstellen des Laufs (Objekt-Nr. fortlaufend). Das Format (feste Spalten,
CRLF, cp1252) wurde aus einer Beispieldatei abgeleitet (`lue.py`, Spaltenpositionen in `FELDER`):

| Satz | Inhalt | aus |
|---|---|---|
| 1003 Kopf | Objekt-Nr., Knotenzahl, km Beginn (Station − L/2 + 1 mm), Überhöhung [mm] (negativ: rechte Schiene höher), Seite, Mess-/Auswertedatum, Rechts-/Hochwert des Beginns | Meta + Ergebnis |
| 2603 Aufnahme | Messdatum, km Ende (Station + L/2 + 1 mm) | Meta |
| 3003 Code | Codezeichenfolge | **Vorlage** |
| 4003 Knoten | Nr., \|QG\|, HG, km (Station + s), Seite L/R | Ergebnis |
| 5003 Linien | Verbindung Knoten i → i+1 | erzeugt |

Alle übrigen Felder (Bearbeiter, Firma, Codes, Objektart usw.) werden unverändert aus der ersten Zeile der
jeweiligen Satzart der Vorlage übernommen. `--lue-objektart` überschreibt die Objektart. Bei überspannenden
Objekten wird Seite `R` geschrieben (Hinweis im Protokoll).

## KI-gestützte Erkennung (Branch `feature/ki`, experimentell)

Ein kleines neuronales Netz (U-Net, ca. 0,5 Mio. Parameter) entscheidet je belegter Rasterzelle, ob sie zur
gleiszugewandten Kante einer Engstelle gehört. Alles andere wird vor der Kantenbildung ausgeblendet, z. B.
Personen vor der Bahnsteigkante, Bewuchs, Rauschen oder Mast-Innenräume. Kontur, Vereinfachung, Einrasten
und Knoten laufen danach unverändert wie bei der Regel-Erkennung; die Parameter „Vereinfachung“ und
„zur Gleisseite“ steuern weiterhin die Knotenzahl.

- **Wirkbereich:** Das Modell filtert nur im Bezugsprofil plus 10 cm, weil die manuellen Referenzen am Profil
  enden. Außerhalb bleibt alles wie bei den Regeln.
- **Ohne Modell** (Standard) ändert sich nichts.

### Installation

```bash
# mit NVIDIA-Grafikkarte (CUDA 12.4; passende Variante siehe pytorch.org):
pip install torch --index-url https://download.pytorch.org/whl/cu124
# ohne Grafikkarte:
pip install -r requirements-ki.txt
python -c "import torch; print(torch.cuda.is_available())"   # True = GPU wird genutzt
```

### Ablauf

1. **Referenzen:** manuell erfasste Engstellen als `.lue` (Zuordnung zur Sektion über die km der Knoten)
   und/oder JSON-Berichte aus `verebnen.py`, deren Engstellen im Knoten-Editor bearbeitet wurden.
2. **Trainingsdaten exportieren:** je Sektion eine `.npz` (Merkmale + Zielmaske). Die Engstellen-Parameter
   (Profil, `--eng-zelle`, `--eng-schnitt`, `--denoise` …) wie bei der späteren Auswertung angeben.
   ```bash
   python ki.py export messdaten/ --ziel training/ --lue manuell1.lue manuell2.lue --berichte auswertung/
   ```
   Positiv sind belegte Zellen bis `--band` (Standard 4 cm) von einer Referenz-Kante.
   `--ohne-referenz-negativ` nimmt Sektionen ohne Referenz als „keine Engstelle“ mit, aber nur, wenn diese
   wirklich vollständig geprüft sind.
3. **Trainieren** (GPU automatisch, sonst CPU):
   ```bash
   python ki.py train training/ --modell engstellen_ki.pt --epochen 60
   ```
   15 % der Sektionen dienen zur Validierung; gespeichert wird das Modell mit dem besten F1-Wert.
   Der Verlauf steht in `engstellen_ki.json`. Mit `--basis 32` wird das Netz größer.
4. **Bewerten:** Regeln und KI gegen die Referenzen.
   ```bash
   python ki.py bewerten messdaten/ --modell engstellen_ki.pt --lue manuell1.lue --csv bewertung.csv
   ```
   Spalten: Knotenzahl, Abstand Referenz→Auto (Median/Max in mm, wird etwas übersehen?), Auto→Referenz
   (Median/Max) und `auto_fern_anteil` (Anteil der automatischen Linie > 5 cm von jeder Referenz =
   Fehlalarme). Für eine ehrliche Bewertung Sektionen verwenden, die nicht im Training waren.
5. **Anwenden:** `python verebnen.py messdaten/ --engstellen --eng-ki engstellen_ki.pt
   [--eng-ki-schwelle 0.5]` oder in der GUI unter Engstellen → „KI-Modell“. Kleinere Schwelle = vorsichtiger.
   Der Bericht enthält unter `engstellen.ki` die Zahl der belegten und behaltenen Zellen.

**Datenmenge:** Für ein brauchbares Modell grob 100–300 Sektionen mit Referenz, gemischt aus Bahnsteigen,
Masten, Signalen und Fällen mit Störungen (Personen, Bewuchs). Das Modell gilt nur für die Rasterweite, mit
der es trainiert wurde. `.pt`, `.npz` und `training/` sind in `.gitignore`, weil sie aus Messdaten entstehen.

**Dateien:** `ki_merkmale.py` (Rastermerkmale, Zielmasken, Referenzen; ohne PyTorch), `ki_modell.py`
(U-Net, Training, Vorhersage), `ki.py` (Kommandozeile), `test_ki.py` (synthetischer Bahnsteig mit Person:
Regeln finden 2 Engstellen, das trainierte Modell nur den Bahnsteig).

## Kontrollen
Schienenpunkte QG ≈ ∓Gauge/2, HG ≈ 0 (1 mm); |R−L| ≈ Gauge; t·(R−L) ≈ 0; Azimut aus t ≈ `AzimuthAngle_rad`;
CRS aus dem LAZ-Header; Abbruch, wenn TrackCenter außerhalb der Bounding Box liegt (falsches Koordinatensystem).

## Ausgaben je Querschnitt (`<TrackName>_<Station>`)
CSV (QG, HG, s, intensity, classification, RGB), DXF (Layer PUNKTE/SCHIENEN/URSPRUNG), PNG-Kontrollplot,
JSON-Bericht, optional LAZ mit X=QG, Y=HG, Z=s. Dazu `zusammenfassung.json` für den Batch.

## Tests / Demo
```
pytest test_verebnen.py test_engstellen.py test_gui.py test_lue.py test_knoten.py test_kor.py test_ki.py   # test_ki.py wird ohne PyTorch übersprungen
python make_demo.py demo_daten && python verebnen.py demo_daten -o ausgabe --laz-out --denoise
```
`make_demo.py` erzeugt synthetische Querschnitte aus der Beispiel-Meta, inklusive verstreuter Rauschpunkte über dem Gleis.
