#!/usr/bin/env python3
"""Grafische Oberfläche für die Gleisquerschnitt-Verebnung und Engstellen-Erkennung.

Start:  python gui.py
Ein Ordner mit Paaren <name>.meta / <name>.laz (gleicher Name je Sektion) wird eingelesen,
alle oder ausgewählte Sektionen werden ausgewertet. Die Auswertung läuft in einem
Hintergrund-Thread; Ergebnisse, Kontrollen, Engstellen und der Kontrollplot werden je Sektion
angezeigt. Rechenkern ist verebnen.process_pair (identisch zur Kommandozeile).

Aufbau:
  scan_folder      Ordner nach Paaren .meta/.laz durchsuchen
  Worker           wertet die Sektionen nacheinander im Hintergrund-Thread aus (Oberfläche bleibt bedienbar)
  MainWindow       Hauptfenster: links Einstellungen, Mitte Sektionstabelle, unten Reiter
                   (Kontrollplot, Engstellen, Kontrollen, Protokoll); öffnet den Knoten-Editor
Ablauf: Ordner laden -> build_options() liest die Felder -> Worker -> _on_result füllt die Tabelle.
"""
from __future__ import annotations

import logging
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QSettings, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QAction, QColor, QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit,
    QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSpinBox, QSplitter, QTableWidget,
    QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

import verebnen as V

APP_NAME = "Gleisquerschnitt-Auswertung"
LAZ_SUFFIXES = (".laz", ".las")


# ----------------------------------------------------------------------------- Ordner einlesen
@dataclass
class SectionEntry:
    """Eine Sektion im Eingabeordner; meta/laz = None, wenn die Partnerdatei fehlt."""
    name: str
    meta: Path | None
    laz: Path | None

    @property
    def ok(self) -> bool:
        return self.meta is not None and self.laz is not None

    @property
    def problem(self) -> str:
        if self.meta is None:
            return "keine .meta-Datei mit gleichem Namen"
        if self.laz is None:
            return "keine .laz-Datei mit gleichem Namen"
        return ""


def scan_folder(folder: Path) -> list[SectionEntry]:
    """Sucht Paare <name>.meta / <name>.laz (Endung ohne Beachtung der Groß-/Kleinschreibung).
    Dateien ohne Partner werden mit Problembeschreibung zurückgegeben."""
    metas: dict[str, Path] = {}
    lazs: dict[str, Path] = {}
    for f in sorted(folder.iterdir()):
        if not f.is_file():
            continue
        suf = f.suffix.lower()
        if suf == ".meta":
            metas[f.stem] = f
        elif suf in LAZ_SUFFIXES:
            # .laz hat Vorrang vor .las bei gleichem Namen
            if f.stem not in lazs or suf == ".laz":
                lazs[f.stem] = f
    names = sorted(set(metas) | set(lazs))
    return [SectionEntry(n, metas.get(n), lazs.get(n)) for n in names]


# ----------------------------------------------------------------------------- Hintergrund-Auswertung
class _LogBridge(QObject):
    # Qt-Signal als Brücke: Log-Meldungen aus dem Rechen-Thread sicher in den Oberflächen-Thread bringen
    message = Signal(str, int)


class QtLogHandler(logging.Handler):
    """Leitet Log-Meldungen des Rechenkerns thread-sicher an die Oberfläche weiter."""

    def __init__(self) -> None:
        super().__init__()
        self.bridge = _LogBridge()
        self.setFormatter(logging.Formatter("%(levelname)-7s %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.bridge.message.emit(self.format(record), record.levelno)
        except RuntimeError:  # Fenster bereits geschlossen
            pass


class Worker(QObject):
    """Wertet die Liste (Tabellenzeile, Sektion) nacheinander aus; läuft in einem QThread.
    Meldet Fortschritt und Ergebnisse über Signale, die Oberfläche reagiert darauf."""
    started_section = Signal(int, str)
    finished_section = Signal(int, object)     # (Zeilenindex, SectionResult)
    progress = Signal(int, int)
    done = Signal(list)

    def __init__(self, jobs: list[tuple[int, SectionEntry]], opt: V.Options) -> None:
        super().__init__()
        self.jobs = jobs
        self.opt = opt
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        results: list[V.SectionResult] = []
        for k, (row, entry) in enumerate(self.jobs):
            if self._cancel:
                V.log.warning("Abgebrochen – %d von %d Sektionen ausgewertet", k, len(self.jobs))
                break
            self.started_section.emit(row, entry.name)
            try:
                res = V.process_pair(entry.meta, entry.laz, self.opt)
            except Exception as exc:  # Fehler einer Sektion stoppt den Stapel nicht
                V.log.error("%s: %s", entry.name, exc)
                V.log.debug(traceback.format_exc())
                res = V.SectionResult(entry.name, False, error=str(exc))
            results.append(res)
            self.finished_section.emit(row, res)
            self.progress.emit(k + 1, len(self.jobs))
        # Am Ende Sammeldateien für alle ausgewerteten Sektionen schreiben (Übersicht, Gesamt-.lue, .kor)
        if results:
            V.write_summary(results, self.opt.out_dir)
            V.write_lue_gesamt(results, self.opt.out_dir, self.opt.lue_vorlage)
            try:
                V.write_kor_gesamt(results, self.opt.out_dir, self.opt)
            except Exception as exc:
                V.log.error(".kor: %s", exc)
        self.done.emit(results)


# ----------------------------------------------------------------------------- Hilfs-Widgets
def _dspin(value: float, lo: float, hi: float, step: float, decimals: int, suffix: str = " m") -> QDoubleSpinBox:
    """Zahlenfeld mit Nachkommastellen (Standard-Einheit Meter)."""
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(decimals)
    w.setSingleStep(step)
    w.setValue(value)
    w.setSuffix(suffix)
    return w


def _ispin(value: int, lo: int, hi: int) -> QSpinBox:
    w = QSpinBox()
    w.setRange(lo, hi)
    w.setValue(value)
    return w


def _item(text: Any, align_right: bool = False) -> QTableWidgetItem:
    """Nicht editierbare Tabellenzelle."""
    it = QTableWidgetItem("" if text is None else str(text))
    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
    if align_right:
        it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
    return it


class ImageView(QLabel):
    """Zeigt ein PNG seitenverhältnistreu skaliert an."""

    def __init__(self) -> None:
        super().__init__("Noch keine Auswertung")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(200, 150)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self._pix: QPixmap | None = None

    def set_image(self, path: str | None) -> None:
        self._pix = QPixmap(path) if path and Path(path).exists() else None
        if self._pix is None or self._pix.isNull():
            self._pix = None
            self.setText("Kein Kontrollplot vorhanden")
        self._update()

    def resizeEvent(self, ev: Any) -> None:  # noqa: N802
        self._update()
        super().resizeEvent(ev)

    def _update(self) -> None:
        if self._pix is not None:
            self.setPixmap(self._pix.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


# ----------------------------------------------------------------------------- Hauptfenster
# Spalten der Sektionstabelle und Hintergrundfarben für den Status
COLS = ["", "Sektion", "Status", "Station", "Punkte", "α [rad]", "Rauschen", "Engstellen", "Kontrollen"]
C_CHECK, C_NAME, C_STATUS, C_STATION, C_POINTS, C_ALPHA, C_NOISE, C_ENG, C_CHECKS = range(len(COLS))
OK_COLOR, WARN_COLOR, ERR_COLOR, RUN_COLOR = QColor("#d8f0dd"), QColor("#fff1c9"), QColor("#f8d4d0"), QColor("#dbe8f7")


class MainWindow(QMainWindow):
    def __init__(self, settings: QSettings | None = None) -> None:
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1500, 900)
        # Einstellungen werden beim Schließen gespeichert; Tests übergeben eine eigene Datei
        self.settings = settings if settings is not None else QSettings("gleis-verebnen", "gui")
        self.entries: list[SectionEntry] = []                 # Sektionen im Ordner (= Tabellenzeilen)
        self.results: dict[int, V.SectionResult] = {}         # Tabellenzeile -> Ergebnis
        self.editoren: dict[tuple[int, int], Any] = {}        # (Zeile, Engstellen-Nr.) -> offener Knoten-Editor
        self.thread: QThread | None = None
        self.worker: Worker | None = None

        # Log-Meldungen des Rechenkerns im Reiter „Protokoll“ anzeigen
        self.log_handler = QtLogHandler()
        self.log_handler.bridge.message.connect(self._append_log)
        V.log.addHandler(self.log_handler)
        V.log.setLevel(logging.INFO)
        V.log.propagate = False
        for lib in ("matplotlib", "ezdxf"):
            logging.getLogger(lib).setLevel(logging.WARNING)

        self._build_ui()
        self._load_settings()

    # ---------------------------------------------------------------- Aufbau
    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)

        # Ordnerwahl
        folders = QFormLayout()
        self.in_edit = QLineEdit()
        self.in_edit.setPlaceholderText("Ordner mit <name>.meta und <name>.laz")
        self.in_edit.editingFinished.connect(lambda: self.load_folder(Path(self.in_edit.text())))
        b_in = QPushButton("Ordner wählen …")
        b_in.clicked.connect(self._choose_input)
        row_in = QHBoxLayout()
        row_in.addWidget(self.in_edit)
        row_in.addWidget(b_in)
        self.out_edit = QLineEdit()
        self.out_edit.setPlaceholderText("Standard: <Eingabeordner>/auswertung")
        b_out = QPushButton("Ordner wählen …")
        b_out.clicked.connect(self._choose_output)
        row_out = QHBoxLayout()
        row_out.addWidget(self.out_edit)
        row_out.addWidget(b_out)
        folders.addRow("Eingabe:", row_in)
        folders.addRow("Ausgabe:", row_out)
        root.addLayout(folders)

        # links Einstellungen, rechts (oben Sektionstabelle / unten Reiter)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(self._build_settings())

        mid = QSplitter(Qt.Vertical)
        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(C_NAME, QHeaderView.Stretch)
        self.table.itemSelectionChanged.connect(self._show_selected)
        mid.addWidget(self.table)

        # Reiter: Kontrollplot | Engstellen (Tabelle + Knöpfe) | Kontrollen | Protokoll
        self.tabs = QTabWidget()
        self.image = ImageView()
        self.tabs.addTab(self.image, "Kontrollplot")
        self.eng_table = QTableWidget(0, 8)
        self.eng_table.setHorizontalHeaderLabels(
            ["Nr", "Seite", "Seitenabstand [m]", "bei HG [m]", "niedrigster HG [m]", "Einragtiefe [m]", "Knoten",
             "Hinweis"])
        self.eng_table.verticalHeader().setVisible(False)
        self.eng_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.eng_table.horizontalHeader().setStretchLastSection(True)
        self.eng_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.eng_table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.eng_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.eng_table.cellDoubleClicked.connect(lambda r, c: self.knoten_bearbeiten(r))
        eng_box = QWidget()
        el = QVBoxLayout(eng_box)
        el.setContentsMargins(0, 0, 0, 0)
        eb = QHBoxLayout()
        self.b_knoten = QPushButton("Knoten bearbeiten …")
        self.b_knoten.setToolTip("Knoten und Kanten der markierten Engstelle als Tabelle bearbeiten "
                                 "(auch per Doppelklick auf die Zeile)")
        self.b_knoten.clicked.connect(lambda: self.knoten_bearbeiten(self.eng_table.currentRow()))
        eb.addWidget(self.b_knoten)
        self.b_eng_neu = QPushButton("Neue Engstelle …")
        self.b_eng_neu.setToolTip("Engstelle in der markierten Sektion von Hand zeichnen")
        self.b_eng_neu.clicked.connect(self.engstelle_neu)
        self.b_eng_del = QPushButton("Engstelle löschen")
        self.b_eng_del.setToolTip("Markierte Engstelle(n) samt CSV/.lue löschen (Strg+A: alle der Sektion)")
        self.b_eng_del.clicked.connect(lambda: self.engstellen_loeschen())
        eb.addWidget(self.b_eng_neu)
        eb.addWidget(self.b_eng_del)
        eb.addStretch(1)
        el.addLayout(eb)
        el.addWidget(self.eng_table)
        self.tabs.addTab(eng_box, "Engstellen")
        self.chk_table = QTableWidget(0, 5)
        self.chk_table.setHorizontalHeaderLabels(["Kontrolle", "Wert", "Abweichung", "Toleranz", "Status"])
        self.chk_table.verticalHeader().setVisible(False)
        self.chk_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.chk_table.horizontalHeader().setStretchLastSection(True)
        self.tabs.addTab(self.chk_table, "Kontrollen")
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(20000)
        self.tabs.addTab(self.log_view, "Protokoll")
        mid.addWidget(self.tabs)
        mid.setSizes([320, 560])
        split.addWidget(mid)
        split.setSizes([360, 1140])
        root.addWidget(split, 1)

        # Steuerleiste
        bar = QHBoxLayout()
        self.b_all = QPushButton("Alle auswählen")
        self.b_all.clicked.connect(lambda: self._check_all(True))
        self.b_none = QPushButton("Keine")
        self.b_none.clicked.connect(lambda: self._check_all(False))
        self.progress = QProgressBar()
        self.progress.setFormat("%v / %m Sektionen")
        self.status = QLabel("")
        self.b_run = QPushButton("Auswerten")
        self.b_run.setDefault(True)
        self.b_run.setMinimumWidth(140)
        self.b_run.clicked.connect(self.start)
        self.b_cancel = QPushButton("Abbrechen")
        self.b_cancel.setEnabled(False)
        self.b_cancel.clicked.connect(self.cancel)
        self.b_open = QPushButton("Ausgabeordner öffnen")
        self.b_open.clicked.connect(self._open_output)
        for w in (self.b_all, self.b_none):
            bar.addWidget(w)
        bar.addWidget(self.progress, 1)
        bar.addWidget(self.status)
        for w in (self.b_open, self.b_cancel, self.b_run):
            bar.addWidget(w)
        root.addLayout(bar)
        self.setCentralWidget(central)

        m = self.menuBar().addMenu("Datei")
        a = QAction("Ordner öffnen …", self)
        a.triggered.connect(self._choose_input)
        m.addAction(a)
        a = QAction("Beenden", self)
        a.triggered.connect(self.close)
        m.addAction(a)

    def _build_settings(self) -> QWidget:
        """Linke Spalte: Gruppen Verebnung, Rauschfilter, Engstellen, Ausgaben.
        Die Felder werden in build_options() zu verebnen.Options zusammengesetzt."""
        box = QWidget()
        lay = QVBoxLayout(box)

        g = QGroupBox("Verebnung")
        f = QFormLayout(g)
        self.hw_auto = QCheckBox("aus .meta (SectionLength_m / 2)")
        self.hw = _dspin(1.5, 0.05, 50.0, 0.1, 3)
        self.hw_auto.toggled.connect(lambda on: self.hw.setEnabled(not on))
        f.addRow("Filter |s| ≤", self.hw_auto)
        f.addRow("", self.hw)
        self.alpha_src = QComboBox()
        self.alpha_src.addItem("InclinationCw_rad (.meta)", "meta")
        self.alpha_src.addItem("aus Schienenpunkten", "rails")
        self.alpha_src.addItem("asin(Cant / CantBase)", "cant")
        f.addRow("Überhöhung α:", self.alpha_src)
        self.dir_src = QComboBox()
        self.dir_src.addItem("DirectionVector_m", "vector")
        self.dir_src.addItem("Azimut + Längsneigung", "angles")
        f.addRow("Gleisrichtung t:", self.dir_src)
        lay.addWidget(g)

        g = QGroupBox("Rauschfilter")
        g.setCheckable(True)
        self.g_denoise = g
        f = QFormLayout(g)
        self.dn_cell = _dspin(0.03, 0.002, 1.0, 0.005, 3)
        self.dn_min = _ispin(3, 1, 1000)
        self.dn_drop = QCheckBox("Rauschpunkte entfernen (statt markieren)")
        f.addRow("Zellgröße:", self.dn_cell)
        f.addRow("Min. Nachbarn:", self.dn_min)
        f.addRow(self.dn_drop)
        lay.addWidget(g)

        g = QGroupBox("Engstellen")
        g.setCheckable(True)
        self.g_eng = g
        f = QFormLayout(g)
        self.pr_hw = _dspin(2.60, 0.5, 10.0, 0.05, 3)
        self.pr_hmin = _dspin(0.00, -1.0, 5.0, 0.01, 3)
        self.pr_hmax = _dspin(5.00, 0.5, 15.0, 0.1, 3)
        self.pr_ghw = _dspin(1.00, 0.0, 3.0, 0.05, 3)
        self.pr_hmin_g = _dspin(0.05, -1.0, 1.0, 0.01, 3)
        f.addRow("Profil |QG| ≤", self.pr_hw)
        f.addRow("Profil HG von", self.pr_hmin)
        f.addRow("Profil HG bis", self.pr_hmax)
        f.addRow("Gleisbereich |QG| <", self.pr_ghw)
        f.addRow("  dort HG von", self.pr_hmin_g)
        self.pr_file = QLineEdit()
        self.pr_file.setPlaceholderText("optional: Polygon-Datei (QG HG je Zeile)")
        b = QPushButton("…")
        b.setMaximumWidth(30)
        b.clicked.connect(self._choose_profile)
        r = QHBoxLayout()
        r.addWidget(self.pr_file)
        r.addWidget(b)
        f.addRow("Profil-Datei:", r)
        self.eng_cell = _dspin(0.01, 0.002, 0.2, 0.005, 3)
        self.eng_simpl = _dspin(0.03, 0.001, 0.5, 0.005, 3)
        self.eng_simpl.setToolTip("Generalisierung: so weit darf die Linie VOR der gemessenen Kante (zum Gleis hin) "
                                  "liegen; einspringende Ecken werden bis zu diesem Maß abgeschnitten. "
                                  "Größer = weniger Knoten; die Engstelle wird dadurch nicht kleiner.")
        self.eng_gap = _dspin(0.03, 0.0, 0.5, 0.01, 3)
        self.eng_dichte = _dspin(0.05, 0.0, 1.0, 0.01, 2, "")
        self.eng_dichte.setToolTip("Punkte mit weniger Nachbarn als dieser Anteil des Medians werden ignoriert")
        self.eng_modus = QComboBox()
        self.eng_modus.addItem("Schnitt um die Station", "schnitt")
        self.eng_modus.addItem("Hülle der ganzen Sektion", "huelle")
        self.eng_schnitt = _dspin(0.25, 0.01, 10.0, 0.05, 3)
        self.eng_modus.currentIndexChanged.connect(
            lambda: self.eng_schnitt.setEnabled(self.eng_modus.currentData() == "schnitt"))
        f.addRow("Modus:", self.eng_modus)
        f.addRow("Schnitt |s| ≤", self.eng_schnitt)
        f.addRow("Rasterweite:", self.eng_cell)
        f.addRow("Vereinfachung:", self.eng_simpl)
        self.eng_simpl_g = _dspin(0.0, 0.0, 0.2, 0.005, 3)
        self.eng_simpl_g.setSpecialValueText("auto (0,7 × Raster)")
        self.eng_simpl_g.setToolTip("Generalisierung: so weit darf die Linie HINTER zum Gleis vorstehenden Messpunkten "
                                    "liegen. Größer = weniger Knoten, aber die Engstelle wird um bis zu diesen Betrag "
                                    "kleiner gezeichnet. Klein halten (auto = 0,7 × Raster).")
        f.addRow("  zur Gleisseite:", self.eng_simpl_g)
        self.eng_sicht = QCheckBox("nur vom Gleis sichtbare Kanten (Rückseiten/Hohlräume ignorieren)")
        self.eng_sicht.setChecked(True)
        f.addRow(self.eng_sicht)
        f.addRow("Lücken schließen bis:", self.eng_gap)
        f.addRow("Mindestdichte (rel.):", self.eng_dichte)
        # optionales KI-Modell: leer = rein regelbasiert; Schwelle = ab welcher Wahrscheinlichkeit eine Zelle bleibt
        self.eng_ki = QLineEdit()
        self.eng_ki.setPlaceholderText("optional: KI-Modell (.pt), leer = nur Regeln")
        self.eng_ki.setToolTip("Mit ki.py trainiertes Modell: blendet vor der Kantenbildung Personen, Bewuchs usw. "
                               "aus. Benötigt PyTorch; mit NVIDIA-Grafikkarte wird automatisch die GPU genutzt.")
        b = QPushButton("…")
        b.setMaximumWidth(30)
        b.clicked.connect(self._choose_ki)
        r = QHBoxLayout()
        r.addWidget(self.eng_ki)
        r.addWidget(b)
        f.addRow("KI-Modell:", r)
        self.eng_ki_schwelle = _dspin(0.5, 0.05, 0.95, 0.05, 2, "")
        self.eng_ki_schwelle.setToolTip("Mindestwahrscheinlichkeit, ab der eine Zelle als Engstellen-Kante gilt. "
                                        "Kleiner = vorsichtiger (weniger wird ausgeblendet)")
        f.addRow("  KI-Schwelle:", self.eng_ki_schwelle)
        self.o_kor = QCheckBox("engstellen.kor schreiben (Profil k: Gleispunkt k·1000, Punkte k·1000+i)")
        self.o_kor_s = QCheckBox(".kor: Punkte an tatsächlicher Lage (sonst Profilebene s = 0)")
        self.o_kor_nur = QCheckBox(".kor: nur Profile mit Engstelle")
        for w_ in (self.o_kor, self.o_kor_s, self.o_kor_nur):
            f.addRow(w_)
        self.lue_file = QLineEdit()
        self.lue_file.setPlaceholderText("optional: Vorlage-.lue (ohne: keine .lue)")
        b = QPushButton("…")
        b.setMaximumWidth(30)
        b.clicked.connect(self._choose_lue)
        r = QHBoxLayout()
        r.addWidget(self.lue_file)
        r.addWidget(b)
        f.addRow("LUE-Vorlage:", r)
        self.lue_art = QLineEdit()
        self.lue_art.setPlaceholderText("leer = aus Vorlage")
        self.lue_art.setMaxLength(20)
        f.addRow("LUE-Objektart:", self.lue_art)
        lay.addWidget(g)

        g = QGroupBox("Ausgaben")
        f = QVBoxLayout(g)
        f.addWidget(QLabel("CSV und JSON-Bericht werden immer geschrieben."))
        self.o_png = QCheckBox("PNG-Kontrollplot")
        self.o_dxf = QCheckBox("DXF (bei Millionen Punkten langsam/groß)")
        self.o_laz = QCheckBox("LAZ mit X=QG, Y=HG, Z=s")
        for w in (self.o_png, self.o_dxf, self.o_laz):
            f.addWidget(w)
        lay.addWidget(g)
        lay.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(box)
        scroll.setMinimumWidth(330)
        return scroll

    # ---------------------------------------------------------------- Einstellungen
    _SETTINGS = {
        "hw_auto": ("hw_auto", "check", True), "hw": ("hw", "value", 1.5),
        "alpha": ("alpha_src", "combo", "meta"), "dir": ("dir_src", "combo", "vector"),
        "denoise": ("g_denoise", "check", True), "dn_cell": ("dn_cell", "value", 0.03),
        "dn_min": ("dn_min", "value", 3), "dn_drop": ("dn_drop", "check", False),
        "eng": ("g_eng", "check", True), "pr_hw": ("pr_hw", "value", 2.60), "pr_hmin": ("pr_hmin", "value", 0.00),
        "pr_hmax": ("pr_hmax", "value", 5.00), "pr_file": ("pr_file", "text", ""),
        "eng_cell": ("eng_cell", "value", 0.01), "eng_simpl": ("eng_simpl", "value", 0.03),
        "eng_simpl_g": ("eng_simpl_g", "value", 0.0), "eng_sicht": ("eng_sicht", "check", True),
        "eng_gap": ("eng_gap", "value", 0.03), "o_png": ("o_png", "check", True),
        "o_dxf": ("o_dxf", "check", False), "o_laz": ("o_laz", "check", False),
        "pr_ghw": ("pr_ghw", "value", 1.00), "pr_hmin_g": ("pr_hmin_g", "value", 0.05),
        "eng_modus": ("eng_modus", "combo", "schnitt"), "eng_schnitt": ("eng_schnitt", "value", 0.25),
        "eng_dichte": ("eng_dichte", "value", 0.05), "eng_ki": ("eng_ki", "text", ""),
        "eng_ki_schwelle": ("eng_ki_schwelle", "value", 0.5), "lue_file": ("lue_file", "text", ""),
        "lue_art": ("lue_art", "text", ""),
        "o_kor": ("o_kor", "check", True), "o_kor_s": ("o_kor_s", "check", False),
        "o_kor_nur": ("o_kor_nur", "check", False),
    }

    def _load_settings(self) -> None:
        """Gespeicherte Feldwerte (QSettings, unter Windows in der Registry) wiederherstellen."""
        for key, (attr, kind, default) in self._SETTINGS.items():
            w = getattr(self, attr)
            v = self.settings.value(key, default)
            if kind == "check":
                w.setChecked(v in (True, "true", "1", 1))
            elif kind == "value":
                w.setValue(type(default)(v))
            elif kind == "combo":
                i = w.findData(v)
                w.setCurrentIndex(max(i, 0))
            else:
                w.setText(str(v))
        if self.pr_hmax.value() <= self.pr_hmin.value():  # unplausible gespeicherte Werte zurücksetzen
            self.pr_hmin.setValue(0.00)
            self.pr_hmax.setValue(5.00)
        if self.pr_file.text() and not Path(self.pr_file.text()).is_file():
            self.pr_file.clear()
        if self.lue_file.text() and not Path(self.lue_file.text()).is_file():
            self.lue_file.clear()
        self.eng_schnitt.setEnabled(self.eng_modus.currentData() == "schnitt")
        self.hw.setEnabled(not self.hw_auto.isChecked())
        last = self.settings.value("input", "")
        if last and Path(last).is_dir():
            self.out_edit.setText(self.settings.value("output", ""))
            self.load_folder(Path(last))

    def _save_settings(self) -> None:
        for key, (attr, kind, _) in self._SETTINGS.items():
            w = getattr(self, attr)
            v = {"check": lambda: w.isChecked(), "value": lambda: w.value(),
                 "combo": lambda: w.currentData(), "text": lambda: w.text()}[kind]()
            self.settings.setValue(key, v)
        self.settings.setValue("input", self.in_edit.text())
        self.settings.setValue("output", self.out_edit.text())

    def closeEvent(self, ev: Any) -> None:  # noqa: N802
        if self.thread is not None and self.thread.isRunning():
            if QMessageBox.question(self, APP_NAME, "Die Auswertung läuft noch. Nach der aktuellen Sektion "
                                    "abbrechen und beenden?") != QMessageBox.Yes:
                ev.ignore()
                return
            self.cancel()
            self.thread.quit()
            self.thread.wait()
        self._save_settings()
        V.log.removeHandler(self.log_handler)
        super().closeEvent(ev)

    # ---------------------------------------------------------------- Ordner
    def _choose_input(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Eingabeordner wählen", self.in_edit.text() or str(Path.home()))
        if d:
            self.load_folder(Path(d))

    def _choose_output(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Ausgabeordner wählen", self.out_dir_str() or str(Path.home()))
        if d:
            self.out_edit.setText(d)

    def _choose_profile(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Profil-Datei wählen", "", "Text (*.txt *.csv *.dat);;Alle (*)")
        if f:
            self.pr_file.setText(f)

    def _choose_ki(self) -> None:
        """Dateiauswahl für das KI-Modell (.pt aus ki.py train)."""
        f, _ = QFileDialog.getOpenFileName(self, "KI-Modell wählen", "", "PyTorch-Modell (*.pt);;Alle (*)")
        if f:
            self.eng_ki.setText(f)

    def _choose_lue(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "LUE-Vorlage wählen", "", "LUE (*.lue);;Alle (*)")
        if f:
            self.lue_file.setText(f)

    def out_dir_str(self) -> str:
        if self.out_edit.text().strip():
            return self.out_edit.text().strip()
        return str(Path(self.in_edit.text()) / "auswertung") if self.in_edit.text().strip() else ""

    def load_folder(self, folder: Path) -> None:
        """Ordner einlesen und die Sektionstabelle neu füllen (vollständige Paare sind angehakt)."""
        if not folder.is_dir():
            if str(folder).strip():
                QMessageBox.warning(self, APP_NAME, f"Ordner nicht gefunden:\n{folder}")
            return
        self.in_edit.setText(str(folder))
        self.entries = scan_folder(folder)
        self.results.clear()
        self.table.setRowCount(len(self.entries))
        for r, e in enumerate(self.entries):
            chk = QTableWidgetItem()
            if e.ok:
                chk.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                chk.setCheckState(Qt.Checked)
            else:
                chk.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self.table.setItem(r, C_CHECK, chk)
            self.table.setItem(r, C_NAME, _item(e.name))
            for c in range(C_STATUS, len(COLS)):
                self.table.setItem(r, c, _item(""))
            self._set_status(r, "bereit" if e.ok else e.problem, None if e.ok else ERR_COLOR)
        n_ok = sum(e.ok for e in self.entries)
        self.status.setText(f"{n_ok} Sektion(en) gefunden" + (
            f", {len(self.entries) - n_ok} ohne Partnerdatei" if n_ok < len(self.entries) else ""))
        self.progress.setRange(0, max(n_ok, 1))
        self.progress.setValue(0)
        self._append_log(f"Ordner geladen: {folder} – {self.status.text()}", logging.INFO)
        if self.entries:
            self.table.selectRow(0)

    def _check_all(self, on: bool) -> None:
        for r, e in enumerate(self.entries):
            if e.ok:
                self.table.item(r, C_CHECK).setCheckState(Qt.Checked if on else Qt.Unchecked)

    # ---------------------------------------------------------------- Optionen
    def build_options(self) -> V.Options:
        """Alle Einstellfelder in ein verebnen.Options-Objekt übersetzen (wie die Kommandozeilen-Optionen)."""
        import engstellen as E
        opt = V.Options(
            out_dir=Path(self.out_dir_str()),
            half_width=None if self.hw_auto.isChecked() else self.hw.value(),
            alpha_source=self.alpha_src.currentData(), direction_source=self.dir_src.currentData(),
            laz_out=self.o_laz.isChecked(), write_dxf=self.o_dxf.isChecked(), write_png=self.o_png.isChecked(),
            denoise=self.g_denoise.isChecked(), denoise_cell=self.dn_cell.value(), denoise_min=self.dn_min.value(),
            denoise_drop=self.dn_drop.isChecked(), engstellen=self.g_eng.isChecked())
        if opt.engstellen:
            if self.pr_hmax.value() <= self.pr_hmin.value():
                raise ValueError("Profil: HG bis muss größer als HG von sein")
            pf = self.pr_file.text().strip()
            prof = E.load_profile(pf) if pf else E.rect_profile(self.pr_hw.value(), self.pr_hmin.value(),
                                                                 self.pr_hmax.value(), self.pr_ghw.value(),
                                                                 self.pr_hmin_g.value())
            opt.eng_params = E.EngstellenParams(profile=prof, cell=self.eng_cell.value(),
                                                simplify=self.eng_simpl.value(), close_r=self.eng_gap.value(),
                                                simplify_gleisseite=self.eng_simpl_g.value() or None,
                                                nur_sichtbar=self.eng_sicht.isChecked(),
                                                min_dichte_rel=self.eng_dichte.value(),
                                                ki_modell=self.eng_ki.text().strip() or None,
                                                ki_schwelle=self.eng_ki_schwelle.value())
            if opt.eng_params.ki_modell and not Path(opt.eng_params.ki_modell).is_file():
                raise ValueError(f"KI-Modell nicht gefunden: {opt.eng_params.ki_modell}")
            opt.eng_modus = self.eng_modus.currentData()
            opt.kor = self.o_kor.isChecked()
            opt.kor_s_behalten = self.o_kor_s.isChecked()
            opt.kor_nur_engstellen = self.o_kor_nur.isChecked()
            opt.eng_schnitt = self.eng_schnitt.value()
            lf = self.lue_file.text().strip()
            if lf:
                if not Path(lf).is_file():
                    raise ValueError(f"LUE-Vorlage nicht gefunden: {lf}")
                opt.lue_vorlage = Path(lf)
                opt.lue_objektart = self.lue_art.text().strip() or None
        return opt

    # ---------------------------------------------------------------- Auswertung
    def selected_jobs(self) -> list[tuple[int, SectionEntry]]:
        return [(r, e) for r, e in enumerate(self.entries)
                if e.ok and self.table.item(r, C_CHECK).checkState() == Qt.Checked]

    def start(self) -> None:
        """Auswertung der angehakten Sektionen starten: Optionen prüfen, betroffene Editoren schließen,
        Worker in einem eigenen Thread starten und seine Signale verbinden."""
        jobs = self.selected_jobs()
        if not jobs:
            QMessageBox.information(self, APP_NAME, "Keine Sektion ausgewählt.")
            return
        try:
            opt = self.build_options()
        except Exception as exc:
            QMessageBox.warning(self, APP_NAME, f"Einstellungen ungültig:\n{exc}")
            return
        self._save_settings()
        betroffen = [(k, ed) for k, ed in self.editoren.items() if any(k[0] == j for j, _ in jobs)]
        if any(ed.isVisible() and ed.geaendert for _, ed in betroffen) and QMessageBox.question(
                self, APP_NAME, "Im Knoten-Editor gibt es ungespeicherte Änderungen. Die Neuauswertung "
                "verwirft sie. Trotzdem auswerten?") != QMessageBox.Yes:
            return
        for (r, nr), ed in betroffen:              # Ergebnis wird neu berechnet -> Editor schließen
                ed.geaendert = False
                ed.close()
                del self.editoren[(r, nr)]
        for r, _ in jobs:
            self.results.pop(r, None)
            self._set_status(r, "wartet", None)
            for c in range(C_STATION, len(COLS)):
                self.table.item(r, c).setText("")
        self.progress.setRange(0, len(jobs))
        self.progress.setValue(0)
        self._append_log(f"Auswertung von {len(jobs)} Sektion(en) nach {opt.out_dir}", logging.INFO)

        self.run_opt = opt
        self.thread = QThread(self)
        self.worker = Worker(jobs, opt)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.started_section.connect(lambda r, n: self._set_status(r, "läuft …", RUN_COLOR))
        self.worker.finished_section.connect(self._on_result)
        self.worker.progress.connect(lambda i, n: self.progress.setValue(i))
        self.worker.done.connect(self._on_done)
        self.worker.done.connect(self.thread.quit)
        self.thread.finished.connect(self.worker.deleteLater)
        self._set_running(True)
        self.thread.start()

    def cancel(self) -> None:
        if self.worker is not None:
            self.worker.cancel()
            self.status.setText("Abbruch nach aktueller Sektion …")

    def _set_running(self, on: bool) -> None:
        for w in (self.b_run, self.b_all, self.b_none, self.in_edit, self.out_edit):
            w.setEnabled(not on)
        self.b_cancel.setEnabled(on)

    def _on_result(self, row: int, res: V.SectionResult) -> None:
        """Eine Sektion ist fertig: Ergebnis merken und die Tabellenzeile füllen."""
        self.results[row] = res
        rep = res.report
        if res.error:
            self._set_status(row, "Fehler: " + res.error, ERR_COLOR)
        else:
            failed = [c["name"] for c in rep.get("checks", []) if not c["ok"]]
            self._set_status(row, "OK" if not failed else "Warnung", OK_COLOR if not failed else WARN_COLOR)
            self.table.item(row, C_STATION).setText(f"{rep['station_m']:.3f}")
            self.table.item(row, C_POINTS).setText(f"{rep['filter']['points_output']:,}".replace(",", "."))
            self.table.item(row, C_ALPHA).setText(f"{rep['alpha']['value_rad']:+.6f}")
            dn = rep.get("denoise") or {}
            self.table.item(row, C_NOISE).setText(str(dn.get("noise_points", "–")) if dn.get("enabled") else "–")
            eng = rep.get("engstellen")
            self.table.item(row, C_ENG).setText(str(len(eng["objekte"])) if eng else "–")
            self.table.item(row, C_CHECKS).setText("alle OK" if not failed else ", ".join(failed))
        if self.table.currentRow() == row:
            self._show_selected()

    def _on_done(self, results: list) -> None:
        self._set_running(False)
        n_err = sum(1 for r in results if r.error)
        n_warn = sum(1 for r in results if not r.error and not r.ok)
        self.status.setText(f"Fertig: {len(results)} ausgewertet, {n_warn} Warnung(en), {n_err} Fehler")
        self._append_log(self.status.text(), logging.INFO)
        self.worker = None

    # ---------------------------------------------------------------- Anzeige
    def _set_status(self, row: int, text: str, color: QColor | None) -> None:
        it = self.table.item(row, C_STATUS)
        it.setText(text)
        for c in range(len(COLS)):
            cell = self.table.item(row, c)
            if cell is not None:
                cell.setBackground(color if color is not None else QColor(Qt.transparent))

    def _show_selected(self) -> None:
        """Reiter für die markierte Sektion füllen: Kontrollplot, Engstellen-Tabelle, Kontrollen."""
        row = self.table.currentRow()
        res = self.results.get(row)
        self.eng_table.setRowCount(0)
        self.chk_table.setRowCount(0)
        if res is None or res.error:
            self.image.set_image(None)
            self.image.setText("Fehler: " + res.error if res is not None and res.error else "Noch nicht ausgewertet")
            return
        rep = res.report
        self.image.set_image(rep.get("outputs", {}).get("png"))
        eng = rep.get("engstellen") or {}
        objs = eng.get("objekte", [])
        self.eng_table.setRowCount(len(objs))
        for i, o in enumerate(objs):
            ks = o.get("kleinster_seitenabstand") or {}
            npkt = o.get("niedrigster_punkt") or {}

            def fmt(v: Any, f: str) -> str:
                return "–" if v is None else format(v, f)
            hin = [o.get("hinweis") or ""]
            if o.get("neu") and "bearbeitet" not in o:
                hin.append("noch nicht gespeichert")
            elif o.get("bearbeitet") and o.get("hinweis") != "manuell erfasst":
                hin.append("manuell bearbeitet")
            if o.get("ragt_ein") is False:
                hin.append("ragt nicht in das Profil")
            vals = [f"E{o['nr']:02d}", o["seite"], fmt(ks.get("abstand_gleisachse_m"), ".3f"),
                    fmt(ks.get("HG"), "+.3f"), fmt(npkt.get("HG"), "+.3f"), fmt(o.get("einragtiefe_m"), ".3f"),
                    o["anzahl_knoten"], "; ".join(x for x in hin if x)]
            for c, v in enumerate(vals):
                self.eng_table.setItem(i, c, _item(v, align_right=c in (2, 3, 4, 5, 6)))
        self.tabs.setTabText(1, f"Engstellen ({len(objs)})" if eng else "Engstellen")
        checks = rep.get("checks", [])
        self.chk_table.setRowCount(len(checks))
        for i, c in enumerate(checks):
            unit = c["unit"]
            scale, u = (1000.0, "mm") if unit == "m" else (1000.0, "mrad")
            vals = [c["name"], f"{c['value']:+.6f} {unit}", f"{c['deviation'] * scale:+.3f} {u}",
                    f"{c['tolerance'] * scale:g} {u}", "OK" if c["ok"] else "WARNUNG"]
            for k, v in enumerate(vals):
                it = _item(v, align_right=k in (1, 2, 3))
                if k == 4:
                    it.setBackground(OK_COLOR if c["ok"] else WARN_COLOR)
                self.chk_table.setItem(i, k, it)

    # ---------------------------------------------------------------- Knoten-Editor
    def knoten_bearbeiten(self, eng_row: int):
        """Knoten-Editor für die Engstelle in Zeile eng_row öffnen (je Engstelle höchstens ein Fenster)."""
        from knoten_editor import KnotenEditor
        row = self.table.currentRow()
        res = self.results.get(row)
        if res is None or res.error or eng_row < 0:
            QMessageBox.information(self, APP_NAME, "Bitte zuerst eine ausgewertete Engstelle markieren.")
            return None
        objs = (res.report.get("engstellen") or {}).get("objekte", [])
        if eng_row >= len(objs):
            return None
        nr = objs[eng_row]["nr"]
        key = (row, nr)
        ed = self.editoren.get(key)
        if ed is None or not ed.isVisible():
            ed = KnotenEditor(res, nr, row, self)
            ed.gespeichert.connect(self._knoten_gespeichert)
            ed.geschlossen.connect(self._editor_geschlossen)
            self.editoren[key] = ed
        ed.show()
        ed.raise_()
        ed.activateWindow()
        return ed

    def _ausgewaehlte_sektion(self) -> tuple[int, V.SectionResult | None]:
        row = self.table.currentRow()
        res = self.results.get(row)
        if res is None or res.error or not (res.report.get("engstellen") is not None):
            QMessageBox.information(self, APP_NAME, "Bitte zuerst eine mit Engstellen-Erkennung ausgewertete "
                                    "Sektion markieren.")
            return row, None
        return row, res

    def engstelle_neu(self):
        """Leere Engstelle anlegen und den Editor dafür öffnen; ohne Speichern wird sie wieder verworfen."""
        import knoten as K
        row, res = self._ausgewaehlte_sektion()
        if res is None:
            return None
        nr = K.neue_engstelle(res)
        self._show_selected()
        objs = res.report["engstellen"]["objekte"]
        i = next(k for k, o in enumerate(objs) if o["nr"] == nr)
        self.eng_table.selectRow(i)
        self._append_log(f"{res.name}: neue Engstelle E{nr:02d} angelegt – Punkte in die Grafik klicken, "
                         "dann speichern", logging.INFO)
        return self.knoten_bearbeiten(i)

    def engstellen_loeschen(self, bestaetigt: bool = False) -> None:
        """Markierte Engstellen samt Dateien löschen und Sammelausgaben neu schreiben."""
        import knoten as K
        row, res = self._ausgewaehlte_sektion()
        if res is None:
            return
        objs = res.report["engstellen"]["objekte"]
        zeilen = sorted({i.row() for i in self.eng_table.selectionModel().selectedRows()})
        nrs = [objs[i]["nr"] for i in zeilen if i < len(objs)]
        if not nrs:
            QMessageBox.information(self, APP_NAME, "Bitte die zu löschende(n) Engstelle(n) markieren.")
            return
        namen = ", ".join(f"E{n:02d}" for n in nrs)
        if not bestaetigt and QMessageBox.question(
                self, APP_NAME, f"{res.name}: {namen} löschen?\n\nDie zugehörigen CSV- und .lue-Dateien werden "
                "entfernt, .kor und Gesamt-.lue neu geschrieben.") != QMessageBox.Yes:
            return
        for n in nrs:
            ed = self.editoren.pop((row, n), None)
            if ed is not None:
                ed.geaendert = False
                ed.close()
            K.engstelle_loeschen(res, n)
        self._append_log(f"{res.name}: {namen} gelöscht", logging.INFO)
        self._ausgaben_aktualisieren(row)

    def _editor_geschlossen(self, row: int, nr: int) -> None:
        """Editor geschlossen: nie gespeicherte neue Engstelle wieder entfernen."""
        import knoten as K
        res = self.results.get(row)
        if res is not None and res.report.get("engstellen") and K.verwerfen_falls_neu(res, nr):
            self._append_log(f"{res.name}: neue Engstelle E{nr:02d} verworfen (nicht gespeichert)", logging.INFO)
            if self.table.currentRow() == row:
                self._show_selected()

    def _knoten_gespeichert(self, row: int, nr: int) -> None:
        res = self.results.get(row)
        if res is None:
            return
        self._append_log(f"{res.name}: Engstelle E{nr:02d} manuell bearbeitet und gespeichert", logging.INFO)
        self._ausgaben_aktualisieren(row)

    def _ausgaben_aktualisieren(self, row: int) -> None:
        """Nach manuellen Änderungen: Gesamt-.lue, .kor und Anzeige der Sektion aktualisieren."""
        res = self.results.get(row)
        if res is None:
            return
        n_eng = sum(1 for o in res.report["engstellen"]["objekte"] if not (o.get("neu") and "bearbeitet" not in o))
        self.table.item(row, C_ENG).setText(str(n_eng))
        vorlage = res.lue_vorlage
        out = Path(res.report["outputs"]["json"]).parent
        gleicher_ordner = [self.results[r] for r in sorted(self.results) if not self.results[r].error
                           and Path(self.results[r].report["outputs"]["json"]).parent == out]
        if vorlage is not None:
            done = [r for r in gleicher_ordner if r.lue_vorlage == vorlage]
            fn = V.write_lue_gesamt(done, out, vorlage)
            if fn:
                self._append_log(f"Gesamt-.lue aktualisiert: {fn}", logging.INFO)
        opt = getattr(self, "run_opt", None)
        if opt is not None and opt.kor:
            try:
                fn = V.write_kor_gesamt(gleicher_ordner, out, opt)
                if fn:
                    self._append_log(f".kor aktualisiert: {fn}", logging.INFO)
            except Exception as exc:
                self._append_log(f".kor: {exc}", logging.ERROR)
        if self.table.currentRow() == row:
            self._show_selected()

    def _append_log(self, text: str, level: int) -> None:
        """Meldung im Protokoll-Reiter anhängen (Fehler rot, Warnungen gelb)."""
        if level >= logging.ERROR:
            text = f'<span style="color:#b3261e">{text}</span>'
        elif level >= logging.WARNING:
            text = f'<span style="color:#9a6700">{text}</span>'
        else:
            text = text.replace("<", "&lt;")
        self.log_view.appendHtml(f'<pre style="margin:0">{text}</pre>')

    def _open_output(self) -> None:
        d = Path(self.out_dir_str())
        if d.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(d)))
        else:
            QMessageBox.information(self, APP_NAME, f"Ausgabeordner existiert noch nicht:\n{d}")


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    w = MainWindow()
    if len(sys.argv) > 1 and Path(sys.argv[1]).is_dir():
        w.load_folder(Path(sys.argv[1]))
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
