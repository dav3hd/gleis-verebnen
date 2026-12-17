"""Knoten-Editor: Knoten und Kanten einer Engstelle als Tabelle bearbeiten, mit Kontrollgrafik.

- Knotentabelle (Nr, QG, HG, s): Werte direkt ändern (Komma oder Punkt).
- Die Reihenfolge der Zeilen ist der Kantenzug; Spalte „→ nächster“ = Kante zur nächsten Zeile.
- Knoten einfügen / löschen, ▲/▼ verschieben (Alt+↑/↓), Umkehren, Verbinden/Trennen.
- Grafik: Klick wählt den nächsten Knoten (Strg = hinzufügen), Ziehen verschiebt ihn,
  Doppelklick setzt einen neuen Knoten nach dem markierten (zwischen ihm und dem folgenden).
- Zeichenmodus „Punkte setzen“: jeder Klick setzt einen Knoten und verbindet ihn mit dem vorherigen;
  Klick auf einen vorhandenen Knoten: Nachbar -> verbinden, sonst seine Lage übernehmen; Rechtsklick beendet
  die Linie; optional Einrasten auf den nächsten Messpunkt.

Aufbau der Klasse KnotenEditor:
  _build            Fenster aufbauen (links Tabelle + Knöpfe, rechts Grafik, unten Info + Speichern)
  _refresh / _draw  Tabelle und Grafik aus dem Datenmodell self.ks (knoten.KnotenSatz) neu aufbauen
  Aktionen          Knöpfe -> Methode von self.ks; vorher _merken() für Rückgängig
  Maus              Klick, Ziehen, Doppelklick, Zeichenmodus, Mausrad-Zoom
Alle Änderungen laufen über self.ks; die Anzeige wird danach immer komplett neu aufgebaut.
- Strg+C / Strg+V: Knoten (mit ihren Kanten) zwischen Engstellen kopieren; auch Text aus Excel/CSV.
- Mausrad: Zoom um den Mauszeiger.
- Rückgängig (Strg+Z), Zurücksetzen, Speichern (CSV, Kanten-CSV, .lue, JSON).
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QDialog, QHBoxLayout, QHeaderView, QLabel, QMessageBox, QPushButton,
    QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

import knoten as K

PICK_PX = 10          # Fangradius in Pixeln für Klick auf Knoten


class _OhneAspektHinweis(logging.Filter):
    """matplotlib meldet bei gleichem Maßstab + festen Grenzen, dass es eine Achse erweitert – gewollt."""
    def filter(self, record: logging.LogRecord) -> bool:
        return "fulfill fixed data aspect" not in record.getMessage()


logging.getLogger("matplotlib.axes._base").addFilter(_OhneAspektHinweis())
ZOOM_FAKTOR = 1.25    # je Mausrad-Raste

# Kanten der zuletzt im Editor kopierten Knoten (die Zwischenablage selbst enthält nur Text)
_ABLAGE: dict[str, Any] = {"text": None, "kanten": None}


def _zahl(text: str) -> float:
    return float(text.strip().replace(",", "."))


class KnotenEditor(QDialog):
    # Signale an das Hauptfenster: nach dem Speichern Ausgaben aktualisieren, beim Schließen aufräumen
    gespeichert = Signal(int, int)        # (Tabellenzeile der Sektion, Engstellen-Nr.)
    geschlossen = Signal(int, int)

    def __init__(self, res: Any, nr: int, row: int = -1, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.res, self.nr, self.row = res, nr, row
        rep = res.report
        self.station = float(rep["station_m"])
        obj = next(o for o in rep["engstellen"]["objekte"] if o["nr"] == nr)
        self.seite = obj["seite"]
        self.neu = bool(obj.get("neu")) and "bearbeitet" not in obj
        # Ausgangsstand: bearbeiteter Stand aus dem Bericht, sonst .lue-Objekt, sonst erkannte Ketten
        lo = next((x for x in res.lue_objekte if getattr(x, "nr", None) == nr), None)
        ks = (K.KnotenSatz.aus_lue_objekt(lo, self.station) if lo is not None and "knoten_bearbeitet" not in obj
              else K.KnotenSatz.aus_report_objekt(obj))
        # Im Editor ist die Tabellenreihenfolge der Kantenzug (Kanten nur zwischen aufeinanderfolgenden Zeilen)
        self.ks, self.umbau_hinweise = ks.als_kantenzug()
        self.original = self.ks.kopie()                  # für „Zurücksetzen“
        self.profil = np.array(rep["engstellen"]["profil"])
        self.punkte = res.eng_punkte                     # Messpunkte (QG, HG) als grauer Hintergrund
        self.undo: list[K.KnotenSatz] = []               # Rückgängig: Kopien früherer Stände
        self.geaendert = False
        self._refreshing = False
        self._drag: int | None = None
        self.mit_lue = lo is not None and res.lue_vorlage is not None

        self.setWindowTitle(f"Knoten E{nr:02d} – {rep['name']}")
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.resize(980, 600)
        self._build()
        self._refresh(view=True)
        if self.umbau_hinweise:
            self.info.setText(self.info.text() + '<br><span style="color:#9a6700">' + " · ".join(self.umbau_hinweise)
                              + "</span>")
        if self.neu:
            self.setWindowTitle(f"Neue Engstelle E{nr:02d} – {rep['name']}")
            self.b_setzen.setChecked(True)

    # ------------------------------------------------------------------ UI
    def _build(self) -> None:
        lay = QVBoxLayout(self)
        split = QSplitter(Qt.Horizontal)

        # --- linke Seite: Knotentabelle und Knöpfe
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        kopf = QLabel(f"<b>Kantenzug</b> – Zeilenfolge = Reihenfolge im Zug "
                      f"(QG rechts positiv, km = {self.station:.3f} + s)")
        kopf.setWordWrap(True)
        ll.addWidget(kopf)
        self.t_kn = QTableWidget(0, 5)
        self.t_kn.setHorizontalHeaderLabels(["Nr", "QG [m]", "HG [m]", "s [m]", "→ nächster"])
        self.t_kn.horizontalHeaderItem(4).setToolTip("Haken = Kante zum Knoten in der nächsten Zeile; "
                                                     "ohne Haken endet der Kantenzug hier")
        self.t_kn.verticalHeader().setVisible(False)
        self.t_kn.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.t_kn.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeToContents)
        self.t_kn.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.t_kn.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.t_kn.itemChanged.connect(self._kn_changed)
        self.t_kn.itemSelectionChanged.connect(lambda: self._draw(view=False))
        ll.addWidget(self.t_kn, 3)
        r = QHBoxLayout()
        self.b_ins = QPushButton("Knoten einfügen")
        self.b_ins.setToolTip("Zwischen dem markierten und dem folgenden Knoten (Mitte der Kante; die alte Kante wird "
                              "ersetzt). Am Kettenende 5 cm daneben, an den markierten angeschlossen.")
        self.b_ins.clicked.connect(self.knoten_einfuegen)
        self.b_del = QPushButton("Knoten löschen")
        self.b_del.clicked.connect(self.knoten_loeschen)
        self.b_snap = QPushButton("Einrasten")
        self.b_snap.setToolTip("Markierte Knoten auf den nächsten Messpunkt setzen")
        self.b_snap.clicked.connect(self.einrasten)
        self.b_snap.setEnabled(self.punkte is not None and len(self.punkte) > 0)
        for b in (self.b_ins, self.b_del, self.b_snap):
            r.addWidget(b)
        ll.addLayout(r)
        r1 = QHBoxLayout()
        self.b_hoch = QPushButton("▲")
        self.b_hoch.setToolTip("Markierte Knoten in der Reihenfolge eine Position nach vorn (Alt+↑)")
        self.b_hoch.clicked.connect(lambda: self.verschieben(-1))
        self.b_runter = QPushButton("▼")
        self.b_runter.setToolTip("Markierte Knoten in der Reihenfolge eine Position nach hinten (Alt+↓)")
        self.b_runter.clicked.connect(lambda: self.verschieben(1))
        self.b_umk = QPushButton("Umkehren")
        self.b_umk.setToolTip("Reihenfolge der markierten Knoten umkehren; ein einzelner markierter Knoten steht "
                              "für seinen ganzen Kantenzug")
        self.b_umk.clicked.connect(self.umkehren)
        self.b_con = QPushButton("Verbinden")
        self.b_con.setToolTip("Markierte aufeinanderfolgende Knoten verbinden; ein einzelner wird mit dem nächsten "
                              "verbunden")
        self.b_con.clicked.connect(lambda: self.verbinden(True))
        self.b_trenn = QPushButton("Trennen")
        self.b_trenn.setToolTip("Kanten zwischen markierten aufeinanderfolgenden Knoten entfernen; ein einzelner "
                                "wird vom nächsten getrennt")
        self.b_trenn.clicked.connect(lambda: self.verbinden(False))
        for b in (self.b_hoch, self.b_runter):
            b.setFixedWidth(34)
        for b in (self.b_hoch, self.b_runter, self.b_umk, self.b_con, self.b_trenn):
            r1.addWidget(b)
        ll.addLayout(r1)
        r2 = QHBoxLayout()
        self.b_copy = QPushButton("Kopieren (Strg+C)")
        self.b_copy.setToolTip("Markierte Knoten samt der Kanten zwischen ihnen in die Zwischenablage")
        self.b_copy.clicked.connect(self.kopieren)
        self.b_paste = QPushButton("Einfügen (Strg+V)")
        self.b_paste.setToolTip("Knoten aus der Zwischenablage hinter dem markierten Knoten einfügen – aus einer "
                                "anderen Engstelle, aus Excel oder aus einer Engstellen-CSV")
        self.b_paste.clicked.connect(self.einfuegen)
        r2.addWidget(self.b_copy)
        r2.addWidget(self.b_paste)
        ll.addLayout(r2)
        self.c_nb = QCheckBox("beim Löschen Nachbarknoten verbinden")
        self.c_nb.setChecked(True)
        ll.addWidget(self.c_nb)

        split.addWidget(left)

        # --- rechte Seite: matplotlib-Grafik mit Werkzeugleiste und Zeichenmodus
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        self.fig = Figure(figsize=(5, 4))
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.toolbar = NavigationToolbar2QT(self.canvas, right)
        rl.addWidget(self.toolbar)
        zr = QHBoxLayout()
        self.b_setzen = QPushButton("Punkte setzen")
        self.b_setzen.setCheckable(True)
        self.b_setzen.setToolTip("Zeichenmodus: jeder Klick in die Grafik setzt einen Knoten und verbindet ihn mit "
                                 "dem vorherigen (bzw. dem markierten). Klick auf einen vorhandenen Knoten: Nachbar -> verbinden, "
                                 "sonst wird seine Lage übernommen (z. B. Ring schließen). Rechtsklick: Linie "
                                 "beenden. Esc: Modus beenden.")
        self.b_setzen.toggled.connect(self._setzen_umschalten)
        self.c_snap = QCheckBox("an Messpunkt einrasten")
        self.c_snap.setChecked(self.punkte is not None and len(self.punkte) > 0)
        self.c_snap.setEnabled(self.punkte is not None and len(self.punkte) > 0)
        zr.addWidget(self.b_setzen)
        zr.addWidget(self.c_snap)
        zr.addStretch(1)
        rl.addLayout(zr)
        rl.addWidget(self.canvas, 1)
        self.hilfe = QLabel()
        self.hilfe.setWordWrap(True)
        rl.addWidget(self.hilfe)
        self._gummi = None
        self._tree = None
        self._setzen_umschalten(False)
        # Mausereignisse der Grafik an die eigenen Methoden (Abschnitt „Maus“) weiterleiten
        self.canvas.mpl_connect("button_press_event", self._press)
        self.canvas.mpl_connect("motion_notify_event", self._motion)
        self.canvas.mpl_connect("button_release_event", self._release)
        self.canvas.mpl_connect("scroll_event", self._scroll)
        self.canvas.mpl_connect("resize_event", self._raender)
        self._raender()
        split.addWidget(right)
        split.setSizes([400, 580])
        lay.addWidget(split, 1)

        # --- unten: Infozeile und Knöpfe Rückgängig / Zurücksetzen / Speichern / Schließen
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addWidget(self.info)
        bar = QHBoxLayout()
        self.b_undo = QPushButton("Rückgängig")
        self.b_undo.clicked.connect(self.rueckgaengig)
        self.b_reset = QPushButton("Zurücksetzen")
        self.b_reset.clicked.connect(self.zuruecksetzen)
        self.b_save = QPushButton("Speichern")
        self.b_save.setDefault(True)
        self.b_save.clicked.connect(self.speichern)
        b_close = QPushButton("Schließen")
        b_close.clicked.connect(self.close)
        bar.addWidget(self.b_undo)
        bar.addWidget(self.b_reset)
        bar.addStretch(1)
        bar.addWidget(self.b_save)
        bar.addWidget(b_close)
        lay.addLayout(bar)
        QShortcut(QKeySequence.Undo, self, activated=self.rueckgaengig)
        QShortcut(QKeySequence.Copy, self, activated=self.kopieren)
        QShortcut(QKeySequence.Paste, self, activated=self.einfuegen)
        QShortcut(QKeySequence(Qt.Key_Escape), self, activated=lambda: self.b_setzen.setChecked(False))
        QShortcut(QKeySequence.Delete, self.t_kn, activated=self.knoten_loeschen)
        QShortcut(QKeySequence(Qt.ALT | Qt.Key_Up), self, activated=lambda: self.verschieben(-1))
        QShortcut(QKeySequence(Qt.ALT | Qt.Key_Down), self, activated=lambda: self.verschieben(1))

    # ------------------------------------------------------------------ Hilfen
    def _merken(self) -> None:
        """Aktuellen Stand für Rückgängig sichern (höchstens 200 Schritte)."""
        self.undo.append(self.ks.kopie())
        del self.undo[:-200]
        self.geaendert = True

    def ausgewaehlte_knoten(self) -> list[int]:
        return sorted({i.row() for i in self.t_kn.selectionModel().selectedRows()})

    def waehle_knoten(self, idx: list[int]) -> None:
        self.t_kn.clearSelection()
        mode = self.t_kn.selectionMode()
        self.t_kn.setSelectionMode(QAbstractItemView.MultiSelection)
        for i in idx:
            if 0 <= i < self.t_kn.rowCount():
                self.t_kn.selectRow(i)
        self.t_kn.setSelectionMode(mode)
        if idx:
            self.t_kn.scrollToItem(self.t_kn.item(idx[-1], 0))

    def _refresh(self, view: bool = False, auswahl: list[int] | None = None) -> None:
        """Tabelle, Infozeile und Grafik neu aufbauen; `auswahl` = danach markierte Zeilen,
        `view` = Ausschnitt neu auf die Knoten setzen."""
        self._refreshing = True                          # verhindert, dass _kn_changed beim Füllen auslöst
        sel = self.ausgewaehlte_knoten() if auswahl is None else auswahl
        n = len(self.ks.knoten)
        self.t_kn.setRowCount(n)
        for i, (q, h, s) in enumerate(self.ks.knoten):
            for c, v in enumerate((str(i + 1), f"{q:.3f}", f"{h:.3f}", f"{s:.3f}")):
                it = QTableWidgetItem(v)
                it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if c == 0:
                    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                self.t_kn.setItem(i, c, it)
            it = QTableWidgetItem("")
            if i < n - 1:
                it.setFlags((it.flags() | Qt.ItemIsUserCheckable) & ~Qt.ItemIsEditable)
                it.setCheckState(Qt.Checked if self.ks.verbunden(i) else Qt.Unchecked)
                it.setToolTip(f"Kante {i + 1} – {i + 2}")
            else:
                it.setFlags(it.flags() & ~Qt.ItemIsEditable & ~Qt.ItemIsUserCheckable)
            self.t_kn.setItem(i, 4, it)
        self._refreshing = False
        self.waehle_knoten(sel)
        hinweise = self.ks.pruefen()
        seite = self.seite
        if self.ks.knoten:
            q = np.array(self.ks.knoten)[:, 0]
            seite = "rechts" if q.min() >= 0 else "links" if q.max() <= 0 else "überspannend"
        zuege = len(self.ks.knoten) - len(self.ks.kanten) if self.ks.knoten else 0
        txt = (f"{len(self.ks.knoten)} Knoten, {len(self.ks.kanten)} Kanten, {zuege} Kantenzug/-züge · Seite {seite} · "
               + ("Speichern schreibt CSV, Kanten-CSV, JSON, engstellen.kor und .lue" if self.mit_lue
                  else "Speichern schreibt CSV, Kanten-CSV, JSON und engstellen.kor"))
        if self.geaendert:
            txt += " · <b>ungespeichert</b>"
        if hinweise:
            txt += '<br><span style="color:#b3261e">' + " · ".join(hinweise) + "</span>"
        self.info.setText(txt)
        self.b_undo.setEnabled(bool(self.undo))
        self._draw(view=view)

    def _draw(self, view: bool = False) -> None:
        """Grafik zeichnen: Messpunkte, Profil, Kanten, Knoten (markierte orange), Nummern."""
        ax = self.ax
        xl, yl = ax.get_xlim(), ax.get_ylim()            # Zoom merken
        ax.clear()
        if self.punkte is not None and len(self.punkte):
            ax.scatter(self.punkte[:, 0], self.punkte[:, 1], s=0.5, c="0.65", linewidths=0, rasterized=True)
        if len(self.profil):
            pr = np.vstack([self.profil, self.profil[:1]])
            ax.plot(pr[:, 0], pr[:, 1], "--", c="tab:red", lw=0.8)
        kn = np.array(self.ks.knoten).reshape(-1, 3)
        for a, b in self.ks.kanten:
            ax.plot(kn[[a, b], 0], kn[[a, b], 1], "-", c="tab:blue", lw=1.5, zorder=3)
        # Laufrichtung: Anfang jedes Kantenzugs grün markieren
        if len(kn):
            anf = [i for i in range(len(kn)) if (i == 0 or not self.ks.verbunden(i - 1)) and self.ks.verbunden(i)]
            if anf:
                ax.plot(kn[anf, 0], kn[anf, 1], "s", mfc="none", mec="tab:green", ms=10, mew=1.5, zorder=5)
        if len(kn):
            sel = self.ausgewaehlte_knoten()
            ax.plot(kn[:, 0], kn[:, 1], "o", c="tab:blue", ms=5, zorder=4)
            if sel:
                ax.plot(kn[sel, 0], kn[sel, 1], "o", mfc="none", mec="tab:orange", ms=11, mew=2, zorder=5)
            for i, (q, h, _) in enumerate(kn):
                ax.annotate(str(i + 1), (q, h), textcoords="offset points", xytext=(4, 4), fontsize=8, zorder=6)
        self._gummi = ax.plot([], [], ":", c="tab:green", lw=1.5, zorder=7)[0]
        # gleicher Maßstab in QG und HG; der Achsenausschnitt wird erweitert, damit die Grafik die ganze
        # Fläche füllt (auch bei schmalen, hohen Objekten)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.3)
        ax.set_xlabel("QG [m]", fontsize=9)
        ax.set_ylabel("HG [m]", fontsize=9)
        ax.tick_params(labelsize=8)
        if view and len(kn):
            m = 0.15
            self._setze_ausschnitt(kn[:, 0].min() - m, kn[:, 0].max() + m, kn[:, 1].min() - m, kn[:, 1].max() + m)
        elif view and len(self.profil):                  # noch keine Knoten: ganzes Profil zeigen
            self._setze_ausschnitt(self.profil[:, 0].min() - 0.5, self.profil[:, 0].max() + 0.5,
                                   self.profil[:, 1].min() - 0.3, self.profil[:, 1].max() + 0.5)
        elif not view:
            ax.set_xlim(xl)
            ax.set_ylim(yl)
        self.canvas.draw_idle()

    # ------------------------------------------------------------------ Tabellen
    def _kn_changed(self, it: QTableWidgetItem) -> None:
        """Zelle der Tabelle geändert: Haken setzt/entfernt eine Kante, Zahlen ändern den Knoten."""
        if self._refreshing:
            return
        i, c = it.row(), it.column()
        if c == 4:                                       # Haken „→ nächster“
            self._merken()
            self.ks.setze_verbindung(i, it.checkState() == Qt.Checked)
            self._refresh(auswahl=self.ausgewaehlte_knoten())
            return
        try:
            v = _zahl(it.text())
            old = self.ks.kopie()
            self.ks.setze(i, c - 1, v)
            self.undo.append(old)
            self.geaendert = True
        except ValueError:
            QMessageBox.warning(self, self.windowTitle(), f"Ungültige Zahl: {it.text()!r}")
        self._refresh(auswahl=[i])

    # ------------------------------------------------------------------ Aktionen
    def knoten_einfuegen(self) -> None:
        sel = self.ausgewaehlte_knoten()
        self._merken()
        neu = self.ks.einfuegen_nach(sel[-1] if sel else None)
        self._refresh(auswahl=[neu])

    def knoten_loeschen(self) -> None:
        sel = self.ausgewaehlte_knoten()
        if not sel:
            return
        self._merken()
        self.ks.loeschen(sel, self.c_nb.isChecked())
        self._refresh(auswahl=[min(sel[0], len(self.ks.knoten) - 1)] if self.ks.knoten else [])

    def verbinden(self, an: bool = True) -> None:
        """Kanten zwischen markierten aufeinanderfolgenden Zeilen setzen (an) bzw. entfernen; bei einer
        einzelnen markierten Zeile zur nächsten."""
        sel = self.ausgewaehlte_knoten()
        if not sel:
            return
        luecken = [i for i in sel if i + 1 in sel] if len(sel) > 1 else [sel[0]]
        luecken = [i for i in luecken if i < len(self.ks.knoten) - 1]
        if not luecken:
            QMessageBox.information(self, self.windowTitle(),
                                    "Verbunden werden nur in der Tabelle aufeinanderfolgende Knoten. Bitte die "
                                    "Reihenfolge mit ▲/▼ anpassen.")
            return
        self._merken()
        for i in luecken:
            self.ks.setze_verbindung(i, an)
        self._refresh(auswahl=sel)

    def verschieben(self, richtung: int) -> None:
        sel = self.ausgewaehlte_knoten()
        if not sel:
            return
        old = self.ks.kopie()
        neu = self.ks.verschieben(sel, richtung)
        if neu != sel:
            self.undo.append(old)
            self.geaendert = True
        self._refresh(auswahl=neu)

    def umkehren(self) -> None:
        sel = self.ausgewaehlte_knoten()
        if not sel:
            return
        self._merken()
        neu = self.ks.umkehren(sel)
        self._refresh(auswahl=neu)

    def einrasten(self) -> None:
        """Markierte Knoten auf den jeweils nächsten Messpunkt setzen."""
        sel = self.ausgewaehlte_knoten()
        if not sel or self.punkte is None or not len(self.punkte):
            return
        from scipy.spatial import cKDTree
        tree = cKDTree(self.punkte)
        self._merken()
        for i in sel:
            _, j = tree.query(self.ks.knoten[i][:2])
            self.ks.knoten[i][0], self.ks.knoten[i][1] = map(float, self.punkte[j])
        self._refresh(auswahl=sel)

    def kopieren(self) -> None:
        """Strg+C: Knoten als Text in die Zwischenablage, die Kanten zusätzlich in _ABLAGE."""
        from PySide6.QtWidgets import QApplication
        sel = self.ausgewaehlte_knoten()
        if not sel:
            return
        punkte, kanten = self.ks.auszug(sel)
        text = K.als_text(punkte)
        QApplication.clipboard().setText(text)
        _ABLAGE.update(text=text, kanten=kanten)
        self.info.setText(self.info.text() + f"<br>{len(punkte)} Knoten kopiert ({len(kanten)} Kanten)")

    def einfuegen(self) -> None:
        """Strg+V: Knoten aus der Zwischenablage hinter dem markierten Knoten einfügen."""
        from PySide6.QtWidgets import QApplication
        text = QApplication.clipboard().text()
        try:
            punkte = K.text_zu_punkten(text)
        except ValueError as exc:
            QMessageBox.warning(self, self.windowTitle(), f"Einfügen nicht möglich:\n{exc}")
            return
        if not punkte:
            QMessageBox.information(self, self.windowTitle(), "Die Zwischenablage enthält keine Knoten "
                                    "(erwartet je Zeile QG HG [s]).")
            return
        # aus einem Editor kopiert: dessen Kanten übernehmen, sonst als Kette verbinden
        kanten = _ABLAGE["kanten"] if text == _ABLAGE["text"] else None
        sel = self.ausgewaehlte_knoten()
        self._merken()
        neu = self.ks.block_einfuegen(sel[-1] if sel else None, punkte, kanten)
        self._refresh(auswahl=neu)
        self.info.setText(self.info.text() + f"<br>{len(neu)} Knoten eingefügt (Nr. {neu[0] + 1}–{neu[-1] + 1}), "
                          "noch nicht mit vorhandenen Knoten verbunden")

    def rueckgaengig(self) -> None:
        if self.undo:
            self.ks = self.undo.pop()
            self.geaendert = True
            self._refresh()

    def zuruecksetzen(self) -> None:
        self._merken()
        self.ks = self.original.kopie()
        self._refresh(view=True)

    def speichern(self) -> bool:
        """Über knoten.speichern zurückschreiben; danach meldet das Signal dem Hauptfenster die Änderung."""
        try:
            files = K.speichern(self.ks, self.res, self.nr)
        except Exception as exc:
            QMessageBox.warning(self, self.windowTitle(), f"Speichern nicht möglich:\n{exc}")
            return False
        self.geaendert = False
        self.neu = False
        self.original = self.ks.kopie()
        obj = next(o for o in self.res.report["engstellen"]["objekte"] if o["nr"] == self.nr)
        self.seite = obj["seite"]
        self._refresh()
        self.info.setText(self.info.text() + "<br>gespeichert: " + ", ".join(f.name for f in files))
        if not obj.get("ragt_ein", True):
            self.info.setText(self.info.text() + '<br><span style="color:#b3261e">Hinweis: kein Teil der '
                              "Zeichnung liegt im Bezugsprofil</span>")
        self.gespeichert.emit(self.row, self.nr)
        return True

    def closeEvent(self, ev: Any) -> None:  # noqa: N802
        """Beim Schließen mit ungespeicherten Änderungen nachfragen."""
        if self.geaendert:
            r = QMessageBox.question(self, self.windowTitle(), "Änderungen speichern?",
                                     QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
            if r == QMessageBox.Cancel or (r == QMessageBox.Save and not self.speichern()):
                ev.ignore()
                return
        super().closeEvent(ev)
        self.geschlossen.emit(self.row, self.nr)

    # ------------------------------------------------------------------ Maus
    def _naechster(self, ev: Any) -> int | None:
        """Knoten unter dem Mauszeiger (Abstand in Bildschirmpixeln <= PICK_PX), sonst None."""
        if not self.ks.knoten or ev.x is None:
            return None
        kn = np.array(self.ks.knoten)[:, :2]
        px = self.ax.transData.transform(kn)
        d = np.hypot(px[:, 0] - ev.x, px[:, 1] - ev.y)
        i = int(np.argmin(d))
        return i if d[i] <= PICK_PX else None

    def _scroll(self, ev: Any) -> None:
        """Mausrad: Zoom um den Mauszeiger (hoch = hinein)."""
        if ev.inaxes is not self.ax or ev.xdata is None:
            return
        f = 1 / ZOOM_FAKTOR if ev.button == "up" else ZOOM_FAKTOR
        f = f ** max(1, abs(int(getattr(ev, "step", 1) or 1)))
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        if self.toolbar._nav_stack() is None:
            self.toolbar.push_current()                      # Ausgangsansicht für „Zurück“/„Home“ merken
        self._setze_ausschnitt(ev.xdata - (ev.xdata - x0) * f, ev.xdata + (x1 - ev.xdata) * f,
                               ev.ydata - (ev.ydata - y0) * f, ev.ydata + (y1 - ev.ydata) * f,
                               anker=(ev.xdata, ev.ydata))
        self.toolbar.push_current()
        self.canvas.draw_idle()

    def _raender(self, ev: Any = None) -> None:
        """Feste Ränder in Pixeln, damit sich der Achsenrahmen beim Zoomen nicht verschiebt."""
        # Ränder in Punkt (wie die Schrift), damit sie auch bei Windows-Skalierung 125/150 % passen
        w, h = self.fig.bbox.width, self.fig.bbox.height
        pt = self.fig.dpi / 72.0
        links, rechts, unten, oben = 50 * pt, 10 * pt, 36 * pt, 16 * pt
        if w > links + rechts + 40 and h > unten + oben + 40:
            self.fig.subplots_adjust(left=links / w, right=1 - rechts / w, bottom=unten / h, top=1 - oben / h)

    def _setze_ausschnitt(self, x0: float, x1: float, y0: float, y1: float,
                          anker: tuple[float, float] | None = None) -> None:
        """Ausschnitt so setzen, dass er den Achsenrahmen bei gleichem Maßstab genau füllt; die zu kurze
        Richtung wird um den Anker (Standard: Mitte) erweitert – der Punkt unter dem Mauszeiger bleibt stehen."""
        bb = self.ax.get_window_extent()
        ax_, ay_ = anker if anker is not None else ((x0 + x1) / 2, (y0 + y1) / 2)
        if bb.width > 0 and bb.height > 0:
            mx, my = (x1 - x0) / bb.width, (y1 - y0) / bb.height     # Meter je Pixel
            m = max(mx, my)
            if mx < m:
                k = m / mx
                x0, x1 = ax_ - (ax_ - x0) * k, ax_ + (x1 - ax_) * k
            elif my < m:
                k = m / my
                y0, y1 = ay_ - (ay_ - y0) * k, ay_ + (y1 - ay_) * k
        self.ax.set_xlim(x0, x1)
        self.ax.set_ylim(y0, y1)

    def _setzen_umschalten(self, an: bool) -> None:
        """Zeichenmodus „Punkte setzen“ ein/aus: Mauszeiger und Hilfetext anpassen."""
        if an and self.toolbar.mode:                     # Zoom/Pan der Werkzeugleiste ausschalten
            (self.toolbar.pan if "pan" in str(self.toolbar.mode) else self.toolbar.zoom)()
        self.canvas.setCursor(Qt.CrossCursor if an else Qt.ArrowCursor)
        if an:
            self.hilfe.setText("<b>Punkte setzen:</b> Klick = neuer Knoten nach dem markierten (zwischen ihm und dem folgenden) · "
                               "Klick auf vorhandenen Knoten = verbinden bzw. Lage übernehmen · Rechtsklick = Linie beenden · "
                               "Mausrad = Zoom · Esc = Modus beenden")
        else:
            self.hilfe.setText("Klick: Knoten wählen (Strg: mehrere) · Ziehen: verschieben · "
                               "Doppelklick: neuer Knoten · Mausrad: Zoom · „Punkte setzen“: mehrere Punkte nacheinander klicken")
        if self._gummi is not None:
            self._gummi.set_data([], [])
            self.canvas.draw_idle()

    def _klickpunkt(self, ev: Any) -> tuple[float, float]:
        """Klickposition, optional auf den nächsten Messpunkt eingerastet (Fangradius in Pixeln)."""
        x, y = float(ev.xdata), float(ev.ydata)
        if self.c_snap.isChecked() and self.punkte is not None and len(self.punkte):
            if self._tree is None:
                from scipy.spatial import cKDTree
                self._tree = cKDTree(self.punkte)
            _, j = self._tree.query((x, y))
            px = self.ax.transData.transform(self.punkte[j])
            if np.hypot(px[0] - ev.x, px[1] - ev.y) <= 1.5 * PICK_PX:
                x, y = map(float, self.punkte[j])
        return round(x, 4), round(y, 4)

    def punkt_setzen(self, ev: Any) -> None:
        """Zeichenmodus: Knoten an der Klickstelle setzen bzw. an vorhandenen Knoten anschließen."""
        sel = self.ausgewaehlte_knoten()
        vorher = sel[-1] if len(sel) == 1 else None
        i = self._naechster(ev)
        if i is not None:
            if vorher is None or vorher == i:            # Linie an diesem Knoten (weiter-)führen
                self._refresh(auswahl=[i])
                return
            if abs(vorher - i) == 1:                     # Nachbar in der Reihenfolge: nur verbinden
                self._merken()
                self.ks.setze_verbindung(min(vorher, i), True)
                self._refresh(auswahl=[i])
                return
            # anderer Knoten (z. B. Ring schließen): Lage als neuer Knoten im Zug übernehmen
            self._merken()
            neu = self.ks.einfuegen_nach(vorher, tuple(self.ks.knoten[i]))
            self._refresh(auswahl=[neu])
            return
        x, y = self._klickpunkt(ev)
        self._merken()
        neu = self.ks.einfuegen_nach(vorher, (x, y, 0.0), verbinden=vorher is not None)
        self._refresh(auswahl=[neu])

    def _press(self, ev: Any) -> None:
        """Maustaste gedrückt: Zeichenmodus, Doppelklick (neuer Knoten) oder Knoten wählen/Ziehen beginnen."""
        if ev.inaxes is not self.ax or self.toolbar.mode:   # Zoom/Pan der Werkzeugleiste hat Vorrang
            return
        if self.b_setzen.isChecked():
            if ev.button == 3:                           # Rechtsklick: Linie beenden
                self.waehle_knoten([])
                self._gummi.set_data([], [])
                self.canvas.draw_idle()
            elif ev.button == 1 and not ev.dblclick:
                self.punkt_setzen(ev)
            return
        if ev.button != 1:
            return
        if ev.dblclick:
            sel = self.ausgewaehlte_knoten()
            self._merken()
            x, y = self._klickpunkt(ev)
            neu = self.ks.einfuegen_nach(sel[-1] if len(sel) == 1 else None, (x, y, 0.0),
                                         verbinden=len(sel) == 1)
            self._refresh(auswahl=[neu])
            return
        i = self._naechster(ev)
        if i is None:
            return
        sel = self.ausgewaehlte_knoten()
        if ev.key in ("control", "ctrl"):
            sel = sorted(set(sel) ^ {i})
        elif i not in sel:
            sel = [i]
        self.waehle_knoten(sel)
        self._drag = i
        self._drag_start = self.ks.kopie()
        self._drag_moved = False

    def _motion(self, ev: Any) -> None:
        """Mausbewegung: Vorschau-Linie im Zeichenmodus, sonst gezogenen Knoten mitführen."""
        if self.b_setzen.isChecked() and self._gummi is not None:   # Vorschau-Linie zum Mauszeiger
            sel = self.ausgewaehlte_knoten()
            if len(sel) == 1 and ev.inaxes is self.ax and ev.xdata is not None:
                q, h = self.ks.knoten[sel[0]][:2]
                self._gummi.set_data([q, ev.xdata], [h, ev.ydata])
            else:
                self._gummi.set_data([], [])
            self.canvas.draw_idle()
            return
        if self._drag is None or ev.inaxes is not self.ax or ev.xdata is None:
            return
        self.ks.knoten[self._drag][0] = round(float(ev.xdata), 4)
        self.ks.knoten[self._drag][1] = round(float(ev.ydata), 4)
        self._drag_moved = True
        self._draw()

    def _release(self, ev: Any) -> None:
        """Maustaste losgelassen: Ziehen beenden (ein Rückgängig-Schritt für die ganze Bewegung)."""
        if self._drag is None:
            return
        i, self._drag = self._drag, None
        if self._drag_moved:
            self.undo.append(self._drag_start)
            self.geaendert = True
            self._refresh(auswahl=[i])
