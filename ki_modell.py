"""Kleines U-Net (PyTorch) zur Auswahl der Engstellen-Kantenzellen im Belegungsraster.

Eingabe: Merkmalsstapel aus ki_merkmale.merkmale (8 Kanäle, 1 cm Raster). Ausgabe: je Zelle die
Wahrscheinlichkeit „gehört zur gleiszugewandten Kante einer Engstelle“. Gelernt wird nur auf belegten Zellen.
Mit NVIDIA-Grafikkarte (CUDA) wird automatisch auf der GPU gerechnet, sonst auf der CPU.

Inhalt:
  UNet                 das Netz: Encoder (verkleinern, Zusammenhang erkennen) + Decoder (zurück auf 1 cm)
  speichern/laden      .pt-Datei = Gewichte + Bauplan (basis, tiefe) + Merkmals-Version + Rasterweite
  vorhersage           Anwendung in engstellen.detect: Raster -> Wahrscheinlichkeit je Zelle
  trainieren           Lernschleife: zufällige Ausschnitte -> Verlust -> Gewichte anpassen -> bestes Modell speichern
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    from torch import nn
    from torch.nn import functional as Fn
except ImportError as exc:                      # pragma: no cover - abhängig von der Installation
    raise ImportError("Für die KI-Erkennung wird PyTorch benötigt: pip install -r requirements-ki.txt "
                      "(mit NVIDIA-Grafikkarte die CUDA-Variante, siehe README)") from exc

import ki_merkmale as M

log = logging.getLogger("ki")
MODELL_VERSION = 1


def geraet(wunsch: str = "auto") -> "torch.device":
    """Rechengerät: "auto" = GPU, falls CUDA verfügbar, sonst CPU; oder ausdrücklich "cuda"/"cpu"."""
    if wunsch == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(wunsch)


# ---------------------------------------------------------------------------------------------- Netz
class _Block(nn.Sequential):
    """Zwei 3x3-Faltungen (je mit Normierung und ReLU): Grundbaustein jeder U-Net-Stufe."""
    def __init__(self, a: int, b: int) -> None:
        super().__init__(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                         nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """U-Net mit `tiefe` Stufen; Basis 16, Tiefe 3: rund 0,5 Mio. Parameter."""

    def __init__(self, kanaele: int = len(M.KANAELE), basis: int = 16, tiefe: int = 3) -> None:
        super().__init__()
        ch = [basis * 2 ** i for i in range(tiefe + 1)]  # Kanäle je Stufe, z. B. 16, 32, 64, 128
        self.tiefe = tiefe
        # runter: Blöcke des Encoders; hoch: Vergrößerung x2; zusammen: Block nach Anfügen der Skip-Verbindung
        self.runter = nn.ModuleList([_Block(kanaele, ch[0])] + [_Block(ch[i], ch[i + 1]) for i in range(tiefe)])
        self.hoch = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in range(tiefe)])
        self.zusammen = nn.ModuleList([_Block(2 * ch[i], ch[i]) for i in range(tiefe)])
        self.aus = nn.Conv2d(ch[0], 1, 1)                # 1x1-Faltung -> ein Wert (Logit) je Zelle

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        skips = []
        # Encoder: je Stufe Bild halbieren (max_pool) und Block anwenden; Zwischenergebnisse merken
        for i, b in enumerate(self.runter):
            x = b(x if i == 0 else Fn.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()                                  # tiefste Stufe = Ausgangspunkt des Decoders
        # Decoder: verdoppeln, mit gemerktem feinem Bild derselben Stufe verbinden (Skip), Block anwenden
        for i in reversed(range(self.tiefe)):
            x = self.zusammen[i](torch.cat([self.hoch[i](x), skips.pop()], 1))
        return self.aus(x)[:, 0]                         # (Batch, ny, nx) Logits; sigmoid -> Wahrscheinlichkeit


def anzahl_parameter(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


# ---------------------------------------------------------------------------------------------- Speichern/Laden
def speichern(pfad: str | Path, netz: UNet, zelle: float, info: dict[str, Any]) -> None:
    """Modell als .pt speichern: Gewichte (state_dict) plus alles, um das Netz wieder aufzubauen."""
    torch.save({"modell_version": MODELL_VERSION, "merkmale_version": M.MERKMALE_VERSION,
                "kanaele": list(M.KANAELE), "basis": netz.runter[0][0].out_channels, "tiefe": netz.tiefe,
                "zelle": float(zelle), "info": info, "state_dict": netz.state_dict()}, str(pfad))


# zuletzt geladenes Modell im Speicher halten (nicht für jede Sektion neu von der Platte laden)
_CACHE: dict[tuple[str, float, str], tuple[UNet, dict]] = {}


def laden(pfad: str | Path, wunsch: str = "auto") -> tuple[UNet, dict[str, Any]]:
    """Modell laden, Passung zur Merkmalsberechnung prüfen, Netz aufbauen, Gewichte einsetzen."""
    pfad = Path(pfad)
    dev = geraet(wunsch)
    key = (str(pfad.resolve()), pfad.stat().st_mtime, str(dev))
    if key not in _CACHE:
        ck = torch.load(str(pfad), map_location=dev, weights_only=False)
        if ck.get("merkmale_version") != M.MERKMALE_VERSION or ck.get("kanaele") != list(M.KANAELE):
            raise ValueError(f"{pfad.name}: Modell passt nicht zu dieser Programmversion (Merkmale geändert), "
                             "bitte neu trainieren")
        netz = UNet(len(M.KANAELE), ck["basis"], ck["tiefe"]).to(dev)
        netz.load_state_dict(ck["state_dict"])
        netz.eval()                                  # Anwendungsmodus (BatchNorm mit gelernten Mittelwerten)
        _CACHE.clear()
        _CACHE[key] = (netz, ck)
    return _CACHE[key]


def _auffuellen(x: np.ndarray, k: int) -> tuple[np.ndarray, int, int]:
    """Bild mit Nullen auf ein Vielfaches von k auffüllen (jede Stufe halbiert die Größe)."""
    _, ny, nx = x.shape
    py, px = (-ny) % k, (-nx) % k
    return np.pad(x, ((0, 0), (0, py), (0, px))), ny, nx


def wahrscheinlichkeit(netz: UNet, x: np.ndarray) -> np.ndarray:
    """Merkmale (C, ny, nx) -> Wahrscheinlichkeit (ny, nx)."""
    dev = next(netz.parameters()).device
    xp, ny, nx = _auffuellen(np.asarray(x, np.float32), 2 ** netz.tiefe)
    with torch.no_grad():                               # nur rechnen, keine Gradienten (schneller)
        p = torch.sigmoid(netz(torch.from_numpy(xp)[None].to(dev)))[0, :ny, :nx]
    return p.float().cpu().numpy()


def vorhersage(pfad: str | Path, raster: "M.Raster", poly: np.ndarray) -> np.ndarray:
    """Für engstellen.detect: Wahrscheinlichkeit je Rasterzelle (freie Zellen = 0)."""
    netz, ck = laden(pfad)
    if abs(ck["zelle"] - raster.c) > 1e-9:
        raise ValueError(f"KI-Modell wurde mit Rasterweite {ck['zelle']} m trainiert, eingestellt ist {raster.c} m")
    p = wahrscheinlichkeit(netz, M.merkmale(raster, poly))
    p[~raster.occ] = 0.0                                # leere Zellen sind nie Kante
    return p


# ---------------------------------------------------------------------------------------------- Training
def lade_beispiele(ordner: str | Path) -> list[dict[str, Any]]:
    """Alle *.npz eines Ordners laden (je Sektion ein Beispiel aus ki.py export)."""
    out = []
    for f in sorted(Path(ordner).glob("*.npz")):
        with np.load(f, allow_pickle=False) as z:
            out.append({"name": f.stem, "x": z["x"], "y": z["y"], "w": z["w"], "zelle": float(z["fenster"][2])})
    if not out:
        raise FileNotFoundError(f"keine Trainingsbeispiele (*.npz) in {ordner}")
    return out


def _ausschnitt(b: dict[str, Any], groesse: int, rng: np.random.Generator,
                spiegeln: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zufälligen quadratischen Ausschnitt (groesse x groesse Zellen) für einen Trainingsschritt wählen."""
    x, y, w = b["x"], b["y"], b["w"]
    _, ny, nx = x.shape
    gy, gx = min(groesse, ny), min(groesse, nx)
    jj, ii = np.nonzero(w)
    if len(jj) and rng.random() < 0.8:          # meist um eine belegte Zelle herum (Positive bevorzugt)
        pos = np.flatnonzero(b["y"][jj, ii])
        k = rng.choice(pos) if len(pos) and rng.random() < 0.5 else rng.integers(len(jj))
        cy, cx = jj[k], ii[k]
    else:
        cy, cx = rng.integers(ny), rng.integers(nx)
    # Ausschnitt um den Mittelpunkt, leicht zufällig verschoben, innerhalb des Bildes
    y0 = int(np.clip(cy - gy // 2 + rng.integers(-gy // 4, gy // 4 + 1), 0, ny - gy))
    x0 = int(np.clip(cx - gx // 2 + rng.integers(-gx // 4, gx // 4 + 1), 0, nx - gx))
    xs = x[:, y0:y0 + gy, x0:x0 + gx].astype(np.float32)
    ys = y[y0:y0 + gy, x0:x0 + gx].astype(np.float32)
    ws = w[y0:y0 + gy, x0:x0 + gx].astype(np.float32)
    if spiegeln and rng.random() < 0.5:         # links/rechts spiegeln: QG-Kanal wechselt das Vorzeichen
        xs, ys, ws = xs[:, :, ::-1].copy(), ys[:, ::-1].copy(), ws[:, ::-1].copy()
        xs[M.KANAELE.index("qg")] *= -1
    if gy < groesse or gx < groesse:            # kleines Bild: auf einheitliche Größe auffüllen
        pad = ((0, groesse - gy), (0, groesse - gx))
        xs = np.pad(xs, ((0, 0), *pad))
        ys, ws = np.pad(ys, pad), np.pad(ws, pad)
    return xs, ys, ws


def _verlust(logit: "torch.Tensor", y: "torch.Tensor", w: "torch.Tensor", pos_gewicht: float) -> "torch.Tensor":
    """Fehlermaß fürs Training: BCE (je Zelle, Kantenzellen x pos_gewicht) + Dice (Überlappung als Ganzes).
    Nur Zellen mit w = 1 zählen."""
    bce = Fn.binary_cross_entropy_with_logits(logit, y, reduction="none",
                                              pos_weight=torch.tensor(pos_gewicht, device=logit.device))
    bce = (bce * w).sum() / w.sum().clamp(min=1)
    p = torch.sigmoid(logit) * w
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + (y * w).sum() + 1)
    return bce + dice


def kennzahlen(p: np.ndarray, y: np.ndarray, w: np.ndarray, schwelle: float = 0.5) -> dict[str, float]:
    """Precision (wie viel des Behaltenen ist richtig), Recall (wie viel der Kante wurde gefunden), F1."""
    m = w.astype(bool)
    pr, gt = p[m] >= schwelle, y[m].astype(bool)
    tp, fp, fn = int((pr & gt).sum()), int((pr & ~gt).sum()), int((~pr & gt).sum())
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    return {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}


def trainieren(beispiele: list[dict[str, Any]], ziel: str | Path, epochen: int = 60, batch: int = 8,
               groesse: int = 256, lr: float = 1e-3, basis: int = 16, val_anteil: float = 0.15,
               schritte_je_epoche: int | None = None, seed: int = 0, wunsch: str = "auto",
               fortschritt=None) -> dict[str, Any]:
    """Trainiert das U-Net und speichert das beste Modell (nach F1 auf den Validierungs-Sektionen)."""
    zellen = {round(b["zelle"], 6) for b in beispiele}
    if len(zellen) != 1:
        raise ValueError(f"Beispiele mit verschiedenen Rasterweiten: {sorted(zellen)}")
    rng = np.random.default_rng(seed)                   # fester Zufall -> wiederholbares Training
    torch.manual_seed(seed)
    dev = geraet(wunsch)
    # Sektionen zufällig in Training und Validierung (Kontrolle, nie gelernt) aufteilen
    idx = rng.permutation(len(beispiele))
    n_val = int(round(val_anteil * len(beispiele))) if len(beispiele) >= 4 else 0
    val = [beispiele[i] for i in idx[:n_val]]
    train = [beispiele[i] for i in idx[n_val:]]
    # Kantenzellen sind selten: ihr Fehler zählt (neg/pos)-fach, begrenzt auf 1…20
    pos = sum(float(b["y"].sum()) for b in train)
    neg = sum(float(b["w"].sum()) for b in train) - pos
    pos_gewicht = float(np.clip(neg / max(pos, 1.0), 1.0, 20.0))
    netz = UNet(len(M.KANAELE), basis).to(dev)          # zufällige Startgewichte
    # AdamW passt die Gewichte an; OneCycle: Lernrate erst steigen, dann bis zum Ende sinken lassen
    opt = torch.optim.AdamW(netz.parameters(), lr=lr, weight_decay=1e-4)
    schritte = schritte_je_epoche or max(1, int(np.ceil(4 * len(train) / batch)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochen * schritte)
    amp = dev.type == "cuda"                            # GPU: mit halber Genauigkeit rechnen (schneller)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    log.info("Training auf %s: %d Trainings-, %d Validierungs-Sektionen, %d Parameter, pos_weight %.1f",
             dev, len(train), len(val), anzahl_parameter(netz), pos_gewicht)
    bestes, verlauf, t0 = -np.inf, [], time.perf_counter()
    for ep in range(1, epochen + 1):
        netz.train()
        summe = 0.0
        for _ in range(schritte):
            # ein Schritt: Stapel zufälliger Ausschnitte -> Vorhersage -> Verlust -> Gradient -> Gewichte ändern
            stapel = [_ausschnitt(train[rng.integers(len(train))], groesse, rng, True) for _ in range(batch)]
            x, y, w = (torch.from_numpy(np.stack(a)).to(dev) for a in zip(*stapel))
            with torch.autocast(dev.type, enabled=amp):
                logit = netz(x)
            loss = _verlust(logit.float(), y, w, pos_gewicht)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            summe += float(loss.detach())
        eintrag: dict[str, Any] = {"epoche": ep, "verlust": summe / schritte}
        if val:                                         # nach jeder Epoche auf den Val.-Sektionen prüfen
            netz.eval()
            ps = [wahrscheinlichkeit(netz, b["x"]) for b in val]
            k = kennzahlen(np.concatenate([p.ravel() for p in ps]),
                           np.concatenate([b["y"].ravel() for b in val]),
                           np.concatenate([b["w"].ravel() for b in val]))
            eintrag.update(k)
            guete = k["f1"]
        else:                                           # ohne Validierung: kleinster Verlust gilt als bester
            guete = -eintrag["verlust"]
        verlauf.append(eintrag)
        if guete > bestes:                              # nur verbessertes Modell überschreibt die .pt
            bestes = guete
            netz.eval()
            speichern(ziel, netz, beispiele[0]["zelle"],
                      {"epoche": ep, "train": [b["name"] for b in train], "val": [b["name"] for b in val],
                       "pos_weight": pos_gewicht, "kennzahlen": eintrag})
        msg = f"Epoche {ep}/{epochen}: Verlust {eintrag['verlust']:.4f}" + (
            f", Val. F1 {eintrag['f1']:.3f} (P {eintrag['precision']:.3f}, R {eintrag['recall']:.3f})" if val else "")
        log.info(msg)
        if fortschritt:
            fortschritt(ep, epochen, msg)
    ergebnis = {"modell": str(ziel), "geraet": str(dev), "sekunden": time.perf_counter() - t0,
                "parameter": anzahl_parameter(netz), "verlauf": verlauf}
    # Trainingsverlauf neben dem Modell ablegen (<modell>.json)
    Path(ziel).with_suffix(".json").write_text(json.dumps(ergebnis, indent=1, ensure_ascii=False),
                                               encoding="utf-8")
    _CACHE.clear()
    return ergebnis
