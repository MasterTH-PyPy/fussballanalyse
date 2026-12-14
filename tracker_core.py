#!/usr/bin/env python3
"""
tracker_core.py — GPU-Kern (Phase 1)
=====================================
Detection + Tracking für Jugendspiel-Analyse auf Intel Arc (B60) via OpenVINO.

Das ist der Neubau-Kern. Ziel dieser Phase: maximale FPS auf der B60 messen und
die Tracking-Qualität sehen. Bewusst NICHT enthalten (kommt in den nächsten
Schritten, damit wir erst die Pipeline-Geschwindigkeit validieren):
  - Team-Klassifikation (per Embedding-Clustering, supervision-Ansatz)
  - Spieler-Tagging-UI (wird in die Web-Oberfläche portiert)
  - Event-Erkennung (Pass/Schuss/Tor — wird sauber neu gebaut)

Warum so: Tracking ist sequenziell und zustandsbehaftet. Die frühere Bremse war
nicht die GPU, sondern Re-ID pro Spieler pro Frame (einzeln, ungebatcht) + die
PyTorch-XPU-Runtime. Hier läuft stattdessen:
  YOLO26 -> OpenVINO (intel:gpu)  +  ByteTrack/BoT-SORT (Identität frameübergreifend)
Damit gibt es kein Re-ID-pro-Frame mehr.

Installation (auf der B60-Maschine, oneAPI/Arc-Treiber vorausgesetzt):
    pip install "ultralytics[export-openvino]" opencv-python numpy

Typischer Ablauf:
    # 1) Modell einmalig nach OpenVINO exportieren (lädt Gewichte automatisch)
    python tracker_core.py --model yolo26s.pt --export-only --imgsz 1280 --precision fp16

    # 2) Benchmark: Detection + Tracking, ohne Preview
    python tracker_core.py --video spiel.mp4 --model yolo26s.pt --benchmark --no-preview

    # 3) Mit Preview zur Sichtkontrolle (braucht Display)
    python tracker_core.py --video spiel.mp4 --model yolo26s.pt --players-per-team 9

    # Jeden 2. Frame (feste Kamera -> oft ausreichend, ~doppelte FPS):
    python tracker_core.py --video spiel.mp4 --fps-step 2

    # Marken (Spielstart/Pause/Ende) aus bestehender *_marks.json nutzen:
    python tracker_core.py --video spiel.mp4 --marks spiel_marks.json
"""

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# KONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Config:
    # Spielformat — DAS ist jetzt einstellbar (7er/9er/11er Jugend)
    players_per_team: int = 11
    teams: int = 2
    extra_persons: int = 4           # Schiris + Trainer am Rand als Puffer

    # COCO-Klassen
    person_class: int = 0
    ball_class: int = 32

    # Inferenz / Backend
    backend: str = "openvino"        # openvino (Intel Arc/XPU) | cuda (NVIDIA) | cpu
    gpu_id: int = 0                  # welche GPU bei Multi-GPU (0, 1, ...) — eine pro Analyse
    device: str = ""                 # leer = automatisch aus backend/gpu_id abgeleitet
    # conf gilt fuer die Detektionen, die der Tracker ueberhaupt sieht. ByteTrack/BoT-SORT
    # leben davon, auch schwache Detektionen (0.1–0.3) zum Weiterfuehren bestehender
    # Tracks zu nutzen (zweite Zuordnungsstufe) — mit conf 0.30 bekamen sie die nie.
    # Neue Tracks entstehen weiterhin erst ab new_track_thresh (0.25) der Tracker-YAML.
    conf: float = 0.15
    ball_main_conf: float = 0.25     # Ball aus dem Hauptmodell nur ab dieser Konfidenz
    iou: float = 0.45
    imgsz: int = 1280
    precision: str = "fp16"          # fp16 | int8 | fp32  (betrifft nur den OpenVINO-Export)
    tracker: str = "bytetrack.yaml"  # oder botsort.yaml (BoT-SORT, stabiler bei Verdeckung)
    # Wie lange ein verlorener Track "am Leben" bleibt, bevor die ID verfällt — in
    # SEKUNDEN statt Frames, damit es unabhängig von fps und --fps-step dasselbe
    # bedeutet. Standard-YAML: 30 Frames (bei fps_step 2 nur 2,4 s). Längerer Puffer
    # = weniger ID-Wechsel bei Verdeckung; der Rest erledigt stitch.py nachträglich.
    track_buffer_sec: float = 2.0
    gmc: bool = False                # BoT-SORT: Kamerabewegungs-Kompensation pro Frame (CPU-teuer)

    # Optionales Ball-Spezialmodell: zweiter Inferenz-Pass NUR für den Ball.
    # Leer = aus (altes Verhalten, Ball kommt aus dem Hauptmodell). Pfad zu einem
    # .pt oder OpenVINO-Verzeichnis. Per Env BALL_MODEL setzbar, damit die Web-App
    # es ohne Code-Änderung übernimmt.
    ball_model: str = os.environ.get("BALL_MODEL", "")
    ball_conf: float = float(os.environ.get("BALL_CONF", "0.15"))  # Ball ist schwer -> niedriger
    # Zoom-Pass: Findet das Hauptmodell keinen Ball, wird ein Ausschnitt um die
    # letzte bekannte Ballposition noch einmal (hochskaliert) durch das Modell
    # geschickt. Ein 20-Pixel-Ball wird so zu 40-60 Pixeln und ist deutlich besser
    # erkennbar — ohne Fine-Tuning. Kostet nur dann eine zweite Inferenz, wenn der
    # Ball gerade fehlt. Nach ball_lost_max_sec ohne Treffer wird aufgegeben (Ball
    # ist dann meist außerhalb des Bildes).
    ball_crop: bool = False
    ball_crop_frac: float = 0.33     # Ausschnittsbreite als Anteil der Bildbreite
    ball_lost_max_sec: float = 4.0

    # Ablauf
    fps_step: int = 1                # jeden N-ten Frame verarbeiten
    warmup: int = 10                 # Aufwärmframes, zählen nicht in den Benchmark

    @property
    def max_persons(self) -> int:
        """Erwartete Obergrenze an Personen im Bild — für Sanity-Checks/Logging."""
        return self.teams * self.players_per_team + self.extra_persons


# ─────────────────────────────────────────────────────────────────────────────
# OPTIONALER VAAPI-DECODER (Intel Hardware-Decode über ffmpeg-Pipe)
# ─────────────────────────────────────────────────────────────────────────────
class VaapiCapture:
    """
    Hardware-Decode auf der iGPU/Arc via VAAPI. Nur nutzen, wenn der Decode
    im Benchmark als Flaschenhals auftaucht — sonst ist cv2.VideoCapture
    einfacher. Liest rohes bgr24 aus einer ffmpeg-Pipe.
    """
    def __init__(self, path: str, w: int = 1920, h: int = 1080):
        import subprocess as sp
        self._sp = sp
        self.path, self.w, self.h = path, w, h
        probe = cv2.VideoCapture(path)
        self.fps = probe.get(cv2.CAP_PROP_FPS) or 30.0
        self.total = int(probe.get(cv2.CAP_PROP_FRAME_COUNT))
        probe.release()
        self.pos = 0
        self.proc = None
        self._spawn(0)

    def _spawn(self, start_frame: int):
        if self.proc:
            self.proc.kill()
        ss = start_frame / self.fps
        cmd = [
            "ffmpeg", "-loglevel", "error",
            "-ss", f"{ss:.3f}",
            "-hwaccel", "vaapi", "-hwaccel_device", "/dev/dri/renderD128",
            "-hwaccel_output_format", "vaapi",
            "-i", self.path,
            "-vf", f"scale_vaapi=w={self.w}:h={self.h}:format=nv12,hwdownload,format=nv12",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
        ]
        self.proc = self._sp.Popen(cmd, stdin=self._sp.DEVNULL,
                                   stdout=self._sp.PIPE, bufsize=self.w * self.h * 3 * 8)
        self.pos = start_frame

    def get(self, prop):
        return {cv2.CAP_PROP_FPS: float(self.fps),
                cv2.CAP_PROP_FRAME_COUNT: float(self.total),
                cv2.CAP_PROP_FRAME_WIDTH: float(self.w),
                cv2.CAP_PROP_FRAME_HEIGHT: float(self.h),
                cv2.CAP_PROP_POS_FRAMES: float(self.pos)}.get(prop, 0.0)

    def set(self, prop, val):
        if prop == cv2.CAP_PROP_POS_FRAMES:
            self._spawn(int(val))
            return True
        return False

    def grab(self):
        raw = self.proc.stdout.read(self.w * self.h * 3)
        if len(raw) != self.w * self.h * 3:
            return False
        self.pos += 1
        self._last = raw
        return True

    def retrieve(self):
        return True, np.frombuffer(self._last, dtype=np.uint8).reshape((self.h, self.w, 3))

    def read(self):
        if not self.grab():
            return False, None
        return self.retrieve()

    def release(self):
        if self.proc:
            self.proc.kill()
            self.proc = None


def open_capture(path: str, backend: str):
    if backend == "vaapi":
        return VaapiCapture(path)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Video nicht lesbar: {path}")
    return cap


# ─────────────────────────────────────────────────────────────────────────────
# MODELL-LOADER (YOLO26 -> OpenVINO)
# ─────────────────────────────────────────────────────────────────────────────
def openvino_dir_for(model_pt: str, imgsz: int, precision: str) -> Path:
    """Export-Ordner je Modell UND Aufloesung. Der OpenVINO-Export ist statisch (feste
    Eingabegroesse): ein 1280er Export wuerde bei imgsz 1920 stillschweigend weiter mit
    1280 rechnen. Alte Exporte ohne Aufloesung im Namen gelten als 1280."""
    stem = Path(model_pt).stem
    suffix = "_int8_openvino_model" if precision == "int8" else "_openvino_model"
    legacy = Path(f"{stem}{suffix}")
    if imgsz == 1280 and legacy.exists():
        return legacy
    return Path(f"{stem}_{imgsz}{suffix}")


def ensure_openvino_export(model_pt: str, cfg: Config) -> Path:
    """Exportiert das .pt-Modell einmalig nach OpenVINO, falls noch nicht vorhanden."""
    from ultralytics import YOLO
    ov_dir = openvino_dir_for(model_pt, cfg.imgsz, cfg.precision)
    if ov_dir.exists():
        print(f"[Modell] OpenVINO-Export vorhanden: {ov_dir}")
        return ov_dir

    print(f"[Modell] Exportiere {model_pt} -> OpenVINO ({cfg.precision}, imgsz={cfg.imgsz}) ...")
    m = YOLO(model_pt)  # lädt Gewichte bei Bedarf automatisch herunter
    kwargs = dict(format="openvino", imgsz=cfg.imgsz, dynamic=False)
    if cfg.precision == "fp16":
        kwargs["half"] = True
    elif cfg.precision == "int8":
        # INT8 braucht Kalibrierungsdaten; coco128 wird von ultralytics automatisch geholt
        kwargs["int8"] = True
        kwargs["data"] = "coco128.yaml"
    out = m.export(**kwargs)
    out = Path(out)
    print(f"[Modell] Export fertig: {out}")
    return out


def make_tracker_yaml(tracker: str, buffer_sec: float, src_fps: float, fps_step: int,
                      gmc: bool = False) -> str:
    """Tracker-Konfiguration mit track_buffer in Frames (aus Sekunden) schreiben.

    'bytetrack'/'botsort' (mit oder ohne .yaml) werden aus den ultralytics-Defaults
    abgeleitet; ein eigener Pfad zu einer YAML wird unverändert übernommen, nur der
    Puffer wird ersetzt."""
    import tempfile
    try:
        from ultralytics.utils import YAML
        from ultralytics.utils.checks import check_yaml
        name = tracker if tracker.endswith(".yaml") else tracker + ".yaml"
        base = YAML.load(check_yaml(name))
    except Exception as e:
        print(f"[Tracker] Konnte Basis-Konfiguration '{tracker}' nicht laden ({e}) — nutze sie direkt.")
        return tracker
    frames = max(5, int(round(buffer_sec * src_fps / max(1, fps_step))))
    base["track_buffer"] = frames
    # BoT-SORT rechnet standardmaessig pro Frame eine globale Kamerabewegung auf der
    # CPU (sparseOptFlow) — bei 4 parallelen Laeufen auf 1280 px frisst das die CPU
    # und halbiert die fps. Bei fester Kamera bringt es nichts, bei Schwenks wenig
    # (der Kamera-Ausgleich laeuft ohnehin nachgelagert). Nur auf Wunsch (--gmc).
    if base.get("tracker_type") == "botsort" and not gmc:
        base["gmc_method"] = "none"
    fd, path = tempfile.mkstemp(prefix="tracker_", suffix=".yaml")
    os.close(fd)
    YAML.save(path, base)
    print(f"[Tracker] {base.get('tracker_type', tracker)} · Puffer {buffer_sec:.1f} s = {frames} Frames "
          f"(bei {src_fps:.1f} fps, jeder {fps_step}. Frame)")
    return path


def segment_range(start_f, end_f, ht_s, ht_e, segment, segments):
    """Frame-Bereich [a, b] des Segments 'segment' (1-basiert) von 'segments', gleich
    verteilt über die Spielzeit ohne Pause."""
    pause = (int(ht_s), int(ht_e)) if (ht_s and ht_e and ht_s < ht_e) else None
    play = (end_f - start_f + 1)
    if pause:
        play -= max(0, min(pause[1], end_f) - max(pause[0], start_f))

    def to_frame(off):            # Spielzeit-Offset -> echter Frame (Pause überspringen)
        f = start_f + off
        if pause and f >= pause[0]:
            f += pause[1] - pause[0]
        return f
    a = to_frame(play * (segment - 1) // segments)
    b = to_frame(play * segment // segments - 1) if segment < segments else end_f
    return max(start_f, a), min(end_f, b)


def resolve_device(cfg: "Config") -> str:
    """Effektiver ultralytics-Device-String aus Backend + GPU-ID (oder Override)."""
    if cfg.device:
        return cfg.device
    if cfg.backend == "cuda":
        return str(cfg.gpu_id)   # ultralytics: 0, 1, ...
    if cfg.backend == "cpu":
        return "cpu"
    # OpenVINO auf Intel-GPU: ultralytics bildet 'xpu:N' auf OpenVINO 'GPU.N' ab.
    # (ONEAPI_DEVICE_SELECTOR greift nur fuer SYCL/Level Zero, NICHT fuer das
    # OpenCL-basierte OpenVINO-GPU-Plugin — ohne den Index landet alles auf GPU.0.)
    return f"xpu:{cfg.gpu_id}"


def load_tracker_model(model_pt: str, cfg: Config):
    from ultralytics import YOLO
    if cfg.backend in ("cuda", "cpu"):
        # Natives PyTorch-Modell direkt laden — kein OpenVINO-Export
        print(f"[Modell] Lade {model_pt} direkt (Backend: {cfg.backend}, Device: {resolve_device(cfg)})")
        return YOLO(model_pt)
    # OpenVINO (Intel Arc / XPU)
    ov_dir = ensure_openvino_export(model_pt, cfg)
    print(f"[Modell] Lade OpenVINO-Modell '{ov_dir}' auf '{resolve_device(cfg)}' ...")
    return YOLO(str(ov_dir))


# ─────────────────────────────────────────────────────────────────────────────
# MARKEN (Spielstart / Halbzeit / Ende) — Mechanik aus deinem alten Skript
# ─────────────────────────────────────────────────────────────────────────────
def load_marks(marks_path: Optional[str], total: int) -> dict:
    marks = {"start": 0, "ht_start": None, "ht_end": None, "end": total - 1}
    if marks_path and Path(marks_path).exists():
        try:
            marks.update(json.loads(Path(marks_path).read_text()))
            print(f"[Marks] Geladen aus {marks_path}: {marks}")
        except Exception as e:
            print(f"[Marks] Konnte {marks_path} nicht lesen ({e}) — nutze ganzes Video.")
    return marks


def pick_marks_interactive(video: str, marks_path: str) -> dict:
    """
    Interaktiver Timeline-Picker (portiert aus dem alten Skript).
    Tasten:
      [1] Spielstart  [2] Pausenstart  [3] Pauseende  [4] Spielende  [T] Tagging-Frame
      [A]/[D] -/+ 1 Sek    [Y]/[X] -/+ 10 Sek    [C]/[V] -/+ 1 Min
      Schieberegler frei ziehen    [ENTER] Speichern & Weiter
    Schreibt dasselbe marks.json-Format, das die Analyse liest.
    """
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise FileNotFoundError(f"Video nicht lesbar: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    win = "Marken: [1]Start [2]Pausenstart [3]Pauseende [4]Ende [T]Tagging [ENTER]Fertig"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 760)

    marks = {"start": 0, "ht_start": None, "ht_end": None, "end": total - 1, "tag": None}
    if Path(marks_path).exists():
        try:
            marks.update(json.loads(Path(marks_path).read_text()))
        except Exception:
            pass

    state = {"pos": int(marks.get("tag") or marks.get("start") or 0), "dirty": True}

    def on_track(val):
        state["pos"] = int(val)
        state["dirty"] = True

    cv2.createTrackbar("Frame", win, 0, max(1, total - 1), on_track)
    cv2.setTrackbarPos("Frame", win, state["pos"])

    def fmt(f_idx):
        if f_idx is None:
            return "--:--"
        s = int(f_idx / fps)
        return f"{s // 60:02d}:{s % 60:02d} (#{f_idx})"

    def jump(delta_frames):
        state["pos"] = max(0, min(total - 1, state["pos"] + delta_frames))
        cv2.setTrackbarPos("Frame", win, state["pos"])
        state["dirty"] = True

    frame = None
    while True:
        if state["dirty"]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, state["pos"])
            ok, frame = cap.read()
            if not ok:
                frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            state["dirty"] = False

        disp = frame.copy()
        h, w = disp.shape[:2]
        cv2.rectangle(disp, (0, 0), (w, 84), (15, 15, 15), -1)
        t1 = (f"Aktuell: {fmt(state['pos'])}   |   [1] Start: {fmt(marks['start'])}"
              f"   |   [2] Pausenstart: {fmt(marks['ht_start'])}")
        t2 = (f"[3] Pauseende: {fmt(marks['ht_end'])}   |   [4] Ende: {fmt(marks['end'])}"
              f"   |   [T] Tagging-Frame: {fmt(marks['tag'])}")
        t3 = "[A/D] -/+ 1 Sek   [Y/X] -/+ 10 Sek   [C/V] -/+ 1 Min   [ENTER] Speichern & Weiter"
        cv2.putText(disp, t1, (15, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 220), 2)
        cv2.putText(disp, t2, (15, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (100, 255, 120), 2)
        cv2.putText(disp, t3, (15, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (200, 200, 200), 1)
        cv2.imshow(win, disp)

        k = cv2.waitKey(30) & 0xFF
        if k in (13, 10):                       # ENTER
            break
        elif k == ord('1'): marks["start"] = state["pos"]
        elif k == ord('2'): marks["ht_start"] = state["pos"]
        elif k == ord('3'): marks["ht_end"] = state["pos"]
        elif k == ord('4'): marks["end"] = state["pos"]
        elif k in (ord('t'), ord('T')): marks["tag"] = state["pos"]
        elif k in (ord('a'), ord('A')): jump(-int(fps))
        elif k in (ord('d'), ord('D')): jump(int(fps))
        elif k in (ord('y'), ord('Y')): jump(-int(fps * 10))
        elif k in (ord('x'), ord('X')): jump(int(fps * 10))
        elif k in (ord('c'), ord('C')): jump(-int(fps * 60))
        elif k in (ord('v'), ord('V')): jump(int(fps * 60))

    cap.release()
    cv2.destroyWindow(win)
    if marks["tag"] is None:
        marks["tag"] = marks["start"]
    Path(marks_path).write_text(json.dumps(marks, indent=2))
    print(f"[Marks] Gesetzt: Start={fmt(marks['start'])} | Pause={fmt(marks['ht_start'])}->"
          f"{fmt(marks['ht_end'])} | Ende={fmt(marks['end'])} | Tag={fmt(marks['tag'])}")
    print(f"[Marks] Gespeichert -> {marks_path}")
    return marks


# ─────────────────────────────────────────────────────────────────────────────
# PREVIEW (Sichtkontrolle; Farbe pro Track-ID, Team-Farben kommen später)
# ─────────────────────────────────────────────────────────────────────────────
def _pick_ball(candidates, previous, frame_no, fps, width):
    """Bei ähnlicher Konfidenz die kurz zuvor beobachtete Spur bevorzugen."""
    if not candidates:
        return None
    def score(box):
        x1, y1, x2, y2, confidence = box
        if previous is None:
            return confidence
        x, y, f = previous
        dt = (frame_no-f)/fps
        if not 0 < dt <= 0.25:
            return confidence
        distance = ((x-(x1+x2)/2)**2 + (y-(y1+y2)/2)**2)**0.5
        return confidence + 0.20 * max(0, 1-distance/(width*(0.02+dt)))
    return max(candidates, key=score)


def _id_color(track_id: int) -> Tuple[int, int, int]:
    # deterministische, gut unterscheidbare Farbe pro ID
    rng = (track_id * 0x9E3779B1) & 0xFFFFFF
    return (64 + rng & 0xBF, 64 + (rng >> 8) & 0xBF, 64 + (rng >> 16) & 0xBF)


def _torso_rgb(frame, x1, y1, x2, y2):
    """Mittlere Oberkörperfarbe (RGB) eines Spielers — mittlerer Brust-/Rumpfbereich."""
    h, w = frame.shape[:2]
    bh, bw = y2 - y1, x2 - x1
    if bh <= 4 or bw <= 4:
        return None
    ty1 = max(0, int(y1 + 0.18 * bh)); ty2 = min(h, int(y1 + 0.50 * bh))
    tx1 = max(0, int(x1 + 0.25 * bw)); tx2 = min(w, int(x2 - 0.25 * bw))
    if ty2 <= ty1 or tx2 <= tx1:
        return None
    patch = frame[ty1:ty2, tx1:tx2]
    if patch.size == 0:
        return None
    b, g, r = patch.reshape(-1, 3).mean(axis=0)   # cv2 ist BGR
    return [int(r), int(g), int(b)]


def draw_preview(frame, persons, ball, frame_no, fps_live, cfg) -> np.ndarray:
    disp = frame
    for (x1, y1, x2, y2, tid, conf) in persons:
        c = _id_color(tid)
        cv2.rectangle(disp, (x1, y1), (x2, y2), c, 2)
        cv2.putText(disp, f"#{tid}", (x1, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2, cv2.LINE_AA)
    if ball:
        x1, y1, x2, y2 = ball[:4]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.circle(disp, (cx, cy), 10, (0, 255, 255), 2)
        cv2.putText(disp, "BALL", (x1, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    h, w = disp.shape[:2]
    cv2.rectangle(disp, (0, 0), (w, 32), (0, 0, 0), -1)
    over = len(persons) > cfg.max_persons
    hud = (f"Frame {frame_no} | {fps_live:5.1f} FPS | Personen {len(persons)}"
           f"{'  (ueber Erwartung!)' if over else ''} | Ball {'ja' if ball else 'nein'}")
    cv2.putText(disp, hud, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 220) if not over else (0, 165, 255), 2, cv2.LINE_AA)
    return disp


# ─────────────────────────────────────────────────────────────────────────────
# HAUPT-ENGINE: Detection + Tracking + Benchmark
# ─────────────────────────────────────────────────────────────────────────────
def run(video: str, model_pt: str, cfg: Config,
        marks_path: Optional[str], decode_backend: str,
        benchmark: bool, preview: bool, max_frames: Optional[int],
        progress: bool = False, progress_every: float = 1.0,
        out_path: Optional[str] = None, half: Optional[int] = None,
        segment: Optional[int] = None, segments: int = 1):

    model = load_tracker_model(model_pt, cfg)

    # Optionales Ball-Spezialmodell (zweiter Pass nur für den Ball)
    ball_model = None
    if cfg.ball_model:
        if not Path(cfg.ball_model).exists():
            print(f"[Modell] BALL_MODEL gesetzt, aber nicht gefunden: {cfg.ball_model} "
                  f"-> Ball-Pass uebersprungen (Ball kommt aus dem Hauptmodell)")
        else:
            print(f"[Modell] Ball-Spezialmodell aktiv: {cfg.ball_model} (conf {cfg.ball_conf})")
            ball_model = load_tracker_model(cfg.ball_model, cfg)

    # Zoom-Pass braucht eine EIGENE Modell-Instanz: predict() auf derselben Instanz
    # würde den Tracker-Zustand (persist) mit den Ausschnitt-Ergebnissen füttern.
    crop_model = None
    if cfg.ball_crop:
        crop_model = ball_model if ball_model is not None else load_tracker_model(model_pt, cfg)
        print(f"[Modell] Zoom-Pass für den Ball aktiv (Ausschnitt {cfg.ball_crop_frac:.2f} Bildbreite, "
              f"bis {cfg.ball_lost_max_sec:.0f} s nach letzter Ballposition)")

    cap = open_capture(video, decode_backend)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    marks = load_marks(marks_path, total)

    start_f = int(marks.get("start") or 0)
    end_f = int(marks.get("end") or (total - 1))
    ht_s, ht_e = marks.get("ht_start"), marks.get("ht_end")

    # Pro Halbzeit: Spiel an der Pause in zwei unabhängige Läufe teilen
    # (je einer kann per --gpu-id auf einer eigenen B60 parallel laufen)
    if half == 1:
        if not marks.get("ht_start"):
            raise SystemExit("[Fehler] --half 1 braucht 'ht_start' (Pausenstart) in den Marks.")
        end_f = int(marks["ht_start"]) - 1
        ht_s = ht_e = None
    elif half == 2:
        if not marks.get("ht_end"):
            raise SystemExit("[Fehler] --half 2 braucht 'ht_end' (Pauseende) in den Marks.")
        start_f = int(marks["ht_end"])
        ht_s = ht_e = None

    # Segment I von N: die reine Spielzeit (ohne Pause) in N gleich lange Stücke teilen.
    # Ein Stück darf die Pause enthalten — die wird im Loop ohnehin übersprungen.
    # So lasten beliebig viele GPU-Streams ein Spiel gleichmäßig aus; die
    # Fragmentgrenzen kittet stitch.py hinterher.
    if segment is not None and segments > 1:
        seg_start, seg_end = segment_range(start_f, end_f, ht_s, ht_e, segment, segments)
        print(f"[Segment] {segment}/{segments}: Frames {seg_start}..{seg_end}")
        start_f, end_f = seg_start, seg_end

    # Analyse-Ausgabe (JSONL): Meta-Kopf + pro Frame Spieler-/Ball-Positionen
    out_f = None
    if out_path:
        out_f = open(out_path, "w", encoding="utf-8")
        out_f.write(json.dumps({
            "type": "meta", "video": video, "fps": src_fps,
            "width": width, "height": height,
            "players_per_team": cfg.players_per_team, "teams": cfg.teams,
            "start_frame": start_f, "fps_step": cfg.fps_step, "half": half,
            "segment": [segment, segments] if segment is not None else None,
        }) + "\n")

    print(f"\n[Engine] {total} Frames @ {src_fps:.1f} fps | Analyse {start_f}..{end_f} "
          f"| jeder {cfg.fps_step}. Frame | Format {cfg.teams}x{cfg.players_per_team}")
    if preview:
        try:
            cv2.namedWindow("Tracking", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Tracking", 1280, 720)
        except Exception:
            print("[Engine] Kein Display — Preview deaktiviert.")
            preview = False

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    frame_no = start_f

    # Benchmark-Zähler
    n_proc = 0
    t_decode = 0.0
    t_infer = 0.0
    t_wall0 = None
    roll = []  # (zeitstempel) für Live-FPS

    # Geplante Frame-Anzahl für Fortschritt/ETA (Halbzeitpause rausgerechnet)
    span = max(0, end_f - start_f)
    if ht_s and ht_e:
        span -= max(0, min(int(ht_e), end_f) - max(int(ht_s), start_f))
    planned = max(1, span // cfg.fps_step)
    last_prog = time.perf_counter()

    def _hms(sec: float) -> str:
        sec = int(max(0, sec))
        h, m, s = sec // 3600, (sec % 3600) // 60, sec % 60
        return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"

    tracker_yaml = make_tracker_yaml(cfg.tracker, cfg.track_buffer_sec, src_fps, cfg.fps_step, cfg.gmc)
    track_kwargs = dict(
        persist=True, device=cfg.device, imgsz=cfg.imgsz,
        conf=cfg.conf, iou=cfg.iou, classes=[cfg.person_class, cfg.ball_class],
        tracker=tracker_yaml, verbose=False,
    )
    if cfg.backend == "cuda" and cfg.precision == "fp16":
        track_kwargs["half"] = True

    ball_kwargs = dict(device=cfg.device, imgsz=cfg.imgsz,
                       conf=cfg.ball_conf, iou=cfg.iou, verbose=False)
    if cfg.backend == "cuda" and cfg.precision == "fp16":
        ball_kwargs["half"] = True
    # Zoom-Pass: Hauptmodell (COCO, Klasse 32) oder Ball-Spezialmodell (eigene Klasse 0)
    crop_kwargs = dict(ball_kwargs)
    if ball_model is None:
        crop_kwargs["classes"] = [cfg.ball_class]
    last_ball = None            # (cx, cy, frame_no) der letzten echten Ballposition
    n_crop = n_crop_hit = 0

    while frame_no <= end_f:
        if max_frames and n_proc >= max_frames + cfg.warmup:
            break
        # Halbzeitpause überspringen
        if ht_s and ht_e and ht_s <= frame_no < ht_e:
            print(f"[Engine] Ueberspringe Halbzeit {frame_no} -> {ht_e}")
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(ht_e))
            frame_no = int(ht_e)
            continue

        td0 = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            break
        # Frames gemäß fps_step überspringen (nur dekodieren, nicht inferieren).
        # frame_no wird NUR unten um fps_step erhöht — vorher zählte die Schleife hier
        # zusätzlich mit, sodass "jeder 3. Frame" in Wahrheit jeder 5. war und der
        # Fortschritt bei 60 % stehen blieb.
        for _ in range(cfg.fps_step - 1):
            if not cap.grab():
                break
        t_decode += time.perf_counter() - td0

        ti0 = time.perf_counter()
        res = model.track(frame, **track_kwargs)[0]
        t_infer += time.perf_counter() - ti0

        # Nach dem Warmup zählt die Wall-Clock
        if n_proc == cfg.warmup:
            t_wall0 = time.perf_counter()

        # Ergebnisse aufsplitten: Personen (mit Track-ID) vs. Ball
        persons, candidates = [], []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy().astype(int)
            clss = res.boxes.cls.cpu().numpy().astype(int)
            confs = res.boxes.conf.cpu().numpy()
            ids = (res.boxes.id.cpu().numpy().astype(int)
                   if res.boxes.id is not None else np.full(len(clss), -1))
            for (x1, y1, x2, y2), cl, cf, tid in zip(xyxy, clss, confs, ids):
                if cl == cfg.person_class:
                    persons.append((x1, y1, x2, y2, int(tid), float(cf)))
                elif cl == cfg.ball_class and cf >= cfg.ball_main_conf:
                    candidates.append((x1, y1, x2, y2, float(cf)))

        # Auch Kandidaten des Hauptmodells für die spätere Feldprüfung erhalten.
        if ball_model is not None:
            bres = ball_model.predict(frame, **ball_kwargs)[0]
            if bres.boxes is not None and len(bres.boxes) > 0:
                bx = bres.boxes.xyxy.cpu().numpy().astype(int)
                bcf = bres.boxes.conf.cpu().numpy()
                for box, score in zip(bx, bcf):
                    candidates.append((*map(int, box), float(score)))
        ball = _pick_ball(candidates, last_ball, frame_no, src_fps, width)

        # Zoom-Pass: Ball fehlt, aber vor kurzem war er da -> Ausschnitt hochskaliert nachsehen
        if ball is None and crop_model is not None and last_ball is not None:
            lost_sec = (frame_no - last_ball[2]) / src_fps
            if lost_sec <= cfg.ball_lost_max_sec:
                cw = int(width * cfg.ball_crop_frac * (1.0 + min(2.0, lost_sec)))
                cw = max(256, min(width, cw))
                ch = max(144, min(height, int(cw * 0.6)))
                x0 = int(max(0, min(width - cw, last_ball[0] - cw // 2)))
                y0 = int(max(0, min(height - ch, last_ball[1] - ch // 2)))
                crop = frame[y0:y0 + ch, x0:x0 + cw]
                n_crop += 1
                cres = crop_model.predict(crop, **crop_kwargs)[0]
                if cres.boxes is not None and len(cres.boxes) > 0:
                    bx = cres.boxes.xyxy.cpu().numpy().astype(int)
                    bcf = cres.boxes.conf.cpu().numpy()
                    for (left, top, right, bottom), score in zip(bx, bcf):
                        candidates.append((int(left)+x0, int(top)+y0, int(right)+x0,
                                           int(bottom)+y0, float(score)))
                    ball = _pick_ball(candidates, last_ball, frame_no, src_fps, width)
                    n_crop_hit += 1
        if ball is not None:
            last_ball = ((ball[0] + ball[2]) // 2, (ball[1] + ball[3]) // 2, frame_no)

        # Analyse-Zeile schreiben: Ballmittelpunkt + Spieler (ID, Fußpunkt) + Trikotfarbe
        if out_f is not None:
            bc = [int((ball[0] + ball[2]) / 2), int((ball[1] + ball[3]) / 2)] if ball else None
            pl = [[tid, int((x1 + x2) / 2), int(y2)] for (x1, y1, x2, y2, tid, cf) in persons]
            # Oberkörperfarbe je Spieler (für spätere Team-Zuordnung); getrenntes Feld "c"
            cols = []
            for (x1, y1, x2, y2, tid, cf) in persons:
                rgb = _torso_rgb(frame, x1, y1, x2, y2)
                if rgb is not None:
                    cols.append([tid, rgb[0], rgb[1], rgb[2]])
            row = {"f": frame_no, "t": round(frame_no / src_fps, 3), "b": bc, "p": pl, "c": cols}
            if len(candidates) > 1:
                row["ball_candidates"] = [[int((l+r)/2), int((top+bottom)/2), round(score, 4)]
                                          for l, top, r, bottom, score in candidates]
            out_f.write(json.dumps(row) + "\n")

        # Live-FPS (gleitend über die letzte Sekunde)
        now = time.perf_counter()
        roll.append(now)
        roll = [t for t in roll if now - t <= 1.0]
        fps_live = len(roll) / max(now - roll[0], 1e-6) if len(roll) > 1 else 0.0

        if progress and (now - last_prog) >= progress_every:
            pct = 100.0 * n_proc / planned
            bw = 32
            done = int(bw * min(1.0, n_proc / planned))
            bar = "█" * done + "░" * (bw - done)
            eta = (planned - n_proc) / max(fps_live, 0.1)
            print(f"\r[{bar}] {pct:5.1f}% | {n_proc}/{planned} | "
                  f"{fps_live:5.1f} fps | ETA {_hms(eta)}   ", end="", flush=True)
            last_prog = now

        if preview:
            disp = draw_preview(frame, persons, ball, frame_no, fps_live, cfg)
            cv2.imshow("Tracking", disp)
            if (cv2.waitKey(1) & 0xFF) in (ord('q'), 27):
                print("[Engine] Abbruch durch Nutzer.")
                break

        if not benchmark and not progress and n_proc % 200 == 0:
            print(f"[Engine] Frame {frame_no}/{end_f} | {fps_live:5.1f} fps "
                  f"| Personen {len(persons)} | Ball {'ja' if ball else 'nein'}")

        n_proc += 1
        frame_no += cfg.fps_step

    cap.release()
    if out_f is not None:
        out_f.close()
    if preview:
        cv2.destroyAllWindows()
    if progress:
        print()  # Zeilenumbruch nach dem Fortschrittsbalken
    if out_path:
        print(f"[Output] Analyse geschrieben -> {out_path}  (für events.py)")
    if crop_model is not None:
        print(f"[Zoom-Pass] {n_crop} Ausschnitte geprüft, {n_crop_hit} Bälle nachträglich gefunden")
    if tracker_yaml != cfg.tracker:
        try:
            os.unlink(tracker_yaml)
        except OSError:
            pass

    # ── Benchmark-Auswertung ────────────────────────────────────────────────
    measured = max(0, n_proc - cfg.warmup)
    wall = (time.perf_counter() - t_wall0) if t_wall0 else 0.0
    print("\n" + "=" * 64)
    print("  BENCHMARK")
    print("=" * 64)
    print(f"  Modell           : {model_pt}  ({cfg.precision}, imgsz={cfg.imgsz})")
    print(f"  Backend / Device : {cfg.backend} / {cfg.device}   Tracker: {cfg.tracker}")
    print(f"  Verarbeitet      : {measured} Frames (nach {cfg.warmup} Warmup)")
    if measured and wall > 0:
        print(f"  Ende-zu-Ende     : {measured / wall:6.1f} fps  ({wall:.1f}s)")
    if t_infer > 0:
        print(f"  Nur Inferenz     : {n_proc / t_infer:6.1f} fps  "
              f"({1000 * t_infer / max(n_proc,1):.1f} ms/Frame)")
    if t_decode > 0:
        print(f"  Nur Decode       : {n_proc / t_decode:6.1f} fps  "
              f"({1000 * t_decode / max(n_proc,1):.1f} ms/Frame)")
    print("=" * 64)
    print("  Hinweis: Dominiert 'Decode' -> auf --decode vaapi / decord wechseln.")
    print("           Dominiert 'Inferenz' -> kleineres Modell oder INT8 / imgsz runter.\n")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def build_parser():
    p = argparse.ArgumentParser(description="GPU-Kern: Detection + Tracking (Intel Arc / OpenVINO)")
    p.add_argument("--video", help="Pfad zum Spielvideo")
    p.add_argument("--model", default="yolo26s.pt",
                   help="YOLO-Modell (yolo26n/s/m/l.pt oder yolo11*.pt)")
    p.add_argument("--backend", default="openvino", choices=["openvino", "cuda", "cpu"],
                   help="openvino = Intel Arc/XPU (Standard) | cuda = NVIDIA | cpu")
    p.add_argument("--gpu-id", type=int, default=0,
                   help="Welche GPU bei Multi-GPU (0, 1, ...); pro Analyse eine GPU")
    p.add_argument("--device", default=None,
                   help="Optionaler expliziter Device-Override (sonst aus --backend/--gpu-id)")
    p.add_argument("--precision", default="fp16", choices=["fp16", "int8", "fp32"])
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--conf", type=float, default=0.15,
                   help="Detektionsschwelle fuer den Tracker (niedrig = schwache Detektionen halten Tracks am Leben)")
    p.add_argument("--ball-main-conf", type=float, default=0.25,
                   help="Ball aus dem Hauptmodell erst ab dieser Konfidenz (Standard 0.25)")
    p.add_argument("--ball-model", default=None,
                   help="optionales Ball-Spezialmodell (.pt oder OpenVINO-Verzeichnis); leer = aus")
    p.add_argument("--ball-conf", type=float, default=None,
                   help="Konfidenzschwelle fuers Ball-Spezialmodell (Default 0.15)")
    p.add_argument("--tracker", default="bytetrack.yaml",
                   help="bytetrack | botsort (oder Pfad zu einer eigenen Tracker-YAML)")
    p.add_argument("--track-buffer-sec", type=float, default=2.0,
                   help="wie lange ein verlorener Track seine ID behaelt (Sekunden, Standard 2.0)")
    p.add_argument("--gmc", action="store_true",
                   help="BoT-SORT: Kamerabewegung pro Frame kompensieren (sparseOptFlow, CPU-teuer; Standard aus)")
    p.add_argument("--ball-crop", action="store_true",
                   help="Zoom-Pass: fehlt der Ball, Ausschnitt um die letzte Position hochskaliert nachpruefen")
    p.add_argument("--ball-crop-frac", type=float, default=0.33,
                   help="Ausschnittsbreite fuer den Zoom-Pass als Anteil der Bildbreite (Standard 0.33)")
    p.add_argument("--ball-lost-max-sec", type=float, default=4.0,
                   help="Zoom-Pass nur so lange nach der letzten Ballposition versuchen (Standard 4 s)")
    p.add_argument("--fps-step", type=int, default=1, help="jeden N-ten Frame")
    p.add_argument("--players-per-team", type=int, default=11, help="7 / 9 / 11 (Jugend)")
    p.add_argument("--teams", type=int, default=2)
    p.add_argument("--segment", type=int, default=None,
                   help="Segment I (1-basiert) von --segments N: Spielzeit gleichmaessig aufteilen (Ausgabe _sI)")
    p.add_argument("--segments", type=int, default=1, help="Anzahl Segmente (siehe --segment)")
    p.add_argument("--half", type=int, default=None, choices=[1, 2],
                   help="nur 1. oder 2. Halbzeit analysieren (teilt an den Marks ht_start/ht_end); "
                        "beide Halbzeiten parallel je GPU = halbe Wall-Time")
    p.add_argument("--decode", default="opencv", choices=["opencv", "vaapi"])
    p.add_argument("--marks", default=None, help="Pfad zu *_marks.json")
    p.add_argument("--pick-marks", action="store_true",
                   help="Timeline-Picker oeffnen, Marken setzen/speichern, dann analysieren")
    p.add_argument("--benchmark", action="store_true", help="still laufen, nur FPS messen")
    p.add_argument("--progress", action="store_true",
                   help="Fortschrittsbalken mit Prozent, FPS und ETA anzeigen")
    p.add_argument("--progress-every", type=float, default=1.0,
                   help="Aktualisierungsintervall des Fortschritts in Sekunden (Standard 1.0)")
    p.add_argument("--no-preview", action="store_true")
    p.add_argument("--max-frames", type=int, default=None,
                   help="Nur so viele Frames messen (schneller Benchmark)")
    p.add_argument("--out", default=None,
                   help="Analyse-Ausgabe (JSONL); Standard <video>_analysis.jsonl")
    p.add_argument("--no-out", action="store_true",
                   help="keine Analyse-Ausgabe schreiben (z. B. beim reinen Benchmark)")
    p.add_argument("--export-only", action="store_true",
                   help="Nur OpenVINO-Export erzeugen, dann beenden")
    return p


def main():
    args = build_parser().parse_args()
    cfg = Config(
        players_per_team=args.players_per_team, teams=args.teams,
        backend=args.backend, gpu_id=args.gpu_id, device=(args.device or ""),
        conf=args.conf, ball_main_conf=args.ball_main_conf, imgsz=args.imgsz,
        precision=args.precision, tracker=args.tracker, fps_step=max(1, args.fps_step),
        track_buffer_sec=max(0.2, args.track_buffer_sec), gmc=args.gmc,
        ball_crop=args.ball_crop, ball_crop_frac=max(0.1, min(1.0, args.ball_crop_frac)),
        ball_lost_max_sec=max(0.5, args.ball_lost_max_sec),
    )
    if args.ball_model is not None:
        cfg.ball_model = args.ball_model
    if args.ball_conf is not None:
        cfg.ball_conf = args.ball_conf
    cfg.device = resolve_device(cfg)
    if cfg.backend == "openvino":
        print(f"[GPU] OpenVINO-Device fuer diesen Lauf: {cfg.device} (= GPU.{cfg.gpu_id})")

    if args.export_only:
        if cfg.backend != "openvino":
            print(f"[Hinweis] --export-only betrifft nur OpenVINO; bei '{cfg.backend}' nicht nötig.")
        else:
            ensure_openvino_export(args.model, cfg)
            print("[OK] Export fertig. Jetzt mit --video benchmarken.")
        return

    if not args.video or not Path(args.video).exists():
        print(f"[FEHLER] Video nicht gefunden: {args.video}")
        sys.exit(1)

    # Marken-Pfad: explizit via --marks, sonst <videoname>_marks.json neben dem Video
    marks_path = args.marks or str(Path(args.video).with_name(Path(args.video).stem + "_marks.json"))

    if args.pick_marks:
        pick_marks_interactive(args.video, marks_path)

    suffix = f"_h{args.half}" if args.half else (f"_s{args.segment}" if args.segment else "")
    out_path = None if args.no_out else (
        args.out or str(Path(args.video).with_name(Path(args.video).stem + suffix + "_analysis.jsonl")))

    run(video=args.video, model_pt=args.model, cfg=cfg,
        marks_path=marks_path, decode_backend=args.decode,
        benchmark=args.benchmark, preview=not args.no_preview,
        max_frames=args.max_frames,
        progress=args.progress, progress_every=args.progress_every,
        out_path=out_path, half=args.half,
        segment=args.segment, segments=max(1, args.segments))


if __name__ == "__main__":
    main()
