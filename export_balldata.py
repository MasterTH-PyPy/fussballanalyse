#!/usr/bin/env python3
"""
export_balldata.py — aus Tracking-Daten + Ball-Labels ein YOLO-Datenset für ein
Ball-Spezialmodell bauen (Fine-Tuning-Grundlage).

Quellen pro Spiel:
  * harte Positives  — vom Menschen geklickte Bälle (…_balllabels.jsonl, verdict=ball)
  * leichte Positives — Frames, in denen der Tracker den Ball schon fand ("b" gesetzt)
  * Negatives        — vom Menschen als "nicht im Bild" bestätigte Frames (verdict=absent)

Da nur Ball-Mittelpunkte vorliegen (keine Boxgröße), wird eine feste, normierte
Boxgröße gesetzt (--box, Default ~1,3 % der Bildbreite; YOLO ist da gutmütig).

  python export_balldata.py <stem>_analysis.jsonl [<stem>_h2_analysis.jsonl ...]
         [--out balldata] [--box 0.013] [--auto-pos 1200] [--val 0.15] [--seed 42]

Das Skript extrahiert die Frames per ffmpeg (Vollbild), schreibt images/ + labels/
in YOLO-Struktur, data.yaml und einen fertigen Trainingsbefehl.
Mehrere Spiele: einfach erneut mit --out auf denselben Ordner laufen lassen
(--append), dann wächst das Datenset.
"""

import argparse
import json
import random
import statistics
import subprocess
from pathlib import Path

import cv2

VIDEO_EXT = (".mp4", ".mkv", ".avi", ".mov", ".m4v")
LABEL_SUFFIXES = ("_h1_analysis.jsonl", "_h2_analysis.jsonl", "_analysis.jsonl")


def stem_of(analysis_path):
    s = str(Path(analysis_path))
    for suf in LABEL_SUFFIXES:
        if s.endswith(suf):
            return s[:-len(suf)]
    return str(Path(analysis_path).with_suffix(""))


def find_video(stem):
    for e in VIDEO_EXT:
        if Path(stem + e).exists():
            return stem + e
    return None


def load_jsonl(path):
    out = []
    p = Path(path)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
    return out


def extract(video, t, out_png):
    pre = min(2.0, t)
    cmd = ["ffmpeg", "-y", "-ss", f"{max(0.0, t - pre):.2f}", "-i", video,
           "-ss", f"{pre:.2f}", "-frames:v", "1", str(out_png)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode == 0 and Path(out_png).exists()


def main():
    ap = argparse.ArgumentParser(description="YOLO-Ball-Datenset aus Labels + Tracking bauen")
    ap.add_argument("analysis", nargs="+", help="*_analysis.jsonl eines Spiels (h1/h2 zusammen)")
    ap.add_argument("--out", default="balldata", help="Zielordner (Default balldata)")
    ap.add_argument("--box", type=float, default=0.013, help="normierte Boxgröße (Default 0.013)")
    ap.add_argument("--auto-pos", type=int, default=1200, help="max. leichte Positives aus dem Tracker")
    ap.add_argument("--val", type=float, default=0.15, help="Validierungsanteil")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--append", action="store_true", help="in bestehendes Datenset dazupacken")
    args = ap.parse_args()
    random.seed(args.seed)

    stem = stem_of(args.analysis[0])
    video = find_video(stem)
    if not video:
        print(f"Kein Video zu {stem} gefunden ({'/'.join(VIDEO_EXT)}).")
        return
    tag = Path(stem).name          # Präfix, damit Frames mehrerer Spiele nicht kollidieren

    # ── Samples sammeln: (t, box|None)  box=(xc,yc) normiert, None = Negativ ──────
    pos, neg = {}, {}              # t -> (x,y) bzw. t -> True  (dedupe über t)

    # harte Positives / Negatives aus den menschlichen Labels
    human = load_jsonl(stem + "_balllabels.jsonl")
    by_f = {}
    for l in human:
        by_f.setdefault(l["f"], []).append(l)
    for f, ls in by_f.items():
        t = ls[0].get("t", 0)
        balls = [l for l in ls if l.get("verdict") == "ball" and "x" in l]
        if balls:
            x = statistics.median(l["x"] for l in balls)
            y = statistics.median(l["y"] for l in balls)
            pos[round(t, 3)] = (x, y)
        elif any(l.get("verdict") == "absent" for l in ls):
            neg[round(t, 3)] = True
    n_human_pos, n_neg = len(pos), len(neg)

    # leichte Positives aus dem Tracker ("b" gesetzt) — pixelbasiert, später normiert
    autos = []
    for ap_ in args.analysis:
        for fr in load_jsonl(ap_):
            b = fr.get("b")
            if b:
                autos.append((round(fr.get("t", 0), 3), b))
    random.shuffle(autos)
    autos = autos[: max(0, args.auto_pos)]
    auto_px = {t: b for t, b in autos if round(t, 3) not in pos and round(t, 3) not in neg}

    print(f"Quellen: {n_human_pos} harte + {len(auto_px)} leichte Positives, {n_neg} Negatives")

    # ── Ordner anlegen ────────────────────────────────────────────────────────
    out = Path(args.out)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    # alle Samples als Liste (t, kind) mit kind: ("pos",(x,y)) | ("autopos",bpx) | ("neg",None)
    samples = ([(t, ("pos", xy)) for t, xy in pos.items()]
               + [(t, ("autopos", b)) for t, b in auto_px.items()]
               + [(t, ("neg", None)) for t in neg])
    random.shuffle(samples)
    n_val = int(len(samples) * args.val)
    val_set = set(id(s) for s in samples[:n_val])

    half = args.box / 2.0
    written = {"train": 0, "val": 0}
    skipped = 0
    for i, (t, (kind, data)) in enumerate(samples):
        split = "val" if id(samples[i]) in val_set else "train"
        name = f"{tag}_{int(t * 1000)}"
        img = out / f"images/{split}/{name}.jpg"
        lab = out / f"labels/{split}/{name}.txt"
        if args.append and img.exists():
            continue
        if not extract(video, t, img):
            skipped += 1
            continue
        line = ""
        if kind == "autopos":
            im = cv2.imread(str(img))
            if im is None:
                skipped += 1
                img.unlink(missing_ok=True)
                continue
            h, w = im.shape[:2]
            xc, yc = data[0] / w, data[1] / h
            line = f"0 {xc:.6f} {yc:.6f} {args.box:.6f} {args.box:.6f}\n"
        elif kind == "pos":
            xc, yc = data
            line = f"0 {xc:.6f} {yc:.6f} {args.box:.6f} {args.box:.6f}\n"
        # neg -> leeres Label (Hintergrund)
        lab.write_text(line, encoding="utf-8")
        written[split] += 1
        if (written["train"] + written["val"]) % 100 == 0:
            print(f"  … {written['train'] + written['val']} Frames extrahiert")

    # data.yaml
    yaml = (f"path: {out.resolve()}\n"
            f"train: images/train\nval: images/val\n"
            f"nc: 1\nnames: [ball]\n")
    (out / "data.yaml").write_text(yaml, encoding="utf-8")

    print(f"\nFertig: {written['train']} Train / {written['val']} Val "
          f"({skipped} übersprungen) in {out.resolve()}")
    print("\nTraining (Ultralytics), Modell = euer bisheriges Ball-Gewicht:")
    print(f"  yolo detect train model=yolo26.pt data={out}/data.yaml "
          f"imgsz=1280 epochs=60 batch=8 device=xpu")
    print("  (device: xpu = Intel Arc B60 · 0 = CUDA · cpu = CPU; imgsz hoch, weil Ball winzig)")


if __name__ == "__main__":
    main()
