#!/usr/bin/env python3
"""
train_ball.py — Ball-Spezialmodell aus den gelabelten Spielen trainieren (ein Befehl).

Sammelt aus dem Datenordner alle Spiele, zu denen Ball-Labels (…_balllabels.jsonl,
aus dem Web-Labeling) oder Tracking-Daten vorliegen, baut daraus per
export_balldata.py EIN gemeinsames YOLO-Datenset und startet das Fine-Tuning.

    python train_ball.py data --out data/balldata --model yolo26s.pt --epochs 60 --device xpu

Ergebnis: <out>/runs/ball/weights/best.pt. Diesen Pfad im Admin unter
„Qualitätsstufen" als Ball-Modell eintragen (oder BALL_MODEL in .env setzen) —
tracker_core nutzt ihn dann als zweiten Pass nur für den Ball.

Hinweise:
  * Nur Spiele mit mindestens --min-labels menschlichen Ball-Labels bringen echte
    neue Information; die „leichten" Positives aus dem Tracker ergänzen nur.
  * imgsz hoch lassen (1280): der Ball ist winzig, Herunterskalieren frisst ihn.
  * device: xpu = Intel Arc (B60) · 0 = CUDA · cpu = CPU (sehr langsam).
"""

import argparse
import subprocess
import sys
from pathlib import Path

LABEL_SUFFIXES = ("_h1_analysis.jsonl", "_h2_analysis.jsonl", "_analysis.jsonl")


def stems_with_labels(data_dir, min_labels):
    """stem -> Liste der Analyse-JSONLs (h1/h2 oder einzeln) für Spiele mit genug Labels."""
    out = {}
    for lab in Path(data_dir).glob("*_balllabels.jsonl"):
        n = sum(1 for ln in lab.read_text(encoding="utf-8").splitlines() if '"verdict"' in ln)
        if n < min_labels:
            continue
        stem = str(lab)[:-len("_balllabels.jsonl")]
        files = [f for f in (stem + "_h1_analysis.jsonl", stem + "_h2_analysis.jsonl",
                             stem + "_analysis.jsonl") if Path(f).exists()]
        if files:
            out[stem] = (files, n)
    return out


def main():
    ap = argparse.ArgumentParser(description="Ball-Modell aus gelabelten Spielen trainieren")
    ap.add_argument("data", help="Datenordner der Web-App (./data)")
    ap.add_argument("--out", default=None, help="Datenset-Ordner (Standard <data>/balldata)")
    ap.add_argument("--model", default="yolo26s.pt", help="Startgewichte")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="xpu", help="xpu | 0 | cpu")
    ap.add_argument("--min-labels", type=int, default=20, help="mind. so viele Labels je Spiel")
    ap.add_argument("--export-only", action="store_true", help="nur Datenset bauen, nicht trainieren")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    out = Path(args.out or (Path(args.data) / "balldata"))
    games = stems_with_labels(args.data, args.min_labels)
    if not games:
        print(f"Keine Spiele mit >= {args.min_labels} Ball-Labels in {args.data} gefunden. "
              f"Erst im Web unter »Ball-Labeling« Frames bewerten.")
        sys.exit(1)
    print(f"{len(games)} Spiel(e) mit Labels:")
    first = True
    for stem, (files, n) in games.items():
        print(f"  {Path(stem).name}: {n} Labels, {len(files)} Datei(en)")
        cmd = [sys.executable, str(here / "export_balldata.py"), *files, "--out", str(out)]
        if not first:
            cmd.append("--append")
        first = False
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print(f"  [Fehler] Export für {Path(stem).name} fehlgeschlagen.")
    if args.export_only:
        print(f"Datenset liegt in {out}")
        return
    cmd = ["yolo", "detect", "train", f"model={args.model}", f"data={out / 'data.yaml'}",
        f"imgsz={args.imgsz}", f"epochs={args.epochs}", f"batch={args.batch}",
        f"device={args.device}", f"project={out / 'runs'}", "name=ball", "exist_ok=True"]
    print("\nTraining:", " ".join(cmd))
    r = subprocess.run(cmd)
    if r.returncode == 0:
        best = out / "runs" / "ball" / "weights" / "best.pt"
        print(f"\nFertig. Bestes Modell: {best}")
        print("Im Container erreichbar z. B. als /data/balldata/runs/ball/weights/best.pt — "
              "diesen Pfad im Admin (Qualitätsstufen → Ball-Modell) eintragen.")
    else:
        sys.exit(r.returncode)


if __name__ == "__main__":
    main()
