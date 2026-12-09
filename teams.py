#!/usr/bin/env python3
"""
teams.py — Team-Zuordnung der verfolgten Spieler über die Trikotfarbe.

Liest die von tracker_core.py geschriebene <video>_analysis.jsonl (enthält im
Feld "c" die Oberkörperfarbe je Spieler/Frame) und ordnet jede Track-ID einem
Team zu:

  * Mit Referenzfarben (vom Trainer gepickt, --ref): jede Track-ID kommt zum
    farblich nächsten Ziel (Heim / Gast / Schiri).
  * Ohne Referenz: 2-Means über die Trikotfarben als VORSCHLAG (Heim/Gast), den
    der Trainer bestätigen oder überschreiben kann.

Reiner CPU-Nachlauf: nutzt die vorhandene Analyse, keine GPU. Schreibt
<base>_teams.json: Modus, Teamfarben, je Track die Zuordnung und die
Median-Trikotfarbe.
"""

import argparse
import json
import statistics
from pathlib import Path

MIN_OBS = 3            # mind. so viele Farb-Beobachtungen, sonst Track ignorieren


def load(path):
    meta, frames = None, []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("type") == "meta":
                meta = d
            else:
                frames.append(d)
    return meta, frames


def track_colors(frames):
    """Track-ID -> Median-Trikotfarbe [r,g,b] (robust gegen Ausreißer-Frames)."""
    acc = {}
    for fr in frames:
        for c in fr.get("c") or []:
            if len(c) >= 4:
                acc.setdefault(c[0], []).append(c[1:4])
    med = {}
    for tid, cols in acc.items():
        if len(cols) < MIN_OBS:
            continue
        med[tid] = [int(statistics.median(c[i] for c in cols)) for i in range(3)]
    return med


def dist(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5


def classify_ref(med, ref):
    targets = [(k, ref[k]) for k in ("home", "away", "ref") if ref.get(k)]
    labels = {}
    for tid, c in med.items():
        labels[tid] = min(targets, key=lambda t: dist(c, t[1]))[0]
    return labels


def kmeans2(points, iters=15):
    if len(points) < 2:
        return None
    # Startzentren: die beiden am weitesten auseinanderliegenden Farben (grob)
    c0 = max(points, key=lambda p: p[0] + p[2])     # eher rot/blau
    c1 = min(points, key=lambda p: p[0] + p[2])
    for _ in range(iters):
        g0, g1 = [], []
        for p in points:
            (g0 if dist(p, c0) <= dist(p, c1) else g1).append(p)
        if g0:
            c0 = [sum(p[i] for p in g0) / len(g0) for i in range(3)]
        if g1:
            c1 = [sum(p[i] for p in g1) / len(g1) for i in range(3)]
    return [int(x) for x in c0], [int(x) for x in c1]


def suggest(med):
    km = kmeans2(list(med.values()))
    if not km:
        return None
    c0, c1 = km
    labels = {tid: ("home" if dist(c, c0) <= dist(c, c1) else "away")
              for tid, c in med.items()}
    return {"home": c0, "away": c1, "labels": labels}


def build(frames, ref):
    med = track_colors(frames)
    if ref.get("home") and ref.get("away"):
        labels = classify_ref(med, ref)
        tc = {k: ref[k] for k in ("home", "away", "ref") if ref.get(k)}
        mode = "manuell"
    else:
        s = suggest(med)
        if s:
            labels, tc, mode = s["labels"], {"home": s["home"], "away": s["away"]}, "vorschlag"
        else:
            labels, tc, mode = {}, {}, "leer"
    counts = {}
    for v in labels.values():
        counts[v] = counts.get(v, 0) + 1
    return {
        "mode": mode, "team_colors": tc, "counts": counts,
        "tracks": {str(k): v for k, v in labels.items()},
        "track_colors": {str(k): v for k, v in med.items()},
    }


def main():
    ap = argparse.ArgumentParser(description="Team-Zuordnung über Trikotfarbe")
    ap.add_argument("analysis", help="<video>_analysis.jsonl von tracker_core.py")
    ap.add_argument("--ref", help="JSON mit Referenzfarben {home,away,ref} (RGB)")
    args = ap.parse_args()
    _, frames = load(args.analysis)
    ref = {}
    if args.ref and Path(args.ref).exists():
        try:
            ref = json.loads(Path(args.ref).read_text(encoding="utf-8"))
        except Exception:
            ref = {}
    res = build(frames, ref)
    out = Path(str(Path(args.analysis).with_suffix("")) + "_teams.json")
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[teams] {res['mode']}: {res['counts']}  ({len(res['track_colors'])} Tracks)")
    print(f"[Output] {out}")


if __name__ == "__main__":
    main()
