#!/usr/bin/env python3
"""
measure.py — Detektions-Qualität einer Analyse auswerten (reiner CPU-Nachlauf).

Liest eine oder mehrere <video>_analysis.jsonl (von tracker_core.py) und meldet,
wie gut Ball und Spieler gefunden wurden – als Entscheidungsgrundlage dafür, ob
sich ein YOLO-Fine-Tuning bzw. ein Ball-Labeling-Loop lohnt.

  python measure.py data/<stem>_analysis.jsonl [weitere ...] [--ref farben.json]
                    [--expect 22] [--miss-frames auslassungen.txt]

Ausgabe je Datei:
  * Ball-Erkennungsrate (Anteil Frames mit Ball) + längste Ball-Lücke
  * Spieler je Frame: Median / 10. Perzentil / Max, Anteil "dünner" Frames
    (deutlich unter erwarteter Spielerzahl -> Hinweis auf Fernfeld-Verluste)
  * mit --ref zusätzlich die Team-Aufteilung inkl. 'unklar'-Quote (via teams.py)

--miss-frames schreibt die Frame-Nummern ohne Ball in eine Datei – das ist genau
die Kandidatenliste für einen Ball-Labeling-/Captcha-Loop (Active Learning).
"""

import argparse
import json
import statistics
from pathlib import Path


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


def pct(x, q):
    """q-Perzentil (0..100) einer Zahlenliste, ohne numpy."""
    if not x:
        return 0
    s = sorted(x)
    i = min(len(s) - 1, max(0, int(round((q / 100.0) * (len(s) - 1)))))
    return s[i]


def longest_gap(frames):
    """Längste zusammenhängende Strecke ohne Ball (in Frames)."""
    best = cur = 0
    for fr in frames:
        if fr.get("b") and not fr.get("bi"):
            cur = 0
        else:
            cur += 1
            best = max(best, cur)
    return best


def report(path, meta, frames, expect, miss_out=None):
    n = len(frames)
    if not n:
        print(f"\n[{Path(path).name}] keine Frames.")
        return
    fps = (meta or {}).get("fps") or 0
    with_ball = sum(1 for fr in frames if fr.get("b") and not fr.get("bi"))   # nur echte Detektionen
    counts = [len(fr.get("p") or []) for fr in frames]
    gap = longest_gap(frames)
    thin = sum(1 for c in counts if c < expect * 0.6)   # <60 % der erwarteten Spieler

    print(f"\n[{Path(path).name}]  {n} Frames"
          + (f" @ {fps:.1f} fps (~{n / fps / 60:.1f} min)" if fps else ""))
    print(f"  Ball erkannt:      {with_ball}/{n} = {100 * with_ball / n:.1f} %"
          + (f"  | längste Lücke: {gap} Frames"
             + (f" (~{gap / fps:.1f} s)" if fps else "") if gap else ""))
    print(f"  Spieler/Frame:     Median {statistics.median(counts):.0f}"
          f" | 10%-Perzentil {pct(counts, 10)} | Max {max(counts)}"
          f"  (erwartet ~{expect})")
    print(f"  'dünne' Frames:    {thin}/{n} = {100 * thin / n:.1f} %"
          f"  (< {expect * 0.6:.0f} Spieler – mögliche Fernfeld-Verluste)")

    if miss_out:
        miss = [str(fr["f"]) for fr in frames if not fr.get("b")]
        Path(miss_out).write_text("\n".join(miss), encoding="utf-8")
        print(f"  Ball-Auslassungen -> {miss_out}  ({len(miss)} Frames, Kandidaten fürs Labeling)")


def team_report(path, frames, ref):
    try:
        import teams
    except Exception as e:
        print(f"  (Team-Auswertung übersprungen: {e})")
        return
    res = teams.build(frames, ref)
    c = res["counts"]
    tot = sum(c.values()) or 1
    unk = c.get("unknown", 0)
    parts = " · ".join(f"{k} {v}" for k, v in sorted(c.items()) if k != "unknown")
    print(f"  Team-Zuordnung ({res['mode']}): {parts}"
          f"  | unklar {unk}/{tot} = {100 * unk / tot:.1f} %"
          f"  ({len(res['track_colors'])} brauchbare Tracks)")


def main():
    ap = argparse.ArgumentParser(description="Detektions-Qualität einer Analyse messen")
    ap.add_argument("analysis", nargs="+", help="eine oder mehrere *_analysis.jsonl")
    ap.add_argument("--ref", help="Farben-JSON {home,away,ref} für Team-Auswertung")
    ap.add_argument("--expect", type=int, default=22,
                    help="erwartete Spielerzahl im Bild (Standard 22 = 11 gg 11)")
    ap.add_argument("--miss-frames", help="Datei für Frame-Nummern ohne Ball")
    args = ap.parse_args()

    ref = {}
    if args.ref and Path(args.ref).exists():
        try:
            ref = json.loads(Path(args.ref).read_text(encoding="utf-8"))
        except Exception:
            ref = {}

    for p in args.analysis:
        meta, frames = load(p)
        report(p, meta, frames, args.expect,
               args.miss_frames if len(args.analysis) == 1 else None)
        if ref.get("home") and ref.get("away"):
            team_report(p, frames, ref)


if __name__ == "__main__":
    main()
