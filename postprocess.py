#!/usr/bin/env python3
"""
postprocess.py — Nachlauf direkt nach dem Tracking (CPU, Sekunden):

  <stem>_analysis_raw.jsonl  (Original vom Tracker, bleibt unangetastet)
        │  stitch.py  : Track-Fragmente zusammenführen
        │  ball.py    : Ball-Ausreißer entfernen, kurze Lücken interpolieren
        ▼
  <stem>_analysis.jsonl       (das, was events/actions/teams/metrics lesen)

Beim ersten Lauf wird die Tracker-Ausgabe nach *_raw.jsonl verschoben; jeder
weitere Lauf (z. B. „Neu auswerten" mit anderen Schwellen) setzt wieder auf
dem Rohstand auf — die Bereinigung ist damit beliebig wiederholbar und
verlustfrei.

    python postprocess.py spiel_analysis.jsonl [--gap-sec 2.5] [--no-stitch] [--no-ball]
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import ball as ball_mod
import stitch as stitch_mod


def raw_path(analysis):
    a = Path(analysis)
    return a.with_name(a.stem + "_raw" + a.suffix)


def run(analysis, gap_sec=stitch_mod.GAP_SEC, max_speed=stitch_mod.MAX_SPEED,
        color_max=stitch_mod.COLOR_MAX, ball_speed=ball_mod.MAX_SPEED,
        ball_gap=ball_mod.MAX_GAP_SEC, do_stitch=True, do_ball=True, id_offset=0, context=None):
    analysis = Path(analysis)
    raw = raw_path(analysis)
    if not raw.exists():
        if not analysis.exists():
            raise FileNotFoundError(str(analysis))
        shutil.move(str(analysis), str(raw))
    res = {"raw": raw.name}
    if do_stitch:
        st, _, _ = stitch_mod.run(str(raw), str(analysis), gap_sec, stitch_mod.BASE_DIST,
                                  max_speed, color_max, id_offset=id_offset)
        res["stitch"] = {k: v for k, v in st.items() if k != "mapping"}
    else:
        shutil.copyfile(str(raw), str(analysis))
    if do_ball:
        res["ball"] = ball_mod.run(str(analysis), None, ball_speed, ball_gap, context=context)
    out = Path(str(analysis.with_suffix("")) + "_post.json")
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser(description="Tracking-Nachlauf: Stitching + Ballbereinigung")
    ap.add_argument("analysis", help="<video>_analysis.jsonl")
    ap.add_argument("--gap-sec", type=float, default=stitch_mod.GAP_SEC)
    ap.add_argument("--max-speed", type=float, default=stitch_mod.MAX_SPEED)
    ap.add_argument("--color-max", type=float, default=stitch_mod.COLOR_MAX)
    ap.add_argument("--ball-speed", type=float, default=ball_mod.MAX_SPEED)
    ap.add_argument("--ball-gap", type=float, default=ball_mod.MAX_GAP_SEC)
    ap.add_argument("--id-offset", type=int, default=0,
                    help="Track-IDs verschieben (HZ2: 100000), damit sie ueber Halbzeiten eindeutig sind")
    ap.add_argument("--no-stitch", action="store_true")
    ap.add_argument("--no-ball", action="store_true")
    ap.add_argument("--context", action="store_true", help="Feldkalibrierung und Kameradatei per stdin")
    args = ap.parse_args()
    r = run(args.analysis, args.gap_sec, args.max_speed, args.color_max,
            args.ball_speed, args.ball_gap, not args.no_stitch, not args.no_ball, args.id_offset,
            json.load(sys.stdin) if args.context else None)
    if "stitch" in r:
        s = r["stitch"]
        print(f"[stitch] Tracks {s['before']['tracks']} -> {s['after']['tracks']} "
              f"({s['merges']} Verbindungen), >=30s: {s['before']['over_30s']} -> {s['after']['over_30s']}")
    if "ball" in r:
        b = r["ball"]
        print(f"[ball] {b['candidate_changes']} Kandidaten gewechselt, {b['outliers_removed']} Ausreißer raus, {b['interpolated']} interpoliert, "
              f"Ball echt {b['ball_pct_real']} % / mit Interpolation {b['ball_pct_with_interp']} %")


if __name__ == "__main__":
    main()
