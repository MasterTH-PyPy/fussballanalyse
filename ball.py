#!/usr/bin/env python3
"""
ball.py — Ballspur bereinigen (CPU-Nachlauf, keine GPU).

Zwei Dinge, die die Ballerkennung in Weitwinkel-Aufnahmen plagen:
  1. Ausreißer: ein weißer Stutzen, ein Schild, ein zweiter Ball am Rand —
     einzelne Detektionen, die vom Rest der Spur weit wegspringen.
  2. Lücken: der Ball ist klein und wird nicht in jedem Frame gefunden; kurze
     Aussetzer zwischen zwei plausiblen Positionen reißen Pass-/Besitz-Ketten.

Hier:
  * Ausreißerfilter — eine Detektion fliegt raus, wenn sie sowohl vom Vorgänger
    als auch vom Nachfolger nur mit unplausiblem Tempo erreichbar ist, während
    Vorgänger→Nachfolger direkt plausibel bleibt.
  * Interpolation — Lücken bis 'max_gap_sec' zwischen zwei plausiblen
    Detektionen werden linear aufgefüllt. Interpolierte Frames tragen das Flag
    "bi": 1, damit die Erkennungsrate (ball_pct) ehrlich bleibt — nur echte
    Detektionen zählen dort.

Tempo in Bildbreiten/Sekunde (perspektivisch grob, aber auflösungsunabhängig).
"""

import argparse
import json
from pathlib import Path

MAX_SPEED = 1.0       # Bildbreiten/s: schneller fliegt kein Ball durchs Bild
MAX_GAP_SEC = 1.2     # längste Lücke, die interpoliert wird
NEIGHBOR_SEC = 2.0    # so weit darf der Nachbar fürs Ausreißer-Urteil entfernt sein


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
    frames.sort(key=lambda x: x.get("t", 0))
    return meta, frames


def _speed(a, b, w):
    dt = b[0] - a[0]
    if dt <= 0:
        return float("inf")
    return (((a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5 / w) / dt


def remove_outliers(frames, width, max_speed=MAX_SPEED, neighbor_sec=NEIGHBOR_SEC):
    """Ausreißer-Detektionen entfernen; gibt Anzahl entfernter zurück."""
    w = float(width or 1920)
    idx = [i for i, fr in enumerate(frames) if fr.get("b") and not fr.get("bi")]
    removed = 0
    # mehrere Durchläufe, weil nach dem Entfernen neue Nachbarn entstehen
    for _ in range(3):
        drop = set()
        det = [(frames[i]["t"], frames[i]["b"][0], frames[i]["b"][1], i) for i in idx]
        for k in range(len(det)):
            cur = det[k]
            prev = det[k - 1] if k > 0 else None
            nxt = det[k + 1] if k + 1 < len(det) else None
            if prev is not None and cur[0] - prev[0] > neighbor_sec:
                prev = None
            if nxt is not None and nxt[0] - cur[0] > neighbor_sec:
                nxt = None
            if prev is None and nxt is None:
                continue
            bad_prev = prev is not None and _speed(prev, cur, w) > max_speed
            bad_next = nxt is not None and _speed(cur, nxt, w) > max_speed
            if prev is not None and nxt is not None:
                if bad_prev and bad_next and _speed(prev, nxt, w) <= max_speed:
                    drop.add(cur[3])
            elif (prev is None and bad_next) or (nxt is None and bad_prev):
                # Randfall: einzelne Detektion am Anfang/Ende einer Kette mit Sprung
                drop.add(cur[3])
        if not drop:
            break
        for i in drop:
            frames[i]["b"] = None
        removed += len(drop)
        idx = [i for i in idx if i not in drop]
    return removed


def interpolate(frames, width, max_gap_sec=MAX_GAP_SEC, max_speed=MAX_SPEED):
    """Lücken zwischen zwei echten Detektionen linear füllen; gibt Anzahl gefüllter Frames zurück."""
    w = float(width or 1920)
    # alte Interpolationen verwerfen (idempotent bei erneutem Lauf)
    for fr in frames:
        if fr.get("bi"):
            fr["b"] = None
            fr.pop("bi", None)
    det = [i for i, fr in enumerate(frames) if fr.get("b")]
    filled = 0
    for a, b in zip(det, det[1:]):
        if b - a <= 1:
            continue
        fa, fb = frames[a], frames[b]
        dt = fb["t"] - fa["t"]
        if dt <= 0 or dt > max_gap_sec:
            continue
        if _speed((fa["t"], fa["b"][0], fa["b"][1]), (fb["t"], fb["b"][0], fb["b"][1]), w) > max_speed:
            continue
        for i in range(a + 1, b):
            fr = frames[i]
            u = (fr["t"] - fa["t"]) / dt
            fr["b"] = [int(round(fa["b"][0] + (fb["b"][0] - fa["b"][0]) * u)),
                       int(round(fa["b"][1] + (fb["b"][1] - fa["b"][1]) * u))]
            fr["bi"] = 1
            filled += 1
    return filled


def real_ball_pct(frames):
    n = len(frames)
    if not n:
        return 0
    return round(100 * sum(1 for fr in frames if fr.get("b") and not fr.get("bi")) / n)


def select_on_pitch(frames, calibration, motion):
    """Nur bei mehreren Kandidaten und gültigem Kameraausgleich neu wählen."""
    from actions import projector, project_xy
    import math
    project = projector(calibration, motion)
    if project is None:
        return 0
    length, width = map(float, calibration["pitch"])
    previous = None
    changed = 0
    for fr in frames:
        if not fr.get("b") or fr.get("bi"):
            continue
        matrix = project(fr["f"])
        if matrix is None:
            previous = None
            continue
        t = fr["t"]
        best = None
        for x, y, confidence in fr.get("ball_candidates", []):
            X, Y = project_xy(matrix, x, y)
            if not (-3 <= X <= length+3 and -3 <= Y <= width+3):
                continue
            score = confidence
            if previous and 0 < t-previous[0] <= 0.25:
                distance = math.hypot(X-previous[1], Y-previous[2])
                score += 0.35*max(0, 1-distance/(1+42*(t-previous[0])))
            if best is None or score > best[0]:
                best = (score, [x, y])
        # Keine Alternative im Feld: ursprünglichen Messwert behalten.
        if best and best[1] != fr["b"]:
            fr["b"] = best[1]
            changed += 1
        X, Y = project_xy(matrix, *fr["b"][:2])
        if -3 <= X <= length+3 and -3 <= Y <= width+3:
            previous = (t, X, Y)
    return changed


def run(path, out_path=None, max_speed=MAX_SPEED, max_gap_sec=MAX_GAP_SEC, context=None):
    meta, frames = load(path)
    changed = 0
    if context and any(fr.get("ball_candidates") for fr in frames):
        motion = json.loads(Path(context["motion_path"]).read_text(encoding="utf-8"))
        changed = select_on_pitch(frames, context["calibration"], motion)
    width = (meta or {}).get("width") or 1920
    before = sum(1 for fr in frames if fr.get("b") and not fr.get("bi"))
    removed = remove_outliers(frames, width, max_speed)
    filled = interpolate(frames, width, max_gap_sec, max_speed)
    res = {"candidate_changes": changed, "frames": len(frames), "detected_before": before,
           "detected": before - removed, "outliers_removed": removed, "interpolated": filled,
           "ball_pct_real": real_ball_pct(frames),
           "ball_pct_with_interp": round(100 * sum(1 for fr in frames if fr.get("b")) / len(frames))
           if frames else 0}
    with open(out_path or path, "w", encoding="utf-8") as f:
        if meta is not None:
            f.write(json.dumps(meta) + "\n")
        for fr in frames:
            f.write(json.dumps(fr) + "\n")
    return res


def main():
    ap = argparse.ArgumentParser(description="Ballspur bereinigen (Ausreißer + Interpolation)")
    ap.add_argument("analysis")
    ap.add_argument("--out")
    ap.add_argument("--max-speed", type=float, default=MAX_SPEED)
    ap.add_argument("--max-gap", type=float, default=MAX_GAP_SEC)
    args = ap.parse_args()
    r = run(args.analysis, args.out, args.max_speed, args.max_gap)
    print(f"[ball] {r['detected_before']} Detektionen, {r['outliers_removed']} Ausreißer entfernt, "
          f"{r['interpolated']} Frames interpoliert -> Ball echt {r['ball_pct_real']} %, "
          f"mit Interpolation {r['ball_pct_with_interp']} %")


if __name__ == "__main__":
    main()
