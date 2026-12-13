#!/usr/bin/env python3
"""
events.py — Phase 3: Highlights/Events aus der Tracking-Analyse herausfiltern.

Liest die von tracker_core.py geschriebene <video>_analysis.jsonl (Spieler + Ball
pro Frame) und erzeugt daraus:
  - eine Rangliste von Highlight-Kandidaten (Zeitbereiche zum Ansehen)
  - eine lesbare events.txt und eine highlights.json

Bewusst robust gehalten: der Ball wird in Weitwinkel-Jugendaufnahmen oft nicht
jeden Frame erkannt. Die Bewertung stützt sich darum NICHT allein auf den Ball,
sondern kombiniert — wenn vorhanden — Ballposition/-tempo mit der
Spielerverteilung (viele Spieler in einem Tor-Drittel = wahrscheinlich Aktion).
Fällt der Ball aus, trägt die Spielerdichte die Erkennung.

Läuft ohne GPU, in Sekunden — beliebig oft mit anderen Schwellen wiederholbar,
ohne das Video (GPU) neu zu verarbeiten.

Nutzung:
    python events.py spiel_analysis.jsonl
    python events.py spiel_analysis.jsonl --top 15 --clip-pad 4
"""

import argparse
import json
from pathlib import Path

# ── Gewichte (bei Bedarf hier justieren) ──────────────────────────────────────
W_BALL_GOAL   = 3.0   # Ball nahe einem Tor (am Bildrand)
W_BALL_SPEED  = 2.0   # Ballgeschwindigkeits-Spitze (Schuss/langer Ball)
W_CONGESTION  = 3.0   # Spieler drängen sich in einem Tor-Drittel
SPEED_REF     = 0.50  # Referenz: halbe Bildbreite pro Sekunde = sehr schnell
GOAL_ZONE     = 0.25  # äußere 25 % der Breite gelten als "nahe Tor"
SMOOTH_SEC    = 1.0   # Glättungsfenster der Interessenskurve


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
    if meta is None:
        raise SystemExit("Keine Meta-Zeile gefunden — ist das eine tracker_core-Ausgabe?")
    return meta, frames


def fmt_ts(sec):
    m, s = int(sec // 60), int(sec % 60)
    return f"{m:02d}:{s:02d}"


def compute_interest(meta, frames):
    """Pro Frame einen Interessens-Score + Begleitinfos berechnen."""
    w = float(meta["width"]) or 1920.0
    out = []
    prev_ball, prev_t = None, None
    for fr in frames:
        t = fr["t"]
        ball = fr.get("b")
        players = fr.get("p") or []
        total = len(players)

        # Spieler-Drittel nach Fußpunkt-x
        left = sum(1 for _, px, _ in players if px < 0.33 * w)
        right = sum(1 for _, px, _ in players if px > 0.67 * w)
        end_frac = (max(left, right) / total) if total else 0.0
        congestion = max(0.0, end_frac - 0.40) * W_CONGESTION
        busy_side = "links" if left >= right else "rechts"

        ball_score = 0.0
        side = None
        speed_norm = 0.0
        if ball:
            bxn = ball[0] / w
            near = min(bxn, 1.0 - bxn)                       # 0 am Rand (Tor), 0.5 Mitte
            ball_score += max(0.0, (GOAL_ZONE - near) / GOAL_ZONE) * W_BALL_GOAL
            if prev_ball is not None and prev_t is not None and t > prev_t:
                dist_norm = ((ball[0] - prev_ball[0]) ** 2 + (ball[1] - prev_ball[1]) ** 2) ** 0.5 / w
                speed_norm = dist_norm / (t - prev_t)
                ball_score += min(speed_norm / SPEED_REF, 1.0) * W_BALL_SPEED
            side = "links" if bxn < 0.5 else "rechts"
            prev_ball, prev_t = ball, t

        interest = ball_score + congestion
        out.append({
            "t": t, "interest": interest, "has_ball": ball is not None,
            "side": side, "busy_side": busy_side, "speed": speed_norm,
            "near_goal": bool(ball) and min(ball[0] / w, 1 - ball[0] / w) < GOAL_ZONE,
            "congested": congestion > 0.3,
        })
    return out


def smooth(series, frames_per_win):
    n = len(series)
    half = max(1, frames_per_win // 2)
    sm = [0.0] * n
    for i in range(n):
        a, b = max(0, i - half), min(n, i + half + 1)
        vals = [series[j]["interest"] for j in range(a, b)]
        sm[i] = sum(vals) / len(vals)
    return sm


def classify(feat):
    if feat["has_ball"] and feat["near_goal"]:
        side = feat["side"]
        if feat["speed"] >= SPEED_REF * 0.6:
            return f"Schuss-/Torchance ({'linkes' if side == 'links' else 'rechtes'} Tor)"
        return f"Ballnähe Tor ({side})"
    if feat["congested"]:
        return f"Druckphase ({feat['busy_side']})"
    if feat["has_ball"]:
        return f"Angriff ({feat['side']})"
    return "Szene"


def pick_highlights(series, sm, top, pad):
    """Greedy: stärkste Peaks wählen, die mind. 2*pad auseinanderliegen."""
    order = sorted(range(len(series)), key=lambda i: -sm[i])
    chosen = []
    for i in order:
        if sm[i] <= 0:
            break
        t = series[i]["t"]
        if all(abs(t - series[j]["t"]) > 2 * pad for j in chosen):
            chosen.append(i)
        if len(chosen) >= top:
            break
    # nach Score sortiert zurückgeben (stärkstes zuerst)
    return chosen


def main():
    ap = argparse.ArgumentParser(description="Highlights aus tracker_core-Analyse herausfiltern")
    ap.add_argument("analysis", help="<video>_analysis.jsonl von tracker_core.py")
    ap.add_argument("--top", type=int, default=12, help="Anzahl Highlight-Kandidaten (Standard 12)")
    ap.add_argument("--clip-pad", type=float, default=4.0, help="Sekunden vor/nach dem Peak je Clip")
    args = ap.parse_args()

    meta, frames = load(args.analysis)
    if len(frames) < 2:
        raise SystemExit("Zu wenige Frames in der Analyse.")

    # mittleres dt -> Glättungsfenster in Frames
    dt = (frames[-1]["t"] - frames[0]["t"]) / max(1, len(frames) - 1)
    win = max(1, int(SMOOTH_SEC / dt)) if dt > 0 else 5

    series = compute_interest(meta, frames)
    sm = smooth(series, win)
    chosen = pick_highlights(series, sm, args.top, args.clip_pad)

    base = Path(args.analysis).with_suffix("")
    txt_path = Path(str(base) + "_events.txt")
    json_path = Path(str(base) + "_highlights.json")

    highlights = []
    for rank, i in enumerate(chosen, 1):
        t = series[i]["t"]
        highlights.append({
            "rank": rank,
            "start": round(max(0.0, t - args.clip_pad), 1),
            "peak": round(t, 1),
            "end": round(t + args.clip_pad, 1),
            "score": round(sm[i], 2),
            "type": classify(series[i]),
        })

    header = (f"Fußballanalyse — Highlight-Kandidaten\n"
              f"Video: {meta.get('video')}  |  Frames analysiert: {len(frames)}\n"
              + "=" * 64 + "\n"
              f"{'#':<3} {'START':<7} {'PEAK':<7} {'ENDE':<7} {'SCORE':<7} TYP\n"
              + "-" * 64)
    lines = [header]
    for h in highlights:
        lines.append(f"{h['rank']:<3} {fmt_ts(h['start']):<7} {fmt_ts(h['peak']):<7} "
                     f"{fmt_ts(h['end']):<7} {h['score']:<7.2f} {h['type']}")
    text = "\n".join(lines)

    # Erkennungsrate ehrlich: nur echte Detektionen zählen, nicht die von ball.py
    # interpolierten Frames ("bi") — die helfen der Auswertung, nicht der Statistik
    ball_frames = sum(1 for fr in frames if fr.get("b") and not fr.get("bi"))
    ball_pct = round(100 * ball_frames / len(series))

    txt_path.write_text(text + "\n", encoding="utf-8")
    json_path.write_text(json.dumps(
        {"video": meta.get("video"), "ball_pct": ball_pct, "highlights": highlights},
        indent=2, ensure_ascii=False), encoding="utf-8")

    print(text)
    print(f"\n[Output] {txt_path}")
    print(f"[Output] {json_path}")
    print(f"[Info] Ball in {ball_frames}/{len(series)} Frames erkannt ({ball_pct}%) — "
          f"{'gut, Ball-Signale zählen voll' if ball_pct > 40 else 'niedrig, Erkennung stützt sich v. a. auf Spielerverteilung'}.")


if __name__ == "__main__":
    main()
