#!/usr/bin/env python3
"""
actions.py — Stufe 1+2: Pässe und Schüsse aus der Tracking-Analyse ableiten.

Baut auf derselben <video>_analysis.jsonl wie events.py auf (Ball- und
Spielerpositionen pro Frame, Zeit in absoluten Videosekunden) und erzeugt
daraus diskrete Aktionen:

  Stufe 1 — Balltrajektorie: Ballweg über die Frames (Richtung, Tempo).
  Stufe 2 — Ballbesitz: nächster Spieler am Ball je Frame -> Besitzsegmente.
            * Pass   = Ballbesitz wechselt von Spieler A zu Spieler B
                       (kurzer/mittlerer/langer Pass nach Distanz)
            * Schuss = Ball verlässt einen Spieler schnell Richtung Tor und
                       erreicht die Tor-Zone (Torschuss, wenn bis zur Torlinie)

Bewusst als CPU-Nachlauf gehalten: läuft in Sekunden, beliebig oft mit anderen
Schwellen wiederholbar, ohne das Video (GPU) neu zu verarbeiten.

GRENZEN (ehrlich): Die Erkennung hängt an der Ballerkennung. In Weitwinkel-
Jugendaufnahmen fällt der Ball oft aus — dann fehlen Pässe/Schüsse oder sind
ungenau. Ohne Teamzuordnung wird nicht geprüft, ob Passgeber/-nehmer im selben
Team sind; Gegner-Ballgewinne sehen wie Pässe aus. Schüsse sind eine Heuristik
(Tempo + Richtung + Torzone), kein echtes Aktionsmodell. Als grobe,
nachjustierbare Orientierung brauchbar, nicht als exakte Statistik.

Nutzung:
    python actions.py spiel_analysis.jsonl
    python actions.py spiel_analysis.jsonl --poss-radius 0.06 --shot-speed 0.6
"""

import argparse
import json
from pathlib import Path

# ── Schwellen (normiert auf Bildbreite, Zeiten in Sekunden) ───────────────────
POSS_RADIUS   = 0.055   # Spieler gilt als ballführend, wenn so nah am Ball
HOLD_MIN_SEC  = 0.24    # Mindestdauer eines Besitzsegments (entprellt Flackern)
PASS_MAX_SEC  = 5.0     # max. Zeit zwischen Ballverlust und -gewinn für einen Pass
PASS_MIN_LEN  = 0.05    # Mindest-Balllaufweg für einen Pass
PASS_SHORT    = 0.16    # < kurzer Pass
PASS_LONG     = 0.38    # >= langer Pass / Flanke
SHOT_SPEED    = 0.60    # Balltempo (Bildbreiten/s), ab dem ein schneller Ball zählt
GOAL_ZONE     = 0.12    # äußere 12 % der Breite = Tornähe
GOAL_LINE     = 0.05    # äußere 5 % = an der Torlinie (Torschuss/Chance)
GOAL_Y        = (0.15, 0.85)   # vertikales Band, in dem das Tor ungefähr liegt
SHOT_COOLDOWN = 1.5     # Mindestabstand zwischen zwei Schuss-Markern
SHOT_MAX_GAP  = 2.5     # Schuss muss kurz nach einem Ballkontakt passieren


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
    frames.sort(key=lambda x: x["t"])
    return meta, frames


def fmt_ts(sec):
    m, s = int(sec // 60), int(sec % 60)
    return f"{m:02d}:{s:02d}"


def _nearest_player(ball, players, w):
    """ID und Distanz (normiert) des nächsten Spielers zum Ball; (None, inf) wenn keiner."""
    bx, by = ball
    best_id, best_d = None, float("inf")
    for pid, px, py in players:
        d = (((bx - px) ** 2 + (by - py) ** 2) ** 0.5) / w
        if d < best_d:
            best_id, best_d = pid, d
    return best_id, best_d


def possession_segments(frames, w):
    """Besitz je Ballframe -> zusammenhängende Segmente eines Spielers."""
    raw = []
    for fr in frames:
        ball = fr.get("b")
        if not ball:
            continue
        pid, d = _nearest_player(ball, fr.get("p") or [], w)
        owner = pid if (pid is not None and d <= POSS_RADIUS) else None
        raw.append((fr["t"], owner, ball[0] / w, ball[1]))
    segs = []
    for t, owner, bxn, by in raw:
        if segs and segs[-1]["owner"] == owner:
            s = segs[-1]
            s["t1"], s["x1"], s["y1"], s["n"] = t, bxn, by, s["n"] + 1
        else:
            segs.append({"owner": owner, "t0": t, "t1": t,
                         "x0": bxn, "y0": by, "x1": bxn, "y1": by, "n": 1})
    return segs


def detect_passes(segs):
    """Pässe aus aufeinanderfolgenden Besitzsegmenten verschiedener Spieler."""
    owned = [s for s in segs if s["owner"] is not None
             and (s["t1"] - s["t0"] >= HOLD_MIN_SEC or s["n"] >= 2)]
    out = []
    for a, b in zip(owned, owned[1:]):
        if a["owner"] == b["owner"]:
            continue
        gap = b["t0"] - a["t1"]
        if gap < 0 or gap > PASS_MAX_SEC:
            continue
        length = ((a["x1"] - b["x0"]) ** 2) ** 0.5  # x-Weg genügt als grobe Länge
        if length < PASS_MIN_LEN:
            continue
        kind = ("kurzer Pass" if length < PASS_SHORT
                else "langer Pass" if length >= PASS_LONG else "Pass")
        out.append({"t": round((a["t1"] + b["t0"]) / 2, 2), "type": kind,
                    "from": a["owner"], "to": b["owner"]})
    return out


def detect_shots(frames, w, h):
    """Schüsse: Ball schnell Richtung Tor, im Tor-Höhenband, kurz nach Kontakt."""
    pts = [(fr["t"], fr["b"][0] / w, fr["b"][1] / h) for fr in frames if fr.get("b")]
    # Zeitpunkte, zu denen der Ball an einem Spieler war (für "kurz nach Kontakt")
    contact_t = [fr["t"] for fr in frames if fr.get("b")
                 and _nearest_player(fr["b"], fr.get("p") or [], w)[1] <= POSS_RADIUS]
    out, last_t = [], -1e9
    for (t0, x0, y0), (t1, x1, y1) in zip(pts, pts[1:]):
        dt = t1 - t0
        if dt <= 0:
            continue
        if abs(x1 - x0) / dt < SHOT_SPEED:
            continue
        if not (GOAL_Y[0] <= y1 <= GOAL_Y[1]):          # nur im Tor-Höhenband
            continue
        toward_left = x1 < x0 and x1 <= GOAL_ZONE
        toward_right = x1 > x0 and x1 >= 1 - GOAL_ZONE
        if not (toward_left or toward_right):
            continue
        if t1 - last_t < SHOT_COOLDOWN:
            continue
        if contact_t and not any(0 <= t1 - c <= SHOT_MAX_GAP for c in contact_t):
            continue
        side = "links" if toward_left else "rechts"
        goal = "linke Tor" if toward_left else "rechte Tor"   # nach "aufs" gebeugt
        at_line = x1 <= GOAL_LINE or x1 >= 1 - GOAL_LINE
        typ = (f"Torschuss/Chance aufs {goal}" if at_line else f"Schuss aufs {goal}")
        out.append({"t": round(t1, 2), "type": typ, "side": side})
        last_t = t1
    return out


def detect(meta, frames):
    w = float(meta.get("width") or 1920.0)
    h = float(meta.get("height") or 1080.0)
    segs = possession_segments(frames, w)
    passes = detect_passes(segs)
    shots = detect_shots(frames, w, h)
    ball_frames = sum(1 for fr in frames if fr.get("b"))
    owned = sum(s["n"] for s in segs if s["owner"] is not None)
    actions = sorted(passes + shots, key=lambda a: a["t"])
    counts = {
        "Pässe gesamt": len(passes),
        "davon kurz": sum(1 for a in passes if a["type"] == "kurzer Pass"),
        "davon lang": sum(1 for a in passes if a["type"] == "langer Pass"),
        "Schüsse": sum(1 for s in shots if s["type"].startswith("Schuss")),
        "Torschüsse/Chancen": sum(1 for s in shots if s["type"].startswith("Torschuss")),
    }
    return {
        "actions": actions, "counts": counts,
        "ball_pct": round(100 * ball_frames / len(frames)) if frames else 0,
        "owned_pct": round(100 * owned / ball_frames) if ball_frames else 0,
    }


def main():
    ap = argparse.ArgumentParser(description="Pässe/Schüsse aus tracker_core-Analyse ableiten")
    ap.add_argument("analysis", help="<video>_analysis.jsonl von tracker_core.py")
    ap.add_argument("--poss-radius", type=float, help="Ballbesitz-Radius (Bildbreiten-Anteil)")
    ap.add_argument("--shot-speed", type=float, help="Mindest-Balltempo für Schuss (Bildbreiten/s)")
    args = ap.parse_args()

    global POSS_RADIUS, SHOT_SPEED
    if args.poss_radius:
        POSS_RADIUS = args.poss_radius
    if args.shot_speed:
        SHOT_SPEED = args.shot_speed

    meta, frames = load(args.analysis)
    if len(frames) < 3:
        raise SystemExit("Zu wenige Frames in der Analyse.")
    res = detect(meta, frames)

    base = Path(args.analysis).with_suffix("")
    json_path = Path(str(base) + "_actions.json")
    json_path.write_text(json.dumps(
        {"video": meta.get("video"), **res}, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["Fußballanalyse — Aktionen (Pässe/Schüsse)",
             f"Video: {meta.get('video')}  |  Ball erkannt: {res['ball_pct']}%  |  "
             f"davon am Spieler: {res['owned_pct']}%", "=" * 60]
    for k, v in res["counts"].items():
        lines.append(f"  {k:<22} {v}")
    lines.append("-" * 60)
    lines.append(f"{'ZEIT':<8} TYP")
    for a in res["actions"]:
        extra = (f"  (#{a['from']}->#{a['to']})" if "from" in a else "")
        lines.append(f"{fmt_ts(a['t']):<8} {a['type']}{extra}")
    text = "\n".join(lines)
    Path(str(base) + "_actions.txt").write_text(text + "\n", encoding="utf-8")

    print(text)
    print(f"\n[Output] {json_path}")


if __name__ == "__main__":
    main()
