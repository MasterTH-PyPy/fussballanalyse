#!/usr/bin/env python3
"""
actions.py — Stufe 1+2: Pässe und Schüsse aus der Tracking-Analyse ableiten.

Baut auf derselben <video>_analysis.jsonl wie events.py auf (Ball- und
Spielerpositionen pro Frame, Zeit in absoluten Videosekunden) und erzeugt
daraus diskrete Aktionen:

  Mit Spielkontext werden die Fußpunkte und der Ball über den Kameraausgleich
  ins kalibrierte Feld projiziert. Ohne Kalibrierung gelten Bildschwellen.
  Interpolierte Punkte gelten nicht als eigenständige Beobachtungen.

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
import math
import sys
from bisect import bisect_left
from collections import namedtuple
import json
from pathlib import Path

# ── Schwellen (normiert auf Bildbreite, Zeiten in Sekunden) ───────────────────
POSS_RADIUS   = 0.035   # Spieler gilt als ballführend, wenn so nah am Ball
HOLD_MIN_SEC  = 0.24    # Mindestdauer eines Besitzsegments (entprellt Flackern)
PASS_MAX_SEC  = 2.8     # max. Zeit zwischen Ballverlust und -gewinn für einen Pass
PASS_MIN_LEN  = 0.05    # Mindest-Balllaufweg für einen Pass
PASS_SHORT    = 0.16    # < kurzer Pass
PASS_LONG     = 0.38    # >= langer Pass / Flanke
SHOT_SPEED    = 0.60    # Balltempo (Bildbreiten/s), ab dem ein schneller Ball zählt
GOAL_ZONE     = 0.12    # äußere 12 % der Breite = Tornähe
GOAL_LINE     = 0.05    # äußere 5 % = an der Torlinie (Torschuss/Chance)
SHOT_COOLDOWN = 1.5     # Mindestabstand zwischen zwei Schuss-Markern
SHOT_MAX_GAP  = 1.4     # Schuss muss kurz nach einem Ballkontakt passieren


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


def projector(cal, motion):
    """Bild -> stabilisiertes Feld in Metern, oder None für die Bildheuristik."""
    if not (cal.get("H_img2pitch") and cal.get("pitch") and cal.get("ref_t") is not None
            and motion.get("frames")):
        return None
    import calib
    import numpy as np
    keys = sorted(map(int, motion["frames"]))
    quality = motion.get("quality") or {}

    def matrix(f):
        i = bisect_left(keys, f)
        key = min(keys[max(0, i-1):i+1], key=lambda k: abs(k-f))
        if quality.get(str(key), quality.get(key, 1)) <= 0:
            return None
        return np.asarray(motion["frames"][str(key)], float).reshape(3, 3)

    ref = matrix(round(cal["ref_t"] * (motion.get("fps") or 25)))
    if ref is None:
        return None
    try:
        anchor = calib.anchor_img2pitch(cal["H_img2pitch"], ref)
    except (ValueError, np.linalg.LinAlgError):
        return None

    def at(f):
        mat = matrix(f)
        return None if mat is None else (anchor @ mat).ravel().tolist()

    return at


def project_xy(matrix, x, y):
    if matrix is None:
        return x, y
    d = matrix[6]*x + matrix[7]*y + matrix[8]
    if abs(d) < 1e-9:
        return math.inf, math.inf
    return ((matrix[0]*x + matrix[1]*y + matrix[2])/d,
            (matrix[3]*x + matrix[4]*y + matrix[5])/d)


# Für Feldkoordinaten in Metern, im Bild in Pixeln.
Sample = namedtuple("Sample", "t x y owner part")


def _observations(frames, width, height, teams, project, pause):
    radius = 2.2 if project else POSS_RADIUS * width
    part = outside = 0
    for fr in frames:
        t = fr["t"]
        if not fr.get("b") or fr.get("bi") or (pause and pause[0] <= t < pause[1]):
            continue
        matrix = project(fr["f"]) if project else None
        if project and matrix is None:
            part += 1
            continue
        x, y = project_xy(matrix, *fr["b"][:2])
        margin = 1 if project else 0
        if not (-margin <= x <= width+margin and -margin <= y <= height+margin):
            # Maximal drei einzelne Außenmessungen bis zur Rückkehr zulassen.
            outside += 1
            if outside == 4:
                part += 1
            continue
        outside = 0
        owner, nearest = None, radius
        for pid, px, py in fr.get("p") or []:
            if pid < 0 or teams.get(str(pid)) == "ref":
                continue
            px, py = project_xy(matrix, px, py)
            if project and not (-0.5 <= px <= width+0.5 and -0.5 <= py <= height+0.5):
                continue
            distance = math.hypot(px-x, py-y)
            if distance <= nearest:
                owner, nearest = pid, distance
        yield Sample(t, x, y, owner, part)


def _samples(frames, width, height, teams, project, pause):
    """Kurze Ausreißer nur bei belegter Rückkehr zur vorherigen Spur verwerfen."""
    obs = list(_observations(frames, width, height, teams, project, pause))
    limit = 42 if project else 2.4 * width

    def connected(a, b):
        dt = b.t-a.t
        return (a.part == b.part and 0 < dt <= 0.30 + 1e-9
                and not (pause and a.t < pause[0] and b.t >= pause[1])
                and math.hypot(b.x-a.x, b.y-a.y) <= limit*dt)

    i = part = 0
    prev = None
    while i < len(obs):
        p = obs[i]
        if prev is not None and not connected(prev, p):
            # Maximal drei Fehldetektionen. Ein einzelner Rücksprung reicht
            # nicht: Auch der folgende Messpunkt muss die Rückkehr bestätigen.
            for j in range(i+1, min(i+4, len(obs)-1)):
                q = obs[j]
                if q.t-prev.t > 0.20 + 1e-9 or q.t <= prev.t:
                    break
                if (connected(prev, q) and connected(q, obs[j+1])
                        and math.hypot(q.x-prev.x, q.y-prev.y) <= limit*0.67*(q.t-prev.t)):
                    i, p = j, q
                    break
            if not connected(prev, p):
                part += 1
        yield p._replace(part=part)
        prev = p
        i += 1


def _segments(points):
    segs = []
    for i, p in enumerate(points):
        if i and p.part == points[i-1].part and p.owner == points[i-1].owner:
            segs[-1].update(t1=p.t, end=i, n=i-segs[-1]["start"]+1)
        else:
            segs.append(dict(owner=p.owner, t0=p.t, t1=p.t, start=i, end=i, n=1))
    return segs


def possession_segments(frames, w):
    """Ballkontakte für die Spielerszenen im Webinterface."""
    return _segments(list(_samples(frames, w, math.inf, {}, None, None)))


def _pass(path, width, pitch):
    a, b = path[0], path[-1]
    dt = b.t-a.t
    if len(path) < 3 or not 0.12 <= dt <= PASS_MAX_SEC:
        return None
    length = math.hypot(b.x-a.x, b.y-a.y)
    minimum = 2.5 if pitch else PASS_MIN_LEN*width
    if length < minimum or length/dt < (1.8 if pitch else 0.065*width):
        return None
    travel = sum(math.hypot(q.x-p.x, q.y-p.y) for p, q in zip(path, path[1:]))
    if length < 0.68*travel:
        return None
    short, long = (10, 25) if pitch else (PASS_SHORT*width, PASS_LONG*width)
    kind = "kurzer Pass" if length < short else "langer Pass" if length >= long else "Pass"
    return {"t": round((a.t+b.t)/2, 2), "type": kind, "from": a.owner, "to": b.owner}


def _shot(path, width, height, pitch, defended):
    """Mindestens drei Schritte in Richtung Tormitte nach kontrolliertem Kontakt."""
    a = path[0]
    best = None
    left = right = 0
    travel = 0.0
    for i, b in enumerate(path[1:], 1):
        dt = b.t-a.t
        if dt > SHOT_MAX_GAP or a.part != b.part or b.owner == a.owner:
            break
        travel += math.hypot(b.x-path[i-1].x, b.y-path[i-1].y)
        step = b.x - path[i-1].x
        threshold = 0.08 if pitch else 0.002*width
        left += step < -threshold
        right += step > threshold
        if i < 3 or dt < 0.12:
            continue
        dx = b.x-a.x
        if abs(dx) < max(3.0 if pitch else 0.10*width, dt*(9 if pitch else SHOT_SPEED*width)):
            continue
        if (left if dx < 0 else right) < 3:
            continue
        side = "links" if dx < 0 else "rechts"
        remaining = b.x if dx < 0 else width-b.x
        if side == defended or remaining > (7 if pitch else GOAL_ZONE*width):
            continue
        if abs(dx) < 0.72*travel:
            continue
        # Geradlinige Verlängerung bis zur Torlinie, mit Toleranz für die Projektion.
        offset = abs(b.y + (b.y-a.y)*remaining/abs(dx) - height/2)
        if offset > (6 if pitch else 0.23*height):
            continue
        target = remaining <= (1.5 if pitch else GOAL_LINE*width) and offset <= (
            (2.5 if width < 85 else 3.66) if pitch else 0.12*height)
        goal = "linke Tor" if dx < 0 else "rechte Tor"
        kind = "Torschuss/Chance" if target else "Schuss"
        best = {"t": round(b.t, 2), "type": f"{kind} aufs {goal}", "side": side, "from": a.owner}
        if target:
            break
    return best


def _controlled(segs, pts, pitch):
    # Kurze Unterbrechungen ohne fremden Kontakt beim selben Spieler bündeln.
    grouped = []
    for s in segs:
        if s["owner"] is None:
            continue
        if grouped:
            prev = grouped[-1]
            a, b = pts[prev["end"]], pts[s["start"]]
            if (a.owner == b.owner and a.part == b.part and b.t-a.t <= 0.16
                    and (not pitch or math.hypot(b.x-a.x, b.y-a.y) <= 2.5)):
                prev.update(t1=b.t, end=s["end"], n=prev["n"]+s["n"])
                continue
        grouped.append(s.copy())
    hold = 0.12 if pitch else HOLD_MIN_SEC
    return [s for s in grouped if s["n"] >= 3 and s["t1"]-s["t0"] >= hold-1e-9]


def detect(meta, frames, teams=None, calibration=None, motion=None, pause=None, side_home=None):
    teams = teams or {}
    project = projector(calibration or {}, motion or {})
    if project:
        w, h = map(float, calibration["pitch"])
    else:
        w, h = float(meta.get("width") or 1920), float(meta.get("height") or 1080)
    pts = list(_samples(frames, w, h, teams, project, pause))
    segs = _segments(pts)
    controlled = _controlled(segs, pts, bool(project))
    passes, shots = [], []
    for i, seg in enumerate(controlled):
        start = seg["end"]
        a = pts[start]
        team = teams.get(str(a.owner))
        nxt = controlled[i+1] if i+1 < len(controlled) else None
        end = nxt["start"] if nxt else len(pts)-1
        b = pts[end]
        # Kein Pass über eine Beobachtungslücke, einen Gegner oder ein unklar
        # zugeordnetes Ziel hinweg. Ohne Teamdaten nur geometrische Kandidaten.
        if nxt and a.part == b.part and a.owner != b.owner and b.t-a.t <= PASS_MAX_SEC:
            same = team in ("home", "away") and team == teams.get(str(b.owner))
            if same or not teams:
                path = pts[start:end+1]
                if not any(p.owner not in (None, a.owner, b.owner) for p in path):
                    event = _pass(path, w, bool(project))
                    if event:
                        passes.append(event)
                        continue
        if teams and team not in ("home", "away"):
            continue
        defended = None
        if project and team and pause and side_home in ("links", "rechts"):
            flip = (team == "away") != (a.t >= pause[1])
            defended = ("rechts" if side_home == "links" else "links") if flip else side_home
        stop = start+1
        while stop <= end and pts[stop].part == a.part and pts[stop].t-a.t <= SHOT_MAX_GAP:
            stop += 1
        shot = _shot(pts[start:stop], w, h, bool(project), defended)
        if shot and (not shots or shot["t"]-shots[-1]["t"] >= SHOT_COOLDOWN):
            shots.append(shot)
    ball_frames = sum(1 for fr in frames if fr.get("b") and not fr.get("bi"))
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
        "tracking": {"samples": len(pts), "stable_contacts": len(controlled),
                     "breaks": pts[-1].part if pts else 0},
        "coordinates": "pitch" if project else "image", "team_check": bool(teams),
        "ball_pct": round(100 * ball_frames / len(frames)) if frames else 0,
        "owned_pct": round(100 * owned / ball_frames) if ball_frames else 0,
    }


def main():
    ap = argparse.ArgumentParser(description="Pässe/Schüsse aus tracker_core-Analyse ableiten")
    ap.add_argument("analysis", help="<video>_analysis.jsonl von tracker_core.py")
    ap.add_argument("--poss-radius", type=float, help="Ballbesitz-Radius (Bildbreiten-Anteil)")
    ap.add_argument("--shot-speed", type=float, help="Mindest-Balltempo für Schuss (Bildbreiten/s)")
    ap.add_argument("--context", action="store_true", help="Spielkontext der Web-App als JSON auf stdin")
    args = ap.parse_args()

    global POSS_RADIUS, SHOT_SPEED
    if args.poss_radius:
        POSS_RADIUS = args.poss_radius
    if args.shot_speed:
        SHOT_SPEED = args.shot_speed

    meta, frames = load(args.analysis)
    context = json.load(sys.stdin) if args.context else {}
    for key in ("teams", "motion"):
        source = context.pop(key + "_path", None)
        if source:
            data = json.loads(Path(source).read_text(encoding="utf-8"))
            context[key] = data.get("tracks", {}) if key == "teams" else data
    res = detect(meta, frames, **context)

    base = Path(args.analysis).with_suffix("")
    json_path = Path(str(base) + "_actions.json")
    json_path.write_text(json.dumps(
        {"video": meta.get("video"), **res}, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["Fußballanalyse — Aktionen (Pässe/Schüsse)",
             f"Video: {meta.get('video')}  |  Ball erkannt: {res['ball_pct']}%  |  "
             f"davon am Spieler: {res['owned_pct']}%", "=" * 60]
    lines.append("Koordinaten: " + res["coordinates"] + " | Teamprüfung: " + str(res["team_check"]))
    for k, v in res["counts"].items():
        lines.append(f"  {k:<22} {v}")
    lines.append("-" * 60)
    lines.append(f"{'ZEIT':<8} TYP")
    for a in res["actions"]:
        extra = (f"  (#{a['from']}->#{a['to']})" if "to" in a else "")
        lines.append(f"{fmt_ts(a['t']):<8} {a['type']}{extra}")
    text = "\n".join(lines)
    Path(str(base) + "_actions.txt").write_text(text + "\n", encoding="utf-8")

    print(text)
    print(f"\n[Output] {json_path}")


if __name__ == "__main__":
    main()
