#!/usr/bin/env python3
"""Synthetische tracker_core-Ausgabe erzeugen (für Tests ohne GPU/Video).

22 Spieler laufen auf Zufallswegen über ein 1920x1080-Bild; alle paar Sekunden
bricht der Track ab und bekommt nach einer kurzen Lücke eine neue ID (so wie
ByteTrack es bei Verdeckungen tut). Ball: Spur mit Lücken + Ausreißern.
"""

import json
import math
import random
import sys


def make(path, seconds=240, fps=25.0, fps_step=2, n_players=22, seed=1, width=1920, height=1080):
    rnd = random.Random(seed)
    home = [220, 40, 40]
    away = [240, 240, 240]
    players = []
    for i in range(n_players):
        players.append({
            "x": rnd.uniform(100, width - 100), "y": rnd.uniform(200, height - 50),
            "vx": rnd.uniform(-60, 60), "vy": rnd.uniform(-30, 30),
            "col": home if i < n_players // 2 else away,
            "tid": None, "next_break": rnd.uniform(3, 12), "gap_until": 0.0,
        })
    next_id = [1]
    truth = {}          # tid -> player index (Ground Truth für den Test)
    frames = []
    ball = {"x": width / 2, "y": height / 2, "vx": 90.0, "vy": 20.0}
    t = 0.0
    f = 0
    step = fps_step / fps
    while t < seconds:
        pl, cols = [], []
        for i, p in enumerate(players):
            p["x"] += p["vx"] * step
            p["y"] += p["vy"] * step
            if not 60 < p["x"] < width - 60:
                p["vx"] *= -1
            if not 150 < p["y"] < height - 30:
                p["vy"] *= -1
            if rnd.random() < 0.02:
                p["vx"], p["vy"] = rnd.uniform(-70, 70), rnd.uniform(-35, 35)
            if t >= p["next_break"] and p["gap_until"] <= t:
                p["tid"] = None
                p["gap_until"] = t + rnd.uniform(0.2, 1.8)
                p["next_break"] = t + rnd.uniform(3, 12)
            if p["gap_until"] > t:
                continue
            if p["tid"] is None:
                p["tid"] = next_id[0]
                next_id[0] += 1
                truth[p["tid"]] = i
            jitter = [c + rnd.randint(-12, 12) for c in p["col"]]
            pl.append([p["tid"], int(p["x"]), int(p["y"])])
            cols.append([p["tid"]] + jitter)
        # Ball
        ball["x"] += ball["vx"] * step
        ball["y"] += ball["vy"] * step
        if not 40 < ball["x"] < width - 40:
            ball["vx"] *= -1
        if not 150 < ball["y"] < height - 30:
            ball["vy"] *= -1
        if rnd.random() < 0.03:
            ball["vx"], ball["vy"] = rnd.uniform(-400, 400), rnd.uniform(-120, 120)
        b = None
        r = rnd.random()
        if r < 0.55:
            b = [int(ball["x"]), int(ball["y"])]
        elif r < 0.58:
            b = [rnd.randint(0, width), rnd.randint(0, height)]       # Ausreißer
        frames.append({"f": f, "t": round(t, 3), "b": b, "p": pl, "c": cols})
        t += step
        f += fps_step
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"type": "meta", "video": "synth.mp4", "fps": fps, "width": width,
                             "height": height, "players_per_team": n_players // 2, "teams": 2,
                             "start_frame": 0, "fps_step": fps_step, "half": None}) + "\n")
        for fr in frames:
            fh.write(json.dumps(fr) + "\n")
    return truth, next_id[0] - 1


if __name__ == "__main__":
    truth, n = make(sys.argv[1] if len(sys.argv) > 1 else "synth_analysis.jsonl")
    print(f"{n} Track-IDs für {len(set(truth.values()))} Spieler")
