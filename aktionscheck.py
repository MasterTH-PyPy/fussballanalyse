"""Liest nur aggregierte Messwerte aus einem Analysejob. Aufruf über docker compose exec -T web python -B - JOBID."""
import sys
import os
import sqlite3
import json
from pathlib import Path
from collections import Counter

sys.path.insert(0, "/app")
import actions as a


def check(frames, meta, teams, cal, motion, pause, side):
    project = a._projector(cal, motion)
    w, h = map(float, cal["pitch"]) if project else (meta["width"], meta["height"])
    pts = list(a._samples(frames, w, h, teams, project, pause))
    segs = [s for s in a._segments(pts) if s["owner"] is not None]
    stable = [s for s in segs if s["n"] >= 3 and s["t1"]-s["t0"] >= a.HOLD_MIN_SEC-1e-9]
    c = Counter(Punkte=len(pts), Kontaktbilder=sum(s["n"] for s in segs),
                Besitzphasen=len(segs), stabil=len(stable),
                stabil_mit_Team=sum(teams.get(str(s["owner"])) in ("home","away") for s in stable))
    for p, q in zip(pts, pts[1:]):
        if q.part != p.part:
            c["Luecken" if q.t-p.t > .3 else "kurze_Abbrueche"] += 1
    for s, t in zip(stable, stable[1:]):
        x, y = pts[s["end"]], pts[t["start"]]
        if x.owner == y.owner:
            continue
        c["Wechsel"] += 1
        if x.part != y.part or y.t-x.t > a.PASS_MAX_SEC:
            c["unterbrochen"] += 1
            continue
        team = teams.get(str(x.owner))
        other = teams.get(str(y.owner))
        if team not in ("home","away") or other not in ("home","away"):
            c["Team_fehlt"] += 1
        elif team != other:
            c["Gegner"] += 1
        else:
            path = pts[s["end"]:t["start"]+1]
            if any(p.owner not in (None, x.owner, y.owner) for p in path):
                c["Dritte_ID"] += 1
            elif not a._pass(path, w, bool(project)):
                c["Weg_oder_Tempo"] += 1
    if project:
        c["Ball_bis_2m_Seitenlinie"] = sum(min(p.y, h-p.y) <= 2 for p in pts)
        c["Ball_bis_7m_Torlinie"] = sum(min(p.x, w-p.x) <= 7 for p in pts)
    def count(labels, defended):
        res = a.detect(meta, frames, labels, cal, motion, pause, defended)["counts"]
        return [res["Pässe gesamt"], res["Schüsse"]+res["Torschüsse/Chancen"]]
    result = dict(c)
    result["Standard"] = count(teams, side)
    result["ohne_Teamfilter"] = count({}, None)
    if side and pause and project:
        result["ohne_Seitenfilter"] = count(teams, None)
    return result


def main():
    data = Path(os.getenv("DATA_DIR", "/data"))
    db = sqlite3.connect((data/"app.db").resolve().as_uri()+"?mode=ro", uri=True)
    job = db.execute("SELECT data FROM jobs WHERE id=?", (sys.argv[1],)).fetchone()
    if not job:
        sys.exit("Job nicht gefunden. Bitte die ID prüfen.")
    job = json.loads(job[0])
    row = db.execute("SELECT data FROM matches WHERE id=?", (job["match_id"],)).fetchone()
    db.close()
    if not row:
        sys.exit("Spiel nicht gefunden.")
    m = json.loads(row[0])
    stem = data / job["stem"]
    cal = m.get("calibration") or {}
    marks = m.get("marks") or {}
    fps = m.get("fps") or job.get("fps") or 25
    pause = None
    if all(marks.get(k) is not None for k in ("ht_start","ht_end")):
        pause = [marks[k]/fps for k in ("ht_start","ht_end")]
    mp = Path(str(stem)+"_motion.json")
    motion = json.loads(mp.read_text()) if mp.exists() else {}
    print("Zahlenpaare = [Pässe, Schüsse]. Varianten sind nur Diagnosewerte.")
    print("Feld", cal.get("pitch"), "Kalibrierfehler (m)", cal.get("error_m"), "Pause (s)", pause)
    parts = job.get("parts") or ([{"suf":"_h1"},{"suf":"_h2"}] if job.get("split") and job.get("has_ht") else [{"suf":""}])
    for n, part in enumerate(parts, 1):
        base = str(stem)+part["suf"]+"_analysis"
        meta, frames = a.load(base+".jsonl")
        teams = json.loads(Path(base+"_teams.json").read_text()).get("tracks",{})
        saved = Path(base+"_actions.json")
        prev = json.loads(saved.read_text()) if saved.exists() else {}
        print("Teil", n, "direkt erkannt", sum(bool(f.get("b")) and not f.get("bi") for f in frames),
              "gespeichert", prev.get("counts"), "owned_pct", prev.get("owned_pct"))
        if a._projector(cal, motion):
            print("Feld", check(frames, meta, teams, cal, motion, pause, m.get("side_home")))
        print("Bild", check(frames, meta, teams, {}, {}, pause, None), flush=True)


if __name__ == "__main__":
    main()
