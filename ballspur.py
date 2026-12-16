"""Nur lesender Diagnoseexport für die Aktionserkennung ab 2b8de5a."""
import json
import math
import os
import sqlite3
import sys
import zipfile
import io
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/app")
import actions as a


def analyze(frames, meta, teams, cal, motion, pause, side):
    project = a.projector(cal, motion)
    if not project:
        raise SystemExit("Keine gültige Feldprojektion für diesen Job.")
    w, h = map(float, cal["pitch"])
    pts = list(a._samples(frames, w, h, teams, project, pause))
    stable = [s for s in a._segments(pts) if s["owner"] is not None and
              s["n"] >= 3 and s["t1"]-s["t0"] >= a.HOLD_MIN_SEC-1e-9]
    c = Counter(stabil=len(stable))
    for u,v in zip(stable,stable[1:]):
        p,q=pts[u["end"]],pts[v["start"]]
        if p.owner==q.owner:
            continue
        if q.t-p.t>a.PASS_MAX_SEC:
            c["Zeit_und_Bruch" if p.part!=q.part else "nur_Zeit"]+=1
        else:
            c["nur_Bruch" if p.part!=q.part else "durchgehend"]+=1
    ids = {}
    rows = []
    prev = None
    blocked = None
    for fr in frames:
        t = fr["t"]
        if not fr.get("b") or fr.get("bi") or (pause and pause[0]<=t<pause[1]):
            continue
        matrix = project(fr["f"])
        x,y = a.project_xy(matrix, *fr["b"][:2]) if matrix else (None,None)
        nearest = None
        dist = 5.0
        if matrix is None:
            blocked = "Kamera"
        elif not (-1<=x<=w+1 and -1<=y<=h+1):
            blocked = "ausserhalb"
        else:
            if prev:
                dt=t-prev[0]
                if blocked:
                    c[blocked]+=1
                elif not 0<dt<=.30:
                    c["Zeitluecke"]+=1
                elif math.hypot(x-prev[1],y-prev[2])>42*dt:
                    c["Sprung"]+=1
            prev=(t,x,y)
            blocked=None
            for pid,px,py in fr.get("p") or []:
                if pid<0 or teams.get(str(pid))=="ref":
                    continue
                px,py=a.project_xy(matrix,px,py)
                if not (-.5<=px<=w+.5 and -.5<=py<=h+.5):
                    continue
                d=math.hypot(x-px,y-py)
                if d<=dist:
                    dist=d
                    nearest=pid
        tag=None
        if nearest is not None:
            tag=[ids.setdefault(nearest,len(ids)+1),teams.get(str(nearest),"unknown"),round(dist,4)]
        def clean(v):
            return round(v,4) if v is not None and math.isfinite(v) else None
        rows.append([round(1000*t),*fr["b"][:2],clean(x),clean(y),tag])
    return dict(pitch=[w,h],image=[meta["width"],meta["height"]],pause=pause,side=side,
                fields=["ms","pixel_x","pixel_y","field_x","field_y","nearest_local_id_team_distance_m"],
                counts=dict(c),rows=rows)


def main():
    root=Path(os.getenv("DATA_DIR","/data"))
    db=sqlite3.connect((root/"app.db").resolve().as_uri()+"?mode=ro",uri=True)
    job=db.execute("SELECT data FROM jobs WHERE id=?", (sys.argv[1],)).fetchone()
    if not job:
        raise SystemExit("Job nicht gefunden.")
    job=json.loads(job[0])
    match=db.execute("SELECT data FROM matches WHERE id=?", (job["match_id"],)).fetchone()
    db.close()
    if not match:
        raise SystemExit("Spiel fehlt.")
    m=json.loads(match[0])
    stem=root/job["stem"]
    motion=json.loads(Path(str(stem)+"_motion.json").read_text())
    marks=m.get("marks") or {}
    fps=m.get("fps") or job.get("fps") or 25
    pause=None
    if all(marks.get(k) is not None for k in ("ht_start","ht_end")):
        pause=[marks[k]/fps for k in ("ht_start","ht_end")]
    parts=job.get("parts") or ([{"suf":"_h1"},{"suf":"_h2"}] if job.get("split") and job.get("has_ht") else [{"suf":""}])
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
        for i,part in enumerate(parts,1):
            base=str(stem)+part["suf"]+"_analysis"
            meta,frames=a.load(base+".jsonl")
            teams=json.loads(Path(base+"_teams.json").read_text()).get("tracks",{})
            d=analyze(frames,meta,teams,m.get("calibration") or {},motion,pause,m.get("side_home"))
            print("Teil",i,d["counts"],file=sys.stderr)
            z.writestr(f"teil{i}.json",json.dumps(d,separators=(",",":"),allow_nan=False))
            del frames,d
    sys.stdout.buffer.write(buf.getvalue())


if __name__=="__main__":
    main()
