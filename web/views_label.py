"""Detektions-Qualität und verteiltes Ball-Labeling (Ground-Truth fürs Fine-Tuning)."""
import json
import statistics
import subprocess
import time

from flask import abort, jsonify, render_template, request, send_file
from pathlib import Path

from auth import cur
from core import DATA, app, job_label, jobs, matches
from engine import _cleanup_clips
from persist import _analysis_files, match_analyses
import measure as measure_mod   # noqa: E402  (Projektroot, sys.path in core)
import teams as teams_mod   # noqa: E402  (Projektroot, sys.path in core)


@app.route("/admin/detection")
def admin_detection():
    """Liste aller Analysen mit Tracking-Daten (billig, nur Datei-Existenz)."""
    rows = []
    for mid, m in matches.items():
        for job in match_analyses(mid):
            _, files = _analysis_files(job)
            if not files:
                continue
            rows.append({
                "jid": job["id"], "mid": mid,
                "match": f"{m.get('home', '?')} vs {m.get('away', '?')}",
                "analysis": job_label(job),
                "preset": job.get("preset", ""), "halves": len(files),
            })
    return jsonify(rows=rows)


# ── Ball-Labeling (verteilt): Ground-Truth + Kandidaten fürs Fine-Tuning ───────
CAND_MAX = 300   # so viele Frames pro Analyse in den Labeling-Pool


def _cand_file(job):
    return str(Path(job["video"]).with_suffix("")) + "_ballcand.json"


def _label_file(job):
    return str(Path(job["video"]).with_suffix("")) + "_balllabels.jsonl"


def _write_candidates(job, hf, expect):
    """Aus den ballfreien Frames mit aktivem Spiel (genug Spieler) einen gleichmäßig
    über das Spiel verteilten Kandidaten-Pool ziehen und ablegen."""
    cands = []
    for name, frames in hf:
        for fr in frames:
            if (not fr.get("b") or fr.get("bi")) and len(fr.get("p") or []) >= expect * 0.5:
                cands.append({"t": fr.get("t", fr["f"]), "f": fr["f"], "file": name})
    cands.sort(key=lambda c: c["t"])
    if len(cands) > CAND_MAX:
        step = len(cands) / CAND_MAX
        cands = [cands[int(i * step)] for i in range(CAND_MAX)]
    try:
        Path(_cand_file(job)).write_text(json.dumps(cands), encoding="utf-8")
    except OSError:
        pass
    return len(cands)


def _load_candidates(job):
    p = Path(_cand_file(job))
    if not p.exists():
        return []
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return []


def _load_labels(job):
    p = Path(_label_file(job))
    out = []
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
    return out


def _label_stats(job):
    """Aggregat je Frame: zählt pro Frame als 'Ball sichtbar', wenn mindestens ein
    Nutzer einen Ball markiert hat, sonst 'nicht im Bild', wenn alle 'absent' sagten."""
    by = {}
    for l in _load_labels(job):
        by.setdefault(l["f"], []).append(l.get("verdict"))
    ball = sum(1 for v in by.values() if "ball" in v)
    absent = sum(1 for v in by.values() if v and "ball" not in v and "absent" in v)
    judged = ball + absent
    return {"labeled": len(by), "ball": ball, "absent": absent,
            "visible_pct": round(100 * ball / judged, 1) if judged else None}


@app.route("/admin/detection/<jid>")
def admin_detection_run(jid):
    """Eine Analyse scannen und Detektions-Kennzahlen liefern. Schreibt zugleich
    die Frame-Nummern ohne Ball nach <stem>_ballmiss.txt — das ist perspektivisch
    der Kandidaten-Pool fürs reCAPTCHA-Labeling (Active Learning)."""
    job = jobs.get(jid)
    if not job:
        abort(404)
    m = matches.get(job.get("match_id")) or {}
    stem, files = _analysis_files(job)
    if not files:
        abort(404, "Keine Tracking-Daten.")
    ppt = job.get("players_per_team") or 0
    expect = (ppt * 2) if ppt else 22
    ref = (m.get("team_colors") or {})

    halves, miss_all, hf = [], [], []
    tot_n = tot_ball = 0
    for fp in files:
        meta, frames = measure_mod.load(fp)
        if not frames:
            continue
        hf.append((Path(fp).name, frames))
        n = len(frames)
        with_ball = sum(1 for fr in frames if fr.get("b") and not fr.get("bi"))   # echte Detektionen
        counts = [len(fr.get("p") or []) for fr in frames]
        thin = sum(1 for c in counts if c < expect * 0.6)
        fps = (meta or {}).get("fps") or 0
        gap = measure_mod.longest_gap(frames)
        miss_all += [fr["f"] for fr in frames if not fr.get("b") or fr.get("bi")]
        tot_n += n
        tot_ball += with_ball
        half = {
            "file": Path(fp).name, "frames": n, "fps": round(fps, 1),
            "ball_pct": round(100 * with_ball / n, 1),
            "gap_frames": gap, "gap_s": round(gap / fps, 1) if fps else None,
            "p_median": int(statistics.median(counts)),
            "p_p10": measure_mod.pct(counts, 10), "p_max": max(counts),
            "thin_pct": round(100 * thin / n, 1),
        }
        if ref.get("home") and ref.get("away"):
            res = teams_mod.build(frames, ref)
            c = res["counts"]
            tsum = sum(c.values()) or 1
            half["team_counts"] = c
            half["unknown_pct"] = round(100 * c.get("unknown", 0) / tsum, 1)
        halves.append(half)

    # Kandidaten-Pool fürs Labeling festhalten
    try:
        Path(stem + "_ballmiss.txt").write_text(
            "\n".join(str(x) for x in miss_all), encoding="utf-8")
    except OSError:
        pass
    cand_n = _write_candidates(job, hf, expect)

    return jsonify(
        match=f"{m.get('home', '?')} vs {m.get('away', '?')}",
        analysis=job_label(job), expect=expect,
        ball_pct=round(100 * tot_ball / tot_n, 1) if tot_n else None,
        miss_frames=len(miss_all), halves=halves,
        candidates=cand_n, labels=_label_stats(job))


@app.route("/label")
def label_home():
    """Übersicht aller Analysen mit Labeling-Kandidaten (für alle eingeloggten Nutzer)."""
    rows = []
    for mid, m in matches.items():
        for job in match_analyses(mid):
            cands = _load_candidates(job)
            if not cands:
                continue
            st = _label_stats(job)
            rows.append({
                "jid": job["id"],
                "match": f"{m.get('home', '?')} vs {m.get('away', '?')}",
                "analysis": job_label(job),
                "total": len(cands), "labeled": st["labeled"],
            })
    return render_template("label.html", rows=rows, me=cur())


@app.route("/label/next")
def label_next():
    job = jobs.get(request.args.get("jid", ""))
    if not job:
        abort(404)
    cands = _load_candidates(job)
    if not cands:
        return jsonify(done=True, total=0, mine=0)
    me = cur()
    cnt, mine = {}, set()
    for l in _load_labels(job):
        cnt[l["f"]] = cnt.get(l["f"], 0) + 1
        if l.get("user") == me:
            mine.add(l["f"])
    pool = [c for c in cands if c["f"] not in mine]
    if not pool:
        return jsonify(done=True, total=len(cands), mine=len(mine))
    pool.sort(key=lambda c: cnt.get(c["f"], 0))      # wenig gelabelte zuerst (Konsens)
    c = pool[0]
    return jsonify(done=False, t=c["t"], f=c["f"], jid=job["id"],
                   total=len(cands), mine=len(mine))


@app.route("/label/frame")
def label_frame():
    job = jobs.get(request.args.get("jid", ""))
    if not job:
        abort(404)
    try:
        t = max(0.0, float(request.args.get("t", "0")))
    except ValueError:
        t = 0.0
    _cleanup_clips()
    cdir = DATA / "clips"
    cdir.mkdir(exist_ok=True)
    out = cdir / f"label_{job['id']}_{int(t * 1000)}.png"
    if not out.exists():
        pre = min(2.0, t)
        cmd = ["ffmpeg", "-y", "-ss", f"{max(0.0, t - pre):.2f}", "-i", job["video"],
               "-ss", f"{pre:.2f}", "-frames:v", "1", str(out)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 or not out.exists():
            abort(500, "Frame konnte nicht erstellt werden.")
    return send_file(str(out), mimetype="image/png", conditional=False)


@app.route("/label/save", methods=["POST"])
def label_save():
    job = jobs.get(request.form.get("jid", ""))
    if not job:
        abort(404)
    verdict = request.form.get("verdict", "")
    if verdict not in ("ball", "absent", "skip"):
        abort(400)
    try:
        f = int(request.form.get("f"))
    except (TypeError, ValueError):
        abort(400)
    rec = {"f": f, "t": float(request.form.get("t", "0")), "verdict": verdict,
           "user": cur(), "ts": round(time.time(), 1)}
    if verdict == "ball":
        try:
            rec["x"] = round(float(request.form.get("x")), 4)
            rec["y"] = round(float(request.form.get("y")), 4)
        except (TypeError, ValueError):
            abort(400, "Kein Punkt angegeben.")
    try:
        with open(_label_file(job), "a", encoding="utf-8") as fp:
            fp.write(json.dumps(rec) + "\n")
    except OSError:
        abort(500, "Konnte Label nicht speichern.")
    return jsonify(ok=True)
