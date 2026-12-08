#!/usr/bin/env python3
"""
app.py — Webinterface für die Jugendspiel-Analyse (Phase 4).

Fluss: Video hochladen -> im Browser die Marken setzen (Spielstart/Pause/Ende)
-> Job-Queue (ein Worker, Jobs der Reihe nach) -> Ergebnis: Video mit
Tracking-Overlay und anklickbaren Highlight-Zeitpunkten. Kein xrdp/GUI nötig.
"""

import json
import os
import queue
import re
import signal
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path

import cv2
from flask import (Flask, abort, jsonify, redirect, render_template,
                   request, send_file, url_for)
from werkzeug.utils import secure_filename

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("DATA_DIR", ROOT / "data"))
DATA.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024 * 1024  # 8 GB

jobs = {}
jobq = queue.Queue()
PCT_RE = re.compile(r"(\d+(?:\.\d+)?)%")
FPS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*fps")


def video_meta(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    cap.release()
    return fps, total, w, h


def _run_tracker(job, half, gpu, slot):
    """Ein tracker_core-Lauf (optional nur eine Halbzeit); schreibt Fortschritt in job['_prog'][slot]."""
    cmd = ["python", str(ROOT / "tracker_core.py"),
           "--video", str(job["video"]),
           "--players-per-team", str(job["players_per_team"]),
           "--model", job["model"],
           "--fps-step", str(job["fps_step"]),
           "--gpu-id", str(gpu),
           "--no-preview", "--progress"]
    if half:
        cmd += ["--half", str(half)]
    proc = subprocess.Popen(cmd, cwd=str(DATA), text=True, start_new_session=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    job["_procs"][slot] = proc
    buf = ""
    while True:
        chunk = proc.stdout.read(128)
        if not chunk:
            break
        buf += chunk
        hits = PCT_RE.findall(buf)
        if hits:
            job["_prog"][slot] = float(hits[-1])
        fh = FPS_RE.findall(buf)
        if fh:
            job["_fps"][slot] = float(fh[-1])
        buf = buf[-200:]
    proc.wait()
    return proc.returncode


def _run_events(stem, top):
    ev = subprocess.run(["python", str(ROOT / "events.py"), stem + "_analysis.jsonl", "--top", str(top)],
                        cwd=str(DATA), text=True, capture_output=True)
    if ev.returncode != 0:
        raise RuntimeError((ev.stderr or ev.stdout or "events.py fehlgeschlagen").strip())
    return json.loads(Path(stem + "_analysis_highlights.json").read_text(encoding="utf-8"))


def _parallel(tasks, job):
    """tasks: Liste (half, gpu, slot). Läuft parallel, hält job['progress'] (0–80) aktuell."""
    for half, gpu, slot in tasks:
        job["_prog"][slot] = 0.0
        job["_fps"][slot] = 0.0
        job["_label"][slot] = f"HZ{half} · GPU {gpu}" if half else f"GPU {gpu}"
    res = {}
    threads = []
    for half, gpu, slot in tasks:
        t = threading.Thread(target=lambda h=half, g=gpu, s=slot: res.__setitem__(s, _run_tracker(job, h, g, s)))
        t.start()
        threads.append(t)
    while any(t.is_alive() for t in threads):
        vals = list(job["_prog"].values())
        job["progress"] = min(80.0, (sum(vals) / len(vals)) * 0.8)
        time.sleep(0.5)
    for t in threads:
        t.join()
    return res


def run_job(job):
    stem = str(Path(job["video"]).with_suffix(""))
    job["_prog"], job["_fps"], job["_label"], job["_procs"] = {}, {}, {}, {}
    try:
        if job.get("split") and job.get("has_ht"):
            job["status"], job["stage"] = "running", "Analyse beide Halbzeiten (parallel, 2 GPUs)"
            res = _parallel([(1, job["gpu_id"], "h1"), (2, job["gpu_id2"], "h2")], job)
            if any(rc != 0 for rc in res.values()):
                raise RuntimeError("Analyse einer Halbzeit fehlgeschlagen — siehe Server-Log.")
            job["stage"], job["progress"] = "Highlights filtern", 85.0
            hls = []
            for h in (1, 2):
                d = _run_events(stem + f"_h{h}", job["top"])
                job[f"ball_pct_h{h}"] = d.get("ball_pct")
                for it in d.get("highlights", []):
                    it["half"] = h
                    hls.append(it)
            hls.sort(key=lambda x: -x.get("score", 0))
            for i, it in enumerate(hls, 1):
                it["rank"] = i
            job["highlights"], job["ball_pct"] = hls, None
        else:
            job["status"], job["stage"] = "running", "Analyse (Tracking auf GPU)"
            res = _parallel([(None, job["gpu_id"], "h1")], job)
            if res["h1"] != 0:
                raise RuntimeError("Analyse (tracker_core) fehlgeschlagen — siehe Server-Log.")
            job["stage"], job["progress"] = "Highlights filtern", 85.0
            d = _run_events(stem, job["top"])
            job["highlights"], job["ball_pct"] = d.get("highlights", []), d.get("ball_pct")
        job["progress"], job["stage"], job["status"] = 100.0, "Fertig", "done"
    except Exception as e:
        job["status"], job["error"] = "error", str(e)


def worker():
    while True:
        job = jobq.get()
        try:
            run_job(job)
        finally:
            jobq.task_done()


threading.Thread(target=worker, daemon=True).start()


def delete_job_files(job):
    """Alle Dateien eines Jobs entfernen (Video + Marks + Analyse + Highlights, inkl. _h1/_h2)."""
    for p in DATA.glob(job["id"] + "_*"):
        try:
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink()
        except OSError:
            pass


# Verwaiste Uploads ohne Analyse (Status "setup") nach dieser Zeit automatisch löschen
SETUP_TTL = int(os.environ.get("SETUP_TTL_MIN", "120")) * 60


def janitor():
    while True:
        now = time.time()
        for jid, job in list(jobs.items()):
            if job.get("status") == "setup" and now - job.get("created", now) > SETUP_TTL:
                jobs.pop(jid, None)
                delete_job_files(job)
        time.sleep(600)


threading.Thread(target=janitor, daemon=True).start()


def rebuild_jobs_from_disk():
    """Beim Start fertige Analysen aus ./data wieder in die Job-Liste laden."""
    VIDEO_EXT = {".mp4", ".mkv", ".avi", ".mov", ".m4v"}
    for p in sorted(DATA.iterdir()):
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXT or "_" not in p.name:
            continue
        jid, filename = p.name.split("_", 1)
        if len(jid) != 12 or jid in jobs:
            continue
        stem = str(p.with_suffix(""))
        single = Path(stem + "_analysis_highlights.json")
        split = Path(stem + "_h1_analysis_highlights.json").exists()
        if not single.exists() and not split:
            continue  # keine fertige Analyse -> nicht laden
        try:
            fps, total, w, h = video_meta(p)
        except Exception:
            fps, total, w, h = 25.0, 0, 1920, 1080
        job = {
            "id": jid, "video": str(p), "filename": filename,
            "fps": fps, "total": total, "width": w, "height": h,
            "duration": round(total / fps, 2) if fps else 0,
            "players_per_team": 0, "model": "", "fps_step": 1,
            "gpu_id": 0, "gpu_id2": 1, "top": 12,
            "status": "done", "stage": "Fertig (geladen)", "progress": 100.0,
            "highlights": [], "ball_pct": None, "error": None,
            "created": p.stat().st_mtime, "split": split, "has_ht": split,
        }
        try:
            if split:
                hls = []
                for hh in (1, 2):
                    jf = Path(stem + f"_h{hh}_analysis_highlights.json")
                    if jf.exists():
                        d = json.loads(jf.read_text(encoding="utf-8"))
                        job[f"ball_pct_h{hh}"] = d.get("ball_pct")
                        for it in d.get("highlights", []):
                            it["half"] = hh
                            hls.append(it)
                job["highlights"] = hls
            else:
                d = json.loads(single.read_text(encoding="utf-8"))
                job["highlights"] = d.get("highlights", [])
                job["ball_pct"] = d.get("ball_pct")
        except Exception:
            pass
        jobs[jid] = job


rebuild_jobs_from_disk()


@app.route("/")
def index():
    recent = sorted(jobs.values(), key=lambda j: j["created"], reverse=True)[:10]
    return render_template("index.html", jobs=recent)


@app.route("/upload", methods=["POST"])
def upload():
    f = request.files.get("video")
    if not f or not f.filename:
        abort(400, "Kein Video erhalten.")
    jid = uuid.uuid4().hex[:12]
    name = secure_filename(f.filename) or "video.mp4"
    dest = DATA / f"{jid}_{name}"
    f.save(str(dest))
    fps, total, w, h = video_meta(dest)
    jobs[jid] = {
        "id": jid, "video": str(dest), "filename": name,
        "fps": fps, "total": total, "width": w, "height": h,
        "duration": round(total / fps, 2) if fps else 0,
        "players_per_team": int(request.form.get("players_per_team", 9)),
        "model": request.form.get("model", "yolo26s.pt"),
        "fps_step": int(request.form.get("fps_step", 2)),
        "gpu_id": int(request.form.get("gpu_id", 0)),
        "top": int(request.form.get("top", 12)),
        "status": "setup", "stage": "Marker setzen", "progress": 0.0,
        "highlights": [], "error": None, "created": time.time(),
    }
    return redirect(url_for("setup_page", jid=jid))


@app.route("/setup/<jid>")
def setup_page(jid):
    job = jobs.get(jid)
    if not job:
        abort(404)
    return render_template("setup.html", job=job)


@app.route("/start/<jid>", methods=["POST"])
def start(jid):
    job = jobs.get(jid)
    if not job:
        abort(404)
    fps, total = job["fps"], job["total"]

    def to_frame(key):
        v = request.form.get(key, "")
        if v == "" or v is None:
            return None
        return max(0, int(round(float(v) * fps)))

    start_f = to_frame("start")
    end_f = to_frame("end")
    marks = {
        "start": start_f if start_f is not None else 0,
        "ht_start": to_frame("ht_start"),
        "ht_end": to_frame("ht_end"),
        "end": end_f if end_f is not None else total - 1,
        "tag": start_f if start_f is not None else 0,
    }
    stem = str(Path(job["video"]).with_suffix(""))
    Path(stem + "_marks.json").write_text(json.dumps(marks, indent=2), encoding="utf-8")

    # Halbzeit-Split + GPU-Zuordnung (gleiche GPU-Nr fuer beide ist erlaubt)
    job["split"] = bool(request.form.get("split"))
    job["has_ht"] = marks["ht_start"] is not None and marks["ht_end"] is not None
    job["gpu_id"] = int(request.form.get("gpu1", job["gpu_id"]))
    job["gpu_id2"] = int(request.form.get("gpu2", 1))

    job["status"], job["stage"] = "queued", "In Warteschlange"
    jobq.put(job)
    return redirect(url_for("job_page", jid=jid))


def _signal_job(job, sig):
    for proc in job.get("_procs", {}).values():
        if proc and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), sig)
            except (ProcessLookupError, OSError):
                pass


@app.route("/pause/<jid>", methods=["POST"])
def pause(jid):
    job = jobs.get(jid)
    if job and job.get("status") == "running":
        _signal_job(job, signal.SIGSTOP)
        job["status"], job["stage"] = "paused", "Pausiert"
    return ("", 204)


@app.route("/resume/<jid>", methods=["POST"])
def resume(jid):
    job = jobs.get(jid)
    if job and job.get("status") == "paused":
        _signal_job(job, signal.SIGCONT)
        job["status"], job["stage"] = "running", "Analyse läuft (fortgesetzt)"
    return ("", 204)


@app.route("/delete/<jid>", methods=["POST"])
def delete(jid):
    job = jobs.pop(jid, None)
    if job:
        delete_job_files(job)
    return redirect(url_for("index"))


@app.route("/job/<jid>")
def job_page(jid):
    job = jobs.get(jid)
    if not job:
        abort(404)
    return render_template("job.html", job=job)


@app.route("/api/job/<jid>")
def api_job(jid):
    job = jobs.get(jid)
    if not job:
        abort(404)
    keys = ("id", "status", "stage", "progress", "highlights", "error", "filename")
    threads = [{"label": job.get("_label", {}).get(s, s),
                "pct": round(job.get("_prog", {}).get(s, 0.0), 1),
                "fps": round(job.get("_fps", {}).get(s, 0.0), 1)}
               for s in job.get("_prog", {})]
    return jsonify({k: job[k] for k in keys} | {"ball_pct": job.get("ball_pct"), "threads": threads})


@app.route("/api/tracks/<jid>")
def api_tracks(jid):
    """Subgesampelte Tracking-Daten fürs Overlay (Spielerpunkte + Ball je Zeit)."""
    job = jobs.get(jid)
    if not job:
        abort(404)
    stem = str(Path(job["video"]).with_suffix(""))
    if job.get("split") and job.get("has_ht"):
        files = [stem + "_h1_analysis.jsonl", stem + "_h2_analysis.jsonl"]
    else:
        files = [stem + "_analysis.jsonl"]
    frames = []
    for fp in files:
        p = Path(fp)
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            d = json.loads(ln)
            if d.get("type") == "meta":
                continue
            frames.append(d)
    frames.sort(key=lambda x: x["t"])
    # auf höchstens ~4000 Frames ausdünnen (Transfergröße begrenzen)
    step = max(1, len(frames) // 4000)
    frames = frames[::step]
    return jsonify({"width": job["width"], "height": job["height"], "frames": frames})


@app.route("/video/<jid>")
def video(jid):
    job = jobs.get(jid)
    if not job:
        abort(404)
    return send_file(job["video"], conditional=True)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)), threaded=True)
