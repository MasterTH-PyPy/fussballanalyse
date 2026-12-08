#!/usr/bin/env python3
"""
app.py — Webinterface für die Jugendspiel-Analyse (Phase 4, v1).

Fluss in einem Rutsch: Video hochladen + Format wählen -> Job landet in einer
Queue -> ein Worker verarbeitet die Jobs der Reihe nach (hintereinander):
  1. tracker_core.py  (Tracking auf der B60/XPU)   -> <stem>_analysis.jsonl
  2. events.py        (Highlights filtern, CPU)     -> <stem>_analysis_highlights.json
Ergebnis: Video im Browser mit anklickbaren Highlight-Zeitpunkten.

Kein xrdp/GUI nötig — alles läuft über den Browser.

Bewusst schlank (eine In-Process-Queue, ein Worker). Multi-GPU (mehrere Worker,
je eine --gpu-id) und das Setzen der Halbzeit-Marken im Browser sind die nächsten
Ausbaustufen.
"""

import json
import os
import queue
import re
import subprocess
import threading
import uuid
from pathlib import Path

from flask import (Flask, abort, jsonify, redirect, render_template,
                   request, send_file, url_for)
from werkzeug.utils import secure_filename

ROOT = Path(__file__).resolve().parent.parent          # Repo-Wurzel (tracker_core.py, events.py)
DATA = Path(os.environ.get("DATA_DIR", ROOT / "data"))  # Uploads + Ergebnisse (Docker-Volume)
DATA.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024 * 1024  # 8 GB Upload

jobs = {}                 # id -> dict
jobq = queue.Queue()
PCT_RE = re.compile(r"(\d+(?:\.\d+)?)%")


def run_job(job):
    jid = job["id"]
    video = Path(job["video"])
    stem = str(video.with_suffix(""))
    try:
        job["status"], job["stage"] = "running", "Analyse (Tracking auf GPU)"
        cmd = ["python", str(ROOT / "tracker_core.py"),
               "--video", str(video),
               "--players-per-team", str(job["players_per_team"]),
               "--model", job["model"],
               "--fps-step", str(job["fps_step"]),
               "--gpu-id", str(job["gpu_id"]),
               "--no-preview", "--progress"]
        # Unterprozess im DATA-Ordner: Modell-Download + OpenVINO-Export landen dort (persistent)
        proc = subprocess.Popen(cmd, cwd=str(DATA), text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        buf = ""
        while True:
            chunk = proc.stdout.read(128)
            if not chunk:
                break
            buf += chunk
            hits = PCT_RE.findall(buf)
            if hits:
                job["progress"] = min(80.0, float(hits[-1]) * 0.8)
            buf = buf[-80:]
        proc.wait()
        if proc.returncode != 0:
            raise RuntimeError("Analyse (tracker_core) fehlgeschlagen — siehe Server-Log.")

        job["stage"], job["progress"] = "Highlights filtern", 85.0
        analysis = stem + "_analysis.jsonl"
        ev = subprocess.run(["python", str(ROOT / "events.py"), analysis,
                             "--top", str(job["top"])],
                            cwd=str(DATA), text=True, capture_output=True)
        if ev.returncode != 0:
            raise RuntimeError((ev.stderr or ev.stdout or "events.py fehlgeschlagen").strip())

        hl = Path(stem + "_analysis_highlights.json")
        data = json.loads(hl.read_text(encoding="utf-8"))
        job["highlights"] = data.get("highlights", [])
        job["ball_pct"] = data.get("ball_pct")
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
    import time
    job = {
        "id": jid, "video": str(dest), "filename": name,
        "players_per_team": int(request.form.get("players_per_team", 9)),
        "model": request.form.get("model", "yolo26s.pt"),
        "fps_step": int(request.form.get("fps_step", 2)),
        "gpu_id": int(request.form.get("gpu_id", 0)),
        "top": int(request.form.get("top", 12)),
        "status": "queued", "stage": "In Warteschlange", "progress": 0.0,
        "highlights": [], "error": None, "created": time.time(),
    }
    jobs[jid] = job
    jobq.put(job)
    return redirect(url_for("job_page", jid=jid))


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
    return jsonify({k: job[k] for k in
                    ("id", "status", "stage", "progress", "highlights",
                     "error", "filename")} | {"ball_pct": job.get("ball_pct")})


@app.route("/video/<jid>")
def video(jid):
    job = jobs.get(jid)
    if not job:
        abort(404)
    return send_file(job["video"], conditional=True)  # Range-Requests fürs Seeken


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)), threaded=True)
