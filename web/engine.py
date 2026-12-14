"""Analyse-Engine: Tracker-/Nachbearbeitungs-Subprozesse, Worker-Threads, Job-Lebenszyklus, Benachrichtigung."""
import cv2
import datetime
import json
import os
import re
import signal
import smtplib
import subprocess
import threading
import time

from email.message import EmailMessage
from pathlib import Path

from core import (DATA, ETA_RE, FPS_RE, PCT_RE, ROOT, TOTAL_SLOTS, acquire_slots, acquire_slots_auto, base_domain, enqueue, job_label, job_parts, jobq, jobs, load_settings, make_parts, matches, release_slots)
from auth import load_users
import store   # noqa: E402  (Projektroot, sys.path in core)

def video_meta(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    cap.release()
    return fps, total, w, h


def probe_video(path):
    """Prüft, ob das Video wirklich lesbar ist (liest ein Bild). Fängt defekte
    oder unvollständige Dateien ab ('moov atom not found' bei abgebrochenem
    Upload/Kopieren). Rückgabe: (ok, fps, total, w, h)."""
    cap = cv2.VideoCapture(str(path))
    ok = cap.isOpened()
    if ok:
        got, _ = cap.read()
        ok = bool(got)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    cap.release()
    return ok, fps, total, w, h


# ── Analyse-Engine (Queue, Worker) ───────────────────────────────────────────
def job_log_path(job):
    return str(Path(job["video"]).with_suffix("")) + "_job.log"


def job_log(job, text):
    """Zeile ins Job-Log (zum Debuggen fehlgeschlagener Läufe)."""
    try:
        with open(job_log_path(job), "a", encoding="utf-8") as f:
            f.write(f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {text}\n")
    except OSError:
        pass


def _run_tracker(job, part, gpu, slot):
    cmd = ["python", str(ROOT / "tracker_core.py"),
           "--video", str(job["video"]),
           "--players-per-team", str(job["players_per_team"]),
           "--model", job["model"], "--imgsz", str(job.get("imgsz", 1280)),
           "--fps-step", str(job["fps_step"]),
           "--tracker", str(job.get("tracker") or "bytetrack"),
           "--track-buffer-sec", str(job.get("track_buffer") or 2.0),
           "--gpu-id", str(gpu), "--no-preview", "--progress"]
    # Optional camera motion compensation for automatic pans.
    if (job.get('tracker') in ('botsort', 'botsort.yaml')
            and os.getenv('FA_BOTSORT_GMC', '0').strip() == '1'):
        cmd.append('--gmc')
    if job.get("ball_crop"):
        cmd.append("--ball-crop")
    if job.get("ball_model"):
        cmd += ["--ball-model", str(job["ball_model"])]
    if part.get("half"):
        cmd += ["--half", str(part["half"])]
    elif part.get("segment"):
        cmd += ["--segment", str(part["segment"]), "--segments", str(part["n"])]
    job_log(job, f"[{slot}] start: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, cwd=str(DATA), text=True, start_new_session=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    job["_procs"][slot] = proc
    job["_alive"][slot] = time.time()
    buf, line = "", ""
    logf = open(job_log_path(job), "a", encoding="utf-8")
    try:
        while True:
            chunk = proc.stdout.read(128)
            if not chunk:
                break
            job["_alive"][slot] = time.time()      # jede Ausgabe zählt als Lebenszeichen
            buf += chunk
            if (m := PCT_RE.findall(buf)):
                job["_prog"][slot] = float(m[-1])
            if (m := FPS_RE.findall(buf)):
                job["_fps"][slot] = float(m[-1])
            if (m := ETA_RE.findall(buf)):
                job["_eta"][slot] = m[-1]
            buf = buf[-200:]
            # Fortschrittsbalken (\r) nicht ins Log, alles andere zeilenweise
            line += chunk
            while "\n" in line or "\r" in line:
                cut = min(i for i in (line.find("\n"), line.find("\r")) if i >= 0)
                part, line = line[:cut], line[cut + 1:]
                if part.strip() and not part.lstrip().startswith("["):
                    logf.write(f"[{slot}] {part.rstrip()}\n")
                elif part.strip() and not PCT_RE.search(part):
                    logf.write(f"[{slot}] {part.rstrip()}\n")
            logf.flush()
    finally:
        logf.close()
    proc.wait()
    if slot in job.get("_stalled", {}):
        job_log(job, f"[{slot}] ende: vom Watchdog beendet (returncode {proc.returncode})")
        return WATCHDOG_RC
    job_log(job, f"[{slot}] ende: returncode {proc.returncode}")
    return proc.returncode


WATCHDOG_RC = -999          # Rückgabecode "vom Watchdog abgeschossen"


def _kill_proc(proc):
    """Prozessgruppe des Trackers hart beenden (auch bei hängendem GPU-Treiber)."""
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, OSError):
        pass


def _watchdog_check(job, now):
    """Tracker-Streams ohne Lebenszeichen (keine Ausgabe) länger als watchdog_min abschießen.
    Pausierte Jobs zählen nicht. Liefert die Liste der abgeschossenen Slots."""
    limit = float(job.get("_watchdog_sec") or 0)
    if limit <= 0 or job.get("status") == "paused":
        return []
    killed = []
    for slot, proc in list(job.get("_procs", {}).items()):
        if not proc or proc.poll() is not None or slot in job.get("_stalled", {}):
            continue
        idle = now - job["_alive"].get(slot, now)
        if idle > limit:
            job.setdefault("_stalled", {})[slot] = idle
            job_log(job, f"[{slot}] WATCHDOG: {idle:.0f} s ohne Lebenszeichen "
                         f"(Fortschritt {job['_prog'].get(slot, 0):.0f} %) — Prozess wird beendet")
            _kill_proc(proc)
            killed.append(slot)
    return killed


H2_ID_OFFSET = 100000     # Track-IDs der 2. Halbzeit, damit sie nicht mit HZ1 kollidieren


def _part_offset(stem):
    """Track-ID-Versatz je Teil, damit IDs über alle Teile eindeutig sind."""
    m = re.search(r"_(h|s)(\d+)$", stem)
    if not m:
        return 0
    return (int(m.group(2)) - 1) * H2_ID_OFFSET


def _run_post(job, stem):
    """Nachlauf: Track-Stitching + Ballbereinigung (CPU). Fehler brechen die Analyse nicht ab."""
    po = load_settings().get("post") or {}
    cmd = ["python", str(ROOT / "postprocess.py"), stem + "_analysis.jsonl",
           "--id-offset", str(_part_offset(stem)),
           "--gap-sec", str(po.get("gap_sec", 2.5)), "--max-speed", str(po.get("max_speed", 0.12)),
           "--color-max", str(po.get("color_max", 30.0)),
           "--ball-speed", str(po.get("ball_speed", 1.0)), "--ball-gap", str(po.get("ball_gap", 1.2))]
    cal = (matches.get(job.get("match_id")) or {}).get("calibration")
    motion = Path(job["video"]).with_name(Path(job["video"]).stem + "_motion.json")
    context = None
    if cal and motion.is_file():
        context = json.dumps({"calibration": cal, "motion_path": str(motion)})
        cmd.append("--context")
    try:
        r = subprocess.run(cmd, input=context, cwd=str(DATA), text=True, capture_output=True)
        job_log(job, "[post] " + (r.stdout or "").strip().replace("\n", " | "))
        if r.returncode != 0:
            job_log(job, "[post] FEHLER " + (r.stderr or "")[-800:])
            return {}
        return json.loads(Path(stem + "_analysis_post.json").read_text(encoding="utf-8"))
    except Exception as e:
        job_log(job, f"[post] Ausnahme: {e}")
        return {}


def _merge_post(parts):
    """Stitch-/Ball-Statistik über Halbzeiten zusammenfassen."""
    out = {"tracks_before": 0, "tracks_after": 0, "merges": 0, "over_30s_before": 0,
           "over_30s_after": 0, "ball_outliers": 0, "ball_interp": 0, "ball_pct_real": [], "ball_pct_interp": [],
           "pct30_before": [], "pct30_after": [], "pct2m_before": [], "pct2m_after": []}
    any_ = False
    for p in parts:
        st, bl = (p or {}).get("stitch") or {}, (p or {}).get("ball") or {}
        if st:
            any_ = True
            out["tracks_before"] += st["before"]["tracks"]
            out["tracks_after"] += st["after"]["tracks"]
            out["merges"] += st["merges"]
            out["over_30s_before"] += st["before"]["over_30s"]
            out["over_30s_after"] += st["after"]["over_30s"]
            for k, src in (("pct30_before", ("before", "pct_in_30s")), ("pct30_after", ("after", "pct_in_30s")),
                           ("pct2m_before", ("before", "pct_in_2min")), ("pct2m_after", ("after", "pct_in_2min"))):
                v = st.get(src[0], {}).get(src[1])
                if v is not None:
                    out[k].append(v)
        if bl:
            any_ = True
            out["ball_outliers"] += bl.get("outliers_removed", 0)
            out["ball_interp"] += bl.get("interpolated", 0)
            out["ball_pct_real"].append(bl.get("ball_pct_real", 0))
            out["ball_pct_interp"].append(bl.get("ball_pct_with_interp", 0))
    if not any_:
        return {}
    for k in ("ball_pct_real", "ball_pct_interp", "pct30_before", "pct30_after", "pct2m_before", "pct2m_after"):
        out[k] = round(sum(out[k]) / len(out[k])) if out[k] else None
    return out


def _run_events(stem, top):
    ev = subprocess.run(["python", str(ROOT / "events.py"), stem + "_analysis.jsonl", "--top", str(top)],
                        cwd=str(DATA), text=True, capture_output=True)
    if ev.returncode != 0:
        raise RuntimeError((ev.stderr or ev.stdout or "events.py fehlgeschlagen").strip())
    return json.loads(Path(stem + "_analysis_highlights.json").read_text(encoding="utf-8"))


def _run_actions(stem, job, base, use_teams=True):
    """Spielkontext für die CPU-Auswertung, auch bei segmentierten Analysen."""
    match = matches.get(job.get("match_id")) or {}
    context = {"side_home": match.get("side_home")}
    if use_teams and Path(stem + "_analysis_teams.json").is_file():
        context["teams_path"] = stem + "_analysis_teams.json"
    motion = Path(base + "_motion.json")
    if motion.is_file() and match.get("calibration"):
        context.update(calibration=match["calibration"], motion_path=str(motion))
    marks = match.get("marks") or job.get("marks") or {}
    fps = match.get("fps") or job.get("fps") or 25
    if marks.get("ht_start") is not None and marks.get("ht_end") is not None:
        context["pause"] = [marks["ht_start"]/fps, marks["ht_end"]/fps]
    ev = subprocess.run(["python", str(ROOT / "actions.py"), stem + "_analysis.jsonl", "--context"],
                        input=json.dumps(context), cwd=str(DATA), text=True, capture_output=True)
    if ev.returncode:
        raise RuntimeError((ev.stderr or ev.stdout or "actions.py fehlgeschlagen")[-1000:])
    result = json.loads(Path(stem + "_analysis_actions.json").read_text(encoding="utf-8"))
    job_log(job, "[Aktionen] Koordinaten: " + result["coordinates"]
            + " | Teamprüfung: " + str(result["team_check"]))
    return result


def _run_teams(stem, team_colors):
    """Team-Zuordnung über Trikotfarbe (CPU). Nutzt die gepickten Referenzfarben,
    sonst 2-Means-Vorschlag. Fehler brechen die Analyse nicht ab."""
    try:
        ref = stem + "_teamref.json"
        Path(ref).write_text(json.dumps(team_colors or {}), encoding="utf-8")
        ev = subprocess.run(["python", str(ROOT / "teams.py"), stem + "_analysis.jsonl", "--ref", ref],
                            cwd=str(DATA), text=True, capture_output=True)
        if ev.returncode != 0:
            return {}
        return json.loads(Path(stem + "_analysis_teams.json").read_text(encoding="utf-8"))
    except Exception:
        return {}


def _match_colors(job):
    return (matches.get(job.get("match_id")) or {}).get("team_colors") or {}


def _parallel(tasks, job):
    for part, gpu, slot in tasks:
        job["_prog"][slot], job["_fps"][slot], job["_eta"][slot] = 0.0, 0.0, ""
        job["_label"][slot] = f"{part['label']} · GPU {gpu}" if part.get("label") else f"GPU {gpu}"
    res, threads = {}, []
    for part, gpu, slot in tasks:
        t = threading.Thread(target=lambda h=part, g=gpu, s=slot: res.__setitem__(s, _run_tracker(job, h, g, s)))
        t.start()
        threads.append(t)
    while any(t.is_alive() for t in threads):
        vals = list(job["_prog"].values())
        job["progress"] = min(80.0, (sum(vals) / len(vals)) * 0.8)
        now = time.time()
        if job.get("status") == "paused":          # Pause zählt nicht als Hänger
            for slot in job["_alive"]:
                job["_alive"][slot] = now
        _watchdog_check(job, now)
        time.sleep(0.5)
    for t in threads:
        t.join()
    return res


def save_job_meta(job, status=None):
    stem = Path(job["video"]).stem
    store.put_row("jobs", job["id"], {
        "id": job["id"], "stem": stem, "players": job.get("players") or {}, "rejected": job.get("rejected") or {},
        "model": job.get("model", ""), "players_per_team": job.get("players_per_team", 0),
        "fps_step": job.get("fps_step", 1), "imgsz": job.get("imgsz", 1280),
        "preset": job.get("preset", ""), "split": job.get("split", False),
        "match_id": job.get("match_id", ""), "started_by": job.get("started_by", ""),
        "tracker": job.get("tracker", ""), "track_buffer": job.get("track_buffer"),
        "ball_crop": job.get("ball_crop", False), "ball_model": job.get("ball_model", ""),
        "top": job.get("top", 12), "created": job.get("created"),
        "status": status or job.get("status", ""), "error": job.get("error"),
        "filename": job.get("filename", ""), "fps": job.get("fps"), "total": job.get("total"),
        "parts": job.get("parts"), "streams": job.get("streams"),
        "width": job.get("width"), "height": job.get("height"),
    })


def preview_loop(job, stem):
    """Während der Analyse periodisch die bisher erkannten Highlights ermitteln (Live-Vorschau)."""
    while job.get("status") == "running":
        time.sleep(10)
        try:
            parts = [(pt.get("half"), stem + pt["suf"]) for pt in job_parts(job)]
            hls = []
            for half, f in parts:
                if not Path(f + "_analysis.jsonl").exists():
                    continue
                ev = subprocess.run(["python", str(ROOT / "events.py"), f + "_analysis.jsonl", "--top", "20"],
                                    cwd=str(DATA), text=True, capture_output=True)
                if ev.returncode != 0:
                    continue
                d = json.loads(Path(f + "_analysis_highlights.json").read_text(encoding="utf-8"))
                for it in d.get("highlights", []):
                    if half:
                        it["half"] = half
                    hls.append(it)
            hls.sort(key=lambda x: x.get("peak", 0))
            job["preview"] = hls
        except Exception:
            pass


def _half_of(job, t):
    """Halbzeit eines Zeitpunkts aus den Spiel-Marken (für Teil-Läufe, die die Pause enthalten)."""
    mk, fps = job.get("marks") or {}, job.get("fps") or 25.0
    hs, he = mk.get("ht_start"), mk.get("ht_end")
    if hs is None or he is None:
        return None
    return 1 if t * fps < hs else 2


def _refresh_actions(job, stem, parts, missing_teams=()):
    """Erstlauf und erneute Auswertung nach dem Kamera-Ausgleich."""
    acts, counts = [], {}
    for pt in parts:
        ps = stem + pt["suf"]
        a = _run_actions(ps, job, stem, ps not in missing_teams)
        for it in a.get("actions", []):
            h = pt.get("half") or _half_of(job, it.get("t", 0))
            if h:
                it["half"] = h
            acts.append(it)
        for k, v in a.get("counts", {}).items():
            counts[k] = counts.get(k, 0) + v
    acts.sort(key=lambda x: x.get("t", 0))
    job["actions"], job["action_counts"] = acts, counts


def _collect_results(job, stem, parts):
    """Events/Aktionen/Teams je Teil rechnen und zusammenführen."""
    hls = []
    missing_teams = set()
    tmap, tcounts, tmode = {}, {}, "leer"
    ball_pcts = []
    for pt in parts:
        ps = stem + pt["suf"]
        d = _run_events(ps, job["top"])
        if d.get("ball_pct") is not None:
            ball_pcts.append(d["ball_pct"])
        for it in d.get("highlights", []):
            h = pt.get("half") or _half_of(job, it.get("peak", 0))
            if h:
                it["half"] = h
            hls.append(it)
        tr = _run_teams(ps, _match_colors(job))
        if not tr:
            missing_teams.add(ps)
            job_log(job, "[Aktionen] Keine Teamdaten für " + Path(ps).name)
        tmap.update(tr.get("tracks", {}))
        for k, v in tr.get("counts", {}).items():
            tcounts[k] = tcounts.get(k, 0) + v
        tmode = tr.get("mode", tmode)
    hls.sort(key=lambda x: -x.get("score", 0))
    for i, it in enumerate(hls, 1):
        it["rank"] = i
    try:
        _refresh_actions(job, stem, parts, missing_teams)
    except Exception as exc:
        if job.get("status") == "done":
            raise
        job_log(job, f"[Aktionen] Fehler bei der Erkennung: {exc}")
        job["actions"], job["action_counts"] = [], {}
    job["highlights"] = hls
    job["ball_pct"] = round(sum(ball_pcts) / len(ball_pcts)) if ball_pcts else None
    job["teams"], job["team_counts"], job["team_mode"] = tmap, tcounts, tmode


def run_job(job):
    stem = str(Path(job["video"]).with_suffix(""))
    job["_prog"], job["_fps"], job["_eta"], job["_label"], job["_procs"] = {}, {}, {}, {}, {}
    job["_alive"], job["_stalled"], job["preview"] = {}, {}, []
    job["_watchdog_sec"] = float(load_settings().get("watchdog_min") or 0) * 60
    # Streams: "auto" = alle gerade freien GPU-Streams (mind. 1), sonst feste Zahl
    want = job.get("streams") or "auto"
    if want == "auto":
        gpus = acquire_slots_auto()
    else:
        gpus = acquire_slots(int(want))              # wartet, bis so viele Streams frei sind
    if job.get("status") == "cancelled":             # in der Wartezeit abgebrochen
        release_slots(gpus)
        return
    n = len(gpus)
    if n > 1 and (job.get("total") or 0) < n * 30 * 60:   # weniger als 1 min Video je Stream lohnt nicht
        n = max(1, (job.get("total") or 0) // (30 * 60))
        release_slots(gpus[n:])
        gpus = gpus[:n]
    parts = make_parts(n)
    job["parts"], job["gpu_id"] = parts, gpus[0]
    job["gpu_id2"] = gpus[1] if len(gpus) > 1 else gpus[0]
    try:
        save_job_meta(job, "running")
        threading.Thread(target=preview_loop, args=(job, stem), daemon=True).start()
        job["status"] = "running"
        job["stage"] = (f"Analysiere: {n} Streams parallel auf {len(set(gpus))} GPU(s)" if n > 1
                        else "Analysiere: Tracking (GPU)")
        job_log(job, f"{n} Stream(s) auf GPUs {gpus}")
        tasks = [(pt, g, pt["suf"] or "h1") for pt, g in zip(parts, gpus)]
        res = _parallel(tasks, job)
        if job.get("status") == "cancelled":
            raise RuntimeError("abgebrochen")
        stalled = [slot for slot, rc in res.items() if rc == WATCHDOG_RC]
        if stalled:
            # einmaliger Neustart nur der hängenden Streams (GPU-Treiber-Hänger sind meist einmalig)
            job_log(job, f"Watchdog: Streams {stalled} werden einmal neu gestartet")
            job["stage"] = "Analysiere: hängende Streams neu gestartet (Watchdog)"
            job["_stalled"] = {}
            retry = _parallel([t for t in tasks if t[2] in stalled], job)
            res.update(retry)
            if any(rc == WATCHDOG_RC for rc in retry.values()):
                raise RuntimeError("Tracker hing erneut ohne Fortschritt (Watchdog) — GPU/Treiber prüfen, "
                                   "siehe Job-Log.")
        if any(rc != 0 for rc in res.values()):
            raise RuntimeError("Analyse (tracker_core) fehlgeschlagen — siehe Job-Log.")
        job["stage"], job["progress"] = "Tracks zusammenführen", 82.0
        job["post"] = _merge_post([_run_post(job, stem + pt["suf"]) for pt in parts])
        job["stage"], job["progress"] = "Highlights filtern", 85.0
        _collect_results(job, stem, parts)
        job["progress"], job["stage"], job["status"] = 100.0, "Fertig", "done"
        save_job_meta(job, "done")
    except Exception as e:
        if job.get("status") == "cancelled":
            job["stage"], job["error"] = "Abgebrochen", None
            save_job_meta(job, "cancelled")
        else:
            job["status"], job["error"] = "error", str(e)
            job_log(job, f"FEHLER: {e}")
            save_job_meta(job, "error")
    finally:
        release_slots(gpus)
    # Kamerabewegungs-Ausgleich automatisch nachgelagert (CPU, GPU-Slot ist frei)
    if job.get("status") == "done" and job.get("match_id") in matches:
        from persist import _start_motion   # (persist baut auf engine auf)
        _start_motion(job["match_id"])
    if job.get("status") in ("done", "error"):
        threading.Thread(target=notify_job, args=(job,), daemon=True).start()


def worker():
    while True:
        prio, seq, token, jid = jobq.get()
        try:
            job = jobs.get(jid)
            if not job or job.get("_qtoken") != token:      # veraltetes Ticket (vorgezogen/gelöscht)
                continue
            if job.get("status") != "queued":                 # z. B. abgebrochen
                continue
            run_job(job)
        finally:
            jobq.task_done()


def cancel_job(job):
    """Wartenden Job aus der Reihe nehmen bzw. laufenden Tracker-Prozess beenden."""
    st = job.get("status")
    if st == "queued":
        job["status"], job["stage"] = "cancelled", "Abgebrochen"
        save_job_meta(job, "cancelled")
        return True
    if st in ("running", "paused"):
        job["status"], job["stage"] = "cancelled", "Abgebrochen"
        _signal_job(job, signal.SIGCONT)
        _signal_job(job, signal.SIGTERM)
        return True
    return False


def restart_job(job):
    """Unterbrochenen/fehlgeschlagenen/abgebrochenen Job von vorn in die Reihe stellen."""
    stem = str(Path(job["video"]).with_suffix(""))
    for p in Path(stem).parent.glob(Path(stem).name + "*_analysis*.jsonl"):
        try:
            p.unlink()
        except OSError:
            pass
    job.pop("parts", None)
    job.update(progress=0.0, error=None, highlights=[], actions=[], action_counts={},
               teams={}, team_counts={}, team_mode="leer", post={}, preview=[])
    job["created"] = time.time()
    job_log(job, "neu gestartet")
    enqueue(job)


def notify_job(job):
    """E-Mail an den Starter, wenn eine Analyse fertig oder gescheitert ist (SMTP in den Einstellungen)."""
    try:
        st = load_settings().get("smtp") or {}
        if not st.get("host"):
            return
        users = load_users()
        to = (users.get(job.get("started_by") or "") or {}).get("email")
        if not to:
            return
        m = matches.get(job.get("match_id")) or {}
        name = f"{m.get('home', '?')} vs {m.get('away', '?')}"
        if job.get("status") == "done":
            subj, body = f"Analyse fertig: {name}", f"Die Analyse '{job_label(job)}' von {name} ist fertig."
        else:
            subj, body = f"Analyse fehlgeschlagen: {name}", f"Die Analyse von {name} ist fehlgeschlagen: {job.get('error')}"
        from auth import verein_url
        base = verein_url(m.get("verein")) or (("https://" + base_domain()) if base_domain() else "")
        if base:
            body += f"\n\n{base}/job/{job['id']}"
        send_mail(to, subj, body)
    except Exception as e:
        job_log(job, f"[mail] {e}")


def send_mail(to, subject, body):
    st = load_settings().get("smtp") or {}
    if not st.get("host"):
        raise RuntimeError("Kein SMTP-Server eingestellt.")
    msg = EmailMessage()
    msg["From"] = st.get("from") or st.get("user") or "fussballanalyse@localhost"
    msg["To"] = to
    msg["Subject"] = subject
    msg.set_content(body)
    port = int(st.get("port") or 587)
    if port == 465:
        srv = smtplib.SMTP_SSL(st["host"], port, timeout=20)
    else:
        srv = smtplib.SMTP(st["host"], port, timeout=20)
        if st.get("tls", True):
            srv.starttls()
    try:
        if st.get("user"):
            srv.login(st["user"], st.get("password") or "")
        srv.send_message(msg)
    finally:
        srv.quit()


for _ in range(TOTAL_SLOTS):            # so viele Worker wie Streams -> echte Parallelität
    threading.Thread(target=worker, daemon=True).start()


def _signal_job(job, sig):
    for proc in job.get("_procs", {}).values():
        if proc and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), sig)
            except (ProcessLookupError, OSError):
                pass


def _cleanup_clips(max_age_sec=3600):
    cdir = DATA / "clips"
    if not cdir.exists():
        return
    now = time.time()
    for p in (list(cdir.glob("*.mp4")) + list(cdir.glob("frame_*.png"))
              + list(cdir.glob("label_*.png"))):
        try:
            if now - p.stat().st_mtime > max_age_sec:
                p.unlink()
        except OSError:
            pass
