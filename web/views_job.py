"""Analyse-Jobs: Ergebnisseite, APIs, Spieler-Zuordnung mit Vorschlägen, Steuerung (abbrechen/neu starten/vorziehen), Admin-Jobliste."""
import json
import os
import re
import signal
import statistics
import time

from flask import abort, jsonify, redirect, render_template, request, url_for
from pathlib import Path

from core import (send_video, TOTAL_SLOTS, _gpu_cap, app, enqueue, job_label, job_parts, jobs, matches, preset_label, queue_position, sport_cfg)
from auth import (can_run_analysis, _rec_has, audit, can_analyze, can_manage, can_view, cur, has_consent, is_admin, is_manager, load_groups, load_users, require, same_verein, sport_of_match, verein_name)
from engine import (_collect_results, _match_colors, _merge_post, _run_post, _signal_job, cancel_job, job_log_path, restart_job, save_job_meta)
from persist import _analysis_files, _save_players, delete_prefix
from views_match import goal_team, job_quality
from views_report import _METRICS_CACHE, job_metrics
import preview                        # noqa: E402
import actions as actions_mod   # noqa: E402  (Projektroot, sys.path in core)
import events as events_mod   # noqa: E402  (Projektroot, sys.path in core)
import teams as teams_mod   # noqa: E402  (Projektroot, sys.path in core)

# ── Analyse-Ergebnis / Steuerung ─────────────────────────────────────────────
def can_open_job(job):
    """Sehen darf, wer das Spiel sehen darf — Spieler zusätzlich nur, wenn der
    Trainer die Analysen für Spieler freigegeben hat (gilt für Seite UND APIs)."""
    if not can_view(job):
        return False
    mm = matches.get(job.get("match_id"))
    return can_analyze() or bool(mm and mm.get("show_analyses"))


@app.route("/job/<jid>")
def job_page(jid):
    job = jobs.get(jid)
    if not job:
        abort(404)
    require(can_open_job(job))
    mm = matches.get(job.get("match_id"))
    can_rc = _can_rerun(job)
    audit("analyse_view", jid, f"{mm.get('home', '?')} vs {mm.get('away', '?')}" if mm else "", once_per=3600)
    assign_groups = assignable_groups(mm) if (mm and can_manage(mm)) else []
    assignable = [u for grp in assign_groups for u in grp["players"]]
    return render_template("job.html", job=job, match=mm, can_rerun=_can_rerun(job),
                           hl_types=sport_cfg(sport_of_match(mm))["hl"], can_recompute=can_rc,
                           can_manage=(can_manage(mm) if mm else False), assignable=assignable,
                           assign_groups=assign_groups,
                           is_admin=is_admin(), me=cur())


@app.route("/api/job/<jid>")
def api_job(jid):
    job = jobs.get(jid)
    if not job:
        abort(404)
    require(can_open_job(job))
    keys = ("id", "status", "stage", "progress", "highlights", "error", "filename")
    threads = [{"label": job.get("_label", {}).get(s, s),
                "pct": round(job.get("_prog", {}).get(s, 0.0), 1),
                "fps": round(job.get("_fps", {}).get(s, 0.0), 1),
                "eta": job.get("_eta", {}).get(s, "")} for s in job.get("_prog", {})]
    fps = job.get("fps") or 25.0
    mk = job.get("marks") or {}
    marks_sec = {k: round(v / fps, 2) for k, v in mk.items()
                 if k in ("start", "ht_start", "ht_end", "end") and isinstance(v, (int, float))}
    # manuell gesetzte Marker des Spiels (eigene + ggf. fremde) mit in die Analyse ziehen
    mm = matches.get(job.get("match_id")) or {}
    me, owner = cur(), mm.get("owner")
    # Trainer/Manager/Admin sehen alle Marker; Spieler nur die eigenen
    can_e = can_analyze() or me == owner
    user_hl = []
    for u, lst in (mm.get("user_highlights") or {}).items():
        if u != me and not can_e:
            continue
        for h in lst:
            user_hl.append({"t": h["t"], "type": h["type"], "user": u, "mine": u == me,
                            "team": goal_team(mm, h["t"], h["type"]), "note": h.get("note", "")})
    user_hl.sort(key=lambda h: h["t"])
    return jsonify({k: job[k] for k in keys} |
                   {"ball_pct": job.get("ball_pct"), "threads": threads,
                    "model": job.get("model"), "marks": marks_sec, "user_hl": user_hl,
                    "preset": preset_label(job.get("preset") or ""),
                    "actions": job.get("actions", []), "action_counts": job.get("action_counts", {}),
                    "team_counts": job.get("team_counts", {}), "team_mode": job.get("team_mode", ""),
                    "team_colors": _match_colors(job),
                    "post": job.get("post") or {}, "quality": job_quality(job, mm),
                    "players": job.get("players") or {},
                    "queue_pos": queue_position(job), "preview": job.get("preview", [])})


@app.route("/api/tracks/<jid>")
def api_tracks(jid):
    job = jobs.get(jid)
    if not job:
        abort(404)
    require(can_open_job(job))
    _, files = _analysis_files(job)
    frames = []
    for fp in files:
        p = Path(fp)
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            d = json.loads(ln)
            if d.get("type") != "meta":
                frames.append(d)
    frames.sort(key=lambda x: x["t"])
    step = max(1, len(frames) // 4000)
    return jsonify({"width": job["width"], "height": job["height"], "frames": frames[::step],
                    "teams": job.get("teams", {}), "team_colors": _match_colors(job),
                    "players": job.get("players") or {}})


@app.route("/video/<jid>")
def video(jid):
    job = jobs.get(jid)
    if not job:
        abort(404)
    require(can_open_job(job))
    audit("video_view", job.get("match_id") or jid, "Analyse-Video", once_per=3600)
    m = matches.get(job.get("match_id")) or {}
    want_orig = bool(request.args.get("orig")) and is_admin()
    jv = Path(job["video"])
    # Wiedergabe-Fassung des Spiels, wenn sie zum Analyse-Video passt (Hardlink = dieselbe Datei)
    # oder das Analyse-Video schon gelöscht wurde
    if m and preview.has_preview(m) and not want_orig:
        try:
            same = not jv.exists() or (m.get("video") and os.path.samefile(jv, m["video"]))
        except OSError:
            same = False
        if same:
            return send_video(m["preview"])
    if not jv.exists():
        if m.get("video") and Path(m["video"]).exists():
            return send_video(m["video"])
        abort(404)
    return send_video(job["video"])


@app.route("/pause/<jid>", methods=["POST"])
def pause(jid):
    job = jobs.get(jid)
    if job and can_view(job) and job.get("status") == "running":
        _signal_job(job, signal.SIGSTOP)
        job["status"], job["stage"] = "paused", "Pausiert"
    return ("", 204)


@app.route("/resume/<jid>", methods=["POST"])
def resume(jid):
    job = jobs.get(jid)
    if job and can_view(job) and job.get("status") == "paused":
        _signal_job(job, signal.SIGCONT)
        job["status"], job["stage"] = "running", "Analysiere: läuft weiter"
    return ("", 204)


@app.route("/job/<jid>/delete", methods=["POST"])
def job_delete(jid):
    job = jobs.get(jid)
    if not job:
        return redirect(url_for("index"))
    require(is_admin() or cur() == job.get("owner") or cur() == job.get("started_by"))
    mid = job.get("match_id")
    if job.get("status") in ("queued", "running", "paused"):
        cancel_job(job)
        time.sleep(0.5)
    jobs.pop(jid, None)
    _METRICS_CACHE.pop(jid, None)
    audit("analyse_delete", jid)
    delete_prefix(jid)
    return redirect(url_for("match_page", mid=mid) if mid in matches else url_for("index"))


def _recompute_cpu(job):
    """Nur den CPU-Teil neu rechnen: Stitching/Ball (post), Highlights (events),
    Pässe/Schüsse (actions), Teams. Nutzt die vorhandene Tracking-JSONL, keine GPU."""
    stem = str(Path(job["video"]).with_suffix(""))
    parts = job_parts(job)
    job["post"] = _merge_post([_run_post(job, stem + pt["suf"]) for pt in parts])
    _collect_results(job, stem, parts)
    _METRICS_CACHE.pop(job["id"], None)
    _TRACK_INDEX.pop(job["id"], None)


@app.route("/job/<jid>/recompute", methods=["POST"])
def job_recompute(jid):
    job = jobs.get(jid)
    if not job:
        abort(404)
    require(_can_rerun(job))
    if not _analysis_files(job)[1]:
        return jsonify(error="Keine Tracking-Daten mehr vorhanden — bitte neu analysieren."), 400
    try:
        _recompute_cpu(job)
    except Exception as e:
        return jsonify(error=str(e)), 500
    return jsonify(ok=True)


# ── Spieler <-> Track (Namen an verfolgte Spieler hängen) ────────────────────
def assignable_players(mm):
    """Wer darf einem Track zugeordnet werden: genau die Spieler der Gruppen, für die
    das Spiel freigegeben ist (+ einzeln freigegebene Spieler), nur mit Einwilligung.
    Keine Freigabe = keine Zuordnung — die Freigabe ist die bewusste Entscheidung,
    wessen Daten mit diesem Spiel verknüpft werden."""
    return [u for grp in assignable_groups(mm) for u in grp["players"]]


def assignable_groups(mm):
    """Wie assignable_players, aber gruppiert nach Herkunft (für die Auswahl im Overlay):
    [{"label": "D2 - 2026", "players": [...]}, {"label": "einzeln freigegeben", ...}, ...]"""
    users = load_users()
    g = load_groups()

    def ok(u):
        rec = users.get(u) or {}
        return (rec.get("verein") == mm.get("verein") and _rec_has(rec, "spieler") and has_consent(u, users))

    out, seen = [], set()
    for gid in (mm.get("shared_groups") or []):
        grp = g.get(gid) if isinstance(gid, str) else None
        if grp and grp.get("verein") == mm.get("verein"):
            pl = sorted(u for u in (grp.get("players") or []) if ok(u) and u not in seen)
            if pl:
                out.append({"label": grp.get("name") or "Gruppe", "players": pl})
                seen.update(pl)
    single = sorted(u for u in (mm.get("shared") or []) if ok(u) and u not in seen)
    if single:
        out.append({"label": "einzeln freigegeben", "players": single})
        seen.update(single)
    return out


@app.route("/job/<jid>/players", methods=["GET", "POST"])
def job_players(jid):
    """GET: Zuordnung Track-ID -> Spieler. POST: setzen/entfernen (nur Trainer/Verwalter,
    nur Spieler des eigenen Vereins mit Einwilligung — Gastspieler bleiben anonym)."""
    job = jobs.get(jid)
    if not job:
        abort(404)
    mm = matches.get(job.get("match_id"))
    if not mm:
        abort(404)
    if request.method == "GET":
        require(can_open_job(job))
        return jsonify(players=job.get("players") or {})
    require(can_manage(mm))
    tid = str(request.form.get("track", "")).strip()
    if not re.fullmatch(r"-?\d+", tid):
        abort(400)
    user = (request.form.get("user") or "").strip()
    pl = job.setdefault("players", {})
    if not user:
        pl.pop(tid, None)
    else:
        users = load_users()
        rec = users.get(user)
        if not rec or rec.get("verein") != mm.get("verein") or not _rec_has(rec, "spieler"):
            abort(400, "Nur Spieler des eigenen Vereins.")
        if not has_consent(user, users):
            abort(403, "Keine Einwilligung — Zuordnung nicht erlaubt.")
        if user not in assignable_players(mm):
            abort(400, "Spieler gehört zu keiner Gruppe, für die dieses Spiel freigegeben ist.")
        # ein Spieler kann in einer Analyse mehrere Tracks haben (Fragmente), ein Track nur einen Spieler
        pl[tid] = {"user": user, "by": cur(), "ts": round(time.time())}
        audit("player_assign", jid, f"Track {tid} -> {user}")
    _save_players(job)
    _METRICS_CACHE.pop(jid, None)
    return jsonify(ok=True, players=pl)


@app.route("/api/scenes/<jid>")
def api_scenes(jid):
    """„Meine Szenen": Ballbesitz-Abschnitte + Aktionen der Tracks eines Spielers.
    Spieler sehen nur sich selbst; Trainer/Verwalter jeden zugeordneten Spieler."""
    job = jobs.get(jid)
    if not job:
        abort(404)
    require(can_open_job(job))
    mm = matches.get(job.get("match_id")) or {}
    who = (request.args.get("user") or cur()).strip()
    if who != cur() and not can_manage(mm):
        abort(403)
    tids = {int(t) for t, r in (job.get("players") or {}).items() if r.get("user") == who}
    if not tids:
        return jsonify(user=who, tracks=[], scenes=[], actions=[], stats={})
    stem, files = _analysis_files(job)
    frames, w = [], float(job.get("width") or 1920)
    for fp in files:
        try:
            meta, fr = actions_mod.load(fp)
            frames += fr
        except Exception:
            continue
    frames.sort(key=lambda x: x.get("t", 0))
    segs = [sg for sg in actions_mod.possession_segments(frames, w)
            if sg["owner"] in tids and (sg["t1"] - sg["t0"] >= 0.4 or sg["n"] >= 3)]
    # dicht aufeinanderfolgende Besitzabschnitte zu Szenen verschmelzen
    scenes = []
    for sg in segs:
        if scenes and sg["t0"] - scenes[-1]["t1"] <= 4.0:
            scenes[-1]["t1"] = sg["t1"]
            scenes[-1]["n"] += 1
        else:
            scenes.append({"t0": round(sg["t0"], 1), "t1": round(sg["t1"], 1), "n": 1})
    acts = [a for a in (job.get("actions") or []) if a.get("from") in tids or a.get("to") in tids]
    # Sichtbarkeitsminuten + (falls Metern) Laufleistung
    seen = {}
    for fr in frames:
        for pp in fr.get("p") or []:
            if int(pp[0]) in tids:
                seen[int(pp[0])] = seen.get(int(pp[0]), 0) + 1
    dt = ((frames[-1]["t"] - frames[0]["t"]) / max(1, len(frames) - 1)) if len(frames) > 1 else 0
    stats = {"minuten_im_bild": round(sum(seen.values()) * dt / 60, 1), "ballkontakte": len(segs),
             "paesse_gespielt": sum(1 for a in acts if a.get("from") in tids and "Pass" in a.get("type", "")),
             "paesse_erhalten": sum(1 for a in acts if a.get("to") in tids and "Pass" in a.get("type", ""))}
    metr = job_metrics(job, mm)
    if metr:
        mine = [metr["tracks"][str(t)] for t in tids if str(t) in metr.get("tracks", {})]
        if mine:
            stats["distanz_m"] = round(sum(x["distance_m"] for x in mine))
            stats["top_kmh"] = max(x["top_kmh"] for x in mine)
            stats["sprints"] = sum(x["sprints"] for x in mine)
    return jsonify(user=who, tracks=sorted(tids), scenes=scenes, actions=acts, stats=stats)


# ── Zuordnung mit Vorschlägen: welche Fragmente setzen einen Spieler fort? ─────
_TRACK_INDEX = {}    # jid -> (signature, {tid: {...}})


def _track_index(job):
    """Kompakter Index je Track: Zeitfenster, Anfang/Ende (Position + kurze Spur),
    Median-Trikotfarbe. Gecacht je Stand der Analyse-Dateien."""
    stem, files = _analysis_files(job)
    sig = tuple(Path(f).stat().st_mtime for f in files)
    cached = _TRACK_INDEX.get(job["id"])
    if cached and cached[0] == sig:
        return cached[1]
    idx = {}
    cols = {}
    for fp in files:
        try:
            _, frames = events_mod.load(fp)
        except Exception:
            continue
        for fr in frames:
            t = fr.get("t", 0)
            for pp in fr.get("p") or []:
                tid = int(pp[0])
                if tid < 0:
                    continue
                d = idx.get(tid)
                if d is None:
                    d = idx[tid] = {"t0": t, "t1": t, "n": 0, "head": [], "tail": []}
                d["t1"] = t
                d["n"] += 1
                pt = (t, float(pp[1]), float(pp[2]))
                if len(d["head"]) < 12:
                    d["head"].append(pt)
                d["tail"].append(pt)
                if len(d["tail"]) > 12:
                    d["tail"].pop(0)
            for c in fr.get("c") or []:
                if len(c) >= 4:
                    cols.setdefault(int(c[0]), []).append(c[1:4])
    for tid, d in idx.items():
        cl = cols.get(tid) or []
        d["lab"] = teams_mod.rgb_to_lab([statistics.median(x[i] for x in cl) for i in range(3)]) if len(cl) >= 3 else None
        d["x0"], d["y0"] = d["head"][0][1], d["head"][0][2]
        d["x1"], d["y1"] = d["tail"][-1][1], d["tail"][-1][2]
    _TRACK_INDEX[job["id"]] = (sig, idx)
    return idx


def _vel(pts):
    if len(pts) < 2:
        return 0.0, 0.0
    dt = pts[-1][0] - pts[0][0]
    if dt <= 0:
        return 0.0, 0.0
    return (pts[-1][1] - pts[0][1]) / dt, (pts[-1][2] - pts[0][2]) / dt


def suggest_tracks(job, user, max_gap=8.0, limit=8):
    """Fragmente, die die bereits zugeordneten Tracks eines Spielers wahrscheinlich
    fortsetzen (danach) oder ihnen vorausgehen (davor). Lockerere Schwellen als das
    automatische Stitching — hier bestätigt ein Mensch."""
    idx = _track_index(job)
    pl = job.get("players") or {}
    mine = {int(t) for t, r in pl.items() if r.get("user") == user and int(t) in idx}
    if not mine:
        return []
    taken = {int(t) for t in pl}                       # irgendwem zugeordnet
    rejected = {int(t) for t, us in (job.get("rejected") or {}).items() if user in us}
    w = float(job.get("width") or 1920)
    out = {}
    for a in mine:
        A = idx[a]
        for direction in ("nach", "vor"):
            vx, vy = _vel(A["tail"] if direction == "nach" else A["head"])
            vmax = 0.2 * w
            vn = (vx * vx + vy * vy) ** 0.5
            if vn > vmax:
                vx, vy = vx / vn * vmax, vy / vn * vmax
            for b, B in idx.items():
                if b in taken or b in rejected or b in out or B["n"] < 4:
                    continue
                if direction == "nach":
                    gap = B["t0"] - A["t1"]
                    px, py = A["x1"] + vx * min(gap, 1.0), A["y1"] + vy * min(gap, 1.0)
                    bx, by = B["x0"], B["y0"]
                else:
                    gap = A["t0"] - B["t1"]
                    px, py = A["x0"] - vx * min(gap, 1.0), A["y0"] - vy * min(gap, 1.0)
                    bx, by = B["x1"], B["y1"]
                if gap <= 0 or gap > max_gap:
                    continue
                dist = ((px - bx) ** 2 + (py - by) ** 2) ** 0.5 / w
                allowed = 0.05 + 0.2 * gap
                if dist > allowed:
                    continue
                ccost = 0.0
                if A["lab"] is not None and B["lab"] is not None:
                    cd = teams_mod.lab_dist(A["lab"], B["lab"])
                    if cd > 45:
                        continue
                    ccost = cd / 45
                cost = 0.5 * dist / allowed + 0.25 * gap / max_gap + 0.25 * ccost
                out[b] = {"track": b, "from": a, "dir": direction, "gap": round(gap, 1), "cost": round(cost, 3),
                          "t0": round(B["t0"], 1), "t1": round(B["t1"], 1), "dur": round(B["t1"] - B["t0"], 1),
                          "x": int(B["x0"]), "y": int(B["y0"])}
    res = sorted(out.values(), key=lambda r: r["cost"])[:limit]
    res.sort(key=lambda r: r["t0"])
    return res


def coverage(job, m, user):
    """Welche Spielzeit ist für den Spieler schon durch Tracks abgedeckt — und wo sind Lücken?"""
    idx = _track_index(job)
    pl = job.get("players") or {}
    iv = sorted((idx[int(t)]["t0"], idx[int(t)]["t1"]) for t, r in pl.items()
                if r.get("user") == user and int(t) in idx)
    merged = []
    for a, b in iv:
        if merged and a - merged[-1][1] <= 3.0:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    fps = (m or {}).get("fps") or 25.0
    mk = (m or {}).get("marks") or {}
    t0 = (mk.get("start") or 0) / fps
    t1 = (mk.get("end") if mk.get("end") is not None else (job.get("total") or 0)) / fps
    hs, he = mk.get("ht_start"), mk.get("ht_end")
    pause = (hs / fps, he / fps) if (hs is not None and he is not None) else None
    gaps, cur_t = [], t0
    for a, b in merged:
        if a - cur_t >= 10:
            gaps.append([round(cur_t, 1), round(a, 1)])
        cur_t = max(cur_t, b)
    if t1 - cur_t >= 10:
        gaps.append([round(cur_t, 1), round(t1, 1)])
    if pause:                                  # Halbzeitpause ist keine Lücke
        gaps = [g for g in gaps if not (g[0] >= pause[0] - 1 and g[1] <= pause[1] + 1)]
    covered = sum(b - a for a, b in merged)
    return {"t0": round(t0, 1), "t1": round(t1, 1), "pause": pause,
            "covered": [[round(a, 1), round(b, 1)] for a, b in merged],
            "gaps": gaps, "covered_pct": round(100 * covered / (t1 - t0)) if t1 > t0 else 0}


@app.route("/job/<jid>/suggest")
def job_suggest(jid):
    job = jobs.get(jid)
    if not job:
        abort(404)
    mm = matches.get(job.get("match_id")) or {}
    require(can_manage(mm))
    user = (request.args.get("user") or "").strip()
    if not user:
        abort(400)
    return jsonify(user=user, suggestions=suggest_tracks(job, user), coverage=coverage(job, mm, user))


@app.route("/job/<jid>/reject", methods=["POST"])
def job_reject(jid):
    """Vorschlag ablehnen: dieser Track ist NICHT dieser Spieler (wird nicht erneut vorgeschlagen)."""
    job = jobs.get(jid)
    if not job:
        abort(404)
    mm = matches.get(job.get("match_id")) or {}
    require(can_manage(mm))
    tid = str(request.form.get("track", "")).strip()
    user = (request.form.get("user") or "").strip()
    if not re.fullmatch(r"-?\d+", tid) or not user:
        abort(400)
    rj = job.setdefault("rejected", {})
    lst = rj.setdefault(tid, [])
    if user not in lst:
        lst.append(user)
    save_job_meta(job)
    return jsonify(ok=True)


# ── Job-Steuerung (Betrieb) ───────────────────────────────────────────────────
def _can_control(job):
    return is_admin() or cur() == job.get("owner") or cur() == job.get("started_by") \
        or (is_manager() and same_verein(matches.get(job.get("match_id")) or {}))


def _can_rerun(job):
    """Neu starten / neu berechnen = GPU-Zeit: nur mit Analyse-Recht am Spiel."""
    mm = matches.get(job.get("match_id")) or {}
    return _can_control(job) and can_run_analysis(mm)


@app.route("/job/<jid>/cancel", methods=["POST"])
def job_cancel(jid):
    job = jobs.get(jid)
    if not job:
        abort(404)
    require(_can_control(job))
    ok = cancel_job(job)
    audit("analyse_cancel", jid)
    return jsonify(ok=ok, status=job.get("status"))


@app.route("/job/<jid>/restart", methods=["POST"])
def job_restart(jid):
    job = jobs.get(jid)
    if not job:
        abort(404)
    require(_can_rerun(job))
    if job.get("status") not in ("interrupted", "error", "cancelled"):
        return jsonify(error="Nur unterbrochene, fehlgeschlagene oder abgebrochene Analysen."), 400
    if not Path(job["video"]).exists():
        return jsonify(error="Das Video dieser Analyse ist nicht mehr vorhanden."), 400
    restart_job(job)
    audit("analyse_restart", jid)
    return jsonify(ok=True)


@app.route("/job/<jid>/prioritize", methods=["POST"])
def job_prioritize(jid):
    """Admin: wartenden Job an den Anfang der Warteschlange ziehen."""
    job = jobs.get(jid)
    if not job:
        abort(404)
    require(is_admin())
    if job.get("status") != "queued":
        return jsonify(error="Nur wartende Analysen lassen sich vorziehen."), 400
    enqueue(job, prio=-int(time.time()))     # je später vorgezogen, desto weiter vorn
    audit("analyse_prioritize", jid)
    return jsonify(ok=True)


@app.route("/job/<jid>/log")
def job_log_view(jid):
    job = jobs.get(jid)
    if not job:
        abort(404)
    require(_can_control(job))
    p = Path(job_log_path(job))
    txt = p.read_text(encoding="utf-8")[-200000:] if p.exists() else "(kein Log vorhanden)"
    return app.response_class(txt, mimetype="text/plain; charset=utf-8")


def _job_row(j):
    mm = matches.get(j.get("match_id")) or {}
    return {"jid": j["id"], "mid": j.get("match_id"), "match": f"{mm.get('home', '?')} vs {mm.get('away', '?')}",
            "label": job_label(j), "by": j.get("started_by", ""), "status": j.get("status"),
            "stage": j.get("stage", ""), "progress": round(j.get("progress", 0)),
            "queue": queue_position(j), "created": j.get("created", 0), "error": j.get("error"),
            "verein": verein_name(mm.get("verein")) if mm else "",
            "post": j.get("post") or {}}


@app.route("/admin/jobs")
def admin_jobs():
    """Alle Analysen quer über alle Spiele (Admin global, Manager im Verein)."""
    rows = []
    for j in jobs.values():
        mm = matches.get(j.get("match_id")) or {}
        if not is_admin() and not (is_manager() and same_verein(mm)):
            continue
        rows.append(_job_row(j))
    order = {"running": 0, "paused": 0, "queued": 1, "interrupted": 2, "error": 3, "cancelled": 4, "done": 5}
    rows.sort(key=lambda r: (order.get(r["status"], 9), -(r["created"] or 0)))
    return jsonify(rows=rows[:300], slots={"total": TOTAL_SLOTS, "free": sum(_gpu_cap.values())})
