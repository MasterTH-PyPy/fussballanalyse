"""Spiele: Übersicht, Anlegen, Spielseite, Video/Frames/Clips, Kalibrierung, Highlights, Import, Analyse starten, Freigabe, Löschen."""
import json
import os
import shutil
import subprocess
import time
import uuid

from flask import abort, jsonify, redirect, render_template, request, send_file, url_for
from pathlib import Path
from werkzeug.utils import secure_filename

from core import (send_video, DATA, DEFAULT_SPORT, NUM_GPUS, PRESETS, SLOTS_PER_GPU, SPORTS, TEAMS, TOTAL_SLOTS, app, enqueue, jobs, load_settings, matches, sport_cfg, visible_presets)
from auth import (can_run_analysis, audit, can_analyze, can_manage, can_view, coaches_in_verein, cur, has_consent, is_admin, is_manager, is_staff_user, load_users, load_vereine, my_groups, pitch_dims, players_in_verein, players_of, require, same_verein, sport_of_match, sport_of_vid, verein_of)
from engine import _cleanup_clips, save_job_meta
from persist import delete_match, match_analyses, match_overlay, save_match_meta
import motion as motion_mod           # noqa: E402
import preview                        # noqa: E402
import views_download                 # noqa: E402
import calib as calib_mod   # noqa: E402  (Projektroot, sys.path in core)
import quality as quality_mod   # noqa: E402  (Projektroot, sys.path in core)

# ── Spiele ───────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    visible = [m for m in matches.values() if can_view(m)]
    visible.sort(key=lambda m: (m.get("date") or "", m.get("created") or 0), reverse=True)
    rows = [{"m": m, "n": len(match_analyses(m["id"]))} for m in visible]
    my_sport = sport_of_vid(verein_of(cur()))
    sp = sport_cfg(my_sport)
    # Admin: Verein -> Default-Sport, plus Sport -> Spielformen (für die direkte Umschaltung)
    verein_sports, sports_forms = {}, {}
    if is_admin():
        for vid, v in load_vereine().items():
            verein_sports[vid] = {"name": v.get("name"), "sport": (v.get("sport") or DEFAULT_SPORT)}
        for key, s in SPORTS.items():
            sports_forms[key] = {"name": s["name"], "forms": list(s["forms"]), "default": s["players"]}
    return render_template("index.html", rows=rows, me=cur(),
                           can_analyze=can_analyze(), is_admin=is_admin(),
                           forms=sp["forms"], default_ppt=sp["players"], teams=TEAMS,
                           verein_sports=verein_sports, sports_forms=sports_forms,
                           my_verein=verein_of(cur()), my_sport=my_sport)


@app.route("/analyse")
def analyse_evening():
    """Analyseabend: eigenständige, gruppierte Marker-/Skizzen-Präsentation (nur Staff)."""
    require(can_analyze())
    ver = load_vereine()
    visible = [m for m in matches.values() if can_view(m)]
    visible.sort(key=lambda m: (m.get("date") or "", m.get("created") or 0))
    items, mlist = [], []
    for m in visible:
        mid = m["id"]
        label = f'{m.get("home") or "Heim"} – {m.get("away") or "Gast"}'
        date = m.get("date") or ""
        vid = m.get("verein") or ""
        gids = [g for g in (m.get("shared_groups") or []) if isinstance(g, str)]
        mlist.append({"id": mid, "label": label, "date": date, "groups": gids, "verein": vid})
        # Themen (konsolidierte Marker): Reihenfolge + Titel an den Marker hängen
        tidx = {}
        for pos, tp in enumerate(m.get("topics") or []):
            for it in tp.get("items") or []:
                tidx[(it.get("user"), round(float(it.get("t", 0)), 2), it.get("type"))] = (pos, tp)
        for user, lst in (m.get("user_highlights") or {}).items():
            for h in (lst or []):
                pos, tp = tidx.get((user, round(float(h.get("t", 0)), 2), h.get("type", "")), (None, None))
                items.append({"kind": "marker", "mid": mid, "t": round(float(h.get("t", 0)), 2),
                              "date": date, "mlabel": label, "type": h.get("type", ""),
                              "team": goal_team(m, h.get("t", 0), h.get("type", "")),
                              "note": h.get("note", ""), "by": user,
                              "topic": tp["title"] if tp else "", "topic_note": tp.get("note", "") if tp else "",
                              "topic_pos": pos if tp else -1})
        for user, lst in (m.get("sketches") or {}).items():
            for s in (lst or []):
                if not s.get("id"):
                    continue
                items.append({"kind": "sketch", "mid": mid, "t": round(float(s.get("t", 0)), 2),
                              "date": date, "mlabel": label, "sid": s["id"], "by": user,
                              "url": url_for("sketch_png", mid=mid, sid=s["id"])})
    groups = sorted(({"gid": gid, "name": g.get("name", ""), "verein": g.get("verein", "")}
                     for gid, g in my_groups().items()), key=lambda x: x["name"].lower())
    seen, vlist = set(), []
    for mm in mlist:
        vid = mm["verein"]
        if vid and vid not in seen:
            seen.add(vid)
            vlist.append({"vid": vid, "name": (ver.get(vid) or {}).get("name", "") or vid})
    vlist.sort(key=lambda x: x["name"].lower())
    return render_template("analyse.html", items=items, mlist=mlist, groups=groups,
                           vlist=vlist, me=cur())


@app.route("/match/new", methods=["POST"])
def match_new():
    require(can_analyze())
    mid = uuid.uuid4().hex[:12]
    # Verein des Spiels: Admin darf wählen, alle anderen = eigener Verein
    vid = verein_of(cur())
    if is_admin():
        chosen = request.form.get("verein") or ""
        if chosen in load_vereine():
            vid = chosen
    # Spieltyp: Admin kann ihn direkt setzen (Override), sonst der des Vereins
    msport = None
    if is_admin() and request.form.get("sport") in SPORTS:
        msport = request.form.get("sport")
    sp = sport_cfg(msport or sport_of_vid(vid))
    ppt = int(request.form.get("players_per_team", sp["players"]))
    m = {
        "id": mid,
        "home": request.form.get("home", "").strip() or "Heim",
        "away": request.form.get("away", "").strip() or "Gast",
        "score": request.form.get("score", "").strip(),
        "date": request.form.get("date", "").strip(),
        "time": request.form.get("time", "").strip(),
        "note": request.form.get("note", "").strip(),
        "players_per_team": ppt if ppt in sp["forms"] else sp["players"],
        "team": request.form.get("team", "").strip(),            # Altersklasse / Mannschaft
        "side_home": request.form.get("side_home", "").strip(),  # links|rechts|""
        "video": None, "filename": None, "fps": 0, "total": 0, "width": 0, "height": 0,
        "marks": {}, "user_highlights": {}, "owner": cur(), "shared": [], "created": time.time(),
        "verein": vid, "sport": msport,
    }
    matches[mid] = m
    save_match_meta(m)
    return redirect(url_for("match_page", mid=mid))


@app.route("/match/<mid>")
def match_page(mid):
    m = matches.get(mid)
    if not m:
        abort(404)
    require(can_view(m))
    fps = m.get("fps") or 25.0
    mk = m.get("marks") or {}
    marks_sec = {k: round(v / fps, 2) for k, v in mk.items()
                 if k in ("start", "ht_start", "ht_end", "end") and isinstance(v, (int, float))}
    start_sec = round((mk.get("start") or 0) / fps, 2)
    end_sec = round((mk.get("end") if mk.get("end") is not None else (m.get("total") or 0)) / fps, 2)
    uh = m.get("user_highlights", {})
    can_edit = can_manage(m)   # Admin, Manager (eigener Verein), Owner, freigegebener Trainer
    my_hl = _my_hl_view(m, cur())
    others = ({u: _my_hl_view(m, u) for u, v in uh.items() if u != cur() and v}
              if can_edit else {})
    owner = m.get("owner")
    vv = m.get("verein")
    if is_admin() or (is_manager() and same_verein(m)):   # Admin/Manager: ganzer Verein
        share_players = players_in_verein(vv)
        share_trainers = [t for t in coaches_in_verein(vv) if t != owner]
    else:                                     # Trainer: Spieler/Trainer aus seinen Gruppen
        share_players = players_of(cur())
        share_trainers = [t for t in coaches_in_verein(vv) if t != owner]
    # Gruppen-Freigaben (gid): Gruppen im Verein des Spiels, die der Nutzer freigeben darf
    shared_set = {g for g in (m.get("shared_groups") or []) if isinstance(g, str)}
    share_groups = []
    for gid, grp in my_groups().items():
        if grp.get("verein") != vv:
            continue
        share_groups.append({"val": gid, "label": grp.get("name", ""),
                             "count": len(grp.get("players") or []), "checked": gid in shared_set})
    # Sichtbarkeit für Spieler: Staff (Trainer/Manager/Admin) sieht immer;
    # Spieler nur, wenn der Trainer es je Spiel freigegeben hat
    staff = can_analyze()
    see_analyses = staff or bool(m.get("show_analyses"))
    see_report = staff or bool(m.get("show_report"))
    _users = load_users()
    no_consent = {u for u in share_players if not has_consent(u, _users)}
    return render_template("match.html", m=m, analyses=match_analyses(mid), me=cur(),
                           no_consent=no_consent, preview_status=preview.status(m),
                           can_marks=can_view(m) and (can_analyze() or cur() == m.get("owner")),
                           n_marks=sum(len(v or []) for v in (m.get("user_highlights") or {}).values()),
                           n_topics=len(m.get("topics") or []),
                           server_videos=(_importable_videos() if is_admin() else []),
                           can_edit=can_edit, can_analyze=can_analyze(), can_manage=can_manage(m), can_run=can_run_analysis(m),
                           see_analyses=see_analyses, see_report=see_report, is_admin=is_admin(),
                           msport=sport_of_match(m),
                           sports_forms={k: {"name": s["name"], "forms": list(s["forms"]),
                                             "default": s["players"]} for k, s in SPORTS.items()},
                           forms=sport_cfg(sport_of_match(m))["forms"], teams=TEAMS, num_gpus=NUM_GPUS,
                           total_slots=TOTAL_SLOTS, slots_per_gpu=SLOTS_PER_GPU, marks_sec=marks_sec,
                           streams_setting=load_settings().get("streams") or "auto",
                           preset_list=visible_presets(is_admin()),
                           hl_types=sport_cfg(sport_of_match(m))["hl"], start_sec=start_sec, end_sec=end_sec,
                           my_hl=my_hl, others=others,
                           share_players=share_players, share_groups=share_groups,
                           share_trainers=share_trainers,
                           dl_links=views_download.match_links(m) if can_manage(m) else [],
                           dl_min_pw=views_download.MIN_PW, dl_days=views_download.DAYS)


def match_markers(m):
    return [{"t": h["t"], "type": h["type"], "user": u}
            for u, lst in (m.get("user_highlights") or {}).items() for h in (lst or [])]


def job_quality(job, m):
    """Automatik gegen Trainer-Marker messen (billig, nur fertige Ergebnisse)."""
    if not job or not m or job.get("status") != "done":
        return None
    return quality_mod.evaluate(match_markers(m), job.get("highlights") or [], job.get("actions") or [])


@app.route("/match/<mid>/visibility", methods=["POST"])
def match_visibility(mid):
    """Trainer/Owner/Manager/Admin schaltet je Spiel frei, ob Spieler die Analysen
    bzw. den Technischen Bericht sehen dürfen."""
    m = matches.get(mid)
    if not m:
        abort(404)
    require(can_manage(m))
    which = request.form.get("which")
    if which in ("analyses", "report"):
        m["show_" + which] = bool(request.form.get("on"))
        save_match_meta(m)
    return redirect(url_for("match_page", mid=mid))


@app.route("/match/<mid>/video")
def match_video(mid):
    m = matches.get(mid)
    if not m or not m.get("video"):
        abort(404)
    require(can_view(m))
    audit("video_view", mid, f"{m.get('home')} vs {m.get('away')}", once_per=3600)
    src = preview.playback_source(m, want_orig=bool(request.args.get("orig")) and is_admin())
    return send_video(src)


@app.route("/match/<mid>/preview_status")
def match_preview_status(mid):
    m = matches.get(mid)
    if not m:
        abort(404)
    require(can_view(m))
    return jsonify(preview.status(m))


@app.route("/match/<mid>/frame")
def match_frame(mid):
    """Standbild zum Zeitpunkt t als PNG (ffmpeg) — für Farb-/Kalibrierungs-Picker.
    So umgeht der Browser das unzuverlässige Zeichnen von Video auf Canvas."""
    m = matches.get(mid)
    if not m or not m.get("video"):
        abort(404)
    require(can_manage(m))
    _cleanup_clips()
    try:
        t = max(0.0, float(request.args.get("t", "0")))
    except ValueError:
        t = 0.0
    return send_file(str(frame_png(m, t)), mimetype="image/png", conditional=False)


def frame_png(m, t):
    """Standbild zum Zeitpunkt t als PNG-Datei (gecacht in data/clips) — dieselbe Datei für
    Anzeige, Farb-Pipette und Marker-Erkennung, damit die Pixel übereinstimmen."""
    mid = m["id"]
    cdir = DATA / "clips"
    cdir.mkdir(exist_ok=True)
    out = cdir / f"frame_{mid}_{int(t * 1000)}.png"
    if not out.exists():
        pre = min(2.0, t)                        # genauer Seek: grob vor-, dann exakt
        cmd = ["ffmpeg", "-y", "-ss", f"{max(0.0, t - pre):.2f}", "-i", m["video"],
               "-ss", f"{pre:.2f}", "-frames:v", "1", str(out)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 or not out.exists():
            abort(500, "Frame konnte nicht erstellt werden.")
    return out


@app.route("/match/<mid>/clip")
def match_clip(mid):
    """Kurzen Ausschnitt um einen Zeitpunkt als MP4 schneiden (ffmpeg) und zum Download geben."""
    m = matches.get(mid)
    if not m or not m.get("video"):
        abort(404)
    require(can_view(m))
    _cleanup_clips()
    try:
        t = max(0.0, float(request.args.get("t", "0")))
        pre = float(request.args.get("pre", "8"))
        post = float(request.args.get("post", "7"))
    except ValueError:
        abort(400, "Ungültige Zeit.")
    start, dur = max(0.0, t - pre), max(1.0, pre + post)
    label = secure_filename(request.args.get("label", "clip"))[:40] or "clip"
    cdir = DATA / "clips"
    cdir.mkdir(exist_ok=True)
    out = cdir / f"{mid}_{int(t)}_{uuid.uuid4().hex[:6]}.mp4"
    cmd = ["ffmpeg", "-y", "-ss", f"{start:.2f}", "-i", m["video"], "-t", f"{dur:.2f}",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
           "-c:a", "aac", "-movflags", "+faststart", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not out.exists():
        abort(500, "Clip-Erstellung fehlgeschlagen.")
    mm, ss = int(t // 60), int(t % 60)
    teams = secure_filename(f"{m.get('home', 'Heim')}-{m.get('away', 'Gast')}")
    name = f"{teams}_{label}_{mm:02d}-{ss:02d}.mp4"
    audit("clip_export", mid, f"{label} @ {mm:02d}:{ss:02d}")
    return send_file(str(out), as_attachment=True, download_name=name, conditional=False)


@app.route("/match/<mid>/calibration")
def match_calibration(mid):
    """Eigene Seite zur Feldkalibrierung (Feldpunkte im Standbild zuordnen)."""
    m = matches.get(mid)
    if not m:
        abort(404)
    require(can_run_analysis(m))
    if not m.get("video"):
        abort(400, "Erst ein Video hochladen.")
    L, W = pitch_dims(m)
    cal = m.get("calibration") or {}
    return render_template("calibration.html", m=m, overlays=motion_mod.OVERLAY_LABELS, overlay=match_overlay(m), def_L=cal.get("pitch", [L, W])[0],
                           def_W=cal.get("pitch", [L, W])[1], cal=cal)


@app.route("/match/<mid>/calibrate", methods=["POST"])
def match_calibrate(mid):
    """Punktpaare entgegennehmen, Homographie berechnen und speichern (AJAX)."""
    m = matches.get(mid)
    if not m:
        abort(404)
    require(can_run_analysis(m))
    data = request.get_json(silent=True) or {}
    ip, pp = data.get("image_points") or [], data.get("pitch_points") or []
    pitch = data.get("pitch") or [100, 64]
    try:
        ref_t = max(0.0, float(data.get("ref_t", 0)))     # Zeitpunkt des kalibrierten Frames
    except (TypeError, ValueError):
        ref_t = 0.0
    if len(ip) < 4 or len(ip) != len(pp):
        return jsonify(error="Mindestens 4 zugeordnete Punkte nötig."), 400
    try:
        res = calib_mod.build(ip, pp, float(pitch[0]), float(pitch[1]))
    except Exception as e:
        return jsonify(error=str(e)), 400
    def _num(k, d):
        try:
            v = float(data.get(k, d))
            return v if v > 0 else d
        except (TypeError, ValueError):
            return d
    m["calibration"] = {"image_points": ip, "pitch_points": pp, "pitch": [pitch[0], pitch[1]],
                        "H_img2pitch": res["H_img2pitch"], "H_pitch2img": res["H_pitch2img"],
                        "error_m": res["error_m"], "ref_t": round(ref_t, 3),
                        "box_depth": _num("box_depth", 16.5), "box_width": _num("box_width", 40.32),
                        "pen_dist": _num("pen_dist", 11.0),
                        "custom_points": [{"name": str(c.get("name", ""))[:40], "x": float(c.get("x", 0)), "y": float(c.get("y", 0))}
                                          for c in (data.get("custom_points") or [])[:30] if isinstance(c, dict)],
                        "frames_used": int(data.get("frames_used") or 1),
                        "circle_radius": _num("circle_radius", calib_mod.default_circle_radius(float(pitch[0]), float(pitch[1])))}
    save_match_meta(m)
    return jsonify(ok=True, error_m=res["error_m"], H_pitch2img=res["H_pitch2img"])


@app.route("/match/<mid>/colors")
def match_colors(mid):
    """Eigene Seite zum Bestimmen der Team-/Schiri-Farben (Pipette auf einem Frame)."""
    m = matches.get(mid)
    if not m:
        abort(404)
    require(can_run_analysis(m))
    if not m.get("video"):
        abort(400, "Erst ein Video hochladen.")
    return render_template("colors.html", m=m)


@app.route("/match/<mid>/teamcolors", methods=["POST"])
def match_teamcolors(mid):
    """Vom Trainer gepickte Team-/Schiri-Farben speichern (Hex -> RGB)."""
    m = matches.get(mid)
    if not m:
        abort(404)
    require(can_run_analysis(m))

    def parse(name):
        v = request.form.get(name, "").strip()
        if len(v) == 7 and v[0] == "#":
            try:
                return [int(v[1:3], 16), int(v[3:5], 16), int(v[5:7], 16)]
            except ValueError:
                return None
        return None

    tc = {}
    for k in ("home", "away", "ref"):
        c = parse(k)
        if c:
            tc[k] = c
    m["team_colors"] = tc
    save_match_meta(m)
    return redirect(url_for("match_colors", mid=mid))


@app.route("/match/<mid>/hl/add", methods=["POST"])
def hl_add(mid):
    m = matches.get(mid)
    if not m:
        abort(404)
    require(can_view(m))
    typ = request.form.get("type", "")
    if typ not in sport_cfg(sport_of_match(m))["hl"]:
        abort(400)
    try:
        t = float(request.form.get("t", "0"))
    except ValueError:
        t = 0.0
    fps, mk = m.get("fps") or 25.0, m.get("marks") or {}
    lo = (mk.get("start") or 0) / fps
    hi = (mk.get("end") if mk.get("end") is not None else (m.get("total") or 0)) / fps
    if hi > lo:
        t = min(max(t, lo), hi)                    # nur im Spielfenster
    entry = {"t": round(t, 2), "type": typ}
    note = (request.form.get("note") or "").strip()[:200]
    if note:
        entry["note"] = note
    m.setdefault("user_highlights", {}).setdefault(cur(), []).append(entry)
    save_match_meta(m)
    if request.form.get("ajax"):
        return jsonify(hl=_sorted_my_hl(m))
    return redirect(url_for("match_page", mid=mid))


def _opp(side):
    return "rechts" if side == "links" else ("links" if side == "rechts" else "")


def goal_team(m, t, typ):
    """Welches Team hat bei einem Tor-Marker getroffen? '' wenn nicht ableitbar.
    Nutzt 'Heim verteidigt links/rechts' (side_home) in HZ1 und den Seitenwechsel in HZ2."""
    side = {"linkes Tor": "links", "rechtes Tor": "rechts"}.get(typ)
    if not side or not m.get("side_home"):
        return ""
    fps, mk = m.get("fps") or 25.0, m.get("marks") or {}
    half, hs, he = 1, mk.get("ht_start"), mk.get("ht_end")
    if hs is not None and he is not None:
        ts = t * fps
        if ts >= he:
            half = 2
        elif ts >= hs:
            return ""                       # Tor-Marker in der Pause -> unklar
    home_def = m["side_home"] if half == 1 else _opp(m["side_home"])
    # Tor fällt ins 'side'-Tor -> Torschütze ist das Team, das dieses Tor NICHT verteidigt
    return (m.get("away") or "Gast") if home_def == side else (m.get("home") or "Heim")


def _my_hl_view(m, user):
    return [{"t": h["t"], "type": h["type"], "team": goal_team(m, h["t"], h["type"])}
            for h in sorted(m.get("user_highlights", {}).get(user, []), key=lambda h: h["t"])]


def _sorted_my_hl(m):
    return _my_hl_view(m, cur())


@app.route("/match/<mid>/hl/del", methods=["POST"])
def hl_del(mid):
    m = matches.get(mid)
    if not m:
        abort(404)
    require(can_view(m))
    lst = m.get("user_highlights", {}).get(cur(), [])
    removed = False
    typ, tv = request.form.get("type"), request.form.get("t")
    if typ is not None and tv not in (None, ""):      # robust per Wert löschen
        try:
            tf = round(float(tv), 2)
        except ValueError:
            tf = None
        if tf is not None:
            for i, h in enumerate(lst):
                if h.get("type") == typ and round(float(h.get("t", 0)), 2) == tf:
                    lst.pop(i)
                    removed = True
                    break
    if not removed:                                   # Fallback: per Index
        try:
            idx = int(request.form.get("idx", "-1"))
        except ValueError:
            idx = -1
        if 0 <= idx < len(lst):
            lst.pop(idx)
            removed = True
    if removed:
        save_match_meta(m)
    if request.form.get("ajax"):
        return jsonify(hl=_sorted_my_hl(m))
    return redirect(url_for("match_page", mid=mid))


@app.route("/match/<mid>/edit", methods=["POST"])
def match_edit(mid):
    m = matches.get(mid)
    if not m:
        abort(404)
    require(is_admin() or cur() == m.get("owner") or (is_manager() and same_verein(m)))
    # Spieltyp: nur der Admin darf ihn direkt am Spiel ändern (Override)
    if is_admin() and request.form.get("sport") in SPORTS:
        m["sport"] = request.form.get("sport")
    sp = sport_cfg(sport_of_match(m))
    ppt = int(request.form.get("players_per_team", m["players_per_team"]))
    m.update(
        home=request.form.get("home", "").strip() or m["home"],
        away=request.form.get("away", "").strip() or m["away"],
        score=request.form.get("score", "").strip(),
        date=request.form.get("date", "").strip(),
        time=request.form.get("time", "").strip(),
        note=request.form.get("note", "").strip(),
        players_per_team=ppt if ppt in sp["forms"] else m["players_per_team"],
        team=request.form.get("team", "").strip(),
        side_home=request.form.get("side_home", "").strip(),
    )
    save_match_meta(m)
    return redirect(url_for("match_page", mid=mid))


_VIDEO_EXT = {".mp4", ".mkv", ".avi", ".mov", ".m4v"}


def _importable_videos():
    """Lose Videodateien in /data, die noch keinem Spiel/keiner Analyse gehören
    (z. B. per SSH/scp hochgeladen). Nur Dateinamen."""
    used = set()
    for mm in matches.values():
        if mm.get("video"):
            used.add(str(Path(mm["video"]).resolve()))
        if mm.get("preview"):
            used.add(str(Path(mm["preview"]).resolve()))
    for jj in jobs.values():
        if jj.get("video"):
            used.add(str(Path(jj["video"]).resolve()))
    out = []
    for p in sorted(DATA.iterdir()):
        if (p.is_file() and p.suffix.lower() in _VIDEO_EXT
                and not p.name.endswith("_preview.mp4") and ".part." not in p.name   # eigene Fassungen/Teildateien
                and str(p.resolve()) not in used):
            out.append(p.name)
    return out


@app.route("/match/<mid>/marks", methods=["POST"])
def match_marks(mid):
    m = matches.get(mid)
    if not m:
        abort(404)
    require(can_manage(m))     # Admin/Manager/Owner/freigegebener Trainer – keine Spieler
    fps, total = m["fps"] or 25.0, m["total"] or 0

    def fr(key):
        v = request.form.get(key, "")
        return None if v in ("", None) else max(0, int(round(float(v) * fps)))

    s, e = fr("start"), fr("end")
    m["marks"] = {"start": s if s is not None else 0, "ht_start": fr("ht_start"),
                  "ht_end": fr("ht_end"), "end": e if e is not None else max(0, total - 1),
                  "tag": s if s is not None else 0}
    save_match_meta(m)
    return redirect(url_for("match_page", mid=mid))


@app.route("/match/<mid>/analyze", methods=["POST"])
def match_analyze(mid):
    m = matches.get(mid)
    if not m:
        abort(404)
    require(can_run_analysis(m))
    if not m.get("video"):
        abort(400, "Erst ein Video hochladen.")
    quality = request.form.get("quality", "normal")
    if quality not in PRESETS or (PRESETS[quality].get("admin_only") and not is_admin()):
        quality = "normal"
    pr = PRESETS[quality]
    jid = uuid.uuid4().hex[:12]
    name = m["filename"]
    newvid = DATA / f"{jid}_{name}"
    try:
        os.link(m["video"], newvid)       # Hardlink: kein doppelter Speicher
    except OSError:
        shutil.copy2(m["video"], newvid)
    stem = str(newvid.with_suffix(""))
    marks = m.get("marks") or {}
    if marks:
        Path(stem + "_marks.json").write_text(json.dumps(marks, indent=2), encoding="utf-8")
    has_ht = marks.get("ht_start") is not None and marks.get("ht_end") is not None
    split = False
    # Parallele Streams: Admin-Einstellung; nur ein Admin darf sie je Lauf überschreiben
    streams = str(load_settings().get("streams") or "auto")
    if is_admin() and request.form.get("streams"):
        streams = request.form.get("streams").strip()
    if streams != "auto":
        try:
            streams = str(max(1, min(TOTAL_SLOTS, int(streams))))
        except ValueError:
            streams = "auto"
    jobs[jid] = {
        "id": jid, "match_id": mid, "video": str(newvid), "filename": name,
        "fps": m["fps"], "total": m["total"], "width": m["width"], "height": m["height"],
        "players_per_team": m["players_per_team"],
        "model": pr["model"], "imgsz": pr["imgsz"], "fps_step": pr["fps_step"], "preset": quality,
        "tracker": pr.get("tracker", "bytetrack"), "track_buffer": pr.get("track_buffer", 2.0),
        "ball_crop": bool(pr.get("ball_crop")), "ball_model": pr.get("ball_model") or "",
        "gpu_id": 0, "gpu_id2": min(1, NUM_GPUS - 1), "top": int(request.form.get("top", 12)),
        "split": split, "has_ht": has_ht, "marks": marks, "streams": streams,
        "owner": m.get("owner", ""), "shared": m.get("shared", []),
        "shared_groups": m.get("shared_groups", []), "started_by": cur(),
        "status": "queued", "stage": "In Warteschlange", "progress": 0.0,
        "highlights": [], "ball_pct": None, "error": None, "created": time.time(),
        "post": {}, "players": {},
    }
    save_job_meta(jobs[jid], "queued")
    enqueue(jobs[jid])
    audit("analyse_start", jid, f"{m.get('home')} vs {m.get('away')} · {quality}")
    return redirect(url_for("job_page", jid=jid))


@app.route("/match/<mid>/share", methods=["POST"])
def match_share(mid):
    m = matches.get(mid)
    if not m:
        abort(404)
    require(can_manage(m))
    vv = m.get("verein")
    # Einzel-Freigaben (Trainer/Spieler): im steuerbaren Bereich ersetzen, Rest erhalten.
    # Immer auf den Verein des Spiels begrenzt (keine vereinsübergreifenden Freigaben).
    if is_admin() or (is_manager() and same_verein(m)):
        controllable = set(coaches_in_verein(vv)) | set(players_in_verein(vv))
    else:
        controllable = set(players_of(cur())) | set(coaches_in_verein(vv))
    _users = load_users()
    picked = {u for u in set(request.form.getlist("shared")) & controllable
              if is_staff_user(u, _users) or has_consent(u, _users)}
    existing = set(m.get("shared") or [])
    m["shared"] = sorted((existing - controllable) | picked)
    audit("share_change", mid, f"{len(picked)} Personen, {len(request.form.getlist('groups'))} Gruppen")
    # Gruppen-Freigaben (gid): nur Gruppen im Verein des Spiels, die der Nutzer freigeben darf
    controllable_gids = {gid for gid, grp in my_groups().items() if grp.get("verein") == vv}
    picked_gids = set(request.form.getlist("groups")) & controllable_gids
    existing_gids = set(g for g in (m.get("shared_groups") or []) if isinstance(g, str))
    m["shared_groups"] = sorted((existing_gids - controllable_gids) | picked_gids)
    save_match_meta(m)
    for j in match_analyses(mid):       # Freigabe auf Analysen übernehmen
        j["shared"], j["shared_groups"] = m["shared"], m["shared_groups"]
    return redirect(url_for("match_page", mid=mid))


@app.route("/match/<mid>/delete", methods=["POST"])
def match_delete(mid):
    m = matches.get(mid)
    if not m:
        return redirect(url_for("index"))
    require(is_admin() or cur() == m.get("owner") or (is_manager() and same_verein(m)))
    audit("match_delete", mid, f"{m.get('home')} vs {m.get('away')}")
    delete_match(m)
    return redirect(url_for("index"))
