"""Admin: Übersicht, Live-Aktivität, Qualitätsstufen, Einstellungen, GPU-Selbsttest, Wiedergabe-Fassung, KI-Testcenter."""
import re
import time

from flask import abort, jsonify, redirect, render_template, request, url_for
from pathlib import Path

from auth import (ACTIVITY, CONSENT_STATES, _rec_has, _rec_roles, _slug, assignable_roles, audit, consent_of, cur, groups_of_player, is_admin, load_groups, load_users, load_vereine, manageable_users, require, role_of, trainers, trainers_in_verein, verein_domains, verein_of, vid_for_host)
from core import (MIN_PW, NUM_GPUS, PRESETS, PRESET_KEYS, PRESET_LABELS, ROLES, ROLE_HINTS, SLOTS_PER_GPU, TOTAL_SLOTS, TRACKERS, YOLO_MODELS, app, base_domain, base_domains, job_label, jobs, load_settings, matches, queue_position, save_presets, save_settings, visible_presets)
from engine import send_mail
from views_auth import DEFAULT_PRIVACY
import motion as motion_mod           # noqa: E402
import preview                        # noqa: E402
import selftest                       # noqa: E402
import store                          # noqa: E402


# ── Admin ────────────────────────────────────────────────────────────────────
def _host_check():
    """Für die Admin-Seite: welcher Verein wird am gerade aufgerufenen Host erkannt, und wodurch?"""
    host = (request.host or "").split(":")[0].lower()
    vereine = load_vereine()
    vid = vid_for_host(host, vereine)
    v = vereine.get(vid) or {}
    how = "eigene Domain" if host in verein_domains(v) else "Subdomain"
    return {"host": host, "verein": v.get("name") or "", "how": how}


@app.template_filter("subdomain_label")
def _subdomain_label(name):
    return _slug(name)


@app.route("/admin")
def admin():
    mv = verein_of(cur())
    trs = trainers() if is_admin() else trainers_in_verein(mv)
    allv = load_vereine()
    mu = manageable_users()
    user_roles = {u: _rec_roles(r) for u, r in mu.items()}
    role_counts = {r: sum(1 for rl in user_roles.values() if r in rl) for r in ROLES}
    _groups = load_groups()
    player_groups = {u: groups_of_player(u, _groups) for u, r in mu.items() if _rec_has(r, "spieler")}
    all_group_names = sorted({n for lst in player_groups.values() for n in lst}, key=str.lower)
    consent = {u: consent_of(u, mu) for u, r in mu.items() if _rec_has(r, "spieler")}
    st = load_settings()
    allu = load_users()
    done_jobs = sorted((j for j in jobs.values() if j.get("status") == "done" and Path(j["video"]).exists()),
                       key=lambda j: j.get("created", 0), reverse=True)[:40] if is_admin() else []
    return render_template("admin.html", users=mu, me=cur(), my_email=(allu.get(cur()) or {}).get("email", ""),
                           overlays=motion_mod.OVERLAY_LABELS, preview_state=preview.STATE, preview_workers=preview.WORKERS, preview_devices=preview.VAAPI_DEVICES, preview_matches={k: f"{v.get('home', '?')} vs {v.get('away', '?')}" for k, v in matches.items()},
                           preview_missing=sum(1 for v in matches.values() if v.get("video") and Path(v["video"]).exists() and not preview.has_preview(v)
                                               and preview.STATE.get(v["id"], {}).get("status") != "skipped"),
                           selftest=selftest.last_result() or {}, selftest_base=selftest.baseline(),
                           selftest_state=selftest.STATE, selftest_jobs=[(j["id"], f"{(matches.get(j.get('match_id')) or {}).get('home', '?')} vs "
                                                                          f"{(matches.get(j.get('match_id')) or {}).get('away', '?')} — {job_label(j)}")
                                                                         for j in done_jobs],
                           roles=assignable_roles(), role_hints=ROLE_HINTS, trainers=trs, player_groups=player_groups, all_group_names=all_group_names,
                           user_roles=user_roles, role_counts=role_counts, consent=consent,
                           consent_states=CONSENT_STATES,
                           vereine=(allv if is_admin() else {}),
                           my_verein=mv, my_v=(allv.get(mv) or {}),
                           is_admin=is_admin(), min_pw=MIN_PW,
                           presets=PRESETS, preset_keys=PRESET_KEYS, trackers=TRACKERS,
                           preset_list=visible_presets(True), builtin_keys=PRESET_KEYS,
                           preset_labels=PRESET_LABELS, yolo_models=YOLO_MODELS,
                           base_domain=base_domain(), base_domains=base_domains(), settings=st, host_check=_host_check(), smtp=st.get("smtp") or {},
                           total_slots=TOTAL_SLOTS, num_gpus=NUM_GPUS, slots_per_gpu=SLOTS_PER_GPU,
                           post=st.get("post") or {}, privacy_default=DEFAULT_PRIVACY)


@app.route("/admin/activity")
def admin_activity():
    """Wer ist gerade online und wo – plus laufende/wartende Analysen."""
    now = time.time()
    people = []
    for u, a in sorted(ACTIVITY.items(), key=lambda kv: kv[1]["ts"], reverse=True):
        age = now - a["ts"]
        if age > 300:                       # älter als 5 min: gilt als weg
            continue
        people.append({"user": u, "role": role_of(u), "label": a["label"],
                       "ago": int(age), "me": u == cur()})
    runs = []
    for j in jobs.values():
        if j.get("status") in ("running", "queued"):
            mm = matches.get(j.get("match_id")) or {}
            runs.append({"match": f"{mm.get('home', '?')} vs {mm.get('away', '?')}",
                         "label": job_label(j), "by": j.get("started_by", ""),
                         "status": j.get("status"),
                         "progress": round(j.get("progress", 0)),
                         "queue": queue_position(j)})
    return jsonify(now=int(now), people=people, runs=runs)


@app.route("/admin/presets", methods=["POST"])
def admin_presets():
    pr = {k: dict(v) for k, v in PRESETS.items()}
    for k in list(pr):
        if request.form.get(f"{k}_model") is None:      # Stufe nicht im Formular
            continue
        if k not in PRESET_KEYS:
            pr[k]["label"] = (request.form.get(f"{k}_label") or k).strip()[:40]
            pr[k]["desc"] = (request.form.get(f"{k}_desc") or "").strip()[:80]
        pr[k]["admin_only"] = request.form.get(f"{k}_admin_only") is not None if k not in PRESET_KEYS else False
        model = request.form.get(f"{k}_model", "").strip()
        if model:
            pr[k]["model"] = model
        try:
            pr[k]["imgsz"] = int(request.form.get(f"{k}_imgsz", pr[k]["imgsz"]))
        except (TypeError, ValueError):
            pass
        try:
            pr[k]["fps_step"] = max(1, int(request.form.get(f"{k}_fps_step", pr[k]["fps_step"])))
        except (TypeError, ValueError):
            pass
        tr = request.form.get(f"{k}_tracker", "")
        if tr in TRACKERS:
            pr[k]["tracker"] = tr
        try:
            pr[k]["track_buffer"] = max(0.2, min(30.0, float(request.form.get(f"{k}_track_buffer", pr[k]["track_buffer"]))))
        except (TypeError, ValueError):
            pass
        pr[k]["ball_crop"] = request.form.get(f"{k}_ball_crop") is not None
        pr[k]["ball_model"] = (request.form.get(f"{k}_ball_model") or "").strip()[:300]
    save_presets(pr)
    PRESETS.clear()
    PRESETS.update(pr)   # in place: alle Module sehen dasselbe Objekt
    audit("presets_change", ",".join(pr))
    return redirect(url_for("admin"))


@app.route("/admin/presets/add", methods=["POST"])
def admin_presets_add():
    """Eigene Stufe anlegen — als Kopie einer bestehenden, standardmäßig nur für Admins sichtbar."""
    require(is_admin())
    label = (request.form.get("label") or "").strip()[:40]
    key = re.sub(r"[^a-z0-9_-]", "", label.lower().replace(" ", "-").replace("ä", "ae").replace("ö", "oe").replace("ü", "ue"))[:32]
    base = request.form.get("copy_from") or "normal"
    if not key or key in PRESETS or base not in PRESETS:
        abort(400, "Name fehlt, ist ungültig oder schon vergeben.")
    pr = {k: dict(v) for k, v in PRESETS.items()}
    pr[key] = dict(pr[base], label=label, desc="", admin_only=True)
    save_presets(pr)
    PRESETS.clear()
    PRESETS.update(pr)   # in place: alle Module sehen dasselbe Objekt
    audit("preset_add", key)
    return redirect(url_for("admin"))


@app.route("/admin/presets/delete", methods=["POST"])
def admin_presets_delete():
    require(is_admin())
    key = request.form.get("key", "")
    if key in PRESET_KEYS or key not in PRESETS:
        abort(400)
    pr = {k: dict(v) for k, v in PRESETS.items() if k != key}
    save_presets(pr)
    PRESETS.clear()
    PRESETS.update(pr)   # in place: alle Module sehen dasselbe Objekt
    audit("preset_delete", key)
    return redirect(url_for("admin"))


@app.route("/admin/settings", methods=["POST"])
def admin_settings():
    """Globale Einstellungen (nur Admin): je nach Formular-Abschnitt."""
    s = load_settings()
    sec = request.form.get("section", "domain")
    if sec == "domain":
        raw = (request.form.get("base_domain") or "").lower()
        s["base_domain"] = ", ".join(dict.fromkeys(                      # mehrere, Reihenfolge erhalten
            d for d in (re.sub(r"[^a-z0-9.\-]", "", x).strip(".") for x in re.split(r"[,\s]+", raw)) if d))
        dv = request.form.get("default_vid") or ""
        s["default_vid"] = dv if dv in load_vereine() else ""
    elif sec == "retention":
        def _i(k, d, lo, hi):
            try:
                return max(lo, min(hi, int(request.form.get(k, d))))
            except (TypeError, ValueError):
                return d
        s["retention_video_days"] = _i("retention_video_days", 0, 0, 3650)
        s["retention_keep_preview"] = request.form.get("retention_keep_preview") is not None
        s["retention_clip_hours"] = _i("retention_clip_hours", 1, 1, 168)
        s["audit_retention_days"] = _i("audit_retention_days", 180, 7, 3650)
    elif sec == "smtp":
        sm = s.get("smtp") or {}
        sm["host"] = (request.form.get("host") or "").strip()[:200]
        try:
            sm["port"] = int(request.form.get("port") or 587)
        except ValueError:
            sm["port"] = 587
        sm["user"] = (request.form.get("user") or "").strip()[:200]
        pw = request.form.get("password") or ""
        if pw:                                   # leer lassen = Passwort behalten
            sm["password"] = pw
        sm["from"] = (request.form.get("from") or "").strip()[:200]
        sm["tls"] = request.form.get("tls") is not None
        s["smtp"] = sm
    elif sec == "privacy":
        s["privacy_text"] = (request.form.get("privacy_text") or "")[:20000]
    elif sec == "streams":
        v = (request.form.get("streams") or "auto").strip()
        if v != "auto":
            try:
                v = str(max(1, min(TOTAL_SLOTS, int(v))))
            except ValueError:
                v = "auto"
        s["streams"] = v
        try:
            s["watchdog_min"] = max(0, min(240, int(request.form.get("watchdog_min", 20))))
        except ValueError:
            s["watchdog_min"] = 20
        s["selftest_on_start"] = request.form.get("selftest_on_start") is not None
        ov = request.form.get("motion_overlay") or "alle"
        s["motion_overlay"] = ov if ov in motion_mod.OVERLAYS else "alle"
    elif sec == "preview":
        s["preview_enabled"] = request.form.get("preview_enabled") is not None
        try:
            s["preview_height"] = int(request.form.get("preview_height") or 1080)
            if s["preview_height"] not in (720, 1080, 1440):
                s["preview_height"] = 1080
            s["preview_mbit"] = max(1.0, min(30.0, float(request.form.get("preview_mbit") or 6)))
        except ValueError:
            s["preview_height"], s["preview_mbit"] = 1080, 6
        enc = request.form.get("preview_encoder") or "auto"
        s["preview_encoder"] = enc if enc in ("auto", "vaapi", "cpu") else "auto"
        w = request.form.get("preview_workers") or "auto"
        s["preview_workers"] = w if w in ("auto", "1", "2", "3", "4") else "auto"
    elif sec == "post":
        po = s.get("post") or {}
        for k, d, lo, hi in (("gap_sec", 2.5, 0.2, 15.0), ("max_speed", 0.12, 0.02, 1.0),
                             ("color_max", 30.0, 5.0, 100.0), ("ball_speed", 1.0, 0.2, 5.0),
                             ("ball_gap", 1.2, 0.0, 10.0)):
            try:
                po[k] = max(lo, min(hi, float(request.form.get(k, d))))
            except (TypeError, ValueError):
                po[k] = d
        s["post"] = po
    save_settings(s)
    audit("settings_change", sec)
    return redirect(url_for("admin"))


@app.route("/admin/mailtest", methods=["POST"])
def admin_mailtest():
    to = (request.form.get("to") or "").strip()
    try:
        send_mail(to, "Testmail Spielanalyse", "Wenn diese Mail ankommt, passt die SMTP-Einstellung.")
        return jsonify(ok=True)
    except Exception as e:
        return jsonify(error=str(e)), 400


# ── GPU-Selbsttest (Referenzclip, nach Rebuild) ───────────────────────────────
@app.route("/admin/selftest/reference", methods=["POST"])
def admin_selftest_reference():
    require(is_admin())
    j = jobs.get(request.form.get("jid", ""))
    if not j or j.get("status") != "done" or not Path(j["video"]).exists():
        abort(400, "Analyse nicht gefunden oder Video gelöscht.")
    try:
        t0 = float(request.form.get("t0") or 0)
    except ValueError:
        t0 = 0.0
    if not selftest.set_reference(j, t0):
        abort(409, "Selbsttest läuft gerade.")
    audit("selftest_reference", j["id"], f"t0={t0}")
    return redirect(url_for("admin"))


@app.route("/admin/selftest/run", methods=["POST"])
def admin_selftest_run():
    require(is_admin())
    if not selftest.run("manuell"):
        abort(409, "Keine Referenz gesetzt oder Selbsttest läuft gerade.")
    audit("selftest_run", "")
    return redirect(url_for("admin"))


@app.route("/admin/selftest/status")
def admin_selftest_status():
    require(is_admin())
    return jsonify(running=selftest.STATE["running"], step=selftest.STATE["step"],
                   result=selftest.last_result() or {}, baseline=selftest.baseline())


@app.route("/admin/preview/backfill", methods=["POST"])
def admin_preview_backfill():
    """Fehlende Wiedergabe-Fassungen (oder alle neu, z. B. nach Änderung der Auflösung) anstoßen."""
    require(is_admin())
    if request.form.get("all"):
        n = sum(preview.enqueue(m, force=True) for m in matches.values() if m.get("video") and Path(m["video"]).exists())
    else:
        n = preview.backfill(matches)
    audit("preview_backfill", "", f"{n} Spiele")
    return redirect(url_for("admin"))


@app.route("/admin/preview/status")
def admin_preview_status():
    require(is_admin())
    lab = lambda mid: f"{(matches.get(mid) or {}).get('home', '?')} vs {(matches.get(mid) or {}).get('away', '?')}"  # noqa: E731
    running = [dict(st, mid=mid, label=lab(mid)) for mid, st in preview.STATE.items() if st.get("status") in ("queued", "running")]
    missing = sum(1 for v in matches.values() if v.get("video") and Path(v["video"]).exists() and not preview.has_preview(v)
                  and preview.STATE.get(v["id"], {}).get("status") != "skipped")
    return jsonify(running=running, missing=missing, workers=preview.WORKERS)


@app.route('/admin/ki-testcenter', methods=['GET', 'POST'])
def ki_testcenter():
    require(is_admin())
    if request.method == 'POST':
        if any(j.get('status') in ('running', 'queued', 'paused') for j in jobs.values()):
            abort(409, 'Bitte zuerst laufende Analysen abschließen.')
        if not selftest.benchmark():
            abort(409, 'Referenzclip fehlt, GPU nicht konfiguriert oder Test läuft.')
        audit('ki_benchmark', '')
        return redirect(url_for('ki_testcenter'))
    reports = store.kv_get('ki_reports') or []
    if request.args.get('download'):
        response = jsonify(reports)
        response.headers['Content-Disposition'] = 'attachment; filename=benchmark.json'
        return response
    return render_template('ki_testcenter.html', reports=reports, state=selftest.STATE,
                           base=selftest.baseline(), gpu_count=selftest.NUM_GPUS)
