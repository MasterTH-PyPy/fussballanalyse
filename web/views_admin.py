"""Admin: Übersicht, Detektions-Qualität, Ball-Labeling, Vereine/Branding, Qualitätsstufen, Einstellungen, Nutzerverwaltung, Auskunft/Löschung."""
import colorsys
import datetime
import json
import re
import statistics
import subprocess
import time
import urllib.request
import uuid

from flask import abort, jsonify, redirect, render_template, request, send_file, session, url_for
from pathlib import Path
from werkzeug.security import generate_password_hash
from werkzeug.utils import secure_filename

from core import (DATA, DEFAULT_SPORT, MIN_PW, NUM_GPUS, PRESETS, PRESET_KEYS, PRESET_LABELS, ROLE_HINTS, ROLES, SKETCH_DIR, SLOTS_PER_GPU, SPORTS, TOTAL_SLOTS, TRACKERS, YOLO_MODELS, app, base_domain, base_domains, job_label, jobs, load_settings, matches, queue_position, save_presets, save_settings, sport_cfg, visible_presets)
from auth import (ACTIVITY, CONSENT_STATES, LOGO_DIR, LOGO_EXT, _hexval, _rec_has, _rec_roles, _slug, active_vid, anonymize_audit, assignable_roles, audit, can_analyze, can_edit_verein, can_manage_user, consent_of, cur, groups_of_player, is_admin, load_groups, load_users, load_vereine, manageable_users, read_audit, require, role_of, save_groups, save_users, save_vereine, trainers, trainers_in_verein, verein_domains, verein_name, verein_of, verein_subdomain)
from engine import _cleanup_clips, send_mail
from persist import _analysis_files, _save_players, match_analyses, save_job_meta, save_match_meta
from views_auth import DEFAULT_PRIVACY
import selftest                       # noqa: E402
import motion as motion_mod           # noqa: E402
import preview                        # noqa: E402
import store                          # noqa: E402
import measure as measure_mod   # noqa: E402  (Projektroot, sys.path in core)
import teams as teams_mod   # noqa: E402  (Projektroot, sys.path in core)

# ── Admin ────────────────────────────────────────────────────────────────────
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
                           base_domain=base_domain(), base_domains=base_domains(), settings=st, smtp=st.get("smtp") or {},
                           total_slots=TOTAL_SLOTS, num_gpus=NUM_GPUS, slots_per_gpu=SLOTS_PER_GPU,
                           post=st.get("post") or {}, privacy_default=DEFAULT_PRIVACY)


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


@app.route("/verein/add", methods=["POST"])
def verein_add():
    name = (request.form.get("name") or "").strip()[:80]
    if name:
        v = load_vereine()
        v[uuid.uuid4().hex[:12]] = {"name": name}
        save_vereine(v)
    return redirect(url_for("admin"))


@app.route("/verein/rename", methods=["POST"])
def verein_rename():
    vid = request.form.get("id", "")
    name = (request.form.get("name") or "").strip()[:80]
    v = load_vereine()
    if vid in v and name:
        v[vid]["name"] = name
        save_vereine(v)
    return redirect(url_for("admin"))


@app.route("/verein/style", methods=["POST"])
def verein_style():
    vid = request.form.get("id", "")
    if not can_edit_verein(vid):
        abort(403)
    v = load_vereine()
    if vid in v:
        v[vid]["css"] = (request.form.get("css") or "")[:20000]
        v[vid]["accent"] = _hexval(request.form.get("accent"))
        v[vid]["accent2"] = _hexval(request.form.get("accent2"))
        v[vid]["text"] = _hexval(request.form.get("text"))
        v[vid]["btn_on"] = _hexval(request.form.get("btn_on"))
        v[vid]["btn_off"] = _hexval(request.form.get("btn_off"))
        sp = request.form.get("sport", "")
        if sp in SPORTS:
            v[vid]["sport"] = sp
        sub = _slug(request.form.get("subdomain") or "")
        # Subdomain muss eindeutig sein (nicht von einem anderen Verein belegt)
        if sub and any(k != vid and verein_subdomain(vv) == sub for k, vv in v.items()):
            sub = v[vid].get("subdomain", "")
        v[vid]["subdomain"] = sub
        # eigene Domains (vollständige Hostnamen), eindeutig über alle Vereine
        raw = (request.form.get("domains") or "").lower()
        doms = []
        for d in re.split(r"[,\s]+", raw):
            d = re.sub(r"[^a-z0-9.\-]", "", d).strip(".")
            if d and "." in d and d not in doms and not any(k != vid and d in verein_domains(vv) for k, vv in v.items()):
                doms.append(d)
        v[vid]["domains"] = doms
        save_vereine(v)
    return redirect(url_for("admin"))


def extract_palette(url):
    """Grobe Markenfarben einer Website lesen: theme-color + häufigste gesättigte
    Farben aus HTML und bis zu vier verlinkten Stylesheets."""
    def fetch(u, limit=500_000):
        req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0 fussballanalyse"})
        with urllib.request.urlopen(req, timeout=8) as r:
            return r.read(limit).decode("utf-8", "ignore")

    def norm(h):
        h = h.lstrip("#").lower()
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        return "#" + h if re.fullmatch(r"[0-9a-f]{6}", h) else None

    def hsv(c):
        r, g, b = (int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))
        return colorsys.rgb_to_hsv(r, g, b)

    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    html = fetch(url)
    texts = [html]
    theme = None
    mt = (re.search(r'name=["\']theme-color["\'][^>]*content=["\']([^"\']+)', html, re.I)
          or re.search(r'content=["\']([^"\']+)["\'][^>]*name=["\']theme-color', html, re.I))
    if mt:
        theme = norm(mt.group(1).strip()) if mt.group(1).strip().startswith("#") else None
    for href in re.findall(r'<link[^>]+rel=["\']?stylesheet["\']?[^>]*href=["\']([^"\']+)',
                           html, re.I)[:4]:
        try:
            texts.append(fetch(urllib.parse.urljoin(url, href), 300_000))
        except Exception:
            pass
    blob = "\n".join(texts)
    counts = {}
    for h in re.findall(r'#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b', blob):
        c = norm(h)
        if c:
            counts[c] = counts.get(c, 0) + 1
    for mm in re.findall(r'rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)', blob):
        try:
            c = "#%02x%02x%02x" % tuple(min(255, int(x)) for x in mm)
            counts[c] = counts.get(c, 0) + 1
        except Exception:
            pass
    cand = sorted((c for c in counts if hsv(c)[1] >= 0.25 and 0.12 <= hsv(c)[2] <= 0.96),
                  key=lambda c: -counts[c])
    picked = []
    for c in cand:
        if all(abs(hsv(c)[0] - hsv(p)[0]) > 0.06 for p in picked):
            picked.append(c)
        if len(picked) >= 5:
            break
    if theme and theme not in picked:
        picked.insert(0, theme)
    return picked[:5]


@app.route("/verein/colors", methods=["POST"])
def verein_colors():
    url = (request.form.get("url") or "").strip()
    if not url:
        return jsonify(error="Keine URL angegeben.", colors=[])
    try:
        pal = extract_palette(url)
    except Exception:
        return jsonify(error="Die Seite konnte nicht gelesen werden.", colors=[])
    if not pal:
        return jsonify(error="Keine markanten Farben gefunden.", colors=[])
    # Schriftfarbe vorschlagen: heller Ton in der Markenfarbe, gut lesbar auf dunklem Theme
    r, g, b = (int(pal[0][i:i + 2], 16) / 255 for i in (1, 3, 5))
    h = colorsys.rgb_to_hsv(r, g, b)[0]
    tr, tg, tb = colorsys.hsv_to_rgb(h, 0.08, 0.95)
    text = "#%02x%02x%02x" % (int(tr * 255), int(tg * 255), int(tb * 255))
    return jsonify(colors=pal, accent=pal[0], accent2=(pal[1] if len(pal) > 1 else pal[0]),
                   text=text)


@app.route("/verein/logo", methods=["POST"])
def verein_logo():
    vid = request.form.get("id", "")
    if not can_edit_verein(vid):
        abort(403)
    v = load_vereine()
    if vid not in v:
        abort(404)
    f = request.files.get("logo")
    if f and f.filename:
        ext = f.filename.rsplit(".", 1)[-1].lower() if "." in f.filename else ""
        if ext not in LOGO_EXT:
            abort(400, "Nur Bilddateien (png, jpg, webp, gif, svg).")
        LOGO_DIR.mkdir(exist_ok=True)
        for old in LOGO_DIR.glob(f"{vid}.*"):   # altes Logo entfernen
            try:
                old.unlink()
            except OSError:
                pass
        fn = f"{vid}.{ext}"
        f.save(str(LOGO_DIR / fn))
        v[vid]["logo"] = fn
        save_vereine(v)
    return redirect(url_for("admin"))


def readable_on_dark(color, bg=(18, 23, 30), want=4.5):
    """Vereinsfarbe für Text auf dem dunklen Design: dunkle Töne (z. B. Marineblau) so weit
    aufhellen, bis der Kontrast zum Hintergrund reicht. Flächen (Buttons) behalten das Original."""
    m = re.fullmatch(r"#?([0-9a-fA-F]{6}|[0-9a-fA-F]{3})", (color or "").strip())
    if not m:
        return color
    h = m.group(1)
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    rgb = [int(h[i:i + 2], 16) for i in (0, 2, 4)]

    def lum(c):
        v = [x / 255 for x in c]
        v = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in v]
        return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]

    lb = lum(bg)
    for step in range(0, 21):
        c = [round(x + (255 - x) * step / 20) for x in rgb]
        if (lum(c) + 0.05) / (lb + 0.05) >= want:
            return "#%02x%02x%02x" % tuple(c)
    return "#ffffff"


@app.route("/branding.css")
def branding_css():
    v = load_vereine().get(active_vid()) or {}
    out = []
    a, a2, tx = v.get("accent"), v.get("accent2"), v.get("text")
    bon, boff = v.get("btn_on"), v.get("btn_off")
    if a or a2 or tx or bon or boff:
        decl = []
        if a:
            decl.append(f"--accent:{a}")
            decl.append(f"--accent-text:{readable_on_dark(a)}")
        if a2:
            decl.append(f"--accent2:{a2}")
        if tx:
            decl.append(f"--text:{tx}")
        if bon:
            decl.append(f"--btn-on-text:{bon}")
        if boff:
            decl.append(f"--btn-off-text:{boff}")
        out.append(":root{ " + "; ".join(decl) + "; }")
    if v.get("css"):
        out.append(v["css"])
    resp = app.response_class("\n".join(out), mimetype="text/css")
    # je Host/Anmeldung verschieden: nicht zwischen Vereinen aus dem Cache bedienen
    resp.headers["Cache-Control"] = "no-cache"
    resp.headers["Vary"] = "Cookie, Host"
    return resp


@app.route("/branding/logo/<vid>")
def branding_logo(vid):
    logo = (load_vereine().get(vid) or {}).get("logo")
    if not logo:
        abort(404)
    p = LOGO_DIR / logo
    if not p.exists():
        abort(404)
    return send_file(str(p), conditional=True)


@app.context_processor
def _branding_ctx():
    vid = active_vid()
    v = (load_vereine().get(vid) or {}) if vid else {}
    sp = sport_cfg(v.get("sport") or DEFAULT_SPORT)
    u = cur()
    nav = {"user": u, "analyze": can_analyze(), "admin": is_admin()} if u else None
    return {"brand_logo": (url_for("branding_logo", vid=vid) if v.get("logo") else None),
            "brand_name": v.get("name") or "", "brand_accent": v.get("accent") or "#22c55e",
            "sport_name": sp["name"], "sport_icon": sp["icon"], "nav": nav}


@app.errorhandler(400)
@app.errorhandler(403)
@app.errorhandler(404)
@app.errorhandler(409)
def _error_page(e):
    """Fehlerseiten im Vereinsdesign (statt der nackten Werkzeug-Seite). API/AJAX bleibt JSON."""
    code = getattr(e, "code", 500)
    msg = getattr(e, "description", "") or ""
    if request.path.startswith("/api/") or request.is_json \
            or request.accept_mimetypes.best == "application/json" \
            or request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify(error=msg, code=code), code
    titles = {400: "Ungültige Anfrage", 403: "Kein Zugriff", 404: "Nicht gefunden", 409: "Gerade nicht möglich"}
    return render_template("error.html", code=code, title=titles.get(code, "Fehler"), msg=msg), code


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


@app.route("/admin/add", methods=["POST"])
def admin_add():
    u, p = request.form.get("username", "").strip(), request.form.get("password", "")
    allowed = set(assignable_roles())
    wanted = request.form.getlist("roles") or [request.form.get("role", "trainer")]   # Rückfall: Einzel-Feld 'role'
    roles = [r for r in wanted if r in allowed]
    if len(roles) != len(wanted):      # z. B. Manager will einen Admin anlegen: kein stiller Rückfall
        abort(403)
    if not roles:
        abort(403)
    if is_admin():
        vereine = load_vereine()
        vid = request.form.get("verein", "")
        if vid not in vereine:
            vid = next(iter(vereine), None)
    else:
        vid = verein_of(cur())      # Manager: immer eigener Verein
    users = load_users()
    if u and len(p) >= MIN_PW and u not in users and vid:
        users[u] = {"hash": generate_password_hash(p),
                    "roles": sorted(set(roles), key=ROLES.index), "verein": vid}
        email = (request.form.get("email") or "").strip()[:200]
        if email:
            users[u]["email"] = email
        if "spieler" in roles:
            users[u]["consent"] = {"status": "fehlt"}
        save_users(users)
        audit("user_add", u, ",".join(roles))
    return redirect(url_for("admin"))


@app.route("/admin/trainer", methods=["POST"])
def admin_trainer():
    """Trainer-Zuordnung eines Spielers setzen (mehrere möglich)."""
    u = request.form.get("username", "")
    if not can_manage_user(u):
        abort(403)
    users = load_users()
    if u in users and _rec_has(users[u], "spieler"):
        valid_tr = set(trainers_in_verein(users[u].get("verein")))
        trs = sorted(t for t in request.form.getlist("trainers") if t in valid_tr)
        if trs:
            users[u]["trainers"] = trs
        else:
            users[u].pop("trainers", None)
        users[u].pop("trainer", None)       # Alt-Feld entfernen
        save_users(users)
    return redirect(url_for("admin"))


@app.route("/admin/role", methods=["POST"])
def admin_role():
    u = request.form.get("username", "")
    if not can_manage_user(u):
        abort(403)
    allowed = set(assignable_roles())
    roles = sorted({r for r in request.form.getlist("roles") if r in allowed}, key=ROLES.index)
    users = load_users()
    if u in users and roles:
        users[u]["roles"] = roles
        users[u].pop("role", None)      # Alt-Feld entfernen, 'roles' ist maßgeblich
        save_users(users)
        audit("role_change", u, ",".join(roles))
    return redirect(url_for("admin"))


@app.route("/admin/consent", methods=["POST"])
def admin_consent():
    """Einwilligungsstatus eines Spielers setzen (Admin/Manager im eigenen Verein)."""
    u = request.form.get("username", "")
    if not can_manage_user(u):
        abort(403)
    st = request.form.get("status", "")
    if st not in CONSENT_STATES:
        abort(400)
    users = load_users()
    if u in users:
        users[u]["consent"] = {"status": st, "date": datetime.date.today().isoformat(),
                               "by": cur(), "note": (request.form.get("note") or "").strip()[:200]}
        save_users(users)
        audit("consent_change", u, st)
        if st != "erteilt":
            # Widerruf/fehlend: Einzel-Freigaben und Track-Zuordnungen sofort entfernen
            for mm in matches.values():
                if u in (mm.get("shared") or []):
                    mm["shared"] = [x for x in mm["shared"] if x != u]
                    save_match_meta(mm)
            for j in jobs.values():
                pl = j.get("players") or {}
                hit = [tid for tid, rec in pl.items() if rec.get("user") == u]
                if hit:
                    for tid in hit:
                        pl.pop(tid, None)
                    _save_players(j)
    if request.form.get("ajax"):
        return jsonify(ok=True, status=st)
    return redirect(url_for("admin"))


@app.route("/admin/email", methods=["POST"])
def admin_email():
    """E-Mail-Adresse setzen (eigene, oder als Admin/Manager für verwaltete Nutzer)."""
    u = request.form.get("username", "") or cur()
    if u != cur() and not can_manage_user(u):
        abort(403)
    users = load_users()
    if u in users:
        email = (request.form.get("email") or "").strip()[:200]
        if email:
            users[u]["email"] = email
        else:
            users[u].pop("email", None)
        save_users(users)
    return redirect(url_for("admin"))


@app.route("/admin/delete", methods=["POST"])
def admin_delete():
    u = request.form.get("username", "")
    if not can_manage_user(u):
        abort(403)
    if delete_user(u):
        audit("user_delete", u)
        if u == cur():
            session.pop("user", None)
            return redirect(url_for("login"))
    return redirect(url_for("admin"))


def delete_user(u):
    """Konto löschen inkl. Löschkonzept (Gruppen, Freigaben, Marker, Skizzen, Zuordnungen)."""
    users = load_users()
    if u not in users or len(users) <= 1:
        return False
    users.pop(u)
    # Reste aufräumen, damit der Nutzer nirgends als „Geist" hängen bleibt:
    for rec in users.values():
        tr = rec.get("trainers")
        if isinstance(tr, list) and u in tr:
            rec["trainers"] = [t for t in tr if t != u]
        elif rec.get("trainer") == u:
            rec["trainer"] = ""
    save_users(users)
    purge_user_data(u)
    return True


def rename_user(old, new):
    """Benutzername überall umziehen: Konto, Gruppen, Trainer-Listen, Spiele (Besitzer,
    Freigaben, Szenen, Skizzen), Analysen (gestartet von, Spieler-Zuordnungen, Ablehnungen),
    Download-Links, Protokoll. Passwort und alles Weitere bleiben."""
    users = load_users()
    if old not in users or new in users or not new:
        return False
    users[new] = users.pop(old)
    for rec in users.values():
        tr = rec.get("trainers")
        if isinstance(tr, list) and old in tr:
            rec["trainers"] = sorted(new if t == old else t for t in tr)
        elif rec.get("trainer") == old:
            rec["trainer"] = new
    save_users(users)
    g = load_groups()
    gch = False
    for grp in g.values():
        for kind in ("players", "trainers"):
            lst = grp.get(kind) or []
            if old in lst:
                grp[kind] = sorted(new if x == old else x for x in lst)
                gch = True
    if gch:
        save_groups(g)
    for mm in matches.values():
        ch = False
        if mm.get("owner") == old:
            mm["owner"] = new
            ch = True
        if old in (mm.get("shared") or []):
            mm["shared"] = sorted(new if x == old else x for x in mm["shared"])
            ch = True
        for key in ("user_highlights", "sketches"):
            d = mm.get(key) or {}
            if old in d:
                d[new] = d.pop(old)
                ch = True
        if ch:
            save_match_meta(mm)
    for j in jobs.values():
        ch = False
        if j.get("started_by") == old:
            j["started_by"] = new
            ch = True
        for rec in (j.get("players") or {}).values():
            for k in ("user", "by"):
                if rec.get(k) == old:
                    rec[k] = new
                    ch = True
        for tid, us in list((j.get("rejected") or {}).items()):
            if old in us:
                j["rejected"][tid] = sorted(new if x == old else x for x in us)
                ch = True
        if ch:
            save_job_meta(j)
    for t, d in store.all_rows("shares").items():
        if d.get("created_by") == old:
            d["created_by"] = new
            store.put_row("shares", t, d)
    store.audit_rename(old, new)
    return True


def purge_user_data(u):
    """Löschkonzept: alles entfernen, was an einem Konto hängt (Gruppen, Freigaben,
    Marker, Skizzen, Track-Zuordnungen); Ball-Labels und Protokoll werden anonymisiert."""
    g = load_groups()
    gch = False
    for grp in g.values():
        for kind in ("players", "trainers"):
            lst = grp.get(kind) or []
            if u in lst:
                grp[kind] = [x for x in lst if x != u]
                gch = True
    if gch:
        save_groups(g)
    for mm in matches.values():
        ch = False
        if u in (mm.get("shared") or []):
            mm["shared"] = [x for x in mm["shared"] if x != u]
            ch = True
        if u in (mm.get("user_highlights") or {}):
            mm["user_highlights"].pop(u, None)
            ch = True
        sk = (mm.get("sketches") or {}).get(u)
        if sk:
            for x in sk:
                for ext in ("jpg", "png"):
                    try:
                        (SKETCH_DIR / f"{mm['id']}_{x['id']}.{ext}").unlink()
                    except OSError:
                        pass
            mm["sketches"].pop(u, None)
            ch = True
        if ch:
            save_match_meta(mm)
    for j in jobs.values():
        pl = j.get("players") or {}
        hit = [tid for tid, rec in pl.items() if rec.get("user") == u]
        if hit:
            for tid in hit:
                pl.pop(tid, None)
            _save_players(j)
        if j.get("started_by") == u:
            j["started_by"] = "[gelöscht]"
        # Ball-Labels: Inhalt bleibt (Trainingsdaten ohne Personenbezug), Name weg
        lp = Path(_label_file(j))
        if lp.exists():
            try:
                lines = lp.read_text(encoding="utf-8").splitlines()
                out = []
                for ln in lines:
                    try:
                        r = json.loads(ln)
                        if r.get("user") == u:
                            r["user"] = "[gelöscht]"
                        out.append(json.dumps(r))
                    except Exception:
                        pass
                lp.write_text("\n".join(out) + ("\n" if out else ""), encoding="utf-8")
            except OSError:
                pass
    ACTIVITY.pop(u, None)
    anonymize_audit(u)


def user_data_export(u):
    """Auskunft: alles, was zu einem Konto gespeichert ist (ohne Passwort-Hash)."""
    users = load_users()
    rec = dict(users.get(u) or {})
    rec.pop("hash", None)
    out = {"konto": {"name": u, **rec}, "exportiert": datetime.datetime.now().isoformat(timespec="seconds"),
           "gruppen": [{"name": g.get("name"), "verein": verein_name(g.get("verein")),
                        "als": "Trainer" if u in (g.get("trainers") or []) else "Spieler"}
                       for g in load_groups().values()
                       if u in (g.get("players") or []) or u in (g.get("trainers") or [])],
           "spiele": [], "zuordnungen": [], "ball_labels": 0, "protokoll": read_audit(100000, user=u)[::-1]}
    for mm in matches.values():
        entry = {}
        if mm.get("owner") == u:
            entry["besitzer"] = True
        if u in (mm.get("shared") or []):
            entry["freigegeben"] = True
        hl = (mm.get("user_highlights") or {}).get(u)
        if hl:
            entry["marker"] = hl
        sk = (mm.get("sketches") or {}).get(u)
        if sk:
            entry["skizzen"] = sk
        if entry:
            entry.update(spiel=f"{mm.get('home')} vs {mm.get('away')}", datum=mm.get("date"), id=mm["id"])
            out["spiele"].append(entry)
    for j in jobs.values():
        for tid, r in (j.get("players") or {}).items():
            if r.get("user") == u:
                mm = matches.get(j.get("match_id")) or {}
                out["zuordnungen"].append({"analyse": j["id"], "spiel": f"{mm.get('home')} vs {mm.get('away')}",
                                           "track": tid, "durch": r.get("by"), "wann": r.get("ts")})
        lp = Path(_label_file(j))
        if lp.exists():
            out["ball_labels"] += sum(1 for ln in lp.read_text(encoding="utf-8").splitlines()
                                      if f'"user": "{u}"' in ln)
    return out


@app.route("/admin/export/<name>")
def admin_export(name):
    if not can_manage_user(name):
        abort(403)
    audit("user_export", name)
    data = json.dumps(user_data_export(name), indent=2, ensure_ascii=False)
    return app.response_class(data, mimetype="application/json",
                              headers={"Content-Disposition": f'attachment; filename="auskunft_{secure_filename(name)}.json"'})


@app.route("/me/export")
def me_export():
    """Jeder Nutzer kann seine eigenen Daten exportieren (Recht auf Auskunft)."""
    audit("self_export", cur())
    data = json.dumps(user_data_export(cur()), indent=2, ensure_ascii=False)
    return app.response_class(data, mimetype="application/json",
                              headers={"Content-Disposition": f'attachment; filename="meine_daten_{secure_filename(cur())}.json"'})


@app.route("/admin/password", methods=["POST"])
def admin_password():
    me, p = cur(), request.form.get("password", "")
    users = load_users()
    if me in users and len(p) >= MIN_PW:
        users[me]["hash"] = generate_password_hash(p)
        save_users(users)
        audit("password_change", me)
    return redirect(url_for("admin"))


@app.route("/admin/setpw", methods=["POST"])
def admin_setpw():
    """Passwort eines anderen Nutzers zurücksetzen (Admin global, Manager im Verein)."""
    u, p = request.form.get("username", ""), request.form.get("password", "")
    if not can_manage_user(u):
        abort(403)
    users = load_users()
    if u in users and len(p) >= MIN_PW:
        users[u]["hash"] = generate_password_hash(p)
        save_users(users)
        audit("password_reset", u)
    return redirect(url_for("admin"))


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
