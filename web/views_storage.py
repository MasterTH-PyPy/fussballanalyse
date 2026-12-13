"""Speicher, Aufräumen (Löschkonzept), Housekeeping, Qualitäts- und Protokoll-APIs."""
import datetime
import shutil
import threading
import time
from pathlib import Path

from flask import abort, jsonify, request

from core import DATA, app, job_label, jobs, load_settings, matches, preset_label, remove_core_dumps
from auth import (audit, cur, is_admin, is_manager, manageable_users, prune_audit, read_audit, require)
from engine import _cleanup_clips
from persist import match_analyses, save_match_meta
from views_match import _VIDEO_EXT, job_quality
from views_upload import _cleanup_uploads
import preview                        # noqa: E402
import quality as quality_mod   # noqa: E402  (Projektroot, sys.path in core)

# ── Speicher + Aufräumen (Löschkonzept) ───────────────────────────────────────
def _size(paths):
    tot = 0
    for p in paths:
        try:
            tot += p.stat().st_size
        except OSError:
            pass
    return tot


def match_storage(m):
    """Belegung je Spiel: Video + Analysen (Hardlinks zählen einmal über inode)."""
    seen, tot, video = set(), 0, 0
    for p in DATA.glob(m["id"] + "_*"):
        try:
            st = p.stat()
        except OSError:
            continue
        if st.st_ino in seen:
            continue
        seen.add(st.st_ino)
        tot += st.st_size
        if p.suffix.lower() in _VIDEO_EXT:
            video += st.st_size
    for j in match_analyses(m["id"]):
        for p in DATA.glob(j["id"] + "_*"):
            try:
                st = p.stat()
            except OSError:
                continue
            if st.st_ino in seen:
                continue
            seen.add(st.st_ino)
            tot += st.st_size
    return tot, video


def match_age_days(m):
    """Alter in Tagen ab Spieldatum (sonst Anlagedatum)."""
    d = m.get("date")
    try:
        if d:
            return (datetime.date.today() - datetime.date.fromisoformat(d)).days
    except ValueError:
        pass
    return int((time.time() - (m.get("created") or time.time())) / 86400)


def delete_match_video(m, reason="Aufbewahrungsfrist"):
    """Video eines Spiels (+ Analyse-Hardlinks + Roh-JSONL) löschen; Marker, Skizzen,
    Ergebnisse und Heatmap-Daten bleiben. Das Spiel bleibt sichtbar, nur ohne Video."""
    n = 0
    keep = load_settings().get("retention_keep_preview", True) and preview.has_preview(m)
    keep_path = Path(m["preview"]).resolve() if keep else None
    for p in list(DATA.glob(m["id"] + "_*")):
        if p.suffix.lower() in _VIDEO_EXT and p.resolve() != keep_path:
            try:
                p.unlink()
                n += 1
            except OSError:
                pass
    for j in match_analyses(m["id"]):
        for p in list(DATA.glob(j["id"] + "_*")):
            if p.suffix.lower() in _VIDEO_EXT or p.name.endswith("_raw.jsonl"):
                try:
                    p.unlink()
                    n += 1
                except OSError:
                    pass
        j["video_deleted"] = True
    if keep:
        # die Wiedergabe-Fassung wird zum Video des Spiels: anschauen, Marker, Clips gehen weiter,
        # nur eine neue Analyse liefe in dieser Auflösung
        m["video"] = m["preview"]
        m["orig_deleted"] = {"when": datetime.date.today().isoformat(), "reason": reason}
    else:
        m["video"] = None
        m["video_deleted"] = {"when": datetime.date.today().isoformat(), "reason": reason}
    save_match_meta(m)
    audit("video_retention_delete", m["id"], f"{m.get('home')} vs {m.get('away')} · {reason}", user="system")
    return n


def housekeeping():
    """Täglich: Videos nach Frist löschen, Protokoll kürzen, Clips aufräumen."""
    st = load_settings()
    days = int(st.get("retention_video_days") or 0)
    done = 0
    remove_core_dumps()
    from views_download import prune_shares
    prune_shares()
    if days > 0:
        for m in list(matches.values()):
            if m.get("video") and match_age_days(m) > days:
                delete_match_video(m)
                done += 1
    prune_audit(int(st.get("audit_retention_days") or 180))
    _cleanup_clips(int(st.get("retention_clip_hours") or 1) * 3600)
    _cleanup_uploads()
    return done


def _housekeeping_loop():
    time.sleep(120)
    while True:
        try:
            housekeeping()
        except Exception as e:
            print(f"[housekeeping] {e}")
        time.sleep(6 * 3600)


def start_housekeeping():
    threading.Thread(target=_housekeeping_loop, daemon=True).start()


@app.route("/admin/storage")
def admin_storage():
    require(is_admin())
    du = shutil.disk_usage(str(DATA))
    st = load_settings()
    days = int(st.get("retention_video_days") or 0)
    rows = []
    for m in matches.values():
        tot, vid = match_storage(m)
        age = match_age_days(m)
        rows.append({"mid": m["id"], "match": f"{m.get('home', '?')} vs {m.get('away', '?')}",
                     "date": m.get("date") or "", "age": age, "total": tot, "video": vid,
                     "has_video": bool(m.get("video")), "deleted": m.get("video_deleted"),
                     "due_in": (days - age) if (days and m.get("video")) else None})
    rows.sort(key=lambda r: -r["total"])
    other = _size(p for p in DATA.iterdir() if p.is_file() and "_" in p.name
                  and p.name.split("_", 1)[0] not in matches and p.name.split("_", 1)[0] not in jobs)
    return jsonify(disk={"total": du.total, "used": du.used, "free": du.free},
                   matches=rows, other=other, retention_days=days)


@app.route("/admin/cleanup", methods=["POST"])
def admin_cleanup():
    """Jetzt aufräumen (Frist anwenden) oder ein bestimmtes Video löschen."""
    require(is_admin())
    mid = request.form.get("mid")
    if mid:
        m = matches.get(mid)
        if not m or not m.get("video"):
            abort(404)
        n = delete_match_video(m, reason=f"manuell durch {cur()}")
        return jsonify(ok=True, deleted=n)
    n = housekeeping()
    return jsonify(ok=True, videos=n)


@app.route("/admin/quality")
def admin_quality():
    """Trefferquote der Automatik über alle Spiele mit genug Trainer-Markern."""
    require(is_admin())
    rows, per = [], {}
    for j in jobs.values():
        mm = matches.get(j.get("match_id"))
        q = job_quality(j, mm)
        if not q or not q.get("enough"):
            continue
        rows.append({"jid": j["id"], "mid": mm["id"], "match": f"{mm.get('home', '?')} vs {mm.get('away', '?')}",
                     "analysis": job_label(j), "preset": j.get("preset", ""),
                     "n_scenes": q["n_scenes"], "scenes_hit": q["scenes_hit"], "recall": q["recall"],
                     "n_highlights": q["n_highlights"], "highlights_hit": q["highlights_hit"],
                     "precision": q["precision"], "f1": q["f1"],
                     "shot_recall": q["shots"]["recall"], "shot_precision": q["shots"]["precision"]})
        per.setdefault(j.get("preset") or "—", []).append(q)
    rows.sort(key=lambda r: r["match"])
    by_preset = []
    for k, lst in per.items():
        a = quality_mod.aggregate(lst)
        if a:
            by_preset.append({"preset": preset_label(k), **a})
    return jsonify(rows=rows, by_preset=by_preset)


@app.route("/admin/audit")
def admin_audit():
    require(is_admin() or is_manager())
    rows = read_audit(limit=int(request.args.get("limit", 300)), user=request.args.get("user", ""),
                      action=request.args.get("action", ""), target=request.args.get("target", ""))
    if not is_admin():                      # Manager: nur Nutzer des eigenen Vereins
        mine = set(manageable_users()) | {cur()}
        rows = [r for r in rows if r.get("user") in mine]
    return jsonify(rows=rows)
