"""Upload in Stücken (fortsetzbar) und Upload-Fenster."""
import json
import os
import re
import shutil
import time
import uuid

from flask import abort, jsonify, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

from core import DATA, MAX_VIDEO_BYTES, app, matches
from auth import audit, can_analyze, cur, is_admin, require
from engine import probe_video
from persist import delete_prefix, save_match_meta
from views_match import _VIDEO_EXT
import preview                        # noqa: E402

@app.route("/match/<mid>/import", methods=["POST"])
def match_import(mid):
    """Admin: ein bereits in /data liegendes Video für dieses Spiel übernehmen."""
    m = matches.get(mid)
    if not m:
        abort(404)
    require(is_admin())
    name = (request.form.get("file") or "").strip()
    if not name or "/" in name or "\\" in name or name.startswith("."):
        abort(400, "Ungültiger Dateiname.")
    src = DATA / name
    if (not src.is_file() or src.suffix.lower() not in _VIDEO_EXT
            or DATA.resolve() not in src.resolve().parents):
        abort(400, "Datei nicht in /data gefunden.")
    if src.name.startswith(m["id"] + "_"):
        abort(400, "Bitte die Quelldatei vorher umbenennen (Namenskonflikt).")
    delete_prefix(m["id"] + "")      # evtl. altes Match-Video weg (nur mid_*, nicht jid_*)
    preview.drop(m)
    safe = secure_filename(name) or "video.mp4"
    dest = DATA / f"{m['id']}_{safe}"
    try:
        if dest.exists():
            dest.unlink()
        os.link(str(src), str(dest))     # Hardlink: kein doppelter Speicher
    except OSError:
        shutil.copy2(str(src), str(dest))
    ok, fps, total, w, h = probe_video(dest)
    if not ok or total <= 0:
        try:
            dest.unlink()        # nur den Hardlink entfernen — Quelldatei bleibt
        except OSError:
            pass
        abort(400, "Video nicht lesbar — defekt oder noch nicht fertig kopiert. "
                   "Bitte prüfen, dass die Datei vollständig in /data liegt, und erneut versuchen.")
    m.update(video=str(dest), filename=safe, fps=fps, total=total, width=w, height=h)
    m.pop("orig_deleted", None)
    save_match_meta(m)
    preview.enqueue(m)
    return redirect(url_for("match_page", mid=mid))


@app.route("/match/<mid>/upload", methods=["POST"])
def match_upload(mid):
    m = matches.get(mid)
    if not m:
        abort(404)
    require(can_analyze() and (is_admin() or cur() == m.get("owner")))
    f = request.files.get("video")
    if not f or not f.filename:
        abort(400, "Kein Video erhalten.")
    name = secure_filename(f.filename) or "video.mp4"
    UPLOAD_TMP.mkdir(exist_ok=True)
    tmp = UPLOAD_TMP / f"direct_{uuid.uuid4().hex}"
    f.save(str(tmp))
    if not _finish_upload(m, tmp, name):
        abort(400, "Video nicht lesbar — die Datei scheint defekt oder unvollständig. "
                   "Bitte erneut und vollständig hochladen.")
    return redirect(url_for("match_page", mid=mid))


# ── Upload in Stücken (robust gegen Proxy-Limits, Timeouts und Funklöcher) ────
UPLOAD_TMP = DATA / "tmp_uploads"
UPLOAD_CHUNK = 32 * 1024 * 1024


def _finish_upload(m, src, name):
    """Hochgeladene Datei als Spielvideo übernehmen (gemeinsam für Direkt- und Stück-Upload)."""
    delete_prefix(m["id"] + "")  # evtl. altes Video weg — nur mid_*, nicht Analysen (jid_*)
    preview.drop(m)
    dest = DATA / f"{m['id']}_{name}"
    shutil.move(str(src), str(dest))
    ok, fps, total, w, h = probe_video(dest)
    if not ok or total <= 0:
        try:
            dest.unlink()
        except OSError:
            pass
        save_match_meta(m)
        return False
    m.update(video=str(dest), filename=name, fps=fps, total=total, width=w, height=h)
    m.pop("video_deleted", None)
    m.pop("orig_deleted", None)
    save_match_meta(m)
    audit("video_upload", m["id"], name)
    preview.enqueue(m)
    return True


@app.route("/match/<mid>/upload_window")
def match_upload_window(mid):
    """Upload in eigenem Fenster, damit der Haupttab frei bleibt (Browser-Uploads hängen an ihrer Seite)."""
    m = matches.get(mid)
    if not m:
        abort(404)
    require(can_analyze() and (is_admin() or cur() == m.get("owner")))
    return render_template("upload.html", m=m, popup=True)


@app.route("/match/<mid>/upload_chunk", methods=["POST"])
def match_upload_chunk(mid):
    """Ein Stück einer Datei: uid (Upload-Kennung), idx (0-basiert), total (Anzahl Stücke),
    name, size. Jedes Stück wird an seiner Position geschrieben — Wiederholungen und
    Reihenfolge sind egal. Beim letzten fehlenden Stück wird das Video übernommen."""
    m = matches.get(mid)
    if not m:
        abort(404)
    require(can_analyze() and (is_admin() or cur() == m.get("owner")))
    uid = re.sub(r"[^a-f0-9]", "", request.form.get("uid", ""))[:32]
    try:
        idx, total, size = int(request.form["idx"]), int(request.form["total"]), int(request.form["size"])
    except (KeyError, ValueError):
        return jsonify(error="Stück-Upload: Felder idx/total/size fehlen oder sind ungültig."), 400
    if not uid:
        return jsonify(error="Stück-Upload: Upload-Kennung fehlt."), 400
    if idx < 0 or idx >= total or total <= 0 or size <= 0:
        return jsonify(error=f"Stück-Upload: ungültige Stücknummer {idx}/{total} oder Größe {size}."), 400
    if size > MAX_VIDEO_BYTES:
        return jsonify(error=f"Video zu groß: {size / 1024 ** 3:.1f} GB, erlaubt sind {MAX_VIDEO_BYTES / 1024 ** 3:.0f} GB "
                             f"(MAX_VIDEO_GB in .env)."), 400
    chunk = request.files.get("chunk")
    if not chunk:
        return jsonify(error="Stück-Upload: kein Datenstück erhalten."), 400
    name = secure_filename(request.form.get("name", "")) or "video.mp4"
    UPLOAD_TMP.mkdir(exist_ok=True)
    part, meta_p = UPLOAD_TMP / f"{uid}.part", UPLOAD_TMP / f"{uid}.json"
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
    except Exception:
        meta = {"name": name, "size": size, "total": total, "got": [], "user": cur(), "mid": mid, "ts": time.time()}
    if meta.get("user") != cur() or meta.get("mid") != mid:
        abort(403)
    data = chunk.read()
    with open(part, "r+b" if part.exists() else "wb") as f:
        f.seek(idx * UPLOAD_CHUNK)
        f.write(data)
    got = set(meta.get("got") or [])
    got.add(idx)
    meta["got"], meta["ts"] = sorted(got), time.time()
    meta_p.write_text(json.dumps(meta), encoding="utf-8")
    if len(got) < total:
        return jsonify(ok=True, received=len(got), total=total)
    # vollständig: Größe prüfen und übernehmen
    try:
        with open(part, "r+b") as f:
            f.truncate(size)
    except OSError:
        pass
    meta_p.unlink(missing_ok=True)
    if not _finish_upload(m, part, meta.get("name") or name):
        return jsonify(error="Video nicht lesbar — die Datei scheint defekt oder unvollständig."), 400
    return jsonify(ok=True, done=True)


@app.route("/match/<mid>/upload_status")
def match_upload_status(mid):
    """Welche Stücke eines unterbrochenen Uploads sind schon da (zum Fortsetzen)."""
    m = matches.get(mid)
    if not m:
        abort(404)
    require(can_analyze() and (is_admin() or cur() == m.get("owner")))
    uid = re.sub(r"[^a-f0-9]", "", request.args.get("uid", ""))[:32]
    try:
        meta = json.loads((UPLOAD_TMP / f"{uid}.json").read_text(encoding="utf-8"))
        if meta.get("user") != cur() or meta.get("mid") != mid:
            abort(403)
        return jsonify(got=meta.get("got") or [], total=meta.get("total"), size=meta.get("size"), name=meta.get("name"))
    except FileNotFoundError:
        return jsonify(got=[], total=None)


def _cleanup_uploads(max_age=86400):
    """Liegengebliebene Teil-Uploads nach einem Tag entfernen."""
    if not UPLOAD_TMP.exists():
        return
    now = time.time()
    for p in UPLOAD_TMP.iterdir():
        try:
            if now - p.stat().st_mtime > max_age:
                p.unlink()
        except OSError:
            pass
