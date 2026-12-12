"""Trainer-Skizzen und Zeichenansicht."""
import base64
import re
import time
import uuid

from flask import abort, jsonify, render_template, request, send_file, url_for

from core import DATA, SKETCH_DIR, app, matches
from auth import can_manage, can_view, cur, require
from persist import save_match_meta
import store   # noqa: E402  (Projektroot, sys.path in core)

def _sketch_owner(m, sid):
    for by, lst in (m.get("sketches") or {}).items():
        if any(x["id"] == sid for x in lst):
            return by
    return None


def _sketch_list(m):
    me = cur()
    out = []
    for by, lst in (m.get("sketches") or {}).items():
        for s in lst:
            out.append({"id": s["id"], "t": s["t"], "by": by, "mine": by == me,
                        "created": s.get("created", 0),
                        "url": url_for("sketch_png", mid=m["id"], sid=s["id"])})
    out.sort(key=lambda s: s["t"])
    return out


@app.route("/match/<mid>/sketches")
def sketches_list(mid):
    m = matches.get(mid)
    if not m:
        abort(404)
    require(can_view(m))
    return jsonify(sketches=_sketch_list(m))


def _match_or_load(mid):
    """Match aus dem Speicher, sonst von der Platte nachladen (Robustheit)."""
    m = matches.get(mid)
    if m:
        return m
    m = store.get_row("matches", mid)
    if m:
        try:
            m["id"] = mid
            m.setdefault("marks", {})
            m.setdefault("user_highlights", {})
            m.setdefault("shared", [])
            if not isinstance(m.get("sketches"), dict):   # alt gespeichert als null -> Dict
                m["sketches"] = {}
            m["shared_groups"] = [g for g in (m.get("shared_groups") or []) if isinstance(g, str)]
            vids = [q for q in DATA.glob(mid + "_*") if q.suffix.lower() in
                    {".mp4", ".mkv", ".avi", ".mov", ".m4v"}]
            m["video"] = str(vids[0]) if vids else m.get("video")
            matches[mid] = m
            return m
        except Exception:
            return None
    return None


@app.route("/match/<mid>/sketch/save", methods=["POST"])
def sketch_save(mid):
    m = _match_or_load(mid)
    if not m:
        abort(404)
    require(can_manage(m))      # Skizzen erstellen nur Trainer/Verwalter
    f = request.files.get("img")
    if f is not None:                       # bevorzugt: Datei-Upload (umgeht Formular-Limits)
        raw = f.read()
        ext = "png" if "png" in (f.mimetype or "").lower() else "jpg"
    else:                                   # Rückfall: data-URL im Formularfeld
        data = request.form.get("img", "")
        if data.startswith("data:image/jpeg;base64,"):
            ext = "jpg"
        elif data.startswith("data:image/png;base64,"):
            ext = "png"
        else:
            abort(400, "Kein Bild.")
        try:
            raw = base64.b64decode(data.split(",", 1)[1])
        except Exception:
            abort(400, "Bild defekt.")
    if not raw or len(raw) > 16 * 1024 * 1024:
        abort(400, "Bild leer oder zu groß.")
    try:
        t = round(float(request.form.get("t", "0")), 2)
    except ValueError:
        t = 0.0
    sid = request.form.get("id", "").strip()
    me = cur()
    if sid:
        owner = _sketch_owner(m, sid)
        if owner is None or (owner != me and not can_manage(m)):
            abort(403)
        rec = next((x for x in m["sketches"][owner] if x["id"] == sid), None)
        if rec:
            rec["t"] = t
    else:
        if not re.fullmatch(r"[0-9a-f]{12}", sid or "x"):
            sid = uuid.uuid4().hex[:12]
        sk = m.get("sketches")
        if not isinstance(sk, dict):            # robust gegen alt gespeichertes null
            sk = m["sketches"] = {}
        sk.setdefault(me, []).append(
            {"id": sid, "t": t, "created": time.time()})
    SKETCH_DIR.mkdir(exist_ok=True)
    (SKETCH_DIR / f"{mid}_{sid}.{ext}").write_bytes(raw)
    other = SKETCH_DIR / f"{mid}_{sid}.{'png' if ext == 'jpg' else 'jpg'}"
    if other.exists():                 # altes Format beim Überschreiben entfernen
        try:
            other.unlink()
        except OSError:
            pass
    save_match_meta(m)
    return jsonify(ok=True, id=sid, sketches=_sketch_list(m))


def _sketch_file(mid, sid):
    for ext, mime in (("jpg", "image/jpeg"), ("png", "image/png")):
        p = SKETCH_DIR / f"{mid}_{sid}.{ext}"
        if p.exists():
            return p, mime
    return None, None


@app.route("/match/<mid>/sketch/del", methods=["POST"])
def sketch_del(mid):
    m = matches.get(mid)
    if not m:
        abort(404)
    require(can_manage(m))
    sid = request.form.get("id", "").strip()
    owner = _sketch_owner(m, sid)
    if owner is not None and (owner == cur() or can_manage(m)):
        m["sketches"][owner] = [x for x in m["sketches"][owner] if x["id"] != sid]
        for ext in ("jpg", "png"):
            try:
                (SKETCH_DIR / f"{mid}_{sid}.{ext}").unlink()
            except OSError:
                pass
        save_match_meta(m)
    return jsonify(ok=True, sketches=_sketch_list(m))


@app.route("/match/<mid>/sketch/<sid>")
def sketch_png(mid, sid):
    m = matches.get(mid)
    if not m:
        abort(404)
    require(can_view(m))
    if not re.fullmatch(r"[0-9a-f]{6,32}", sid):
        abort(404)
    p, mime = _sketch_file(mid, sid)
    if not p:
        abort(404)
    return send_file(str(p), mimetype=mime, conditional=False)


@app.route("/match/<mid>/draw")
def match_draw(mid):
    """Eigene Zeichen-Seite (statt Overlay): Standbild + Malwerkzeuge."""
    m = matches.get(mid)
    if not m or not m.get("video"):
        abort(404)
    require(can_view(m))
    sid = (request.args.get("id") or "").strip()
    job = (request.args.get("job") or "").strip()
    try:
        t = max(0.0, float(request.args.get("t", "0")))
    except ValueError:
        t = 0.0
    if sid:
        owner = _sketch_owner(m, sid)
        if owner is None:
            abort(404)
        rec = next((x for x in m["sketches"][owner] if x["id"] == sid), None)
        if rec:
            t = rec["t"]
        bg_url = url_for("sketch_png", mid=mid, sid=sid)
    else:
        if not can_manage(m):      # neue Skizze nur Trainer/Verwalter
            abort(403)
        bg_url = url_for("match_frame", mid=mid) + f"?t={t:.2f}"
    return render_template("draw.html", m=m, job=job, sid=sid, t=t,
                           bg_url=bg_url, can_edit=can_manage(m))
