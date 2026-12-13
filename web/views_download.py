"""Passwortgeschützte Download-Links: ein Spielvideo (Wiedergabe-Fassung, Admin auch Original)
an Trainer anderer Vereine weitergeben, ohne dass die ein Konto brauchen.

Link = zufälliges Token, Passwort als Hash, Ablaufdatum, Zähler. Der Abruf läuft ohne Login:
Passwortseite -> Prüfung -> signierte Freigabe im Session-Cookie -> Datei (per send_video, also
auch über X-Accel). Fehlversuche werden je Link+IP gebremst wie beim Login."""
import secrets
import time
from datetime import datetime
from pathlib import Path

from flask import Response, abort, redirect, render_template, request, session, url_for
from flask import g as flask_g
from werkzeug.security import check_password_hash, generate_password_hash

from auth import audit, can_manage, cur, is_admin, login_blocked, login_failed, login_ok, require, _client_ip
from core import app, load_settings, matches, send_video
import preview                        # noqa: E402
import store                          # noqa: E402

MIN_PW = 6
DAYS = (1, 7, 30, 90)


def _links_of(mid):
    return {t: d for t, d in store.all_rows("shares").items() if d.get("match_id") == mid}


def _expired(d):
    return d.get("expires", 0) and d["expires"] < time.time()


def _source(m, d):
    if d.get("kind") == "orig" and m.get("video") and Path(m["video"]).exists():
        return m["video"]
    return preview.playback_source(m)


def _ext_name(m, d):
    src = _source(m, d)
    base = f"{m.get('date', '')}_{m.get('home', '')}_vs_{m.get('away', '')}".replace(" ", "_").replace("/", "-")
    return base.strip("_") + Path(src).suffix.lower() if src else "video.mp4"


def _base_url():
    """Öffentliche Adresse: die Adresse der aktuellen Anfrage (Vereins-Subdomain, hinter dem
    Proxy per X-Forwarded-*), außerhalb einer Anfrage die Basis-Domain aus den Einstellungen."""
    try:
        root = request.url_root.rstrip("/")
        if request.headers.get("X-Forwarded-Proto", "").lower() == "https" and root.startswith("http://"):
            root = "https://" + root[7:]          # hinter dem Reverse-Proxy
        return root
    except RuntimeError:
        bd = (load_settings().get("base_domain") or "").strip().rstrip("/")
        return ("https://" + bd) if bd else ""


def match_links(m):
    """Für die Spielseite: Links mit lesbaren Feldern."""
    out = []
    base = _base_url()
    for t, d in sorted(_links_of(m["id"]).items(), key=lambda kv: kv[1].get("created", 0), reverse=True):
        out.append(dict(d, token=t, url=f"{base}/dl/{t}",
                        expires_txt=datetime.fromtimestamp(d["expires"]).strftime("%d.%m.%Y") if d.get("expires") else "—",
                        expired=bool(_expired(d))))
    return out


@app.route("/match/<mid>/dl/create", methods=["POST"])
def dl_create(mid):
    m = matches.get(mid)
    if not m:
        abort(404)
    require(can_manage(m))
    pw = request.form.get("password") or ""
    if len(pw) < MIN_PW:
        abort(400, f"Passwort: mindestens {MIN_PW} Zeichen.")
    kind = "orig" if request.form.get("kind") == "orig" and is_admin() else "preview"
    if not _source(m, {"kind": kind}):
        abort(400, "Kein Video vorhanden.")
    try:
        days = int(request.form.get("days") or 7)
    except ValueError:
        days = 7
    days = days if days in DAYS else 7
    token = secrets.token_urlsafe(18)
    store.put_row("shares", token, {
        "match_id": mid, "kind": kind, "pw": generate_password_hash(pw), "note": (request.form.get("note") or "")[:80],
        "created": time.time(), "created_by": cur(), "expires": time.time() + days * 86400, "downloads": 0})
    audit("dl_create", mid, f"{kind}, {days} Tage, {request.form.get('note') or ''}")
    return redirect(url_for("match_page", mid=mid) + "#dl")


@app.route("/match/<mid>/dl/<token>/delete", methods=["POST"])
def dl_delete(mid, token):
    m = matches.get(mid)
    d = store.get_row("shares", token)
    if not m or not d or d.get("match_id") != mid:
        abort(404)
    require(can_manage(m))
    store.delete_row("shares", token)
    audit("dl_delete", mid, token[:8])
    return redirect(url_for("match_page", mid=mid) + "#dl")


# ── öffentlich (ohne Login) ──────────────────────────────────────────────────
def _load(token):
    d = store.get_row("shares", token)
    if not d or _expired(d):
        return None, None
    m = matches.get(d.get("match_id"))
    if not m or not _source(m, d):
        return None, None
    return m, d


@app.route("/dl/<token>", methods=["GET", "POST"])
def dl_page(token):
    m, d = _load(token)
    if not m:
        return render_template("download.html", gone=True), 404
    flask_g.brand_vid = m.get("verein")         # Branding des Vereins, dem das Spiel gehört
    err = None
    if request.method == "POST":
        ip = _client_ip()
        wait = login_blocked("dl:" + token, ip)
        if wait:
            err = f"Zu viele Fehlversuche — bitte {wait} s warten."
        elif check_password_hash(d["pw"], request.form.get("password") or ""):
            login_ok("dl:" + token, ip)
            session["dl_" + token] = time.time()
            return redirect(url_for("dl_file", token=token))
        else:
            login_failed("dl:" + token, ip)
            audit("dl_wrong_pw", m["id"], token[:8], user="extern")
            err = "Falsches Passwort."
    return render_template("download.html", m=m, d=d, token=token, err=err, brand_vid=m.get("verein"),
                           size=Path(_source(m, d)).stat().st_size, name=_ext_name(m, d))


@app.route("/dl/<token>/file")
def dl_file(token):
    m, d = _load(token)
    if not m or not session.get("dl_" + token):
        return redirect(url_for("dl_page", token=token))
    d["downloads"] = int(d.get("downloads") or 0) + 1
    d["last_download"] = time.time()
    store.put_row("shares", token, d)
    audit("dl_download", m["id"], f"{token[:8]} ({d.get('note') or 'ohne Vermerk'})", user="extern")
    resp = send_video(_source(m, d))
    resp.headers["Content-Disposition"] = f'attachment; filename="{_ext_name(m, d)}"'
    if isinstance(resp, Response) and resp.headers.get("X-Accel-Redirect"):
        resp.headers["X-Accel-Buffering"] = "no"
    return resp


def prune_shares():
    """Abgelaufene Links (7 Tage nach Ablauf) entfernen — täglich aus dem Housekeeping."""
    n = 0
    for t, d in store.all_rows("shares").items():
        if d.get("expires", 0) and d["expires"] + 7 * 86400 < time.time():
            store.delete_row("shares", t)
            n += 1
    return n
