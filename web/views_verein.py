"""Vereine und Branding: Anlegen, Design/Farben/Logo/Domains, branding.css, Fehlerseiten im Vereinsdesign."""
import colorsys
import re
import urllib.request
import uuid

from flask import abort, jsonify, redirect, render_template, request, send_file, url_for

from auth import (LOGO_DIR, LOGO_EXT, _hexval, _slug, active_vid, can_analyze, can_edit_verein, cur, is_admin, load_vereine, save_vereine, verein_domains, verein_subdomain)
from core import DEFAULT_SPORT, SPORTS, app, sport_cfg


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
