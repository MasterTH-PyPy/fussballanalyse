"""Nutzer, Vereine, Gruppen, Rollen/Rechte, Zugriffsprotokoll, Einwilligung, Login-Bremse, Live-Aktivität, Request-Gate."""
import json
import re
import threading
import time
import uuid

from flask import abort, g as flask_g, redirect, request, session, url_for

from core import DATA, DEFAULT_SPORT, ROLES, SPORTS, app, base_domain, base_domains, jobs, load_settings, matches
import calib as calib_mod   # noqa: E402  (Projektroot, sys.path in core)
import store   # noqa: E402  (Projektroot, sys.path in core)

def sport_of_vid(vid):
    return (load_vereine().get(vid) or {}).get("sport") or DEFAULT_SPORT


def sport_of_match(m):
    """Spieltyp des Spiels: eigener Override am Spiel, sonst der des Vereins."""
    s = (m or {}).get("sport")
    if s in SPORTS:
        return s
    return sport_of_vid((m or {}).get("verein"))


def pitch_dims(m):
    """Spielfeldmaße (Länge, Breite) in Metern je Sport (Handball fest 40×20)."""
    if sport_of_match(m) == "handball":
        return (40.0, 20.0)
    return calib_mod.pitch_size((m or {}).get("players_per_team"))


# ── Nutzer / Rollen ──────────────────────────────────────────────────────────
def load_users():
    return store.all_rows("users")


def save_users(u):
    store.replace_all("users", u)


def edit_users():
    """`with edit_users() as users:` — Lese-Ändern-Schreib unter Lock (keine verlorenen Updates)."""
    return store.edit("users")


def load_vereine():
    return store.all_rows("vereine")


def save_vereine(v):
    store.replace_all("vereine", v)


def edit_vereine():
    return store.edit("vereine")


def verein_of(name):
    return (load_users().get(name) or {}).get("verein")


def verein_name(vid):
    return (load_vereine().get(vid) or {}).get("name", "—") if vid else "—"


def _slug(s):
    s = (s or "").lower()
    for a, b in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("ß", "ss")):
        s = s.replace(a, b)
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


def verein_subdomain(v):
    """Das Subdomain-Label eines Vereins: explizit gesetzt oder aus dem Namen."""
    return v.get("subdomain") or _slug(v.get("name"))


def verein_domains(v):
    """Eigene (vollständige) Domains eines Vereins, z. B. analyse.skv-buettelborn.de."""
    return [d for d in (v.get("domains") or []) if d]


def vid_for_host(host, vereine=None):
    """Verein zu einem Hostnamen: zuerst eigene Domain des Vereins, dann Subdomain unter
    einer der Basis-Domains (skv-buettelborn.fussballanalyse.de), ohne Basis-Domain das
    erste Label eines Hosts mit mindestens drei Labeln."""
    host = (host or "").split(":")[0].lower().strip(".")
    vereine = vereine if vereine is not None else load_vereine()
    for vid, v in vereine.items():
        if host in verein_domains(v):
            return vid
    bds = base_domains()
    sub = ""
    if bds:
        for bd in bds:
            if host == bd:
                return None
            if host.endswith("." + bd):
                rest = host[:-(len(bd) + 1)]
                sub = rest.split(".")[-1] if rest else ""
                break
        else:
            # Host unter keiner eingetragenen Basis-Domain (Einstellung fehlt/veraltet, z. B.
            # neue Domain): trotzdem das erste Label als Vereins-Subdomain versuchen.
            parts = host.split(".")
            sub = parts[0] if len(parts) >= 3 else ""
    else:
        parts = host.split(".")
        sub = parts[0] if len(parts) >= 3 else ""
    if not sub or sub == "www":
        return None
    for vid, v in vereine.items():
        if verein_subdomain(v) == sub:
            return vid
    return None


def subdomain_vid():
    """Verein aus dem aufgerufenen Host (eigene Domain oder Subdomain)."""
    return vid_for_host(request.host)


def verein_url(vid):
    """Öffentliche Adresse eines Vereins für Links in Mails: eigene Domain, sonst Subdomain
    unter der Hauptdomain, sonst die Hauptdomain selbst."""
    v = load_vereine().get(vid) or {}
    doms = verein_domains(v)
    if doms:
        return "https://" + doms[0]
    bd = base_domain()
    if not bd:
        return ""
    return f"https://{verein_subdomain(v)}.{bd}" if v else f"https://{bd}"


def active_vid():
    """Verein fürs Branding: per Host (eigene Domain/Subdomain), sonst explizit angefragt
    (?v=… bzw. flask.g.brand_vid, z. B. Download-Seite eines Spiels), sonst der des
    angemeldeten Nutzers, und ohne Anmeldung (Startseite auf der Hauptdomain) der
    Standard-Verein aus den Einstellungen — oder der einzige Verein, wenn es nur einen gibt.
    Der angemeldete Admin behält ohne Subdomain das Standard-Design."""
    sub = subdomain_vid()
    if sub:
        return sub
    vereine = load_vereine()
    g_vid = getattr(flask_g, "brand_vid", None) or request.args.get("v")
    if g_vid in vereine:
        return g_vid
    if cur():
        return verein_of(cur()) if not is_admin() else None
    dv = load_settings().get("default_vid")
    if dv in vereine:
        return dv
    return next(iter(vereine)) if len(vereine) == 1 else None


def _hexval(s):
    s = (s or "").strip().lower()
    return s if re.fullmatch(r"#[0-9a-f]{6}", s) else ""




GROUP_SHARES_FILE = DATA / "group_shares.json"   # Alt-Datei, nur für die einmalige Migration


def _is_new_groups(g):
    return all(isinstance(v, dict) and "players" in v for v in g.values()) if g else True


def _migrate_old_groups(old):
    """Altes Format {trainer: {gruppe: [spieler]}} (+ group_shares) -> gruppenzentriert
    {gid: {verein, name, players, trainers}}. Gruppe ist die Einheit; Spieler UND
    Trainer hängen an der Gruppe."""
    try:
        shares = json.loads(GROUP_SHARES_FILE.read_text(encoding="utf-8"))
    except Exception:
        shares = {}
    new = {}
    for owner, gmap in old.items():
        if not isinstance(gmap, dict):
            continue
        for gname, players in gmap.items():
            trs = [owner] + [t for t in shares.get(owner, {}).get(gname, []) if t != owner]
            new[uuid.uuid4().hex[:12]] = {
                "verein": verein_of(owner), "name": gname,
                "players": sorted(set(players or [])), "trainers": sorted(set(trs))}
    # lose Spieler->Trainer-Zuordnungen (altes 'trainers'/'trainer'-Feld) -> Auto-Gruppen
    auto = {}
    for pname, rec in load_users().items():
        if not _rec_has(rec, "spieler"):
            continue
        tf = rec.get("trainers")
        trs = tf if isinstance(tf, list) else ([rec["trainer"]] if rec.get("trainer") else [])
        for tr in trs:
            if any(pname in grp["players"] and tr in grp["trainers"] for grp in new.values()):
                continue
            if tr not in auto:
                gid = uuid.uuid4().hex[:12]
                new[gid] = {"verein": verein_of(tr), "name": f"Team {tr}",
                            "players": [], "trainers": [tr]}
                auto[tr] = gid
            if pname not in new[auto[tr]]["players"]:
                new[auto[tr]]["players"].append(pname)
    for grp in new.values():
        grp["players"] = sorted(set(grp["players"]))
    return new


def load_groups():
    """Gruppenzentriert: {gid: {verein, name, players[], trainers[]}}.
    Altes Format wird beim ersten Laden transparent migriert."""
    g = store.all_rows("groups")
    if g and not _is_new_groups(g):
        g = _migrate_old_groups(g)
        save_groups(g)
    return g


def save_groups(g):
    store.replace_all("groups", g)


def edit_groups():
    return store.edit("groups")


def groups_in_verein(vid):
    return {gid: g for gid, g in load_groups().items() if g.get("verein") == vid}


def my_groups():
    """Gruppen, die der aktuelle Nutzer sehen/verwalten/nutzen darf."""
    g = load_groups()
    u = cur()
    if is_admin():
        return g
    if is_manager():
        vv = verein_of(u)
        return {k: x for k, x in g.items() if x.get("verein") == vv}
    # Trainer UND Spieler möglich: Gruppen, in denen man Trainer- oder Spieler-Mitglied ist
    return {k: x for k, x in g.items()
            if u in (x.get("trainers") or []) or u in (x.get("players") or [])}


def group_can_manage(g):
    """Admin, Manager im Verein der Gruppe, oder ein Trainer-Mitglied der Gruppe."""
    return (is_admin() or (is_manager() and verein_of(cur()) == g.get("verein"))
            or cur() in (g.get("trainers") or []))


def trainer_can_manage_player(grp, who):
    """Ein Trainer verwaltet seine Spieler über die Mannschaft: Passwort setzen, aus der
    Mannschaft nehmen. Nur Spieler-Konten (keine Trainer/Manager/Admins) und nur, wenn der
    Spieler in dieser Gruppe ist und der Trainer die Gruppe verwalten darf."""
    if not grp or not group_can_manage(grp) or who not in (grp.get("players") or []):
        return False
    return not (set(roles_of(who)) - {"spieler", "viewer"})


def trainers_of(player, users=None):
    """Trainer eines Spielers = Trainer aller Gruppen, in denen der Spieler ist."""
    out = set()
    for grp in load_groups().values():
        if player in (grp.get("players") or []):
            out.update(grp.get("trainers") or [])
    return sorted(out)


def groups_of_player(player, groups=None):
    """Gruppennamen, in denen der Spieler ist (für die Admin-Anzeige). groups übergeben, wenn
    es für viele Spieler aufgerufen wird (sonst je Aufruf eine DB-Abfrage)."""
    return sorted(grp.get("name", "") for grp in (groups if groups is not None else load_groups()).values()
                  if player in (grp.get("players") or []))


def players_of(trainer):
    """Spieler aus allen Gruppen, in denen 'trainer' Trainer ist."""
    out = set()
    for grp in load_groups().values():
        if trainer in (grp.get("trainers") or []):
            out.update(grp.get("players") or [])
    return sorted(out)


def controllable_players(user):
    """Spieler, die 'user' freigeben darf: aus allen Gruppen, die er sieht/verwaltet."""
    out = set()
    for grp in my_groups().values():
        out.update(grp.get("players") or [])
    return out


def all_players():
    u = load_users()
    return sorted(n for n, rec in u.items() if _rec_has(rec, "spieler"))


def trainers():
    u = load_users()
    return sorted(n for n, rec in u.items() if _rec_has(rec, "admin") or _rec_has(rec, "trainer"))


def cur():
    return session.get("user")


def _rec_roles(rec):
    """Rollen eines Nutzer-Datensatzes als Liste (Alt-Feld 'role' = eine Rolle)."""
    r = rec.get("roles")
    if isinstance(r, list) and r:
        return r
    return [rec["role"]] if rec.get("role") else []


def _rec_has(rec, role):
    return role in _rec_roles(rec)


def roles_of(name):
    return _rec_roles(load_users().get(name) or {}) or ["viewer"]


def has_role(name, role):
    return role in roles_of(name)


def role_of(name):
    """Primäre (erste) Rolle – für Anzeige/Abwärtskompatibilität."""
    r = roles_of(name)
    return r[0] if r else "viewer"


def is_admin():
    return "admin" in roles_of(cur())


def is_manager():
    return "manager" in roles_of(cur())


def same_verein(obj):
    """Gehört obj (Nutzer-Datensatz oder Spiel) zum Verein des aktuellen Nutzers?"""
    mv = verein_of(cur())
    ov = obj.get("verein") if isinstance(obj, dict) else None
    return bool(mv) and mv == ov


def can_analyze():
    return bool({"admin", "manager", "trainer", "analyst"} & set(roles_of(cur())))


def _in_shared_group(obj, user):
    """Ist 'user' Spieler oder Trainer einer Gruppe, mit der 'obj' geteilt ist?
    Spieler zählen nur mit Einwilligung (Trainer der Gruppe immer)."""
    sg = obj.get("shared_groups") or []
    if not sg:
        return False
    g = load_groups()
    for gid in sg:
        grp = g.get(gid) if isinstance(gid, str) else None   # alte (owner,gruppe)-Paare: ignorieren
        if not grp:
            continue
        if user in (grp.get("trainers") or []):
            return True
        if user in (grp.get("players") or []) and player_allowed(user):
            return True
    return False


def can_view(obj):
    return (is_admin() or (is_manager() and same_verein(obj))
            or cur() == obj.get("owner")
            or (cur() in (obj.get("shared") or []) and player_allowed(cur()))
            or _in_shared_group(obj, cur()))


def can_run_analysis(m):
    """Analysen starten/neu starten, Feld kalibrieren, Teamfarben, Neuberechnung: Admin, Manager
    im Verein oder ein Analyst mit Zugriff auf das Spiel. Ein Trainer ohne Analyst-Rolle darf
    das nicht, auch nicht als Besitzer — die GPU-Zeit vergibt der Analyst/Manager."""
    return can_manage(m) and (is_admin() or (is_manager() and same_verein(m)) or has_role(cur(), "analyst"))


def can_manage(m):
    """Darf Freigaben setzen und Analysen starten: Admin, Manager im eigenen
    Verein, Besitzer – oder ein Trainer, dem das Spiel (direkt oder über eine
    Gruppe) freigegeben wurde."""
    return (is_admin() or (is_manager() and same_verein(m))
            or cur() == m.get("owner")
            or (has_role(cur(), "trainer")
                and (cur() in (m.get("shared") or []) or _in_shared_group(m, cur()))))


def require(cond):
    if not cond:
        abort(403)


# ── Zugriffsprotokoll (Datenschutz: wer hat wann was gesehen/geändert) ───────
_audit_seen = {}      # (user, action, target) -> ts  — Mehrfachzugriffe (Video-Streaming) nur 1x/Stunde


def _client_ip():
    xf = request.headers.get("X-Forwarded-For", "")
    return (xf.split(",")[0].strip() if xf else request.remote_addr) or ""


def audit(action, target="", detail="", user=None, once_per=0):
    """Eintrag ins Protokoll. once_per>0: gleicher (Nutzer, Aktion, Ziel) nur alle n Sekunden."""
    try:
        u = user if user is not None else (session.get("user") or "")
        if once_per:
            key = (u, action, str(target))
            now = time.time()
            if now - _audit_seen.get(key, 0) < once_per:
                return
            _audit_seen[key] = now
            if len(_audit_seen) > 5000:
                for k in [k for k, v in _audit_seen.items() if now - v > once_per]:
                    _audit_seen.pop(k, None)
        store.audit_add({"ts": round(time.time(), 1), "user": u, "ip": _client_ip(),
                         "action": action, "target": str(target), "detail": str(detail)[:200]})
    except Exception:
        pass


def read_audit(limit=500, user="", action="", target=""):
    return store.audit_query(limit, user, action, target)


def prune_audit(days):
    """Protokoll auf die Aufbewahrungsfrist kürzen (Minimierung)."""
    if not days:
        return 0
    return store.audit_prune(time.time() - days * 86400)


def anonymize_audit(user):
    """Beim Löschen eines Kontos: Name im Protokoll durch Platzhalter ersetzen."""
    store.audit_anonymize(user)


# ── Einwilligung (Datenschutz: ohne Einwilligung keine Freigabe, keine Namenszuordnung) ──
CONSENT_STATES = ("fehlt", "erteilt", "widerrufen")


def consent_of(name, users=None):
    rec = (users or load_users()).get(name) or {}
    c = rec.get("consent") or {}
    return c.get("status") if c.get("status") in CONSENT_STATES else "fehlt"


def has_consent(name, users=None):
    return consent_of(name, users) == "erteilt"


def is_staff_user(name, users=None):
    """Trainer/Manager/Admin brauchen keine Spieler-Einwilligung (keine Videoaufnahme von ihnen)."""
    rec = (users or load_users()).get(name) or {}
    return bool({"admin", "manager", "trainer", "analyst"} & set(_rec_roles(rec)))


def player_allowed(name, users=None):
    """Darf dieser Nutzer freigegebene Spiele sehen? Staff immer, Spieler nur mit Einwilligung."""
    users = users or load_users()
    return is_staff_user(name, users) or has_consent(name, users)


# ── Login-Bremse (gegen Passwort-Raten) ───────────────────────────────────────
_login_fail = {}     # (user, ip) -> [count, blocked_until]
_login_lock = threading.Lock()


def login_blocked(user, ip):
    with _login_lock:
        rec = _login_fail.get((user, ip))
        if rec and rec[1] > time.time():
            return int(rec[1] - time.time()) + 1
        return 0


def login_failed(user, ip):
    with _login_lock:
        rec = _login_fail.setdefault((user, ip), [0, 0.0])
        rec[0] += 1
        if rec[0] >= 5:
            rec[1] = time.time() + min(900, 30 * (2 ** (rec[0] - 5)))   # 30 s, 60 s, ... max 15 min


def login_ok(user, ip):
    with _login_lock:
        _login_fail.pop((user, ip), None)


# Admin-Endpunkte, die auch ein Manager (für den eigenen Verein) nutzen darf:
MANAGER_ADMIN_EPS = {"admin", "admin_add", "admin_role", "admin_delete",
                     "admin_trainer", "admin_password", "admin_setpw",
                     "verein_style", "verein_logo", "verein_colors",
                     "admin_jobs", "admin_audit", "admin_consent", "admin_email", "admin_export"}
LOGO_DIR = DATA / "logos"
LOGO_EXT = {"png", "jpg", "jpeg", "webp", "gif", "svg"}


def can_edit_verein(vid):
    return bool(vid) and (is_admin() or (is_manager() and vid == verein_of(cur())))


def assignable_roles():
    """Rollen, die der aktuelle Akteur vergeben darf (Manager kein Admin)."""
    return ROLES if is_admin() else ("manager", "analyst", "trainer", "spieler")


def manageable_users():
    """Nutzer, die der aktuelle Akteur verwalten darf (Admin: alle; Manager:
    eigener Verein, ohne Admins)."""
    u = load_users()
    if is_admin():
        return u
    if is_manager():
        mv = verein_of(cur())
        return {n: r for n, r in u.items()
                if r.get("verein") == mv and not _rec_has(r, "admin")}
    return {}


def can_manage_user(name):
    if is_admin():
        return True
    if not is_manager():
        return False
    r = load_users().get(name) or {}
    return r.get("verein") == verein_of(cur()) and not _rec_has(r, "admin")


def trainers_in_verein(vid):
    u = load_users()
    return sorted(n for n, r in u.items()
                  if (_rec_has(r, "admin") or _rec_has(r, "manager") or _rec_has(r, "trainer")) and r.get("verein") == vid)


def players_in_verein(vid):
    u = load_users()
    return sorted(n for n, r in u.items()
                  if _rec_has(r, "spieler") and r.get("verein") == vid)


def coaches_in_verein(vid):
    u = load_users()
    return sorted(n for n, r in u.items()
                  if (_rec_has(r, "manager") or _rec_has(r, "trainer")) and r.get("verein") == vid)


# ── Live-Aktivität (in-process; wer ist wo) ───────────────────────────────────
ACTIVITY = {}   # user -> {"ts": float, "label": str, "ep": str}


def _activity_label():
    """Menschlich lesbar: was/wo macht der Nutzer gerade (aus Endpoint + Spiel)."""
    ep = request.endpoint or ""
    args = request.view_args or {}
    mid, jid = args.get("mid"), args.get("jid")
    m = matches.get(mid) if mid else None
    if jid and m is None:
        j = jobs.get(jid)
        m = matches.get(j.get("match_id")) if j else None
    mn = f"{m.get('home', '?')} vs {m.get('away', '?')}" if m else ""
    base = {
        "index": "Übersicht", "match_page": "Spiel", "job_page": "Analyse",
        "match_report": "Bericht", "match_colors": "Team-Farben",
        "match_calibrate": "Kalibrierung", "team": "Spieler & Gruppen",
    }.get(ep)
    if ep.startswith("label"):
        base = "Ball-Labeling"
    elif base is None and (ep.startswith("admin") or ep.startswith("verein")):
        base = "Verwaltung"
    if base and mn:
        return f"{base}: {mn}"
    return base or mn or "unterwegs"


def _record_activity():
    try:
        ACTIVITY[session["user"]] = {"ts": time.time(), "label": _activity_label(),
                                     "ep": request.endpoint or ""}
    except Exception:
        pass


@app.teardown_request
def _release_store_lock(exc=None):
    if getattr(flask_g, "store_locked", False):
        flask_g.store_locked = False
        try:
            store.LOCK.release()
        except RuntimeError:
            pass


NO_GLOBAL_LOCK = {"match_upload_chunk", "match_upload", "match_import", "verein_logo", "verein_style",
                  "verein_colors", "sketch_save", "admin_mailtest", "job_delete", "label_save",
                  "admin_selftest_reference", "admin_selftest_run", "admin_preview_backfill"}


@app.before_request
def gate():
    ep = request.endpoint or ""
    if ep in ("login", "first_run", "datenschutz", "dl_page", "dl_file", "branding_css", "branding_logo") \
            or ep.startswith("static"):
        return
    if not load_users():
        return redirect(url_for("first_run"))
    if "user" not in session:
        return redirect(url_for("login"))
    session.permanent = True            # Ablauf nach PERMANENT_SESSION_LIFETIME Inaktivität
    _record_activity()
    # Ändernde Anfragen werden serialisiert: jedes "laden -> ändern -> speichern" läuft
    # damit atomar, egal wie viele Threads gunicorn hat. Ausgenommen sind Anfragen, die
    # lange dauern oder große Bodies empfangen (Upload-Stücke, Bilder, Mailtest): die
    # würden mit dem Lock alle anderen Anfragen für ihre Laufzeit anhalten. Sie schreiben
    # nur über store.put_row/edit(), die selbst je Transaktion sperren.
    if request.method == "POST" and ep not in NO_GLOBAL_LOCK:
        store.LOCK.acquire()
        flask_g.store_locked = True
    if ep.startswith("admin") or ep.startswith("verein"):
        if is_admin():
            return
        if is_manager() and ep in MANAGER_ADMIN_EPS:
            return
        abort(403, "Keine Berechtigung für die Verwaltung.")
