#!/usr/bin/env python3
"""
app.py — Webinterface für die Jugendspiel-Analyse (Phase 4, Spiel-Modell).

Struktur:
  Spiel (Heim vs Gast, Ergebnis, Datum, Spielform) -> Video + Marker (einmal)
    -> beliebig viele Analysen (verschiedene Modelle) als Läufe darunter.

Analysen laufen serverseitig in einer Queue (ein Worker). Jede Analyse hängt an
der bewährten Engine (tracker_core -> events), per Hardlink auf das Spiel-Video.
"""

import base64
import colorsys
import urllib.parse
import urllib.request
import datetime
import json
import os
import queue
import re
import signal
import shutil
import smtplib
import statistics
import subprocess
import sys
import threading
import time
import uuid
from email.message import EmailMessage
from pathlib import Path

import cv2
from flask import (Flask, abort, jsonify, redirect, render_template,
                   request, send_file, session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))          # für events/actions-Import (liegen im Projektroot)
import events as events_mod             # noqa: E402  (Intensitätskurve für den Bericht)
import calib as calib_mod               # noqa: E402  (Feldkalibrierung)
import motion as motion_mod             # noqa: E402  (Kamerabewegung ausgleichen)
import measure as measure_mod           # noqa: E402  (Detektions-Qualität auswerten)
import teams as teams_mod               # noqa: E402  (Team-/unklar-Quote)
import quality as quality_mod           # noqa: E402  (Automatik gegen Trainer-Marker messen)
import metrics as metrics_mod           # noqa: E402  (Laufleistung in Metern)
import actions as actions_mod           # noqa: E402  (Ballbesitz-Segmente für "Meine Szenen")
DATA = Path(os.environ.get("DATA_DIR", ROOT / "data"))
DATA.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024 * 1024  # 8 GB je Anfrage (Direkt-Upload)
# Gesamtgröße eines Videos beim Stück-Upload (4K-Spiele liegen schnell über 8 GB)
MAX_VIDEO_BYTES = int(float(os.environ.get("MAX_VIDEO_GB", "40")) * 1024 ** 3)
app.config["MAX_FORM_MEMORY_SIZE"] = None   # kein 500-KB-Limit für Textfelder (neuere Werkzeug)
app.secret_key = os.environ.get("FLASK_SECRET") or os.urandom(32)
# Sitzungen: nach 12 h Inaktivität abgemeldet; Cookie nur per HTTP, nicht cross-site;
# "Secure" sobald HTTPS davor steht (COOKIE_SECURE=1 in .env)
app.config["PERMANENT_SESSION_LIFETIME"] = datetime.timedelta(hours=int(os.environ.get("SESSION_HOURS", "12")))
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = os.environ.get("COOKIE_SECURE", "0") in ("1", "true", "yes")
MIN_PW = 8                        # Mindestlänge neuer Passwörter (Bestandskonten bleiben gültig)

USERS_FILE = DATA / "users.json"
VEREINE_FILE = DATA / "vereine.json"
ROLES = ("admin", "manager", "trainer", "spieler")
HIGHLIGHT_TYPES = ("linkes Tor", "rechtes Tor", "Chance", "Ecke", "Freistoß", "Elfmeter", "Foul",
                   "Gelbe Karte", "Rote Karte", "Abseits", "Parade", "Sonstiges")

# Pro Sportart: Anzeige, Icon, Marker-Typen, Standard-Mannschaftsgröße.
# "linkes Tor"/"rechtes Tor" bleiben in beiden gleich, damit Tor-/Seitenlogik greift.
SPORTS = {
    "fussball": {
        "name": "Fußball", "icon": "⚽", "players": 11, "forms": (7, 9, 11),
        "hl": HIGHLIGHT_TYPES,
    },
    "handball": {
        "name": "Handball", "icon": "🤾", "players": 7, "forms": (6, 7),
        "hl": ("linkes Tor", "rechtes Tor", "Chance", "7-Meter", "Freiwurf",
               "Zeitstrafe", "Gelbe Karte", "Rote Karte", "Technischer Fehler",
               "Parade", "Timeout", "Sonstiges"),
    },
}
DEFAULT_SPORT = "fussball"


def sport_cfg(key):
    return SPORTS.get(key) or SPORTS[DEFAULT_SPORT]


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


FORMS = (7, 9, 11)
TEAMS = ("Bambini", "G-Jugend", "F-Jugend", "E-Jugend", "D-Jugend",
         "C-Jugend", "B-Jugend", "A-Jugend", "2. Mannschaft", "1. Mannschaft")
# Qualitätsstufen statt roher Modellwahl: (Modell, Inferenzauflösung, jeder N-te Frame)
# Vom Admin editierbar und in presets.json persistiert.
PRESET_KEYS = ("schnell", "normal", "gruendlich")          # eingebaute Stufen (nicht löschbar)
PRESET_LABELS = {"schnell": "schnell", "normal": "normal", "gruendlich": "gründlich"}
PRESET_DESC = {"schnell": "grob, schnell", "normal": "empfohlen", "gruendlich": "genau, langsam"}
PRESET_FIELDS = ("model", "imgsz", "fps_step", "tracker", "track_buffer", "ball_crop", "ball_model")
# tracker: bytetrack | botsort · track_buffer: Sekunden, die ein verlorener Track seine ID
# behält · ball_crop: Zoom-Pass für den Ball · ball_model: optionales Ball-Spezialmodell (Pfad)
DEFAULT_PRESETS = {
    "schnell":    {"model": "yolo26n.pt", "imgsz": 960,  "fps_step": 3,
                   "tracker": "bytetrack", "track_buffer": 2.0, "ball_crop": False, "ball_model": ""},
    "normal":     {"model": "yolo26s.pt", "imgsz": 1280, "fps_step": 2,
                   "tracker": "bytetrack", "track_buffer": 2.5, "ball_crop": True, "ball_model": ""},
    "gruendlich": {"model": "yolo26l.pt", "imgsz": 1920, "fps_step": 1,
                   "tracker": "botsort", "track_buffer": 3.0, "ball_crop": True, "ball_model": ""},
}
TRACKERS = ("bytetrack", "botsort")
PRESETS_FILE = DATA / "presets.json"
# Bekannte YOLO26-Modelle (klein -> groß); eigener Pfad bleibt zusätzlich möglich.
YOLO_MODELS = ("yolo26n.pt", "yolo26s.pt", "yolo26m.pt", "yolo26l.pt", "yolo26x.pt")


def _norm_preset(s, base):
    """Gespeicherte Stufe gegen eine Basis (Default oder 'normal') validieren."""
    out = dict(base)
    if not isinstance(s, dict):
        return out
    out["model"] = str(s.get("model", base["model"])).strip() or base["model"]
    try:
        out["imgsz"] = max(320, int(s.get("imgsz", base["imgsz"])))
    except (TypeError, ValueError):
        pass
    try:
        out["fps_step"] = max(1, int(s.get("fps_step", base["fps_step"])))
    except (TypeError, ValueError):
        pass
    tr = str(s.get("tracker", base["tracker"])).replace(".yaml", "")
    out["tracker"] = tr if tr in TRACKERS else base["tracker"]
    try:
        out["track_buffer"] = max(0.2, float(s.get("track_buffer", base["track_buffer"])))
    except (TypeError, ValueError):
        pass
    out["ball_crop"] = bool(s.get("ball_crop", base["ball_crop"]))
    out["ball_model"] = str(s.get("ball_model", base["ball_model"]) or "").strip()
    out["label"] = str(s.get("label") or base.get("label") or "").strip()[:40]
    out["desc"] = str(s.get("desc") or base.get("desc") or "").strip()[:80]
    out["admin_only"] = bool(s.get("admin_only", base.get("admin_only", False)))
    return out


def load_presets():
    """Eingebaute Stufen (schnell/normal/gründlich) + beliebige eigene aus presets.json.
    Eigene Stufen können 'admin_only' sein — dann sehen nur Admins sie (zum Testen)."""
    pr = {}
    for k, v in DEFAULT_PRESETS.items():
        pr[k] = dict(v, label=PRESET_LABELS[k], desc=PRESET_DESC[k], admin_only=False)
    try:
        saved = json.loads(PRESETS_FILE.read_text(encoding="utf-8"))
    except Exception:
        saved = {}
    for k, s in saved.items():
        if k in pr:
            pr[k] = _norm_preset(s, pr[k])
            pr[k]["label"] = pr[k]["label"] or PRESET_LABELS[k]
        elif re.fullmatch(r"[a-z0-9_-]{1,32}", k) and isinstance(s, dict):
            pr[k] = _norm_preset(s, dict(pr["normal"], label=k, desc="", admin_only=True))
            pr[k]["label"] = pr[k]["label"] or k
    return pr


def preset_label(k):
    p = PRESETS.get(k) or {}
    return p.get("label") or PRESET_LABELS.get(k, k)


def visible_presets(admin):
    """[(key, preset)] in Anzeigereihenfolge; Nicht-Admins sehen keine admin_only-Stufen."""
    keys = list(PRESET_KEYS) + sorted(k for k in PRESETS if k not in PRESET_KEYS)
    return [(k, PRESETS[k]) for k in keys if admin or not PRESETS[k].get("admin_only")]


def save_presets(pr):
    PRESETS_FILE.write_text(json.dumps(pr, indent=2), encoding="utf-8")


SETTINGS_FILE = DATA / "settings.json"


DEFAULT_SETTINGS = {
    "base_domain": "",
    "retention_video_days": 0,      # 0 = Videos nie automatisch löschen
    "retention_clip_hours": 1,
    "audit_retention_days": 180,
    "smtp": {"host": "", "port": 587, "user": "", "password": "", "from": "", "tls": True},
    "privacy_text": "",
    "streams": "auto",              # parallele GPU-Streams je Analyse: auto | 1..TOTAL_SLOTS (nur Admin)
    "post": {"gap_sec": 2.5, "max_speed": 0.06, "color_max": 30.0,
             "ball_speed": 1.0, "ball_gap": 1.2},
}


def load_settings():
    s = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULT_SETTINGS.items()}
    try:
        saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        for k, v in saved.items():
            if isinstance(v, dict) and isinstance(s.get(k), dict):
                s[k].update(v)
            else:
                s[k] = v
    except Exception:
        pass
    return s


def save_settings(s):
    SETTINGS_FILE.write_text(json.dumps(s, indent=2), encoding="utf-8")


def base_domain():
    """Basis-Domain fürs Subdomain-Matching (z. B. fussballanalyse.de)."""
    return (load_settings().get("base_domain") or os.environ.get("BASE_DOMAIN", "")).strip().lower()


PRESETS = load_presets()
def _detect_gpus():
    """GPUs dynamisch: NUM_GPUS aus .env, sonst Render-Nodes (/dev/dri/renderD*) zählen."""
    env = os.environ.get("NUM_GPUS")
    if env:
        return max(1, int(env))
    try:
        return max(1, len(list(Path("/dev/dri").glob("renderD*"))))
    except Exception:
        return 1


NUM_GPUS = _detect_gpus()                                          # vorhandene GPUs
SLOTS_PER_GPU = max(1, int(os.environ.get("SLOTS_PER_GPU", "2")))  # Streams je GPU
TOTAL_SLOTS = NUM_GPUS * SLOTS_PER_GPU                         # gleichzeitige Tracker-Läufe

jobs = {}        # analysis-id -> job dict (hat match_id)
matches = {}     # match-id -> match dict
# Warteschlange mit Priorität: (prio, eingereiht, token, jid). Admin kann einen Job
# "vorziehen" (neues Ticket mit niedrigerer prio); das alte Ticket wird beim Ziehen
# als veraltet erkannt und übersprungen. Abbrechen = Status setzen, Worker überspringt.
jobq = queue.PriorityQueue()
_qseq = [0]


def enqueue(job, prio=0):
    _qseq[0] += 1
    token = uuid.uuid4().hex[:8]
    job["_qtoken"] = token
    job["status"], job["stage"] = "queued", "In Warteschlange"
    job["_qprio"] = prio
    jobq.put((prio, _qseq[0], token, job["id"]))

# GPU-Slot-Scheduler: jede GPU trägt SLOTS_PER_GPU gleichzeitige Streams.
# Ein Spiel ohne Split belegt 1 Slot, mit Halbzeit-Split 2 Slots. Mehr Spiele
# als Slots warten in der Reihenfolge ihres Eingangs.
_slot_cond = threading.Condition()
_gpu_cap = {g: SLOTS_PER_GPU for g in range(NUM_GPUS)}


def acquire_slots(n):
    """Blockiert, bis n Streams frei sind; gibt die GPU-IDs zurück (lastverteilt)."""
    n = max(1, min(n, TOTAL_SLOTS))
    with _slot_cond:
        while sum(_gpu_cap.values()) < n:
            _slot_cond.wait()
        taken = []
        for _ in range(n):
            g = max(_gpu_cap, key=lambda k: _gpu_cap[k])   # GPU mit meiste freie Kapazität
            _gpu_cap[g] -= 1
            taken.append(g)
    return taken


def acquire_slots_auto(max_n=None):
    """Nimmt alle gerade freien Streams (mindestens einen) — so lastet ein Job die
    GPUs aus, ohne auf eine komplett leere Maschine zu warten."""
    max_n = max_n or TOTAL_SLOTS
    with _slot_cond:
        while sum(_gpu_cap.values()) < 1:
            _slot_cond.wait()
        n = min(max_n, sum(_gpu_cap.values()))
        taken = []
        for _ in range(n):
            g = max(_gpu_cap, key=lambda k: _gpu_cap[k])
            _gpu_cap[g] -= 1
            taken.append(g)
    return taken


def job_parts(job):
    """Teile einer Analyse: [{"suf": "_s1", "label": "S1", "segment": 1, "n": 4}, …],
    [{"suf": "_h1", "half": 1}, {"suf": "_h2", "half": 2}] (alte Halbzeit-Läufe) oder
    [{"suf": "", "label": ""}] (ein Lauf)."""
    if job.get("parts"):
        return job["parts"]
    if job.get("split") and job.get("has_ht"):
        return [{"suf": "_h1", "label": "HZ1", "half": 1}, {"suf": "_h2", "label": "HZ2", "half": 2}]
    return [{"suf": "", "label": ""}]


def make_parts(n):
    if n <= 1:
        return [{"suf": "", "label": ""}]
    return [{"suf": f"_s{i}", "label": f"S{i}", "segment": i, "n": n} for i in range(1, n + 1)]


def release_slots(ids):
    with _slot_cond:
        for g in ids:
            _gpu_cap[g] = min(SLOTS_PER_GPU, _gpu_cap[g] + 1)
        _slot_cond.notify_all()


def queue_position(job):
    """1-basierte Position eines wartenden Jobs; 0, wenn nicht in der Warteschlange."""
    if job.get("status") != "queued":
        return 0
    created = job.get("created", 0)
    ahead = sum(1 for j in jobs.values()
                if j.get("status") == "queued" and j.get("created", 0) < created)
    return ahead + 1


app.jinja_env.globals["queue_position"] = queue_position


def rgb_hex(tc, key, default="#888888"):
    c = (tc or {}).get(key)
    if isinstance(c, (list, tuple)) and len(c) >= 3:
        return "#%02x%02x%02x" % (int(c[0]), int(c[1]), int(c[2]))
    return default


app.jinja_env.globals["rgb_hex"] = rgb_hex

_QNAMES = {"schnell": "Schnell", "normal": "Normal", "gruendlich": "Gründlich"}


def job_label(j):
    """Lesbarer Name einer Analyse: Qualität + Datum statt Modell-Dateiname."""
    q = _QNAMES.get(j.get("preset")) or preset_label(j.get("preset") or "") or "Analyse"
    ts = j.get("created")
    if ts:
        try:
            return f"{q} · {datetime.datetime.fromtimestamp(ts):%d.%m.%Y %H:%M}"
        except (OverflowError, OSError, ValueError):
            pass
    return q


app.jinja_env.globals["job_label"] = job_label
PCT_RE = re.compile(r"(\d+(?:\.\d+)?)%")
FPS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*fps")
ETA_RE = re.compile(r"ETA\s+(\d+:\d+(?::\d+)?)")


# ── Nutzer / Rollen ──────────────────────────────────────────────────────────
def load_users():
    try:
        raw = json.loads(USERS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return {k: ({"hash": v, "role": "admin"} if isinstance(v, str) else v) for k, v in raw.items()}


def save_users(u):
    USERS_FILE.write_text(json.dumps(u, indent=2), encoding="utf-8")


def load_vereine():
    try:
        return json.loads(VEREINE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_vereine(v):
    VEREINE_FILE.write_text(json.dumps(v, indent=2), encoding="utf-8")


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


def subdomain_vid():
    """Verein aus der aufgerufenen Subdomain (skv-buettelborn.fussballanalyse.de).
    Mit gesetzter Basis-Domain wird das Label davor genommen, sonst das erste Label."""
    host = (request.host or "").split(":")[0].lower()
    bd = base_domain()
    if bd:
        if host != bd and not host.endswith("." + bd):
            return None
        rest = host[:-(len(bd) + 1)] if host.endswith("." + bd) else ""
        sub = rest.split(".")[-1] if rest else ""
    else:
        parts = host.split(".")
        sub = parts[0] if len(parts) >= 3 else ""
    if not sub or sub == "www":
        return None
    for vid, v in load_vereine().items():
        if verein_subdomain(v) == sub:
            return vid
    return None


def active_vid():
    """Verein fürs Branding: zuerst per Subdomain, sonst der des angemeldeten Nutzers.
    Der Admin behält ohne Subdomain das Standard-Design (kein Vereins-Branding)."""
    sub = subdomain_vid()
    if sub:
        return sub
    return verein_of(cur()) if (cur() and not is_admin()) else None


def _hexval(s):
    s = (s or "").strip().lower()
    return s if re.fullmatch(r"#[0-9a-f]{6}", s) else ""


GROUPS_FILE = DATA / "groups.json"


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
    try:
        g = json.loads(GROUPS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if g and not _is_new_groups(g):
        g = _migrate_old_groups(g)
        save_groups(g)
    return g


def save_groups(g):
    GROUPS_FILE.write_text(json.dumps(g, indent=2), encoding="utf-8")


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


def trainers_of(player, users=None):
    """Trainer eines Spielers = Trainer aller Gruppen, in denen der Spieler ist."""
    out = set()
    for grp in load_groups().values():
        if player in (grp.get("players") or []):
            out.update(grp.get("trainers") or [])
    return sorted(out)


def groups_of_player(player):
    """Gruppennamen, in denen der Spieler ist (für die Admin-Anzeige)."""
    return sorted(grp.get("name", "") for grp in load_groups().values()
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
AUDIT_FILE = DATA / "audit.jsonl"
_audit_lock = threading.Lock()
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
        rec = {"ts": round(time.time(), 1), "user": u, "ip": _client_ip(),
               "action": action, "target": str(target), "detail": str(detail)[:200]}
        with _audit_lock:
            with open(AUDIT_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


def read_audit(limit=500, user="", action="", target=""):
    if not AUDIT_FILE.exists():
        return []
    out = []
    for line in AUDIT_FILE.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if user and r.get("user") != user:
            continue
        if action and not r.get("action", "").startswith(action):
            continue
        if target and r.get("target") != target:
            continue
        out.append(r)
    return out[-limit:][::-1]


def prune_audit(days):
    """Protokoll auf die Aufbewahrungsfrist kürzen (Minimierung)."""
    if not AUDIT_FILE.exists() or not days:
        return 0
    cut = time.time() - days * 86400
    keep, dropped = [], 0
    for line in AUDIT_FILE.read_text(encoding="utf-8").splitlines():
        try:
            if json.loads(line).get("ts", 0) >= cut:
                keep.append(line)
            else:
                dropped += 1
        except Exception:
            pass
    if dropped:
        with _audit_lock:
            AUDIT_FILE.write_text("\n".join(keep) + ("\n" if keep else ""), encoding="utf-8")
    return dropped


def anonymize_audit(user):
    """Beim Löschen eines Kontos: Name im Protokoll durch Platzhalter ersetzen."""
    if not AUDIT_FILE.exists():
        return
    out = []
    for line in AUDIT_FILE.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("user") == user:
            r["user"] = "[gelöscht]"
        if r.get("target") == user:
            r["target"] = "[gelöscht]"
        out.append(json.dumps(r, ensure_ascii=False))
    with _audit_lock:
        AUDIT_FILE.write_text("\n".join(out) + ("\n" if out else ""), encoding="utf-8")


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
    return ROLES if is_admin() else ("manager", "trainer", "spieler")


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


@app.before_request
def gate():
    ep = request.endpoint or ""
    if ep in ("login", "first_run", "datenschutz") or ep.startswith("static"):
        return
    if not load_users():
        return redirect(url_for("first_run"))
    if "user" not in session:
        return redirect(url_for("login"))
    session.permanent = True            # Ablauf nach PERMANENT_SESSION_LIFETIME Inaktivität
    _record_activity()
    if ep.startswith("admin") or ep.startswith("verein"):
        if is_admin():
            return
        if is_manager() and ep in MANAGER_ADMIN_EPS:
            return
        abort(403, "Keine Berechtigung für die Verwaltung.")


def video_meta(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    cap.release()
    return fps, total, w, h


def probe_video(path):
    """Prüft, ob das Video wirklich lesbar ist (liest ein Bild). Fängt defekte
    oder unvollständige Dateien ab ('moov atom not found' bei abgebrochenem
    Upload/Kopieren). Rückgabe: (ok, fps, total, w, h)."""
    cap = cv2.VideoCapture(str(path))
    ok = cap.isOpened()
    if ok:
        got, _ = cap.read()
        ok = bool(got)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    cap.release()
    return ok, fps, total, w, h


# ── Analyse-Engine (Queue, Worker) ───────────────────────────────────────────
def job_log_path(job):
    return str(Path(job["video"]).with_suffix("")) + "_job.log"


def job_log(job, text):
    """Zeile ins Job-Log (zum Debuggen fehlgeschlagener Läufe)."""
    try:
        with open(job_log_path(job), "a", encoding="utf-8") as f:
            f.write(f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {text}\n")
    except OSError:
        pass


def _run_tracker(job, part, gpu, slot):
    cmd = ["python", str(ROOT / "tracker_core.py"),
           "--video", str(job["video"]),
           "--players-per-team", str(job["players_per_team"]),
           "--model", job["model"], "--imgsz", str(job.get("imgsz", 1280)),
           "--fps-step", str(job["fps_step"]),
           "--tracker", str(job.get("tracker") or "bytetrack"),
           "--track-buffer-sec", str(job.get("track_buffer") or 2.0),
           "--gpu-id", str(gpu), "--no-preview", "--progress"]
    if job.get("ball_crop"):
        cmd.append("--ball-crop")
    if job.get("ball_model"):
        cmd += ["--ball-model", str(job["ball_model"])]
    if part.get("half"):
        cmd += ["--half", str(part["half"])]
    elif part.get("segment"):
        cmd += ["--segment", str(part["segment"]), "--segments", str(part["n"])]
    job_log(job, f"[{slot}] start: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, cwd=str(DATA), text=True, start_new_session=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    job["_procs"][slot] = proc
    buf, line = "", ""
    logf = open(job_log_path(job), "a", encoding="utf-8")
    try:
        while True:
            chunk = proc.stdout.read(128)
            if not chunk:
                break
            buf += chunk
            if (m := PCT_RE.findall(buf)):
                job["_prog"][slot] = float(m[-1])
            if (m := FPS_RE.findall(buf)):
                job["_fps"][slot] = float(m[-1])
            if (m := ETA_RE.findall(buf)):
                job["_eta"][slot] = m[-1]
            buf = buf[-200:]
            # Fortschrittsbalken (\r) nicht ins Log, alles andere zeilenweise
            line += chunk
            while "\n" in line or "\r" in line:
                cut = min(i for i in (line.find("\n"), line.find("\r")) if i >= 0)
                part, line = line[:cut], line[cut + 1:]
                if part.strip() and not part.lstrip().startswith("["):
                    logf.write(f"[{slot}] {part.rstrip()}\n")
                elif part.strip() and not PCT_RE.search(part):
                    logf.write(f"[{slot}] {part.rstrip()}\n")
            logf.flush()
    finally:
        logf.close()
    proc.wait()
    job_log(job, f"[{slot}] ende: returncode {proc.returncode}")
    return proc.returncode


H2_ID_OFFSET = 100000     # Track-IDs der 2. Halbzeit, damit sie nicht mit HZ1 kollidieren


def _part_offset(stem):
    """Track-ID-Versatz je Teil, damit IDs über alle Teile eindeutig sind."""
    m = re.search(r"_(h|s)(\d+)$", stem)
    if not m:
        return 0
    return (int(m.group(2)) - 1) * H2_ID_OFFSET


def _run_post(job, stem):
    """Nachlauf: Track-Stitching + Ballbereinigung (CPU). Fehler brechen die Analyse nicht ab."""
    po = load_settings().get("post") or {}
    cmd = ["python", str(ROOT / "postprocess.py"), stem + "_analysis.jsonl",
           "--id-offset", str(_part_offset(stem)),
           "--gap-sec", str(po.get("gap_sec", 2.5)), "--max-speed", str(po.get("max_speed", 0.12)),
           "--color-max", str(po.get("color_max", 30.0)),
           "--ball-speed", str(po.get("ball_speed", 1.0)), "--ball-gap", str(po.get("ball_gap", 1.2))]
    try:
        r = subprocess.run(cmd, cwd=str(DATA), text=True, capture_output=True)
        job_log(job, "[post] " + (r.stdout or "").strip().replace("\n", " | "))
        if r.returncode != 0:
            job_log(job, "[post] FEHLER " + (r.stderr or "")[-800:])
            return {}
        return json.loads(Path(stem + "_analysis_post.json").read_text(encoding="utf-8"))
    except Exception as e:
        job_log(job, f"[post] Ausnahme: {e}")
        return {}


def _merge_post(parts):
    """Stitch-/Ball-Statistik über Halbzeiten zusammenfassen."""
    out = {"tracks_before": 0, "tracks_after": 0, "merges": 0, "over_30s_before": 0,
           "over_30s_after": 0, "ball_outliers": 0, "ball_interp": 0, "ball_pct_real": [], "ball_pct_interp": [],
           "pct30_before": [], "pct30_after": [], "pct2m_before": [], "pct2m_after": []}
    any_ = False
    for p in parts:
        st, bl = (p or {}).get("stitch") or {}, (p or {}).get("ball") or {}
        if st:
            any_ = True
            out["tracks_before"] += st["before"]["tracks"]
            out["tracks_after"] += st["after"]["tracks"]
            out["merges"] += st["merges"]
            out["over_30s_before"] += st["before"]["over_30s"]
            out["over_30s_after"] += st["after"]["over_30s"]
            for k, src in (("pct30_before", ("before", "pct_in_30s")), ("pct30_after", ("after", "pct_in_30s")),
                           ("pct2m_before", ("before", "pct_in_2min")), ("pct2m_after", ("after", "pct_in_2min"))):
                v = st.get(src[0], {}).get(src[1])
                if v is not None:
                    out[k].append(v)
        if bl:
            any_ = True
            out["ball_outliers"] += bl.get("outliers_removed", 0)
            out["ball_interp"] += bl.get("interpolated", 0)
            out["ball_pct_real"].append(bl.get("ball_pct_real", 0))
            out["ball_pct_interp"].append(bl.get("ball_pct_with_interp", 0))
    if not any_:
        return {}
    for k in ("ball_pct_real", "ball_pct_interp", "pct30_before", "pct30_after", "pct2m_before", "pct2m_after"):
        out[k] = round(sum(out[k]) / len(out[k])) if out[k] else None
    return out


def _run_events(stem, top):
    ev = subprocess.run(["python", str(ROOT / "events.py"), stem + "_analysis.jsonl", "--top", str(top)],
                        cwd=str(DATA), text=True, capture_output=True)
    if ev.returncode != 0:
        raise RuntimeError((ev.stderr or ev.stdout or "events.py fehlgeschlagen").strip())
    return json.loads(Path(stem + "_analysis_highlights.json").read_text(encoding="utf-8"))


def _run_actions(stem):
    """Pässe/Schüsse ableiten (CPU-Nachlauf). Fehler brechen die Analyse nicht ab."""
    try:
        ev = subprocess.run(["python", str(ROOT / "actions.py"), stem + "_analysis.jsonl"],
                            cwd=str(DATA), text=True, capture_output=True)
        if ev.returncode != 0:
            return {}
        return json.loads(Path(stem + "_analysis_actions.json").read_text(encoding="utf-8"))
    except Exception:
        return {}


def _run_teams(stem, team_colors):
    """Team-Zuordnung über Trikotfarbe (CPU). Nutzt die gepickten Referenzfarben,
    sonst 2-Means-Vorschlag. Fehler brechen die Analyse nicht ab."""
    try:
        ref = stem + "_teamref.json"
        Path(ref).write_text(json.dumps(team_colors or {}), encoding="utf-8")
        ev = subprocess.run(["python", str(ROOT / "teams.py"), stem + "_analysis.jsonl", "--ref", ref],
                            cwd=str(DATA), text=True, capture_output=True)
        if ev.returncode != 0:
            return {}
        return json.loads(Path(stem + "_analysis_teams.json").read_text(encoding="utf-8"))
    except Exception:
        return {}


def _match_colors(job):
    return (matches.get(job.get("match_id")) or {}).get("team_colors") or {}


def _parallel(tasks, job):
    for part, gpu, slot in tasks:
        job["_prog"][slot], job["_fps"][slot], job["_eta"][slot] = 0.0, 0.0, ""
        job["_label"][slot] = f"{part['label']} · GPU {gpu}" if part.get("label") else f"GPU {gpu}"
    res, threads = {}, []
    for part, gpu, slot in tasks:
        t = threading.Thread(target=lambda h=part, g=gpu, s=slot: res.__setitem__(s, _run_tracker(job, h, g, s)))
        t.start()
        threads.append(t)
    while any(t.is_alive() for t in threads):
        vals = list(job["_prog"].values())
        job["progress"] = min(80.0, (sum(vals) / len(vals)) * 0.8)
        time.sleep(0.5)
    for t in threads:
        t.join()
    return res


def save_job_meta(job, status=None):
    stem = str(Path(job["video"]).with_suffix(""))
    Path(stem + "_job.json").write_text(json.dumps({
        "model": job.get("model", ""), "players_per_team": job.get("players_per_team", 0),
        "fps_step": job.get("fps_step", 1), "imgsz": job.get("imgsz", 1280),
        "preset": job.get("preset", ""), "split": job.get("split", False),
        "match_id": job.get("match_id", ""), "started_by": job.get("started_by", ""),
        "tracker": job.get("tracker", ""), "track_buffer": job.get("track_buffer"),
        "ball_crop": job.get("ball_crop", False), "ball_model": job.get("ball_model", ""),
        "top": job.get("top", 12), "created": job.get("created"),
        "status": status or job.get("status", ""), "error": job.get("error"),
        "filename": job.get("filename", ""), "fps": job.get("fps"), "total": job.get("total"),
        "parts": job.get("parts"), "streams": job.get("streams"),
        "width": job.get("width"), "height": job.get("height"),
    }), encoding="utf-8")


def preview_loop(job, stem):
    """Während der Analyse periodisch die bisher erkannten Highlights ermitteln (Live-Vorschau)."""
    while job.get("status") == "running":
        time.sleep(10)
        try:
            parts = [(pt.get("half"), stem + pt["suf"]) for pt in job_parts(job)]
            hls = []
            for half, f in parts:
                if not Path(f + "_analysis.jsonl").exists():
                    continue
                ev = subprocess.run(["python", str(ROOT / "events.py"), f + "_analysis.jsonl", "--top", "20"],
                                    cwd=str(DATA), text=True, capture_output=True)
                if ev.returncode != 0:
                    continue
                d = json.loads(Path(f + "_analysis_highlights.json").read_text(encoding="utf-8"))
                for it in d.get("highlights", []):
                    if half:
                        it["half"] = half
                    hls.append(it)
            hls.sort(key=lambda x: x.get("peak", 0))
            job["preview"] = hls
        except Exception:
            pass


def _half_of(job, t):
    """Halbzeit eines Zeitpunkts aus den Spiel-Marken (für Teil-Läufe, die die Pause enthalten)."""
    mk, fps = job.get("marks") or {}, job.get("fps") or 25.0
    hs, he = mk.get("ht_start"), mk.get("ht_end")
    if hs is None or he is None:
        return None
    return 1 if t * fps < hs else 2


def _collect_results(job, stem, parts):
    """Events/Aktionen/Teams je Teil rechnen und zusammenführen."""
    hls, acts, counts = [], [], {}
    tmap, tcounts, tmode = {}, {}, "leer"
    ball_pcts = []
    for pt in parts:
        ps = stem + pt["suf"]
        d = _run_events(ps, job["top"])
        if d.get("ball_pct") is not None:
            ball_pcts.append(d["ball_pct"])
        for it in d.get("highlights", []):
            h = pt.get("half") or _half_of(job, it.get("peak", 0))
            if h:
                it["half"] = h
            hls.append(it)
        a = _run_actions(ps)
        for it in a.get("actions", []):
            h = pt.get("half") or _half_of(job, it.get("t", 0))
            if h:
                it["half"] = h
            acts.append(it)
        for k, v in a.get("counts", {}).items():
            counts[k] = counts.get(k, 0) + v
        tr = _run_teams(ps, _match_colors(job))
        tmap.update(tr.get("tracks", {}))
        for k, v in tr.get("counts", {}).items():
            tcounts[k] = tcounts.get(k, 0) + v
        tmode = tr.get("mode", tmode)
    hls.sort(key=lambda x: -x.get("score", 0))
    for i, it in enumerate(hls, 1):
        it["rank"] = i
    acts.sort(key=lambda x: x.get("t", 0))
    job["highlights"] = hls
    job["ball_pct"] = round(sum(ball_pcts) / len(ball_pcts)) if ball_pcts else None
    job["actions"], job["action_counts"] = acts, counts
    job["teams"], job["team_counts"], job["team_mode"] = tmap, tcounts, tmode


def run_job(job):
    stem = str(Path(job["video"]).with_suffix(""))
    job["_prog"], job["_fps"], job["_eta"], job["_label"], job["_procs"] = {}, {}, {}, {}, {}
    job["preview"] = []
    # Streams: "auto" = alle gerade freien GPU-Streams (mind. 1), sonst feste Zahl
    want = job.get("streams") or "auto"
    if want == "auto":
        gpus = acquire_slots_auto()
    else:
        gpus = acquire_slots(int(want))              # wartet, bis so viele Streams frei sind
    if job.get("status") == "cancelled":             # in der Wartezeit abgebrochen
        release_slots(gpus)
        return
    n = len(gpus)
    if n > 1 and (job.get("total") or 0) < n * 30 * 60:   # weniger als 1 min Video je Stream lohnt nicht
        n = max(1, (job.get("total") or 0) // (30 * 60))
        release_slots(gpus[n:])
        gpus = gpus[:n]
    parts = make_parts(n)
    job["parts"], job["gpu_id"] = parts, gpus[0]
    job["gpu_id2"] = gpus[1] if len(gpus) > 1 else gpus[0]
    try:
        save_job_meta(job, "running")
        threading.Thread(target=preview_loop, args=(job, stem), daemon=True).start()
        job["status"] = "running"
        job["stage"] = (f"Analysiere: {n} Streams parallel auf {len(set(gpus))} GPU(s)" if n > 1
                        else "Analysiere: Tracking (GPU)")
        job_log(job, f"{n} Stream(s) auf GPUs {gpus}")
        res = _parallel([(pt, g, pt["suf"] or "h1") for pt, g in zip(parts, gpus)], job)
        if job.get("status") == "cancelled":
            raise RuntimeError("abgebrochen")
        if any(rc != 0 for rc in res.values()):
            raise RuntimeError("Analyse (tracker_core) fehlgeschlagen — siehe Job-Log.")
        job["stage"], job["progress"] = "Tracks zusammenführen", 82.0
        job["post"] = _merge_post([_run_post(job, stem + pt["suf"]) for pt in parts])
        job["stage"], job["progress"] = "Highlights filtern", 85.0
        _collect_results(job, stem, parts)
        job["progress"], job["stage"], job["status"] = 100.0, "Fertig", "done"
        save_job_meta(job, "done")
    except Exception as e:
        if job.get("status") == "cancelled":
            job["stage"], job["error"] = "Abgebrochen", None
            save_job_meta(job, "cancelled")
        else:
            job["status"], job["error"] = "error", str(e)
            job_log(job, f"FEHLER: {e}")
            save_job_meta(job, "error")
    finally:
        release_slots(gpus)
    # Kamerabewegungs-Ausgleich automatisch nachgelagert (CPU, GPU-Slot ist frei)
    if job.get("status") == "done" and job.get("match_id") in matches:
        _start_motion(job["match_id"])
    if job.get("status") in ("done", "error"):
        threading.Thread(target=notify_job, args=(job,), daemon=True).start()


def worker():
    while True:
        prio, seq, token, jid = jobq.get()
        try:
            job = jobs.get(jid)
            if not job or job.get("_qtoken") != token:      # veraltetes Ticket (vorgezogen/gelöscht)
                continue
            if job.get("status") != "queued":                 # z. B. abgebrochen
                continue
            run_job(job)
        finally:
            jobq.task_done()


def cancel_job(job):
    """Wartenden Job aus der Reihe nehmen bzw. laufenden Tracker-Prozess beenden."""
    st = job.get("status")
    if st == "queued":
        job["status"], job["stage"] = "cancelled", "Abgebrochen"
        save_job_meta(job, "cancelled")
        return True
    if st in ("running", "paused"):
        job["status"], job["stage"] = "cancelled", "Abgebrochen"
        _signal_job(job, signal.SIGCONT)
        _signal_job(job, signal.SIGTERM)
        return True
    return False


def restart_job(job):
    """Unterbrochenen/fehlgeschlagenen/abgebrochenen Job von vorn in die Reihe stellen."""
    stem = str(Path(job["video"]).with_suffix(""))
    for p in Path(stem).parent.glob(Path(stem).name + "*_analysis*.jsonl"):
        try:
            p.unlink()
        except OSError:
            pass
    job.pop("parts", None)
    job.update(progress=0.0, error=None, highlights=[], actions=[], action_counts={},
               teams={}, team_counts={}, team_mode="leer", post={}, preview=[])
    job["created"] = time.time()
    job_log(job, "neu gestartet")
    enqueue(job)


def notify_job(job):
    """E-Mail an den Starter, wenn eine Analyse fertig oder gescheitert ist (SMTP in den Einstellungen)."""
    try:
        st = load_settings().get("smtp") or {}
        if not st.get("host"):
            return
        users = load_users()
        to = (users.get(job.get("started_by") or "") or {}).get("email")
        if not to:
            return
        m = matches.get(job.get("match_id")) or {}
        name = f"{m.get('home', '?')} vs {m.get('away', '?')}"
        if job.get("status") == "done":
            subj, body = f"Analyse fertig: {name}", f"Die Analyse '{job_label(job)}' von {name} ist fertig."
        else:
            subj, body = f"Analyse fehlgeschlagen: {name}", f"Die Analyse von {name} ist fehlgeschlagen: {job.get('error')}"
        bd = base_domain()
        if bd:
            body += f"\n\nhttps://{bd}/job/{job['id']}"
        send_mail(to, subj, body)
    except Exception as e:
        job_log(job, f"[mail] {e}")


def send_mail(to, subject, body):
    st = load_settings().get("smtp") or {}
    if not st.get("host"):
        raise RuntimeError("Kein SMTP-Server eingestellt.")
    msg = EmailMessage()
    msg["From"] = st.get("from") or st.get("user") or "fussballanalyse@localhost"
    msg["To"] = to
    msg["Subject"] = subject
    msg.set_content(body)
    port = int(st.get("port") or 587)
    if port == 465:
        srv = smtplib.SMTP_SSL(st["host"], port, timeout=20)
    else:
        srv = smtplib.SMTP(st["host"], port, timeout=20)
        if st.get("tls", True):
            srv.starttls()
    try:
        if st.get("user"):
            srv.login(st["user"], st.get("password") or "")
        srv.send_message(msg)
    finally:
        srv.quit()


for _ in range(TOTAL_SLOTS):            # so viele Worker wie Streams -> echte Parallelität
    threading.Thread(target=worker, daemon=True).start()


def _signal_job(job, sig):
    for proc in job.get("_procs", {}).values():
        if proc and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), sig)
            except (ProcessLookupError, OSError):
                pass


# ── Persistenz / Aufräumen ───────────────────────────────────────────────────
def delete_prefix(prefix):
    for p in DATA.glob(prefix + "_*"):
        try:
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink()
        except OSError:
            pass


def save_match_meta(m):
    keys = ("id", "home", "away", "score", "date", "time", "note", "players_per_team",
            "team", "side_home", "filename", "fps", "total", "width", "height", "marks",
            "user_highlights", "owner", "shared", "shared_groups", "created", "team_colors",
            "calibration", "motion", "sketches", "verein",
            "show_analyses", "show_report", "sport", "video_deleted")
    (DATA / f"{m['id']}_match.json").write_text(
        json.dumps({k: m.get(k) for k in keys}, indent=2), encoding="utf-8")


def delete_match(m):
    for jid, j in list(jobs.items()):
        if j.get("match_id") == m["id"]:
            jobs.pop(jid, None)
            delete_prefix(j["id"])
    delete_prefix(m["id"])
    matches.pop(m["id"], None)


def match_analyses(mid):
    return sorted((j for j in jobs.values() if j.get("match_id") == mid),
                  key=lambda j: j["created"], reverse=True)


def rebuild_from_disk():
    # Spiele laden
    for p in sorted(DATA.glob("*_match.json")):
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        mid = m.get("id") or p.name.split("_", 1)[0]
        m.setdefault("marks", {})
        m.setdefault("user_highlights", {})
        m.setdefault("shared", [])
        if not isinstance(m.get("sketches"), dict):   # alt gespeichert als null -> Dict
            m["sketches"] = {}
        # alte Gruppen-Freigaben ([Besitzer, Gruppe]-Paare) verwerfen: nur gid-Strings behalten
        m["shared_groups"] = [g for g in (m.get("shared_groups") or []) if isinstance(g, str)]
        # Video-Pfad wiederfinden
        vids = [q for q in DATA.glob(mid + "_*") if q.suffix.lower() in
                {".mp4", ".mkv", ".avi", ".mov", ".m4v"}]
        m["video"] = str(vids[0]) if vids else None
        matches[mid] = m
    # Analysen laden (Hardlink-Videos <jid>_name mit Highlights) — plus Analysen,
    # deren Video schon gelöscht wurde (Aufbewahrungsfrist): die hängen nur noch an
    # <jid>_<name>_job.json und behalten ihre Ergebnisse (Heatmaps, Highlights).
    VIDEO_EXT = {".mp4", ".mkv", ".avi", ".mov", ".m4v"}
    entries = []
    for p in sorted(DATA.iterdir()):
        if not p.is_file() or "_" not in p.name:
            continue
        if p.suffix.lower() in VIDEO_EXT:
            entries.append((p, False))
        elif p.name.endswith("_job.json"):
            try:
                jm0 = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            jid0 = p.name.split("_", 1)[0]
            fn0 = jm0.get("filename") or ""
            if fn0 and not (DATA / f"{jid0}_{fn0}").exists():
                entries.append((DATA / f"{jid0}_{fn0}", True))
    for p, gone in entries:
        jid, filename = p.name.split("_", 1)
        if len(jid) != 12 or jid in jobs or jid in matches:
            continue
        stem = str(p.with_suffix(""))

        def _read(fn):
            f = Path(fn)
            try:
                return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
            except Exception:
                return {}
        jm, mk = _read(stem + "_job.json"), _read(stem + "_marks.json")
        single = Path(stem + "_analysis_highlights.json")
        split = Path(stem + "_h1_analysis_highlights.json").exists()
        parts_meta = jm.get("parts") or None
        if parts_meta:
            finished = all(Path(stem + pt["suf"] + "_analysis_highlights.json").exists() for pt in parts_meta)
        else:
            finished = single.exists() or split
        if not finished and not jm:
            continue
        # Analyse war beim Neustart noch nicht fertig (lief/wartete) -> "unterbrochen",
        # kann per Knopf neu gestartet werden; abgebrochene/fehlgeschlagene bleiben sichtbar
        interrupted = not finished
        if gone and interrupted:
            continue                        # weder Video noch Ergebnis: nichts zu zeigen
        try:
            fps, total, w, h = (video_meta(p) if not gone else
                                (jm.get("fps") or 25.0, jm.get("total") or 0, jm.get("width") or 1920, jm.get("height") or 1080))
        except Exception:
            fps, total, w, h = 25.0, 0, 1920, 1080
        mid = jm.get("match_id", "")
        parent = matches.get(mid, {})
        job = {
            "id": jid, "match_id": mid, "video": str(p), "filename": filename,
            "fps": fps, "total": total, "width": w, "height": h,
            "players_per_team": jm.get("players_per_team", 0),
            "model": jm.get("model", ""), "fps_step": jm.get("fps_step", 1),
            "imgsz": jm.get("imgsz", 1280), "preset": jm.get("preset", ""),
            "tracker": jm.get("tracker", ""), "track_buffer": jm.get("track_buffer"),
            "ball_crop": jm.get("ball_crop", False), "ball_model": jm.get("ball_model", ""),
            "gpu_id": 0, "gpu_id2": min(1, NUM_GPUS - 1), "top": jm.get("top", 12),
            "status": "done", "stage": "Fertig (geladen)", "progress": 100.0,
            "highlights": [], "ball_pct": None, "error": None,
            "created": jm.get("created") or (p.stat().st_mtime if p.exists() else time.time()),
            "split": jm.get("split", split),
            "has_ht": split or (mk.get("ht_start") is not None and mk.get("ht_end") is not None),
            "marks": mk, "started_by": jm.get("started_by", ""),
            "owner": parent.get("owner", ""), "shared": parent.get("shared", []),
            "shared_groups": parent.get("shared_groups", []),
            "post": {}, "players": _read(stem + "_players.json"), "video_deleted": gone,
            "rejected": _read(stem + "_rejected.json"), "parts": parts_meta, "streams": jm.get("streams"),
        }
        if interrupted:
            st = jm.get("status", "")
            if st == "error":
                job.update(status="error", stage="Fehlgeschlagen", progress=0.0, error=jm.get("error"))
            elif st == "cancelled":
                job.update(status="cancelled", stage="Abgebrochen", progress=0.0)
            else:
                job.update(status="interrupted", stage="Unterbrochen (Server-Neustart)", progress=0.0)
            jobs[jid] = job
            continue
        parts = job_parts(job)
        job["post"] = _merge_post([_read(stem + pt["suf"] + "_analysis_post.json") for pt in parts])
        try:
            hls, acts, counts, pcts = [], [], {}, []
            tmap, tcounts, tmode = {}, {}, "leer"
            for pt in parts:
                ps = stem + pt["suf"]
                d = _read(ps + "_analysis_highlights.json")
                if d.get("ball_pct") is not None:
                    pcts.append(d["ball_pct"])
                for it in d.get("highlights", []):
                    h = pt.get("half") or _half_of(job, it.get("peak", 0))
                    if h:
                        it["half"] = h
                    hls.append(it)
                a = _read(ps + "_analysis_actions.json")
                for it in a.get("actions", []):
                    h = pt.get("half") or _half_of(job, it.get("t", 0))
                    if h:
                        it["half"] = h
                    acts.append(it)
                for k, v in a.get("counts", {}).items():
                    counts[k] = counts.get(k, 0) + v
                tr = _read(ps + "_analysis_teams.json")
                tmap.update(tr.get("tracks", {}))
                for k, v in tr.get("counts", {}).items():
                    tcounts[k] = tcounts.get(k, 0) + v
                tmode = tr.get("mode", tmode)
            if len(parts) > 1:
                hls.sort(key=lambda x: -x.get("score", 0))
                for i, it in enumerate(hls, 1):
                    it["rank"] = i
            acts.sort(key=lambda x: x.get("t", 0))
            job["highlights"], job["actions"], job["action_counts"] = hls, acts, counts
            job["ball_pct"] = round(sum(pcts) / len(pcts)) if pcts else None
            job["teams"], job["team_counts"], job["team_mode"] = tmap, tcounts, tmode
        except Exception:
            pass
        jobs[jid] = job


# ── Schema-Migrationen (laufen einmal beim Start, mit Backup) ─────────────────
SCHEMA_VERSION = 3
META_FILE = DATA / "meta.json"


def _schema_version():
    try:
        return int(json.loads(META_FILE.read_text(encoding="utf-8")).get("schema", 1))
    except Exception:
        return 1                      # vor Einführung der Versionierung


def _set_schema(v):
    META_FILE.write_text(json.dumps({"schema": v}, indent=2), encoding="utf-8")


def _backup_data(tag):
    import datetime
    bdir = DATA / "backups" / f"{tag}-{datetime.datetime.now():%Y%m%d-%H%M%S}"
    bdir.mkdir(parents=True, exist_ok=True)
    for p in DATA.glob("*.json"):
        try:
            shutil.copy2(p, bdir / p.name)
        except OSError:
            pass
    return bdir


def _migrate_v2_users_trainers():
    """users.json: Einzel-Feld 'trainer' -> Liste 'trainers'."""
    if not USERS_FILE.exists():
        return
    try:
        u = json.loads(USERS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return
    changed = False
    for rec in u.values():
        if isinstance(rec, dict) and "trainer" in rec and "trainers" not in rec:
            t = rec.pop("trainer")
            rec["trainers"] = [t] if t else []
            changed = True
    if changed:
        USERS_FILE.write_text(json.dumps(u, indent=2), encoding="utf-8")


def _migrate_v3_vereine():
    """Mandantenfähigkeit: einen Default-Verein anlegen und alle bestehenden
    Nutzer + Spiele diesem zuordnen (Namen später änderbar)."""
    vereine = load_vereine()
    if vereine:
        vid = next(iter(vereine))
    else:
        vid = uuid.uuid4().hex[:12]
        save_vereine({vid: {"name": "SKV Büttelborn"}})
    if USERS_FILE.exists():
        try:
            u = json.loads(USERS_FILE.read_text(encoding="utf-8"))
            ch = False
            for rec in u.values():
                if isinstance(rec, dict) and not rec.get("verein"):
                    rec["verein"] = vid
                    ch = True
            if ch:
                USERS_FILE.write_text(json.dumps(u, indent=2), encoding="utf-8")
        except Exception:
            pass
    for p in DATA.glob("*_match.json"):
        try:
            mj = json.loads(p.read_text(encoding="utf-8"))
            if not mj.get("verein"):
                mj["verein"] = vid
                p.write_text(json.dumps(mj, indent=2), encoding="utf-8")
        except Exception:
            pass


def run_migrations():
    cur = _schema_version()
    fresh = not META_FILE.exists() and not USERS_FILE.exists()
    if fresh or cur >= SCHEMA_VERSION:
        _set_schema(SCHEMA_VERSION)    # Neuinstallation bzw. schon aktuell: nur markieren
        return
    backup = _backup_data("pre-migrate")
    if cur < 2:
        _migrate_v2_users_trainers()
    if cur < 3:
        _migrate_v3_vereine()
    _set_schema(SCHEMA_VERSION)
    print(f"[Migration] Schema {cur} -> {SCHEMA_VERSION} (Backup: {backup})")


run_migrations()
rebuild_from_disk()


# ── Auth-Seiten ──────────────────────────────────────────────────────────────
@app.route("/first-run", methods=["GET", "POST"])
def first_run():
    if load_users():
        return redirect(url_for("login"))
    if request.method == "POST":
        u, p = request.form.get("username", "").strip(), request.form.get("password", "")
        if u and len(p) >= MIN_PW:
            save_users({u: {"hash": generate_password_hash(p), "role": "admin"}})
            session["user"] = u
            session.permanent = True
            audit("login", u, "erstes Konto angelegt", user=u)
            return redirect(url_for("index"))
        return render_template("login.html", first=True, err=f"Benutzername und Passwort (mind. {MIN_PW} Zeichen) nötig.")
    return render_template("login.html", first=True)


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        u, p = request.form.get("username", "").strip(), request.form.get("password", "")
        ip = _client_ip()
        wait = login_blocked(u, ip)
        if wait:
            audit("login_blocked", u, f"{wait}s", user=u)
            return render_template("login.html", err=f"Zu viele Fehlversuche — bitte {wait} s warten.")
        users = load_users()
        if u in users and check_password_hash(users[u]["hash"], p):
            session.clear()
            session["user"] = u
            session.permanent = True
            login_ok(u, ip)
            audit("login", u, user=u)
            return redirect(url_for("index"))
        login_failed(u, ip)
        audit("login_fail", u, user=u)
        return render_template("login.html", err="Login fehlgeschlagen.")
    return render_template("login.html")


@app.route("/logout")
def logout():
    audit("logout", cur() or "")
    session.pop("user", None)
    return redirect(url_for("login"))


DEFAULT_PRIVACY = """<h2>Datenschutzhinweise</h2>
<p>Diese Plattform dient der sportlichen Analyse von Spielen des Vereins. Verantwortlich im Sinne der DSGVO ist der
Verein; Betreiber der Technik ist der auf der Admin-Seite genannte Ansprechpartner.</p>
<p><b>Was wird gespeichert?</b> Spielvideos, daraus berechnete Positions-/Bewegungsdaten (ohne Gesichtserkennung),
von Trainern und Spielern gesetzte Marker und Skizzen, Benutzerkonten (Name, Rolle, Verein, optional E-Mail) sowie
ein Zugriffsprotokoll (wer hat wann welches Spiel/Video geöffnet).</p>
<p><b>Rechtsgrundlage</b> ist die Einwilligung der Spielerinnen und Spieler bzw. ihrer Erziehungsberechtigten.
Ohne erteilte Einwilligung werden Spiele für ein Spielerkonto nicht freigegeben und keine Namen mit
Bewegungsdaten verknüpft. Gegnerische Spieler werden nie namentlich erfasst.</p>
<p><b>Wer sieht was?</b> Nur angemeldete Nutzer des eigenen Vereins, und nur die Spiele, die ein Trainer ausdrücklich
freigegeben hat. Es gibt keine öffentlichen Links. Clips werden nur auf ausdrücklichen Wunsch erzeugt und nach kurzer
Zeit automatisch gelöscht.</p>
<p><b>Speicherdauer:</b> Videos werden nach der vom Verein festgelegten Frist automatisch gelöscht; das Zugriffsprotokoll
nach der eingestellten Frist. Beim Löschen eines Kontos werden alle damit verknüpften Marker, Skizzen und Zuordnungen
entfernt.</p>
<p><b>Deine Rechte:</b> Auskunft (Export aller zu dir gespeicherten Daten), Berichtigung, Löschung und Widerruf der
Einwilligung — jederzeit beim Trainer oder Verein.</p>"""


@app.route("/datenschutz")
def datenschutz():
    txt = (load_settings().get("privacy_text") or "").strip() or DEFAULT_PRIVACY
    return render_template("datenschutz.html", text=txt, logged=bool(cur()))


# ── Admin ────────────────────────────────────────────────────────────────────
@app.route("/admin")
def admin():
    mv = verein_of(cur())
    trs = trainers() if is_admin() else trainers_in_verein(mv)
    allv = load_vereine()
    mu = manageable_users()
    user_roles = {u: _rec_roles(r) for u, r in mu.items()}
    role_counts = {r: sum(1 for rl in user_roles.values() if r in rl) for r in ROLES}
    player_groups = {u: groups_of_player(u) for u, r in mu.items() if _rec_has(r, "spieler")}
    consent = {u: consent_of(u, mu) for u, r in mu.items() if _rec_has(r, "spieler")}
    st = load_settings()
    allu = load_users()
    return render_template("admin.html", users=mu, me=cur(), my_email=(allu.get(cur()) or {}).get("email", ""),
                           roles=assignable_roles(), trainers=trs, player_groups=player_groups,
                           user_roles=user_roles, role_counts=role_counts, consent=consent,
                           consent_states=CONSENT_STATES,
                           vereine=(allv if is_admin() else {}),
                           my_verein=mv, my_v=(allv.get(mv) or {}),
                           is_admin=is_admin(), min_pw=MIN_PW,
                           presets=PRESETS, preset_keys=PRESET_KEYS, trackers=TRACKERS,
                           preset_list=visible_presets(True), builtin_keys=PRESET_KEYS,
                           preset_labels=PRESET_LABELS, yolo_models=YOLO_MODELS,
                           base_domain=base_domain(), settings=st, smtp=st.get("smtp") or {},
                           total_slots=TOTAL_SLOTS, num_gpus=NUM_GPUS, slots_per_gpu=SLOTS_PER_GPU,
                           post=st.get("post") or {}, privacy_default=DEFAULT_PRIVACY)


# ── Admin: Detektions-Qualität (Basis für den späteren Ball-Labeling-Loop) ─────
def _analysis_files(job):
    """JSONL-Dateien einer Analyse (eine, h1/h2 bei alten Halbzeit-Läufen, s1..sN bei Segmenten)."""
    stem = str(Path(job["video"]).with_suffix(""))
    files = [stem + pt["suf"] + "_analysis.jsonl" for pt in job_parts(job)]
    return stem, [f for f in files if Path(f).exists()]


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
    return app.response_class("\n".join(out), mimetype="text/css")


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
            "sport_name": sp["name"], "sport_icon": sp["icon"], "nav": nav}


@app.route("/admin/presets", methods=["POST"])
def admin_presets():
    global PRESETS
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
    PRESETS = pr
    audit("presets_change", ",".join(pr))
    return redirect(url_for("admin"))


@app.route("/admin/presets/add", methods=["POST"])
def admin_presets_add():
    """Eigene Stufe anlegen — als Kopie einer bestehenden, standardmäßig nur für Admins sichtbar."""
    global PRESETS
    require(is_admin())
    label = (request.form.get("label") or "").strip()[:40]
    key = re.sub(r"[^a-z0-9_-]", "", label.lower().replace(" ", "-").replace("ä", "ae").replace("ö", "oe").replace("ü", "ue"))[:32]
    base = request.form.get("copy_from") or "normal"
    if not key or key in PRESETS or base not in PRESETS:
        abort(400, "Name fehlt, ist ungültig oder schon vergeben.")
    pr = {k: dict(v) for k, v in PRESETS.items()}
    pr[key] = dict(pr[base], label=label, desc="", admin_only=True)
    save_presets(pr)
    PRESETS = pr
    audit("preset_add", key)
    return redirect(url_for("admin"))


@app.route("/admin/presets/delete", methods=["POST"])
def admin_presets_delete():
    global PRESETS
    require(is_admin())
    key = request.form.get("key", "")
    if key in PRESET_KEYS or key not in PRESETS:
        abort(400)
    pr = {k: dict(v) for k, v in PRESETS.items() if k != key}
    save_presets(pr)
    PRESETS = pr
    audit("preset_delete", key)
    return redirect(url_for("admin"))


@app.route("/admin/settings", methods=["POST"])
def admin_settings():
    """Globale Einstellungen (nur Admin): je nach Formular-Abschnitt."""
    s = load_settings()
    sec = request.form.get("section", "domain")
    if sec == "domain":
        bd = (request.form.get("base_domain") or "").strip().lower().lstrip(".")
        s["base_domain"] = re.sub(r"[^a-z0-9.\-]", "", bd)
    elif sec == "retention":
        def _i(k, d, lo, hi):
            try:
                return max(lo, min(hi, int(request.form.get(k, d))))
            except (TypeError, ValueError):
                return d
        s["retention_video_days"] = _i("retention_video_days", 0, 0, 3650)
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
    roles = [r for r in request.form.getlist("roles") if r in allowed]
    if not roles:                       # Rückfall: Einzel-Feld 'role'
        r = request.form.get("role", "trainer")
        roles = [r] if r in allowed else []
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
    users = load_users()
    if u in users and len(users) > 1:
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
        audit("user_delete", u)
        if u == cur():
            session.pop("user", None)
            return redirect(url_for("login"))
    return redirect(url_for("admin"))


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


# ── Gruppen (= Mannschaften): Spieler UND Trainer sind Mitglieder der Gruppe ──
@app.route("/team")
def team():
    require(can_analyze())
    vereine = load_vereine()

    def vlabel(vid):
        return (vereine.get(vid) or {}).get("name", "—")

    groups = []
    for gid, grp in sorted(my_groups().items(),
                           key=lambda kv: (vlabel(kv[1].get("verein")), (kv[1].get("name") or "").lower())):
        vid = grp.get("verein")
        groups.append({
            "gid": gid, "name": grp.get("name", ""), "verein": vid, "verein_name": vlabel(vid),
            "players": grp.get("players") or [], "trainers": grp.get("trainers") or [],
            "vplayers": players_in_verein(vid), "vtrainers": coaches_in_verein(vid),
            "can_manage": group_can_manage(grp)})
    if is_admin():
        create_vereine = [{"vid": vid, "name": v.get("name")} for vid, v in vereine.items()]
    else:
        vv = verein_of(cur())
        create_vereine = [{"vid": vv, "name": vlabel(vv)}] if vv else []
    return render_template("team.html", me=cur(), admin=is_admin(),
                           groups=groups, create_vereine=create_vereine)


@app.route("/group/new", methods=["POST"])
def group_new():
    require(can_analyze())
    name = request.form.get("name", "").strip()[:80]
    vid = request.form.get("verein", "") if is_admin() else verein_of(cur())
    if name and vid in load_vereine():
        g = load_groups()
        # Trainer, der anlegt, ist automatisch Trainer-Mitglied
        trs = [cur()] if (has_role(cur(), "trainer") or has_role(cur(), "analyst")) else []
        g[uuid.uuid4().hex[:12]] = {"verein": vid, "name": name, "players": [], "trainers": trs}
        save_groups(g)
    return redirect(url_for("team"))


@app.route("/group/rename", methods=["POST"])
def group_rename():
    require(can_analyze())
    gid, new = request.form.get("gid", ""), request.form.get("new", "").strip()[:80]
    g = load_groups()
    if gid in g and group_can_manage(g[gid]) and new:
        g[gid]["name"] = new
        save_groups(g)
    return redirect(url_for("team"))


@app.route("/group/delete", methods=["POST"])
def group_delete():
    require(can_analyze())
    gid = request.form.get("gid", "")
    g = load_groups()
    if gid in g and group_can_manage(g[gid]):
        g.pop(gid)
        save_groups(g)
        for mm in matches.values():                 # Gruppe aus allen Freigaben entfernen
            if gid in (mm.get("shared_groups") or []):
                mm["shared_groups"] = [x for x in mm["shared_groups"] if x != gid]
                save_match_meta(mm)
                for j in match_analyses(mm["id"]):
                    j["shared_groups"] = mm["shared_groups"]
    return redirect(url_for("team"))


@app.route("/group/member", methods=["POST"])
def group_member():
    """Spieler oder Trainer per Klick zur Gruppe hinzufügen/entfernen (AJAX)."""
    require(can_analyze())
    gid = request.form.get("gid", "")
    who = request.form.get("who", "")
    kind = request.form.get("kind", "")        # "players" | "trainers"
    act = request.form.get("act", "")
    g = load_groups()
    grp = g.get(gid)
    if not grp or not group_can_manage(grp) or kind not in ("players", "trainers"):
        abort(403)
    vid = grp.get("verein")
    valid = set(players_in_verein(vid) if kind == "players" else coaches_in_verein(vid))
    lst = grp.setdefault(kind, [])
    if act == "add" and who in valid and who not in lst:
        lst.append(who)
        lst.sort()
        save_groups(g)
    elif act == "remove" and who in lst:        # Entfernen immer erlaubt (auch Reste)
        lst.remove(who)
        save_groups(g)
    if request.form.get("ajax"):
        return jsonify(players=grp.get("players", []), trainers=grp.get("trainers", []))
    return redirect(url_for("team"))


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
        for user, lst in (m.get("user_highlights") or {}).items():
            for h in (lst or []):
                items.append({"kind": "marker", "mid": mid, "t": round(float(h.get("t", 0)), 2),
                              "date": date, "mlabel": label, "type": h.get("type", ""),
                              "team": goal_team(m, h.get("t", 0), h.get("type", "")),
                              "note": h.get("note", ""), "by": user})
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
                           no_consent=no_consent,
                           server_videos=(_importable_videos() if is_admin() else []),
                           can_edit=can_edit, can_analyze=can_analyze(), can_manage=can_manage(m),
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
                           share_trainers=share_trainers)


REPORT_MARKERS = ("linkes Tor", "rechtes Tor", "Chance", "Ecke", "Freistoß", "Elfmeter",
                  "Foul", "Gelbe Karte", "Rote Karte", "Abseits", "Parade", "Sonstiges")


def _intensity_series(job, n=140):
    """Geglättete Intensitätskurve aus der Analyse-JSONL (wie events.py), auf 0..1 normiert."""
    if not job:
        return []
    stem = str(Path(job["video"]).with_suffix(""))
    files = ([stem + "_h1_analysis.jsonl", stem + "_h2_analysis.jsonl"]
             if job.get("split") and job.get("has_ht") else [stem + "_analysis.jsonl"])
    series = []
    for fp in files:
        if not Path(fp).exists():
            continue
        try:
            meta, frames = events_mod.load(fp)
            if len(frames) < 2:
                continue
            s = events_mod.compute_interest(meta, frames)
            dt = (frames[-1]["t"] - frames[0]["t"]) / max(1, len(frames) - 1)
            win = max(1, int(events_mod.SMOOTH_SEC / dt)) if dt > 0 else 5
            sm = events_mod.smooth(s, win)
            series += [(s[i]["t"], sm[i]) for i in range(len(s))]
        except Exception:
            continue
    series.sort(key=lambda x: x[0])
    if not series:
        return []
    step = max(1, len(series) // n)
    pts = series[::step]
    mx = max((v for _, v in pts), default=1.0) or 1.0
    return [{"t": round(t, 1), "v": round(v / mx, 3)} for t, v in pts]


def _momentum_from(files, teams, t0=None, t1=None, n=160, win_sec=25.0):
    """Team-Momentum aus Ballbesitz-Näherung über die gegebenen JSONL-Dateien,
    optional auf das Zeitfenster [t0, t1] beschränkt. Pro Frame „hat" das Team des
    ballnächsten Spielers den Ball (+1 Heim, -1 Gast), über win_sec geglättet.
    Rückgabe: Liste {t, m} mit m in [-1, 1] (>0 Heim, <0 Gast)."""
    ts, vs = [], []
    for fp in files:
        if not Path(fp).exists():
            continue
        try:
            _, frames = events_mod.load(fp)
        except Exception:
            continue
        for fr in frames:
            t = fr.get("t", 0)
            if (t0 is not None and t < t0) or (t1 is not None and t > t1):
                continue
            b, ps = fr.get("b"), fr.get("p") or []
            sign, best, bd = 0.0, None, None
            if b and ps:
                for p in ps:
                    lab = teams.get(str(p[0]))
                    if lab not in ("home", "away"):
                        continue
                    d = (p[1] - b[0]) ** 2 + (p[2] - b[1]) ** 2
                    if bd is None or d < bd:
                        bd, best = d, lab
                sign = 1.0 if best == "home" else -1.0 if best == "away" else 0.0
            ts.append(t)
            vs.append(sign)
    if len(ts) < 2:
        return []
    order = sorted(range(len(ts)), key=lambda i: ts[i])
    ts = [ts[i] for i in order]
    vs = [vs[i] for i in order]
    dt = (ts[-1] - ts[0]) / max(1, len(ts) - 1)
    half = max(1, int(win_sec / dt) // 2) if dt > 0 else 12
    csum = [0.0]
    for v in vs:
        csum.append(csum[-1] + v)
    step = max(1, len(vs) // n)
    out = []
    for i in range(0, len(vs), step):
        a, b = max(0, i - half), min(len(vs), i + half + 1)
        mval = (csum[b] - csum[a]) / (b - a)
        out.append({"t": round(ts[i], 1), "m": round(max(-1.0, min(1.0, mval)), 3)})
    return out


def _momentum_halves(job, m, teams):
    """Momentum je Halbzeit: [(Label, Serie), …]. Bei Split über die beiden
    JSONL, sonst über die Halbzeit-Marken (ht_start/ht_end) getrennt."""
    if not job or not teams:
        return []
    _, files = _analysis_files(job)
    if not files:
        return []
    fps = m.get("fps") or 25.0
    mk = m.get("marks") or {}
    hs, he = mk.get("ht_start"), mk.get("ht_end")
    if hs is not None and he is not None:
        out = []
        s1 = _momentum_from(files, teams, t1=hs / fps)
        s2 = _momentum_from(files, teams, t0=he / fps)
        if s1:
            out.append(("1. Halbzeit", s1))
        if s2:
            out.append(("2. Halbzeit", s2))
        if out:
            return out
    s = _momentum_from(files, teams)
    return [("Spiel", s)] if s else []


def _momentum_bars(series):
    """Serie {t,m} -> Balken (x,w,y,h,home), x über die eigene Zeitspanne 0..100."""
    if not series:
        return []
    t0 = series[0]["t"]
    t1 = series[-1]["t"]
    span = (t1 - t0) or 1.0
    bw = max(0.4, 100.0 / len(series) * 0.92)
    bars = []
    for p in series:
        x = (p["t"] - t0) / span * 100 - bw / 2
        h = abs(p["m"]) * 48.0
        bars.append({"x": round(max(0, x), 2), "w": round(bw, 2),
                     "y": round(50.0 - h if p["m"] >= 0 else 50.0, 2),
                     "h": round(h, 2), "home": p["m"] >= 0})
    return bars


def _frame_halves(job, m, pick):
    """[(Label, [pick(fr), …]), …] je Halbzeit. pick(fr) liefert das zu
    behaltende Element oder None. Teilung über Split-Dateien bzw. Halbzeit-Marken."""
    if not job:
        return []
    stem = str(Path(job["video"]).with_suffix(""))

    def collect(files, t0=None, t1=None):
        out = []
        for fp in files:
            if not Path(fp).exists():
                continue
            try:
                _, frames = events_mod.load(fp)
            except Exception:
                continue
            for fr in frames:
                t = fr.get("t", 0)
                if (t0 is not None and t < t0) or (t1 is not None and t > t1):
                    continue
                it = pick(fr)
                if it is not None:
                    out.append(it)
        return out

    _, files = _analysis_files(job)
    if not files:
        return []
    f = files
    fps = m.get("fps") or 25.0
    mk = m.get("marks") or {}
    hs, he = mk.get("ht_start"), mk.get("ht_end")
    if hs is not None and he is not None:
        res = []
        a1, a2 = collect(f, t1=hs / fps), collect(f, t0=he / fps)
        if a1:
            res.append(("1. Halbzeit", a1))
        if a2:
            res.append(("2. Halbzeit", a2))
        if res:
            return res
    xs = collect(f)
    return [("Spiel", xs)] if xs else []


def _ball_halves(job, m):
    """[(Label, [(f, [cx,cy]), …]), …] je Halbzeit — nur Frames mit Ball."""
    return _frame_halves(job, m, lambda fr: (
        (int(fr.get("f", 0)), fr["b"]) if fr.get("b") else None))


def _player_halves(job, m):
    """[(Label, [(f, [[id,cx,feet_y], …]), …]), …] je Halbzeit — Frames mit Spielern."""
    return _frame_halves(job, m, lambda fr: (
        (int(fr.get("f", 0)), fr["p"]) if fr.get("p") else None))


_HM_GX, _HM_GY = 24, 15   # Rasterauflösung der Heatmap


def _bin_grid(pts, x0, y0, x1, y1):
    """Punkte (Nx2) in ein GXxGY-Raster über [x0,x1]x[y0,y1] zählen -> Zellen."""
    import numpy as np
    w, h = (x1 - x0) or 1.0, (y1 - y0) or 1.0
    cw, ch = w / _HM_GX, h / _HM_GY
    grid = np.zeros((_HM_GY, _HM_GX))
    for x, y in pts:
        i = int((x - x0) / w * _HM_GX)
        j = int((y - y0) / h * _HM_GY)
        if 0 <= i < _HM_GX and 0 <= j < _HM_GY:
            grid[j, i] += 1
    mx = grid.max() or 1.0
    cells = []
    for j in range(_HM_GY):
        for i in range(_HM_GX):
            v = grid[j, i] / mx
            if v > 0.02:
                cells.append({"x": round(x0 + i * cw, 2), "y": round(y0 + j * ch, 2),
                              "w": round(cw, 2), "h": round(ch, 2), "v": round(v, 3)})
    return cells


def _heatmap_halves(job, m):
    """Ball-Heatmap je Halbzeit. Pflicht: Kamera-Ausgleich (holt den Ball ins
    stabile Bezugsbild). Mit Kalibrierung -> echte Draufsicht (A), sonst
    stabilisierte Kameraansicht (B)."""
    motion = _load_motion(m)
    if not motion:
        return {"mode": "none", "halves": []}
    import numpy as np
    frames = motion["frames"]
    fps = motion.get("fps") or (m.get("fps") or 25.0)

    def M_of(f):
        return frames[str(_nearest_frame(motion, f))]

    cal = m.get("calibration") or {}
    has_pitch = bool(cal.get("H_img2pitch") and cal.get("ref_t") is not None)
    H0 = L = Wm = None
    if has_pitch:
        Mcal = M_of(int(round(cal["ref_t"] * fps)))
        try:
            H0 = calib_mod.anchor_img2pitch(cal["H_img2pitch"], Mcal)
            L, Wm = float(cal["pitch"][0]), float(cal["pitch"][1])
        except Exception:
            has_pitch = False

    halves = _ball_halves(job, m)
    refs = []
    for lab, bs in halves:
        pts = []
        for f, b in bs:
            M = M_of(f)
            den = (M[6] * b[0] + M[7] * b[1] + M[8]) or 1e-9
            pts.append([(M[0] * b[0] + M[1] * b[1] + M[2]) / den,
                        (M[3] * b[0] + M[4] * b[1] + M[5]) / den])
        refs.append((lab, np.array(pts, float) if pts else np.zeros((0, 2))))

    out_halves = []
    if has_pitch:
        model = calib_mod.pitch_model(L, Wm)
        segs = [{"x1": round(s[0], 2), "y1": round(s[1], 2),
                 "x2": round(s[2], 2), "y2": round(s[3], 2)} for s in model["segments"]]
        circle = " ".join(f"{p[0]:.2f},{p[1]:.2f}" for p in model["circle"])
        for lab, ref in refs:
            cells = []
            if len(ref):
                pit = calib_mod.apply_h(H0, ref)
                cells = _bin_grid(pit, 0, 0, L, Wm)
            out_halves.append({"label": lab, "cells": cells, "vb": f"0 0 {L:.1f} {Wm:.1f}",
                               "segs": segs, "circle": circle})
        return {"mode": "pitch", "halves": out_halves}

    # Kameraansicht: gemeinsamer Ausschnitt (robuste 2/98-Perzentile) über alle HZ
    allpts = np.vstack([r for _, r in refs if len(r)]) if any(len(r) for _, r in refs) else np.zeros((0, 2))
    if not len(allpts):
        return {"mode": "none", "halves": []}
    x0, y0 = np.percentile(allpts, 2, axis=0)
    x1, y1 = np.percentile(allpts, 98, axis=0)
    pad = 0.06
    dx, dy = (x1 - x0) * pad, (y1 - y0) * pad
    x0, y0, x1, y1 = x0 - dx, y0 - dy, x1 + dx, y1 + dy
    vb = f"{x0:.1f} {y0:.1f} {(x1 - x0):.1f} {(y1 - y0):.1f}"
    for lab, ref in refs:
        cells = _bin_grid(ref, x0, y0, x1, y1) if len(ref) else []
        out_halves.append({"label": lab, "cells": cells, "vb": vb, "segs": [], "circle": ""})
    return {"mode": "camera", "halves": out_halves}


def _team_heatmap_halves(job, m):
    """Spieler-Heatmap je Halbzeit UND je Team (Heim/Gast), auf derselben
    Pipeline wie die Ball-Heatmap: Kamera-Ausgleich -> stabil, mit Kalibrierung
    Draufsicht. Nutzt die Teamfarben für die Zuordnung."""
    motion = _load_motion(m)
    if not motion:
        return {"mode": "none", "halves": []}
    teams = (job.get("teams") or {})
    if not teams:
        return {"mode": "no_teams", "halves": []}
    import numpy as np
    frames = motion["frames"]
    fps = motion.get("fps") or (m.get("fps") or 25.0)

    def M_of(f):
        return frames[str(_nearest_frame(motion, f))]

    cal = m.get("calibration") or {}
    has_pitch = bool(cal.get("H_img2pitch") and cal.get("ref_t") is not None)
    H0 = L = Wm = None
    if has_pitch:
        Mcal = M_of(int(round(cal["ref_t"] * fps)))
        try:
            H0 = calib_mod.anchor_img2pitch(cal["H_img2pitch"], Mcal)
            L, Wm = float(cal["pitch"][0]), float(cal["pitch"][1])
        except Exception:
            has_pitch = False

    data = []   # (label, home_ref Nx2, away_ref Nx2)
    for lab, frs in _player_halves(job, m):
        hp, ap = [], []
        for f, players in frs:
            M = M_of(f)
            for p in players:
                side = teams.get(str(p[0]))
                if side not in ("home", "away"):
                    continue
                den = (M[6] * p[1] + M[7] * p[2] + M[8]) or 1e-9
                xy = [(M[0] * p[1] + M[1] * p[2] + M[2]) / den,
                      (M[3] * p[1] + M[4] * p[2] + M[5]) / den]
                (hp if side == "home" else ap).append(xy)
        data.append((lab, np.array(hp, float) if hp else np.zeros((0, 2)),
                     np.array(ap, float) if ap else np.zeros((0, 2))))

    out = []
    if has_pitch:
        model = calib_mod.pitch_model(L, Wm)
        segs = [{"x1": round(s[0], 2), "y1": round(s[1], 2),
                 "x2": round(s[2], 2), "y2": round(s[3], 2)} for s in model["segments"]]
        circle = " ".join(f"{p[0]:.2f},{p[1]:.2f}" for p in model["circle"])
        for lab, hp, ap in data:
            ch = _bin_grid(calib_mod.apply_h(H0, hp), 0, 0, L, Wm) if len(hp) else []
            ca = _bin_grid(calib_mod.apply_h(H0, ap), 0, 0, L, Wm) if len(ap) else []
            out.append({"label": lab, "home": ch, "away": ca,
                        "vb": f"0 0 {L:.1f} {Wm:.1f}", "segs": segs, "circle": circle})
        return {"mode": "pitch", "halves": out}

    stacks = [r for _, hp, ap in data for r in (hp, ap) if len(r)]
    allpts = np.vstack(stacks) if stacks else np.zeros((0, 2))
    if not len(allpts):
        return {"mode": "none", "halves": []}
    x0, y0 = np.percentile(allpts, 2, axis=0)
    x1, y1 = np.percentile(allpts, 98, axis=0)
    dx, dy = (x1 - x0) * 0.06, (y1 - y0) * 0.06
    x0, y0, x1, y1 = x0 - dx, y0 - dy, x1 + dx, y1 + dy
    vb = f"{x0:.1f} {y0:.1f} {(x1 - x0):.1f} {(y1 - y0):.1f}"
    for lab, hp, ap in data:
        out.append({"label": lab,
                    "home": _bin_grid(hp, x0, y0, x1, y1) if len(hp) else [],
                    "away": _bin_grid(ap, x0, y0, x1, y1) if len(ap) else [],
                    "vb": vb, "segs": [], "circle": ""})
    return {"mode": "camera", "halves": out}


def match_markers(m):
    return [{"t": h["t"], "type": h["type"], "user": u}
            for u, lst in (m.get("user_highlights") or {}).items() for h in (lst or [])]


def job_quality(job, m):
    """Automatik gegen Trainer-Marker messen (billig, nur fertige Ergebnisse)."""
    if not job or not m or job.get("status") != "done":
        return None
    return quality_mod.evaluate(match_markers(m), job.get("highlights") or [], job.get("actions") or [])


_METRICS_CACHE = {}     # jid -> (signature, result)


def _pitch_setup(m):
    """(motion, M_of, H0, L, W) oder None, wenn Kalibrierung oder Ausgleich fehlen."""
    cal = m.get("calibration") or {}
    if not (cal.get("H_img2pitch") and cal.get("ref_t") is not None):
        return None
    motion = _load_motion(m)
    if not motion:
        return None
    frames = motion["frames"]
    fps = motion.get("fps") or (m.get("fps") or 25.0)

    def M_of(f):
        return frames[str(_nearest_frame(motion, f))]
    try:
        H0 = calib_mod.anchor_img2pitch(cal["H_img2pitch"], M_of(int(round(cal["ref_t"] * fps))))
        L, W = float(cal["pitch"][0]), float(cal["pitch"][1])
    except Exception:
        return None
    return motion, M_of, H0, L, W


def job_metrics(job, m):
    """Laufleistung/Tempo in Metern (gecacht je Analyse-/Kalibrier-/Ausgleichsstand)."""
    if not job or job.get("status") != "done":
        return None
    setup = _pitch_setup(m)
    if not setup:
        return None
    motion, M_of, H0, L, W = setup
    stem, files = _analysis_files(job)
    if not files:
        return None
    sig = (tuple(Path(f).stat().st_mtime for f in files), Path(_motion_path(_motion_job(m))).stat().st_mtime,
           json.dumps(m.get("calibration", {}).get("H_img2pitch")), json.dumps(sorted((job.get("teams") or {}).items())))
    cached = _METRICS_CACHE.get(job["id"])
    if cached and cached[0] == sig:
        return cached[1]
    mp = Path(stem + "_metrics.json")
    try:
        saved = json.loads(mp.read_text(encoding="utf-8"))
        if saved.get("_sig") == list(map(str, sig)):
            _METRICS_CACHE[job["id"]] = (sig, saved)
            return saved
    except Exception:
        pass
    frames = []
    for fp in files:
        try:
            _, fr = events_mod.load(fp)
            frames += fr
        except Exception:
            continue
    frames.sort(key=lambda x: x.get("t", 0))
    try:
        res = metrics_mod.compute(frames, M_of, H0, L, W, job.get("teams") or {})
    except Exception:
        return None
    res["_sig"] = list(map(str, sig))
    try:
        mp.write_text(json.dumps(res), encoding="utf-8")
    except OSError:
        pass
    _METRICS_CACHE[job["id"]] = (sig, res)
    return res


def build_report(m):
    uh = m.get("user_highlights", {})
    markers = []
    for user, lst in uh.items():
        for h in lst:
            markers.append({"t": h["t"], "type": h["type"], "user": user,
                            "team": goal_team(m, h["t"], h["type"])})
    markers.sort(key=lambda x: x["t"])
    sp_key = sport_of_match(m)
    marker_order = list(sport_cfg(sp_key)["hl"])
    counts = {k: 0 for k in marker_order}
    for mk in markers:
        counts[mk["type"]] = counts.get(mk["type"], 0) + 1
    goals = [g for g in markers if g["type"] in ("linkes Tor", "rechtes Tor")]
    tore_home = sum(1 for g in goals if g["team"] == m.get("home"))
    tore_away = sum(1 for g in goals if g["team"] == m.get("away"))

    done = [j for j in match_analyses(m["id"]) if j.get("status") == "done"]
    job = done[0] if done else None
    acts = job.get("actions", []) if job else []
    shots = sum(1 for a in acts if a.get("type", "").startswith(("Schuss", "Torschuss")))
    on_target = sum(1 for a in acts if a.get("type", "").startswith("Torschuss"))
    passes = ((job.get("action_counts") or {}).get("Pässe gesamt", 0)) if job else 0
    conv = round(100 * len(goals) / shots) if shots else None
    acc = round(100 * on_target / shots) if shots else None

    fps = m.get("fps") or 25.0
    mk = m.get("marks") or {}
    t0 = (mk.get("start") or 0) / fps
    t1 = (mk.get("end") if mk.get("end") is not None else (m.get("total") or 0)) / fps
    span = (t1 - t0) if t1 > t0 else max((x["t"] for x in markers), default=1.0) or 1.0

    def pct(t):
        return max(0.0, min(100.0, (t - t0) / span * 100))

    timeline = [{"pct": round(pct(x["t"]), 2), "type": x["type"], "team": x["team"] or "",
                 "t": x["t"], "goal": x["type"] in ("linkes Tor", "rechtes Tor"), "shot": False}
                for x in markers]
    for a in acts:
        if a.get("type", "").startswith(("Schuss", "Torschuss")):
            timeline.append({"pct": round(pct(a["t"]), 2), "type": a["type"], "team": "",
                             "t": a["t"], "goal": False, "shot": True})
    timeline.sort(key=lambda x: x["t"])

    curve = [{"x": round(pct(p["t"]), 2), "y": p["v"]} for p in _intensity_series(job)]
    if curve:
        line_path = "M " + " L ".join(f"{p['x']:.2f} {(1 - p['y']) * 100:.2f}" for p in curve)
        area_path = (f"M {curve[0]['x']:.2f} 100 L "
                     + " L ".join(f"{p['x']:.2f} {(1 - p['y']) * 100:.2f}" for p in curve)
                     + f" L {curve[-1]['x']:.2f} 100 Z")
    else:
        line_path = area_path = ""

    # Team-Momentum je Halbzeit (Ballbesitz-Näherung, über die Teamfarben)
    teams_map = (job.get("teams") or {}) if job else {}
    mom_halves = [{"label": lab, "bars": _momentum_bars(s)}
                  for lab, s in _momentum_halves(job, m, teams_map)]
    home_col = rgb_hex(m.get("team_colors"), "home", "#2a6df4")
    away_col = rgb_hex(m.get("team_colors"), "away", "#e23b3b")

    heat = _heatmap_halves(job, m) if job else {"mode": "none", "halves": []}
    pheat = _team_heatmap_halves(job, m) if job else {"mode": "none", "halves": []}
    qual = job_quality(job, m)
    metr = job_metrics(job, m)
    players = (job.get("players") or {}) if job else {}
    run_rows = []
    if metr:
        for r in metr.get("top_distance", [])[:12]:
            run_rows.append({"id": r["id"], "name": (players.get(r["id"]) or {}).get("user") or f"Track #{r['id']}",
                             "team": {"home": m.get("home"), "away": m.get("away")}.get(r.get("team"), "—"),
                             "distance_m": r["distance_m"], "top_kmh": r["top_kmh"], "sprints": r["sprints"],
                             "minutes": round(r["duration_s"] / 60)})

    return {
        "quality": qual, "metrics": metr, "run_rows": run_rows,
        "calibrated": bool((m.get("calibration") or {}).get("H_img2pitch")),
        "mom_halves": mom_halves, "home_col": home_col, "away_col": away_col,
        "has_momentum": bool(mom_halves), "heat": heat, "pheat": pheat,
        "home_name": m.get("home") or "Heim", "away_name": m.get("away") or "Gast",
        "counts": counts, "marker_order": marker_order,
        "sport": sp_key, "show_circle": sp_key != "handball",
        "sec_tiles": ([("Paraden", counts.get("Parade", 0)),
                       ("Zeitstrafen", counts.get("Zeitstrafe", 0)),
                       ("7-Meter", counts.get("7-Meter", 0))] if sp_key == "handball"
                      else [("Paraden", counts.get("Parade", 0)),
                            ("Fouls", counts.get("Foul", 0)),
                            ("Ecken", counts.get("Ecke", 0))]),
        "tore": len(goals), "tore_home": tore_home, "tore_away": tore_away,
        "chancen": counts.get("Chance", 0), "ecken": counts.get("Ecke", 0),
        "fouls": counts.get("Foul", 0), "paraden": counts.get("Parade", 0),
        "vorlagen": None,  # Assists: ohne Teamzuordnung der Pässe (noch) nicht ableitbar
        "shots": shots, "on_target": on_target, "passes": passes,
        "conv": conv, "acc": acc, "has_analysis": job is not None,
        "n_markers": len(markers), "timeline": timeline,
        "line_path": line_path, "area_path": area_path,
    }


@app.route("/match/<mid>/report")
def match_report(mid):
    m = matches.get(mid)
    if not m:
        abort(404)
    require(can_view(m))
    # Spieler nur, wenn der Trainer den Bericht freigegeben hat
    require(can_analyze() or m.get("show_report"))
    audit("report_view", mid, f"{m.get('home')} vs {m.get('away')}", once_per=3600)
    return render_template("report.html", m=m, r=build_report(m))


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
    return send_file(m["video"], conditional=True)


def _cleanup_clips(max_age_sec=3600):
    cdir = DATA / "clips"
    if not cdir.exists():
        return
    now = time.time()
    for p in (list(cdir.glob("*.mp4")) + list(cdir.glob("frame_*.png"))
              + list(cdir.glob("label_*.png"))):
        try:
            if now - p.stat().st_mtime > max_age_sec:
                p.unlink()
        except OSError:
            pass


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
    return send_file(str(out), mimetype="image/png", conditional=False)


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
    require(can_manage(m))
    if not m.get("video"):
        abort(400, "Erst ein Video hochladen.")
    L, W = pitch_dims(m)
    cal = m.get("calibration") or {}
    return render_template("calibration.html", m=m, def_L=cal.get("pitch", [L, W])[0],
                           def_W=cal.get("pitch", [L, W])[1], cal=cal)


@app.route("/match/<mid>/calibrate", methods=["POST"])
def match_calibrate(mid):
    """Punktpaare entgegennehmen, Homographie berechnen und speichern (AJAX)."""
    m = matches.get(mid)
    if not m:
        abort(404)
    require(can_manage(m))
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
                        "pen_dist": _num("pen_dist", 11.0)}
    save_match_meta(m)
    return jsonify(ok=True, error_m=res["error_m"], H_pitch2img=res["H_pitch2img"])


# ── Kamerabewegung ausgleichen (für schwenkende Kameras) ────────────────────
_MOTION_CACHE = {}      # path -> (mtime, dict)
_MOTION_PROGRESS = {}   # mid -> {state, done, total, info/error}


def _motion_job(m):
    """Neueste Analyse dieses Spiels mit vorhandenen Tracking-Daten finden.
    Die JSONL liegt beim Analyse-Video (<jid>_name), NICHT beim Match-Video."""
    for job in match_analyses(m["id"]):
        if _analysis_files(job)[1]:
            return job
    return None


def _motion_path(job):
    return str(Path(job["video"]).with_suffix("")) + "_motion.json"


def _motion_records(job):
    """JSONL-Zeilen (f, p) für die Spielermasken — über beide Halbzeiten."""
    _, files = _analysis_files(job)
    recs = []
    for fp in files:
        p = Path(fp)
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    r = json.loads(line)
                    recs.append({"f": int(r["f"]), "p": r.get("p") or []})
                except (ValueError, KeyError):
                    pass
    recs.sort(key=lambda r: r["f"])
    return recs


def _run_motion(m, work_width=960, step=1, progress=None):
    """Kamerabewegung schätzen und als <stem>_motion.json ablegen (CPU, keine GPU)."""
    job = _motion_job(m)
    if not job:
        raise RuntimeError("Dieses Spiel wurde noch nicht (fertig) analysiert — "
                           "erst eine Analyse laufen lassen, dann den Ausgleich.")
    recs = _motion_records(job)
    if len(recs) < 2:
        raise RuntimeError("Keine Tracking-Daten für die Bewegungsschätzung vorhanden.")
    if step > 1:
        recs = recs[::step]
    res = motion_mod.estimate(job["video"], recs, work_width=work_width, progress=progress)
    Path(_motion_path(job)).write_text(json.dumps(res), encoding="utf-8")
    _MOTION_CACHE.pop(_motion_path(job), None)
    q = sorted(v for v in res["quality"].values() if v >= 0)
    med = q[len(q) // 2] if q else 0
    m["motion"] = {"ref_f": res["ref_f"], "frames": len(res["frames"]),
                   "median_inliers": int(med),
                   "fps": res["fps"], "work_width": work_width,
                   "created": datetime.datetime.now().strftime("%Y-%m-%d %H:%M")}
    save_match_meta(m)
    return m["motion"]


def _load_motion(m):
    """Bewegungsdaten laden (mtime-gecacht)."""
    job = _motion_job(m)
    if not job:
        return None
    fp = _motion_path(job)
    p = Path(fp)
    if not p.exists():
        return None
    mt = p.stat().st_mtime
    cached = _MOTION_CACHE.get(fp)
    if cached and cached[0] == mt:
        return cached[1]
    data = json.loads(p.read_text(encoding="utf-8"))
    # Frame-Keys als int-sortierte Liste für schnelle Nächster-Nachbar-Suche
    keys = sorted(int(k) for k in data["frames"])
    data["_keys"] = keys
    _MOTION_CACHE[fp] = (mt, data)
    return data


def _nearest_frame(data, f):
    keys = data["_keys"]
    import bisect
    i = bisect.bisect_left(keys, f)
    cand = [k for k in (keys[i - 1] if i else keys[0],
                        keys[i] if i < len(keys) else keys[-1])]
    return min(cand, key=lambda k: abs(k - f))


def _motion_worker(mid):
    m = matches.get(mid)
    prog = _MOTION_PROGRESS.get(mid)
    if not m or prog is None:
        return
    prog["state"] = "running"

    def cb(i, n):
        prog["done"], prog["total"] = i, n

    try:
        info = _run_motion(m, progress=cb)
        prog.update(state="done", info=info, done=prog.get("total", 1) or 1,
                    total=prog.get("total", 1) or 1)
    except Exception as e:
        prog.update(state="error", error=str(e))


# Eigene Warteschlange für den Ausgleich: begrenzt viele gleichzeitig (CPU-Last),
# damit am Spieltag nicht 10 Ausgleiche parallel die Maschine ausbremsen.
MOTION_WORKERS = max(1, int(os.environ.get("MOTION_WORKERS", "2")))
motionq = queue.Queue()


def _motion_queue_worker():
    while True:
        mid = motionq.get()
        try:
            _motion_worker(mid)
        finally:
            motionq.task_done()


for _ in range(MOTION_WORKERS):
    threading.Thread(target=_motion_queue_worker, daemon=True).start()


def _start_motion(mid):
    """Kamera-Ausgleich einreihen (eigene CPU-Warteschlange, kein GPU-Slot).
    Läuft oder wartet er schon, wird er nicht doppelt eingereiht."""
    cur = _MOTION_PROGRESS.get(mid)
    if cur and cur.get("state") in ("queued", "running"):
        return False
    _MOTION_PROGRESS[mid] = {"state": "queued", "done": 0, "total": 0}
    motionq.put(mid)
    return True


@app.route("/match/<mid>/motion", methods=["POST"])
def match_motion(mid):
    """Kamerabewegungs-Ausgleich im Hintergrund starten (CPU). Fortschritt per
    /motion_progress abfragen."""
    m = matches.get(mid)
    if not m or not m.get("video"):
        abort(404)
    require(can_manage(m))
    _start_motion(mid)
    return jsonify(ok=True, running=True)


@app.route("/match/<mid>/motion_progress")
def match_motion_progress(mid):
    m = matches.get(mid)
    if not m:
        abort(404)
    require(can_manage(m))
    p = _MOTION_PROGRESS.get(mid)
    if not p:
        if m.get("motion"):
            return jsonify(state="done", info=m["motion"], done=1, total=1)
        return jsonify(state="idle")
    return jsonify(**p)


@app.route("/match/<mid>/motion_at")
def match_motion_at(mid):
    """M_t (Frame t -> Referenzframe) für einen Zeitpunkt/Frame — für den
    Kalibrierungs-Picker, damit das Feldmodell beim Schwenk 'mitgezogen' wird."""
    m = matches.get(mid)
    if not m or not m.get("video"):
        abort(404)
    require(can_manage(m))
    data = _load_motion(m)
    if not data:
        return jsonify(error="Noch kein Kamera-Ausgleich berechnet."), 404
    f = request.args.get("f")
    if f is not None:
        f = int(float(f))
    else:
        t = float(request.args.get("t", "0"))
        f = int(round(t * data.get("fps", 25.0)))
    k = _nearest_frame(data, f)
    return jsonify(ok=True, f=k, M=data["frames"][str(k)])


@app.route("/match/<mid>/colors")
def match_colors(mid):
    """Eigene Seite zum Bestimmen der Team-/Schiri-Farben (Pipette auf einem Frame)."""
    m = matches.get(mid)
    if not m:
        abort(404)
    require(can_manage(m))
    if not m.get("video"):
        abort(400, "Erst ein Video hochladen.")
    return render_template("colors.html", m=m)


@app.route("/match/<mid>/teamcolors", methods=["POST"])
def match_teamcolors(mid):
    """Vom Trainer gepickte Team-/Schiri-Farben speichern (Hex -> RGB)."""
    m = matches.get(mid)
    if not m:
        abort(404)
    require(can_manage(m))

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


# ── Trainer-Skizzen (Standbild + Zeichnung, wie Highlights gelistet) ─────────
SKETCH_DIR = DATA / "sketches"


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
    p = DATA / f"{mid}_match.json"
    if p.exists():
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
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
    for jj in jobs.values():
        if jj.get("video"):
            used.add(str(Path(jj["video"]).resolve()))
    out = []
    for p in sorted(DATA.iterdir()):
        if (p.is_file() and p.suffix.lower() in _VIDEO_EXT
                and str(p.resolve()) not in used):
            out.append(p.name)
    return out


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
    save_match_meta(m)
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
    save_match_meta(m)
    audit("video_upload", m["id"], name)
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
    require(can_manage(m))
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
    can_rc = is_admin() or cur() == job.get("owner") or cur() == job.get("started_by")
    audit("analyse_view", jid, f"{mm.get('home', '?')} vs {mm.get('away', '?')}" if mm else "", once_per=3600)
    assign_groups = assignable_groups(mm) if (mm and can_manage(mm)) else []
    assignable = [u for grp in assign_groups for u in grp["players"]]
    return render_template("job.html", job=job, match=mm,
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
    if not Path(job["video"]).exists():
        abort(404)
    audit("video_view", job.get("match_id") or jid, "Analyse-Video", once_per=3600)
    return send_file(job["video"], conditional=True)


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
    require(is_admin() or cur() == job.get("owner") or cur() == job.get("started_by"))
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

def _players_file(job):
    return str(Path(job["video"]).with_suffix("")) + "_players.json"


def _save_players(job):
    try:
        Path(_players_file(job)).write_text(json.dumps(job.get("players") or {}, indent=2), encoding="utf-8")
    except OSError:
        pass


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
    try:
        Path(str(Path(job["video"]).with_suffix("")) + "_rejected.json").write_text(json.dumps(rj), encoding="utf-8")
    except OSError:
        pass
    return jsonify(ok=True)


# ── Job-Steuerung (Betrieb) ───────────────────────────────────────────────────
def _can_control(job):
    return is_admin() or cur() == job.get("owner") or cur() == job.get("started_by") \
        or (is_manager() and same_verein(matches.get(job.get("match_id")) or {}))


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
    require(_can_control(job))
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
    for p in list(DATA.glob(m["id"] + "_*")):
        if p.suffix.lower() in _VIDEO_EXT:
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


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)), threaded=True)
