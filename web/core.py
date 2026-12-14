"""Grundgerüst: Flask-App, Konfiguration, Qualitätsstufen, Einstellungen, GPU-Slots, Job-Queue, In-Memory-Zustand (jobs/matches)."""
import datetime
import os
import queue
import re
import sys
import threading
import uuid

from flask import Flask, Response, send_file
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))          # für events/actions-Import (liegen im Projektroot)
import store                            # noqa: E402  (SQLite-Persistenz)


DATA = Path(os.environ.get("DATA_DIR", ROOT / "data"))
DATA.mkdir(parents=True, exist_ok=True)

# Keine Core-Dumps: abstürzende Subprozesse (Tracker, ffmpeg) schrieben sonst je ~4 GB
# nach data/. Das Limit vererbt sich an alle Kindprozesse.
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
except Exception:
    pass


def remove_core_dumps():
    """Liegengebliebene core.<pid>-Dateien in data/ löschen; liefert (Anzahl, Bytes)."""
    n = b = 0
    for p in DATA.glob("core.*"):
        if p.is_file() and p.name[5:].isdigit():
            b += p.stat().st_size
            p.unlink(missing_ok=True)
            n += 1
    if n:
        print(f"[housekeeping] {n} Core-Dump(s) gelöscht ({b / 1e9:.1f} GB) — Prozessabstürze, siehe Job-Logs")
    return n, b
store.init(DATA)
_imported = store.import_json_once(DATA)
if any(_imported.values()):
    print(f"[Store] JSON-Dateien nach SQLite übernommen: {_imported}")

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

ROLES = ("admin", "manager", "analyst", "trainer", "spieler")
ROLE_HINTS = {"admin": "alles, alle Vereine", "manager": "Nutzer des eigenen Vereins verwalten; darf alles im Verein",
              "analyst": "Analysen starten/neu starten, Feld kalibrieren, Teamfarben, Neuberechnung — für freigegebene Spiele",
              "trainer": "Spiele anlegen, Video hochladen, Szenen markieren, Freigaben, Mannschaft verwalten — Analysen startet der Analyst",
              "spieler": "nur freigegebene Spiele ansehen"}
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
    saved = store.kv_get("presets") or {}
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
    store.kv_set("presets", pr)




DEFAULT_SETTINGS = {
    "base_domain": "",
    "default_vid": "",              # Branding für Startseite/Login auf der Hauptdomain (leer = einziger Verein oder neutral)
    "retention_video_days": 0,      # 0 = Videos nie automatisch löschen
    "retention_clip_hours": 1,
    "audit_retention_days": 180,
    "smtp": {"host": "", "port": 587, "user": "", "password": "", "from": "", "tls": True},
    "privacy_text": "",
    "streams": "auto",              # parallele GPU-Streams je Analyse: auto | 1..TOTAL_SLOTS (nur Admin)
    "watchdog_min": 20,
    "motion_overlay": "alle",       # Standard-Einblendungsmaske für den Kamera-Ausgleich (je Spiel änderbar)
    "selftest_on_start": True,
    "preview_enabled": True,        # Wiedergabe-Fassung (1080p H.264) je Spielvideo erzeugen
    "preview_height": 1080,
    "preview_mbit": 6,
    "preview_encoder": "auto",      # auto (VAAPI, sonst CPU) | vaapi | cpu
    "preview_workers": "auto",      # parallele Umwandlungen: auto = eine je GPU (Render-Node) | Zahl
    "retention_keep_preview": True, # Aufbewahrungsfrist löscht nur das Original, Wiedergabe-Fassung bleibt      # GPU-Selbsttest mit Referenzclip nach jedem Start (wenn Referenz gesetzt)             # Tracker ohne Lebenszeichen so lange -> abschießen, 1x neu starten (0 = aus)
    "post": {"gap_sec": 2.5, "max_speed": 0.06, "color_max": 30.0,
             "ball_speed": 1.0, "ball_gap": 1.2},
}


def load_settings():
    s = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULT_SETTINGS.items()}
    try:
        saved = store.kv_get("settings") or {}
        for k, v in saved.items():
            if isinstance(v, dict) and isinstance(s.get(k), dict):
                s[k].update(v)
            else:
                s[k] = v
    except Exception:
        pass
    return s


def save_settings(s):
    store.kv_set("settings", s)


def base_domains():
    """Basis-Domains fürs Subdomain-Matching (z. B. fussballanalyse.de, spielanalyse.app) —
    mehrere durch Komma/Leerzeichen getrennt, die erste ist die Hauptdomain."""
    raw = (load_settings().get("base_domain") or os.environ.get("BASE_DOMAIN", "")).lower()
    return [d.strip().strip(".") for d in re.split(r"[,\s]+", raw) if d.strip().strip(".")]


def base_domain():
    """Hauptdomain (erste Basis-Domain) — für Links in Mails u. ä."""
    bds = base_domains()
    return bds[0] if bds else ""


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


# ── Trainer-Skizzen (Standbild + Zeichnung, wie Highlights gelistet) ─────────
SKETCH_DIR = DATA / "sketches"


# ── Videos ausliefern ─────────────────────────────────────────────────────────
# Große Videos sollten nicht durch gunicorn-Threads laufen: pausiert ein Browser die
# Wiedergabe, hängt der Thread in sendall(), bis der TCP-Timeout greift (Minuten) — mit 8
# Threads steht der Server dann. Mit MEDIA_ACCEL (z. B. "/_media/") antwortet die App nur
# mit X-Accel-Redirect, und nginx (Proxy Manager) liefert die Datei selbst per sendfile
# (Range-Requests, Pausen, Abbrüche — alles bei nginx). Ohne MEDIA_ACCEL: Flask send_file.
MEDIA_ACCEL = os.environ.get("MEDIA_ACCEL", "").strip()
_MIME = {".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/quicktime", ".mkv": "video/x-matroska",
         ".avi": "video/x-msvideo"}


def send_video(path):
    p = Path(path)
    if not p.exists():
        from flask import abort
        abort(404)
    if MEDIA_ACCEL:
        try:
            rel = p.resolve().relative_to(DATA.resolve())
        except ValueError:
            rel = None
        if rel is not None:
            from urllib.parse import quote
            resp = Response("", mimetype=_MIME.get(p.suffix.lower(), "application/octet-stream"))
            resp.headers["X-Accel-Redirect"] = MEDIA_ACCEL.rstrip("/") + "/" + quote(str(rel))
            resp.headers["X-Accel-Buffering"] = "no"
            return resp
    return send_file(str(p), conditional=True)
