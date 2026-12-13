"""
store.py — Persistenz in SQLite statt verstreuter JSON-Dateien.

Warum: Die JSON-Dateien wurden bei jeder Änderung komplett neu geschrieben, ohne
Sperre. Zwei Anfragen gleichzeitig (gunicorn-Threads) konnten sich gegenseitig
überschreiben — der Letzte gewinnt, ohne Fehler. SQLite im WAL-Modus macht jede
Änderung zu einer Transaktion; zusätzlich serialisiert ein Prozess-Lock die
Lese-Ändern-Schreib-Zyklen der App (ein Worker-Prozess, mehrere Threads).

Modell: je Tabelle Zeilen (id, data JSON). Die App arbeitet weiter mit Dicts,
nur die Ablage wechselt. Ergebnisdateien der CLI-Werkzeuge (JSONL, Highlights,
Heatmaps) bleiben Dateien — sie sind groß und werden von Subprozessen geschrieben.

Tabellen: users, groups, vereine, matches, jobs, kv (settings/presets/meta), audit.
Beim ersten Start werden vorhandene JSON-Dateien einmalig importiert; die Dateien
bleiben als Sicherung liegen (umbenannt nach *.json.imported).
"""

import contextlib
import json
import sqlite3
import threading
import time
from pathlib import Path

_LOCK = threading.RLock()
LOCK = _LOCK          # für die App: ändernde Anfragen laufen komplett unter diesem Lock
_conn = None
_path = None

TABLES = ("users", "groups", "vereine", "matches", "jobs", "shares")


def init(data_dir):
    """Datenbank öffnen/anlegen. Einmal beim Start."""
    global _conn, _path
    _path = Path(data_dir) / "app.db"
    _conn = sqlite3.connect(str(_path), check_same_thread=False, isolation_level=None, timeout=30)
    _conn.execute("PRAGMA journal_mode=WAL")
    _conn.execute("PRAGMA synchronous=NORMAL")
    _conn.execute("PRAGMA busy_timeout=30000")
    for t in TABLES:
        _conn.execute(f"CREATE TABLE IF NOT EXISTS {t} (id TEXT PRIMARY KEY, data TEXT NOT NULL)")
    _conn.execute("CREATE TABLE IF NOT EXISTS kv (name TEXT PRIMARY KEY, data TEXT NOT NULL)")
    _conn.execute("""CREATE TABLE IF NOT EXISTS audit (
        id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, user TEXT, ip TEXT,
        action TEXT NOT NULL, target TEXT, detail TEXT)""")
    _conn.execute("CREATE INDEX IF NOT EXISTS audit_ts ON audit(ts)")
    _conn.execute("CREATE INDEX IF NOT EXISTS audit_user ON audit(user)")
    return _path


def path():
    return _path


@contextlib.contextmanager
def transaction():
    """Prozess-Lock + SQL-Transaktion. Verschachtelbar (RLock); nur die äußerste
    Ebene öffnet/commitet."""
    with _LOCK:
        outer = not _conn.in_transaction
        if outer:
            _conn.execute("BEGIN IMMEDIATE")
        try:
            yield _conn
            if outer:
                _conn.execute("COMMIT")
        except Exception:
            if outer:
                _conn.execute("ROLLBACK")
            raise


# ── Tabellen mit (id, data) ──────────────────────────────────────────────────
def all_rows(table):
    with _LOCK:
        cur = _conn.execute(f"SELECT id, data FROM {table}")
        return {r[0]: json.loads(r[1]) for r in cur.fetchall()}


def get_row(table, rid):
    with _LOCK:
        r = _conn.execute(f"SELECT data FROM {table} WHERE id=?", (rid,)).fetchone()
        return json.loads(r[0]) if r else None


def put_row(table, rid, data):
    with transaction() as c:
        c.execute(f"INSERT INTO {table}(id, data) VALUES(?, ?) ON CONFLICT(id) DO UPDATE SET data=excluded.data",
                  (rid, json.dumps(data, ensure_ascii=False)))


def delete_row(table, rid):
    with transaction() as c:
        c.execute(f"DELETE FROM {table} WHERE id=?", (rid,))


def replace_all(table, rows):
    """Tabelle auf genau diese Zeilen bringen (Upsert + Löschen fehlender) — eine Transaktion."""
    with transaction() as c:
        have = {r[0] for r in c.execute(f"SELECT id FROM {table}").fetchall()}
        for rid in have - set(rows):
            c.execute(f"DELETE FROM {table} WHERE id=?", (rid,))
        for rid, data in rows.items():
            c.execute(f"INSERT INTO {table}(id, data) VALUES(?, ?) ON CONFLICT(id) DO UPDATE SET data=excluded.data",
                      (rid, json.dumps(data, ensure_ascii=False)))


def count(table):
    with _LOCK:
        return _conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


@contextlib.contextmanager
def edit(table):
    """Lese-Ändern-Schreib-Zyklus unter Lock: `with store.edit("users") as users: ...`
    Änderungen am Dict werden beim Verlassen als eine Transaktion gespeichert."""
    with _LOCK:
        rows = all_rows(table)
        yield rows
        replace_all(table, rows)


# ── Schlüssel/Wert (settings, presets, meta) ──────────────────────────────────
def kv_get(name, default=None):
    with _LOCK:
        r = _conn.execute("SELECT data FROM kv WHERE name=?", (name,)).fetchone()
        return json.loads(r[0]) if r else default


def kv_set(name, data):
    with transaction() as c:
        c.execute("INSERT INTO kv(name, data) VALUES(?, ?) ON CONFLICT(name) DO UPDATE SET data=excluded.data",
                  (name, json.dumps(data, ensure_ascii=False)))


# ── Zugriffsprotokoll ────────────────────────────────────────────────────────
def audit_add(rec):
    with transaction() as c:
        c.execute("INSERT INTO audit(ts, user, ip, action, target, detail) VALUES(?,?,?,?,?,?)",
                  (rec.get("ts", time.time()), rec.get("user", ""), rec.get("ip", ""),
                   rec.get("action", ""), rec.get("target", ""), rec.get("detail", "")))


def audit_query(limit=500, user="", action="", target=""):
    sql, args = "SELECT ts, user, ip, action, target, detail FROM audit WHERE 1=1", []
    if user:
        sql += " AND user=?"
        args.append(user)
    if action:
        sql += " AND action LIKE ?"
        args.append(action + "%")
    if target:
        sql += " AND target=?"
        args.append(target)
    sql += " ORDER BY id DESC LIMIT ?"
    args.append(int(limit))
    with _LOCK:
        return [{"ts": r[0], "user": r[1], "ip": r[2], "action": r[3], "target": r[4], "detail": r[5]}
                for r in _conn.execute(sql, args).fetchall()]


def audit_prune(cut_ts):
    with transaction() as c:
        return c.execute("DELETE FROM audit WHERE ts < ?", (cut_ts,)).rowcount


def audit_rename(old, new):
    with transaction() as c:
        c.execute("UPDATE audit SET user=? WHERE user=?", (new, old))
        c.execute("UPDATE audit SET target=? WHERE target=?", (new, old))


def audit_anonymize(user, placeholder="[gelöscht]"):
    with transaction() as c:
        c.execute("UPDATE audit SET user=? WHERE user=?", (placeholder, user))
        c.execute("UPDATE audit SET target=? WHERE target=?", (placeholder, user))


# ── Einmaliger Import der alten JSON-Dateien ──────────────────────────────────
def import_json_once(data_dir):
    """Beim ersten Start mit SQLite: users/groups/vereine/settings/presets, alle
    *_match.json, *_job.json (+ _players/_rejected) und audit.jsonl übernehmen.
    Nur Tabellen, die noch leer sind. Importierte Dateien werden umbenannt."""
    data_dir = Path(data_dir)
    if kv_get("json_imported"):
        return {}
    done = {}

    def _read(p):
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _retire(p):
        try:
            p.rename(p.with_name(p.name + ".imported"))
        except OSError:
            pass

    with transaction():
        for table, fn in (("users", "users.json"), ("groups", "groups.json"), ("vereine", "vereine.json")):
            p = data_dir / fn
            if p.exists() and count(table) == 0:
                d = _read(p)
                if isinstance(d, dict):
                    if table == "users":
                        d = {k: ({"hash": v, "role": "admin"} if isinstance(v, str) else v) for k, v in d.items()}
                    replace_all(table, d)
                    done[table] = len(d)
                _retire(p)
        for name, fn in (("settings", "settings.json"), ("presets", "presets.json")):
            p = data_dir / fn
            if p.exists() and kv_get(name) is None:
                d = _read(p)
                if isinstance(d, dict):
                    kv_set(name, d)
                    done[name] = 1
                _retire(p)
        if count("matches") == 0:
            n = 0
            for p in sorted(data_dir.glob("*_match.json")):
                d = _read(p)
                if isinstance(d, dict):
                    mid = d.get("id") or p.name.split("_", 1)[0]
                    d["id"] = mid
                    put_row("matches", mid, d)
                    n += 1
                _retire(p)
            done["matches"] = n
        if count("jobs") == 0:
            n = 0
            for p in sorted(data_dir.glob("*_job.json")):
                d = _read(p)
                if isinstance(d, dict):
                    stem = p.name[:-len("_job.json")]
                    jid = stem.split("_", 1)[0]
                    d["id"], d["stem"] = jid, stem
                    pl = _read(data_dir / (stem + "_players.json"))
                    rj = _read(data_dir / (stem + "_rejected.json"))
                    d["players"], d["rejected"] = (pl if isinstance(pl, dict) else {}), (rj if isinstance(rj, dict) else {})
                    put_row("jobs", jid, d)
                    n += 1
                    for q in (data_dir / (stem + "_players.json"), data_dir / (stem + "_rejected.json")):
                        if q.exists():
                            _retire(q)
                _retire(p)
            done["jobs"] = n
        p = data_dir / "audit.jsonl"
        if p.exists():
            n = 0
            for line in p.read_text(encoding="utf-8").splitlines():
                try:
                    audit_add(json.loads(line))
                    n += 1
                except Exception:
                    pass
            done["audit"] = n
            _retire(p)
        kv_set("json_imported", {"ts": time.time(), "counts": done})
    return done


def backup_to(dest_dir):
    """Konsistente Kopie der Datenbank (SQLite Online-Backup)."""
    dest = Path(dest_dir) / "app.db"
    with _LOCK:
        bck = sqlite3.connect(str(dest))
        try:
            _conn.backup(bck)
        finally:
            bck.close()
    return dest
