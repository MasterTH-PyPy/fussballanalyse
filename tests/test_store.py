#!/usr/bin/env python3
"""Import der alten JSON-Dateien nach SQLite + Grundfunktionen des Stores."""
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "web"))
import store  # noqa: E402

d = Path(tempfile.mkdtemp(prefix="fa_store_"))
(d / "users.json").write_text(json.dumps({"admin": {"hash": "x", "roles": ["admin"], "verein": "v1"},
                                          "alt": "hashonly"}))
(d / "groups.json").write_text(json.dumps({"g1": {"verein": "v1", "name": "D1", "players": ["p1"], "trainers": []}}))
(d / "vereine.json").write_text(json.dumps({"v1": {"name": "SKV"}}))
(d / "settings.json").write_text(json.dumps({"base_domain": "x.de"}))
(d / "presets.json").write_text(json.dumps({"normal": {"imgsz": 1600}}))
(d / "m1_match.json").write_text(json.dumps({"id": "m1", "home": "A", "away": "B", "verein": "v1"}))
(d / "j1_video_job.json").write_text(json.dumps({"match_id": "m1", "status": "done", "filename": "video.mp4"}))
(d / "j1_video_players.json").write_text(json.dumps({"5": {"user": "p1"}}))
(d / "audit.jsonl").write_text(json.dumps({"ts": time.time(), "user": "admin", "action": "login"}) + "\n")

store.init(d)
done = store.import_json_once(d)
assert done["users"] == 2 and done["matches"] == 1 and done["jobs"] == 1 and done["audit"] == 1, done
u = store.all_rows("users")
assert u["alt"] == {"hash": "hashonly", "role": "admin"}, "Alt-Format (nur Hash) konvertiert"
assert store.get_row("jobs", "j1")["players"] == {"5": {"user": "p1"}}, "Spieler-Zuordnung importiert"
assert store.kv_get("settings")["base_domain"] == "x.de" and store.kv_get("presets")["normal"]["imgsz"] == 1600
assert (d / "users.json.imported").exists() and not (d / "users.json").exists(), "Datei umbenannt"
assert store.import_json_once(d) == {}, "zweiter Import tut nichts"
# Grundfunktionen
with store.edit("users") as users:
    users["neu"] = {"hash": "h"}
    users.pop("alt")
assert set(store.all_rows("users")) == {"admin", "neu"}
store.put_row("matches", "m2", {"home": "C"})
store.delete_row("matches", "m1")
assert set(store.all_rows("matches")) == {"m2"}
store.audit_add({"user": "neu", "action": "video_view", "target": "m2"})
assert len(store.audit_query(user="neu")) == 1
store.audit_anonymize("neu")
assert store.audit_query(user="neu") == [] and store.audit_query(user="[gelöscht]")
assert store.audit_prune(time.time() + 1) == 2 and store.audit_query() == []
# Transaktion rollt zurück
try:
    with store.transaction() as c:
        c.execute("INSERT INTO kv(name, data) VALUES('t', '1')")
        raise RuntimeError("abbruch")
except RuntimeError:
    pass
assert store.kv_get("t") is None, "Rollback"
bd = d / "bk"
bd.mkdir()
assert store.backup_to(bd).exists()
shutil.rmtree(d)

# App-Start mit Altdateien meta.json / group_shares.json: beide wandern nach *.imported, Schema in kv
import os, subprocess
d2 = Path(tempfile.mkdtemp(prefix="fa_meta_"))
(d2 / "meta.json").write_text(json.dumps({"schema": 3}))
(d2 / "group_shares.json").write_text("{}")
(d2 / "users.json").write_text(json.dumps({"admin": {"hash": "x", "role": "admin"}}))
(d2 / "groups.json").write_text(json.dumps({"g1": {"verein": "v1", "name": "D1", "players": [], "trainers": []}}))
env = dict(os.environ, DATA_DIR=str(d2))
r = subprocess.run([sys.executable, "-c", "import app, store, persist; print(store.kv_get('schema') == persist.SCHEMA_VERSION)"],
                   cwd=str(Path(__file__).resolve().parent.parent / "web"), env=env, text=True, capture_output=True, timeout=120)
assert r.returncode == 0, r.stderr[-800:]
assert r.stdout.strip().endswith("True"), r.stdout     # meta.json (v3) übernommen und auf aktuellen Stand migriert
assert (d2 / "meta.json.imported").exists() and (d2 / "group_shares.json.imported").exists() \
    and not (d2 / "meta.json").exists() and not (d2 / "group_shares.json").exists(), sorted(p.name for p in d2.iterdir())
shutil.rmtree(d2)
print("Store: alle Prüfungen bestanden.")
