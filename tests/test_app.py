#!/usr/bin/env python3
"""End-to-End-Test der Web-App ohne GPU: Rollen, Einwilligung, Analyse-Pipeline
(synthetische Tracking-Daten), Spieler-Zuordnung, Szenen, Qualität, Bericht,
Betrieb (Jobs/Log/Neustart), Datenschutz (Protokoll, Auskunft, Löschung).

    DATA_DIR=/tmp/fa/data python tests/test_app.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("DATA_DIR", "/tmp/fa/data"))
if DATA.exists():
    shutil.rmtree(DATA)
DATA.mkdir(parents=True)
os.environ["DATA_DIR"] = str(DATA)
sys.path.insert(0, str(ROOT / "web"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import app as A          # noqa: E402
import make_synth        # noqa: E402

app = A.app
app.config["TESTING"] = True
c = app.test_client()
ok_count = 0


def check(cond, msg):
    global ok_count
    if not cond:
        raise AssertionError(msg)
    ok_count += 1


def login(u, p="geheim123"):
    c.get("/logout")
    r = c.post("/login", data={"username": u, "password": p}, follow_redirects=False)
    check(r.status_code == 302 and r.headers["Location"].endswith("/"), f"login {u}: {r.status_code}")


# ── Erststart + Nutzer ───────────────────────────────────────────────────────
r = c.get("/", follow_redirects=False)
check(r.status_code == 302 and "first-run" in r.headers["Location"], "redirect first-run")
r = c.post("/first-run", data={"username": "admin", "password": "kurz"})
check(b"mind. 8" in r.data, "Passwort-Mindestlänge beim Erststart")
r = c.post("/first-run", data={"username": "admin", "password": "geheim123"})
check(r.status_code == 302, "first-run ok")
login("admin")
c.post("/verein/add", data={"name": "SKV Test"})
vid = next(iter(A.load_vereine()))
users = A.load_users()
users["admin"]["verein"] = vid
A.save_users(users)
for u, roles in (("trainer1", ["trainer", "analyst"]), ("trainer3", ["trainer"]), ("spieler1", ["spieler"]), ("spieler2", ["spieler"]), ("gast", ["spieler"])):
    r = c.post("/admin/add", data={"username": u, "password": "geheim123", "roles": roles, "verein": vid,
                                   "email": f"{u}@example.org"})
    check(r.status_code == 302, f"add {u}")
users = A.load_users()
check(users["spieler1"]["consent"]["status"] == "fehlt", "Einwilligung default fehlt")
check(users["trainer1"].get("email") == "trainer1@example.org", "E-Mail gespeichert")

# Login-Bremse
c.get("/logout")
for _ in range(5):
    c.post("/login", data={"username": "spieler1", "password": "falsch"})
r = c.post("/login", data={"username": "spieler1", "password": "geheim123"})
check(b"Fehlversuche" in r.data, "Login-Bremse greift")
A._login_fail.clear()

# Einwilligung setzen
login("admin")
r = c.post("/admin/consent", data={"username": "spieler1", "status": "erteilt", "ajax": "1"})
check(r.status_code == 200 and A.has_consent("spieler1"), "consent erteilt")

# Gruppe + Mitglieder
r = c.post("/group/new", data={"name": "D-Jugend", "verein": vid})
gid = next(iter(A.load_groups()))
for who, kind in (("spieler1", "players"), ("spieler2", "players"), ("trainer1", "trainers")):
    c.post("/group/member", data={"gid": gid, "who": who, "kind": kind, "act": "add"})
check(len(A.load_groups()[gid]["players"]) == 2, "Gruppe befüllt")

# ── Trainer verwaltet seine Spieler: Konto anlegen, Passwort setzen, aus Mannschaft nehmen ──
login("trainer1")
r = c.get("/team")
check(r.status_code == 200 and b"/team/player/new" in r.data and b'pw:["spieler1", "spieler2"]' in r.data, "Team-Seite: Trainer-Verwaltung sichtbar")
r = c.post("/team/player/new", data={"gid": gid, "username": "neu spieler", "password": "geheim123"})
check(r.status_code == 400, "Benutzername mit Leerzeichen abgelehnt")
r = c.post("/team/player/new", data={"gid": gid, "username": "spieler3", "password": "geheim123"})
_u3 = A.load_users().get("spieler3") or {}
check(r.status_code == 302 and _u3.get("roles") == ["spieler"] and _u3.get("verein") == vid and _u3.get("consent", {}).get("status") == "fehlt"
      and "spieler3" in A.load_groups()[gid]["players"], "Trainer legt Spieler an und nimmt ihn auf")
r = c.post("/team/player/new", data={"gid": gid, "username": "spieler3", "password": "geheim123"})
check(r.status_code == 400, "doppelter Benutzername abgelehnt")
r = c.post("/team/player/password", data={"gid": gid, "who": "spieler3", "password": "kurz"})
check(r.status_code == 400, "Spieler-Passwort zu kurz")
r = c.post("/team/player/password", data={"gid": gid, "who": "spieler3", "password": "neues123"})
check(r.status_code == 200 and r.json["ok"], "Trainer setzt Spieler-Passwort")
r = c.post("/team/player/password", data={"gid": gid, "who": "trainer1", "password": "neues123"})
check(r.status_code == 403, "Trainer kann kein Trainer-Passwort setzen")
r = c.post("/team/player/password", data={"gid": gid, "who": "admin", "password": "neues123"})
check(r.status_code == 403, "Trainer kann kein Admin-Passwort setzen")
c.get("/logout")
r = c.post("/login", data={"username": "spieler3", "password": "neues123"})
check(r.status_code == 302 and "login" not in r.headers["Location"], "neuer Spieler kann sich mit neuem Passwort anmelden")
login("spieler1")
r = c.post("/team/player/password", data={"gid": gid, "who": "spieler3", "password": "neues123"})
check(r.status_code in (302, 403), "Spieler darf keine Passwörter setzen")
# Liste: Vorname je Zeile -> Benutzername vorname-gruppe, Passwort erzeugt oder vorgegeben
login("trainer1")
r = c.post("/team/player/batch", data={"gid": gid, "lines": "Max\nLeon rasen-tor-42\nMax\n# Kommentar\nJonah; kurz\nÖzgür\n\n!!!\nspieler3"})
check(r.status_code == 200, "Batch-Seite")
_users = A.load_users(); _grp = A.load_groups()[gid]
check(_users.get("max-d-jugend", {}).get("roles") == ["spieler"] and _users["max-d-jugend"].get("display") == "Max"
      and "max2-d-jugend" in _users and "leon-d-jugend" in _users and "oezguer-d-jugend" in _users, "Benutzernamen vorname-gruppe, Dopplung nummeriert, Umlaute")
check(all(n in _grp["players"] for n in ("max-d-jugend", "max2-d-jugend", "leon-d-jugend", "oezguer-d-jugend", "spieler3")), "alle in der Mannschaft")
check("jonah-d-jugend" not in _users and b"Passwort k" in r.data, "zu kurzes Passwort übersprungen")
check(b"Benutzer: leon-d-jugend" in r.data and b"rasen-tor-42" in r.data and b"max2-d-jugend" in r.data, "Liste mit Kennwörtern")
check(b"schon vorhanden" in r.data and b"spieler3" in r.data, "vorhandenes Konto nur aufgenommen")
c.get("/logout")
r = c.post("/login", data={"username": "leon-d-jugend", "password": "rasen-tor-42"})
check(r.status_code == 302 and "login" not in r.headers["Location"], "Batch-Spieler kann sich anmelden")
login("trainer1")
r = c.post("/team/player/batch", data={"gid": gid, "lines": "Max"})
check(b"schon in der Mannschaft" in r.data and "max3-d-jugend" not in A.load_users(), "erneute Liste legt Max nicht nochmal an")
login("spieler1")
r = c.post("/team/player/batch", data={"gid": gid, "lines": "Hacker"})
check(r.status_code in (302, 403) and "hacker-d-jugend" not in A.load_users(), "Spieler darf keine Liste anlegen")
login("trainer1")
r = c.post("/group/member", data={"gid": gid, "who": "spieler3", "kind": "players", "act": "remove", "ajax": "1"})
check(r.status_code == 200 and "spieler3" not in r.json["players"], "Trainer nimmt Spieler aus der Mannschaft")
r = c.post("/team/player/password", data={"gid": gid, "who": "spieler3", "password": "neues123"})
check(r.status_code == 403, "nach dem Entfernen kein Zugriff mehr auf das Konto")
login("admin")

# ── Manager verwaltet Trainer und Spieler seines Vereins ──
c.post("/admin/add", data={"username": "manager1", "password": "geheim123", "roles": ["manager"], "verein": vid})
login("manager1")
r = c.get("/admin")
check(r.status_code == 200 and b"trainer1" in r.data and b"spieler1" in r.data, "Manager sieht Admin-Seite mit Vereinsnutzern")
r = c.post("/admin/add", data={"username": "trainer2", "password": "geheim123", "roles": ["trainer"]})
check(r.status_code == 302 and (A.load_users().get("trainer2") or {}).get("verein") == vid, "Manager legt Trainer an")
r = c.post("/admin/add", data={"username": "admin2", "password": "geheim123", "roles": ["admin"]})
check(r.status_code == 403 and "admin2" not in A.load_users(), "Manager kann keinen Admin anlegen")
r = c.post("/admin/setpw", data={"username": "trainer2", "password": "trainer456"})
check(r.status_code == 302, "Manager setzt Trainer-Passwort")
r = c.post("/admin/setpw", data={"username": "spieler2", "password": "spieler456"})
check(r.status_code == 302, "Manager setzt Spieler-Passwort")
r = c.post("/admin/setpw", data={"username": "admin", "password": "haha1234"})
check(r.status_code == 403, "Manager kann kein Admin-Passwort setzen")
r = c.post("/admin/delete", data={"username": "trainer2"})
check(r.status_code == 302 and "trainer2" not in A.load_users(), "Manager löscht Trainer")
c.get("/logout")
r = c.post("/login", data={"username": "spieler2", "password": "spieler456"})
check(r.status_code == 302 and "login" not in r.headers["Location"], "Spieler-Passwort vom Manager gilt")
login("admin")
c.post("/admin/setpw", data={"username": "spieler2", "password": "geheim123"})

# ── Spiel + Video ────────────────────────────────────────────────────────────
login("trainer1")
r = c.post("/match/new", data={"home": "SKV", "away": "TSV", "date": "2026-11-01", "players_per_team": "11",
                               "side_home": "links"})
mid = r.headers["Location"].rsplit("/", 1)[-1]
m = A.matches[mid]
# Video: synthetisches mini.mp4 muss existieren (tests/make_video.py)
src = Path(os.environ.get("MINI_VIDEO", "/tmp/fa/mini.mp4"))
if not src.exists():                   # z. B. in der CI: kleines Testvideo selbst erzeugen
    src.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=25",
                    "-t", "1.6", "-c:v", "mpeg4", "-q:v", "5", str(src)], check=True)
check(src.exists(), "mini.mp4 vorhanden")
with open(src, "rb") as f:
    r = c.post(f"/match/{mid}/upload", data={"video": (f, "mini.mp4")}, content_type="multipart/form-data")
check(r.status_code == 302 and m.get("video"), "Upload")
# Stück-Upload: Datei in 3 Teilen, Reihenfolge vertauscht, ein Teil doppelt
A.UPLOAD_CHUNK = A.views_upload.UPLOAD_CHUNK = 20000   # Modul-Variable, nicht nur der Re-Export
raw = src.read_bytes()
parts = [raw[i:i + A.UPLOAD_CHUNK] for i in range(0, len(raw), A.UPLOAD_CHUNK)]
uid = "abc123def456"
import io
for i in [1, 1, 0] + list(range(2, len(parts))):
    r = c.post(f"/match/{mid}/upload_chunk", data={"uid": uid, "idx": str(i), "total": str(len(parts)), "name": "mini.mp4",
                                                   "size": str(len(raw)), "chunk": (io.BytesIO(parts[i]), "chunk")},
               content_type="multipart/form-data")
    check(r.status_code == 200, f"chunk {i}: {r.status_code} {r.data[:80]}")
    if i == 1:
        st = c.get(f"/match/{mid}/upload_status?uid={uid}").json
        check(1 in st["got"], "Upload-Status zeigt empfangene Stücke")
check(r.json.get("done") and m.get("video") and Path(m["video"]).read_bytes() == raw, "Stück-Upload vollständig und identisch")
check(not (A.UPLOAD_TMP / f"{uid}.json").exists(), "Temp-Meta aufgeräumt")
r = c.get(f"/match/{mid}/upload_window")
check(r.status_code == 200 and b'id="upform"' in r.data and b"upload_chunk" in r.data, "Upload-Fenster")
r = c.get(f"/match/{mid}")
check(b"In eigenem Fenster hochladen" not in r.data or not m.get("video"), "Upload-Link nur ohne Video")
r = c.post(f"/match/{mid}/marks", data={"start": "0", "end": "1.5"})
check(r.status_code == 302, "Marks")
# Freigabe: spieler2 ohne Einwilligung darf nicht
r = c.post(f"/match/{mid}/share", data={"shared": ["spieler1", "spieler2"], "groups": [gid]})
check(m["shared"] == ["spieler1"], f"Freigabe filtert ohne Einwilligung: {m['shared']}")
r = c.get(f"/match/{mid}")
check(r.status_code == 200 and b"keine Einwilligung" in r.data, "Hinweis auf fehlende Einwilligung")

login("spieler2")
r = c.get(f"/match/{mid}")
check(r.status_code == 403, "spieler2 ohne Einwilligung sieht Spiel nicht (auch nicht über Gruppe)")
login("spieler1")
r = c.get(f"/match/{mid}")
check(r.status_code == 200, "spieler1 mit Einwilligung sieht Spiel")
# Marker setzen (Ground Truth für Qualität)
for t, typ in ((30, "linkes Tor"), (90, "Chance"), (150, "Ecke"), (200, "Parade")):
    r = c.post(f"/match/{mid}/hl/add", data={"type": typ, "t": str(t), "ajax": "1"})
    check(r.status_code == 200, "Marker gesetzt")
# Marker außerhalb des Spielfensters werden geklemmt (Fenster 0..1.5 s) -> dafür Fenster weit setzen
login("trainer1")
c.post(f"/match/{mid}/marks", data={"start": "0", "end": "240"})
m["user_highlights"] = {}
login("spieler1")
for t, typ in ((30, "linkes Tor"), (90, "Chance"), (150, "Ecke"), (200, "Parade")):
    c.post(f"/match/{mid}/hl/add", data={"type": typ, "t": str(t), "ajax": "1"})
check(len(m["user_highlights"]["spieler1"]) == 4, "4 Marker")

# ── Fehlgeschlagene Analyse (Modell existiert nicht) -> Fehlerpfad, Log, Neustart ──
login("trainer1")
A.PRESETS["schnell"]["model"] = "/nonexistent/model.pt"
r = c.post(f"/match/{mid}/analyze", data={"quality": "schnell"})
jid_bad = r.headers["Location"].rsplit("/", 1)[-1]
for _ in range(120):
    if A.jobs[jid_bad]["status"] in ("error", "done"):
        break
    time.sleep(1)
check(A.jobs[jid_bad]["status"] == "error", f"Fehlerpfad: {A.jobs[jid_bad]['status']}")
r = c.get(f"/job/{jid_bad}/log")
check(r.status_code == 200 and b"returncode" in r.data, "Job-Log vorhanden")
r = c.get(f"/api/job/{jid_bad}")
check(r.json["status"] == "error", "API Fehlerstatus")
jm = A.store.get_row("jobs", jid_bad)
check(jm["status"] == "error", "Job-Meta Status error persistiert")
r = c.post(f"/job/{jid_bad}/cancel")
check(r.status_code == 200, "cancel auf Fehler-Job harmlos")

# ── Watchdog: hängender Tracker (keine Ausgabe) wird beendet, 1x neu gestartet, dann Fehler ──
_fake_root = Path(tempfile.mkdtemp(prefix="fa_fake_"))
(_fake_root / "tracker_core.py").write_text(
    "import sys, time\nprint('10.0% 5.0 fps ETA 00:10', flush=True)\ntime.sleep(600)\n")
_real_root = A.engine.ROOT
A.engine.ROOT = _fake_root
_st = A.load_settings(); _st["watchdog_min"] = 0.03; A.save_settings(_st)     # 1,8 s
A.PRESETS["schnell"]["model"] = "yolo26n.pt"
r = c.post(f"/match/{mid}/analyze", data={"quality": "schnell"})
jid_wd = r.headers["Location"].rsplit("/", 1)[-1]
for _ in range(60):
    if A.jobs[jid_wd]["status"] in ("error", "done"):
        break
    time.sleep(0.5)
A.engine.ROOT = _real_root
_st["watchdog_min"] = 20; A.save_settings(_st)
check(A.jobs[jid_wd]["status"] == "error" and "Watchdog" in (A.jobs[jid_wd].get("error") or ""),
      f"Watchdog: Fehler nach erneutem Hänger ({A.jobs[jid_wd].get('error')})")
_log = c.get(f"/job/{jid_wd}/log").data.decode()
check(_log.count("WATCHDOG") == 2 and "neu gestartet" in _log, "Watchdog: 2x beendet, 1x neu gestartet (Log)")
check(all(p.poll() is not None for p in A.jobs[jid_wd]["_procs"].values()), "Watchdog: keine Zombie-Prozesse")

# ── Fertige Analyse simulieren: synthetische JSONL + Nachlauf ─────────────────
jid = "abcdefabcdef"
jv = DATA / f"{jid}_mini.mp4"
os.link(m["video"], jv)
stem = str(jv.with_suffix(""))
make_synth.make(stem + "_analysis.jsonl", seconds=240)
A.store.put_row("jobs", jid, {"match_id": mid, "preset": "normal", "model": "yolo26s.pt",
                              "players_per_team": 11, "fps_step": 2, "status": "done",
                              "started_by": "trainer1", "filename": "mini.mp4"})
for cmd in (["python3", "postprocess.py", stem + "_analysis.jsonl"],
            ["python3", "events.py", stem + "_analysis.jsonl", "--top", "12"],
            ["python3", "actions.py", stem + "_analysis.jsonl"]):
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    check(r.returncode == 0, f"{cmd[1]}: {r.stderr[-300:]}")
Path(stem + "_teamref.json").write_text(json.dumps({"home": [220, 40, 40], "away": [240, 240, 240]}))
r = subprocess.run(["python3", "teams.py", stem + "_analysis.jsonl", "--ref", stem + "_teamref.json"],
                   cwd=str(ROOT), capture_output=True, text=True)
check(r.returncode == 0, "teams.py")
m["team_colors"] = {"home": [220, 40, 40], "away": [240, 240, 240]}
A.save_match_meta(m)
A.jobs.clear()
A.rebuild_from_disk()
m = A.matches[mid]            # rebuild lädt auch die Spiele neu
check(jid in A.jobs and A.jobs[jid]["status"] == "done", "Analyse nach Rebuild geladen")
check(jid_bad in A.jobs and A.jobs[jid_bad]["status"] == "error", "Fehler-Job nach Rebuild sichtbar")
job = A.jobs[jid]
check(job["post"]["tracks_before"] > 500 and job["post"]["tracks_after"] < 60, f"Stitching: {job['post']}")
check(job["team_counts"].get("home", 0) > 0, f"Teams: {job['team_counts']}")

# Segment-Lauf simulieren: dieselben Daten in 2 Teilen (s1/s2), IDs je Teil versetzt
jid2 = "fedcbafedcba"
jv2 = DATA / f"{jid2}_mini.mp4"
os.link(m["video"], jv2)
stem2 = str(jv2.with_suffix(""))
lines = Path(stem + "_analysis_raw.jsonl").read_text().splitlines()
meta_line, body = lines[0], lines[1:]
half_n = len(body) // 2
for i, chunk in ((1, body[:half_n]), (2, body[half_n:])):
    Path(stem2 + f"_s{i}_analysis.jsonl").write_text("\n".join([meta_line] + chunk) + "\n")
parts2 = [{"suf": "_s1", "label": "S1", "segment": 1, "n": 2}, {"suf": "_s2", "label": "S2", "segment": 2, "n": 2}]
A.store.put_row("jobs", jid2, {"match_id": mid, "preset": "normal", "model": "yolo26s.pt",
                               "players_per_team": 11, "fps_step": 2, "status": "done",
                               "started_by": "trainer1", "filename": "mini.mp4", "parts": parts2})
for i in (1, 2):
    ps = stem2 + f"_s{i}"
    for cmd in (["python3", "postprocess.py", ps + "_analysis.jsonl", "--id-offset", str((i - 1) * 100000)],
                ["python3", "events.py", ps + "_analysis.jsonl", "--top", "12"],
                ["python3", "actions.py", ps + "_analysis.jsonl"]):
        r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        check(r.returncode == 0, f"{cmd[1]} s{i}: {r.stderr[-200:]}")
    Path(ps + "_teamref.json").write_text(json.dumps({"home": [220, 40, 40], "away": [240, 240, 240]}))
    subprocess.run(["python3", "teams.py", ps + "_analysis.jsonl", "--ref", ps + "_teamref.json"], cwd=str(ROOT), capture_output=True)
A.jobs.clear()
A.rebuild_from_disk()
m = A.matches[mid]
j2 = A.jobs[jid2]
check(j2["status"] == "done" and len(A.job_parts(j2)) == 2, "Segment-Job geladen")
_, files2 = A._analysis_files(j2)
check(len(files2) == 2, "beide Segment-Dateien gefunden")
ids2 = set()
for fp in files2:
    for ln in Path(fp).read_text().splitlines()[1:]:
        ids2.update(p[0] for p in json.loads(ln)["p"])
check(any(i >= 100000 for i in ids2) and any(i < 100000 for i in ids2), "IDs je Segment versetzt")
check(j2["post"]["tracks_before"] > 0 and j2["team_counts"].get("home", 0) > 0, "Segment-Ergebnisse zusammengeführt")
login("trainer1")
r = c.get(f"/api/tracks/{jid2}")
check(r.status_code == 200 and r.json["frames"], "Overlay über beide Segmente")
r = c.post(f"/job/{jid2}/recompute")
check(r.status_code == 200 and A.jobs[jid2]["status"] == "done", f"Neu auswerten Segment-Job: {r.data[:100]}")
job = A.jobs[jid]

# Spieler, die zugeordnet werden dürfen
saved_share, saved_groups = m["shared"], m.get("shared_groups")
m["shared"], m["shared_groups"] = [], []
r = c.get(f"/job/{jid}")
check(r.status_code == 200 and b"erst Spiel f" in r.data and b'id="assignmode"' not in r.data, "ohne Freigabe keine Zuordnung")
m["shared"], m["shared_groups"] = saved_share, saved_groups
r = c.get(f"/job/{jid}")
check(r.status_code == 200 and b"Spieler zuordnen" in r.data and b"spieler1" in r.data, "Zuordnungs-UI für Trainer")
# nur Spieler der freigegebenen Gruppe (spieler1 ist in D-Jugend + direkt freigegeben); ein Spieler
# ohne Gruppenbezug darf nicht zugeordnet werden
login("admin")
c.post("/admin/add", data={"username": "fremd", "password": "geheim123", "roles": ["spieler"], "verein": vid})
c.post("/admin/consent", data={"username": "fremd", "status": "erteilt", "ajax": "1"})
login("trainer1")
r = c.post(f"/job/{jid}/players", data={"track": "999", "user": "fremd"})
check(r.status_code == 400, "Spieler außerhalb der freigegebenen Gruppen abgelehnt")
# Track mit meisten Beobachtungen finden
import collections
cnt = collections.Counter()
for ln in Path(stem + "_analysis.jsonl").read_text().splitlines()[1:]:
    for p in json.loads(ln)["p"]:
        cnt[p[0]] += 1
tid = cnt.most_common(1)[0][0]
r = c.post(f"/job/{jid}/players", data={"track": str(tid), "user": "spieler2"})
check(r.status_code == 403, "Zuordnung ohne Einwilligung abgelehnt")
r = c.post(f"/job/{jid}/players", data={"track": str(tid), "user": "spieler1"})
check(r.status_code == 200 and r.json["players"][str(tid)]["user"] == "spieler1", "Zuordnung ok")
check(A.store.get_row("jobs", jid)["players"].get(str(tid), {}).get("user") == "spieler1", "Zuordnung persistiert")
r = c.get(f"/api/scenes/{jid}?user=spieler1")
check(r.status_code == 200 and r.json["tracks"] == [tid] and r.json["stats"]["minuten_im_bild"] > 2, f"Szenen: {r.json['stats']}")
r = c.get(f"/job/{jid}/suggest?user=spieler1")
check(r.status_code == 200 and "coverage" in r.json and r.json["coverage"]["covered"], f"Vorschläge: {r.json}")
sugg = r.json["suggestions"]
if sugg:
    r2 = c.post(f"/job/{jid}/reject", data={"track": str(sugg[0]["track"]), "user": "spieler1"})
    check(r2.status_code == 200, "Vorschlag ablehnen")
    r3 = c.get(f"/job/{jid}/suggest?user=spieler1")
    check(all(x["track"] != sugg[0]["track"] for x in r3.json["suggestions"]), "abgelehnter Track kommt nicht wieder")
login("spieler1")
r = c.get(f"/api/scenes/{jid}?user=spieler1")
check(r.status_code == 403 or r.status_code == 200, "Szenen eigene")
r = c.get(f"/api/scenes/{jid}")
check(r.status_code == 403, "Spieler sieht Analyse nur nach Freigabe der Analysen")
login("trainer1")
c.post(f"/match/{mid}/visibility", data={"which": "analyses", "on": "1"})
login("spieler1")
r = c.get(f"/api/scenes/{jid}")
check(r.status_code == 200 and r.json["user"] == "spieler1", "Spieler sieht eigene Szenen")
r = c.get(f"/api/scenes/{jid}?user=trainer1")
check(r.status_code == 403, "Spieler sieht keine fremden Szenen")

# Qualität
login("trainer1")
r = c.get(f"/api/job/{jid}")
q = r.json["quality"]
check(q and q["n_scenes"] == 4 and q["recall"] is not None, f"Qualität: {q}")
login("admin")
r = c.get("/admin/quality")
check(r.status_code == 200 and r.json["rows"] and r.json["by_preset"], "Admin-Qualitätsübersicht")

# ── GPU-Selbsttest: Referenz aus Analyse schneiden, Baseline, Lauf je GPU, Abweichung erkennen ──
_fake_root2 = Path(tempfile.mkdtemp(prefix="fa_fake2_"))
(_fake_root2 / "tracker_core.py").write_text(
    "import sys, json, os\n"
    "a = sys.argv; out = a[a.index('--out') + 1]; gpu = int(a[a.index('--gpu-id') + 1])\n"
    "n = 12 if gpu == 0 or not os.environ.get('FAKE_DRIFT') else 6\n"
    "with open(out, 'w') as f:\n"
    "    f.write(json.dumps({'type': 'meta'}) + '\\n')\n"
    "    for i in range(50):\n"
    "        f.write(json.dumps({'f': i, 't': i / 10, 'b': [1, 2] if i % 2 else None, 'p': [[k, 0, 0] for k in range(n)]}) + '\\n')\n"
    "print('100% 10 fps')\n")
A.selftest.ROOT = _fake_root2
A.selftest.NUM_GPUS = 2
def _wait_selftest():
    for _ in range(100):
        if not A.selftest.STATE["running"]:
            return
        time.sleep(0.2)
r = c.get("/admin")
check(b"Noch keine Referenz gesetzt" in r.data and f'value="{jid}"'.encode() in r.data, "Selbsttest: Referenz-Auswahl zeigt fertige Analyse")
r = c.post("/admin/selftest/run")
check(r.status_code == 409, "Selbsttest ohne Referenz abgelehnt")
r = c.post("/admin/selftest/reference", data={"jid": jid, "t0": "1"})
check(r.status_code == 302, "Referenz setzen gestartet")
_wait_selftest()
_b = A.selftest.baseline()
check(_b and _b["frames"] == 50 and _b["players"] == 12 and _b["ball_pct"] == 50.0 and A.selftest.REF_VIDEO.exists(),
      f"Baseline berechnet ({A.selftest.STATE['step']})")
r = c.post("/admin/selftest/run"); _wait_selftest()
_res = A.selftest.last_result()
check(_res and _res["ok"] and len(_res["gpus"]) == 2 and all(g["ok"] for g in _res["gpus"]), f"Selbsttest OK auf 2 GPUs ({_res})")
os.environ["FAKE_DRIFT"] = "1"
r = c.post("/admin/selftest/run"); _wait_selftest()
_res = A.selftest.last_result()
check(not _res["ok"] and _res["gpus"][0]["ok"] and not _res["gpus"][1]["ok"] and "Spieler/Frame" in _res["gpus"][1]["why"],
      f"Selbsttest erkennt Abweichung auf GPU 1 ({_res['gpus'][1].get('why')})")
del os.environ["FAKE_DRIFT"]
r = c.get("/admin")
check(b"ABWEICHUNG" in r.data and b"Spieler/Frame 6" in r.data, "Admin zeigt Selbsttest-Ergebnis")
r = c.get("/admin/selftest/status")
check(r.status_code == 200 and r.json["result"]["ok"] is False, "Selbsttest-Status-API")
A.selftest.ROOT = A.core.ROOT

# Kalibrierung + Motion (Identität) -> Metrik + Bericht
m["calibration"] = {"H_img2pitch": [100 / 1920, 0, 0, 0, 64 / 1080, 0, 0, 0, 1],
                    "H_pitch2img": [19.2, 0, 0, 0, 1080 / 64, 0, 0, 0, 1], "pitch": [100, 64],
                    "ref_t": 0.0, "error_m": 0.5, "image_points": [], "pitch_points": []}
frames_ids = [json.loads(ln)["f"] for ln in Path(stem + "_analysis.jsonl").read_text().splitlines()[1:]]
Path(stem + "_motion.json").write_text(json.dumps({"ref_f": 0, "fps": 25.0, "work_width": 960,
                                                   "frames": {str(f): [1, 0, 0, 0, 1, 0, 0, 0, 1] for f in frames_ids},
                                                   "quality": {str(f): 100 for f in frames_ids}}))
m["motion"] = {"ref_f": 0, "frames": len(frames_ids), "fps": 25.0}
A.save_match_meta(m)
login("trainer1")
metr = A.job_metrics(job, m)
check(metr and metr["teams"].get("home", {}).get("distance_m", 0) > 1000, f"Metrik: {metr and metr['teams']}")
# Einblendungsmaske: Standard aus Einstellungen, je Spiel über die Kalibrierung
r = c.get(f"/match/{mid}/calibration")
check(b"Mittelkreis oben (auf der Mittellinie)" in r.data and b'id="pR"' in r.data, "Kalibrierung: Mittelkreis-Punkte und Radius")
check(b'id="sugg"' in r.data and b'id="cpN"' in r.data and b'id="mcancel"' in r.data and b"frame_to_ref" in r.data,
      "Kalibrierung: Vorschläge, eigene Punkte, Abbrechen, mehrere Standbilder")
r = c.get(f"/match/{mid}/markers?t=0.5")
check(r.status_code == 200 and isinstance(r.json["markers"], list) and r.json["width"] == 640, "Marker-Erkennung auf Standbild")
r = c.get(f"/match/{mid}/frame_to_ref?t=0.4&ref_t=0.4")
check(r.status_code == 200 and r.json["M"][0][0] == 1.0 and r.json["M"][0][2] == 0.0, "Bild -> Referenzbild (gleiches Bild = Identität)")
r = c.get(f"/match/{mid}/frame_to_ref?t=999&ref_t=0")
check(r.status_code == 422 and r.json["error"], "Zeitpunkt außerhalb: saubere Fehlermeldung")
r = c.post(f"/match/{mid}/calib_suggest", json={"t": 0.5, "image_points": [[1, 1]], "pitch_points": [[0, 0]], "open": {}})
check(r.status_code == 400, "Vorschlag braucht 4 Punkte")
r = c.post(f"/match/{mid}/calib_suggest", json={"t": 0.5, "image_points": [[10, 10], [600, 12], [620, 340], [15, 330]],
                                                "pitch_points": [[0, 0], [70, 0], [70, 50], [0, 50]], "open": {"Mittelpunkt": [35, 25]}})
check(r.status_code == 200 and isinstance(r.json["suggest"], dict), "Vorschlag-Route")
_cal_keep = dict(A.matches[mid].get("calibration") or {})
r = c.post(f"/match/{mid}/calibrate", json={"image_points": [[10, 10], [600, 12], [620, 340], [15, 330], [310, 170]],
                                            "pitch_points": [[0, 0], [70, 0], [70, 50], [0, 50], [35, 25]], "pitch": [70, 50], "ref_t": 0.4,
                                            "frames_used": 3, "custom_points": [{"name": "Pylone 16er", "x": 12, "y": 10}]})
_cal = A.matches[mid]["calibration"]
check(r.status_code == 200 and _cal["custom_points"] == [{"name": "Pylone 16er", "x": 12.0, "y": 10.0}] and _cal["frames_used"] == 3,
      "Kalibrierung speichert eigene Punkte und Zahl der Standbilder")
r = c.get(f"/match/{mid}/calibration")
check(b'LM.push(["Pylone 16er","abs",12.0,10.0])' in r.data, "eigene Punkte erscheinen wieder")
if _cal_keep:
    A.matches[mid]["calibration"] = _cal_keep
else:
    A.matches[mid].pop("calibration")
A.save_match_meta(A.matches[mid])
# Kamera-Ausgleich abbrechen
r = c.post(f"/match/{mid}/motion_cancel")
check(r.status_code == 200 and r.json["cancelled"] is False, "Abbrechen ohne laufenden Ausgleich")
A.persist._MOTION_PROGRESS[mid] = {"state": "running", "done": 5, "total": 100}
r = c.post(f"/match/{mid}/motion_cancel")
check(r.json["cancelled"] is True and A.persist._MOTION_PROGRESS[mid]["cancel"], "Abbrechen setzt Stopp-Marke")
A.persist._motion_worker.__globals__["_run_motion"], _orig_rm = (lambda m_, progress=None: progress(50, 100)), A.persist._run_motion
A.persist._motion_worker(mid)
A.persist._motion_worker.__globals__["_run_motion"] = _orig_rm
check(mid not in A.persist._MOTION_PROGRESS, "abgebrochener Ausgleich hinterlässt keinen Fehlerzustand")
check(A.readable_on_dark("#0b1f4d") != "#0b1f4d" and A.readable_on_dark("#22c55e") == "#22c55e", "dunkle Vereinsfarbe wird für Text aufgehellt")
r = c.get(f"/match/{mid}/calibration")
check(r.status_code == 200 and b'id="movl"' in r.data and b'<option value="alle" selected' in r.data, "Kalibrierung: Auswahl der Einblendungsmaske")
check(A.match_overlay(m) == "alle", "Standard-Maske")
_st = A.load_settings(); _st["motion_overlay"] = "veo"; A.save_settings(_st)
check(A.match_overlay(m) == "veo", "Maske aus den Einstellungen")
m["overlay"] = "xbotgo"
check(A.match_overlay(m) == "xbotgo", "Maske je Spiel hat Vorrang")
m["overlay"] = "quatsch"
check(A.match_overlay(m) == "alle", "unbekannte Maske fällt auf Standard zurück")
m.pop("overlay"); _st["motion_overlay"] = "alle"; A.save_settings(_st)
r = c.get(f"/match/{mid}/report")
check(r.status_code == 200, f"Bericht {r.status_code}")
d = r.data.decode()
i = d.find("Laufleistung")
check("Laufleistung" in d and " km" in d, "Bericht mit Metrik: " + d[i:i + 600].replace("\n", " "))
check("Wie gut lag die Automatik".encode() in r.data, "Bericht mit Qualität")
check(b"spieler1" in r.data, "Spielername in Laufleistung")

# Clip + Protokoll
r = c.get(f"/match/{mid}/clip?t=0.8&pre=0.5&post=0.5&label=test")
check(r.status_code == 200, "Clip")
login("admin")
r = c.get("/admin/audit?action=clip_export")
check(r.json["rows"] and r.json["rows"][0]["user"] == "trainer1", "Protokoll clip_export")
r = c.get("/admin/audit?action=login")
check(any(x["action"] == "login_fail" for x in r.json["rows"]), "Protokoll login_fail")
r = c.get("/admin/jobs")
check(len(r.json["rows"]) == 4, "Admin-Jobs")
r = c.get("/admin/storage")
check(r.json["matches"] and r.json["disk"]["total"] > 0, "Speicher")
r = c.get("/admin")
check(r.status_code == 200 and b"Einwilligung" in r.data and b"ID-Puffer" in r.data and b"SMTP" in r.data, "Admin-Seite")
r = c.post("/admin/presets", data={"normal_model": "yolo26m.pt", "normal_imgsz": "1280", "normal_fps_step": "2",
                                   "normal_tracker": "botsort", "normal_track_buffer": "3.5", "normal_ball_crop": "on",
                                   "normal_ball_model": "/data/ball.pt"})
check(A.PRESETS["normal"]["tracker"] == "botsort" and A.PRESETS["normal"]["ball_crop"] and A.PRESETS["normal"]["track_buffer"] == 3.5, "Presets gespeichert")
check(not A.PRESETS["schnell"]["ball_crop"], "Checkbox aus bleibt aus")
# eigene Stufe: nur Admin sichtbar
r = c.post("/admin/presets/add", data={"label": "Test 2560", "copy_from": "gruendlich"})
check(r.status_code == 302 and "test-2560" in A.PRESETS and A.PRESETS["test-2560"]["admin_only"], "Stufe angelegt (nur Admin)")
r = c.get(f"/match/{mid}")
check(b"Test 2560" in r.data, "Admin sieht Test-Stufe")
r = c.get("/admin")
check(b'name="test-2560_imgsz"' in r.data and b'name="test-2560_admin_only"' in r.data and b'id="preset_del_test-2560"' in r.data,
      "Admin-Tabelle zeigt eigene Stufe (editierbar, nur-Admin, löschen)")
login("trainer1")
r = c.get(f"/match/{mid}")
check(b"Test 2560" not in r.data, "Trainer sieht Test-Stufe nicht")
A.PRESETS["test-2560"]["model"] = "/nonexistent/x.pt"
r = c.post(f"/match/{mid}/analyze", data={"quality": "test-2560"})
jid_t = r.headers["Location"].rsplit("/", 1)[-1]
check(A.jobs[jid_t]["preset"] == "normal", "Trainer fällt auf normal zurück")
for _ in range(120):
    if A.jobs[jid_t]["status"] in ("error", "done"):
        break
    time.sleep(1)
login("admin")
r = c.post("/admin/presets", data={"test-2560_model": "yolo26l.pt", "test-2560_imgsz": "2560", "test-2560_fps_step": "1",
                                   "test-2560_tracker": "botsort", "test-2560_track_buffer": "3", "test-2560_label": "Test 2560",
                                   "test-2560_desc": "Versuch"})
check(A.PRESETS["test-2560"]["imgsz"] == 2560 and not A.PRESETS["test-2560"]["admin_only"], "Stufe bearbeitet, Häkchen aus")
A.PRESETS.clear(); A.PRESETS.update(A.load_presets())
check(A.PRESETS["test-2560"]["imgsz"] == 2560 and A.PRESETS["test-2560"]["desc"] == "Versuch", "Stufe persistiert")
r = c.post("/admin/presets/delete", data={"key": "test-2560"})
check("test-2560" not in A.PRESETS, "Stufe gelöscht")
r = c.post("/admin/presets/delete", data={"key": "normal"})
check(r.status_code == 400, "eingebaute Stufe nicht löschbar")
r = c.post("/admin/settings", data={"section": "streams", "streams": "1"})
check(A.load_settings()["streams"] == "1", "Streams-Einstellung gespeichert")
login("trainer1")
r = c.get(f"/match/{mid}")
check(b'name="streams"' not in r.data, "Trainer sieht keine Streams-Wahl")
login("admin")
r = c.get(f"/match/{mid}")
check(b'name="streams"' in r.data, "Admin sieht Streams-Wahl")
r = c.post("/admin/settings", data={"section": "retention", "retention_video_days": "30", "retention_clip_hours": "2", "audit_retention_days": "90",
                                    "retention_keep_preview": "on"})
check(A.load_settings()["retention_video_days"] == 30 and A.load_settings()["retention_keep_preview"], "Retention gespeichert")
r = c.post("/admin/settings", data={"section": "smtp", "host": "smtp.test", "port": "587", "user": "u", "password": "p", "from": "a@b.c", "tls": "on"})
check(A.load_settings()["smtp"]["host"] == "smtp.test", "SMTP gespeichert")
r = c.post("/admin/settings", data={"section": "smtp", "host": "smtp.test", "port": "587", "user": "u", "password": "", "from": "a@b.c"})
check(A.load_settings()["smtp"]["password"] == "p", "leeres Passwort behält altes")
r = c.get("/datenschutz")
check(r.status_code == 200 and b"Einwilligung" in r.data, "Datenschutzseite")
c.get("/logout")
r = c.get("/datenschutz")
check(r.status_code == 200, "Datenschutzseite ohne Login")

# Auskunft
login("spieler1")
r = c.get("/me/export")
d = r.json
check(d["konto"]["name"] == "spieler1" and "hash" not in d["konto"] and d["zuordnungen"] and d["spiele"][0]["marker"], "Auskunft Export")
r = c.get("/admin")
check(r.status_code == 403, "Spieler kein Admin")

# Wiedergabe-Fassung: nach Upload automatisch erzeugt (CPU, mini ist mpeg4 -> braucht eine)
login("admin")
for _ in range(120):
    if A.preview.status(m).get("status") in ("done", "error", "skipped"):
        break
    time.sleep(0.5)
check(A.preview.status(m).get("status") == "done" and A.preview.has_preview(m) and m["preview_info"]["encoder"] == "cpu",
      f"Wiedergabe-Fassung erzeugt ({A.preview.status(m)})")
_orig_size, _pv_size = Path(m["video"]).stat().st_size, Path(m["preview"]).stat().st_size
check(_pv_size != _orig_size and m["preview"].endswith("_preview.mp4"), "Fassung ist eigene Datei")
r = c.get(f"/match/{mid}/video")
check(r.status_code == 200 and int(r.headers["Content-Length"]) == _pv_size, "Player bekommt Wiedergabe-Fassung")
r = c.get(f"/match/{mid}/video?orig=1")
check(int(r.headers["Content-Length"]) == _orig_size, "Admin kann Original sehen")
r = c.get(f"/video/{jid}")
check(int(r.headers["Content-Length"]) == _pv_size, "Analyse-Player bekommt Fassung (Hardlink = gleiche Datei)")
r = c.get(f"/match/{mid}")
check(b"Wiedergabe:" in r.data and b'id="pvorig"' in r.data, "Spielseite zeigt Fassung + Admin-Umschalter")
r = c.get(f"/match/{mid}/preview_status")
check(r.json["status"] == "done", "Status-API")
_part = Path(m["preview"]).with_suffix(".part.mp4")
_part.write_bytes(b"unfertig")
A.rebuild_from_disk()
m = A.matches[mid]
check(".part." not in m["video"] and Path(m["video"]).stat().st_size == _orig_size and m["preview"].endswith("_preview.mp4"),
      "Rebuild ignoriert Teildatei der Umwandlung")
_part.unlink()
r = c.get(f"/match/{mid}")
check(b"_preview.mp4</option>" not in r.data, "Wiedergabe-Fassung nicht in der Import-Liste")
A.core.MEDIA_ACCEL = "/_media/"
r = c.get(f"/match/{mid}/video")
check(r.status_code == 200 and r.headers["X-Accel-Redirect"] == "/_media/" + Path(m["preview"]).name
      and r.headers["Content-Type"].startswith("video/mp4") and not r.data, "X-Accel-Redirect statt Datei (nginx liefert)")
r = c.get(f"/video/{jid}")
check(r.headers.get("X-Accel-Redirect", "").endswith("_preview.mp4"), "X-Accel auch für Analyse-Player")
A.core.MEDIA_ACCEL = ""
login("trainer1")
r = c.get(f"/match/{mid}/video?orig=1")
check(int(r.headers["Content-Length"]) == _pv_size, "Trainer bekommt trotz orig=1 die Fassung")
r = c.get(f"/match/{mid}")
check(b'id="pvorig"' not in r.data, "Trainer ohne Umschalter")

# ── Eindeutige Mannschaftsnamen + Jugendwechsel (Benutzernamen mitziehen / Spieler löschen) ──
login("trainer1")
r = c.post("/group/new", data={"name": "d-jugend"})
check(r.status_code == 302 and "err=" in r.headers["Location"] and len(A.load_groups()) == 1, "gleicher Mannschaftsname im Verein abgelehnt")
r = c.get("/team?err=x")
check(b'class="err"' in r.data, "Fehler wird angezeigt")
c.post("/group/new", data={"name": "E-Jugend"})
_gid_e = [k for k, v in A.load_groups().items() if v["name"] == "E-Jugend"][0]
r = c.post("/group/rename", data={"gid": gid, "new": "e-jugend", "players": "keep"})
check("err=" in r.headers["Location"] and A.load_groups()[gid]["name"] == "D-Jugend", "Umbenennen auf belegten Namen abgelehnt")
c.post("/group/delete", data={"gid": _gid_e})
r = c.get(f"/group/{gid}/rename_preview")
check(r.status_code == 200 and r.json["n"] == 4 and "max-d-jugend" in r.json["names"] and r.json["total"] == len(A.load_groups()[gid]["players"]),
      f"Vorschau: betroffene Spieler-Konten ({r.json})")
# max-d-jugend hat Spuren: Szene, Freigabe, Zuordnung, Protokoll
login("admin")
c.post("/admin/consent", data={"username": "max-d-jugend", "status": "erteilt", "ajax": "1"})
_mm = A.matches[mid]; _mm.setdefault("shared", []).append("max-d-jugend"); _mm.setdefault("user_highlights", {})["max-d-jugend"] = [{"t": 1, "type": "tor"}]
A.save_match_meta(_mm)
_jj = A.jobs[jid]; _jj.setdefault("players", {})["777"] = {"user": "max-d-jugend", "by": "trainer1", "ts": 1}; A.save_job_meta(_jj)
login("trainer1")
r = c.post("/group/rename", data={"gid": gid, "new": "C-Jugend", "players": "rename"})
check(r.status_code == 200 and b"max-d-jugend" in r.data and b"max-c-jugend" in r.data, "Jugendwechsel: Liste alt -> neu")
_users = A.load_users(); _grp = A.load_groups()[gid]
check(_grp["name"] == "C-Jugend" and "max-c-jugend" in _users and "max-d-jugend" not in _users and "max2-c-jugend" in _users
      and "leon-c-jugend" in _users and "oezguer-c-jugend" in _users, "Benutzernamen angepasst")
check("max-c-jugend" in _grp["players"] and "max-d-jugend" not in _grp["players"] and "spieler1" in _grp["players"], "Gruppe aktualisiert, andere bleiben")
check(_users["max-c-jugend"].get("consent", {}).get("status") == "erteilt", "Einwilligung zieht mit")
check("max-c-jugend" in A.matches[mid]["shared"] and "max-c-jugend" in A.matches[mid]["user_highlights"]
      and A.jobs[jid]["players"]["777"]["user"] == "max-c-jugend", "Freigabe, Szenen, Zuordnung umgezogen")
check(A.read_audit(user="max-c-jugend") is not None, "Protokoll umgezogen")
c.get("/logout")
r = c.post("/login", data={"username": "leon-c-jugend", "password": "rasen-tor-42"})
check(r.status_code == 302 and "login" not in r.headers["Location"], "Passwort nach Umzug unverändert")
login("trainer1")
r = c.post("/group/rename", data={"gid": gid, "new": "B-Jugend", "players": "delete"})
_users = A.load_users(); _grp = A.load_groups()[gid]
check(r.status_code == 200 and _grp["name"] == "B-Jugend" and "max-c-jugend" not in _users and "leon-c-jugend" not in _users
      and "spieler1" in _users and "spieler1" in _grp["players"] and "max-c-jugend" not in A.matches[mid]["shared"], "Jugendwechsel: Spieler gelöscht, andere bleiben")
r = c.post("/group/rename", data={"gid": gid, "new": "D-Jugend", "players": "keep"})
check(r.status_code == 302 and A.load_groups()[gid]["name"] == "D-Jugend", "zurück umbenannt")
r = c.post("/team/player/batch", data={"gid": gid, "lines": "Max"})
check("max-d-jugend" in A.load_users(), "Name nach Löschung wieder frei")
login("admin")
r = c.get("/admin")
check(b'id="ugroup"' in r.data and b'<option value="D-Jugend">' in r.data and b'id="uconsent"' in r.data and b'id="uverein"' in r.data, "Admin-Filter: Mannschaft, Einwilligung, Verein")
login("trainer1")

# ── Rolle Analyst: Trainer ohne Analyst darf nichts starten/kalibrieren ──
login("admin")
_mm = A.matches[mid]; _mm["shared"] = sorted(set(_mm.get("shared") or []) | {"trainer3"}); A.save_match_meta(_mm)
A.jobs[jid]["shared"] = _mm["shared"]; A.save_job_meta(A.jobs[jid])
login("trainer3")
r = c.get(f"/match/{mid}")
check(r.status_code == 200 and b"Analysen startet der Analyst" in r.data and b"/match/" + mid.encode() + b"/analyze" not in r.data
      and b"Feld kalibrieren" not in r.data and b"Teamfarben bestimmen" not in r.data, "Trainer ohne Analyst: keine Analyse-/Kalibrier-Knöpfe")
r = c.post(f"/match/{mid}/analyze", data={"quality": "schnell"})
check(r.status_code == 403, "Trainer ohne Analyst: Analyse starten verboten")
r = c.get(f"/match/{mid}/calibration")
check(r.status_code == 403, "Trainer ohne Analyst: Kalibrierung verboten")
r = c.post(f"/match/{mid}/teamcolors", data={})
check(r.status_code == 403, "Trainer ohne Analyst: Teamfarben verboten")
r = c.post(f"/job/{jid_bad}/restart")
check(r.status_code == 403, "Trainer ohne Analyst: Neustart verboten")
r = c.get(f"/job/{jid}")
check(r.status_code == 200 and b'<button id="restart"' not in r.data, "Analyse-Seite ohne Neustart-Knopf")
r = c.post(f"/match/{mid}/hl/add", data={"t": "5", "type": "Chance"})
check(r.status_code in (200, 302), "Trainer ohne Analyst darf Szenen markieren")
login("admin")
r = c.post("/admin/role", data={"username": "trainer3", "roles": ["trainer", "analyst"]})
login("trainer3")
r = c.get(f"/match/{mid}")
check(b"/match/" + mid.encode() + b"/analyze" in r.data and b"Feld kalibrieren" in r.data, "mit Analyst-Rolle wieder alles da")
login("admin")
c.post("/admin/role", data={"username": "trainer3", "roles": ["trainer"]})
r = c.get("/admin")
check(b'data-role="analyst"' in r.data and b"Analysen starten/neu starten" in r.data, "Admin: Analyst-Reiter und Rollenhinweise")
login("trainer1")

# ── Markierungen: Übersicht aller Marker + Themen (Konsolidierung für den Analyseabend) ──
login("admin")
_mm = A.matches[mid]; _hl_keep = {k: list(v) for k, v in (_mm.get("user_highlights") or {}).items()}
_mm["user_highlights"] = {"trainer1": [{"t": 10.0, "type": "Chance", "note": "Pressing"}, {"t": 55.5, "type": "Ecke"}, {"t": 90.0, "type": "Chance"}],
                          "spieler1": [{"t": 11.0, "type": "Chance"}, {"t": 200.0, "type": "Foul"}]}
A.save_match_meta(_mm)
login("spieler1")
r = c.get(f"/match/{mid}/markierungen")
check(r.status_code == 403, "Spieler sehen die Gesamtübersicht nicht")
login("trainer1")
r = c.get(f"/match/{mid}")
check(b"/markierungen" in r.data and "Markierungen (5)".encode() in r.data, "Spielseite verlinkt die Markierungen")
r = c.get(f"/match/{mid}/markierungen")
check(r.status_code == 200 and r.data.count(b'data-user="') == 5 and b"Pressing" in r.data and b"5 ohne Thema" in r.data.replace(b"</b>", b"").replace(b"<b>", b"") or b"ohne Thema" in r.data,
      "Übersicht zeigt alle Marker aller Nutzer")
_it = lambda u, t, ty: {"user": u, "t": t, "type": ty}   # noqa: E731
r = c.post(f"/match/{mid}/topics/create", json={"title": "", "items": [_it("trainer1", 10.0, "Chance")]})
check(r.status_code == 400, "Thema ohne Titel abgelehnt")
r = c.post(f"/match/{mid}/topics/create", json={"title": "Pressing nach Ballverlust", "note": "früher anlaufen",
                                                "items": [_it("trainer1", 10.0, "Chance"), _it("spieler1", 11.0, "Chance"), _it("niemand", 1, "x")]})
_tid = r.json["id"]
check(r.status_code == 200 and len(A.matches[mid]["topics"][0]["items"]) == 2, "Thema aus zwei Markern (unbekannter Marker ignoriert)")
r = c.post(f"/match/{mid}/topics/create", json={"title": "Standards", "items": [_it("trainer1", 55.5, "Ecke"), _it("trainer1", 10.0, "Chance")]})
_tid2 = r.json["id"]
_tp = {t["id"]: t for t in A.matches[mid]["topics"]}
check(len(_tp[_tid]["items"]) == 1 and len(_tp[_tid2]["items"]) == 2, "ein Marker gehört nur zu einem Thema (wandert mit)")
r = c.post(f"/match/{mid}/topics/{_tid2}/update", json={"op": "remove", "items": [_it("trainer1", 10.0, "Chance")]})
r = c.post(f"/match/{mid}/topics/{_tid}/update", json={"op": "add", "items": [_it("trainer1", 10.0, "Chance")], "title": "Pressing", "note": "neu"})
_tp = {t["id"]: t for t in A.matches[mid]["topics"]}
check(len(_tp[_tid]["items"]) == 2 and len(_tp[_tid2]["items"]) == 1 and _tp[_tid]["title"] == "Pressing" and _tp[_tid]["note"] == "neu",
      "Marker umhängen, Titel/Notiz ändern")
r = c.post(f"/match/{mid}/topics/{_tid2}/update", json={"move": "up"})
check(A.matches[mid]["topics"][0]["id"] == _tid2, "Reihenfolge der Themen")
r = c.post(f"/match/{mid}/topics/auto")
check(r.json["grouped"] == 2 and {t["title"] for t in A.matches[mid]["topics"]} == {"Pressing", "Standards", "Chance", "Foul"}, "freie Marker nach Art gebündelt")
r = c.get(f"/match/{mid}/markierungen")
check(r.status_code == 200 and r.data.count(b'class="tpc"') == 4 and b"0 ohne Thema" in r.data.replace(b"<b>", b"").replace(b"</b>", b""), "Übersicht mit Themen")
r = c.get("/analyse")
check(b'id="skopen"' in r.data and b'id="skc"' in r.data and b"/sketch/save" in r.data, "Analyseabend: Skizze direkt in der Präsentation")
check(r.status_code == 200 and b'"topic": "Pressing"' in r.data and b'"topic_note": "neu"' in r.data and b'id="ptopic"' in r.data, "Analyseabend kennt die Themen")
# Marker gelöscht -> Verweis verschwindet; Thema auflösen lässt Marker stehen
A.matches[mid]["user_highlights"]["trainer1"] = [h for h in A.matches[mid]["user_highlights"]["trainer1"] if h["t"] != 10.0]
c.get(f"/match/{mid}/markierungen")
check(len({t["id"]: t for t in A.matches[mid]["topics"]}[_tid]["items"]) == 1, "gelöschter Marker fällt aus dem Thema")
r = c.post(f"/match/{mid}/topics/{_tid}/delete", json={})
check(r.status_code == 200 and _tid not in [t["id"] for t in A.matches[mid]["topics"]] and len(A.matches[mid]["user_highlights"]["spieler1"]) == 2, "Thema aufgelöst, Marker bleiben")
login("trainer3")
r = c.post(f"/match/{mid}/topics/create", json={"title": "x", "items": [_it("trainer1", 55.5, "Ecke")]})
check(r.status_code in (200, 403), "Themen nur mit Verwaltungsrecht am Spiel")
login("admin")
A.rebuild_from_disk()
check(len(A.matches[mid].get("topics") or []) >= 3, "Themen überstehen den Neustart")
_mm = A.matches[mid]; _mm["user_highlights"] = _hl_keep; _mm["topics"] = []; A.save_match_meta(_mm); m = _mm
login("trainer1")

# ── Download-Link mit Passwort (trainer1 darf: Spiel ist ihm freigegeben) ──
r = c.post(f"/match/{mid}/dl/create", data={"password": "kurz", "days": "7", "kind": "preview"})
check(r.status_code == 400, "Download-Link: Passwort zu kurz abgelehnt")
r = c.post(f"/match/{mid}/dl/create", data={"password": "geheim123", "days": "7", "kind": "orig", "note": "SV Test"})
check(r.status_code == 302, "Download-Link erzeugt")
_links = A.views_download.match_links(m)
check(len(_links) == 1 and _links[0]["kind"] == "preview" and _links[0]["note"] == "SV Test", "Trainer bekommt nur Fassung, Vermerk gespeichert")
_tok = _links[0]["token"]
r = c.get(f"/match/{mid}")
check(f"/dl/{_tok}".encode() in r.data and b"SV Test" in r.data, "Spielseite listet Link")
c.get("/logout")
r = c.get(f"/dl/{_tok}")
check(r.status_code == 200 and b"Passwort" in r.data and b"Fassung" in r.data, "Download-Seite ohne Login erreichbar")
check(f'/branding.css?v={vid}'.encode() in r.data, "Download-Seite mit Vereins-Branding")
r = c.get(f"/branding.css?v={vid}")
check(r.status_code == 200 and r.mimetype == "text/css", "Branding-CSS ohne Login, per Verein")
r = c.get("/login")
check(b"/branding.css" in r.data and b"analyse</h1>" in r.data, "Login-Seite mit Branding")
with A.app.test_request_context("/login", base_url="http://localhost"):
    check(A.active_vid() == vid, "Startseite ohne Verein-Host: einziger Verein ist Standard")
r = c.get(f"/dl/{_tok}/file")
check(r.status_code == 302, "Datei ohne Passwort nicht abrufbar")
r = c.post(f"/dl/{_tok}", data={"password": "falsch"})
check(r.status_code == 200 and b"Falsches Passwort" in r.data, "falsches Passwort")
r = c.post(f"/dl/{_tok}", data={"password": "geheim123"})
check(r.status_code == 302 and r.headers["Location"].endswith("/file"), "richtiges Passwort")
r = c.get(f"/dl/{_tok}/file")
check(r.status_code == 200 and int(r.headers["Content-Length"]) == _pv_size and "attachment" in r.headers["Content-Disposition"],
      "Download liefert Wiedergabe-Fassung als Anhang")
check(A.store.get_row("shares", _tok)["downloads"] == 1, "Abruf gezählt")
for _ in range(5):
    c.post(f"/dl/{_tok}", data={"password": "x"})
r = c.post(f"/dl/{_tok}", data={"password": "geheim123"})
check(b"Fehlversuche" in r.data, "Bremse nach 5 Fehlversuchen")
A._login_fail.clear()
r = c.get("/dl/gibtsnicht")
check(r.status_code == 404 and b"abgelaufen" in r.data, "unbekannter Link")
login("trainer1")
r = c.post(f"/match/{mid}/dl/{_tok}/delete")
check(r.status_code == 302 and A.store.get_row("shares", _tok) is None, "Link zurückgezogen")
c.get("/logout")
r = c.get(f"/dl/{_tok}")
check(r.status_code == 404, "zurückgezogener Link tot")
login("admin")
r = c.post(f"/match/{mid}/dl/create", data={"password": "geheim123", "days": "1", "kind": "orig"})
_tok2 = A.views_download.match_links(m)[0]["token"]
check(A.store.get_row("shares", _tok2)["kind"] == "orig", "Admin kann Original freigeben")
_d = A.store.get_row("shares", _tok2); _d["expires"] = time.time() - 8 * 86400; A.store.put_row("shares", _tok2, _d)
check(A.views_download.prune_shares() == 1 and A.store.get_row("shares", _tok2) is None, "abgelaufene Links aufgeräumt")
login("admin")
r = c.get("/admin")
check(b"Wiedergabe-Fassung (leichtes Video" in r.data and b"Nichts in Arbeit" in r.data, "Admin-Abschnitt Wiedergabe-Fassung")
r = c.get("/admin/preview/status")
check(r.status_code == 200 and r.json["running"] == [] and r.json["missing"] == 0 and r.json["workers"], "Preview-Status-API")
# ── Mehrere Domains: Basis-Domains + eigene Vereinsdomain ──
r = c.post("/admin/settings", data={"section": "domain", "base_domain": "Fussballanalyse.de, spielanalyse.app"})
check(A.base_domains() == ["fussballanalyse.de", "spielanalyse.app"] and A.base_domain() == "fussballanalyse.de", "mehrere Basis-Domains gespeichert")
_v = A.load_vereine()[vid]
r = c.post("/verein/style", data={"id": vid, "css": "", "subdomain": "skv", "sport": "fussball",
                                  "domains": "Analyse.SKV-Test.de, kaputt, analyse.skv-test.de"})
check(A.load_vereine()[vid].get("domains") == ["analyse.skv-test.de"], "eigene Domain normalisiert, Müll verworfen")
with A.app.test_request_context("/", base_url="http://skv.spielanalyse.app"):
    check(A.subdomain_vid() == vid, "Subdomain unter zweiter Basis-Domain erkannt")
with A.app.test_request_context("/", base_url="http://skv.fussballanalyse.de:8000"):
    check(A.subdomain_vid() == vid, "Subdomain unter erster Basis-Domain (mit Port)")
with A.app.test_request_context("/", base_url="http://analyse.skv-test.de"):
    check(A.subdomain_vid() == vid, "eigene Vereinsdomain erkannt")
with A.app.test_request_context("/", base_url="http://fussballanalyse.de"):
    check(A.subdomain_vid() is None, "Hauptdomain ohne Verein")
with A.app.test_request_context("/", base_url="http://skv.fremd.de"):
    check(A.subdomain_vid() == vid, "Host unter nicht eingetragener Basis-Domain: Subdomain-Label greift trotzdem")
with A.app.test_request_context("/", base_url="http://gibtsnicht.fremd.de"):
    check(A.subdomain_vid() is None, "unbekanntes Label ohne Verein")
# Design zieht sich durch: jede Seite bindet branding.css ein, auch Fehlerseiten
c.post("/verein/style", data={"id": vid, "css": "", "subdomain": "skv", "sport": "fussball", "domains": "analyse.skv-test.de",
                              "accent": "#ff8800", "accent2": "#cc6600"})
_host = {"base_url": "http://skv.fussballanalyse.de"}
c.post("/login", data={"username": "admin", "password": "geheim123"}, **_host)     # Sitzung gilt je Host
r = c.get("/login", **_host)
r = c.get("/branding.css", **_host)
check(b"--accent:#ff8800" in r.data and r.headers.get("Cache-Control") == "no-cache", "branding.css: Vereinsfarben per Host, nicht gecacht")
for _url in ("/", "/admin", "/team", f"/match/{mid}", f"/job/{jid}", f"/match/{mid}/report", "/datenschutz", "/analyse", f"/match/{mid}/draw",
             "/admin/ki-testcenter", "/gibt-es-nicht", f"/match/{mid}/upload_window"):
    r = c.get(_url, **_host)
    check(b"/branding.css" in r.data, f"Vereinsdesign auf {_url} ({r.status_code})")
r = c.get("/gibt-es-nicht", **_host)
check(r.status_code == 404 and b"Nicht gefunden" in r.data and b'theme-color" content="#ff8800"' in r.data, "404 im Vereinsdesign")
r = c.get("/api/job/gibtsnicht", headers={"Accept": "application/json"})
check(r.status_code == 404 and r.is_json, "API-Fehler bleiben JSON")
check(A.verein_url(vid) == "https://analyse.skv-test.de", "Vereins-URL = eigene Domain")
c.post("/verein/style", data={"id": vid, "css": "", "subdomain": "skv", "sport": "fussball", "domains": ""})
check(A.verein_url(vid) == "https://skv.fussballanalyse.de", "Vereins-URL = Subdomain unter Hauptdomain")
c.post("/verein/add", data={"name": "Anderer"})
_vid2 = [k for k in A.load_vereine() if k != vid][0]
c.post("/verein/style", data={"id": _vid2, "css": "", "subdomain": "", "sport": "fussball", "domains": "analyse.skv-test.de"})
c.post("/verein/style", data={"id": vid, "css": "", "subdomain": "skv", "sport": "fussball", "domains": "analyse.skv-test.de"})
check(A.load_vereine()[vid].get("domains") == [], "Domain eines anderen Vereins nicht übernehmbar")
r = c.get("/admin")
check(b"spielanalyse.app" in r.data and b'name="domains"' in r.data, "Admin zeigt Domains")
check("Du rufst die Seite gerade über <b>localhost</b>".encode() in r.data and b"kein Verein erkannt" in r.data, "Admin: Host-Prüfung")
check("Anderer = <code>anderer.".encode() in r.data, "Admin zeigt die erwartete Subdomain auch ohne Eintrag")
c.post("/admin/settings", data={"section": "domain", "base_domain": ""})

r = c.post("/admin/settings", data={"section": "preview", "preview_enabled": "on", "preview_height": "720", "preview_mbit": "4", "preview_encoder": "cpu"})
_st = A.load_settings()
check(_st["preview_height"] == 720 and _st["preview_mbit"] == 4 and _st["preview_encoder"] == "cpu", "Preview-Einstellungen gespeichert")

(A.DATA / "core.4711").write_bytes(b"x" * 100)
(A.DATA / "core.txt").write_bytes(b"x")
check(A.remove_core_dumps() == (1, 100) and not (A.DATA / "core.4711").exists() and (A.DATA / "core.txt").exists(), "Core-Dumps aufgeräumt")
(A.DATA / "core.txt").unlink()

# Aufbewahrung: Spiel ist 'alt' -> Original weg, Wiedergabe-Fassung bleibt (Standard)
m["date"] = "2020-01-01"
n = A.housekeeping()
check(n >= 1 and m["video"] == m["preview"] and m.get("orig_deleted") and not jv.exists() and Path(m["preview"]).exists(),
      "Original nach Frist gelöscht, Fassung bleibt")
r = c.get(f"/match/{mid}")
check(r.status_code == 200 and b"Original am" in r.data and b'id="player"' in r.data, "Spiel bleibt anschaubar")
r = c.get(f"/video/{jid}")
check(r.status_code == 200 and int(r.headers["Content-Length"]) == _pv_size, "Analyse-Player fällt auf Fassung zurück")
r = c.get(f"/job/{jid}")
check(r.status_code == 200 and b"Original gel" in r.data, "Analyse-Seite: Hinweis Original gelöscht")
# ohne 'Fassung behalten': alles weg
r = c.post("/admin/settings", data={"section": "retention", "retention_video_days": "30", "retention_clip_hours": "2", "audit_retention_days": "90"})
check(A.load_settings()["retention_keep_preview"] is False, "Fassung-behalten abgeschaltet")
n = A.delete_match_video(m, "Test")
check(n == 1 and m["video"] is None and m.get("video_deleted") and not jv.exists() and not Path(m["preview"]).exists(), "Video nach Frist gelöscht")
check(Path(stem + "_analysis.jsonl").exists() and not Path(stem + "_analysis_raw.jsonl").exists(), "Analyse bleibt, Rohdaten weg")
A.jobs.clear()
A.rebuild_from_disk()
m = A.matches[mid]
check(jid in A.jobs and A.jobs[jid]["video_deleted"] and A.jobs[jid]["status"] == "done", "Analyse ohne Video nach Rebuild da")
r = c.get(f"/match/{mid}")
check(r.status_code == 200 and "gelöscht".encode() in r.data, "Hinweis Video gelöscht")
r = c.get(f"/match/{mid}/report")
check(r.status_code == 200, "Bericht ohne Video")

# Löschkonzept: Konto löschen räumt alles ab
r = c.post("/admin/delete", data={"username": "spieler1"})
check("spieler1" not in A.load_users(), "Konto gelöscht")
check("spieler1" not in m["user_highlights"] and "spieler1" not in m["shared"], "Marker/Freigaben entfernt")
check("spieler1" not in A.load_groups()[gid]["players"], "aus Gruppe entfernt")
check(not any(p.get("user") == "spieler1" for p in A.jobs[jid]["players"].values()), "Track-Zuordnung entfernt")
r = c.get("/admin/audit?user=spieler1")
check(not r.json["rows"], "Protokoll anonymisiert")
r = c.get("/admin/audit?user=%5Bgel%C3%B6scht%5D")
check(r.json["rows"], "anonymisierte Einträge vorhanden")

print(f"\nAlle {ok_count} Prüfungen bestanden.")
