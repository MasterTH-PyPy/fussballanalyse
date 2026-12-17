"""Persistenz: Spiel-/Analyse-Metadaten, Rebuild aus Datenbank+Dateien, Schema-Migrationen, Kamerabewegungs-Worker."""
import datetime
import json
import os
import queue
import shutil
import threading
import time
import uuid

from pathlib import Path

from core import DATA, NUM_GPUS, job_parts, jobs, load_settings, matches
from auth import GROUP_SHARES_FILE, _is_new_groups, edit_users, load_groups, load_users, load_vereine, save_vereine
from engine import _half_of, _merge_post, _refresh_actions, job_log, save_job_meta, video_meta
import motion as motion_mod   # noqa: E402  (Projektroot, sys.path in core)
import store   # noqa: E402  (Projektroot, sys.path in core)

# ── Persistenz / Aufräumen ───────────────────────────────────────────────────
def delete_prefix(prefix):
    for p in DATA.glob(prefix + "_*"):
        try:
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink()
        except OSError:
            pass
    for t in ("matches", "jobs"):
        store.delete_row(t, prefix)


def save_match_meta(m):
    keys = ("id", "home", "away", "score", "date", "time", "note", "players_per_team",
            "team", "side_home", "filename", "fps", "total", "width", "height", "marks",
            "user_highlights", "topics", "owner", "shared", "shared_groups", "created", "team_colors",
            "calibration", "motion", "sketches", "verein",
            "show_analyses", "show_report", "sport", "video_deleted", "overlay",
            "preview", "preview_info", "orig_deleted")
    store.put_row("matches", m["id"], {k: m.get(k) for k in keys})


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
    # Spiele laden (Metadaten aus der DB, Videos/Dateien von der Platte)
    for mid, m in sorted(store.all_rows("matches").items(), key=lambda kv: kv[1].get("created") or 0):
        m["id"] = mid
        m.setdefault("marks", {})
        m.setdefault("user_highlights", {})
        m.setdefault("shared", [])
        if not isinstance(m.get("sketches"), dict):   # alt gespeichert als null -> Dict
            m["sketches"] = {}
        # alte Gruppen-Freigaben ([Besitzer, Gruppe]-Paare) verwerfen: nur gid-Strings behalten
        m["shared_groups"] = [g for g in (m.get("shared_groups") or []) if isinstance(g, str)]
        # Video-Pfad wiederfinden
        vids = sorted(q for q in DATA.glob(mid + "_*") if q.suffix.lower() in
                      {".mp4", ".mkv", ".avi", ".mov", ".m4v"} and ".part." not in q.name)   # keine Teildateien
        pv = [q for q in vids if q.name.endswith("_preview.mp4")]
        orig = [q for q in vids if q not in pv]
        m["preview"] = str(pv[0]) if pv else None
        # Original zuerst; ist nur noch die Wiedergabe-Fassung da (Frist), ist sie das Video
        m["video"] = str(orig[0]) if orig else (str(pv[0]) if pv else None)
        if not orig and pv and not m.get("orig_deleted"):
            m["orig_deleted"] = {"when": "?", "reason": "Original nicht mehr vorhanden"}
        matches[mid] = m
    # Analysen laden (Hardlink-Videos <jid>_name mit Highlights) — plus Analysen,
    # deren Video schon gelöscht wurde (Aufbewahrungsfrist): die hängen nur noch an
    # <jid>_<name>_job.json und behalten ihre Ergebnisse (Heatmaps, Highlights).
    VIDEO_EXT = {".mp4", ".mkv", ".avi", ".mov", ".m4v"}
    rows = store.all_rows("jobs")
    entries = []
    for p in sorted(DATA.iterdir()):          # Hardlink-Videos (auch ohne DB-Zeile: alte Läufe)
        if p.is_file() and "_" in p.name and p.suffix.lower() in VIDEO_EXT and ".part." not in p.name:
            entries.append((p, False))
    seen = {p.name.split("_", 1)[0] for p, _ in entries}
    for jid0, jm0 in rows.items():            # DB-Zeilen ohne Video (Aufbewahrungsfrist)
        fn0 = jm0.get("filename") or ""
        if jid0 not in seen and fn0:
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
        jm, mk = (rows.get(jid) or {}), _read(stem + "_marks.json")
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
            "post": {}, "players": jm.get("players") or {}, "video_deleted": gone,
            "rejected": jm.get("rejected") or {}, "parts": parts_meta, "streams": jm.get("streams"),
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
SCHEMA_VERSION = 4
META_FILE = DATA / "meta.json"       # Alt: Schema-Version lag in meta.json, jetzt in kv


def _schema_version():
    v = store.kv_get("schema")
    if v is not None:
        return int(v)
    if META_FILE.exists():            # einmalig aus meta.json übernehmen
        try:
            v = int(json.loads(META_FILE.read_text(encoding="utf-8")).get("schema", 1))
        except Exception:
            v = 1
        store.kv_set("schema", v)
        META_FILE.rename(META_FILE.with_suffix(".json.imported"))
        return v
    return None                       # noch nie versioniert


def _set_schema(v):
    store.kv_set("schema", int(v))


def _retire_group_shares():
    """group_shares.json diente nur der Umstellung des alten Gruppenformats; sind die Gruppen
    im neuen Format, wird die Datei als *.imported beiseitegelegt."""
    if GROUP_SHARES_FILE.exists() and _is_new_groups(load_groups()):
        GROUP_SHARES_FILE.rename(GROUP_SHARES_FILE.with_suffix(".json.imported"))


def _backup_data(tag):
    import datetime
    bdir = DATA / "backups" / f"{tag}-{datetime.datetime.now():%Y%m%d-%H%M%S}"
    bdir.mkdir(parents=True, exist_ok=True)
    for p in DATA.glob("*.json"):
        try:
            shutil.copy2(p, bdir / p.name)
        except OSError:
            pass
    try:
        store.backup_to(bdir)
    except Exception as e:
        print(f"[Backup] DB-Sicherung fehlgeschlagen: {e}")
    return bdir


def _migrate_v2_users_trainers():
    """Nutzer: Einzel-Feld 'trainer' -> Liste 'trainers'."""
    with edit_users() as u:
        for rec in u.values():
            if isinstance(rec, dict) and "trainer" in rec and "trainers" not in rec:
                t = rec.pop("trainer")
                rec["trainers"] = [t] if t else []


def _migrate_v4_analyst():
    """Neue Rolle 'analyst' (Analysen starten, kalibrieren). Bestehende Trainer konnten das
    bisher; sie bekommen die Rolle einmalig dazu, damit sich für sie nichts ändert — der
    Admin nimmt sie denen weg, die nur Trainer sein sollen."""
    with edit_users() as users:
        for rec in users.values():
            roles = rec.get("roles") if isinstance(rec.get("roles"), list) else ([rec["role"]] if rec.get("role") else [])
            if "trainer" in roles and "analyst" not in roles:
                rec["roles"] = roles + ["analyst"]
                rec.pop("role", None)


def _migrate_v3_vereine():
    """Mandantenfähigkeit: einen Default-Verein anlegen und alle bestehenden
    Nutzer + Spiele diesem zuordnen (Namen später änderbar)."""
    vereine = load_vereine()
    if vereine:
        vid = next(iter(vereine))
    else:
        vid = uuid.uuid4().hex[:12]
        save_vereine({vid: {"name": "SKV Büttelborn"}})
    with edit_users() as u:
        for rec in u.values():
            if isinstance(rec, dict) and not rec.get("verein"):
                rec["verein"] = vid
    with store.edit("matches") as ms:
        for mj in ms.values():
            if not mj.get("verein"):
                mj["verein"] = vid


def run_migrations():
    cur = _schema_version()
    fresh = cur is None and not load_users()
    cur = cur or 1                    # Daten ohne Version: vor Einführung der Versionierung
    _retire_group_shares()
    if fresh or cur >= SCHEMA_VERSION:
        _set_schema(SCHEMA_VERSION)    # Neuinstallation bzw. schon aktuell: nur markieren
        return
    backup = _backup_data("pre-migrate")
    if cur < 2:
        _migrate_v2_users_trainers()
    if cur < 3:
        _migrate_v3_vereine()
    if cur < 4:
        _migrate_v4_analyst()
    _set_schema(SCHEMA_VERSION)
    print(f"[Migration] Schema {cur} -> {SCHEMA_VERSION} (Backup: {backup})")


# ── Admin: Detektions-Qualität (Basis für den späteren Ball-Labeling-Loop) ─────
def _analysis_files(job):
    """JSONL-Dateien einer Analyse (eine, h1/h2 bei alten Halbzeit-Läufen, s1..sN bei Segmenten)."""
    stem = str(Path(job["video"]).with_suffix(""))
    files = [stem + pt["suf"] + "_analysis.jsonl" for pt in job_parts(job)]
    return stem, [f for f in files if Path(f).exists()]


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


def match_overlay(m):
    """Einblendungsmaske des Spiels (Kamerasystem), sonst der Standard aus den Einstellungen."""
    ov = m.get("overlay") or load_settings().get("motion_overlay") or "alle"
    return ov if ov in motion_mod.OVERLAYS else "alle"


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
    res = motion_mod.estimate(job["video"], recs, work_width=work_width, progress=progress,
                              reference_t=(m.get("calibration") or {}).get("ref_t"), overlay=match_overlay(m))
    path = Path(_motion_path(job))
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(res), encoding="utf-8")
    tmp.replace(path)
    _MOTION_CACHE.pop(_motion_path(job), None)
    q = sorted(v for v in res["quality"].values() if v >= 0)
    med = q[len(q) // 2] if q else 0
    m["motion"] = {"ref_f": res["ref_f"], "frames": len(res["frames"]),
                   "median_inliers": int(med),
                   "method": res.get("method"), "overlay": res.get("overlay"),
                   "direct_frames": res.get("direct_frames", 0),
                   "fallback_frames": res.get("fallback_frames", 0),
                   "lost_frames": res.get("lost_frames", 0),
                   "fps": res["fps"], "work_width": work_width,
                   "created": datetime.datetime.now().strftime("%Y-%m-%d %H:%M")}
    save_match_meta(m)
    if (m.get("calibration") or {}).get("H_img2pitch") and job.get("status") == "done":
        try:
            stem, _ = _analysis_files(job)
            _refresh_actions(job, stem, job_parts(job))
        except Exception as exc:
            job_log(job, f"[Aktionen] Aktualisierung nach Kamera-Ausgleich fehlgeschlagen: {exc}")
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


class MotionCancelled(Exception):
    pass


def cancel_motion(mid):
    """Laufenden oder wartenden Kamera-Ausgleich abbrechen. True, wenn etwas zu stoppen war."""
    prog = _MOTION_PROGRESS.get(mid)
    if not prog or prog.get("state") not in ("queued", "running"):
        return False
    prog["cancel"] = True
    return True


def _motion_worker(mid):
    m = matches.get(mid)
    prog = _MOTION_PROGRESS.get(mid)
    if not m or prog is None:
        return
    if prog.get("cancel"):                 # schon in der Warteschlange abgebrochen
        prog.update(state="idle" if m.get("motion") else "error", error="Abgebrochen.")
        _MOTION_PROGRESS.pop(mid, None)
        return
    prog["state"] = "running"

    def cb(i, n):
        prog["done"], prog["total"] = i, n
        if prog.get("cancel"):             # wird alle 50 Bilder geprüft
            raise MotionCancelled()

    try:
        info = _run_motion(m, progress=cb)
        prog.update(state="done", info=info, done=prog.get("total", 1) or 1,
                    total=prog.get("total", 1) or 1)
    except MotionCancelled:
        # nichts gespeichert: der bisherige Ausgleich (falls vorhanden) bleibt gültig
        _MOTION_PROGRESS.pop(mid, None)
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

def _save_players(job):
    save_job_meta(job)
