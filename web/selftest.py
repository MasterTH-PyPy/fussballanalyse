"""GPU-Selbsttest: kurzer Referenzclip mit bekanntem Ergebnis, auf jeder GPU nachgerechnet.

Zweck: nach einem Rebuild des Containers (neue OpenVINO-/Ultralytics-Version, Treiber-Update)
sofort sehen, ob jede GPU noch läuft und ob die Erkennung noch dasselbe liefert wie zuvor.
Die Referenz ist ein ~20-s-Ausschnitt aus einer eigenen Analyse; beim Setzen wird er einmal
getrackt und das Ergebnis (Frames, Spieler je Frame, Ballquote) als Baseline gespeichert.
"""
import json
import subprocess
import threading
import time
from datetime import datetime

import cv2

from core import DATA, NUM_GPUS, ROOT, load_settings
import store                            # noqa: E402  (Projektroot, sys.path in core)

REF_DIR = DATA / "reference"
REF_VIDEO = REF_DIR / "ref.mp4"
REF_BASE = REF_DIR / "baseline.json"
REF_SEC = 20                            # Länge des Referenzclips
TOL_PLAYERS = 0.10                      # ±10 % Spieler je Frame
TOL_BALL = 0.15                         # ±15 Prozentpunkte Ballquote
TOL_FRAMES = 2
TIMEOUT_SEC = 20 * 60                   # inkl. evtl. OpenVINO-Export beim ersten Lauf

_LOCK = threading.Lock()
STATE = {"running": False, "step": "", "started": 0.0}
PARAM_KEYS = ("model", "imgsz", "fps_step", "tracker", "track_buffer", "ball_crop", "ball_model",
              "players_per_team")


def baseline():
    try:
        return json.loads(REF_BASE.read_text(encoding="utf-8"))
    except Exception:
        return None


def last_result():
    return store.kv_get("selftest")


def _stats(jsonl):
    """Frames, mittlere Spieler je Frame, Ballquote (%), Anzahl Track-IDs."""
    frames = players = ball = 0
    ids = set()
    with open(jsonl, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("type") == "meta" or "p" not in r:
                continue
            frames += 1
            players += len(r["p"])
            ball += 1 if r.get("b") else 0
            ids.update(p[0] for p in r["p"])
    return {"frames": frames,
            "players": round(players / frames, 2) if frames else 0.0,
            "ball_pct": round(100.0 * ball / frames, 1) if frames else 0.0,
            "tracks": len(ids)}


def _tracker_cmd(params, gpu, out):
    cmd = ["python", str(ROOT / "tracker_core.py"), "--video", str(REF_VIDEO),
           "--players-per-team", str(params.get("players_per_team") or 11),
           "--model", str(params.get("model") or "yolo26n.pt"), "--imgsz", str(params.get("imgsz") or 1280),
           "--fps-step", str(params.get("fps_step") or 2),
           "--tracker", str(params.get("tracker") or "bytetrack"),
           "--track-buffer-sec", str(params.get("track_buffer") or 2.0),
           "--gpu-id", str(gpu), "--no-preview", "--progress", "--out", str(out)]
    if params.get("ball_crop"):
        cmd.append("--ball-crop")
    if params.get("ball_model"):
        cmd += ["--ball-model", str(params["ball_model"])]
    if params.get('_bench_gmc') and params.get('tracker') == 'botsort':
        cmd.append('--gmc')
    return cmd


def _run_on_gpu(params, gpu):
    out = REF_DIR / f"selftest_gpu{gpu}.jsonl"
    out.unlink(missing_ok=True)
    t0 = time.time()
    try:
        r = subprocess.run(_tracker_cmd(params, gpu, out), cwd=str(DATA), text=True,
                           capture_output=True, timeout=TIMEOUT_SEC)
        rc, tail = r.returncode, (r.stdout or "")[-600:]
    except subprocess.TimeoutExpired:
        rc, tail = -1, f"Zeitüberschreitung nach {TIMEOUT_SEC // 60} min"
    res = {"gpu": gpu, "rc": rc, "seconds": round(time.time() - t0, 1), "log": tail.strip()}
    if rc == 0 and out.exists():
        res.update(_stats(out))
    return res


def _compare(res, base):
    """ok/Fehlertext je GPU-Lauf gegen die Baseline."""
    if res["rc"] != 0:
        return False, f"Tracker-Abbruch (rc {res['rc']})"
    if "frames" not in res:
        return False, "keine Ausgabe"
    if abs(res["frames"] - base["frames"]) > TOL_FRAMES:
        return False, f"Frames {res['frames']} statt {base['frames']}"
    if base["players"] and abs(res["players"] - base["players"]) / base["players"] > TOL_PLAYERS:
        return False, f"Spieler/Frame {res['players']} statt {base['players']} (>{TOL_PLAYERS:.0%})"
    if abs(res["ball_pct"] - base["ball_pct"]) > TOL_BALL * 100:
        return False, f"Ballquote {res['ball_pct']} % statt {base['ball_pct']} %"
    return True, ""


def set_reference(job, t0):
    """Referenzclip aus einer fertigen Analyse schneiden und Baseline auf GPU 0 berechnen.
    Läuft im Hintergrund; STATE zeigt den Fortschritt."""
    if not _LOCK.acquire(blocking=False):
        return False
    STATE.update(running=True, step="Clip schneiden", started=time.time())

    def work():
        try:
            REF_DIR.mkdir(exist_ok=True)
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{max(0.0, float(t0)):.2f}", "-i", str(job["video"]),
                   "-t", str(REF_SEC), "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                   str(REF_VIDEO)]
            r = subprocess.run(cmd, text=True, capture_output=True, timeout=600)
            if r.returncode != 0:
                raise RuntimeError("ffmpeg: " + (r.stderr or "")[-300:])
            cap = cv2.VideoCapture(str(REF_VIDEO))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            if n < 10:
                raise RuntimeError("Referenzclip leer — Zeitpunkt außerhalb des Videos?")
            params = {k: job.get(k) for k in PARAM_KEYS}
            STATE["step"] = "Baseline auf GPU 0 berechnen"
            res = _run_on_gpu(params, 0)
            if res["rc"] != 0 or not res.get("frames"):
                raise RuntimeError("Tracker fehlgeschlagen: " + res.get("log", "")[-300:])
            REF_BASE.write_text(json.dumps({
                "created": datetime.now().isoformat(timespec="seconds"),
                "source_job": job["id"], "source_t0": float(t0), "params": params,
                "frames": res["frames"], "players": res["players"], "ball_pct": res["ball_pct"],
                "tracks": res["tracks"], "seconds": res["seconds"]}, indent=1), encoding="utf-8")
            store.kv_set("selftest", {})         # altes Ergebnis passt nicht mehr zur neuen Baseline
            STATE["step"] = "fertig"
        except Exception as e:
            STATE["step"] = f"FEHLER: {e}"
        finally:
            STATE["running"] = False
            _LOCK.release()

    threading.Thread(target=work, daemon=True).start()
    return True


def run(trigger="manuell"):
    """Selbsttest auf allen GPUs im Hintergrund; Ergebnis in kv 'selftest'."""
    base = baseline()
    if not base or not REF_VIDEO.exists() or not _LOCK.acquire(blocking=False):
        return False
    STATE.update(running=True, step="läuft", started=time.time())

    def work():
        try:
            gpus = []
            for gpu in range(NUM_GPUS):
                STATE["step"] = f"GPU {gpu} von {NUM_GPUS}"
                res = _run_on_gpu(base["params"], gpu)
                ok, why = _compare(res, base)
                res.update(ok=ok, why=why)
                if ok:
                    res.pop("log", None)
                gpus.append(res)
            store.kv_set("selftest", {"ts": datetime.now().isoformat(timespec="seconds"), "trigger": trigger,
                                      "ok": all(g["ok"] for g in gpus), "gpus": gpus,
                                      "baseline_created": base.get("created")})
            STATE["step"] = "fertig"
        except Exception as e:
            store.kv_set("selftest", {"ts": datetime.now().isoformat(timespec="seconds"), "trigger": trigger,
                                      "ok": False, "gpus": [], "error": str(e)})
            STATE["step"] = f"FEHLER: {e}"
        finally:
            STATE["running"] = False
            _LOCK.release()

    threading.Thread(target=work, daemon=True).start()
    return True


def run_on_start():
    """Beim Start (nach Rebuild) automatisch, wenn eingestellt und eine Referenz existiert."""
    if load_settings().get("selftest_on_start") and baseline():
        run("Start")


def benchmark():
    base = baseline()
    with _LOCK:
        if STATE['running'] or not base or not REF_VIDEO.is_file() or NUM_GPUS < 1:
            return False
        STATE.update(running=True, step='KI-Testcenter', started=time.time())

    def work():
        rows = []
        report = dict(start=time.strftime('%Y-%m-%d %H:%M:%S'), rows=rows,
                      params=base['params'], reference=base.get('created'))
        try:
            for gpu in range(NUM_GPUS):
                for tracker, gmc in [('bytetrack', False), ('botsort', False), ('botsort', True)]:
                    label = tracker + (' + GMC' if gmc else '')
                    STATE['step'] = f'GPU {gpu}: {label}'
                    start = time.monotonic()
                    try:
                        result = _run_on_gpu(dict(base['params'], tracker=tracker, _bench_gmc=gmc), gpu)
                        row = dict(result, gpu=gpu, variant=label)
                        if not row.get('frames'):
                            row['error'] = row.get('error') or 'Keine Frames'
                    except Exception as exc:
                        row = dict(gpu=gpu, variant=label, error=str(exc))
                    row['elapsed'] = round(time.monotonic()-start, 2)
                    rows.append(row)
            store.kv_set('ki_reports', [report] + (store.kv_get('ki_reports') or [])[:19])
        finally:
            with _LOCK:
                STATE.update(running=False, step='')
    threading.Thread(target=work, daemon=True).start()
    return True
