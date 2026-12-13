"""Wiedergabe-Fassung: leichtes 1080p-H.264 je Spielvideo fürs Abspielen im Browser.

4K-Originale (50–100 Mbit/s, oft HEVC) laufen im Browser nur mit Glück flüssig. Nach Upload/
Import wird deshalb im Hintergrund eine kleine Fassung erzeugt (VAAPI auf der Intel-GPU, sonst
CPU/x264), die der Player bekommt. Analyse, Clips und Standbilder nutzen weiter das Original;
Admins können im Player auf das Original umschalten. Die Aufbewahrungsfrist kann das Original
löschen und die Wiedergabe-Fassung behalten — das Spiel bleibt dann anschaubar.
"""
import json
import os
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path

from core import DATA, load_settings

def vaapi_devices():
    """Render-Nodes für VAAPI: VAAPI_DEVICE aus .env (eine oder mehrere, Komma), sonst alle
    /dev/dri/renderD*. Je Gerät läuft eine Umwandlung parallel."""
    env = os.environ.get("VAAPI_DEVICE", "").strip()
    if env:
        return [d for d in env.split(",") if d.strip()]
    return sorted(str(p) for p in Path("/dev/dri").glob("renderD*")) if Path("/dev/dri").exists() else []


VAAPI_DEVICES = vaapi_devices()
STATE = {}          # mid -> {"status": queued|running|done|error|skipped, "pct", "encoder", "error", "seconds"}
_q = queue.Queue()
_lock = threading.Lock()
_save = None        # wird von persist gesetzt (save_match_meta), vermeidet Import-Zyklus
_audit = None


def bind(save_match_meta, audit):
    global _save, _audit
    _save, _audit = save_match_meta, audit


def preview_path(video):
    return Path(str(Path(video).with_suffix("")) + "_preview.mp4")


def has_preview(m):
    p = m.get("preview")
    return bool(p) and Path(p).exists()


def playback_source(m, want_orig=False):
    """Welche Datei der Player bekommt: Wiedergabe-Fassung, außer Original gewünscht (Admin)."""
    if want_orig and m.get("video") and Path(m["video"]).exists():
        return m["video"]
    if has_preview(m):
        return m["preview"]
    return m.get("video")


def _probe(path):
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=codec_name,height,bit_rate:format=bit_rate,duration", "-of", "json", str(path)],
                           text=True, capture_output=True, timeout=60)
        d = json.loads(r.stdout or "{}")
        st = (d.get("streams") or [{}])[0]
        fmt = d.get("format") or {}
        return {"codec": st.get("codec_name"), "height": int(st.get("height") or 0),
                "bitrate": int(st.get("bit_rate") or fmt.get("bit_rate") or 0),
                "duration": float(fmt.get("duration") or 0)}
    except Exception:
        return {"codec": None, "height": 0, "bitrate": 0, "duration": 0.0}


def _needs_preview(info, height, mbit):
    """Kleine H.264-Videos brauchen keine eigene Fassung."""
    return not (info["codec"] == "h264" and 0 < info["height"] <= height
                and 0 < info["bitrate"] <= mbit * 1e6 * 1.5)


def _cmd(src, dst, height, mbit, mode, device):
    br, mx, bs = f"{mbit:g}M", f"{mbit * 1.3:g}M", f"{mbit * 2:g}M"
    common_out = ["-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", "-progress", "pipe:1", "-nostats", str(dst)]
    if mode == "vaapi":                   # Decode + Scale + Encode komplett auf der GPU
        return ["ffmpeg", "-y", "-loglevel", "error", "-hwaccel", "vaapi", "-hwaccel_device", device,
                "-hwaccel_output_format", "vaapi", "-i", str(src),
                "-vf", f"scale_vaapi=w=-2:h={height}:format=nv12", "-c:v", "h264_vaapi",
                "-b:v", br, "-maxrate", mx, "-bufsize", bs, "-g", "120"] + common_out
    if mode == "vaapi-upload":            # Decode auf CPU (z. B. 10-bit HEVC), Encode auf der GPU
        return ["ffmpeg", "-y", "-loglevel", "error", "-vaapi_device", device, "-i", str(src),
                "-vf", f"scale=-2:{height},format=nv12,hwupload", "-c:v", "h264_vaapi",
                "-b:v", br, "-maxrate", mx, "-bufsize", bs, "-g", "120"] + common_out
    return ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
            "-vf", f"scale=-2:{height}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-maxrate", mx, "-bufsize", bs, "-pix_fmt", "yuv420p", "-g", "120"] + common_out


def _run(cmd, st, duration):
    p = subprocess.Popen(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    for line in p.stdout:
        if line.startswith("out_time_us=") and duration > 0:
            try:
                st["pct"] = min(99.0, int(line.split("=")[1]) / 1e6 / duration * 100)
            except ValueError:
                pass
    err = (p.stderr.read() or "")[-800:]
    p.wait()
    return p.returncode, err


def _modes(encoder, device):
    if encoder == "cpu" or (encoder != "vaapi" and not (device and Path(device).exists())):
        return ["cpu"]
    if encoder == "vaapi":
        return ["vaapi", "vaapi-upload"]
    return ["vaapi", "vaapi-upload", "cpu"]           # auto


def build(m, device=None):
    """Wiedergabe-Fassung für ein Spiel erzeugen (synchron; läuft im Worker)."""
    if device is None:
        device = VAAPI_DEVICES[0] if VAAPI_DEVICES else ""
    s = load_settings()
    height, mbit, encoder = int(s.get("preview_height") or 1080), float(s.get("preview_mbit") or 6), s.get("preview_encoder") or "auto"
    src = m.get("video")
    st = STATE.setdefault(m["id"], {})
    if not src or not Path(src).exists():
        st.update(status="error", error="kein Video")
        return
    dst = preview_path(src)
    info = _probe(src)
    if not _needs_preview(info, height, mbit):
        st.update(status="skipped", pct=100.0)
        m["preview"] = None
        _save(m)
        return
    if info["height"]:
        height = min(height, info["height"])        # nie hochskalieren
    st.update(status="running", pct=0.0, started=time.time())
    duration = info["duration"] or ((m.get("total") or 0) / (m.get("fps") or 25.0))
    tmp = dst.with_suffix(".part.mp4")
    rc, err, used = 1, "", None
    for mode in _modes(encoder, device):
        st["encoder"] = used = mode
        st["device"] = device if mode != "cpu" else "cpu"
        rc, err = _run(_cmd(src, tmp, height, mbit, mode, device), st, duration)
        if rc == 0 and tmp.exists() and tmp.stat().st_size > 1000:
            break
        tmp.unlink(missing_ok=True)
    if rc != 0:
        st.update(status="error", error=err.strip()[-300:] or f"ffmpeg rc {rc}")
        return
    shutil.move(str(tmp), str(dst))
    m["preview"] = str(dst)
    m["preview_info"] = {"height": height, "mbit": mbit, "encoder": used, "device": st.get("device"), "bytes": dst.stat().st_size,
                         "seconds": round(time.time() - st["started"])}
    _save(m)
    st.update(status="done", pct=100.0, seconds=m["preview_info"]["seconds"])
    if _audit:
        _audit("preview_build", m["id"], f"{used}, {m['preview_info']['seconds']} s", user="system")


def enqueue(m, force=False):
    """Im Hintergrund erzeugen, wenn aktiviert und noch keine Fassung da (oder force)."""
    if not load_settings().get("preview_enabled", True) or not m.get("video"):
        return False
    with _lock:
        cur = STATE.get(m["id"], {}).get("status")
        if cur in ("queued", "running"):
            return False
        if has_preview(m) and not force:
            return False
        STATE[m["id"]] = {"status": "queued", "pct": 0.0}
    _q.put(m["id"])
    return True


def drop(m):
    """Beim Austausch des Videos: alte Fassung vergessen (Datei löscht delete_prefix)."""
    m.pop("preview", None)
    m.pop("preview_info", None)
    STATE.pop(m["id"], None)


def _worker(matches, device):
    while True:
        mid = _q.get()
        m = matches.get(mid)
        if not m:
            STATE.pop(mid, None)
            continue
        try:
            build(m, device)
        except Exception as e:
            STATE.setdefault(mid, {}).update(status="error", error=str(e))


def worker_plan():
    """Welche Worker laufen: je VAAPI-Gerät einer (parallel auf allen GPUs), bei CPU-Encoder
    nur einer (x264 nutzt ohnehin alle Kerne). Einstellung preview_workers: auto | Zahl."""
    s = load_settings()
    enc = s.get("preview_encoder") or "auto"
    devs = [] if enc == "cpu" else list(VAAPI_DEVICES)
    want = s.get("preview_workers") or "auto"
    if want != "auto":
        try:
            n = max(1, min(8, int(want)))
        except ValueError:
            n = len(devs) or 1
    else:
        n = len(devs) or 1
    if not devs:
        return [""] * (1 if enc != "vaapi" else n)
    return [devs[i % len(devs)] for i in range(n)]


WORKERS = []


def start(matches):
    """Worker starten (einer je GPU) und fehlende Fassungen aller Spiele nachholen (neueste zuerst)."""
    for p in DATA.glob("*_preview.part.mp4"):      # Reste abgebrochener Umwandlungen (Neustart)
        p.unlink(missing_ok=True)
    for dev in worker_plan():
        t = threading.Thread(target=_worker, args=(matches, dev), daemon=True)
        t.start()
        WORKERS.append(dev or "cpu")
    backfill(matches)


def backfill(matches):
    n = 0
    for m in sorted(matches.values(), key=lambda x: x.get("created", 0), reverse=True):
        if m.get("video") and Path(m["video"]).exists() and not has_preview(m) \
                and STATE.get(m["id"], {}).get("status") != "skipped":
            n += enqueue(m)
    return n


def status(m):
    st = dict(STATE.get(m["id"], {}))
    if not st and has_preview(m):
        st = {"status": "done", "pct": 100.0}
    return st
