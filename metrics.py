#!/usr/bin/env python3
"""
metrics.py — Laufleistung und Tempo in Metern (CPU-Nachlauf).

Erst mit Feldkalibrierung (calib.py) und Kamera-Ausgleich (motion.py) werden aus
Bildpixeln echte Feldkoordinaten. Daraus hier je Track (nach stitch.py = meist ein
Spieler über längere Zeit) und je Team:

  * Distanz (m), Dauer (s), Durchschnittstempo (km/h)
  * Spitzentempo (km/h, robust: 95. Perzentil der 1-s-Fenster, keine Ausreißer)
  * Sprints (Abschnitte ≥ 1 s über 20 km/h) und intensive Distanz (≥ 15 km/h)

Positionen werden vor dem Aufsummieren geglättet (gleitendes Mittel ~0,5 s),
sonst bläht das Detektions-Zittern die Distanz auf. Punkte außerhalb des Feldes
(+ Rand) werden ignoriert — das sind Trainer, Zuschauer oder Fehlprojektionen.

Nutzung über die Web-App (Bericht) oder:
    python metrics.py spiel_analysis.jsonl spiel_motion.json spiel_match.json
"""

import json
import math
import statistics
from pathlib import Path

import numpy as np

SMOOTH_SEC = 0.5        # Positionsglättung
SPEED_WIN_SEC = 1.0     # Fenster für Tempo
SPRINT_MS = 20 / 3.6    # 20 km/h
HI_MS = 15 / 3.6        # 15 km/h
SPRINT_MIN_SEC = 1.0
MIN_TRACK_SEC = 20.0    # kürzere Tracks fließen nicht in Team-/Spielerlisten ein
MAX_MS = 11.0           # schneller läuft niemand: darüber = Projektionsfehler, Schritt ignorieren
MARGIN_M = 4.0          # Toleranz außerhalb der Außenlinie


def _apply(H, x, y):
    den = H[6] * x + H[7] * y + H[8]
    if abs(den) < 1e-9:
        return None
    return ((H[0] * x + H[1] * y + H[2]) / den, (H[3] * x + H[4] * y + H[5]) / den)


def pitch_tracks(frames, M_of, H0, L, W, teams=None):
    """id -> Liste (t, X, Y) in Metern; M_of(f) liefert M_t (9 floats) oder None."""
    H0 = np.asarray(H0, float).reshape(3, 3)
    cache = {}
    out = {}
    for fr in frames:
        f = int(fr.get("f", 0))
        M = M_of(f)
        if M is None:
            H = H0
        else:
            key = id(M)
            H = cache.get(key)
            if H is None:
                H = H0 @ np.asarray(M, float).reshape(3, 3)
                cache = {key: H}       # nur den letzten merken (Frames kommen sortiert)
        Hf = H.flatten().tolist()
        t = fr.get("t", 0)
        for p in fr.get("p") or []:
            tid = int(p[0])
            if tid < 0:
                continue
            xy = _apply(Hf, float(p[1]), float(p[2]))
            if xy is None:
                continue
            X, Y = xy
            if not (-MARGIN_M <= X <= L + MARGIN_M and -MARGIN_M <= Y <= W + MARGIN_M):
                continue
            out.setdefault(tid, []).append((t, X, Y))
    return out


def _smooth(pts, win_sec):
    """Gleitendes Mittel über die Positionen (Zeitfenster)."""
    if len(pts) < 3:
        return pts
    ts = np.array([p[0] for p in pts])
    xs = np.array([p[1] for p in pts])
    ys = np.array([p[2] for p in pts])
    dt = np.median(np.diff(ts)) if len(ts) > 1 else 0.1
    k = max(1, int(round(win_sec / max(dt, 1e-3))))
    if k <= 1:
        return pts
    ker = np.ones(k) / k
    xs2 = np.convolve(xs, ker, mode="same")
    ys2 = np.convolve(ys, ker, mode="same")
    h = k // 2
    xs2[:h], xs2[-h:] = xs[:h], xs[-h:]      # Ränder nicht verzerren
    ys2[:h], ys2[-h:] = ys[:h], ys[-h:]
    return list(zip(ts.tolist(), xs2.tolist(), ys2.tolist()))


def track_metrics(pts):
    pts = _smooth(sorted(pts), SMOOTH_SEC)
    if len(pts) < 2:
        return None
    dist = 0.0
    speeds = []            # (t, v) pro Schritt
    hi_dist = 0.0
    for a, b in zip(pts, pts[1:]):
        dt = b[0] - a[0]
        if dt <= 0 or dt > 3.0:          # Lücke (Track pausiert) -> nicht als Weg zählen
            continue
        d = math.hypot(b[1] - a[1], b[2] - a[2])
        v = d / dt
        if v > MAX_MS:
            continue
        dist += d
        speeds.append((b[0], v))
        if v >= HI_MS:
            hi_dist += d
    if not speeds:
        return None
    # Tempo über 1-s-Fenster (robust gegen Einzelsprünge)
    ts = np.array([s[0] for s in speeds])
    vs = np.array([s[1] for s in speeds])
    win = []
    j = 0
    for i in range(len(ts)):
        while ts[i] - ts[j] > SPEED_WIN_SEC:
            j += 1
        win.append(float(vs[j:i + 1].mean()))
    win = np.array(win)
    top = float(np.percentile(win, 95)) if len(win) else 0.0
    # Sprints: zusammenhängend >= SPRINT_MS über >= SPRINT_MIN_SEC
    sprints, run_start = 0, None
    for i in range(len(win)):
        if win[i] >= SPRINT_MS:
            if run_start is None:
                run_start = ts[i]
        else:
            if run_start is not None and ts[i] - run_start >= SPRINT_MIN_SEC:
                sprints += 1
            run_start = None
    if run_start is not None and ts[-1] - run_start >= SPRINT_MIN_SEC:
        sprints += 1
    dur = pts[-1][0] - pts[0][0]
    return {
        "t0": round(pts[0][0], 1), "t1": round(pts[-1][0], 1),
        "duration_s": round(dur, 1), "distance_m": round(dist, 1),
        "avg_kmh": round(dist / dur * 3.6, 1) if dur > 0 else 0.0,
        "top_kmh": round(top * 3.6, 1), "sprints": sprints,
        "hi_distance_m": round(hi_dist, 1),
    }


def compute(frames, M_of, H0, L, W, teams=None, min_track_sec=MIN_TRACK_SEC):
    """Alle Metriken: je Track (nur ausreichend lange) + Team-Summen."""
    teams = teams or {}
    tr = pitch_tracks(frames, M_of, H0, L, W)
    per = {}
    for tid, pts in tr.items():
        m = track_metrics(pts)
        if not m or m["duration_s"] < min_track_sec:
            continue
        m["team"] = teams.get(str(tid), "unknown")
        per[str(tid)] = m
    team_sum = {}
    for tid, m in per.items():
        tm = m["team"]
        if tm not in ("home", "away"):
            continue
        s = team_sum.setdefault(tm, {"tracks": 0, "distance_m": 0.0, "hi_distance_m": 0.0,
                                     "sprints": 0, "top_kmh": 0.0, "minutes": 0.0})
        s["tracks"] += 1
        s["distance_m"] += m["distance_m"]
        s["hi_distance_m"] += m["hi_distance_m"]
        s["sprints"] += m["sprints"]
        s["top_kmh"] = max(s["top_kmh"], m["top_kmh"])
        s["minutes"] += m["duration_s"] / 60.0
    for s in team_sum.values():
        s["distance_m"] = round(s["distance_m"])
        s["hi_distance_m"] = round(s["hi_distance_m"])
        s["minutes"] = round(s["minutes"])
        # Distanz je getrackter Stunde = vergleichbar, auch wenn Tracks unterschiedlich lang sind
        s["km_per_hour"] = round(s["distance_m"] / 1000 / (s["minutes"] / 60), 1) if s["minutes"] else 0
    top = sorted(per.items(), key=lambda kv: -kv[1]["distance_m"])[:15]
    fastest = sorted(per.items(), key=lambda kv: -kv[1]["top_kmh"])[:10]
    return {"pitch": [L, W], "tracks": per, "teams": team_sum,
            "top_distance": [{"id": k, **v} for k, v in top],
            "fastest": [{"id": k, **v} for k, v in fastest],
            "n_tracks_used": len(per), "n_tracks_total": len(tr)}


# ── CLI (Dateien statt App-Objekte) ─────────────────────────────────────────
def _load_jsonl(path):
    frames = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            if d.get("type") != "meta":
                frames.append(d)
    frames.sort(key=lambda x: x.get("t", 0))
    return frames


if __name__ == "__main__":
    import sys
    import bisect
    import calib
    analysis, motion_path, match_path = sys.argv[1:4]
    frames = _load_jsonl(analysis)
    motion = json.loads(Path(motion_path).read_text(encoding="utf-8"))
    match = json.loads(Path(match_path).read_text(encoding="utf-8"))
    cal = match["calibration"]
    fps = motion.get("fps") or match.get("fps") or 25.0
    keys = sorted(int(k) for k in motion["frames"])

    def M_of(f):
        i = bisect.bisect_left(keys, f)
        k = keys[min(i, len(keys) - 1)]
        if i and abs(keys[i - 1] - f) < abs(k - f):
            k = keys[i - 1]
        return motion["frames"][str(k)]

    H0 = calib.anchor_img2pitch(cal["H_img2pitch"], M_of(int(round(cal["ref_t"] * fps))))
    L, W = cal["pitch"]
    teams = {}
    tp = Path(str(Path(analysis).with_suffix("")) + "_teams.json")
    if tp.exists():
        teams = json.loads(tp.read_text(encoding="utf-8")).get("tracks", {})
    res = compute(frames, M_of, H0, float(L), float(W), teams)
    out = Path(str(Path(analysis).with_suffix("")) + "_metrics.json")
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    for tm, s in res["teams"].items():
        print(f"{tm}: {s['distance_m']} m in {s['minutes']} getrackten Minuten, "
              f"{s['sprints']} Sprints, max {s['top_kmh']} km/h")
    print(f"[Output] {out}")
