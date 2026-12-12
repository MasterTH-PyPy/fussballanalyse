"""Spielbericht: Intensität, Momentum, Heatmaps, Laufleistung, Qualität."""
import json

from flask import abort, render_template
from pathlib import Path

from core import app, matches, rgb_hex, sport_cfg
from auth import audit, can_analyze, can_view, require, sport_of_match
from persist import (_analysis_files, _load_motion, _motion_job, _motion_path, _nearest_frame, match_analyses)
from views_match import goal_team, job_quality
import calib as calib_mod   # noqa: E402  (Projektroot, sys.path in core)
import events as events_mod   # noqa: E402  (Projektroot, sys.path in core)
import metrics as metrics_mod   # noqa: E402  (Projektroot, sys.path in core)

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
