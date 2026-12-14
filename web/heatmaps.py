"""Positionsdichte im Bericht und räumliche Prüfung der Schiri-Zuordnung."""
import base64
from collections import defaultdict

import cv2
import numpy as np

import calib


def density(points, bounds):
    """Erst ausschneiden, dann glätten. Karten sind jeweils relativ skaliert."""
    x0, y0, x1, y1 = bounds
    xy = np.asarray(points, dtype=float).reshape(-1, 2)
    valid = np.isfinite(xy).all(axis=1)
    valid &= ((xy >= (x0, y0)) & (xy <= (x1, y1))).all(axis=1)
    xy = xy[valid]
    result = dict(total=len(valid), used=len(xy), image=None)
    if not len(xy):
        return result
    grid, _, _ = np.histogram2d(xy[:, 1], xy[:, 0], bins=(90, 144),
                                range=((y0, y1), (x0, x1)))
    grid = cv2.GaussianBlur(grid, (0, 0), sigmaX=3.0, sigmaY=3.0)
    # Einzelne sehr lange Standzeiten sollen die restliche Karte nicht abdunkeln.
    peak = np.percentile(grid[grid > 0], 99)
    value = np.sqrt(np.clip(grid / peak, 0, 1))
    # BGR, von dunklem Blau über Türkis und Gelb bis Orange-Rot.
    palette = [(52, 33, 17), (119, 89, 15), (172, 201, 28),
               (95, 231, 253), (40, 77, 247)]
    pixels = np.stack([np.interp(value, np.linspace(0, 1, len(palette)), channel)
                       for channel in zip(*palette)], axis=2).astype(np.uint8)
    ok, raw = cv2.imencode(".png", pixels)
    if ok:
        result["image"] = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
    return result


def referee_stats(observations, length, width):
    """Pro Halbzeit. Ein Meter Toleranz für ungenaue Fußpunkte an der Linie."""
    tracks = defaultdict(list)
    inside = defaultdict(set)
    for f, tid, x, y in observations:
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        outside = not (-1 <= x <= length + 1 and -1 <= y <= width + 1)
        tracks[tid].append(outside)
        if 0 <= x <= length and 0 <= y <= width:
            inside[f].add(tid)
    return dict(total=len(tracks),
                outside=sum(sum(v) > len(v) / 2 for v in tracks.values()),
                multiple=sum(len(v) > 1 for v in inside.values()), frames=len(inside))


def build(halves, teams, motion, nearest, setup):
    """Projektion mit Kameraausgleich, optional mit Feldkalibrierung."""
    data = []
    quality = motion.get("quality") or {}
    if setup:
        _, _, anchor, length, width = setup
    for label, frames in halves:
        points = {"ball": [], "home": [], "away": []}
        refs = []
        skipped = interpolated = 0
        for f, ball, bi, players in frames:
            key = nearest(motion, f)
            if quality.get(str(key), quality.get(key, 1)) <= 0:
                skipped += 1
                continue
            matrix = motion["frames"][str(key)]
            items = []
            if ball and not bi:
                items.append(("ball", None, ball[0], ball[1]))
            elif ball:
                interpolated += 1
            for tid, x, y, *_ in players:
                side = teams.get(str(tid))
                if side in ("home", "away") or (setup and side == "ref"):
                    items.append((side, tid, x, y))
            for side, tid, x, y in items:
                d = matrix[6]*x + matrix[7]*y + matrix[8]
                if abs(d) < 1e-9:
                    continue
                xy = ((matrix[0]*x + matrix[1]*y + matrix[2])/d,
                      (matrix[3]*x + matrix[4]*y + matrix[5])/d)
                if side == "ref":
                    refs.append((f, tid, *xy))
                else:
                    points[side].append(xy)
        stats = None
        if setup:
            if refs:
                projected = calib.apply_h(anchor, [row[2:] for row in refs])
                stats = referee_stats(((row[0], row[1], *xy) for row, xy in zip(refs, projected)),
                                      length, width)
            points = {k: calib.apply_h(anchor, v) for k, v in points.items()}
        data.append(dict(label=label, points=points, refs=stats, skipped=skipped,
                         interpolated=interpolated))
    if not data:
        return None
    segments, circle = [], ""
    if setup:
        bounds = (0, 0, length, width)
        model = calib.pitch_model(length, width)
        segments = model["segments"]
        circle = " ".join(f"{x:.2f},{y:.2f}" for x, y in model["circle"])
    else:
        samples = [v for part in data for v in part["points"].values() if len(v)]
        if not samples:
            return None
        xy = np.vstack(samples)
        xy = xy[np.isfinite(xy).all(axis=1)]
        if not len(xy):
            return None
        lo, hi = np.percentile(xy, [2, 98], axis=0)
        pad = np.maximum(1, (hi - lo) * 0.06)
        bounds = (*lo - pad, *hi + pad)
    x0, y0, x1, y1 = bounds
    for part in data:
        part["maps"] = {k: density(v, bounds) for k, v in part.pop("points").items()}
    return dict(halves=data, pitch=bool(setup), segments=segments, circle=circle,
                vb=(x0, y0, x1-x0, y1-y0))
