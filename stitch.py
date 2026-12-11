#!/usr/bin/env python3
"""
stitch.py — Track-Schnipsel zusammenführen (CPU-Nachlauf, keine GPU).

Problem: ByteTrack/BoT-SORT vergeben bei jeder Verdeckung, jedem kurzen
Detektionsaussetzer und jedem Kameraschwenk eine neue Track-ID. Ein Spieler
zerfällt so über ein Spiel in dutzende Fragmente (7.000+ IDs pro Spiel sind
normal). Alles, was darauf aufbaut — Team-Statistik, Minuten, Spieler-Namen,
Laufleistung — erbt dieses Rauschen.

Lösung: Fragmente nachträglich zusammenkleben, wenn
  * Track B kurz nach dem Ende von Track A beginnt (Zeitlücke ≤ gap_sec),
  * B dort beginnt, wo A (mit seiner letzten Bewegung fortgeschrieben) enden
    würde — erlaubter Abstand wächst mit der Lücke (ein Spieler läuft weiter),
  * die Trikotfarben beider Fragmente zusammenpassen (Lab-Distanz, siehe teams.py).

Greedy nach Kosten: beste Paare zuerst, jedes Fragment höchstens einen
Vorgänger und einen Nachfolger; Ketten A→B→C werden per Union-Find zu einer ID.

Die Positionen in der JSONL sind Fußpunkte [id, cx, feet_y] und die Farben
[id, r, g, b]. Distanzen werden auf die Bildbreite normiert, damit die
Schwellen für 1080p und 4K gleich bedeuten.

    python stitch.py spiel_analysis.jsonl            # schreibt *_stitch.json + neue JSONL
    python stitch.py spiel_analysis.jsonl --dry-run  # nur Statistik
"""

import argparse
import json
import statistics
from pathlib import Path

try:
    from teams import rgb_to_lab, lab_dist
except ImportError:                      # falls von woanders importiert
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from teams import rgb_to_lab, lab_dist

# ── Standard-Schwellen (an echten Jugendspielen kalibriert, 1080p, 30 fps) ───
# Durchgang 1: kurze Lücken, eng — Fragmente, die der Tracker direkt verloren hat.
GAP_SEC = 2.5         # max. Zeitlücke zwischen Ende A und Beginn B
BASE_DIST = 0.03      # Grundtoleranz (Anteil Bildbreite), auch bei Lücke 0
MAX_SPEED = 0.06      # zusätzliche Toleranz je Sekunde Lücke (Bildbreiten/s)
AMBIG_MARGIN = 0.06   # zweitbeste Alternative näher als das -> Fall ist mehrdeutig, nicht verbinden
# Durchgang 2: auf den schon zusammengeführten, längeren Ketten mit größerer Lücke —
# der Tracker-Puffer (2–3 s) sorgt dafür, dass echte Fortsetzungen meist erst nach
# 3–7 s als neue ID auftauchen. Nur substanzielle Ketten (>= PASS2_MIN_N Beobachtungen),
# damit Flacker-Fragmente keine Mehrdeutigkeit erzeugen.
PASS2_GAP_SEC = 8.0
PASS2_MAX_SPEED = 0.08
PASS2_AMBIG = 0.06
PASS2_MIN_N = 30
COLOR_MAX = 30.0      # max. Lab-Distanz der Median-Trikotfarben (sonst kein Match)
COLOR_MIN_OBS = 3     # ab so vielen Farbbeobachtungen zählt die Farbe
COST_MAX = 1.0        # Gesamtkosten, ab denen ein Paar verworfen wird
VEL_WINDOW = 0.6      # Sekunden am Track-Ende für die Geschwindigkeitsschätzung


def load(path):
    meta, frames = None, []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("type") == "meta":
                meta = d
            else:
                frames.append(d)
    frames.sort(key=lambda x: x.get("t", 0))
    return meta, frames


def build_tracks(frames):
    """id -> {t0,t1,f0,f1,pts:[(t,x,y)...],cols:[[r,g,b]...]} (pts nur Anfang/Ende-Fenster)."""
    tr = {}
    for fr in frames:
        t = fr.get("t", 0)
        for p in fr.get("p") or []:
            tid = int(p[0])
            if tid < 0:
                continue
            d = tr.get(tid)
            if d is None:
                d = tr[tid] = {"t0": t, "t1": t, "f0": fr.get("f", 0), "f1": fr.get("f", 0),
                               "pts": [], "n": 0, "cols": []}
            d["t1"], d["f1"] = t, fr.get("f", 0)
            d["n"] += 1
            d["pts"].append((t, float(p[1]), float(p[2])))
        for c in fr.get("c") or []:
            if len(c) >= 4 and int(c[0]) in tr:
                tr[int(c[0])]["cols"].append([c[1], c[2], c[3]])
    for d in tr.values():
        cols = d["cols"]
        if len(cols) >= COLOR_MIN_OBS:
            d["lab"] = rgb_to_lab([statistics.median(c[i] for c in cols) for i in range(3)])
        else:
            d["lab"] = None
        d["cols"] = None          # Speicher freigeben
    return tr


def _velocity(pts, window=VEL_WINDOW):
    """Mittlere Geschwindigkeit (px/s) über die letzten 'window' Sekunden eines Tracks."""
    if len(pts) < 2:
        return 0.0, 0.0
    t_end = pts[-1][0]
    seg = [p for p in pts if t_end - p[0] <= window]
    if len(seg) < 2:
        seg = pts[-2:]
    dt = seg[-1][0] - seg[0][0]
    if dt <= 0:
        return 0.0, 0.0
    return (seg[-1][1] - seg[0][1]) / dt, (seg[-1][2] - seg[0][2]) / dt


def find_merges(tracks, width, gap_sec=GAP_SEC, base_dist=BASE_DIST, max_speed=MAX_SPEED,
                color_max=COLOR_MAX, cost_max=COST_MAX):
    """Liste (cost, a, b): Track b setzt Track a fort."""
    w = float(width or 1920)
    ids = sorted(tracks, key=lambda k: tracks[k]["t0"])
    starts = [(tracks[k]["t0"], k) for k in ids]
    pairs = []
    import bisect
    start_times = [s[0] for s in starts]
    for a in ids:
        A = tracks[a]
        vx, vy = _velocity(A["pts"])
        # Extrapolation begrenzen: nicht schneller als max_speed (Bildbreiten/s)
        vmax = max_speed * w
        vn = (vx * vx + vy * vy) ** 0.5
        if vn > vmax:
            vx, vy = vx / vn * vmax, vy / vn * vmax
        ax, ay = A["pts"][-1][1], A["pts"][-1][2]
        lo = bisect.bisect_right(start_times, A["t1"])
        hi = bisect.bisect_right(start_times, A["t1"] + gap_sec)
        for _, b in starts[lo:hi]:
            if b == a:
                continue
            B = tracks[b]
            gap = B["t0"] - A["t1"]
            if gap <= 0:
                continue
            # vorhergesagte Position von A zum Start von B (gedämpfte Extrapolation)
            damp = min(1.0, 0.8 / max(gap, 0.2))
            px, py = ax + vx * gap * damp, ay + vy * gap * damp
            bx, by = B["pts"][0][1], B["pts"][0][2]
            dist = ((px - bx) ** 2 + (py - by) ** 2) ** 0.5 / w
            allowed = base_dist + max_speed * gap
            if dist > allowed:
                continue
            ccost = 0.0
            if A["lab"] is not None and B["lab"] is not None:
                cd = lab_dist(A["lab"], B["lab"])
                if cd > color_max:
                    continue
                ccost = cd / color_max
            cost = 0.55 * (dist / allowed) + 0.25 * (gap / gap_sec) + 0.20 * ccost
            if cost <= cost_max:
                pairs.append((cost, a, b))
    pairs.sort()
    return pairs


def resolve(pairs, tracks, ambig_margin=AMBIG_MARGIN):
    """Greedy + Union-Find -> Mapping alte ID -> neue ID (kleinste ID der Kette).

    Mehrdeutige Fälle werden NICHT verbunden: Hat ein Fragment zwei fast gleich
    gute Nachfolger (oder ein Nachfolger zwei fast gleich gute Vorgänger), ist
    das meist ein Zweikampf/Überkreuzen — lieber zwei kurze, saubere Tracks als
    eine lange falsche Kette."""
    nxt, prv = {}, {}
    by_a, by_b = {}, {}
    for cost, a, b in pairs:
        by_a.setdefault(a, []).append((cost, b))
        by_b.setdefault(b, []).append((cost, a))
    for cost, a, b in pairs:
        if a in nxt or b in prv:
            continue
        # zweitbeste noch freie Alternative auf beiden Seiten prüfen
        alt_a = next((c for c, bb in by_a[a] if bb != b and bb not in prv), None)
        alt_b = next((c for c, aa in by_b[b] if aa != a and aa not in nxt), None)
        if (alt_a is not None and alt_a - cost < ambig_margin) or \
           (alt_b is not None and alt_b - cost < ambig_margin):
            continue
        nxt[a], prv[b] = b, a
    parent = {k: k for k in tracks}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in nxt.items():
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    mapping = {k: find(k) for k in tracks}
    return mapping, len(nxt)


def merge_tracks(tracks, mapping):
    """Ketten aus Durchgang 1 zu neuen (längeren) Tracks zusammenfassen — Eingabe
    für Durchgang 2. Farbe = Median der Kettenglieder."""
    agg = {}
    for k in sorted(tracks, key=lambda k: tracks[k]["t0"]):
        d = tracks[k]
        r = mapping.get(k, k)
        a = agg.get(r)
        if a is None:
            agg[r] = {"t0": d["t0"], "t1": d["t1"], "f0": d["f0"], "f1": d["f1"], "pts": list(d["pts"]),
                      "n": d["n"], "lab": d["lab"], "cols": None, "_labs": [d["lab"]] if d["lab"] else []}
        else:
            a["t1"] = max(a["t1"], d["t1"])
            a["f1"] = max(a["f1"], d["f1"])
            a["pts"] += d["pts"]
            a["n"] += d["n"]
            if d["lab"]:
                a["_labs"].append(d["lab"])
    for a in agg.values():
        a["pts"].sort()
        if a["_labs"]:
            a["lab"] = tuple(statistics.median(l[i] for l in a["_labs"]) for i in range(3))
        del a["_labs"]
    return agg


def stitch_two_pass(tracks, width, gap_sec=GAP_SEC, base_dist=BASE_DIST, max_speed=MAX_SPEED,
                    color_max=COLOR_MAX, ambig=AMBIG_MARGIN,
                    gap2=PASS2_GAP_SEC, speed2=PASS2_MAX_SPEED, ambig2=PASS2_AMBIG, min_n2=PASS2_MIN_N):
    """Mapping alte ID -> neue ID über beide Durchgänge; gibt (mapping, merges1, merges2)."""
    pairs = find_merges(tracks, width, gap_sec, base_dist, max_speed, color_max)
    m1, n1 = resolve(pairs, tracks, ambig)
    chains = merge_tracks(tracks, m1)
    big = {k: v for k, v in chains.items() if v["n"] >= min_n2}
    pairs2 = find_merges(big, width, gap2, base_dist, speed2, color_max)
    m2, n2 = resolve(pairs2, big, ambig2)
    final = {k: m2.get(m1.get(k, k), m1.get(k, k)) for k in tracks}
    return final, n1, n2


def apply_mapping(frames, mapping):
    """IDs in 'p' und 'c' umschreiben. Kollisionen (zwei Tracks im selben Frame
    auf dieselbe neue ID) behalten die Original-ID des zweiten."""
    changed = 0
    for fr in frames:
        seen = set()
        newp = []
        remap = {}
        for p in fr.get("p") or []:
            old = int(p[0])
            new = mapping.get(old, old)
            if new in seen:
                new = old
            seen.add(new)
            remap[old] = new
            if new != old:
                changed += 1
            newp.append([new] + list(p[1:]))
        fr["p"] = newp
        if fr.get("c"):
            fr["c"] = [[remap.get(int(c[0]), int(c[0]))] + list(c[1:]) for c in fr["c"]]
    return changed


def stats(tracks, mapping=None):
    if mapping:
        agg = {}
        for k, d in tracks.items():
            r = mapping.get(k, k)
            a = agg.setdefault(r, {"t0": d["t0"], "t1": d["t1"], "n": 0})
            a["t0"], a["t1"] = min(a["t0"], d["t0"]), max(a["t1"], d["t1"])
            a["n"] += d["n"]
        tr = agg
    else:
        tr = tracks
    durs = sorted(d["t1"] - d["t0"] for d in tr.values())
    tot = sum(d["n"] for d in tr.values()) or 1
    return {
        "tracks": len(tr),
        "median_sec": round(statistics.median(durs), 1) if durs else 0,
        "over_30s": sum(1 for x in durs if x >= 30),
        "over_5min": sum(1 for x in durs if x >= 300),
        # Anteil aller Spieler-Detektionen, die in Tracks >= 30 s / >= 2 min liegen —
        # das ist die Messgröße, die für Namen/Statistik zählt (nicht die Track-Anzahl)
        "pct_in_30s": round(100 * sum(d["n"] for d in tr.values() if d["t1"] - d["t0"] >= 30) / tot),
        "pct_in_2min": round(100 * sum(d["n"] for d in tr.values() if d["t1"] - d["t0"] >= 120) / tot),
    }


def run(path, out_path=None, gap_sec=GAP_SEC, base_dist=BASE_DIST, max_speed=MAX_SPEED,
        color_max=COLOR_MAX, dry_run=False, id_offset=0):
    meta, frames = load(path)
    width = (meta or {}).get("width") or 1920
    tracks = build_tracks(frames)
    before = stats(tracks)
    mapping, n1, n2 = stitch_two_pass(tracks, width, gap_sec, base_dist, max_speed, color_max)
    merges = n1 + n2
    after = stats(tracks, mapping)
    res = {"before": before, "after": after, "merges": merges, "merges_pass1": n1, "merges_pass2": n2,
           "params": {"gap_sec": gap_sec, "base_dist": base_dist, "max_speed": max_speed,
                      "color_max": color_max, "gap2": PASS2_GAP_SEC, "speed2": PASS2_MAX_SPEED}}
    if dry_run:
        return res, meta, frames
    if id_offset:
        # Halbzeit-Dateien beginnen beide bei ID 1 -> HZ2 verschieben, sonst kollidieren
        # Team-Zuordnung, Spieler-Namen und Overlay zwischen den Halbzeiten
        mapping = {k: v + id_offset for k, v in mapping.items()}
    apply_mapping(frames, mapping)
    res["mapping"] = {str(k): v for k, v in mapping.items() if k != v}
    res["id_offset"] = id_offset
    out = out_path or path
    with open(out, "w", encoding="utf-8") as f:
        if meta is not None:
            meta = dict(meta)
            meta["stitched"] = True
            f.write(json.dumps(meta) + "\n")
        for fr in frames:
            f.write(json.dumps(fr) + "\n")
    return res, meta, frames


def main():
    ap = argparse.ArgumentParser(description="Track-Fragmente zusammenführen")
    ap.add_argument("analysis", help="<video>_analysis.jsonl von tracker_core.py")
    ap.add_argument("--out", help="Ausgabedatei (Standard: Eingabe überschreiben)")
    ap.add_argument("--gap-sec", type=float, default=GAP_SEC)
    ap.add_argument("--max-speed", type=float, default=MAX_SPEED)
    ap.add_argument("--color-max", type=float, default=COLOR_MAX)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    res, _, _ = run(args.analysis, args.out, args.gap_sec, BASE_DIST, args.max_speed,
                    args.color_max, args.dry_run)
    b, a = res["before"], res["after"]
    print(f"[stitch] Tracks {b['tracks']} -> {a['tracks']}  ({res['merges']} Verbindungen)  "
          f"| Median {b['median_sec']}s -> {a['median_sec']}s "
          f"| >=30s: {b['over_30s']} -> {a['over_30s']} | >=5min: {b['over_5min']} -> {a['over_5min']}")
    if not args.dry_run:
        sp = Path(str(Path(args.analysis).with_suffix("")) + "_stitch.json")
        sp.write_text(json.dumps({k: v for k, v in res.items() if k != "mapping"}, indent=2),
                      encoding="utf-8")
        print(f"[Output] {sp}")


if __name__ == "__main__":
    main()
