#!/usr/bin/env python3
"""
quality.py — Wie gut trifft die Automatik das, was der Trainer markiert hat?

Die manuell gesetzten Marker (Tor, Chance, Parade, Ecke, …) sind die einzige
Ground Truth, die es im Vereinsalltag gibt. Dagegen werden gemessen:

  * Highlights  — automatische Highlight-Kandidaten (events.py)
                  Recall   = Anteil der Trainer-Szenen, die ein Kandidat trifft
                  Precision= Anteil der Kandidaten, die eine Trainer-Szene treffen
  * Schüsse     — erkannte Schüsse (actions.py) gegen Tor/Chance/Parade-Marker
  * Tore        — ob jedes markierte Tor einen Kandidaten hat

„Treffen" heißt: Marker liegt im Kandidaten-Fenster [start−tol, end+tol].
Marker mehrerer Nutzer zur selben Szene (gleicher Typ, < dedup_sec Abstand)
zählen einmal. Keine GPU, keine JSONL — nur die fertigen Ergebnisse. Damit
lässt sich jede Schwellen-/Modelländerung sofort an echten Spielen messen,
statt nach Gefühl zu tunen.
"""

TOL_SEC = 6.0          # Toleranz um ein Highlight-Fenster
SHOT_TOL_SEC = 5.0     # Toleranz Schuss <-> Marker
DEDUP_SEC = 4.0        # gleicher Typ innerhalb so vieler Sekunden = eine Szene
SHOT_TYPES = ("linkes Tor", "rechtes Tor", "Chance", "Parade", "Elfmeter", "7-Meter")
GOAL_TYPES = ("linkes Tor", "rechtes Tor")
IGNORE_TYPES = ("Sonstiges", "Timeout", "Zeitstrafe", "Gelbe Karte", "Rote Karte")


def dedup_markers(markers, dedup_sec=DEDUP_SEC):
    """[{t,type,user}] -> eine Szene je (Typ, Zeitcluster)."""
    out = []
    for mk in sorted(markers, key=lambda x: (x.get("type", ""), float(x.get("t", 0)))):
        t, typ = float(mk.get("t", 0)), mk.get("type", "")
        if typ in IGNORE_TYPES:
            continue
        if out and out[-1]["type"] == typ and t - out[-1]["t"] <= dedup_sec:
            out[-1]["n"] += 1
            continue
        out.append({"t": t, "type": typ, "n": 1})
    out.sort(key=lambda x: x["t"])
    return out


def _hit(t, hl, tol):
    s = float(hl.get("start", hl.get("peak", 0))) - tol
    e = float(hl.get("end", hl.get("peak", 0))) + tol
    return s <= t <= e


def evaluate(markers, highlights, actions, tol=TOL_SEC, shot_tol=SHOT_TOL_SEC):
    scenes = dedup_markers(markers)
    hls = [h for h in (highlights or []) if h.get("peak") is not None]
    shots = [a for a in (actions or []) if str(a.get("type", "")).startswith(("Schuss", "Torschuss"))]

    # Highlights: Szene getroffen? / Kandidat trifft Szene?
    hit_scene = [any(_hit(sc["t"], h, tol) for h in hls) for sc in scenes]
    hit_hl = [any(_hit(sc["t"], h, tol) for sc in scenes) for h in hls]
    n_sc, n_hl = len(scenes), len(hls)
    rec = sum(hit_scene) / n_sc if n_sc else None
    prec = sum(hit_hl) / n_hl if n_hl else None
    f1 = (2 * rec * prec / (rec + prec)) if (rec and prec) else (0.0 if (rec is not None and prec is not None) else None)

    # Schüsse
    shot_scenes = [sc for sc in scenes if sc["type"] in SHOT_TYPES]
    sh_hit_scene = [any(abs(float(a["t"]) - sc["t"]) <= shot_tol for a in shots) for sc in shot_scenes]
    sh_hit_auto = [any(abs(float(a["t"]) - sc["t"]) <= shot_tol for sc in shot_scenes) for a in shots]
    shot_rec = sum(sh_hit_scene) / len(shot_scenes) if shot_scenes else None
    shot_prec = sum(sh_hit_auto) / len(shots) if shots else None

    goals = [sc for sc in scenes if sc["type"] in GOAL_TYPES]
    goal_hit = [any(_hit(g["t"], h, tol) for h in hls) for g in goals]

    missed = [{"t": sc["t"], "type": sc["type"]} for sc, ok in zip(scenes, hit_scene) if not ok]
    false_hl = [{"t": float(h.get("peak", 0)), "type": h.get("type", "")}
                for h, ok in zip(hls, hit_hl) if not ok]

    def pct(x):
        return None if x is None else round(100 * x)

    return {
        "n_scenes": n_sc, "n_highlights": n_hl,
        "recall": pct(rec), "precision": pct(prec), "f1": pct(f1),
        "scenes_hit": sum(hit_scene), "highlights_hit": sum(hit_hl),
        "shots": {"n_scenes": len(shot_scenes), "n_auto": len(shots),
                  "recall": pct(shot_rec), "precision": pct(shot_prec)},
        "goals": {"n": len(goals), "hit": sum(goal_hit)},
        "missed": missed, "false_highlights": false_hl,
        "tol_sec": tol, "enough": n_sc >= 3,
    }


def aggregate(rows):
    """Mittelwerte über mehrere Auswertungen (nur die mit genug Markern)."""
    rows = [r for r in rows if r and r.get("enough")]
    if not rows:
        return None

    def mean(key, sub=None):
        vals = [(r[sub][key] if sub else r[key]) for r in rows]
        vals = [v for v in vals if v is not None]
        return round(sum(vals) / len(vals)) if vals else None

    return {"n": len(rows), "recall": mean("recall"), "precision": mean("precision"),
            "f1": mean("f1"), "shot_recall": mean("recall", "shots"),
            "shot_precision": mean("precision", "shots"),
            "goals": sum(r["goals"]["n"] for r in rows),
            "goals_hit": sum(r["goals"]["hit"] for r in rows)}


if __name__ == "__main__":
    import json
    import sys
    # quality.py <match.json> <highlights.json> [<actions.json>]
    m = json.loads(open(sys.argv[1], encoding="utf-8").read())
    hl = json.loads(open(sys.argv[2], encoding="utf-8").read()).get("highlights", [])
    ac = json.loads(open(sys.argv[3], encoding="utf-8").read()).get("actions", []) if len(sys.argv) > 3 else []
    markers = [{"t": h["t"], "type": h["type"], "user": u}
               for u, lst in (m.get("user_highlights") or {}).items() for h in lst]
    print(json.dumps(evaluate(markers, hl, ac), indent=2, ensure_ascii=False))
