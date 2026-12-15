"""Pylonen/Bodenmarker im Standbild finden — als Einrast- und Vorschlagspunkte für die
Feldkalibrierung. Gesucht werden kleine, kräftig gefärbte Flecken (orange, rot, gelb, pink,
blau), die von Rasen umgeben sind. Geliefert wird der Bodenpunkt (unten Mitte des Flecks).

Das ist bewusst nur ein Kandidatenfinder: Trikots, Bälle oder Werbebanden können auch
auftauchen. Welche Kandidaten Referenzpunkte sind, entscheidet die Kalibrierung (Abstand zur
erwarteten Position) bzw. der Nutzer."""
import cv2
import numpy as np

SAT, VAL = 95, 95        # Mindest-Sättigung/-Helligkeit eines Markers (ferne Hütchen sind blasser)
COLORS = (("rot", 0, 8), ("orange", 8, 22), ("gelb", 22, 34), ("blau", 95, 130), ("pink", 140, 170), ("rot", 170, 181))


def detect(img, max_markers=120):
    """img: BGR. -> [{"x","y","color","w","h"}] in Bildpixeln, größte Sättigung zuerst."""
    h, w = img.shape[:2]
    scale = w / 1920.0
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    grass = ((H >= 35) & (H <= 90) & (S >= 40) & (V >= 40)).astype(np.uint8)
    cand = np.zeros((h, w), np.uint8)
    for _, lo, hi in COLORS:
        cand |= ((H >= lo) & (H < hi) & (S >= SAT) & (V >= VAL)).astype(np.uint8)
    # Neongelb liegt im Farbton am Rasen, ist aber viel heller
    cand |= ((H >= 34) & (H < 45) & (S >= 120) & (V >= 190)).astype(np.uint8)
    grass[cand > 0] = 0
    # flache Scheiben in der Ferne sind nur 2-3 Pixel hoch: waagrecht schließen statt öffnen
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(cand, 8)
    # Rasenanteil in der Umgebung über ein Integralbild (schnell für viele Kandidaten)
    integ = cv2.integral(grass)
    amin, amax = max(5, 4 * scale * scale), 2600 * scale * scale
    maxdim = 0.035 * w
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if not (amin <= area <= amax) or max(bw, bh) > maxdim:
            continue
        # Hütchen sind oft flache Scheiben (breit, niedrig); hohe schmale Flecken und lange
        # Linienstücke sind keine
        if bw > 8 * bh or bh > 2.5 * bw or area < 0.3 * bw * bh:
            continue
        pad = int(max(bw, bh) * 1.5) + 4
        x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad)
        ring = (x1 - x0) * (y1 - y0) - bw * bh
        g = integ[y1, x1] - integ[y0, x1] - integ[y1, x0] + integ[y0, x0]
        if ring <= 0 or g / ring < 0.55:                              # nicht auf dem Rasen
            continue
        patch = hsv[y:y + bh, x:x + bw].reshape(-1, 3)
        sel = patch[(patch[:, 1] >= SAT) & (patch[:, 2] >= VAL)]
        if not len(sel):
            continue
        hue = int(np.median(sel[:, 0]))
        color = next((c for c, lo, hi in COLORS if lo <= hue < hi), "gelb" if 34 <= hue < 45 else "?")
        out.append({"x": round(x + bw / 2, 1), "y": round(float(y + bh), 1), "color": color,
                    "w": int(bw), "h": int(bh), "_s": float(sel[:, 1].mean()) * area ** 0.5})
    out.sort(key=lambda m: -m["_s"])
    for m in out:
        m.pop("_s")
    return out[:max_markers]


def suggest(markers, H_pitch2img, wanted, img_w, tol_frac=0.02):
    """Offene Referenzpunkte (Name -> Feldkoordinate) auf erkannte Marker legen: projizierte
    Position, nächster Marker innerhalb der Toleranz; jeder Marker höchstens einmal, und nur
    wenn die Zuordnung eindeutig ist (zweitnächster deutlich weiter weg)."""
    Hm = np.asarray(H_pitch2img, float).reshape(3, 3)
    tol = tol_frac * img_w
    pts = np.array([[m["x"], m["y"]] for m in markers], float).reshape(-1, 2)
    pairs = []
    for name, (X, Y) in wanted.items():
        v = Hm @ np.array([X, Y, 1.0])
        if abs(v[2]) < 1e-9 or not len(pts):
            continue
        px, py = v[0] / v[2], v[1] / v[2]
        d = np.hypot(pts[:, 0] - px, pts[:, 1] - py)
        order = np.argsort(d)
        best = int(order[0])
        if d[best] > tol or (len(order) > 1 and d[order[1]] < 1.6 * d[best] + 3):
            continue
        pairs.append((float(d[best]), name, best))
    used, res = set(), {}
    for dist, name, idx in sorted(pairs):
        if idx in used:
            continue
        used.add(idx)
        res[name] = {"x": markers[idx]["x"], "y": markers[idx]["y"], "color": markers[idx]["color"],
                     "dist_px": round(dist, 1)}
    return res
