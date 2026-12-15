#!/usr/bin/env python3
"""
calib.py — Feldkalibrierung (Homographie Bild <-> Feld).

Stufe 1 (manuell): Der Trainer ordnet in einem Standbild ein paar bekannte
Feldpunkte (Ecken, Mittelpunkt, Mittellinie) ihren realen Feldkoordinaten zu.
Daraus wird die Homographie berechnet, mit der sich Bildpunkte in Meter auf dem
Feld umrechnen lassen (für Draufsicht-Heatmaps, Laufwege, Formation).

Kein OpenCV nötig: Homographie per DLT/SVD mit numpy. Die spätere, automatische
Variante (Linien über mehrere Frames zu einem Mosaik registrieren) setzt auf
derselben Mathematik auf.
"""

import json
import numpy as np


def homography(src, dst):
    """3x3-Homographie, die src-Punkte (Nx2) auf dst-Punkte (Nx2) abbildet (DLT)."""
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    if len(src) < 4:
        raise ValueError("Mindestens 4 Punktpaare nötig.")
    A = []
    for (x, y), (X, Y) in zip(src, dst):
        A.append([-x, -y, -1, 0, 0, 0, x * X, y * X, X])
        A.append([0, 0, 0, -x, -y, -1, x * Y, y * Y, Y])
    A = np.asarray(A, float)
    _, _, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3)
    return H / H[2, 2] if abs(H[2, 2]) > 1e-12 else H


def apply_h(H, pts):
    """Homographie auf Punkte (Nx2) anwenden -> Nx2."""
    H = np.asarray(H, float)
    pts = np.asarray(pts, float).reshape(-1, 2)
    ones = np.ones((len(pts), 1))
    hom = np.hstack([pts, ones]) @ H.T
    hom[:, 2][np.abs(hom[:, 2]) < 1e-12] = 1e-12
    return hom[:, :2] / hom[:, 2:3]


def reproj_error(H, src, dst):
    """Mittlerer Reprojektionsfehler (in dst-Einheiten)."""
    proj = apply_h(H, src)
    return float(np.mean(np.linalg.norm(proj - np.asarray(dst, float), axis=1)))


def pitch_size(players_per_team):
    """Grobe Standardmaße (Länge, Breite) in Metern je Spielform."""
    return {11: (105.0, 68.0), 9: (75.0, 55.0), 7: (55.0, 37.0)}.get(
        int(players_per_team or 0), (100.0, 64.0))


def default_circle_radius(L, W):
    """Mittelkreis-Radius, wenn keiner eingetragen ist: 9,15 m auf dem Großfeld, sonst kleiner."""
    return min(9.15, W / 3)


def pitch_model(L, W, circle_radius=None):
    """Linien des Feldmodells als Segmente [[x1,y1,x2,y2],...] + Mittelkreis-Polygon.
    Ursprung in einer Ecke, x entlang Länge (0..L), y entlang Breite (0..W)."""
    segs = [
        [0, 0, L, 0], [L, 0, L, W], [L, W, 0, W], [0, W, 0, 0],   # Außenlinie
        [L / 2, 0, L / 2, W],                                      # Mittellinie
    ]
    r = float(circle_radius) if circle_radius else default_circle_radius(L, W)
    circle = [[L / 2 + r * np.cos(a), W / 2 + r * np.sin(a)]
              for a in np.linspace(0, 2 * np.pi, 48)]
    return {"segments": segs, "circle": circle}


def landmarks(L, W):
    """Benennbare Referenzpunkte (Name -> Feldkoordinate) zum Anklicken."""
    return {
        "Ecke oben-links": [0, 0], "Ecke oben-rechts": [L, 0],
        "Ecke unten-rechts": [L, W], "Ecke unten-links": [0, W],
        "Mittellinie oben": [L / 2, 0], "Mittellinie unten": [L / 2, W],
        "Mittelpunkt": [L / 2, W / 2],
        # Schnittpunkte Mittelkreis x Mittellinie: im Bild gut zu treffen und mitten im Feld
        "Mittelkreis oben": [L / 2, W / 2 - default_circle_radius(L, W)],
        "Mittelkreis unten": [L / 2, W / 2 + default_circle_radius(L, W)],
    }


def _m(x):
    return np.asarray(x, float).reshape(3, 3)


def anchor_img2pitch(H_cal, M_cal):
    """H0 = Bild(Referenzframe R0) -> Feld, aus der auf Frame t_cal gesetzten
    Kalibrierung (H_cal: Frame t_cal -> Feld) und M_cal (Frame t_cal -> R0).
    Gilt:  H0 · M_cal = H_cal  ->  H0 = H_cal · inv(M_cal)."""
    return _m(H_cal) @ np.linalg.inv(_m(M_cal))


def img2pitch_at(H0, M_t):
    """Bild(Frame t) -> Feld für einen beliebigen Frame:  H_t = H0 · M_t."""
    return _m(H0) @ _m(M_t)


def pitch2img_at(H0, M_t):
    """Feld -> Bild(Frame t): inv(H_t) = inv(M_t) · inv(H0).
    Damit lässt sich das Feldmodell auf jeden Frame 'mitgezogen' zeichnen."""
    return np.linalg.inv(_m(M_t)) @ np.linalg.inv(_m(H0))


def build(image_points, pitch_points, L, W):
    """Homographien (Bild->Feld und Feld->Bild) + Fehler aus Punktpaaren."""
    H_i2p = homography(image_points, pitch_points)
    H_p2i = homography(pitch_points, image_points)
    return {
        "H_img2pitch": H_i2p.tolist(), "H_pitch2img": H_p2i.tolist(),
        "error_m": round(reproj_error(H_i2p, image_points, pitch_points), 2),
        "pitch": [L, W], "model": pitch_model(L, W),
    }


if __name__ == "__main__":
    import sys
    data = json.loads(open(sys.argv[1]).read())
    res = build(data["image_points"], data["pitch_points"], *data["pitch"])
    print(json.dumps({k: res[k] for k in ("error_m", "pitch")}, indent=2))
