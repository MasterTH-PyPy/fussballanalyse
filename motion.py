#!/usr/bin/env python3
"""
motion.py — Kamerabewegung ausgleichen (für schwenkende Veo-/Follow-Kameras).

Eine Feldkalibrierung (calib.py) gilt immer nur für genau das eine Standbild,
in dem die Punkte gesetzt wurden. Eine Veo-Kamera schwenkt und zoomt aber dem
Ball hinterher — in jedem anderen Frame liegt das Feld an einer anderen Stelle
im Bild. Dieses Modul schätzt pro Frame, wie stark sich das Bild gegenüber dem
Referenzframe verschoben hat (Homographie M_t: Frame t -> Referenzframe R0).

Zusammen mit der einmaligen Kalibrierung ergibt das eine geschätzte
Bild->Feld-Abbildung:  H_t = H0 · M_t   (siehe calib.compose_*).

Vorgehen:
  * ORB-Merkmale auf einem verkleinerten Graubild, direkt mit der Kalibrierung verglichen.
  * Spieler werden maskiert (aus den Fußpunkten der JSONL), damit nur der
    statische Hintergrund (Linien, Tribüne, fernes Feld) die Schätzung trägt.
    Spielstand, Uhrzeit und Logo werden ebenfalls ausmaskiert.
  * Robuste Homographie je Schritt per RANSAC (cv2.findHomography).
  * Bei fehlender Überlappung über den letzten gültigen Frame weiterrechnen.

Reiner CPU-Lauf, braucht keine GPU — kann nachgelagert über "Neu auswerten"
laufen, auch für bereits getrackte Spiele.
"""

import json
import sys

import cv2
import numpy as np


# ── Merkmale / Matching ─────────────────────────────────────────────────────

def _orb():
    return cv2.ORB_create(nfeatures=1500, scaleFactor=1.2, nlevels=6,
                          edgeThreshold=19, fastThreshold=12)


def _prep(frame, scale, mask=None):
    """Graubild (ggf. verkleinert) + ORB-Keypoints/Deskriptoren."""
    if scale != 1.0:
        frame = cv2.resize(frame, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_AREA)
        if mask is not None:
            mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]),
                             interpolation=cv2.INTER_NEAREST)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    kp, des = _orb().detectAndCompute(gray, mask)
    return kp, des


def _step_homography(kpA, desA, kpB, desB, min_inliers=18):
    """Homographie, die Bild A auf Bild B abbildet (A->B), oder None."""
    if desA is None or desB is None or len(kpA) < 8 or len(kpB) < 8:
        return None, 0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(desA, desB)
    if len(matches) < 8:
        return None, 0
    src = np.float32([kpA[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([kpB[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0, maxIters=2000,
                               confidence=0.995)
    n = int(inl.sum()) if inl is not None else 0
    if H is None or n < min_inliers:
        return None, n
    # Viele Treffer auf einem winzigen Bildausschnitt reichen nicht, um
    # das gesamte Feld perspektivisch zu verformen.
    good = inl.ravel().astype(bool)
    for points in (src, dst):
        span = np.ptp(points[good, 0, :], axis=0)
        if span[0] < 80 or span[1] < 32:
            return None, n
    if not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-10:
        return None, n
    return H, n


# ── Masken (Spieler + Logo ausblenden) ──────────────────────────────────────

# Feste Einblendungen je Kamerasystem, als Bildanteile (x0, y0, x1, y1). Sie bewegen sich
# beim Schwenk nicht mit und würden den Abgleich verfälschen. "alle" = bisheriges Verhalten.
_VEO = [(0.83, 0.83, 1.0, 1.0)]                              # Logo unten rechts
# XbotGo (Falcon): Spielstand oben links, Uhrzeit unten links, Logo unten rechts
_XBOTGO = [(0.0, 0.0, 0.44, 0.17), (0.0, 0.88, 0.22, 1.0), (0.80, 0.90, 1.0, 1.0)]
OVERLAYS = {"alle": _VEO + _XBOTGO, "xbotgo": _XBOTGO, "veo": _VEO, "keine": []}
OVERLAY_LABELS = {"alle": "alle bekannten (Veo + XbotGo)", "xbotgo": "XbotGo (Spielstand oben links, Uhrzeit unten links, Logo unten rechts)",
                  "veo": "Veo (Logo unten rechts)", "keine": "keine Einblendungen"}


def overlay_rects(overlay):
    """Name einer Voreinstellung oder eigene Liste von Rechtecken -> Liste (x0, y0, x1, y1) in 0..1."""
    if isinstance(overlay, str) or overlay is None:
        return OVERLAYS.get(overlay or "alle", OVERLAYS["alle"])
    return [tuple(min(1.0, max(0.0, float(v))) for v in r[:4]) for r in overlay if len(r) >= 4]


def _frame_mask(h, w, feet, overlay="alle"):
    """255 = benutzbar. Spieler und feste Einblendungen werden 0."""
    mask = np.full((h, w), 255, np.uint8)
    for cx, fy in feet:
        # Spielergröße grob aus der Bildzeile schätzen (unten = näher = größer).
        ph = int(np.clip(h * (0.06 + 0.10 * fy / h), 22, 240))
        pw = int(ph * 0.55)
        x0, x1 = max(0, cx - pw), min(w, cx + pw)
        y0, y1 = max(0, fy - ph), min(h, fy + ph // 6)
        mask[y0:y1, x0:x1] = 0
    for x0, y0, x1, y1 in overlay_rects(overlay):
        mask[int(h * y0):int(round(h * y1)), int(w * x0):int(round(w * x1))] = 0
    return mask


def _feet_for_frame(rec):
    """Fußpunkte [cx, feet_y] aus einer JSONL-Zeile ('p': [[id,cx,fy],...])."""
    return [(int(p[1]), int(p[2])) for p in (rec.get("p") or [])]


# ── Schätzung über das ganze Video ──────────────────────────────────────────

METHOD = "Direktabgleich v2"


def _features(frame, width, feet=(), overlay="alle"):
    h, w = frame.shape[:2]
    return _prep(frame, min(1., width / w), _frame_mask(h, w, feet, overlay))


def _read_at(cap, index):
    if index != int(cap.get(cv2.CAP_PROP_POS_FRAMES)):
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
            raise ValueError("Das Videobild konnte nicht angesteuert werden.")
    ok, frame = cap.read()
    if not ok:
        raise ValueError("Videobild nicht lesbar. Bitte eine andere Stelle wählen.")
    return frame


def _plausible(H, w, h):
    # Keine Spiegelung oder Polstelle im Bild, keine extremen Vergrößerungen.
    corners = np.float64([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]]) @ H.T
    z = corners[:, 2:]
    if not np.isfinite(corners).all() or not (np.all(z > 1e-8) or np.all(z < -1e-8)):
        return False
    quad = np.float32(corners[:, :2] / z)
    return (cv2.isContourConvex(quad) and
            0.04 < cv2.contourArea(quad, oriented=True) / (w*h) < 16)


def _align(current, target, w, h, width, minimum=40):
    H, n = _step_homography(*current, *target, min_inliers=minimum)
    if H is None:
        return None, n
    scale = min(1., width / w)
    H = np.diag([1/scale, 1/scale, 1.]) @ H @ np.diag([scale, scale, 1.])
    return (H if _plausible(H, w, h) else None), n


def direct_at(video_path, ref_t, t, work_width=960, overlay="alle"):
    """Schnelltest ohne gespeicherten Verlauf oder Spielermasken."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise ValueError("Originalvideo nicht lesbar.")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if any(not np.isfinite(v) or v < 0 or v * fps >= (total or 2**31)
               for v in (ref_t, t)):
            raise ValueError("Zeitpunkt außerhalb des Videos.")
        ref = round(ref_t * fps)
        f = round(t * fps)
        a = _read_at(cap, ref)
        if ref == f:
            return np.eye(3), 0, f
        b = _read_at(cap, f)
        if a.shape != b.shape:
            raise ValueError("Unterschiedliche Bildgrößen.")
        h, w = a.shape[:2]
        M, n = _align(_features(b, work_width, (), overlay), _features(a, work_width, (), overlay), w, h, work_width)
        if M is None:
            raise ValueError("Kein zuverlässiger Direktvergleich. Bild mit mehr gemeinsamem Hintergrund wählen.")
        return M, n, f
    finally:
        cap.release()


def estimate(video_path, records=None, work_width=960, progress=None,
             correct_to_ref_every=1, ref_min_inliers=40, reference_t=None, overlay="alle"):
    """M_t in Originalpixeln. Direktvergleich vor Verkettung, Fehler als quality <= 0."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Video nicht lesbar: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        targets = {int(r["f"]): _feet_for_frame(r) for r in (records or [])}
        want = sorted(targets) if targets else range(total)
        if not want:
            raise ValueError("Keine Bilder für den Kamera-Ausgleich.")
        ref_f = want[0] if reference_t is None else round(float(reference_t) * fps)
        if ref_f < 0 or (total and ref_f >= total):
            raise ValueError("Referenzbild liegt außerhalb des Videos.")
        anchor = _read_at(cap, ref_f)
        h, w = anchor.shape[:2]
        reference = _features(anchor, work_width, targets.get(ref_f, ()), overlay)
        if reference[1] is None or len(reference[0]) < ref_min_inliers:
            raise ValueError("Zu wenige Bildmerkmale. Bitte ein anderes Referenzbild wählen.")
        # Nach einem Seek für die Referenz von vorne sequentiell lesen.
        if ref_f:
            cap.release()
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                raise RuntimeError("Video konnte nicht erneut geöffnet werden.")
        pos = 0 if ref_f else 1
        M = np.eye(3)
        out = {ref_f: M.ravel().tolist()}
        quality = {ref_f: 10**6}
        previous = None
        direct = fallback = 0
        for idx, f in enumerate(want):
            if progress and idx % 50 == 0:
                progress(idx, len(want))
            if f == ref_f:
                M = np.eye(3)
                previous = reference
                continue
            while pos < f and cap.grab():
                pos += 1
            ok, frame = cap.read()
            if not ok or pos != f:
                raise RuntimeError(f"Video bei Frame {f} abgebrochen. Bisheriger Ausgleich bleibt erhalten.")
            pos += 1
            current = _features(frame, work_width, targets.get(f, ()), overlay)
            candidate = None
            check_ref = previous is None or idx % max(1, correct_to_ref_every) == 0
            if check_ref:
                candidate, n = _align(current, reference, w, h, work_width, ref_min_inliers)
            if candidate is None and previous is not None:
                step, n = _align(current, previous, w, h, work_width, 18)
                if step is not None and _plausible(M @ step, w, h):
                    candidate = M @ step
                    fallback += 1
                elif not check_ref:
                    candidate, n = _align(current, reference, w, h, work_width, ref_min_inliers)
                    direct += int(candidate is not None)
            elif candidate is not None:
                direct += 1
            if candidate is None:
                # Keine neue Kette an einer verlorenen Position starten.
                previous = None
                quality[f] = 0
            else:
                M = candidate / candidate[2, 2]
                quality[f] = n
                previous = current
            out[f] = M.ravel().tolist()
        return {"ref_f": ref_f, "frames": out, "work_width": work_width,
                "fps": float(fps), "quality": quality, "method": METHOD,
                "overlay": overlay if isinstance(overlay, str) else "eigene",
                "direct_frames": direct, "fallback_frames": fallback,
                "lost_frames": len(out)-1-direct-fallback}
    finally:
        cap.release()


def load_records(jsonl_path):
    recs = []
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


if __name__ == "__main__":
    # motion.py <video> [analyse.jsonl] [out.motion.json]
    video = sys.argv[1]
    recs = load_records(sys.argv[2]) if len(sys.argv) > 2 else None
    res = estimate(video, recs,
                   progress=lambda i, n: print(f"\r  {i}/{n}", end="", flush=True))
    print()
    out = sys.argv[3] if len(sys.argv) > 3 else "out.motion.json"
    with open(out, "w") as f:
        json.dump(res, f)
    q = [v for v in res["quality"].values() if v >= 0]
    print(f"[motion] {len(res['frames'])} Frames, ref_f={res['ref_f']}, "
          f"Inlier-Median {int(np.median(q)) if q else 0} -> {out}")
