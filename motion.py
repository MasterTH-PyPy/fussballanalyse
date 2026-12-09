#!/usr/bin/env python3
"""
motion.py — Kamerabewegung ausgleichen (für schwenkende Veo-/Follow-Kameras).

Eine Feldkalibrierung (calib.py) gilt immer nur für genau das eine Standbild,
in dem die Punkte gesetzt wurden. Eine Veo-Kamera schwenkt und zoomt aber dem
Ball hinterher — in jedem anderen Frame liegt das Feld an einer anderen Stelle
im Bild. Dieses Modul schätzt pro Frame, wie stark sich das Bild gegenüber dem
Referenzframe verschoben hat (Homographie M_t: Frame t -> Referenzframe R0).

Zusammen mit der einmaligen Kalibrierung ergibt das für JEDEN Frame die richtige
Bild->Feld-Abbildung:  H_t = H0 · M_t   (siehe calib.compose_*).

Vorgehen:
  * ORB-Merkmale auf einem verkleinerten Graubild, Frame-zu-Frame gematcht.
  * Spieler werden maskiert (aus den Fußpunkten der JSONL), damit nur der
    statische Hintergrund (Linien, Tribüne, fernes Feld) die Schätzung trägt.
    Das eingebrannte Veo-Logo unten rechts wird ebenfalls ausmaskiert.
  * Robuste Homographie je Schritt per RANSAC (cv2.findHomography).
  * Die Schritt-Homographien werden zur Referenz aufmultipliziert (M_t).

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
    return H, n


# ── Masken (Spieler + Logo ausblenden) ──────────────────────────────────────

def _frame_mask(h, w, feet, logo_frac=0.17):
    """255 = benutzbar. Spieler (aus Fußpunkten) und Veo-Logo werden 0."""
    mask = np.full((h, w), 255, np.uint8)
    for cx, fy in feet:
        # Spielergröße grob aus der Bildzeile schätzen (unten = näher = größer).
        ph = int(np.clip(h * (0.06 + 0.10 * fy / h), 22, 240))
        pw = int(ph * 0.55)
        x0, x1 = max(0, cx - pw), min(w, cx + pw)
        y0, y1 = max(0, fy - ph), min(h, fy + ph // 6)
        mask[y0:y1, x0:x1] = 0
    # Veo-Logo unten rechts
    lw, lh = int(w * logo_frac), int(h * logo_frac)
    mask[h - lh:h, w - lw:w] = 0
    return mask


def _feet_for_frame(rec):
    """Fußpunkte [cx, feet_y] aus einer JSONL-Zeile ('p': [[id,cx,fy],...])."""
    return [(int(p[1]), int(p[2])) for p in (rec.get("p") or [])]


# ── Schätzung über das ganze Video ──────────────────────────────────────────

def estimate(video_path, records=None, work_width=960, progress=None,
             correct_to_ref_every=30, ref_min_inliers=40):
    """Pro Frame M_t (Frame t -> Referenzframe R0) schätzen.

    records: Liste der JSONL-Zeilen (dicts mit 'f' und 'p') in Abspielreihenfolge
             — liefert sowohl die zu verarbeitenden Frame-Indizes als auch die
             Spielermasken. Ohne records wird jeder Frame ohne Maske genutzt.

    Rückgabe: {"ref_f": R0, "frames": {f: [9 floats], ...},
               "work_width": W, "quality": {f: inliers}}
    Jede 3x3-Homographie ist für VOLLE Auflösung normiert.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Video nicht lesbar: {video_path}")
    full_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    full_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    scale = min(1.0, work_width / full_w)
    # Skalierung Voll<->Arbeit: H_full = Sinv · H_work · S
    S = np.diag([scale, scale, 1.0])
    Sinv = np.diag([1.0 / scale, 1.0 / scale, 1.0])

    # Welche Frame-Indizes (absolut) bearbeiten wir, und welche Masken gehören dazu?
    if records:
        order = [(int(r["f"]), _feet_for_frame(r)) for r in records]
    else:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        order = [(i, []) for i in range(total)]

    out = {}
    quality = {}
    ref_f = order[0][0] if order else 0
    M_to_ref = np.eye(3)            # aktuelles M_t (Frame -> R0), voll aufgelöst
    prev_kp = prev_des = None
    ref_kp = ref_des = None
    n = len(order)
    targets = {f: feet for f, feet in order}
    want = [f for f, _ in order]          # aufsteigende absolute Frame-Indizes
    ti = 0                                # nächstes zu verarbeitendes Ziel
    abs_idx = -1

    # Sequentiell dekodieren (kein Random-Seek je Frame — auf langen Videos
    # sonst langsam und bei H.264 ungenau) und nur die getrackten Frames rechnen.
    while ti < n:
        ok, frame = cap.read()
        if not ok:
            for f in want[ti:]:          # Rest mit letztem M auffüllen
                out[f] = M_to_ref.flatten().tolist(); quality[f] = -1
            break
        abs_idx += 1
        if abs_idx < want[ti]:
            continue
        while ti < n and abs_idx > want[ti]:   # (Sicherheitsnetz) übersprungenes Ziel
            out[want[ti]] = M_to_ref.flatten().tolist(); quality[want[ti]] = -1
            ti += 1
        if ti >= n or abs_idx != want[ti]:
            continue
        idx = ti
        fno, feet = want[ti], targets[want[ti]]
        ti += 1
        mask = _frame_mask(full_h, full_w, feet)
        kp, des = _prep(frame, scale, mask)

        if idx == 0:
            ref_kp, ref_des = kp, des
            prev_kp, prev_des = kp, des
            out[fno] = np.eye(3).flatten().tolist()
            quality[fno] = 10 ** 6
        else:
            # 1) Schritt zum Vorframe (hohe Überlappung, robust)
            Hs, ninl = _step_homography(prev_kp, prev_des, kp, des)
            # findHomography lieferte prev->cur; wir wollen cur->prev:
            if Hs is not None:
                Hs_work_cur2prev = np.linalg.inv(Hs)
                step_full = Sinv @ Hs_work_cur2prev @ S
                M_to_ref = M_to_ref @ step_full
                quality[fno] = ninl
            else:
                quality[fno] = 0   # Schritt verloren -> M_t unverändert (driftet)

            # 2) Gelegentlich direkt gegen die Referenz korrigieren (gegen Drift)
            if (idx % correct_to_ref_every == 0) and ref_des is not None:
                Hr, nr = _step_homography(kp, des, ref_kp, ref_des,
                                         min_inliers=ref_min_inliers)
                if Hr is not None:          # Hr: cur->ref (Arbeitskoord.)
                    M_to_ref = Sinv @ Hr @ S
                    quality[fno] = max(quality[fno], nr)

            out[fno] = M_to_ref.flatten().tolist()
            prev_kp, prev_des = kp, des

        if progress and idx % 50 == 0:
            progress(idx, n)

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()
    return {"ref_f": ref_f, "frames": out, "work_width": work_width,
            "fps": float(fps), "quality": quality}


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
