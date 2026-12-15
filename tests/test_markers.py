"""Pylonen-/Marker-Erkennung und Vorschläge für die Kalibrierung (synthetisches Bild)."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "web"))
import calib      # noqa: E402
import markers    # noqa: E402

L, W = 70.0, 50.0
H_TRUE = np.array([[20.0, 6.0, 250.0], [0.5, 9.0, 300.0], [0.0, 0.004, 1.0]])   # Feld -> Bild
CONES = {"Ecke oben-links": (0, 0), "Ecke oben-rechts": (L, 0), "Ecke unten-rechts": (L, W), "Ecke unten-links": (0, W),
         "Mittellinie oben": (L / 2, 0), "Mittellinie unten": (L / 2, W), "16er links oben": (12, 10), "16er links unten": (12, 40)}


def scene():
    img = np.zeros((1080, 1920, 3), np.uint8)
    img[:] = (40, 60, 70)                                    # Himmel/Hintergrund (nicht grün)
    img[260:] = (50, 140, 60)                                # Rasen (BGR, grün)
    rng = np.random.default_rng(1)
    img[260:] = np.clip(img[260:].astype(int) + rng.integers(-8, 8, img[260:].shape), 0, 255)
    cv2.line(img, (300, 700), (1700, 520), (200, 90, 20), 4)             # blaue Linie: kein Marker
    cv2.rectangle(img, (900, 500), (960, 640), (30, 30, 220), -1)        # rotes Trikot: zu groß
    cv2.rectangle(img, (100, 150), (118, 170), (0, 120, 255), -1)        # oranger Fleck außerhalb des Rasens
    pos = {}
    for name, p in CONES.items():
        x, y = calib.apply_h(H_TRUE, [p])[0]
        x, y = int(round(x)), int(round(y))
        if p[1] == 0:        # hintere Reihe: flache Scheibe, klein (wie Hütchen in der Ferne)
            cv2.ellipse(img, (x, y - 2), (7, 2), 0, 0, 360, (0, 120, 255), -1)
        else:                # orange Pylone, Fuß bei (x, y)
            cv2.fillPoly(img, [np.array([[x - 9, y], [x + 9, y], [x, y - 18]])], (0, 120, 255))
        pos[name] = (x, y)
    return img, pos


class MarkerTests(unittest.TestCase):
    def test_detect_cones_only(self):
        img, pos = scene()
        found = markers.detect(img)
        self.assertEqual(len(found), len(CONES), found)
        for name, (x, y) in pos.items():
            d = min(abs(m["x"] - x) + abs(m["y"] - y) for m in found)
            self.assertLessEqual(d, 4, name)
        self.assertTrue(all(m["color"] == "orange" for m in found))

    def test_suggest_from_four_points(self):
        img, pos = scene()
        found = markers.detect(img)
        known = ["Ecke oben-links", "Ecke oben-rechts", "Mittellinie unten", "16er links unten"]
        ip = [list(pos[k]) for k in known]
        pp = [list(CONES[k]) for k in known]
        H = calib.homography(pp, ip)
        free = [m for m in found if all(abs(m["x"] - p[0]) + abs(m["y"] - p[1]) > 6 for p in ip)]
        wanted = {k: list(v) for k, v in CONES.items() if k not in known}
        wanted["Mittelpunkt"] = [L / 2, W / 2]                # dort steht keine Pylone
        res = markers.suggest(free, H, wanted, img.shape[1])
        self.assertEqual(set(res), set(CONES) - set(known))
        for name, s in res.items():
            self.assertLessEqual(abs(s["x"] - pos[name][0]) + abs(s["y"] - pos[name][1]), 4, name)
        # Kalibrierung aus allen (gesetzt + vorgeschlagen): Fehler im Zentimeterbereich
        ip2 = ip + [[res[k]["x"], res[k]["y"]] for k in res]
        pp2 = pp + [list(CONES[k]) for k in res]
        self.assertLess(calib.build(ip2, pp2, L, W)["error_m"], 0.25)

    def test_no_markers(self):
        img = np.zeros((360, 640, 3), np.uint8)
        img[:] = (50, 140, 60)
        self.assertEqual(markers.detect(img), [])
        self.assertEqual(markers.suggest([], np.eye(3), {"a": [1, 2]}, 640), {})


if __name__ == "__main__":
    unittest.main()


class FrameToRefTests(unittest.TestCase):
    def test_direct_at_maps_frame_to_reference(self):
        """Punkt im geschwenkten Bild -> Referenzbild (Grundlage der Kalibrierung über mehrere Standbilder)."""
        import tempfile
        import motion
        rng = np.random.default_rng(3)
        base = np.full((540, 1400, 3), 90, np.uint8)
        for _ in range(900):
            x, y = int(rng.integers(0, 1400)), int(rng.integers(0, 540))
            cv2.circle(base, (x, y), int(rng.integers(2, 9)), tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
        shift = 180                                           # Kamera schwenkt 180 px nach rechts
        path = str(Path(tempfile.mkdtemp()) / "pan.avi")
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (960, 540))
        for i in range(10):
            off = 0 if i < 5 else shift
            vw.write(base[:, off:off + 960])
        vw.release()
        M, n, _ = motion.direct_at(path, 0.2, 0.7, overlay="keine")
        self.assertGreater(n, 40)
        p = calib.apply_h(np.asarray(M, float), [[300.0, 200.0]])[0]      # Punkt im geschwenkten Bild
        self.assertLess(abs(p[0] - (300 + shift)) + abs(p[1] - 200), 3, p)   # liegt im Referenzbild 180 px weiter rechts
