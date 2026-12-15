"""Kameraausgleich bei fest eingeblendeten Grafiken und digitalem Zoom."""
import unittest
import cv2
import numpy as np
import motion


class Alignment(unittest.TestCase):
    def test_graphics_mask(self):
        mask = motion._frame_mask(540, 960, [(400, 300)])
        for y, x in [(30, 200), (510, 100), (510, 900), (290, 400)]:
            self.assertEqual(mask[y, x], 0)
        self.assertEqual(mask[250, 480], 255)

    def test_pan_zoom(self):
        rng = np.random.default_rng(42)
        src = np.zeros((540, 960, 3), np.uint8)
        for x,y in rng.integers([60,100], [900,480], size=(700,2)):
            cv2.circle(src,(int(x),int(y)),int(rng.integers(2,7)),(230,190,255),-1)
        transform = np.float32([[1.1,0,-80],[0,1.1,-40]])
        dst = cv2.warpAffine(src, transform, (960,540))
        board = rng.integers(0,256,(70,350,3),dtype=np.uint8)
        mask = motion._frame_mask(540,960,[])
        src[:70,:350] = dst[:70,:350] = board
        H, _ = motion._step_homography(*motion._prep(dst,1,mask), *motion._prep(src,1,mask))
        self.assertIsNotNone(H)
        xy = cv2.perspectiveTransform(np.float32([[[448,257]]]),H)[0,0]
        np.testing.assert_allclose(xy, [480,270], atol=3)

    def test_small_patch_is_not_enough(self):
        points = [cv2.KeyPoint(float(x), float(y), 3) for x in range(10) for y in range(10)]
        desc = np.random.default_rng(1).integers(0,256,(100,32),dtype=np.uint8)
        H, _ = motion._step_homography(points,desc,points,desc)
        self.assertIsNone(H)

    def test_reject_bad_transforms(self):
        for matrix in (np.diag([-1, 1, 1]), np.diag([20, 20, 1]),
                       np.array([[1, 0, 0], [0, 1, 0], [-.002, 0, 1]])):
            self.assertFalse(motion._plausible(matrix, 960, 540))
        self.assertTrue(motion._plausible(np.eye(3), 960, 540))

    def test_saved_and_quick_projection_with_missing_reference_record(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        rng = np.random.default_rng(42)
        image = rng.integers(0, 256, (540, 960, 3), dtype=np.uint8)
        pan = np.float32([[1, 0, 66], [0, 1, -24]])
        moved = cv2.warpAffine(image, pan, (960, 540))
        blank = np.zeros_like(image)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "pan.avi")
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 5, (960, 540))
            if not writer.isOpened():
                self.skipTest("MJPG fehlt")
            for frame in [moved, image, image, blank, moved, moved]:
                writer.write(frame)
            writer.release()
            recs = [{"f": i, "p": []} for i in [0, 3, 4, 5]]
            data = motion.estimate(path, recs, work_width=640, reference_t=.4)
            self.assertEqual(data["ref_f"], 2)
            self.assertEqual(data["frames"][2], np.eye(3).ravel().tolist())
            self.assertEqual(data["quality"][3], 0)
            self.assertEqual(data["lost_frames"], 1)
            self.assertEqual(data["direct_frames"], 3)
            M, n, f = motion.direct_at(path, .4, .8, work_width=640)
            self.assertEqual(f, 4)
            self.assertGreaterEqual(n, 40)
            for H in [M] + [np.reshape(data["frames"][i], (3, 3)) for i in [0, 4, 5]]:
                point = cv2.perspectiveTransform(np.float32([[[546, 246]]]), H)[0, 0]
                np.testing.assert_allclose(point, [480, 270], atol=3)
            with self.assertRaises(ValueError):
                motion.direct_at(path, .4, .6)
            with self.assertRaises(ValueError):
                motion.direct_at(path, .4, float("nan"))
            # Nur die zweite Aufnahme braucht einen Zwischenschritt.
            with patch.object(motion, "_align", side_effect=[
                    (M, 82), (None, 5), (np.eye(3), 51)]):
                data = motion.estimate(path, recs[2:], reference_t=.4)
            self.assertEqual(data["fallback_frames"], 1)
            self.assertEqual(data["quality"][5], 51)
            np.testing.assert_allclose(data["frames"][4], data["frames"][5])


class OverlayMaskTests(unittest.TestCase):
    def test_presets(self):
        import motion
        h, w = 100, 200
        alle = motion._frame_mask(h, w, [], "alle")
        self.assertEqual(alle[5, 5], 0)         # XbotGo oben links
        self.assertEqual(alle[95, 195], 0)      # Veo unten rechts
        self.assertEqual(alle[50, 100], 255)
        veo = motion._frame_mask(h, w, [], "veo")
        self.assertEqual((veo[5, 5], veo[95, 195]), (255, 0))
        xb = motion._frame_mask(h, w, [], "xbotgo")
        self.assertEqual((xb[5, 5], xb[95, 5], xb[95, 195], xb[80, 195]), (0, 0, 0, 255))   # Logo unten rechts, kleiner als die Veo-Ecke
        self.assertTrue((motion._frame_mask(h, w, [], "keine") == 255).all())
        self.assertEqual(motion._frame_mask(h, w, [], "unbekannt").tolist(), alle.tolist())
        own = motion._frame_mask(h, w, [], [(0.5, 0.5, 1, 1)])
        self.assertEqual((own[75, 150], own[25, 50]), (0, 255))


class CircleLandmarkTests(unittest.TestCase):
    def test_circle_points_improve_depth(self):
        import calib
        L, W, r = 75.0, 55.0, 7.0
        lm = calib.landmarks(L, W)
        self.assertEqual(lm["Mittelkreis oben"], [L / 2, W / 2 - calib.default_circle_radius(L, W)])
        self.assertEqual(len(calib.pitch_model(L, W, r)["circle"]), 48)
        self.assertAlmostEqual(max(y for _, y in calib.pitch_model(L, W, r)["circle"]), W / 2 + r, places=2)
        # Kamera sieht nur die hintere Feldhälfte: mit Mittelpunkt + Kreispunkten bleibt die Projektion exakt
        true = np.array([[9.0, 1.5, 300.0], [0.4, 3.0, 420.0], [0.0, 0.004, 1.0]])
        pts = [[0, 0], [L, 0], [L / 2, 0], [L / 2, W / 2], [L / 2, W / 2 - r], [L / 2, W / 2 + r], [11, W / 2 - 9], [L - 11, W / 2 - 9]]
        img = calib.apply_h(true, pts).tolist()
        res = calib.build(img, pts, L, W)
        self.assertLess(res["error_m"], 0.01)
        near = calib.apply_h(np.array(res["H_img2pitch"]), calib.apply_h(true, [[L / 2, W]]))
        self.assertLess(float(np.linalg.norm(near - [[L / 2, W]])), 0.05)
