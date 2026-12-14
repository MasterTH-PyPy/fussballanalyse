"""Positionskarten bei Kameraschwenks und fehlender Feldkalibrierung."""
import unittest

import numpy as np

from web.heatmaps import build, density, referee_stats


class MapTests(unittest.TestCase):
    def test_exact_boundaries(self):
        points = [(-0.1, 0), (0, 0), (70, 50), (70, 51), (np.nan, 3)]
        layer = density(points, (0, 0, 70, 50))
        self.assertEqual(layer["used"], 2)
        self.assertTrue(layer["image"].startswith("data:image/png;base64,"))

    def test_brief_exit_and_multiple_ids(self):
        obs = [(1, 1, 10, 4), (2, 1, -2, 4), (1, 2, 3, 5), (1, 3, -4, 5)]
        stats = referee_stats(obs, 70, 50)
        self.assertEqual(stats, dict(total=3, outside=1, multiple=1, frames=1))

    def test_camera_pan_and_lost_motion(self):
        motion = {"frames": {"1": [1, 0, -20, 0, 1, 0, 0, 0, 1]}, "quality": {"3": 0}}
        rows = [(1, [80, 10], 0, [[1, 21, 10], [2, 15, 10], [3, 18, 30]]),
                (1, [85, 10], 1, []), (3, [20, 10], 0, [])]
        result = build([("Spiel", rows)], {"1": "home", "2": "away", "3": "ref"},
                       motion, lambda m, f: f, (motion, None, np.eye(3), 70, 50))
        part = result["halves"][0]
        self.assertEqual(part["skipped"], 1)
        self.assertEqual(part["interpolated"], 1)
        self.assertEqual(part["maps"]["ball"]["used"], 1)
        self.assertEqual(part["maps"]["home"]["used"], 1)
        self.assertEqual(part["maps"]["away"]["used"], 0)
        self.assertEqual(part["refs"]["outside"], 1)

    def test_camera_only_has_no_referee_verdict(self):
        motion = {"frames": {"1": np.eye(3).ravel().tolist()}}
        part = build([("Spiel", [(1, [10, 5], 0, [])])], {}, motion, lambda m, f: f, None)
        self.assertIsNone(part["halves"][0]["refs"])
        self.assertEqual(part["halves"][0]["maps"]["ball"]["used"], 1)
