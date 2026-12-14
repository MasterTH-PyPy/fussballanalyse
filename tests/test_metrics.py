"""Laufmetriken für synthetische Tracks mit bekannten Wegen und Zeiten."""
import unittest

import metrics


class TrackMetricsTest(unittest.TestCase):
    def test_gap_does_not_join_short_sprints(self):
        result = metrics.track_metrics([(0, 0, 0), (0.5, 3, 0), (30, 3, 0), (30.5, 6, 0)])
        self.assertEqual(result["sprints"], 0)
        self.assertEqual(result["duration_s"], 1)
        self.assertEqual(result["avg_kmh"], 21.6)
        self.assertEqual(result["t1"], 30.5)

    def test_exactly_one_second_at_end_counts(self):
        self.assertEqual(metrics.track_metrics([(0, 0, 0), (1, 6, 0)])["sprints"], 1)

    def test_smoothing_does_not_mix_positions_across_gap(self):
        pts = [(i / 10, 0, 0) for i in range(10)]
        pts += [(20 + i / 10, 4, 0) for i in range(10)]
        self.assertEqual(metrics.track_metrics(pts)["distance_m"], 0)

    def test_short_dense_track(self):
        pts = [(i / 30, 5, 0) for i in range(4)]
        self.assertEqual(metrics.track_metrics(pts)["distance_m"], 0)

    def test_impossible_jump_interrupts_sprint(self):
        pts = [(0, 0, 0), (0.5, 3, 0), (1, 30, 0), (1.5, 33, 0)]
        result = metrics.track_metrics(pts)
        self.assertEqual(result["sprints"], 0)
        self.assertEqual(result["duration_s"], 1)

    def test_team_rate_before_rounding_minutes(self):
        frames = [{"t": t, "p": [[1, t, 0]]} for t in range(21)]
        result = metrics.compute(frames, lambda f: None, [1,0,0,0,1,0,0,0,1],
                                 100, 60, {"1": "home"})
        self.assertEqual(result["teams"]["home"]["km_per_hour"], 3.6)
