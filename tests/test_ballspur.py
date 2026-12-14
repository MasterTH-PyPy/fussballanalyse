"""Prüfungen für Kamera-Ausgleich, mehrere Bälle und kurze Ausreißer."""
from unittest import TestCase
import actions
import ball
from tracker_core import _pick_ball


class BallspurTests(TestCase):
    def samples(self, xs):
        frames = [dict(t=i/30, f=i, b=[x, 20]) for i, x in enumerate(xs)]
        return list(actions._samples(frames, 75, 55, {}, lambda f: [1,0,0,0,1,0,0,0,1], None))

    def test_isolated_jump(self):
        points = self.samples([10, 10.3, 60, 10.9, 11.2])
        self.assertEqual([p.x for p in points], [10, 10.3, 10.9, 11.2])
        self.assertEqual(points[-1].part, 0)

    def test_real_switch(self):
        self.assertEqual(self.samples([10, 11, 55, 55, 56])[-1].part, 1)

    def test_outside_run(self):
        self.assertEqual(self.samples([10, 11, 80, 80, 80, 80, 11])[-1].part, 1)

    def test_fast_ball_in_image(self):
        boxes = [(290, 190, 310, 210, .9)]
        self.assertEqual(_pick_ball(boxes, (100,200,0), 1, 30, 3840), boxes[0])

    def test_short_memory(self):
        boxes = [(100, 100, 110, 110, .8), (900, 200, 910, 210, .9)]
        self.assertEqual(_pick_ball(boxes, (105,105,0), 1, 30, 3840), boxes[0])
        self.assertEqual(_pick_ball(boxes, (105,105,0), 15, 30, 3840), boxes[1])

    def test_field_after_pan(self):
        identity = [1,0,0,0,1,0,0,0,1]
        motion = {"frames": {"0": identity, "1": [1,0,-100,0,1,0,0,0,1]}, "fps": 30}
        cal = {"pitch": [75,55], "ref_t": 0, "H_img2pitch": identity}
        frames = [{"t": 0, "f": 0, "b": [20, 20]},
                  {"t": .033, "f": 1, "b": [20, 20],
                   "ball_candidates": [[20,20,.96], [120,20,.67]]}]
        self.assertEqual(ball.select_on_pitch(frames, cal, motion), 1)
        self.assertEqual(frames[1]["b"], [120,20])

    def test_no_candidates(self):
        self.assertIsNone(_pick_ball([], None, 1, 30, 3840))
