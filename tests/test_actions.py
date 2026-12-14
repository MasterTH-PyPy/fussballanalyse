"""Synthetische Spielszenen. Feld 70 x 50 m, 10 Bilder/s."""
import unittest
import actions

META = {"width": 700, "height": 500}
CAL = {"pitch": [70, 50], "ref_t": 0, "H_img2pitch": [.1, 0, 0, 0, .1, 0, 0, 0, 1]}
IDENTITY = [1, 0, 0, 0, 1, 0, 0, 0, 1]
MOTION = {"fps": 10, "frames": {"0": IDENTITY}}
TEAMS = {"1": "home", "2": "home"}


def scene(start, end, receive=True, steps=6):
    rows = []
    for i in range(steps+7):
        fraction = min(1, max(0, (i-3)/steps))
        xy = [round(a+(b-a)*fraction) for a, b in zip(start, end)]
        players = [[1, *start]] + ([[2, *end]] if receive else [])
        rows.append(dict(t=i/10, f=i, p=players, b=xy))
    return rows


def field(rows, teams=TEAMS, **kwargs):
    return actions.detect(META, rows, teams, CAL, MOTION, **kwargs)["actions"]


class ActionTests(unittest.TestCase):
    def test_crossfield_pass(self):
        result = field(scene((250, 100), (250, 240)))
        self.assertEqual([(a["from"], a["to"], a["type"]) for a in result], [(1, 2, "Pass")])

    def test_turnover_referee_and_unknown(self):
        for role in ["away", "ref", "unknown", None]:
            self.assertEqual(field(scene((250, 200), (390, 200)), {"1": "home", "2": role}), [])

    def test_brief_contact(self):
        self.assertEqual(field(scene((150, 100), (300, 100))[:2] +
                               scene((150, 100), (300, 100))[4:]), [])

    def test_switch_without_travel(self):
        rows = scene((200, 200), (200, 200), False)
        for row in rows[6:]:
            row["p"][0][0] = 2
        self.assertEqual(field(rows), [])

    def test_no_interpolated_pass(self):
        rows = scene((100, 100), (230, 100))
        for row in rows[4:9]:
            row["bi"] = 1
        self.assertEqual(field(rows), [])

    def test_real_gap_and_half_time(self):
        rows = scene((200, 250), (300, 250))
        self.assertEqual(field(rows, pause=(.4, .6)), [])
        self.assertEqual(field(rows[:4]+rows[9:]), [])

    def test_both_goals(self):
        for start, end, side in [(570, 700, "rechts"), (130, 0, "links")]:
            result = field(scene((start, 250), (end, 250), False))
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0]["side"], side)
            self.assertTrue(result[0]["type"].startswith("Torschuss"))

    def test_no_contact_or_wrong_direction(self):
        rows = scene((570, 250), (700, 250), False)
        self.assertEqual(field(rows, side_home="rechts", pause=(4, 5)), [])
        for row in rows:
            row["p"] = []
        self.assertEqual(field(rows), [])

    def test_sides_switch(self):
        rows = scene((570, 250), (700, 250), False)
        for row in rows:
            row["t"] += 10
        self.assertEqual(len(field(rows, side_home="rechts", pause=(4, 5))), 1)

    def test_corner_and_jump(self):
        self.assertEqual(field(scene((570, 40), (700, 40), False)), [])
        self.assertEqual(field(scene((400, 250), (700, 250), False, 1)), [])

    def test_pass_near_goal_is_not_also_shot(self):
        result = field(scene((540, 250), (680, 250)))
        self.assertEqual([a["type"] for a in result], ["Pass"])

    def test_camera_pan(self):
        rows = scene((350, 250), (680, 250), False)
        motion = {"fps": 10, "frames": {str(r["f"]): [1, 0, 350-r["b"][0], 0, 1, 0, 0, 0, 1]
                                         for r in rows}}
        self.assertEqual(actions.detect(META, rows, TEAMS, CAL, motion)["actions"], [])

    def test_image_fallback(self):
        rows = scene((300, 250), (690, 250), False, 7)
        res = actions.detect(META, rows)
        self.assertEqual(res["coordinates"], "image")
        self.assertEqual(res["counts"]["Torschüsse/Chancen"], 1)

    def test_single_jump_followed_by_stationary_ball(self):
        rows = scene((660, 250), (699, 250), False, 1)
        self.assertEqual(field(rows), [])

    def test_lost_camera_breaks_pass(self):
        motion = {"fps": 10, "frames": {str(i): IDENTITY for i in range(13)}, "quality": {"6": 0}}
        rows = scene((120, 100), (240, 100))
        self.assertEqual(actions.detect(META, rows, TEAMS, CAL, motion)["actions"], [])

    def test_empty(self):
        self.assertEqual(actions.detect(META, [])["actions"], [])
