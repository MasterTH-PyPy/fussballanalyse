import unittest, quality, events
class Smoke(unittest.TestCase):
    def test_quality(self):
        self.assertIn('recall',quality.evaluate([],[],[]))
    def test_events(self):
        self.assertEqual(events.compute_interest({'width':100},[]),[])
