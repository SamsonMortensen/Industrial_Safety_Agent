"""No image files or model weights needed."""
from pathlib import Path
from struct import pack
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from vision_smoke_proposals import review


def output(*rows):
    return b"".join(pack("<5f", *r) for r in rows) + pack("<5f", -8, 0, 0, 0, 0) * (900-len(rows))


class SavedSmoke(unittest.TestCase):
    def test_no_secondary_alert(self):
        rows, picks = review(output((-1, .3, .4, .1, .1)))
        self.assertEqual(len(rows), 900)
        self.assertEqual(picks, ())

    def test_rounding_cannot_create_a_request(self):
        for logit, expected in ((-1e-18, False), (0, True), (1e-18, True)):
            _, picks = review(output((logit, .5, .5, .1, .1)))
            self.assertEqual(bool(picks), expected)

    def test_stable_tie_and_duplicate_suppression(self):
        raw = output((0, .25, .25, .25, .25), (0, .25, .25, .125, .25),
                     (-1, .75, .25, .2, .2), (-2, .75, .75, .2, .2), (-3, .25, .75, .1, .1))
        rows, picks = review(raw)
        self.assertEqual([p.index for p in picks], [0, 2, 3])
        self.assertLess(picks[1].score, .50)
        self.assertEqual(picks[0], rows[0])
        for p in picks:
            self.assertTrue(p.review_required)
            self.assertFalse(p.automatic_label_allowed or p.training_allowed or p.automatic_adoption)
            self.assertIsNone(p.clearance)
            self.assertIsNone(p.hazard_decision)

    def test_no_replacement_of_missing_top_box(self):
        _, picks = review(output((90, .5, .5, .1, .1), (99, .1, .2, 0, .1)))
        self.assertEqual([p.index for p in picks], [1, 0])
        self.assertIsNone(picks[0].box)

    def test_clipping(self):
        _, picks = review(output((1, 0, 1, .5, .5)))
        self.assertEqual(picks[0].box, (0., .75, .25, 1.))

    def test_bad_or_incomplete_array(self):
        for raw in (output()[:-1], output()+b"x", output((1, .5, .5, -.1, .1)),
                    output((1, .5, .5, .1, .1), (-1, float("nan"), .5, .1, .1))):
            with self.assertRaises(ValueError):
                review(raw)


if __name__ == "__main__":
    unittest.main()
