"""No detector, video or approval access."""
import itertools
import unittest

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import vision_smoke_review as app


class Replay(unittest.TestCase):
    def test_early_exit_includes_exact_cutoff(self):
        seen = []

        def fetch(i):
            seen.append(i)
            self.assertLess(i, 2)
            return {"frame": i, "score": (0.49, 0.50)[i]}

        self.assertEqual(app.review(fetch, 36, early=True), (True, 2))
        self.assertEqual(seen, [0, 1])

    def test_exhaustive_three_level_control(self):
        for scores in itertools.product([0.0, 0.50, 1.0], repeat=5):
            hits = [i for i, score in enumerate(scores) if score >= 0.50]

            def fetch(i):
                return {"frame": i, "score": scores[i]}

            self.assertEqual(app.review(fetch, 5), (bool(hits), 5))
            self.assertEqual(app.review(fetch, 5, early=True),
                             (bool(hits), hits[0] + 1 if hits else 5))

    def test_missing_or_invalid_abstains(self):
        for bad in (None, {}, {"frame": 0, "score": 1}, {"frame": True, "score": 1},
                    *({"frame": 1, "score": s} for s in
                      (None, False, True, "0.5", -0.1, 1.1, float("inf"), float("nan")))):
            rows = [{"frame": 0, "score": 0.1}, bad, {"frame": 2, "score": 1}]
            self.assertEqual(app.review(rows.__getitem__, 3, early=True), (None, 2))
        self.assertEqual(app.review({}.__getitem__, 36, early=True), (None, 1))

    def test_a_gap_cannot_cancel_an_existing_request(self):
        first = {"frame": 0, "score": .50}
        for rows in ([first], [first, None], [first, {"frame": 1, "score": -1}],
                     [first, {"frame": 2, "score": 0}]):
            self.assertEqual(app.review(rows.__getitem__, 2), (True, 2))
            self.assertEqual(app.review(rows.__getitem__, 2, early=True), (True, 1))

    def test_uniform_schedule(self):
        for k, expected in [(1, [18]), (4, [4, 13, 22, 31]), (8, [2, 6, 11, 15, 20, 24, 29, 33])]:
            seen = []

            def fetch(i):
                seen.append(i)
                return {"frame": i, "score": 1}

            self.assertEqual(app.review(fetch, 36, samples=k), (True, k))
            self.assertEqual(seen, expected)

    def test_invalid_schedule_cannot_trigger_work(self):
        for k in (False, -1, 0, 0.5, 37):
            with self.assertRaises(ValueError):
                app.review(self.fail, 36, samples=k)
        with self.assertRaises(ValueError):
            app.review(self.fail, 36, samples=8, early=True)
