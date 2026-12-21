"""Synthetic camera clocks with known dropouts, ties and skew."""
from itertools import combinations
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from vision_pair_clock import pair_frames


class PairClockTests(unittest.TestCase):
    def test_dropped_frames_and_common_origin(self):
        first = [0, 25_000, 50_000, 75_000, 100_000]
        second = [-2_000, 27_000, 73_000, 110_001]
        self.assertEqual(pair_frames(first, second), (0, 1, None, 2, None))
        self.assertEqual(pair_frames(second, first), (0, 1, 3, None))

    def test_no_fallback_or_reuse(self):
        self.assertEqual(pair_frames([0, 4], [3, 7]), (None, 0))

    def test_ties_in_either_direction(self):
        self.assertEqual(pair_frames([5], [0, 10]), (None,))
        self.assertEqual(pair_frames([0, 10], [5]), (None, None))

    def test_tolerance_boundaries(self):
        self.assertEqual(pair_frames([0, 40_000], [-10_000, 50_000]), (0, 1))
        self.assertEqual(pair_frames([0, 40_000], [-1, 40_000], max_skew_us=0), (None, 1))
        self.assertEqual(pair_frames([0], [1_000_000], max_skew_us=1_000_000), (0,))
        self.assertEqual(pair_frames([-(1 << 63)], [(1 << 63)-1]), (None,))

    def test_small_clocks_match_exhaustive_reciprocal_search(self):
        def nearest(values, t):
            distances = [abs(v - t) for v in values]
            best = min(distances, default=3)
            if best <= 2 and distances.count(best) == 1:
                return distances.index(best)
            return None

        clocks = [list(c) for n in range(6) for c in combinations(range(-2, 3), n)]
        for first in clocks:
            for second in clocks:
                forward = [nearest(second, t) for t in first]
                reverse = [nearest(first, t) for t in second]
                expected = tuple(j if j is not None and reverse[j] == i else None
                                 for i, j in enumerate(forward))
                self.assertEqual(pair_frames(first, second, max_skew_us=2), expected,
                                 (first, second))

    def test_reject_malformed_clock_even_if_other_is_empty(self):
        for bad in (None, (), "0", [True], [1.0], ["0"], [None],
                    [1, 1], [0, 2, 1], [1 << 63], [-(1 << 63)-1]):
            with self.subTest(clock=bad):
                with self.assertRaises(ValueError):
                    pair_frames(bad, [])
                with self.assertRaises(ValueError):
                    pair_frames([], bad)

    def test_bound_stream_size(self):
        with self.assertRaisesRegex(ValueError, "one million"):
            pair_frames([], [0] * 1_000_001)

    def test_reject_invalid_tolerance(self):
        for bad in (True, False, -1, 1.0, "1", None, 1_000_001):
            with self.subTest(tolerance=bad), self.assertRaises(ValueError):
                pair_frames([], [], max_skew_us=bad)
