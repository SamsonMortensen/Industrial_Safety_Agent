"""Check the timing example against a second way of counting starts."""

import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "research" / "eight_frames"
sys.path.insert(0, str(STUDY))
try:
    import replay
finally:
    sys.path.pop(0)


def empty_in_gaps(samples, width):
    # A gap of g unsampled frames fits g - width + 1 whole events, at most.
    edges = (-1, *samples, 240)
    return sum(max(0, b - a - width) for a, b in zip(edges, edges[1:]))


class SamplingTest(unittest.TestCase):
    def test_selected_frames(self):
        self.assertEqual(replay.sample_times(replay.CLOCK, centered=False),
                         (0, 34, 68, 102, 137, 171, 205, 239))
        self.assertEqual(replay.sample_times(replay.CLOCK, centered=True),
                         (15, 45, 75, 105, 134, 164, 194, 224))

    def test_ties_use_earlier_frame_even_with_a_large_clock_offset(self):
        base = 10**18
        ticks = range(base, base + 25)
        self.assertEqual(replay.sample_times(ticks, centered=True),
                         tuple(range(base + 1, base + 24, 3)))

    def test_irregular_timestamps_and_missing_frames(self):
        ticks = (4, 5, 15, 22, 33, 42, 54, 67, 74)
        samples = replay.sample_times(ticks, centered=False)
        self.assertEqual(samples, (4, 15, 22, 33, 42, 54, 67, 74))
        self.assertFalse(replay.overlaps(samples, 6, 9))

    def test_repeated_nearest_frame_cannot_fill_two_slots(self):
        for centered in (False, True):
            with self.assertRaisesRegex(ValueError, "distinct"):
                replay.sample_times((*range(7), 90), centered=centered)

    def test_invalid_clocks(self):
        for ticks in ((), range(7), range(-1, 8), (*range(7), 6), (*range(7), 3),
                      (False, *range(1, 9)), (*range(7), 7.5), (*range(7), None)):
            with self.subTest(ticks=ticks), self.assertRaises(ValueError):
                replay.sample_times(ticks, centered=True)

    def test_first_frame_counts_and_first_frame_after_does_not(self):
        self.assertTrue(replay.overlaps((38,), 38, 15))
        self.assertTrue(replay.overlaps((52,), 38, 15))
        self.assertFalse(replay.overlaps((37, 53), 38, 15))
        self.assertTrue(replay.overlaps((239,), 225, 15))

    def test_paired_counts(self):
        self.assertEqual(replay.compare(15), replay.Counts(48, 44, 72, 62))

    def test_margin_keeps_the_same_samples(self):
        counts = replay.compare(15, margin=15)
        self.assertEqual((counts.total, counts.empty_endpoints, counts.empty_centers),
                         (196, 106, 104))

    def test_every_duration_against_unsampled_gaps(self):
        a = replay.sample_times(replay.CLOCK, centered=False)
        b = replay.sample_times(replay.CLOCK, centered=True)
        for width in range(1, 241):
            with self.subTest(width=width):
                counts = replay.compare(width)
                self.assertEqual(counts.total, 241 - width)
                self.assertEqual(counts.empty_endpoints, empty_in_gaps(a, width))
                self.assertEqual(counts.empty_centers, empty_in_gaps(b, width))

    def test_one_possible_start(self):
        self.assertEqual(replay.compare(240), replay.Counts(1, 0, 0, 0))
        self.assertEqual(replay.compare(2, 119).total, 1)

    def test_invalid_windows(self):
        for width, margin in [(0, 0), (241, 0), (1, -1), (15, 113), (True, 0), (1, 0.5)]:
            with self.subTest(width=width, margin=margin), self.assertRaises(ValueError):
                replay.compare(width, margin)

    def test_four_examples_in_the_page(self):
        page = (STUDY / "explore.html").read_text(encoding="utf-8")
        expected = {"centersOnly": (False, True), "endpointsOnly": (True, False),
                    "both": (True, True), "neither": (False, False)}
        buttons = re.findall(r'<button id="(\w+)" data-start="(\d+)"', page)
        self.assertEqual({name for name, _ in buttons}, set(expected))
        for name, start in buttons:
            hits = tuple(replay.overlaps(replay.sample_times(replay.CLOCK, centered=c),
                                         int(start), 15) for c in (False, True))
            self.assertEqual(hits, expected[name])

    def test_published_table_from_outside_study_folder(self):
        result = subprocess.run([sys.executable, "-I", "-B", "-S", "research/eight_frames/replay.py",
                                 "--check"], cwd=ROOT, text=True, capture_output=True, check=True)
        self.assertIn("The published counts match.", result.stdout)
        self.assertIn("134 (59.3%)", result.stdout)
        self.assertIn("106 (46.9%)", result.stdout)


if __name__ == "__main__":
    unittest.main()
