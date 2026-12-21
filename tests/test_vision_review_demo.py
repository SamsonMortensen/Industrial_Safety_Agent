"""Public demo checks require only the standard library."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import vision_review_demo as demo


class Demo(unittest.TestCase):
    def setUp(self):
        self.groups = json.loads(demo.COUNTS.read_text(encoding="utf-8"))

    def test_replay(self):
        self.assertEqual(demo.examples(), dict(pairs=(0, 1, None, 2), queued=True,
                         calls=3, available=5, missing=None, suggestions=[0, 2]))

    def test_counts(self):
        totals = demo.summarize(self.groups)
        self.assertEqual([totals[k] for k in ("camera_pairs", "marked_reviewed", "marked_missed",
                          "comparison_reviews", "first_box")], [47, 27, 20, 20, 9])

    def test_mismatched_totals(self):
        for field, value in [("group", "B"), ("camera_pairs", True), ("frames_reviewed", 31),
                             ("marked_reviewed", -1), ("first_box", 18), ("comparison_reviews", 0),
                             ("extra_field", 1), ("first_box", 5.0)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                rows = copy.deepcopy(self.groups)
                rows[0][field] = value
                demo.summarize(rows)

    def test_command_without_site_packages(self):
        p = subprocess.run([sys.executable, "-B", "-S", demo.__file__], cwd=demo.COUNTS.parent,
                           capture_output=True, text=True, check=True, timeout=15)
        self.assertIn("27 of 47", p.stdout)
        self.assertIn("9 of those 27", p.stdout)
        self.assertIn("No scene was cleared", p.stdout)
