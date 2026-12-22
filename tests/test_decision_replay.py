"""Keep the walkthrough's decision counts and the published explanation together."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import decision_replay as replay


class DecisionReplayTests(unittest.TestCase):
    def test_documented_result_uses_only_the_offline_walkthrough(self):
        self.assertFalse(set(replay.OBSERVED) & {"Is_Violation", "Violation_Type", "Expected_Section"})
        with patch("socket.socket.connect", side_effect=AssertionError("Unexpected network request")) as network:
            summary = replay.replay()
        network.assert_not_called()
        self.assertEqual(summary["positive"], (53, 0, 91))
        self.assertEqual(summary["negative"], (0, 22, 834))
        self.assertEqual(summary["matched"], 53)
        self.assertEqual(replay.REPORT.read_text(encoding="utf-8").count(replay.render(summary)), 1)

    def test_changed_source_stops_before_investigation(self):
        with patch.object(replay, "file_hash", return_value="changed"), patch.object(replay, "make_investigator") as build:
            with self.assertRaises(ValueError):
                replay.replay()
            build.assert_not_called()

    def test_unresolved_is_distinct_from_a_clearance(self):
        rows = [
            dict(Log_ID=str(i), Is_Violation="1", Reported_Incident="Example", Expected_Section="1910.335")
            for i in range(3)
        ]
        answers = [
            SimpleNamespace(event_id="0", status="REVIEW", citation=None),
            SimpleNamespace(event_id="1", status="CLEAR", citation=None),
            SimpleNamespace(event_id="2", status="VIOLATION", citation="1910.333"),
        ]
        summary = replay.summarize(rows, answers)
        self.assertEqual((summary["positive"], summary["matched"], summary["unique"]), ((1, 1, 1), 0, 1))
        for bad in (answers[::-1], answers[:2], [*answers[:2], SimpleNamespace(event_id="2", status="ERROR")]):
            with self.assertRaises(ValueError):
                replay.summarize(rows, bad)
