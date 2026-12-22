"""The offline handoff keeps unknowns, review requests and search results separate."""

from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import camera_review_demo as demo
from vision_review_demo import examples


class CameraReviewTests(unittest.TestCase):
    def test_demo_runs_the_real_local_search_without_a_decision_provider(self):
        sample = examples()
        with (patch("socket.socket.connect", side_effect=AssertionError("Unexpected connection")),
              patch("hybrid_policy.evaluate_event") as policy,
              patch("autonomous_investigator.OllamaGroundedReasoner.decide") as model):
            result = demo.replay()
        policy.assert_not_called()
        model.assert_not_called()
        self.assertEqual(len(demo.SCORES), sample["available"])
        self.assertEqual(result["calls"], sample["calls"])
        self.assertEqual(result["evidence_refs"], ["synthetic/camera-a/frame-003"])
        self.assertIn(demo.DESCRIPTION, result["queries"])
        self.assertGreater(result["leads"], 0)
        self.assertEqual(result["status"], "REVIEW")
        self.assertIsNone(result["citation"])

    def test_missing_and_quiet_scores_never_open_a_search_or_clear_the_scene(self):
        with patch.object(demo, "load_corpus") as load:
            for scores, status in (((0.1, None, 0.8), "UNKNOWN"), ((0.1, 0.49), "NO_CUE")):
                with self.subTest(status=status):
                    result = demo.replay(scores)
                    self.assertEqual(result["status"], status)
                    self.assertEqual(result["calls"], 2)
                    self.assertEqual(result["evidence_refs"], [])
                    self.assertEqual(result["queries"], [])
                    self.assertIsNone(result["citation"])
            load.assert_not_called()

    def test_first_cue_keeps_its_reference_even_without_a_search_match(self):
        with patch.object(demo, "load_corpus", return_value=[]):
            result = demo.replay((0.1, 0.5, 0.9, None))
        self.assertEqual(result["evidence_refs"], ["synthetic/camera-a/frame-002"])
        self.assertEqual(result["leads"], 0)
        self.assertEqual(result["status"], "REVIEW")
        self.assertIsNone(result["citation"])

    def test_command_can_run_from_another_directory(self):
        run = subprocess.run(
            [sys.executable, "-B", demo.__file__], cwd=Path(__file__).resolve().parent,
            text=True, capture_output=True, check=True, timeout=30,
        )
        self.assertIn("frame 3 of 5", run.stdout)
        self.assertIn("REVIEW", run.stdout)
        self.assertIn("Missing score -> UNKNOWN", run.stdout)
        self.assertIn("Below the cutoff -> NO_CUE", run.stdout)
        self.assertIn("No scene was cleared.", run.stdout)
