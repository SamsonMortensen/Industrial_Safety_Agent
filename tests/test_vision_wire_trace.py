"""Test the opt-in interface, the real review gate and the absence of side effects."""

import json
import subprocess
import sys
import unittest
from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))
import vision_wire_trace as wire

READY = all(find_spec(name) is not None for name in ("numpy", "requests", "scipy", "PIL"))


def cli(*args, without_packages=False):
    flags = ["-S"] if without_packages else []
    return subprocess.run(
        [sys.executable, "-B", *flags, str(CODE / "vision_wire_trace.py"), *args],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


class OptionalInstall(unittest.TestCase):
    def test_help_works_without_packages(self):
        result = cli("--help", without_packages=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--reported-hazard", result.stdout)

    def test_missing_packages_have_install_hint(self):
        result = cli("--demo", without_packages=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("requirements-wire.txt", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_missing_packages_keep_the_warning_without_claiming_investigation(self):
        result = cli("--demo", "--reported-hazard", "--json", without_packages=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("requirements-wire.txt", result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["status"], "REVIEW")
        self.assertTrue(report["reported_hazard"])
        self.assertEqual(report["decision_source"], "human_report")
        self.assertEqual(report["trace_status"], "UNAVAILABLE")
        self.assertEqual(report["evidence_refs"], [])
        self.assertEqual(report["queries"], [])

    def test_oversized_input_rejected_before_decoding(self):
        with patch.object(wire, "MAX_BYTES", 4), self.assertRaisesRegex(ValueError, "40 MiB"):
            wire.trace_image(b"12345")

    def test_human_warning_is_not_a_string_flag(self):
        with self.assertRaises(TypeError):
            wire.review_frame(b"", reported_hazard="false")


@unittest.skipUnless(READY, "Install requirements-wire.txt for offline wire review")
class WireReview(unittest.TestCase):
    def test_demo_reaches_real_review_without_network_or_model(self):
        data = wire.demo_frame()
        with (
            patch("socket.socket.connect", side_effect=AssertionError("Unexpected network use")),
            patch("subprocess.Popen", side_effect=AssertionError("Unexpected process")),
        ):
            result = wire.review_frame(data)
        self.assertEqual(result["status"], "REVIEW")
        self.assertEqual(result["decision_source"], "review_gate")
        self.assertTrue(result["review_required"])
        self.assertFalse(result["reported_hazard"])
        self.assertIsNone(result["citation"])
        self.assertEqual(result["evidence_refs"], ["sha256:" + sha256(data).hexdigest()])
        self.assertEqual(result["trace_status"], "CANDIDATES")
        self.assertGreater(result["leads"], 0)
        sections = result["geometry"]["sections"]
        self.assertEqual(len(sections), 2)
        for section, y in zip(sections, (147, 156), strict=True):
            self.assertEqual(section["inferred_gaps"], [[[228, y], [252, y]]])
            self.assertEqual(len(section["segments"]), 2)
        self.assertTrue(result["queries"])
        self.assertFalse(any(char.isdigit() for char in " ".join(result["queries"])))

    def test_preview_marks_endpoints_without_drawing_through_the_obstruction(self):
        result, preview = wire.preview_frame(wire.demo_frame())
        self.assertEqual(list(preview.size), result["geometry"]["render_size"])
        self.assertFalse(preview.info)
        for y in (147, 156):
            self.assertEqual(preview.getpixel((120, y)), (0, 168, 224))
            self.assertEqual(preview.getpixel((228, y)), (255, 160, 0))
            self.assertEqual(preview.getpixel((240, y)), (81, 81, 81))
        report, missing = wire.preview_frame(b"")
        self.assertIsNone(missing)
        self.assertTrue(report["review_required"])

    def test_single_edge_does_not_clear_a_frame_or_a_warning(self):
        from PIL import Image

        image = Image.new("L", (240, 180), 205)
        image.paste(28, (0, 0, 120, 180))
        stream = BytesIO()
        image.save(stream, "PNG")
        for flag in (False, True):
            with self.subTest(reported=flag):
                result = wire.review_frame(stream.getvalue(), reported_hazard=flag)
                self.assertEqual(result["geometry"]["sections"], [])
                self.assertEqual(result["trace_status"], "NO_CUE")
                self.assertEqual(result["status"], "REVIEW")
                self.assertTrue(result["review_required"])
                self.assertIs(result["reported_hazard"], flag)
                self.assertEqual("reported" in result["queries"][0], flag)
                self.assertIsNone(result["citation"])

    def test_corrupt_frame_keeps_prior_concern_without_inventing_evidence(self):
        for flag, status in ((False, "UNKNOWN"), (True, "REVIEW")):
            result = wire.review_frame(b"not a frame", reported_hazard=flag)
            self.assertEqual(result["status"], status)
            self.assertEqual(result["trace_status"], "UNAVAILABLE")
            self.assertIs(result["reported_hazard"], flag)
            self.assertTrue(result["review_required"])
            self.assertIsNone(result["geometry"])
            self.assertEqual(result["evidence_refs"], [])
            self.assertIsNone(result["citation"])

    def test_rejects_unexpected_automatic_decision_or_reference_change(self):
        from autonomous_investigator import AutonomousInvestigator

        with patch.object(AutonomousInvestigator, "investigate") as investigate:
            investigate.return_value.decision_source = "review_gate"
            investigate.return_value.citation = None
            for status, refs in (("CLEAR", []), ("REVIEW", ["unknown"])):
                investigate.return_value.status = status
                investigate.return_value.evidence_refs = refs
                with self.assertRaises(RuntimeError):
                    wire.review_frame(b"", reported_hazard=True)
                observation = investigate.call_args.args[0]
                self.assertTrue(observation.human_flag)
                self.assertEqual(observation.measurements, {})

    def test_file_cli_keeps_input_private_and_unchanged(self):
        from PIL import Image, PngImagePlugin

        with TemporaryDirectory() as temp:
            frame = Path(temp) / "private-location.png"
            metadata = PngImagePlugin.PngInfo()
            metadata.add_text("Comment", "sensitive-caption")
            with Image.open(BytesIO(wire.demo_frame())) as image:
                image.save(frame, pnginfo=metadata)
            original = frame.read_bytes()
            result = cli("--image", str(frame), "--reported-hazard", "--json")
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["status"], "REVIEW")
            self.assertEqual(report["source"], "local")
            self.assertTrue(report["reported_hazard"])
            self.assertEqual(report["evidence_refs"], ["sha256:" + sha256(original).hexdigest()])
            self.assertNotIn(frame.name, result.stdout + result.stderr)
            self.assertNotIn("sensitive-caption", result.stdout + result.stderr)
            self.assertEqual(frame.read_bytes(), original)
            self.assertEqual(list(frame.parent.iterdir()), [frame])

    def test_missing_image_has_nonzero_exit_even_with_a_warning(self):
        with TemporaryDirectory() as temp:
            frame = Path(temp) / "missing-private.png"
            result = cli("--image", str(frame), "--reported-hazard", "--json")
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertNotIn(frame.name, result.stdout + result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["status"], "REVIEW")
            self.assertEqual(report["trace_status"], "UNAVAILABLE")
            self.assertTrue(report["reported_hazard"])


if __name__ == "__main__":
    unittest.main()
