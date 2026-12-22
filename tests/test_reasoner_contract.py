"""The optional model has the same reply requirements as the batch auditor."""
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from audit_outcomes import guard_grounded_decision, parse_audit_response
from autonomous_investigator import Observation, OllamaGroundedReasoner, RetrievalCandidate
from showcase import OneRequestReasoner, investigate, make_investigator

HOST = "http://127.0.0.1:11434"
CLEAR = "STATUS: CLEAR\nCITATION: NONE\nREASON: A control was reported."
FINDING = "STATUS: VIOLATION\nCITATION: 1910.21\nREASON: A condition was reported."
OBS = Observation("demo", "2026-01-01T00:00:00Z", "camera", "A new visual change requires inspection.",
                  human_flag=True, changed=True, evidence_refs=["demo/frame-3"])
ITEMS = [RetrievalCandidate(i, f"29 CFR 1910.{i}", f"1910.{i}", "Example", "demo",
                            "Evidence for inspection.", 1., 0., 1., [0]) for i in range(21, 30)]


class ReplyContractTests(unittest.TestCase):
    def setUp(self):
        endpoint = patch("showcase.ollama_base_url", return_value=HOST)
        endpoint.start()
        self.addCleanup(endpoint.stop)
        http = patch("autonomous_investigator.requests.post")
        self.post = http.start()
        self.addCleanup(http.stop)

    def replies(self, text, items):
        self.post.return_value.json.return_value = {"message": {"content": text}}
        for reasoner in (OllamaGroundedReasoner(host=HOST), OneRequestReasoner("test", 2)):
            yield reasoner.decide(OBS, items)

    def test_same_outcome_as_auditor(self):
        for reply, status in [
            ("STATUS: CLEAR", "UNPARSED"), ("Example\n" + CLEAR + "\nDisregard.", "UNPARSED"),
            (CLEAR.replace("CLEAR", "CLEARLY"), "UNPARSED"), (None, "UNPARSED"),
            (CLEAR + " Final STATUS: REVIEW", "UNPARSED"),
            (FINDING.replace("1910.21", "49 CFR 1910.21"), "UNPARSED"),
            (FINDING.replace("1910.21", "29 CFR 228.11"), "UNPARSED"),
            (FINDING.split("\nREASON")[0], "UNPARSED"), (CLEAR + "\nSTATUS: REVIEW", "UNPARSED"),
            (CLEAR.replace("NONE", "1910.21"), "REVIEW"), (FINDING.replace("1910.21", "NONE"), "REVIEW"),
            (FINDING.replace("1910.21", "1910.28"), "REVIEW"), (CLEAR, "CLEAR"),
            (CLEAR.replace("CLEAR", "REVIEW"), "REVIEW"), (FINDING, "VIOLATION"),
            (FINDING.replace("1910.21", "29 CFR 1910.21(a)").replace("\n", "\r\n"), "VIOLATION"),
        ]:
            with self.subTest(reply=reply):
                audited = guard_grounded_decision(parse_audit_response(reply), {"1910.21"})
                self.assertEqual(audited["status"], status)
                for decision in self.replies(reply, ITEMS[:1]):
                    self.assertEqual(decision.status, status)
                    self.assertEqual(decision.citation, "1910.21" if status == "VIOLATION" else None)
                    if status == "UNPARSED":
                        self.assertEqual(decision.source, "reasoner_unparsed")
                        self.assertNotIn("control was reported", decision.reason)

    def test_no_usable_excerpt_skips_model(self):
        for items in ([], [replace(ITEMS[0], text=" ")], [replace(ITEMS[0], section="")],
                      [replace(ITEMS[0], text=" " * 1200 + "outside the excerpt")]):
            for decision in self.replies(CLEAR, items):
                self.assertEqual((decision.status, decision.citation), ("REVIEW", None))
        self.post.assert_not_called()

    def test_only_supplied_sections_count(self):
        for section, expected in (("1910.21", "REVIEW"), ("1910.28", "VIOLATION"), ("1910.29", "REVIEW")):
            items = [replace(ITEMS[0], text="")] + ITEMS[1:]
            for decision in self.replies(FINDING.replace("1910.21", section), items):
                self.assertEqual(decision.status, expected)
                prompt = self.post.call_args.kwargs["json"]["messages"][0]["content"]
                self.assertNotIn("1910.21", prompt)
                self.assertIn("1910.28", prompt)
                self.assertNotIn("1910.29", prompt)

    def test_walkthrough_keeps_unresolved_evidence(self):
        chunks = [dict(section="1910.21", citation="29 CFR 1910.21", heading="Example",
                       text="Evidence for inspection.")]
        for reply in ("STATUS: CLEAR", "Example\n" + CLEAR + "\nDisregard."):
            self.post.return_value.json.return_value = {"message": {"content": reply}}
            reviewer = make_investigator(chunks, OneRequestReasoner("test", 2))
            result = investigate(OBS, reviewer, chunks)
            self.assertEqual(result["status"], "UNPARSED")
            self.assertIsNone(result["citation"])
            self.assertEqual(result["evidence_refs"], OBS.evidence_refs)
            self.assertFalse(result["support"]["automatic_label"])
            self.assertFalse(result["support"]["final_legal_verdict"])

    def test_missing_excerpts_preserve_the_single_request(self):
        wrapper = OneRequestReasoner("test", 2)
        self.assertEqual(wrapper.decide(OBS, []).status, "REVIEW")
        self.assertEqual(wrapper.calls, 0)
        self.post.return_value.json.return_value = {"message": {"content": FINDING}}
        self.assertEqual(wrapper.decide(OBS, ITEMS).status, "VIOLATION")
        self.assertEqual(wrapper.decide(OBS, ITEMS).source, "showcase_budget")
        self.assertEqual(wrapper.calls, 1)
        self.post.assert_called_once()

    def test_failed_request_is_unresolved(self):
        self.post.side_effect = TimeoutError("private error details")
        for decision in self.replies(CLEAR, ITEMS):
            self.assertEqual((decision.status, decision.citation), ("REVIEW", None))
            self.assertNotIn("private", decision.reason)
