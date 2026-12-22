"""Changing the location must not turn a PPE report into a boundary crossing."""

import csv
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from hybrid_policy import evaluate_event
from showcase import benchmark_observation, load_corpus, make_investigator


REPORT = "Employee worked exposed live parts with no protective equipment in use"


def decision(text, location="High-Voltage Line B"):
    return evaluate_event({
        "Reported_Incident": text, "Location": location, "Equipment_Type": "Gantry Crane",
    })


class ElectricalEvidenceTests(unittest.TestCase):
    def test_public_walkthrough_selects_the_section_for_the_reported_condition(self):
        with (ROOT / "daily_yard_log.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows = [row for row in csv.DictReader(handle) if row["Reported_Incident"] == REPORT]
        self.assertEqual({row["Log_ID"] for row in rows}, {"LOG-1132", "LOG-1150", "LOG-1162"})
        investigator = make_investigator(load_corpus())
        for row in rows:
            with self.subTest(event=row["Log_ID"]):
                result = investigator.investigate(benchmark_observation(row))
                self.assertTrue({"1910.333", "1910.335"} <= {c["section"] for c in result.candidates})
                self.assertEqual((result.status, result.citation), ("VIOLATION", "1910.335"))
                self.assertEqual(result.decision_source, "deterministic_policy")
                self.assertIn("protective equipment", result.reason)
                self.assertNotIn("restricted area", result.reason)

    def test_electrical_protection_comes_from_the_report(self):
        for text in (
            REPORT,
            "A technician worked on exposed energized parts without PPE.",
            "The workers were working on the exposed live circuit parts without wearing PPE.",
            "An electrician is working on unguarded energised conductors with no electrical protective equipment.",
            "WORKERS worked on exposed live parts\nwithout personal protective equipment.",
        ):
            for location in ("", "Wheel Shop", "High-Voltage Line B"):
                with self.subTest(text=text, location=location):
                    result = decision(text, location)
                    self.assertEqual((result.status, result.citation), ("VIOLATION", "1910.335"))
                    self.assertEqual(result.rule, "electrical_ppe")

    def test_ambiguous_missing_or_contradictory_facts_need_review(self):
        for text in (
            "No employee worked on exposed live parts without PPE.",
            "The employee never worked on exposed live parts without PPE.",
            "If an electrician worked on exposed energized parts without PPE, report it.",
            "Did the employee work on exposed live parts without PPE?",
            "A worker worked on exposed live parts without PPE?",
            "A worker worked on exposed energized parts with PPE.",
            "A technician worked on exposed live parts.",
            "An employee worked on exposed live parts without PPE issues.",
            "An employee worked on exposed live parts. A visitor had no PPE.",
            "A worker worked on exposed energized parts with no protective equipment missing.",
            "The employee worked on de-energized parts without PPE.",
            "Work performed on an energised circuit without insulating gloves issued",
            "A worker reported that an employee worked on exposed live parts without PPE.",
            "No protective equipment was in use.",
            "Exposed live parts with no protective equipment in use.",
            REPORT + "; controls observed: insulating gloves and face protection",
            REPORT + ". The worker confirmed protective equipment was used.",
            REPORT + "; the circuit was de-energized before work.",
        ):
            with self.subTest(text=text):
                result = decision(text)
                self.assertEqual((result.status, result.citation), ("REVIEW", None))

    def test_an_approach_section_cannot_substitute_for_missing_ppe_evidence(self):
        only_approach = [{
            "section": "1910.333", "citation": "29 CFR 1910.333",
            "heading": "Selection and use of work practices.",
            "text": "An employee worked around exposed live parts.",
        }]
        observation = benchmark_observation({
            "Log_ID": "example", "Equipment_ID": "equipment", "Timestamp": "",
            "Reported_Incident": REPORT, "Equipment_Type": "Crane", "Location": "Wheel Shop",
            "Operator_Shift_Hours": 2, "Payload_Weight_lbs": 0,
        })
        result = make_investigator(only_approach).investigate(observation)
        self.assertEqual((result.status, result.citation), ("REVIEW", None))
        self.assertIn("1910.335", result.reason)

    def test_specific_approach_and_control_reports_still_use_their_own_evidence(self):
        for text in (
            "The crane mast approached exposed energized parts without protective measures.",
            "The crane worked within four feet of an energized overhead conductor.",
            "A boom passed inside the posted live-line clearance boundary.",
        ):
            with self.subTest(text=text):
                result = decision(text)
                self.assertEqual((result.status, result.citation), ("VIOLATION", "1910.333"))
                self.assertNotIn("entered the restricted area", result.reason)
        controlled = decision("The circuit was de-energized, locked out, tested, and grounded before work.")
        self.assertEqual((controlled.status, controlled.citation), ("CLEAR", None))
