"""Small made-up examples let me check both sides of a rule."""

import sys
import unittest
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

if __package__:
    from .mechanics import compare_case, operand
    from .reproduce import checked_data, fuse, paired_metrics, replay
    from .roles import options, parse, spec
    from .verify_claims import (
        equal_quantity,
        cite_checks,
        concerns,
        inspect_answer,
        quantities,
        quote_path,
        scope_review,
    )
else:
    from mechanics import compare_case, operand
    from reproduce import checked_data, fuse, paired_metrics, replay
    from roles import options, parse, spec
    from verify_claims import (
        equal_quantity,
        cite_checks,
        concerns,
        inspect_answer,
        quantities,
        quote_path,
        scope_review,
    )


def flags(s, event="Neutral description", source=""):
    return concerns(s, event, [dict(section="X", text=source)], "REVIEW", "11.4")[0]


def numeric(event, source):
    return compare_case(
        dict(
            observed=dict(Reported_Incident=event),
            excerpts=[dict(section="Y", rank=1, text=source)],
        )
    )


class Controls(unittest.TestCase):
    def test_control(self):
        self.assertIn(
            "restoration_unestablished", flags("The route was restored.", "A spill was captured.")
        )
        self.assertNotIn(
            "restoration_unestablished",
            flags("Verify whether it was restored.", "A spill was captured."),
        )

    def test_absence(self):
        self.assertIn("absence_inference", flags("No evidence of exposure means this was safe."))
        self.assertNotIn("absence_inference", flags("No evidence was submitted."))

    def test_metadata(self):
        def scope(report):
            return scope_review(
                report, {"Equipment_Type": "Forklift"}, "The forklift was overloaded.", []
            )["unresolved"]

        self.assertTrue(any("equipment field" in s for s in scope("A ladder was bent.")))
        self.assertFalse(any("equipment field" in s for s in scope("A forklift was moved.")))

    def test_material(self):
        rule = "Natural and synthetic fiber rope slings."
        text = "This violates the marking requirement."
        self.assertIn("sling_material_unestablished", flags(text, "Sling used.", rule))
        self.assertNotIn("sling_material_unestablished", flags(text, "Synthetic sling used.", rule))

    def test_dimensions(self):
        rule = "Work less than 6 feet from the roof edge."
        different = numeric("On a roof at eight feet.", rule)[0]["candidates"][0]
        self.assertEqual(different["relation"], "different quantity")
        self.assertIsNone(different["inequality_only"])
        self.assertTrue(
            numeric("Work four feet from the roof edge.", rule)[0]["candidates"][0][
                "inequality_only"
            ]
        )
        self.assertFalse(
            numeric("Work six feet from the roof edge.", rule)[0]["candidates"][0][
                "inequality_only"
            ]
        )

    def test_tolerance(self):
        rule = "The top edge height of top rails are 40 inches (102 cm), plus or minus 2 inches."
        for n, ok in [(37, False), (38, True), (42, True), (43, False)]:
            candidates = numeric("Guardrail measured " + str(n) + " inches.", rule)[0]["candidates"]
            self.assertEqual(len(candidates), 1)
            self.assertEqual(candidates[0]["interval"]["within"], ok)

    def test_time(self):
        self.assertIn(
            "removal_timing_unestablished",
            flags("Removed before use.", "Sling removed and destroyed."),
        )
        self.assertNotIn(
            "removal_timing_unestablished",
            flags("Removed before use.", "Sling removed before use."),
        )
        self.assertIn(
            "shift_is_not_consecutive_duty",
            flags("Worked 13 hours.", "Train employee remained on duty."),
        )
        self.assertNotIn(
            "shift_is_not_consecutive_duty",
            flags("Worked 13 hours.", "Train employee remained on duty for 13 consecutive hours."),
        )

    def test_unsupported_limit(self):
        self.assertIn("unavailable_shift_rule", flags("Shift hours exceed standard limits."))
        self.assertNotIn("unavailable_shift_rule", flags("Shift hours recorded."))

    def test_paths(self):
        sec = "888.12"
        blocks = [
            dict(index=0, text="(a) This practice. (3) Control."),
            dict(index=1, text="(ii) Verify that guard."),
        ]
        context = {sec: dict(chunks=blocks)}
        q = quote_path(sec, "Verify that guard", context)
        self.assertEqual(q["candidate"], ["a", "3", "ii"])

        def result(sub):
            return cite_checks(sec + sub, [dict(section=sec, text="")], q, sec)[0]["verdict"]

        self.assertEqual(result("(b)(ii)"), "quote_parent_conflict")
        self.assertEqual(result("(a)(3)(ii)"), "matches_candidate_path")
        blocks.append(dict(index=2, text="Verify that guard."))
        self.assertIsNone(quote_path(sec, "Verify that guard", context))

    def test_combination(self):
        a = dict(planner=["p", "q", "r"], summary=["r", "q", "p"], section=["r", "p", "q"])
        self.assertEqual(fuse(a)[0], "p")
        self.assertEqual(fuse(a, False)[0], "r")
        a["section"] = a["summary"]
        self.assertEqual(fuse(a, False)[0], "p")
        with self.assertRaises(ValueError):
            fuse(dict(a, planner=["a", "a"]))

    def test_constrained(self):
        r = dict(
            original=dict(
                observed=dict(Reported_Incident="A panel door swung open."), status="CLEAR"
            ),
            diagnostics=dict(topics=[dict(topic="enclosure")]),
        )
        self.assertFalse(parse(r, "extract", "0|A panel door was shut")["valid"])
        self.assertTrue(parse(r, "extract", "0|A panel door swung open.")["valid"])
        self.assertFalse(parse(r, "resolve", "99")["valid"])

    def test_replay(self):
        saved = checked_data()
        rows = saved["rankings.json"]
        self.assertEqual(replay(rows), saved["aggregates.json"]["retrieval"])
        unlabeled = next(row for row in rows if row["target"] is None)
        with self.assertRaises(ValueError):
            replay([row for row in rows if row != unlabeled])
        with self.assertRaises(ValueError):
            replay(rows + [unlabeled])

    def test_negative_observation(self):
        report = "The guard was not removed from the opening."
        row = dict(
            original=dict(observed=dict(Reported_Incident=report)), diagnostics=dict(topics=[])
        )
        self.assertFalse(parse(row, "extract", "0|removed from the opening")["valid"])
        self.assertTrue(parse(row, "extract", "0|" + report)["valid"])
        self.assertFalse(parse(row, "resolve", "1" * 5000)["valid"])
        self.assertFalse(parse(row, "other", "1")["valid"])

    def test_multiple_distances(self):
        result = numeric(
            "The roof is 25 feet high and I stood 4 feet from the roof edge.",
            "Work less than 6 feet from the roof edge.",
        )
        self.assertIsNone(result[0]["candidates"][0]["inequality_only"])
        self.assertTrue(result[1]["candidates"][0]["inequality_only"])

    def test_partial_numbers(self):
        for text in ("twenty-one hours", "1,500 pounds", "1/2 inch", "-2 feet"):
            self.assertEqual(list(quantities(text)), [])

    def test_matching_words(self):
        data = dict(
            observed=dict(Reported_Incident="An unsecured cover."),
            status="REVIEW",
            citation="NONE",
            excerpts=[dict(text="cover_1", section="X", rank=1)],
        )
        answer = dict(explanation="secured cover.", status="REVIEW", citation="NONE")
        first = inspect_answer(data, answer, {})["claims"][0]
        self.assertIsNone(first["observation_literal"])
        self.assertEqual(first["candidate_passages"], [])


class SearchTests(unittest.TestCase):
    def test_invalid_rankings(self):
        rows = checked_data()["rankings.json"]
        next(r for r in rows if r["target"] is None)["group"] = "other"
        with self.assertRaisesRegex(ValueError, "group"):
            replay(rows)
        with self.assertRaises(ValueError):
            replay([])
        with self.assertRaises(ValueError):
            fuse(dict(planner=["a"], section="cd", summary=["b"]))

    def test_combined_order_checked_even_without_a_target(self):
        rows = checked_data()["rankings.json"]
        row = next(r for r in rows if r["target"] is None)
        # The hit rate would look the same if this unscored list changed.
        # I still want the replay to catch the change.
        row["lists"]["protected"].reverse()
        with self.assertRaisesRegex(ValueError, "combined order"):
            replay(rows)

    def test_cutoff_and_missing_targets(self):
        def row(before, after, target="x"):
            return dict(target=target, lists=dict(planner=before, protected=after))

        fourth = list("abcx")
        fifth = list("abcdx")
        unlabeled = row([], [], None)
        # I check both directions at the cutoff. A move from fifth to fourth
        # adds a hit. A move from fourth to fifth takes one away.
        pairs = [
            row(fifth, fourth),
            row(fourth, fifth),
            row(["x"], list("abcdefghijklmnop")),
            row([], list("abcdefghijklmno") + ["x"]),
            unlabeled,
        ]
        scores = paired_metrics(pairs, "protected")
        self.assertEqual(scores["eligible"], 4)
        self.assertEqual(scores["gained4"], 1)
        self.assertEqual(scores["lost4"], 2)
        self.assertEqual(scores["hit_rate4"], 1 / 4)
        self.assertAlmostEqual(scores["mrr16"], (1 / 4 + 1 / 5 + 0 + 1 / 16) / 4)
        with self.assertRaises(ValueError):
            paired_metrics([unlabeled], "protected")

    def test_paired_results(self):
        rows = checked_data()["rankings.json"]
        totals = replay(rows)
        # Each pair holds the average rank score (MRR@16) from the original run.
        # I check the 28 additional descriptions and the 6 pilot cases separately.
        expected = {
            "planner": (0.496960, 0.363889),
            "protected": (0.529260, 0.381944),
            "summary": (0.513259, 0.340278),
            "section": (0.558603, 0.516667),
            "unrestricted": (0.529260, 0.381944),
        }
        for index, group in enumerate(("additional", "pilot_overlap")):
            selected = [r for r in rows if r["group"] == group]
            n = (28, 6)[index]
            depth = totals[group]["depth"]
            for method, mrr in expected.items():
                with self.subTest(group=group, method=method):
                    stats = paired_metrics(selected, method)
                    self.assertEqual(stats["eligible"], n)
                    self.assertEqual(stats["hit_rate4"], depth[method]["4"] / n)
                    self.assertEqual(round(stats["mrr16"], 6), mrr[index])
                    net = depth[method]["4"] - depth["planner"]["4"]
                    self.assertEqual(stats["gained4"] - stats["lost4"], net)
                    self.assertEqual(stats["lost4"], 0)


class SuggestionTests(unittest.TestCase):
    def setUp(self):
        self.report = "The guard was not removed from the opening."
        self.row = dict(
            original=dict(observed=dict(Reported_Incident=self.report), status="REVIEW"),
            diagnostics=dict(topics=[dict(topic="enclosure")]),
        )

    def test_quote_format(self):
        self.assertFalse(parse(self.row, "extract", "0|removed from the opening")["valid"])
        self.assertTrue(parse(self.row, "extract", "0|" + self.report)["valid"])
        self.assertFalse(parse(self.row, "extract", "\u00b2|removed from the opening")["valid"])
        for text, valid in [
            ("A" * 7, False),
            ("A" * 8, True),
            ("A" * 140, True),
            ("A" * 141, False),
            ("A lorry | B door", False),
        ]:
            with self.subTest(length=len(text)):
                self.row["original"]["observed"]["Reported_Incident"] = text
                self.assertEqual(parse(self.row, "extract", "0|" + text)["valid"], valid)
        self.assertIn("{8,140}", spec(self.row, "extract", {})[1])

    def test_question_choices(self):
        self.assertFalse(parse(self.row, "extra", "1")["valid"])
        self.assertFalse(parse(self.row, "resolve", "7" * 5000)["valid"])
        self.assertEqual(parse(self.row, "resolve", "1")["question"], options(self.row)[0])
        self.assertEqual(parse(self.row, "resolve", "0"), dict(valid=True, question=""))

    def test_unknown_topic_does_not_shift_choices(self):
        self.row["diagnostics"]["topics"].insert(0, dict(topic="unknown"))
        with self.assertRaisesRegex(ValueError, "topic"):
            spec(self.row, "extract", {})
        self.assertFalse(parse(self.row, "extract", "0|" + self.report)["valid"])
        self.assertEqual(parse(self.row, "resolve", "1"), dict(valid=False, question=""))


class EvidenceTests(unittest.TestCase):
    def test_weights_and_citations(self):
        self.assertFalse(cite_checks("The weight was 12000 pounds.", [], None, "NONE"))
        self.assertEqual(cite_checks("Section 21103", [], None, "NONE")[0]["written"], "21103")
        self.assertTrue(cite_checks("\u00a7 12", [], None, "NONE"))

    def test_statement_polarity(self):
        def warnings(text):
            return concerns(text, "A machine stopped.", [], "REVIEW", "8")[0]

        self.assertNotIn(
            "absence_inference",
            warnings("No evidence of movement never proves the guard was fitted."),
        )
        self.assertIn(
            "absence_inference", warnings("No evidence of movement proves the guard was fitted.")
        )
        self.assertNotIn("categorical_reassurance", warnings("The machine was not compliant."))

    def test_phrase_boundaries(self):
        def claim(sentence, report, excerpt=""):
            case = dict(
                observed=dict(Reported_Incident=report),
                excerpts=[dict(section="X", rank=1, text=excerpt)],
                status="REVIEW",
                citation="NONE",
            )
            answer = dict(status="REVIEW", citation="NONE", explanation=sentence)
            return inspect_answer(case, answer, {})["claims"][0]

        self.assertIsNone(claim("secured.", "unsecured.")["observation_literal"])
        self.assertFalse(claim("Cable guard.", "Observed.", "cable_1")["candidate_passages"])
        self.assertNotEqual(
            claim("Guard removed.", "Not Guard removed.")["disposition"], "literal report"
        )
        self.assertEqual(claim("Guard removed.", "Guard removed.")["disposition"], "literal report")

    def test_authority_quotes(self):
        for source, excerpt, quote, accepted in [
            ("unsecured guard", "unsecured guard", "secured guard", False),
            ("not removed", "removed", "removed", False),
            ("not removed", "not removed", "not removed", True),
            ("guard and guard", "guard", "guard", False),
            ("guarded", "guarded", "guard", False),
            ("guard in place", "guard in place", "guard", True),
        ]:
            with self.subTest(source=source, quote=quote):
                case = dict(
                    observed=dict(Reported_Incident="A machine stopped."),
                    excerpts=[dict(section="X", rank=1, text=excerpt)],
                    status="REVIEW",
                    citation="X",
                )
                answer = dict(
                    status="REVIEW",
                    citation="X",
                    explanation="Check the guard.",
                    authority_quote=quote,
                )
                context = {"X": dict(chunks=[dict(index=0, text="(a) " + source)])}
                result = inspect_answer(case, answer, context)
                self.assertEqual("authority_quote_unmatched" not in result["checks"], accepted)
                self.assertEqual(result["authority_range"] is not None, accepted)
                self.assertEqual(quote_path("X", quote, context) is not None, accepted)

    def test_repeated_section(self):
        excerpts = [dict(section="X", text="ladder"), dict(section="X", text="barrier")]
        self.assertEqual(scope_review("A ladder.", {}, "", excerpts)["overlap"]["X"], ["ladder"])

    def test_dimensions_and_bounds(self):
        def measurements(s):
            return list(operand(s, {}))

        pair = measurements("The roof is 25 feet high and the worker is 4 feet from the roof edge.")
        self.assertNotEqual(pair[0]["quantity"], "edge distance")
        self.assertEqual(pair[1]["quantity"], "edge distance")
        bound = measurements("The worker was at least 5 feet from the roof edge.")
        self.assertNotEqual(bound[0]["qualifier"], "as written")
        width = measurements("The guardrail was 2 inches wide.")
        self.assertTrue(width)
        self.assertNotEqual(width[0]["quantity"], "rail height")
        self.assertTrue(equal_quantity(("4", "ft"), ("4.0", "ft")))
        self.assertFalse(equal_quantity(("4", "ft"), ("4.0", "in")))


if __name__ == "__main__":
    unittest.main()
