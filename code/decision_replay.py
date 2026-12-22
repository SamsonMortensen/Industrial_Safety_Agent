"""Measure what the offline walkthrough decides on the public synthetic log."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from capture_retrieval_run import DATASET_SHA256, file_hash
from showcase import benchmark_observation, load_corpus, make_investigator

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "DECISION_REPLAY.md"
OBSERVED = (
    "Log_ID", "Equipment_ID", "Timestamp", "Reported_Incident", "Equipment_Type",
    "Location", "Operator_Shift_Hours", "Payload_Weight_lbs",
)


def summarize(rows, decisions):
    counts = Counter()
    matched = 0
    positive_texts = set()
    for row, result in zip(rows, decisions, strict=True):
        if row["Log_ID"] != result.event_id or row["Is_Violation"] not in {"0", "1"}:
            raise ValueError("The decision and its reference have to describe the same record.")
        if result.status not in {"CLEAR", "VIOLATION", "REVIEW"}:
            raise ValueError("Unexpected outcome in the model-free walkthrough.")
        positive = row["Is_Violation"] == "1"
        counts[positive, result.status] += 1
        if positive:
            positive_texts.add(row["Reported_Incident"])
            if result.status == "VIOLATION" and result.citation == row["Expected_Section"]:
                matched += 1

    def cells(positive):
        return tuple(counts[positive, status] for status in ("VIOLATION", "CLEAR", "REVIEW"))

    return {
        "positive": cells(True), "negative": cells(False), "matched": matched,
        "unique": len({r["Reported_Incident"] for r in rows}),
        "unique_positive": len(positive_texts),
    }


def replay():
    path = ROOT / "daily_yard_log.csv"
    if file_hash(path) != DATASET_SHA256:
        raise ValueError("This replay only accepts the published synthetic yard log.")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1000 or len({r["Log_ID"] for r in rows}) != len(rows):
        raise ValueError("Expected 1,000 distinct records.")

    investigator = make_investigator(load_corpus(), reasoner=None)
    decisions = []
    for row in rows:
        # Keep the label, hazard category and expected section out of the investigation.
        observed = {field: row[field] for field in OBSERVED}
        decisions.append(investigator.investigate(benchmark_observation(observed)))
    return summarize(rows, decisions)


def render(summary):
    pos = summary["positive"]
    neg = summary["negative"]
    total = tuple(a + b for a, b in zip(pos, neg))
    lines = [
        "| Reference | Flagged | Cleared | For review | Total |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, (flagged, cleared, review) in [
        ("Marked violation", pos), ("Other record", neg), ("All records", total)
    ]:
        lines.append(f"| {name} | {flagged} | {cleared} | {review} | {flagged + cleared + review} |")
    lines.extend([
        "",
        f"The rules made {sum(total[:2])} decisions on {sum(total):,} records. "
        f"That leaves {total[2]} for review.",
        f"The expected section matched on {summary['matched']} of {pos[0]} correctly flagged records.",
        f"The log contains {summary['unique']} distinct descriptions, including "
        f"{summary['unique_positive']} among the marked violations.",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check the published decision table.")
    args = parser.parse_args()
    output = render(replay())
    print(output)
    if args.check and REPORT.read_text(encoding="utf-8").count(output) != 1:
        raise SystemExit("The published decision table differs from this run.")


if __name__ == "__main__":
    main()
