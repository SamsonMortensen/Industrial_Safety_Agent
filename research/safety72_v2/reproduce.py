"""Replay the saved searches. I keep the original examples and the pilot separate."""

import argparse
import csv
import hashlib
import io
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUTS = ("planner", "summary", "section")
METHODS = INPUTS + ("protected", "unrestricted")
COHORTS = {"additional": (60, 28), "pilot_overlap": (12, 6)}
LOG = "a01f4e6b6b9d2faf7783fd0ee9a3876d073c275a3ef09387a979fd901a274301"
DATA = {
    "rankings.json": "c0799aee460f9b64995300d14e81b15c67f1007c8b5f193ba4c011bdfbe81c3c",
    "aggregates.json": "af74871405f9a5dc9e54fce6550027719b59d6a49ef950cc442f0ea351d44d0a",
}
FILES = {
    *DATA,
    "README.md",
    "controls.py",
    "mechanics.py",
    "reproduce.py",
    "roles.py",
    "verify_claims.py",
}


def stable(section):
    raw = json.dumps(section, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def fuse(lists, protect=True, limit=16):
    """I add up points for each section across the three saved searches.

    First place earns 1, second earns 1/2 and so on. This version of
    reciprocal rank fusion uses 1/rank and counts identical lists once.
    """
    if type(limit) is not int or not 1 <= limit <= 16 or type(protect) is not bool:
        raise ValueError("Use a whole depth between 1 and 16 and a Boolean protection flag.")
    if not isinstance(lists, dict):
        raise ValueError("Expected named rankings.")
    votes = defaultdict(list)
    seen = set()
    for name in INPUTS:
        seq = lists.get(name)
        if (
            not isinstance(seq, list)
            or len(seq) > 16
            or any(not isinstance(v, str) or not v for v in seq)
            or len(set(seq)) != len(seq)
        ):
            raise ValueError("Invalid ranking for " + name)
        if not seq and name == "planner":
            raise ValueError("The planner list is empty.")
        if not seq or tuple(seq) in seen:
            continue
        seen.add(tuple(seq))
        for rank, item in enumerate(seq, 1):
            votes[item].append(1 / rank)

    # What if I let the points decide first place too? I switch off just
    # this rule for the second combination. That's the ablation check.
    base = lists["planner"]
    first = base[:1] if protect else []
    position = {item: i for i, item in enumerate(base)}

    def order(item):
        # For tied scores I use the original order, then the section ID.
        return (-math.fsum(votes[item]), position.get(item, len(base)), item)

    return (first + sorted(set(votes) - set(first), key=order))[:limit]


def target_rank(row, method):
    """I use 17 to sort a miss below all 16 results. The miss still earns zero."""
    order = row["lists"][method]
    return order.index(row["target"]) + 1 if row["target"] in order else 17


def paired_metrics(rows, method):
    """I pair each result with the planner's result for the same description.

    A missing target means I have no answer to check. A target that the
    search missed stays in the denominator and earns zero.
    """
    pairs = [
        (target_rank(row, "planner"), target_rank(row, method))
        for row in rows
        if row["target"] is not None
    ]
    if not pairs:
        raise ValueError("No expected sections to score.")
    # I count moves into and out of the first four separately. A gain
    # and a loss can cancel out in the overall percentage (Hit Rate@4).
    return {
        "eligible": len(pairs),
        "hit_rate4": sum(after <= 4 for _, after in pairs) / len(pairs),
        "gained4": sum(before > 4 >= after for before, after in pairs),
        "lost4": sum(before <= 4 < after for before, after in pairs),
        # Here I score only the expected section in the finished list.
        # Averaging that score gives mean reciprocal rank (MRR@16).
        "mrr16": math.fsum(1 / after for _, after in pairs if after <= 16) / len(pairs),
    }


def scope(rows):
    results = {}
    for group in (*COHORTS, "all"):
        selected = [r for r in rows if group == "all" or r["group"] == group]
        labeled = [r for r in selected if r["target"] is not None]
        if group in COHORTS and (len(selected), len(labeled)) != COHORTS[group]:
            raise ValueError("Unexpected row or target count for " + group)
        counts = {
            name: {
                str(k): sum(r["target"] in r["lists"][name][:k] for r in labeled)
                for k in (1, 4, 16)
            }
            for name in METHODS
        }
        # A drop from fifth to sixth is invisible if I only count the first four.
        changes = Counter()
        for row in labeled:
            before = target_rank(row, "planner")
            after = target_rank(row, "protected")
            changes["improved" if after < before else "worse" if after > before else "equal"] += 1
        results[group] = dict(targets=len(labeled), depth=counts, changes=dict(changes))
    return results


def replay(rows):
    """I check both combined lists for all 72 descriptions, even those I can't score."""
    if not isinstance(rows, list) or len(rows) != 72 or len(set(map(stable, rows))) != 72:
        raise ValueError("Expected the 72 distinct saved rankings.")
    for row in rows:
        if (
            not isinstance(row, dict)
            or set(row) != {"group", "target", "lists"}
            or not isinstance(row["group"], str)
            or row["group"] not in COHORTS
            or not isinstance(row["lists"], dict)
            or set(row["lists"]) != set(METHODS)
        ):
            raise ValueError("Unexpected row structure or group.")
        for name, protect in (("protected", True), ("unrestricted", False)):
            if fuse(row["lists"], protect) != row["lists"][name]:
                raise ValueError("The combined order changed.")
        ids = [v for values in row["lists"].values() for v in values]
        if row["target"] is not None:
            ids.append(row["target"])
        if any(
            not isinstance(v, str) or len(v) != 64 or set(v) - set("0123456789abcdef") for v in ids
        ):
            raise ValueError("Unexpected section identifier.")
    return scope(rows)


def fixture(path):
    """I keep the lowest numbered entry so each exact description counts once."""
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != LOG:
        raise ValueError("The log differs from the pinned public input.")
    records = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
    selected = {}
    for entry in sorted(records, key=lambda row: int(row["Log_ID"].split("-")[1])):
        fields = (
            "Log_ID",
            "Timestamp",
            "Equipment_ID",
            "Equipment_Type",
            "Location",
            "Operator_Shift_Hours",
            "Payload_Weight_lbs",
            "Reported_Incident",
        )
        selected.setdefault(entry["Reported_Incident"], {k: entry[k] for k in fields})
    if len(records) != 1000 or len(selected) != 72:
        raise ValueError("Wrong fixture size.")
    return list(selected.values())


def package_bytes(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or linked package file.")
    # A Windows checkout can change line endings. Check the LF form everywhere.
    return path.read_bytes().replace(b"\r\n", b"\n")


def checked_data(root=HERE):
    manifest = json.loads(package_bytes(root / "manifest.json"))
    if not isinstance(manifest, dict) or set(manifest) != FILES:
        raise ValueError("Unexpected file list.")
    result = {}
    for name in sorted(FILES):
        raw = package_bytes(root / name)
        actual = hashlib.sha256(raw).hexdigest()
        if actual != manifest[name] or actual != DATA.get(name, actual):
            raise ValueError("Content changed in " + name)
        if name in DATA:
            result[name] = json.loads(raw)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "log", nargs="?", help="Optionally check the pinned daily_yard_log.csv locally."
    )
    args = parser.parse_args()
    try:
        package = checked_data()
        rows = package["rankings.json"]
        data = replay(rows)
        if data != package["aggregates.json"]["retrieval"]:
            raise ValueError("The retrieval totals changed.")
        if args.log:
            fixture(args.log)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        detail = str(exc) if type(exc) is ValueError else "Check the input files and the command."
        print("Replay stopped. " + detail, file=sys.stderr)
        return 1
    if args.log:
        print("Checked 1,000 public rows and selected 72 descriptions. No rows were printed.")
    print("Rebuilt two combinations for 72 saved rankings. All retrieval totals match.")
    columns = ("planner", "protected", "summary", "section", "unrestricted")
    for group in COHORTS:
        selected = [row for row in rows if row["group"] == group]
        d = data[group]
        print(f"\n{group}   {d['targets']} of {len(selected)} have an expected section.")
        print("Search            Top 1    Top 4   Top 16   Hit Rate@4   MRR@16   Gained   Lost")
        for name in columns:
            scores = paired_metrics(selected, name)
            counts = [f"{d['depth'][name][k]}/{d['targets']}" for k in ("1", "4", "16")]
            print(
                f"{name:<15}"
                + "".join(f"{v:>8}" for v in counts)
                + f"{scores['hit_rate4']:>13.1%}{scores['mrr16']:>9.4f}"
                + f"{scores['gained4']:>9}{scores['lost4']:>7}"
            )
        c = d["changes"]
        print(
            f"Protected vs planner by rank, {c.get('improved', 0)} up, "
            f"{c.get('worse', 0)} down, {c.get('equal', 0)} unchanged."
        )
    print("\nGained and lost count changes in the first four compared with the planner.")
    print(
        "This checks retrieval only. Model timings are historical. No human ratings are included."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
