"""Replay synthetic observations and check published counts with no model calls."""
import json
from pathlib import Path
from struct import pack

from vision_pair_clock import pair_frames
from vision_smoke_proposals import review as boxes
from vision_smoke_review import review as scan


COUNTS = Path(__file__).resolve().parents[1] / "data" / "vision_review_counts.json"


def examples():
    first = [0, 25_000, 50_000, 75_000]
    second = [-1_000, 26_000, 76_000]
    pairs = pair_frames(first, second)

    # The third score would be enough to request a look. A later score
    # could still be higher, so use this shortcut only for a yes/no request.
    scores = [0.08, 0.12, 0.50, 0.70, 0.09]

    def fetch(i):
        return {"frame": i, "score": scores[i]}

    queued, calls = scan(fetch, len(scores), early=True)
    missing, _ = scan(lambda i: None, 1)

    # Two overlapping proposals describe the same region. Keep a separate
    # low-scoring suggestion available for the reviewer on this queued frame.
    rows = [(1., .25, .25, .25, .25), (.5, .25, .25, .25, .25),
            (-1., .75, .75, .125, .125)]
    raw = b"".join(pack("<5f", *row) for row in rows)
    raw += pack("<5f", -10, 0, 0, 0, 0) * (900 - len(rows))
    _, picks = boxes(raw)
    return dict(pairs=pairs, queued=queued, calls=calls, available=len(scores),
                missing=missing, suggestions=[p.index for p in picks])


def summarize(groups):
    """Check every subtotal before combining the two development groups."""
    keys = {"camera_pairs", "frames_reviewed", "marked_reviewed", "comparison_reviews", "first_box"}
    if (type(groups) is not list or len(groups) != 2
            or any(type(r) is not dict or set(r) != keys | {"group"} for r in groups)
            or [r["group"] for r in groups] != ["A", "B"]):
        raise ValueError("Expected two fixed-camera groups in order")
    for row in groups:
        if any(type(row[k]) is not int or row[k] < 0 for k in keys):
            raise ValueError("Counts must be nonnegative whole numbers")
        n = row["camera_pairs"]
        marked = row["marked_reviewed"]
        if (n == 0 or n != row["frames_reviewed"] or n != marked + row["comparison_reviews"]
                or row["first_box"] > marked):
            raise ValueError("The review counts do not balance")
    total = {k: sum(row[k] for row in groups) for k in sorted(keys)}
    total["marked_missed"] = total["camera_pairs"] - total["marked_reviewed"]
    return total


def main():
    sample = examples()
    print("Synthetic replay")
    print("Second-camera matches", sample["pairs"], "(None means unpaired)")
    if sample["queued"]:
        print(f'Review requested after {sample["calls"]} of {sample["available"]} scores.')
    print("Missing score", sample["missing"], "(unknown)")
    print("Distinct suggestions by index", sample["suggestions"])
    counts = summarize(json.loads(COUNTS.read_text(encoding="utf-8")))
    print("\nSaved development counts from two fixed-camera groups")
    print(f'{counts["marked_reviewed"]} of {counts["camera_pairs"]} marked frames reached review.')
    print(f'The first box matched the smoke annotation in {counts["first_box"]} of those {counts["marked_reviewed"]} marked frames.')
    print(f'{counts["marked_missed"]} marked frames missed review. The other {counts["comparison_reviews"]} slots went to comparison frames.')
    print("No model was run. No scene was cleared.")


if __name__ == "__main__":
    main()
