"""Offline box suggestions from one saved smoke pass. No second model call."""
from dataclasses import dataclass
from math import exp, isfinite, log
from struct import iter_unpack

from vision_smoke_review import CUTOFF


@dataclass(frozen=True, slots=True)
class Proposal:
    index: int
    score: float
    box: tuple[float, float, float, float] | None
    review_required = local_development_only = True
    automatic_label_allowed = training_allowed = automatic_adoption = False
    clearance = hazard_decision = None


def _decode(index, row):
    logit, x, y, width, height = row
    if not all(map(isfinite, row)) or min(width, height) < 0:
        raise ValueError("Check the saved smoke prediction.")
    p = exp(-abs(logit))
    score = (1. if logit >= 0 else p) / (1. + p)
    box = tuple(min(1., max(0., c)) for c in
                (x-width/2, y-height/2, x+width/2, y+height/2))
    if box[0] >= box[2] or box[1] >= box[3]:
        box = None
    return Proposal(index, score, box)


def _overlap(a, b):
    def area(box):
        return (box[2]-box[0]) * (box[3]-box[1])
    x = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    return (x*y) / (area(a) + area(b) - x*y)


def review(raw):
    """Return all queries in score order and up to three review suggestions.

    Input is the saved 900 by 5 float32 array from the frozen smoke reader.
    Only the strongest query can send a frame to review. Keep its place
    even if its box is missing. Alternatives can score below the cutoff.
    """
    if type(raw) is not bytes or len(raw) != 900 * 5 * 4:
        raise ValueError("Expected one complete saved smoke pass.")
    rows = list(iter_unpack("<5f", raw))
    queries = [_decode(i, r) for i, r in enumerate(rows)]
    # Use native logits so a rounded sigmoid tie cannot change first place.
    queries.sort(key=lambda q: -rows[q.index][0])
    # A tiny negative logit can round up to 0.5 after conversion.
    if rows[queries[0].index][0] < log(CUTOFF / (1 - CUTOFF)):
        return queries, ()
    picks = [queries[0]]
    for q in queries[1:]:
        if q.box is None or any(p.box and _overlap(p.box, q.box) >= .5 for p in picks):
            continue
        picks.append(q)
        if len(picks) == 3:
            break
    return queries, tuple(picks)
