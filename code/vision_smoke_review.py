"""Offline smoke queue checks. An unqueued clip still has no clearance.

Use early exit only for the original peak threshold on an ordered clip.
A first crossing cannot supply the strongest box or a persistence score.
"""
import math

# Only for the synthetic example. No live camera settings are loaded.
CUTOFF = 0.50


def review(fetch, frames, *, samples=None, early=False):
    """Fetch only selected ordinals. Return (request, calls) with None for unavailable evidence.

    A request depends only on the existence of one qualifying score. A gap
    stops the scan. Keep a request we already saw. Otherwise return None.
    An unrequested clip remains unresolved. Never use early exit for ranking.
    """
    k = frames if samples is None else samples
    if (type(frames) is not int or type(k) is not int or not 1 <= k <= frames
            or type(early) is not bool or (early and k != frames)):
        raise ValueError("Invalid scan schedule")
    queued = False
    for i in range(k):
        # Midpoint of each equal-width temporal bin, zero based.
        index = ((2 * i + 1) * frames) // (2 * k)
        try:
            frame = fetch(index)
        except (LookupError, OSError, EOFError):
            return (True if queued else None), i + 1
        if (type(frame) is not dict or type(frame.get("frame")) is not int
                or frame["frame"] != index):
            return (True if queued else None), i + 1
        score = frame.get("score")
        if type(score) not in (float, int) or not 0 <= score <= 1 or not math.isfinite(score):
            return (True if queued else None), i + 1
        if score >= CUTOFF:
            queued = True
            if early:
                return True, i + 1
    return queued, k
