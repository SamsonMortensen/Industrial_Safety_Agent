"""Pair two camera streams only when their timestamps agree both ways."""


def _check_clock(times):
    if type(times) is not list or len(times) > 1_000_000:
        raise ValueError("Each clock needs a list of at most one million timestamps")
    for i, t in enumerate(times):
        if type(t) is not int or not -(1 << 63) <= t < (1 << 63):
            raise ValueError("Use signed 64-bit integer microseconds")
        if i and t <= times[i-1]:
            raise ValueError("Frame timestamps must increase strictly")


def _unique(times, index, target, gap):
    # Only the immediate neighbors could tie or beat this candidate.
    return ((index == 0 or abs(times[index-1] - target) > gap)
            and (index+1 == len(times) or abs(times[index+1] - target) > gap))


def pair_frames(first_us, second_us, *, max_skew_us=10_000):
    """Return a second-camera index or None for each first-camera frame.

    Both timestamp lists must use one origin. Keep only unique mutual nearest
    neighbors within the inclusive tolerance. Never reuse a frame or substitute
    the next best match. A clock match alone cannot establish visibility.
    """
    if type(max_skew_us) is not int or not 0 <= max_skew_us <= 1_000_000:
        raise ValueError("Specify a tolerance from zero to one million microseconds")
    _check_clock(first_us)
    _check_clock(second_us)
    pairs = [None] * len(first_us)
    i = j = 0
    while i < len(first_us) and j < len(second_us):
        a, b = first_us[i], second_us[j]
        gap = abs(a - b)
        if (gap <= max_skew_us and _unique(first_us, i, b, gap)
                and _unique(second_us, j, a, gap)):
            pairs[i] = j
        # Later frames can only get farther from the earlier timestamp.
        if a <= b:
            i += 1
        if b <= a:
            j += 1
    return tuple(pairs)
