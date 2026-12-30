"""Count which events have a sampled frame on a synthetic clock."""

import argparse
from dataclasses import dataclass
from pathlib import Path

CLOCK = tuple(range(240))


def sample_times(ticks, *, centered):
    """Choose eight actual timestamps. On a tie I use the earlier frame."""
    times = tuple(ticks)
    if (len(times) < 8 or any(type(t) is not int or t < 0 for t in times)
            or any(a >= b for a, b in zip(times, times[1:]))):
        raise ValueError("Use at least eight increasing, nonnegative integer timestamps.")

    first, last = times[0], times[-1]
    # Scale both sides by the denominator so even an exact tie stays exact.
    denominator = 16 if centered else 7
    offsets = range(1, 16, 2) if centered else range(8)
    selected = []
    for offset in offsets:
        target = first * denominator + offset * (last - first)
        selected.append(min(times, key=lambda t: abs(denominator * t - target)))
    if len(set(selected)) != 8:
        raise ValueError("Two targets chose the same frame. I need eight distinct frames.")
    return tuple(selected)


@dataclass(frozen=True)
class Counts:
    both: int
    endpoints_only: int
    centers_only: int
    neither: int

    @property
    def total(self):
        return self.both + self.endpoints_only + self.centers_only + self.neither

    @property
    def empty_endpoints(self):
        return self.neither + self.centers_only

    @property
    def empty_centers(self):
        return self.neither + self.endpoints_only


def overlaps(samples, start, duration):
    return any(start <= t < start + duration for t in samples)


def compare(duration, margin=0):
    """Try each start once. A margin leaves context on each side of the event."""
    if (type(duration) is not int or duration < 1 or type(margin) is not int
            or margin < 0 or duration + 2 * margin > len(CLOCK)):
        raise ValueError("The event and its margins must fit inside the clip.")
    endpoints = sample_times(CLOCK, centered=False)
    centers = sample_times(CLOCK, centered=True)
    both = endpoints_only = centers_only = neither = 0
    for start in range(margin, len(CLOCK) - margin - duration + 1):
        a = overlaps(endpoints, start, duration)
        b = overlaps(centers, start, duration)
        if a and b:
            both += 1
        elif a:
            endpoints_only += 1
        elif b:
            centers_only += 1
        else:
            neither += 1
    return Counts(both, endpoints_only, centers_only, neither)


def report():
    lines = [
        "| Event length (frames) | Context on each side (frames) | Starts | Empty with endpoints | Empty with centers |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for width, margin in [(1, 0), (3, 0), (15, 0), (15, 15), (30, 0), (60, 0)]:
        counts = compare(width, margin)
        a, b, n = counts.empty_endpoints, counts.empty_centers, counts.total
        lines.append(f"| {width} | {margin} | {n} | {a} ({a / n:.1%}) | {b} ({b / n:.1%}) |")
    default = compare(15)
    lines.extend([
        "",
        f"For the half-second event with all {default.total} starts, both schedules caught a frame "
        f"in {default.both} cases. Only endpoints did in {default.endpoints_only}, only centers did "
        f"in {default.centers_only}, and neither did in {default.neither}.",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check the table in the study README.")
    args = parser.parse_args()
    print("Synthetic timing only. Empty means no sampled frame fell inside the event.")
    print("Endpoints", sample_times(CLOCK, centered=False))
    print("Centers  ", sample_times(CLOCK, centered=True))
    output = report()
    print()
    print(output)
    if args.check:
        readme = Path(__file__).with_name("README.md").read_text(encoding="utf-8")
        if readme.count(output) != 1:
            raise SystemExit("The published table differs from this replay.")
        print("\nThe published counts match.")


if __name__ == "__main__":
    main()
