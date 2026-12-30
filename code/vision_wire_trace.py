"""Opt-in, offline wire tracing for a frame selected by a reviewer."""

import argparse
import json
import sys
from io import BytesIO
from pathlib import Path

MAX_BYTES = 40 * 1024 * 1024
INSTALL = "Install the optional dependencies with python -m pip install -r requirements-wire.txt"
SCOPE = "Geometry only. Wire identity, clearance and energized state remain unknown."


def trace_image(data: bytes) -> dict:
    """Return measured sections and inferred gaps, or raise ValueError for unusable input."""
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_BYTES:
        raise ValueError("Expected one image of at most 40 MiB")
    from vision_wire_geometry import measure

    return measure(data)


def _pending(reported_hazard: bool) -> dict:
    """Retain a warning even if tracing or local review is unavailable."""
    return {
        "status": "REVIEW" if reported_hazard else "UNKNOWN",
        "decision_source": "human_report" if reported_hazard else "unavailable",
        "review_required": True,
        "reported_hazard": reported_hazard,
        "trace_status": "UNAVAILABLE",
        "geometry": None,
        "evidence_refs": [],
        "queries": [],
        "leads": 0,
        "citation": None,
        "scope": SCOPE,
    }


def review_frame(data: bytes, *, reported_hazard: bool = False) -> dict:
    """Attach trace evidence to an explicit request for review. Never dismiss a report."""
    if not isinstance(reported_hazard, bool):
        raise TypeError("reported_hazard must be a boolean")
    report = _pending(reported_hazard)
    try:
        geometry = trace_image(data)
    except ValueError:
        geometry = None

    # Keep unusable input distinct from a usable image with no supported ridges.
    if geometry is None and not reported_hazard:
        return report

    from autonomous_investigator import (
        AutonomousInvestigator,
        HybridRetriever,
        Observation,
        TriggerEngine,
    )
    from showcase import load_corpus

    refs = []
    sections = []
    if geometry is not None:
        refs = ["sha256:" + geometry["image_sha256"]]
        sections = geometry["sections"]
        report["trace_status"] = "CANDIDATES" if sections else "NO_CUE"
    summary = "Review possible electrical wire exposure."
    if reported_hazard:
        summary += " A person reported a possible hazard."
    if sections:
        summary += " Thin line features need visual inspection."
    elif geometry is None:
        summary += " The frame is unavailable."
    else:
        summary += " No supported line was traced."

    observation = Observation(
        event_id="wire-review-" + (geometry["image_sha256"] if geometry else "unavailable"),
        timestamp="",
        source_id="local-frame",
        summary=summary,
        changed=True,  # A new, explicitly requested review. No scene change is inferred.
        human_flag=reported_hazard,
        evidence_refs=refs.copy(),
        # Pixel geometry must not be compared with physical limits in the corpus.
        metadata={
            "trace_status": report["trace_status"],
            "trace_sections": len(sections) if geometry else None,
            "inferred_gaps": sum(len(s["inferred_gaps"]) for s in sections) if geometry else None,
        },
    )
    investigator = AutonomousInvestigator(
        HybridRetriever(load_corpus()),
        trigger_engine=TriggerEngine(sample_rate=0.0),
        policy_fn=None,
        reasoner=None,
    )
    result = investigator.investigate(observation)
    if (
        result.status != "REVIEW"
        or result.decision_source != "review_gate"
        or result.citation is not None
        or result.evidence_refs != refs
    ):
        raise RuntimeError("Expected a pending review with unchanged evidence references")
    report.update(
        status=result.status,
        decision_source=result.decision_source,
        geometry=geometry,
        evidence_refs=refs,
        queries=result.queries,
        leads=len(result.candidates),
    )
    return report


def preview_frame(data: bytes, *, reported_hazard: bool = False):
    """Return (review, in-memory preview). A failed trace has no preview."""
    report = review_frame(data, reported_hazard=reported_hazard)
    if report["geometry"] is None:
        return report, None

    from vision_wire_geometry import draw_sections

    return report, draw_sections(data, report["geometry"]["sections"])


def demo_frame() -> bytes:
    """An in-memory test pattern with two strands and a short interruption."""
    from PIL import Image, ImageDraw

    image = Image.new("L", (480, 320), 210)
    draw = ImageDraw.Draw(image)
    for row in (147, 156):
        draw.line((12, row, 467, row), fill=20)
    draw.rectangle((230, 0, 250, 319), fill=81)
    stream = BytesIO()
    image.save(stream, "PNG")
    return stream.getvalue()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="trace a synthetic test pattern")
    source.add_argument("--image", type=Path, help="read one local JPEG, PNG or WebP")
    parser.add_argument("--reported-hazard", action="store_true", help="retain a human warning")
    parser.add_argument("--json", action="store_true", help="include sampled coordinates")
    args = parser.parse_args(argv)
    try:
        if args.demo:
            data = demo_frame()
        else:
            try:
                with args.image.open("rb") as handle:
                    data = handle.read(MAX_BYTES + 1)
            except OSError:
                data = b""
        report = review_frame(data, reported_hazard=args.reported_hazard)
        exit_code = 1 if report["trace_status"] == "UNAVAILABLE" else 0
    except ModuleNotFoundError as exc:
        if exc.name not in {"PIL", "scipy", "numpy", "requests"}:
            raise
        print(INSTALL, file=sys.stderr)
        if not args.reported_hazard:
            return 2
        report = _pending(True)
        exit_code = 2
    report["source"] = "synthetic" if args.demo else "local"
    if args.json:
        print(json.dumps(report, sort_keys=True, allow_nan=False))
    else:
        print(f"{report['source']} / {report['trace_status']} / {report['status']}")
        if report["reported_hazard"]:
            print("Human warning retained.")
        if report["geometry"] is not None:
            sections = report["geometry"]["sections"]
            gaps = sum(len(s["inferred_gaps"]) for s in sections)
            print(f"{len(sections)} candidate sections, {gaps} inferred gaps.")
            print("Frame reference", report["evidence_refs"][0])
        print(SCOPE)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
