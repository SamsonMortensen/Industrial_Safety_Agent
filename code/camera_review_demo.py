"""Follow a synthetic smoke cue from an ordered scan to a pending review."""

from showcase import load_corpus
from autonomous_investigator import AutonomousInvestigator, HybridRetriever, Observation, TriggerEngine
from vision_smoke_review import review


SCORES = (0.08, 0.12, 0.50, 0.70, 0.09)
DESCRIPTION = "Possible smoke near a loading area. The source remains unconfirmed."


def replay(scores=SCORES):
    """Use one synthetic frame per score, in order, and stop at the first request."""
    def fetch(index):
        return {"frame": index, "score": scores[index]}

    queued, calls = review(fetch, len(scores), early=True)
    if queued is not True:
        return {"status": "UNKNOWN" if queued is None else "NO_CUE", "calls": calls,
                "evidence_refs": [], "queries": [], "leads": 0, "citation": None}

    # This scan visits every frame in order. The third call reads frame 3.
    reference = f"synthetic/camera-a/frame-{calls:03d}"
    observation = Observation(
        event_id="synthetic-smoke-review",
        timestamp="",
        source_id="synthetic/camera-a",
        summary=DESCRIPTION,
        changed=True,  # The queue just went from idle to pending.
        evidence_refs=[reference],
    )
    investigator = AutonomousInvestigator(
        HybridRetriever(load_corpus()),
        trigger_engine=TriggerEngine(sample_rate=0.0),
        policy_fn=None,
        reasoner=None,
    )
    result = investigator.investigate(observation)
    if (result.status != "REVIEW" or result.decision_source != "review_gate"
            or result.citation is not None or result.evidence_refs != [reference]):
        raise RuntimeError("Expected a pending review with its original frame reference.")
    return {"status": result.status, "calls": calls, "evidence_refs": result.evidence_refs,
            "queries": result.queries, "leads": len(result.candidates), "citation": result.citation}


def main():
    result = replay()
    print(f'Synthetic smoke cue on frame {result["calls"]} of {len(SCORES)}')
    print(DESCRIPTION)
    print("Frame reference", result["evidence_refs"][0])
    print(f'Local search returned {result["leads"]} leads for a reviewer.')
    print(f'{result["status"]} / Check the footage before drawing a conclusion.')
    print(f'Missing score -> {replay((None,))["status"]}')
    print(f'Below the cutoff -> {replay((0.08, 0.12))["status"]}')
    print("No model ran. No citation or label was assigned. No scene was cleared.")


if __name__ == "__main__":
    main()
