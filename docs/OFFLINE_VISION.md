# From a camera cue to a review

I wanted to see what would reach a reviewer if a camera flagged possible smoke. Here is one example you can run without a camera or model.

## Follow one frame through the investigator

Use the [walkthrough environment](../README.md) with `requirements-showcase.txt` installed. From the repository root, run `python -B code/camera_review_demo.py`.

The [example](../code/camera_review_demo.py) uses five synthetic scores. The third score reaches the example cutoff of 0.50. The scan stops there even though the next score would be higher. We only needed the first request.

1. The review queue changes from idle to pending. That change triggers an investigation.
2. The investigator receives a sample description, “Possible smoke near a loading area. The source remains unconfirmed.” It keeps the frame reference `synthetic/camera-a/frame-003` with the observation.
3. The investigator searches the local corpus. The number of leads tells you how many results came back. The example leaves both the rule-based decision and the optional model off.
4. The result stays **REVIEW**, even if the search turns up nothing. Someone still needs to check the footage. The description and reference are synthetic. The program reads no images and assigns no citation or training label.

The command also shows two shorter scans. A missing score before the first request gives `UNKNOWN`. A complete scan below the cutoff gives `NO_CUE`. Neither result clears the scene.

## Try the scan by itself

Run `python -B code/vision_review_demo.py` from the repository root. This version uses only the Python standard library.

The example pairs camera timestamps, requests review on the third of five scores and keeps two distinct boxes. A missing score stops the scan. It leaves the result unknown unless an earlier score already triggered review.

## Reading the saved results

The demo also checks the [saved counts](../data/vision_review_counts.json) from two groups of cameras in [Pyronear's Pyro-SDIS](https://huggingface.co/datasets/pyronear/pyro-sdis). Each camera contributed one marked smoke frame and one frame previously flagged as a false alarm. For these saved results, we ranked the frames in each group by the smoke score from Grounding DINO Base and sent the top half to review.

- **27 of 47** marked frames reached review. The other 20 review slots went to comparison frames.
- **9 of those 27** had a first box that matched the smoke annotation. A match required at least 50% intersection over union.

Those counts describe the selected examples only. Ranking a group and taking the top half uses a different rule from stopping at 0.50. The saved counts cannot tell us how well that cutoff would work. The command checks the arithmetic without rerunning the detector or matching the boxes again.
