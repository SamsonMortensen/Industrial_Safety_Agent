# Offline smoke review demo

Run `python -B code/vision_review_demo.py` from the repository root.

The example pairs camera timestamps, requests review on the third of five scores and keeps two distinct boxes. A missing score stops the scan. It leaves the result unknown unless an earlier score already triggered review.

## Reading the saved results

The demo also checks the [saved counts](../data/vision_review_counts.json) from two groups of cameras in [Pyronear's Pyro-SDIS](https://huggingface.co/datasets/pyronear/pyro-sdis). Each camera contributed one marked smoke frame and one frame previously flagged as a false alarm. For these saved results, we ranked the frames in each group by the smoke score from Grounding DINO Base and sent the top half to review.

- **27 of 47** marked frames reached review. The other 20 review slots went to comparison frames.
- **9 of those 27** had a first box that matched the smoke annotation. A match required at least 50% intersection over union.

These results describe the selected examples only. The demo runs no detector and makes no safety decisions.
