# Follow a line through an obstruction

**Experimental feature.** Use this module to inspect image geometry. It cannot establish whether a wire is present or whether a scene is safe.

A thin line disappears behind a thick strip. Where does the visible evidence end? The [optional tracer](../code/vision_wire_trace.py) marks both ends and leaves the unseen pixels alone. It sends a frame selected by a reviewer through the agent's existing local review workflow.

## Try it in a separate environment

Use a clean public checkout with Python 3.11 through 3.14. From the repository root, activate a fresh virtual environment and run the following commands. The ordinary showcase and analysis installations stay unchanged.

```sh
python -B code/check_public_checkout.py
python -m pip install --only-binary=:all: -r requirements-wire.txt
python -m pip check
python -B code/vision_wire_trace.py --demo
python -B -m unittest discover -s tests -p "test_*wire*.py" -v
```

The demo builds a 480 by 320 image in memory. Two dark strands run across a light background. A vertical strip obscures both between columns 230 and 250. Look for these two lines of output.

```text
synthetic / CANDIDATES / REVIEW
2 candidate sections, 2 inferred gaps.
```

Use `--demo --json` to inspect the coordinates. The first section ends its left run at (228, 147) and starts its right run at (252, 147). The second does the same at row 156. Each gap lives in `inferred_gaps`, separate from the supported `segments`. The frame reference fingerprints the encoded input bytes, which can differ between image encoders.

## Review a selected frame

```sh
python -B code/vision_wire_trace.py --image "frame.jpg" --reported-hazard --json
```

Use `--reported-hazard` when a person has already raised a concern. Omit it otherwise. The review runs in memory. It does not enqueue a job, notify anyone, call a hosted service, load model weights or write to a training set.

| Trace result | Agent result | Meaning |
| --- | --- | --- |
| `CANDIDATES` | `REVIEW` | Inspect the proposed paths against the source. |
| `NO_CUE` | `REVIEW` | The frame was usable but no path met the geometry checks. |
| `UNAVAILABLE` | `UNKNOWN` | The frame was missing, unsupported or too flat to assess. |
| `UNAVAILABLE` with a human warning | `REVIEW` | The warning stands even without usable pixels. |

A usable trace exits with code 0. Unavailable input exits with 1. Argument or missing dependency errors exit with 2. The command accepts one still JPEG, PNG or WebP up to 40 MiB and 50 million pixels. Each side must be at least 96 pixels. Transparency, animation and insufficient working resolution or grayscale contrast prevent assessment.

The agent searches its bundled corpus for reading material. The `leads` count describes search results. No citation is assigned. Pixel counts stay in observation metadata, outside the measurements used to rank regulatory limits. If the optional packages are missing, a supplied warning still appears with `decision_source` set to `human_report`. Only a completed agent review uses `review_gate`.

## See the marked pixels

In a local notebook with the repository root as the working directory, run this cell. It returns the same review and a grayscale copy with blue paths and amber gap endpoints. The middle of each gap keeps the original grayscale pixels. A missing preview returns `None`.

```python
import sys
sys.path.insert(0, "code")
from vision_wire_trace import demo_frame, preview_frame

review, preview = preview_frame(demo_frame())
print(review["status"], review["trace_status"])
preview
```

For geometry alone, call `trace_image(image_bytes)`. It raises `ValueError` on unusable input. For the full review without a preview, call `review_frame(image_bytes, reported_hazard=True)` when a concern has been reported. Keep photos, previews, notebook outputs, hashes and case records private. The tests use generated patterns and run offline after installation.

## What a section means

The [geometry code](../code/vision_wire_geometry.py) applies EXIF orientation and limits the longer edge to 1,344 pixels. Coordinates are zero-based (x, y) from the top left of that render. It searches both axes at up to 960 pixels, favoring two-sided contrast and gradual bends. Short gaps require compatible directions on both sides. Sharp turns split a path. The result contains up to twelve ranked sections.

A profile checks a continuous stretch of one segment. Its `fraction` measures local contrast support. Neither that fraction nor a section's weight estimates the probability of a hazard. A branch, pavement seam or shadow can produce a trace. Snow, clutter and low contrast can hide one. The tests verify geometry and review behavior on controlled inputs. They do not establish field accuracy, wire identity, ground contact, clearance or electrical state.
