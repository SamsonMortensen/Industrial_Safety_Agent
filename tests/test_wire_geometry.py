"""In-memory geometry checks only. These fixtures make no hazard claims."""

import sys
import unittest
from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path

AVAILABLE = all(find_spec(name) is not None for name in ("numpy", "scipy", "PIL"))
if AVAILABLE:
    import numpy as np
    from PIL import Image

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
    from vision_wire_trace import trace_image


def encode(image, **options):
    stream = BytesIO()
    image.save(stream, "PNG", **options)
    return stream.getvalue()


def ridge():
    pixels = np.full((320, 480), 210, dtype=np.uint8)
    pixels[147, 12:468] = 20
    return pixels


def sections(pixels):
    return trace_image(encode(Image.fromarray(pixels)))["sections"]


def points(section):
    return np.concatenate(section["segments"])


@unittest.skipUnless(AVAILABLE, "Optional wire geometry dependencies are absent")
class WireGeometry(unittest.TestCase):
    def test_polarity_and_repeatability(self):
        for pixels, polarity in ((ridge(), "dark"), (255 - ridge(), "light")):
            with self.subTest(polarity=polarity):
                data = encode(Image.fromarray(pixels))
                result = trace_image(data)
                self.assertEqual(result, trace_image(data))
                self.assertEqual(result["image_sha256"], sha256(data).hexdigest())
                (section,) = result["sections"]
                self.assertEqual(section["profiles"][0]["polarity"], polarity)
                x, y = points(section).T
                self.assertGreater(np.ptp(x), 425)
                self.assertLessEqual(abs(y - 147).max(), 1)

    def test_exif_rotation_and_render_limit(self):
        exif = Image.Exif()
        exif[274] = 6  # Clockwise quarter turn
        data = encode(Image.fromarray(ridge()), exif=exif)
        result = trace_image(data)
        self.assertEqual(result["render_size"], [320, 480])
        x, y = points(result["sections"][0]).T
        self.assertLessEqual(abs(x - 172).max(), 1)
        self.assertGreater(np.ptp(y), 425)
        large = Image.fromarray(ridge()).resize((1920, 1280))
        self.assertEqual(trace_image(encode(large))["render_size"], [1344, 896])

    def test_one_sided_edge_has_no_ridge(self):
        pixels = ridge()
        pixels[:147] = 20
        self.assertEqual(sections(pixels), [])

    def test_curve_tracks_the_sag(self):
        pixels = ridge()
        pixels.fill(210)
        x = np.arange(12, 468)
        pixels[np.rint(180 - (x - 240) ** 2 / 1100).astype(int), x] = 20
        path = max(map(points, sections(pixels)), key=len)
        x, y = path.T
        self.assertGreater(np.ptp(x), 400)
        self.assertLessEqual(abs(y - (180 - (x - 240) ** 2 / 1100)).max(), 2)

    def test_short_gap_has_no_measured_path_or_profile(self):
        pixels = ridge()
        pixels[:, 230:251] = 81
        (section,) = sections(pixels)
        left, right = section["segments"]
        self.assertLess(max(x for x, _ in left), 230)
        self.assertGreater(min(x for x, _ in right), 250)
        self.assertEqual(section["inferred_gaps"], [[left[-1], right[0]]])
        self.assertEqual({p["segment"] for p in section["profiles"]}, {1, 2})
        for window in section["profiles"]:
            segment = section["segments"][window["segment"] - 1]
            self.assertIn(window["from_xy"], segment)
            self.assertIn(window["to_xy"], segment)

    def test_wide_or_misaligned_gaps_keep_both_sides_separate(self):
        for start, stop, slope in ((170, 301, 0), (230, 251, 0.45)):
            with self.subTest(width=stop - start, slope=slope):
                pixels = ridge()
                pixels[:, start:] = 210
                x = np.arange(stop, 468)
                pixels[np.rint(147 + slope * (x - stop)).astype(int), x] = 20
                left, right = sorted(sections(pixels), key=lambda s: points(s)[0, 0])
                self.assertLess(points(left)[:, 0].max(), start)
                self.assertGreaterEqual(points(right)[:, 0].min(), stop)
                self.assertFalse(left["inferred_gaps"] or right["inferred_gaps"])

    def test_fork_preserves_the_straight_path(self):
        pixels = ridge()
        x = np.arange(220, 430)
        pixels[np.rint(147 - 0.48 * (x - 220)).astype(int), x] = 20
        path = max(map(points, sections(pixels)), key=len)
        self.assertGreater(np.ptp(path[:, 0]), 425)
        self.assertLessEqual(abs(path[:, 1] - 147).max(), 2)

    def test_parallel_strands_do_not_merge(self):
        pixels = ridge()
        pixels[156] = pixels[147]
        pair = sorted(sections(pixels), key=lambda s: points(s)[0, 1])
        self.assertEqual(len({s["id"] for s in pair}), 2)
        for section, row in zip(pair, (147, 156), strict=True):
            x, y = points(section).T
            self.assertGreater(np.ptp(x), 425)
            self.assertLessEqual(abs(y - row).max(), 1)
            self.assertTrue(section["profiles"])

    def test_invalid_frames_raise_value_error(self):
        image = Image.fromarray(ridge())
        transparent = image.convert("RGBA")
        transparent.putpixel((3, 5), (0, 0, 0, 0))
        frames = {
            "empty": b"",
            "wrong_type": None,
            "junk": b"not an image",
            "truncated": encode(image)[:45],
            "flat": encode(Image.new("L", image.size)),
            "transparent": encode(transparent),
            "animated": encode(
                image,
                save_all=True,
                append_images=[image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)],
            ),
            "oversized": encode(image.convert("1").resize((8000, 7200))),
        }
        for reason, data in frames.items():
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                trace_image(data)
