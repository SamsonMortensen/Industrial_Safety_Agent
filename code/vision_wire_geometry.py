"""Offline ridge geometry for selected frames. All coordinates are render pixels."""

import itertools
import math
from hashlib import sha256
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import map_coordinates, maximum_filter

STEP = 6
TURN = np.arange(-STEP, STEP + 1)
MAX_SKIP = 4


def _response(a):
    """Score oriented narrow ridges with two flanks. One-sided edges get no vote."""
    h, w = a.shape
    xs = np.arange(STEP, w - STEP, STEP)
    samples = []
    for d in (2, 4):
        middle = a[d:-d]
        high, low = np.maximum(a[: -2 * d], a[2 * d :]), np.minimum(a[: -2 * d], a[2 * d :])
        # Allow either contrast, even if a cable changes polarity along its length.
        samples.append(np.pad(np.maximum(middle - high, low - middle), ((d, d), (0, 0))))
    ridge = np.maximum(samples[0], samples[1] * 0.83)
    # A narrow crest must be a local maximum across the strand.
    peak = np.maximum(np.roll(ridge, 1, 0), np.roll(ridge, -1, 0))
    strength = np.clip((ridge - 4) / 17, 0, 1) * np.where(ridge >= peak, 1.0, 0.56).astype("f")
    response = np.zeros((len(xs), len(TURN), h), dtype="f")
    rows = np.arange(h)
    for k in range(-3, 4):
        offsets = np.rint(k * TURN / STEP).astype(int)
        strip = strength[:, xs + k].T.copy()
        response += strip[:, np.clip(rows[None, :] + offsets[:, None], 0, h - 1)]
    response *= 1 / 7
    response[:, :, :5] = response[:, :, -5:] = 0
    return xs, response


def _axis(a, flip):
    """Integrate ridge support in position/tangent space. Crossings may share a point."""
    xs, evidence = _response(a)
    if len(xs) < 7:
        return
    n, s, h = evidence.shape
    ys = np.arange(h)
    source = ys[None, :] - TURN[:, None]
    ok = (source >= 0) & (source < h)
    source = source.clip(0, h - 1)
    prev = np.zeros((s, h), dtype="f")
    age = np.zeros_like(prev, dtype="uint8")
    links = np.zeros((n, s, h), dtype="int8")
    scores = np.empty_like(evidence)
    # Fixed bend costs keep a path on the same tangent through a fork. Penalize
    # bridges, restart after a long gap and never treat the bridge as measured.
    for i, ev in enumerate(evidence):
        best = np.zeros_like(prev)
        parent = links[i]
        parent.fill(-1)
        for offset, penalty in ((0, 0), (-1, 0.34), (1, 0.34), (-2, 1.08), (2, 1.08)):
            dest = slice(max(0, -offset), min(s, s - offset))
            old = np.arange(s)[dest, None] + offset
            value = prev[old, source[dest]] - penalty
            better = (value > best[dest]) & ok[dest]
            parent[dest] = np.where(better, old, parent[dest])
            np.maximum(best[dest], value, out=best[dest])
        use = parent >= 0
        visible = ev >= 0.49
        age = np.where(visible, 0, np.where(use, age[parent, source] + 1, MAX_SKIP + 1)).astype(
            "uint8"
        )
        reward = np.where(visible, (ev - 0.43) * 2.3, -0.83)
        prev = scores[i] = np.where(
            age > MAX_SKIP, 0, np.maximum(0, np.where(use, best, 0) + reward)
        )
    local = maximum_filter(scores, size=(5, 3, 5), mode="constant")
    tips = np.argwhere((scores == local) & (scores >= 6.5) & (evidence >= 0.49))
    if not len(tips):
        return
    values = scores[tuple(tips.T)]
    occupied = np.zeros_like(scores, dtype=bool)
    for ix in np.argsort(-values, kind="stable")[:450]:
        i, j, y = map(int, tips[ix])
        if occupied[i, j, y]:
            continue
        nodes = []
        while i >= 0 and j >= 0 and scores[i, j, y] > 0:
            if occupied[i, j, y]:
                break
            nodes.append((i, j, y))
            j, y = int(links[i, j, y]), int(source[j, y])
            i -= 1
        nodes.reverse()
        while nodes and evidence[nodes[0]] < 0.49:
            nodes.pop(0)
        if len(nodes) < 8:
            continue
        support = np.array([evidence[p] for p in nodes])
        observed = support >= 0.49
        slopes = np.array([j for i, j, y in nodes])
        bends = np.abs(np.diff(slopes))
        merit = float(np.where(observed, (support - 0.43) * 2.3, -0.83).sum() - 0.34 * bends.sum())
        if merit < 6 or observed.mean() < 0.69 or bends.mean() > 0.75:
            continue
        for i, j, y in nodes:
            occupied[i, max(0, j - 2) : j + 3, max(0, y - 2) : y + 3] = True
        pts = np.array([[xs[i], y] for i, j, y in nodes], dtype=int)
        if flip:
            pts = pts[:, ::-1]
        yield merit, pts, observed


def _tracks(image):
    size = list(image.size)
    small = image.copy()
    small.thumbnail((960, 960), Image.Resampling.LANCZOS)
    a = np.asarray(small, dtype="f")
    h, w = a.shape
    if min(h, w) < 64 or a.std() < 2:
        raise ValueError("Insufficient grayscale detail")
    scale = (np.array(size) - 1) / [w - 1, h - 1]
    candidates = [*_axis(a, False), *_axis(a.T, True)]
    found = []
    marked = np.zeros((h, w), dtype=bool)
    for _, p, visible in sorted(candidates, key=lambda r: -r[0]):
        if (len(p) - 1) * STEP < max(42, 0.078 * max(h, w)):
            continue
        hit = p[visible]
        if marked[hit[:, 1], hit[:, 0]].mean() > 0.32:
            continue
        xy = np.rint(p * scale).astype(int)
        pieces = []
        for start, stop in (
            np.diff(np.r_[False, visible, False].astype(int)).nonzero()[0].reshape(-1, 2)
        ):
            if stop - start >= 2:
                pieces.append(xy[start:stop].tolist())
        if not pieces:
            continue
        gaps = [(left[-1], right[0]) for left, right in itertools.pairwise(pieces)]
        # Discard isolated samples beside a gap. Do not link the two remaining
        # sections if this would violate the maximum gap.
        if any(
            np.max(np.abs((np.array(r) - l) / scale)) > STEP * (MAX_SKIP + 1) + 1 for l, r in gaps
        ):
            continue
        for x, y in hit:
            marked[max(0, y - 3) : y + 4, max(0, x - 3) : x + 4] = True
        found.append(
            {
                "id": len(found) + 1,
                "segments": pieces,
                "inferred_gaps": [list(g) for g in gaps],
                "supported_fraction": round(float(visible.mean()), 3),
            }
        )
        if len(found) >= 12:
            break
    return found


def _consistent(left, right, scale):
    if min(len(left), len(right)) < 4:
        return False
    a, b = np.array(left[-4:]) / scale, np.array(right[:4]) / scale
    # Require independent forward and reverse tangent extrapolations.
    delta = b[0] - a[-1]
    tangents = (a[-1] - a[0], b[-1] - b[0])
    for x, y in tangents:
        if x * delta[0] + y * delta[1] <= 0 or abs(x * delta[1] - y * delta[0]) > 2.1 * math.hypot(
            x, y
        ):
            return False
    return True


def _cut(poly, scale):
    pts = np.asarray(poly, dtype=float) / scale
    if len(poly) < 8:
        return [poly]
    # A change of heading over two local 3-step baselines, sustained on both sides.
    a, b = pts[3:-3] - pts[:-6], pts[6:] - pts[3:-3]
    dot = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    # Retain the ridge samples on each side, never draw across a new cut.
    cuts = []
    for ix in np.argsort(dot, kind="stable"):
        if dot[ix] > math.cos(math.radians(16)):
            break
        if not any(abs(ix + 3 - cut) < 4 for cut in cuts):
            cuts.append(int(ix) + 3)
    edges = [0] + sorted(cuts) + [len(poly)]
    return [poly[i:j] for i, j in itertools.pairwise(edges)]


def _split(tracks, size):
    """Cut at sharp bends. Only group across gaps with compatible tangents."""
    scale = max(1.0, max(size) / 960)
    candidates = []
    for t in tracks:
        stems = []
        for seg in t["segments"]:
            chunks = _cut(seg, scale)
            if stems and _consistent(stems[-1][-1], chunks[0], scale):
                stems[-1].append(chunks[0])
            else:
                stems.append([chunks[0]])
            stems.extend([[piece] for piece in chunks[1:]])
        for parts in stems:
            length = sum(len(p) - 1 for p in parts) * STEP
            if length < max(36, 0.055 * max(size) / scale):
                continue
            candidates.append(
                {
                    "parent": t["id"],
                    "segments": parts,
                    "inferred_gaps": [[a[-1], b[0]] for a, b in itertools.pairwise(parts)],
                    "weight": round(length * t["supported_fraction"], 3),
                }
            )
    ranked = sorted(candidates, key=lambda c: (-c["weight"], c["parent"]))[:12]
    return [dict(t, id=i + 1) for i, t in enumerate(ranked)]


def _strip(a, points):
    # Positions across the ridge normal. Keep images at the original screen resolution.
    p = np.array(points, dtype=float)
    tangent = np.gradient(p, axis=0)
    normal = tangent[:, ::-1] * [-1, 1]
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    strip = p[:, None, :] + normal[:, None, :] * np.arange(-8, 9)[None, :, None]
    return map_coordinates(a, strip[:, :, ::-1].transpose(2, 0, 1), order=1, mode="nearest")


def _score(a, part):
    p = np.array(part, dtype=float)
    h, w = a.shape
    span = np.ptp(p, axis=0)
    major = np.argmax(span)
    if len(p) < 8:
        return None
    u = p[:, major]
    v = p[:, 1 - major]
    profiles = _strip(a, part)
    # The hypothesized center may be displaced one render pixel by sampling.
    scores = []
    for i in (7, 8, 9):
        center = profiles[:, i]
        left = profiles[:, i - 2]
        right = profiles[:, i + 2]
        for sign in (-1, 1):
            side = np.minimum(sign * (center - left), sign * (center - right))
            outer = np.minimum(
                sign * (center - profiles[:, i - 6]), sign * (center - profiles[:, i + 6])
            )
            scores.append((side >= 7) & (outer >= 5))
    hits = np.array(scores).reshape(3, 2, -1).any(axis=0)
    n = max(8, math.ceil(0.135 * max(w, h) / np.median(np.maximum(1, np.abs(np.diff(u))))))
    if len(u) < n:
        return None
    windows = np.lib.stride_tricks.sliding_window_view
    x = windows(u, n)
    y = windows(v, n)
    xc = x - x.mean(axis=1, keepdims=True)
    yc = y - y.mean(axis=1, keepdims=True)
    slope = (xc * yc).sum(axis=1) / np.maximum(0.01, (xc**2).sum(axis=1))
    residual = np.sqrt(((yc - slope[:, None] * xc) ** 2).mean(axis=1))
    strength = windows(hits, n, axis=1).mean(axis=-1)
    # Limit center drift to less than the sampling error of a thin filament.
    quality = np.where(residual <= 0.75, strength.max(axis=0), 0.0)
    j = int(np.argmax(quality))
    if quality[j] < 0.82:
        return None
    return {
        "fraction": round(float(quality[j]), 4),
        "from_xy": part[j],
        "to_xy": part[j + n - 1],
        "polarity": ("dark", "light")[int(strength[:, j].argmax())],
        "local_residual_px": round(float(residual[j]), 2),
        "samples": n,
        "lower": bool(max(p[j : j + n, 1]) >= 0.46 * h),
        "horizontal": bool(major == 0),
    }


def _render(data):
    """Normalize orientation and drop metadata before sampling."""
    try:
        with Image.open(BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as image:
            if (
                image.width * image.height > 50_000_000
                or min(image.size) < 96
                or getattr(image, "is_animated", False)
            ):
                raise ValueError("Unsupported frame dimensions or animation")
            has_alpha = "A" in image.getbands() or "transparency" in image.info
            if has_alpha and image.convert("RGBA").getchannel("A").getextrema()[0] != 255:
                raise ValueError("Ambiguous transparency")
            render = ImageOps.exif_transpose(image).convert("RGB")
            render.thumbnail((1344, 1344), Image.Resampling.LANCZOS)
            return render.convert("L")
    except (Image.DecompressionBombError, OSError, SyntaxError, EOFError, OverflowError) as exc:
        raise ValueError("Cannot decode frame") from exc


def draw_sections(data, sections):
    """Draw only supported runs on a clean copy in the same coordinate system."""
    preview = _render(data).convert("RGB")
    preview.info.clear()
    draw = ImageDraw.Draw(preview)
    for section in sections:
        for segment in section["segments"]:
            draw.line([tuple(point) for point in segment], fill=(0, 168, 224), width=2)
        for gap in section["inferred_gaps"]:
            for x, y in gap:
                draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(255, 160, 0))
    return preview


def measure(data: bytes) -> dict:
    """Compute geometry after the public entry point bounds the input bytes."""
    image = _render(data)
    sections = _split(_tracks(image), image.size)
    pixels = np.asarray(image, dtype="f")
    for section in sections:
        section["profiles"] = [
            dict(profile, segment=i + 1)
            for i, part in enumerate(section["segments"])
            if (profile := _score(pixels, part))
        ]
    return {
        "image_sha256": sha256(data).hexdigest(),
        "render_size": list(image.size),
        "sections": sections,
    }
