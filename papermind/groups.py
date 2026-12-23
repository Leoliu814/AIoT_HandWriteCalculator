"""Group ink components into disjoint expressions before sequence recognition."""

import math

import cv2
import numpy as np

# Bound the work and the size of live metadata on the UnitV2.
MAX_ROWS = 6


def _separate(ids, stats, slope, height):
    """Split side-by-side problems in the direction of writing, not at an x pixel."""
    if len(ids) < 4:
        return [ids]
    x, y, w, h, pixels = stats[ids].astype(np.float32).T
    unit = math.hypot(1.0, slope)
    along = (x + 0.5 * w + slope * (y + 0.5 * h)) / unit
    # Use the projected centres, without letting a tall tilted stroke hide a gutter.
    width = np.maximum(w / unit, np.abs(slope) * h / unit)
    strong = (pixels >= max(5, 0.004 * height * height)) & (np.maximum(w, h) > 0.22 * height)
    subset = np.flatnonzero(strong)
    if len(subset) < 4:
        return [ids]
    order = subset[np.argsort(along[subset])]
    starts = along[order] - width[order] * 0.5
    ends = np.maximum.accumulate(along[order] + width[order] * 0.5)
    gaps = starts[1:] - ends[:-1]
    typical = float(np.median(np.maximum(gaps, 0)))
    limit = max(1.12 * height, min(1.85 * height, 0.4 * height + 2.65 * typical))
    cuts = []
    start = 0
    for i in np.flatnonzero(gaps > limit):
        left, right = i + 1 - start, len(order) - i - 1
        # At least two operands and a sign on each side. A very remote
        # isolated mark can also be discarded (a cut edge or a shadow).
        if (left >= 3 and right >= 3) or (gaps[i] > 2.28 * height and max(left, right) >= 3):
            cuts.append((ends[i] + starts[i + 1]) * 0.5)
            start = i + 1
    if not cuts:
        return [ids]
    which = np.searchsorted(cuts, along)
    groups = [ids[which == j] for j in range(len(cuts) + 1) if np.sum(strong & (which == j)) >= 3]
    return groups or [ids]


def line_groups(stats, shape, digital, choose):
    """Peel off one fitted line at a time. Reuse a single connected-component map."""
    remaining = np.arange(len(stats))
    count = 0
    for attempt in range(MAX_ROWS + 3):
        if len(remaining) < 2:
            break
        local = stats[remaining] if attempt else stats
        if attempt:
            w, h, area = local[:, 2:].T
            substantial = (np.maximum(w, h) >= max(6, 0.011 * min(shape))) & (area >= 6)
            if np.count_nonzero(substantial) < 3 or np.count_nonzero(substantial & (h >= 10)) < 2:
                break
        fit = choose(local, shape, digital)
        if fit is None:
            # A single large drawing must not obscure a different row.
            if len(remaining) < 4 or attempt >= MAX_ROWS:
                break
            remaining = np.delete(remaining, int(np.argmax(local[:, 4])))
            continue
        indexes, slope, nominal = fit
        ids = remaining[indexes]
        keep = np.ones(len(remaining), bool)
        keep[indexes] = False
        remaining = remaining[keep]
        if attempt and len(ids) < 3:
            continue
        groups = _separate(ids, stats, slope, nominal)
        for group in groups:
            if len(group) != len(ids):
                # Side-by-side problems can have different sizes or baselines.
                own = choose(stats[group], shape, digital)
                if own is not None and len(own[0]) >= 3:
                    yield group[own[0]], own[1], own[2]
                else:
                    yield group, slope, nominal
            else:
                yield group, slope, nominal
            count += 1
            if count >= MAX_ROWS:
                return


def close_exercises(text, pieces, height, valid, capacity):
    """For tighter gutters, require two complete expressions and a clear spacing outlier."""
    if len(text) < 6 or len(pieces) != len(text) or capacity < 2:
        return []
    gaps = [b[0] - a[1] for a, b in zip(pieces, pieces[1:])]
    if max(gaps) < 0.78 * height:
        return []
    typical = float(np.median(gaps))
    limit = max(0.78 * height, 2.05 * typical)
    candidates = [
        i
        for i in range(3, len(text) - 2)
        if gaps[i - 1] >= limit and text[i - 1] in "0123456789=" and text[i].isdigit()
    ]

    # Do not split around an isolated sign or at an ordinary space inside
    # a long expression. Require a valid partition of the entire line.
    def partition(start, slots):
        if slots > 1:
            for end in candidates:
                if end < start + 3 or not valid.fullmatch(text[start:end]):
                    continue
                rest = partition(end, slots - 1)
                if rest:
                    return [(start, end)] + rest
        return [(start, len(text))] if valid.fullmatch(text[start:]) else []

    spans = partition(0, capacity) if candidates else []
    return spans if len(spans) > 1 else []


def segment_box(crop, left, right, context, shape):
    """Map a range of columns in a deskewed line back to preview coordinates."""
    y, x = np.nonzero(crop[:, left:right] >= 90)
    points = np.column_stack((x + left + context["left"], y + context["top"])).astype(np.float32)
    if context["matrix"] is not None:
        inverse = cv2.invertAffineTransform(context["matrix"])
        points = cv2.transform(points[None], inverse)[0]
    h, w = shape
    start = np.array(context["box"][:2]) * (w, h)
    a = np.clip(np.round(start + points.min(0)), [0, 0], [w - 1, h - 1])
    b = np.clip(np.round(start + points.max(0)) + 1, a + 1, [w, h])
    return [round(float(t), 5) for t in (a[0] / w, a[1] / h, (b[0] - a[0]) / w, (b[1] - a[1]) / h)]


def reading_order(rows, shape):
    """Read along rows first. Use page rotation for ordering two columns."""
    if len(rows) < 2:
        return rows
    angle = math.radians(float(np.median([v["tilt"] for v in rows])))
    c, s = math.cos(angle), math.sin(angle)
    h, w = shape
    entries = []
    for row in rows:
        x, y, rw, rh = row["box"]
        cx = (x + 0.5 * rw) * w
        cy = (y + 0.5 * rh) * h
        entries.append((cy * c - cx * s, cx * c + cy * s, row))
    entries.sort(key=lambda e: e[0])
    out = []
    while entries:
        y0, _, first = entries[0]
        same = []
        while entries and entries[0][0] - y0 <= 0.94 * max(
            first["height"], entries[0][2]["height"]
        ):
            same.append(entries.pop(0))
        out.extend(item[2] for item in sorted(same, key=lambda e: e[1]))
    return out


def crossing_strokes(part):
    """Two separated tips above and below a central crossing, including a narrow times sign."""
    h, w = part.shape
    if not 0.33 * h < w < 1.58 * h or h < 10:
        return False
    mask = cv2.resize(part, (32, 40), interpolation=cv2.INTER_AREA) > 80
    for band in (mask[1:10], mask[30:39]):
        if band[:, :11].sum() < 8 or band[:, 21:].sum() < 8 or band[:, 13:19].sum() > 10:
            return False
    return (
        mask[14:26, 10:22].sum() >= 21
        and mask[15:25].any(0).sum() <= 23
        and mask[14:26, :5].sum() + mask[14:26, 27:].sum() < 15
    )


def balanced_strip(pieces, nominal):
    """A very tall digit otherwise shrinks every other glyph into a few pixels.
    Only rescale when whitespace establishes the individual glyphs."""
    if not 3 <= len(pieces) <= 31:
        return None
    heights = [m.shape[0] for _, _, m in pieces]
    if max(heights) < 1.73 * nominal or max(heights) < 1.55 * float(np.median(heights)):
        return None
    if any(m.shape[1] > 1.7 * nominal for _, _, m in pieces):
        return None
    parts = []
    for i, (_, _, part) in enumerate(pieces):
        h, w = part.shape
        th, tw = 22, round(22 * w / h)
        if h < 0.65 * w:
            tw = 17
            th = max(2, round(17 * h / w))
        elif h > 2.6 * w:
            tw = min(13, max(6, round(tw * 1.86)))
        elif 0 < i < len(pieces) - 1 and crossing_strokes(part):
            th, tw = 18, 16
        scaled = cv2.resize(part, (max(1, min(28, tw)), th), interpolation=cv2.INTER_AREA)
        y = (32 - th) // 2
        parts.append(cv2.copyMakeBorder(scaled, y, 32 - y - th, 0, 5, cv2.BORDER_CONSTANT))
    return cv2.copyMakeBorder(np.hstack(parts), 0, 0, 20, 15, cv2.BORDER_CONSTANT)
