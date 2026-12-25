"""Find handwritten text lines in a photo and cut deskewed grayscale crops.

Model-independent. Ink comes from local contrast (papermind.free.ink_image), lines
from connected blobs: blobs that sit side by side are chained, a chain that jumped
onto a touching neighbour is split again, collinear chains are joined, and every
line is fitted on its own so lines may tilt differently. Each line yields a
deskewed, flat-field normalised grayscale crop for a generic OCR model plus its box
in frame coordinates. Paper edges, rules and page borders are discarded first.
"""

import math

import cv2
import numpy as np
from papermind.free import ink_image

MAX_LINES = 6
MAX_TILT = 12.0
VIEW = 1024
BACKGROUND = 220.0
LIMIT = math.tan(math.radians(MAX_TILT + 1.0))
MAX_GROUPS = 60
WHOLE = 6  # bins of 0.27 glyphs: a chain this flat is one line


def _view(gray):
    """Shrink large frames so that detection cost stays bounded."""
    zoom = min(1.0, VIEW / max(gray.shape))
    if zoom < 1.0:
        gray = cv2.resize(gray, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA)
    return gray, zoom


def _components(mask):
    """Return blobs (x, y, w, h, area) of a plausible glyph size and the glyph unit.

    The unit is the median blob extent. Specks, very long rules, page borders and
    big drawings are discarded because no glyph is that small or that long.
    """
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    st = stats[1:].astype(np.float32)
    if not len(st):
        return st, 0.0
    w, h = st[:, 2], st[:, 3]
    big = np.maximum(w, h)
    seed = (big >= 7) & (big <= 0.2 * min(mask.shape))
    if not seed.any():
        return st[:0], 0.0
    unit = float(np.median(big[seed]))
    keep = (
        (st[:, 4] >= 6)
        & (big >= max(3.0, 0.1 * unit))
        & (big <= 6.0 * unit)
        & ~(((w > 4 * h) & (w > 2.5 * unit)) | ((h > 4 * w) & (h > 2.5 * unit)))
    )
    return st[keep], unit


def _centres(st):
    return st[:, 0] + 0.5 * st[:, 2], st[:, 1] + 0.5 * st[:, 3]


def _chains(st, unit):
    """Link blobs that sit side by side. Returns index lists, largest first.

    Two blobs are linked when they are closer than two glyphs along the line and
    less than 0.6 glyph heights apart across it, which holds up to about 15 degrees
    of tilt and only bridges lines whose ink actually touches.
    """
    cx, cy = _centres(st)
    link = (np.abs(cx[:, None] - cx[None, :]) <= 2.0 * unit) & (
        np.abs(cy[:, None] - cy[None, :]) <= 0.6 * unit
    )
    label = np.full(len(st), -1)
    groups = []
    for start in range(len(st)):
        if label[start] >= 0:
            continue
        label[start] = start
        members, stack = [], [start]
        while stack:
            k = stack.pop()
            members.append(k)
            fresh = np.flatnonzero(link[k] & (label < 0))
            label[fresh] = start
            stack.extend(fresh.tolist())
        groups.append(np.sort(members))
    groups.sort(key=len, reverse=True)
    return groups


def _fit(cx, cy, weight, unit, fallback):
    """Slope and intercept of the line through blob centres.

    Theil-Sen over well separated pairs, else the least-squares slope (short lines),
    else the fallback (the tilt of the longest line of the page).
    """
    slope = None
    if len(cx) >= 3 and float(cx.max() - cx.min()) >= 1.5 * unit:
        dx = cx[:, None] - cx[None, :]
        i, j = np.triu_indices(len(cx), 1)
        ok = np.abs(dx[i, j]) >= 1.2 * unit
        if ok.sum() >= 3:
            slope = float(np.median((cy[i] - cy[j])[ok] / dx[i, j][ok]))
        else:
            mx, my = np.average(cx, weights=weight), np.average(cy, weights=weight)
            xx = np.average((cx - mx) ** 2, weights=weight)
            yy = np.average((cy - my) ** 2, weights=weight)
            xy = np.average((cx - mx) * (cy - my), weights=weight)
            slope = xy / xx if xx > 4 * yy else 0.0
    if slope is None or abs(slope) > LIMIT:
        slope = fallback
    return slope, float(np.median(cy - slope * cx))


def _offscreen(slope, base, cx, cy):
    """Perpendicular distance of centres to a fitted line."""
    return np.abs(cy - slope * cx - base) / math.hypot(1.0, slope)


def _split(ids, cx, cy, weight, unit):
    """Keep the dominant line of a chain and hand back blobs of another line.

    Where two lines touch, a chain can jump onto the neighbour. A chain whose blobs all lie
    within a band of six bins (1.6 glyphs) is one line and stays whole: parts of glyphs sit
    off the middle of their line (the dot of a question mark, the bars of an equals sign), and
    a line fitted through their centres drifts enough to shed them. Otherwise the line through
    the most blobs wins and the remainder becomes a group of its own.
    """
    if len(ids) < 4:
        return [ids]
    x, y = cx[ids], cy[ids]
    best = (0, 0.0, 0.0)
    for deg in np.arange(-(MAX_TILT + 1.0), MAX_TILT + 1.01, 1.0):
        slope = math.tan(math.radians(deg))
        r = y - slope * x
        bins = np.floor((r - r.min()) / (0.27 * unit)).astype(int)
        counts = np.bincount(bins)
        if len(counts) <= WHOLE or int(np.convolve(counts, np.ones(WHOLE, int), "valid").max()) >= len(ids):
            return [ids]
        window = counts[:-2] + counts[1:-1] + counts[2:] if len(counts) > 2 else counts
        k = int(window.argmax())
        if window[k] > best[0]:
            best = (int(window[k]), slope, float(r.min()) + 0.27 * unit * (k + 1.5))
    _, slope, base = best
    inside = np.abs(y - slope * x - base) <= 0.32 * unit
    for _ in range(3):
        if inside.all() or inside.sum() < 2 or (~inside).sum() < 2:
            return [ids]
        slope, base = _fit(x[inside], y[inside], weight[ids][inside], unit, slope)
        refined = np.abs(y - slope * x - base) <= 0.32 * unit
        same = bool((refined == inside).all())
        inside = refined
        if same:
            break
    if inside.all() or inside.sum() < 2 or (~inside).sum() < 2:
        return [ids]
    return [ids[inside], ids[~inside]]


def _merge(groups, st, unit):
    """Join collinear chains across a wide gap; hang loose blobs onto their line."""
    cx, cy = _centres(st)
    weight = np.sqrt(st[:, 4])
    page = 0.0
    if groups and len(groups[0]) >= 4:
        page, _ = _fit(cx[groups[0]], cy[groups[0]], weight[groups[0]], unit, 0.0)
    fits = [_fit(cx[g], cy[g], weight[g], unit, page) for g in groups]

    def aligned(a, b):
        """The smaller group lies on the larger group's line, next to its ink."""
        if len(groups[a]) < len(groups[b]):
            return aligned(b, a)
        ga, gb = groups[a], groups[b]
        slope = fits[a][0] if len(ga) >= 3 else page
        base = float(np.median(cy[ga] - slope * cx[ga]))
        # Detached glyph parts (a broken bracket, the dots of a division sign, the
        # top bar of a 5) sit up to half a glyph above or below the middle of a line.
        if _offscreen(slope, base, cx[gb], cy[gb]).max() > 0.8 * unit:
            return False
        t = math.atan(slope)
        ua = cx[ga] * math.cos(t) + cy[ga] * math.sin(t)
        ub = cx[gb] * math.cos(t) + cy[gb] * math.sin(t)
        return max(float(ua.min() - ub.max()), float(ub.min() - ua.max())) <= 2.5 * unit

    merged = True
    while merged:
        merged = False
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                if not aligned(a, b):
                    continue
                both = np.sort(np.concatenate((groups[a], groups[b])))
                fits[a] = _fit(cx[both], cy[both], weight[both], unit, page)
                groups[a] = both
                del groups[b], fits[b]
                merged = True
                break
            if merged:
                break
    return list(zip(groups, fits))


def _columns(ids, st, slope, unit):
    """Drop stray blobs far from the ink and cut one line into columns at very wide gaps."""
    t = math.atan(slope)
    sub = st[ids]
    x, y, w, h = sub[:, 0], sub[:, 1], sub[:, 2], sub[:, 3]
    u = (x + 0.5 * w) * math.cos(t) + (y + 0.5 * h) * math.sin(t)
    eu = 0.5 * (w * math.cos(t) + h * abs(math.sin(t)))
    solid = np.maximum(w, h) >= 0.3 * unit
    if not solid.any():
        return []
    lo = float((u[solid] - eu[solid]).min()) - unit
    hi = float((u[solid] + eu[solid]).max()) + unit
    inside = solid | ((u + eu >= lo) & (u - eu <= hi))
    order = np.argsort(u[inside])
    picked = np.flatnonzero(inside)[order]
    ids, u, eu, solid = ids[picked], u[picked], eu[picked], solid[picked]
    gaps = u[1:] - eu[1:] - (u[:-1] + eu[:-1])
    parts, start = [], 0
    for k in np.flatnonzero(gaps > 3.5 * unit) + 1:
        if solid[:k].sum() >= 3 and solid[k:].sum() >= 3:
            parts.append(ids[start:k])
            start = k
    parts.append(ids[start:])
    return parts


def _flatten(crop):
    """Flat-field a crop: uniform paper, dark ink, regardless of shading or pen colour."""
    k = max(9, (crop.shape[0] // 3) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    bg = cv2.GaussianBlur(cv2.morphologyEx(crop, cv2.MORPH_CLOSE, kernel), (k, k), 0)
    ink = bg.astype(np.float32) - crop
    # Scale the stroke cores, not the stroke edges, so faint ink is not smeared.
    strong = float(np.percentile(ink, 99.5))
    gain = min(6.0, 180.0 / strong) if strong > 20 else 1.0
    return np.clip(BACKGROUND - ink * gain, 0, 255).astype(np.uint8)


def _finish(ids, st, slope, unit, gray):
    """Cut the deskewed crop of one line. Rejects what is not a line of writing."""
    sub = st[ids]
    x, y, w, h = sub[:, 0], sub[:, 1], sub[:, 2], sub[:, 3]
    cx, cy = x + 0.5 * w, y + 0.5 * h
    t = math.atan(slope)
    c, s = math.cos(t), math.sin(t)
    u = cx * c + cy * s
    v = -cx * s + cy * c
    eu = 0.5 * (w * c + h * abs(s))
    ev = 0.5 * (w * abs(s) + h * c)
    u0, u1 = float((u - eu).min()), float((u + eu).max())
    v0, v1 = float((v - ev).min()), float((v + ev).max())
    if u1 - u0 < 1.5 * unit or not 0.15 * unit <= v1 - v0 <= 3.5 * unit:
        return None
    pad = int(min(64, max(8, round(0.22 * (v1 - v0))))) + 6
    um, vm = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
    width, height = math.ceil(u1 - u0 + 2 * pad), math.ceil(v1 - v0 + 2 * pad)
    px, py = um * c - vm * s, um * s + vm * c
    matrix = cv2.getRotationMatrix2D((px, py), math.degrees(t), 1.0)
    matrix[:, 2] += (0.5 * width - px, 0.5 * height - py)
    crop = _flatten(cv2.warpAffine(gray, matrix, (width, height), flags=cv2.INTER_CUBIC))
    # The exact ink box comes from the deskewed pixels, not from the shrunken view.
    ys, xs = np.nonzero(crop < BACKGROUND - 90)
    if len(xs) < 8:
        return None
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    margin = int(min(64, max(8, round(0.22 * (y1 - y0)))))
    left, top = max(0, x0 - margin), max(0, y0 - margin)
    right, bottom = min(width, x1 + margin), min(height, y1 + margin)
    inverse = cv2.invertAffineTransform(matrix)
    rect = np.float32(
        [
            [(x0, y0), (x1, y0), (x1, y1), (x0, y1)],
            [(left, top), (right, top), (right, bottom), (left, bottom)],
        ]
    )
    ink, quad = cv2.transform(rect, inverse)
    lo, hi = ink.min(0), ink.max(0)
    frame_h, frame_w = gray.shape
    box = [lo[0] / frame_w, lo[1] / frame_h, (hi[0] - lo[0]) / frame_w, (hi[1] - lo[1]) / frame_h]
    return dict(
        image=np.ascontiguousarray(crop[top:bottom, left:right]),
        box=[round(float(value), 5) for value in box],
        quad=[[round(float(value), 5) for value in point] for point in quad / (frame_w, frame_h)],
        angle=math.degrees(t),
        height=float(y1 - y0),
        components=int(len(ids)),
        cut=bool(lo[0] <= 0.5 or lo[1] <= 0.5 or hi[0] >= frame_w - 0.5 or hi[1] >= frame_h - 0.5),
        key=(round(vm / (0.5 * unit)), um),
    )


def locate_lines(image, max_lines=MAX_LINES):
    """Return the text lines of a BGR or grayscale frame, in reading order.

    Each line is a dict: image (deskewed grayscale crop), box ([x, y, w, h] as
    fractions of the frame, around the ink), quad (crop corners as fractions),
    angle (degrees; positive when the right end is lower), height (ink height in
    frame pixels), components and cut (ink touches the frame border).
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 2:
        gray = image
    else:
        return []
    if gray.dtype != np.uint8:  # float frames arrive either in 0..1 or in 0..255
        gray = np.clip(gray * (255.0 if float(gray.max()) <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    if min(gray.shape) < 24:
        return []
    view, zoom = _view(gray)
    st, unit = _components(ink_image(view))
    if len(st) < 2:
        return []
    st, unit = st / zoom, unit / zoom
    cx, cy = _centres(st)
    weight = np.sqrt(st[:, 4])
    groups = []
    for chain in _chains(st, unit):
        groups += _split(chain, cx, cy, weight, unit) if len(groups) < MAX_GROUPS else [chain]
    lines = []
    for group, (slope, _) in _merge(groups[:MAX_GROUPS], st, unit):
        for piece in _columns(group, st, slope, unit):
            line = _finish(piece, st, slope, unit, gray)
            if line is not None:
                lines.append(line)
    lines.sort(key=lambda line: line.pop("key"))
    return lines[:max_lines]
