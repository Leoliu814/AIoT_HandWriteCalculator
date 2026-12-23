"""Locate a handwritten arithmetic line in an unmarked image.
All positions are inferred from the current pixels, with no prior page geometry.
"""

import time
import math
import re

import numpy as np
import cv2
from .sequence import LineNet
from .groups import (
    MAX_ROWS,
    line_groups,
    reading_order,
    balanced_strip,
    crossing_strokes,
    close_exercises,
    segment_box,
)
from .recheck import DigitReview, straight_cross
from .model import GlyphNet, SYMBOLS, normalize
from .arithmetic import evaluate, InputError, canonical

GUIDE = "请让算式清晰完整入镜，多题之间留一点空白"
OPS = set("+-*/")
VALID = re.compile(r"-?[0-9]+(?:[+*/-][0-9]+)+(?:=(?:-?[0-9]+)?)?\Z")


def ink_image(gray, digital=False):
    if digital:
        return cv2.threshold(gray, 165, 255, cv2.THRESH_BINARY_INV)[1]
    # Local contrast preserves ink across gradients and soft shadows.
    k = max(37, min(85, (min(gray.shape) // 12) | 1))
    bg = cv2.boxFilter(gray, -1, (k, k), normalize=True)
    ink = cv2.subtract(bg, gray)
    # Estimate the contrast of the darker strokes. Faint tilted notebook lines
    # stay below the cutoff, and light writing still survives on plain paper.
    hist = cv2.calcHist([ink], [0], None, [256], [0, 256]).ravel()[18:]
    peak = 18 + np.searchsorted(hist.cumsum(), hist.sum() * 0.975)
    threshold = min(42, max(17, int(peak * 0.26)))
    mask = cv2.threshold(ink, threshold, 255, cv2.THRESH_BINARY)[1]
    mask[bg < 73] = 0
    # Remove long, thin rules without erasing the much shorter minus and equals signs.
    if gray.shape[1] >= 300:
        long = max(110, round(gray.shape[1] * 0.47))
        rows = cv2.reduce(mask, 1, cv2.REDUCE_SUM, dtype=cv2.CV_32S).ravel()
        ids = np.flatnonzero(rows >= long * 255)
        if 0 < len(ids) < 0.16 * gray.shape[0]:
            candidates = mask[ids].copy()
            rules = cv2.morphologyEx(
                candidates, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (long, 1))
            )
            if cv2.countNonZero(rules):
                mask[ids] = cv2.subtract(candidates, rules)
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8))
    return mask


def choose_line(stats, shape, digital=False):
    """Fit a robust line through components of similar height, using their midpoints.
    Tiny dots and short horizontal strokes are joined only after estimating the line.
    """
    H, W = shape
    x, y, w, h, area = stats.astype(np.float32).T
    cx = x + w * 0.5
    cy = y + h * 0.5
    min_h = max(7, min(H, W) * 0.016)
    ok = (
        (x > 0)
        & (y > 0)
        & (x + w < W)
        & (y + h < H)
        & (w < W * 0.94)
        & (h < H * 0.985)
        & (area >= 3)
    )
    if digital:
        ok = (area >= 3) & (w < W * 0.98)
    anchors = (
        ok
        & (h >= min_h)
        & (w >= 2)
        & (w < h * 3.1)
        & (area > np.maximum(8, h * 0.58))
        & (area > 0.017 * w * h)
    )
    # Borders of paper and window frames tend to have empty centres and huge spans.
    if not digital:
        anchors &= (h < H * 0.985) & (w < W * 0.74) & ((area < 0.90 * w * h) | (w < h * 0.44))
    ids = np.flatnonzero(anchors)
    if not len(ids):
        return None
    d = ((cx - W * 0.5) / W) ** 2 + ((cy - H * 0.5) / H) ** 2
    merit = np.minimum(h, 0.25 * min(H, W)) / (1 + 4 * d)
    ids = ids[np.argsort(-merit[ids])[:90]]
    n = len(ids)
    xs, ys, hs = cx[ids], cy[ids], h[ids]
    # Cover both left and right roll. Preserve the original low-angle seeds.
    slopes = np.float32(
        [
            0,
            -0.09,
            0.09,
            -0.18,
            0.18,
            -0.29,
            0.29,
            -0.39,
            0.39,
            -0.5,
            0.5,
            -0.61,
            0.61,
            -0.74,
            0.74,
            -0.88,
            0.88,
            -1.03,
            1.03,
        ]
    )
    seeds = min(24, n)
    dx = xs[None, :] - xs[:seeds, None]
    dy = ys[None, :] - ys[:seeds, None]
    ratio = hs[None, :] / hs[:seeds, None]
    dist = np.abs(dy[:, None, :] - slopes[None, :, None] * dx[:, None, :]) / hs[:seeds, None, None]
    weights = np.maximum(0, 1 - (dist / 0.55) ** 2)
    weights *= np.minimum(1, np.minimum(ratio / 0.77, 1.13 / ratio))[:, None, :]
    weights *= ((ratio > 0.36) & (ratio < 1.79) & (np.abs(dx) < hs[:seeds, None] * 19))[:, None, :]
    scores = weights.sum(2)
    scores *= np.minimum(hs[:seeds, None] / (min(H, W) * 0.12), 1) ** 0.40
    scores *= np.exp(-2.5 * d[ids[:seeds], None])
    scores -= 0.17 * np.abs(slopes[None, :])
    a, b = np.unravel_index(scores.argmax(), scores.shape)
    inliers = ids[weights[a, b] > 0.34]
    if not len(inliers):
        return None
    # Keep the connected run, not unrelated text on the other side of a page.
    inliers = inliers[np.argsort(cx[inliers])]
    seed = ids[a]
    gaps = x[inliers[1:]] - (x[inliers[:-1]] + w[inliers[:-1]])
    parts = np.split(inliers, np.flatnonzero(gaps > h[seed] * 3.75) + 1)
    main = next(p for p in parts if seed in p)
    # A chance diagonal between two columns can win the global score. Refit
    # on neighbours of the selected run once the distant column is excluded.
    if len(parts) > 1:
        unit = float(np.median(h[main]))
        local_slope = 0.0
        if len(main) > 1:
            local_slope = float((cy[main[-1]] - cy[main[0]]) / max(1, cx[main[-1]] - cx[main[0]]))
        local = np.flatnonzero(
            anchors
            & (h > 0.54 * unit)
            & (h < 1.66 * unit)
            & (cx > min(x[main]) - 3.7 * unit)
            & (cx < max(x[main] + w[main]) + 3.7 * unit)
            & (np.abs(cy - cy[seed] - (cx - cx[seed]) * local_slope) < 0.57 * unit)
        )
        if len(local) > len(main):
            main = local
    xx, yy = cx[main], cy[main]
    mx, my = xx.mean(), yy.mean()
    nominal = float(np.median(h[main]))
    slope = float(((xx - mx) * (yy - my)).sum() / max(1, ((xx - mx) ** 2).sum()))
    if len(main) < 2:
        slope = 0.0
    elif abs(slope) > 1.13:
        return None
    # Distances are relative to the estimated writing size.
    deviation = np.abs(cy - my - slope * (cx - mx))
    if abs(slope) > 0.55:
        deviation /= math.hypot(1.0, slope)
    near = ok & (deviation < 0.65 * nominal) & (h <= nominal * 1.94) & (w <= nominal * 3.5)
    # A long descender can double the height of one digit. Keep an aligned,
    # compact mark when its neighbours place it on this line. Exclude long
    # vertical borders and strokes spanning the centres of two rows.
    tall = (
        ok
        & (h > 1.94 * nominal)
        & (h <= 3.15 * nominal)
        & (w > h * 0.085)
        & (w < h * 0.86)
        & (area > h * 1.33)
        & (area < 0.65 * w * h)
        & (deviation < 0.48 * nominal)
    )
    if tall.any() and len(main) >= 2:
        candidates = np.flatnonzero(tall)
        # A minus or equals sign can lie between a digit and the fitted anchors.
        neighbors = np.flatnonzero(near & (np.maximum(w, h) > 0.32 * nominal))
        if not len(neighbors):
            neighbors = main
        dist = np.abs(cx[candidates, None] - cx[neighbors])
        margin = dist - (w[candidates, None] + w[neighbors]) * 0.5
        near[candidates] = np.min(margin, axis=1) < nominal * 1.45
        # Repeated tall digits are each other’s nearest neighbours and may
        # already be strong inliers in the fitted baseline.
        near[main] |= tall[main]
    near &= area >= max(3, nominal**2 * 0.001)
    near &= (cx > min(x[main]) - nominal * 2.3) & (cx < max(x[main] + w[main]) + nominal * 2.3)
    # Gaps in faint notebook ruling can otherwise look like several minus signs.
    near &= ~((w > 1.20 * nominal) & (area < w * max(1.6, 0.038 * nominal)))
    # A thresholded pen stroke may split exactly where the upper curve of
    # a nine turns. Rejoin a nearby fragment only if it is aligned with a
    # tall stroke and nearly touches it. Avoid widening the whole text band.
    if abs(slope) > 0.07:
        fragments = np.flatnonzero(
            ok
            & ~near
            & (deviation <= 1.12 * nominal)
            & (deviation >= 0.65 * nominal)
            & (w < 0.94 * nominal)
            & (h < 0.60 * nominal)
            & (area > max(5, 0.003 * nominal**2))
        )
        bases = np.flatnonzero(near & (h >= 0.67 * nominal) & (w < 1.65 * nominal))
        if 0 < len(fragments) < 40 and 0 < len(bases) < 40:
            i, j = fragments[:, None], bases[None, :]
            dx = cx[i] - cx[j]
            dy = cy[i] - cy[j]
            gx = np.maximum(0, np.abs(dx) - 0.5 * (w[i] + w[j]))
            gy = np.maximum(0, np.abs(dy) - 0.5 * (h[i] + h[j]))
            aligned = np.abs(dx + slope * dy) < 0.40 * nominal * math.hypot(1, slope)
            gap = max(3.0, 0.082 * nominal)
            near[fragments] = np.any(aligned & (gx * gx + gy * gy <= gap * gap), axis=1)
    keep = np.flatnonzero(near)
    if len(keep) < 2 or len(keep) > 65:
        return None
    # Sparse background or a single letter should not trigger arithmetic.
    length = float(np.max(x[keep] + w[keep]) - np.min(x[keep]))
    if length < nominal * 1.10 or length > nominal * 29:
        return None
    return keep, slope, nominal


def _prepared(gray, digital=False):
    if min(gray.shape) < 24:
        return None
    view = gray
    if max(view.shape) > 1024:
        zoom = 1024.0 / max(view.shape)
        view = cv2.resize(
            view,
            None,
            fx=zoom,
            fy=zoom,
            interpolation=cv2.INTER_LINEAR if zoom > 0.71 else cv2.INTER_AREA,
        )
    mask = ink_image(view, digital)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num <= 2 or num > 4200:
        return None
    return view, labels, stats


def find_strip(gray, digital=False, context=None):
    # Compatibility for tools that explicitly request a single strip.
    prepared = _prepared(gray, digital)
    if prepared is None:
        return None
    view, labels, stats = prepared
    group = next(line_groups(stats[1:], view.shape, digital, choose_line), None)
    if group is None:
        return None
    return _extract(prepared, group, digital, context)


def _extract(prepared, group, digital, context):
    view, labels, stats = prepared
    num = len(stats)
    ids, slope, nominal = group
    ids = ids + 1
    corners = stats[ids]
    x, y = map(int, corners[:, :2].min(0))
    r, b = map(int, (corners[:, :2] + corners[:, 2:4]).max(0))
    if context is not None:
        H, W = view.shape
        context["box"] = [
            round(x / W, 5),
            round(y / H, 5),
            round((r - x) / W, 5),
            round((b - y) / H, 5),
        ]
    if not digital and context is not None:
        # A digit cut by the frame must not disappear and leave a shorter,
        # syntactically valid sum. Check only continuations at either end.
        xx, yy, ww, hh, aa = stats[1:].T
        edge = (xx == 0) | (yy == 0) | (xx + ww >= view.shape[1]) | (yy + hh >= view.shape[0])
        boundary = np.flatnonzero(
            edge
            & (hh >= 0.28 * nominal)
            & (hh < 2.1 * nominal)
            & (ww > nominal * 0.055)
            & (ww < nominal * 1.72)
            & (aa > 0.018 * nominal**2)
        )
        if len(boundary):
            X = xx[boundary] + ww[boundary] * 0.5
            Y = yy[boundary] + hh[boundary] * 0.5
            y0 = np.median(
                corners[:, 1] + 0.5 * corners[:, 3] - slope * (corners[:, 0] + 0.5 * corners[:, 2])
            )
            close = np.abs(Y - slope * X - y0) < 0.72 * nominal * math.hypot(1, slope)
            extra = np.minimum(np.abs(X - x), np.abs(X - r)) < 1.45 * nominal
            if np.any(close & extra):
                context["cut"] = True
    take = np.zeros(num, np.uint8)
    take[ids] = 255
    crop = take[labels[y:b, x:r]]
    A = None
    if abs(slope) > 0.012:
        A = cv2.getRotationMatrix2D((0, 0), math.degrees(math.atan(slope)), 1.0)
        hh, ww = crop.shape
        pts = np.matmul(np.float64([[0, 0], [ww, 0], [0, hh], [ww, hh]]), A[:, :2].T)
        A[:, 2] = 1 - pts.min(0)
        # Warp only the area containing registered ink. A long rotated line can
        # otherwise allocate and resample a large empty rectangle on the board.
        if abs(slope) > 0.55:
            pts = cv2.boxPoints(cv2.minAreaRect(cv2.findNonZero(crop))).astype(np.float64)
            pts = np.matmul(pts, A[:, :2].T)
            A[:, 2] += np.ceil(2 - pts.min(0) - A[:, 2])
        ow, oh = np.ceil(pts.max(0) - pts.min(0) + 4).astype(int)
        crop = cv2.warpAffine(crop, A, (int(ow), int(oh)), flags=cv2.INTER_LINEAR)
    bx, by, bw, bh = cv2.boundingRect(np.uint8(crop > 70))
    if bh < 7 or bw < 10:
        return None
    crop = crop[by : by + bh, bx : bx + bw]
    if context is not None:
        context.update(matrix=A, left=bx, top=by)
        if not digital:
            context["rect"] = view[y:b, x:r]
    # Normalize to a line, preserving all horizontal distances between characters.
    target = max(22, min(30, int(round(22.5 * bh / nominal))))
    width = round(target * bw / bh)
    if width < 18 or width > 800:
        return None
    interp = cv2.INTER_AREA if target < bh else cv2.INTER_LINEAR
    small = cv2.resize(crop, (width, target), interpolation=interp)
    pad = (32 - target) // 2
    strip = cv2.copyMakeBorder(small, pad, 32 - target - pad, 20, 20, cv2.BORDER_CONSTANT)
    return strip, crop, round(nominal, 1), round(math.degrees(math.atan(slope)), 1)


def assessed(text, mode="auto", warnings=None):
    """Return the same schema for camera, uploaded images, pen input and user corrections."""
    text = canonical(text)
    if len(text) > 31 or not re.fullmatch(r"[0-9+*/=\-]*", text):
        raise InputError("只支持数字、四则运算符和等号")
    expr, sep, answer = text.partition("=")
    actual = "check" if mode == "check" or (mode == "auto" and answer) else "calculate"
    result = {
        "found": True,
        "text": text,
        "expression": expr,
        "answer": answer,
        "mode": actual,
        "outcome": None,
        "issue": "",
        "uncertain": warnings or [],
        "provisional": False,
    }
    if "=" in answer:
        result["issue"] = "每道题只写一个等号，多道题请分行或拉开距离"
    elif not any(op in expr[1:] for op in OPS):
        result["issue"] = "请写完整算式，例如 12 + 7"
    else:
        try:
            result["outcome"] = evaluate(expr, answer, actual)
            if warnings:
                result["provisional"] = True
                result["issue"] = "已按当前读数试算，请核对橙色字符"
        except InputError as exc:
            result["issue"] = str(exc)
    return result


def columns(crop):
    """Return ink islands cut only at empty columns. Never force a cut in joined ink."""
    binary = np.uint8(crop >= 90) * 255
    has = np.any(binary > 0, axis=0)
    jumps = np.diff(np.r_[0, has.astype(np.int8), 0])
    pieces = []
    for x0, x1 in zip(np.flatnonzero(jumps == 1), np.flatnonzero(jumps == -1)):
        part = binary[:, x0:x1]
        x, y, w, h = cv2.boundingRect(part)
        if max(w, h) < 0.15 * crop.shape[0]:
            continue
        pieces.append((x0, x1, part[y : y + h]))
    return pieces


def geometry(part):
    """Operator checks deliberately require strong evidence from the shape."""
    h, w = part.shape
    rows = np.count_nonzero(part, axis=1)
    if w > 2.8 * h and np.max(rows) > 0.37 * w:
        return "-"
    if h < 0.95 * w:
        runs = np.flatnonzero(np.diff(np.r_[0, (rows > 0).astype(int), 0])).reshape(-1, 2)
        if len(runs) == 2 and all((rows[a:b].max() > 0.38 * w) for a, b in runs):
            return "="
    if 0.4 * w < h < 1.45 * w:
        runs = np.flatnonzero(np.diff(np.r_[0, (rows > 0).astype(int), 0])).reshape(-1, 2)
        if (
            len(runs) == 3
            and rows[slice(*runs[1])].max() > 0.42 * w
            and all(rows[slice(*runs[k])].max() < 0.37 * w for k in (0, 2))
        ):
            return "/"
    return ""


def diagonal(part):
    """A straight diagonal can support a slash proposed by the line reader."""
    h, w = part.shape
    if not (0.58 * h <= w < 1.75 * h) or h < 7:
        return False
    y, x = np.nonzero(part)
    x = x.astype(np.float32) - x.mean()
    y = y.astype(np.float32) - y.mean()
    yy = float(np.dot(y, y))
    slope = float(np.dot(x, y)) / max(yy, 1)
    return -1.6 < slope < -0.50 and float(np.std(x - slope * y)) < h * 0.135


class FreeReader:
    def __init__(self):
        self.seq = LineNet()
        self.glyph = GlyphNet()
        self.review = DigitReview()

    def detect(self, image, mode="auto", digital=False):
        t = time.monotonic()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        prepared = _prepared(gray, digital)
        result = dict(found=False, issue=GUIDE)
        if prepared is not None:
            rows, issue = self._scan(prepared, digital, mode)
            complete = [r for r in rows if VALID.fullmatch(r["text"])]
            partial = [r for r in rows if not VALID.fullmatch(r["text"])]
            if partial and not digital and issue == GUIDE:
                # Repair only incomplete candidates. A complete neighbour is never
                # reinterpreted because another exercise contains a faint stroke.
                extra, partial = self._recover(prepared, partial, complete, mode)
                complete.extend(extra)
            # Keep a malformed exercise editable beside valid neighbours. Exclude
            # isolated numbers and isolated page marks from the exercise count.
            for r in partial:
                if (
                    len(complete) < MAX_ROWS
                    and sum(c.isdigit() for c in r["text"]) >= 2
                    and any(c in OPS for c in r["expression"][1:])
                ):
                    complete.append(r)
            if complete:
                valid = reading_order(complete, prepared[0].shape)
                result = valid[0].copy()
                if len(valid) > 1:
                    result["lines"] = valid
            elif rows:
                result = rows[0]
            else:
                result["issue"] = issue
        result["ms"] = round((time.monotonic() - t) * 1000)
        return result

    def _scan(self, prepared, digital, mode):
        view, _, stats = prepared
        rows = []
        issue = GUIDE
        for group in line_groups(stats[1:], view.shape, digital, choose_line):
            context = {}
            located = _extract(prepared, group, digital, context)
            if located is None:
                continue
            strip, crop, height, angle = located
            if context.get("cut"):
                issue = "算式可能超出画面，请让左右两端都完整入镜"
                continue
            if height < 13 and not digital:
                if issue == GUIDE:
                    issue = "字迹太小，建议写大些或让镜头靠近算式"
                continue
            pieces = columns(crop)
            if crop.shape[0] >= 1.73 * height:
                uniform = balanced_strip(pieces, height)
                if uniform is not None:
                    strip = uniform
            raw = self.seq.recognize(strip)
            result = self._combine(raw, crop, strip, mode, angle, context, pieces)
            if not result.get("found"):
                continue
            text = result["text"]
            spans = close_exercises(text, pieces, height, VALID, MAX_ROWS - len(rows))
            if spans:
                for start, end in spans:
                    warnings = [i - start for i in result["uncertain"] if start <= i < end]
                    item = assessed(text[start:end], mode, warnings)
                    box = segment_box(
                        crop, pieces[start][0], pieces[end - 1][1], context, view.shape
                    )
                    item.update(
                        height=height, tilt=angle, box=box, scores=result["scores"][start:end]
                    )
                    rows.append(item)
            else:
                result.update(height=height, tilt=angle, box=context["box"])
                rows.append(result)
            if len(rows) >= MAX_ROWS:
                break
        return rows, issue

    def _recover(self, prepared, partial, known, mode):
        # Small gaps can split a glyph into two rows or make the measured
        # character height too small to include the last operand.
        def prefix(row):
            return bool(re.fullmatch(r"-?\d+(?:[*/+-]\d+)*[*/+-]", row["text"]))

        def aligned(a, b):
            x, y, w, h = a["box"]
            u, v, s, t = b["box"]
            return min(x + w, u + s) - max(x, u) > 0.45 * min(w, s) and abs(
                y + h / 2 - v - t / 2
            ) < 0.88 * (h + t)

        split = any(aligned(a, b) for k, a in enumerate(partial) for b in partial[k + 1 :])
        missing_operand = any(prefix(r) for r in partial)
        if not split and not missing_operand:
            return [], partial
        view, labels, _ = prepared
        # A missing operand can itself form a second fragment. A wider
        # closing in that case also reconnects compressed, low-contrast ink.
        k = 5 if missing_operand else 3
        joined = cv2.morphologyEx(np.uint8(labels != 0), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
        if not 3 < n <= 4200:
            return [], partial
        rows, _ = self._scan((view, labels, stats), False, mode)
        extra = []
        for row in rows:
            text = row["text"]
            if not VALID.fullmatch(text) or len(known) + len(extra) >= MAX_ROWS:
                continue
            if any(aligned(row, r) for r in known + extra):
                continue
            matched = [p for p in partial if aligned(row, p) and row["height"] > 1.24 * p["height"]]
            if not matched:
                continue
            start = None
            if len(matched) > 1:
                start = 0
            elif prefix(matched[0]) and text.startswith(matched[0]["text"]):
                x, _, w, _ = matched[0]["box"]
                a, _, c, _ = row["box"]
                if abs(x - a) < 0.04 and a + c > x + w:
                    start = len(matched[0]["text"])
            if start is None:
                continue
            flags = sorted(set(row["uncertain"]) | set(range(start, len(text))))
            row.update(assessed(text, mode, flags))
            extra.append(row)
            partial = [p for p in partial if p not in matched]
        return extra, partial

    def _combine(self, raw, crop, strip, mode, angle=None, context=None, pieces=None):
        chars = "".join(p[1] for p in raw)
        scores = [round(p[2], 4) for p in raw]
        if not chars or len(chars) > 31:
            return dict(found=False, issue=GUIDE)
        tokens = list(chars)
        uncertain = set()
        if pieces is None:
            pieces = columns(crop)
        # A second, independent classifier can resolve an uncertain CTC peak when
        # there is an unambiguous strip of untouched paper between neighbouring glyphs.
        if len(pieces) == len(raw):
            needs = []
            for i, (left, right, part) in enumerate(pieces):
                mark = geometry(part)
                # A four can also have crossing strokes. Only reinforce a
                # possible plus between operands, never a leading digit or
                # part of the handwritten integer after the equals sign.
                if (
                    tokens[i] == "+"
                    and 0 < i < len(tokens) - 1
                    and tokens[i - 1].isdigit()
                    and tokens[i + 1].isdigit()
                    and "=" not in tokens[:i]
                    and straight_cross(part)
                ):
                    mark = "+"
                if (
                    0 < i < len(tokens) - 1
                    and tokens[i - 1].isdigit()
                    and tokens[i + 1].isdigit()
                    and "=" not in tokens[:i]
                    and (tokens[i] == "*" or scores[i] < 0.88)
                    and crossing_strokes(part)
                ):
                    mark = "*"
                if mark and (scores[i] < 0.95 or mark == tokens[i]):
                    tokens[i] = mark
                    scores[i] = max(scores[i], 0.96)
                    continue
                if (scores[i] < 0.99 or not VALID.fullmatch(chars)) and tokens[i] != "=":
                    needs.append(i)
            probs = self.glyph.probabilities([normalize(pieces[k][2]) for k in needs])
            for i, p in zip(needs, probs):
                winner = SYMBOLS[int(p.argmax())]
                top = float(p.max())
                if winner == tokens[i]:
                    # Two weak, similar predictions can still be the same misread digit.
                    scores[i] = max(scores[i], round(top, 4))
                    if top < 0.90 and scores[i] < 0.965:
                        uncertain.add(i)
                elif tokens[i] == "/" and winner == "1":
                    # A slash is only viable between two operands on the left.
                    # Do not silently turn a possible division into a digit.
                    if not (
                        0 < i < len(tokens) - 1
                        and "=" not in tokens[:i]
                        and tokens[i - 1].isdigit()
                        and tokens[i + 1].isdigit()
                    ):
                        if top > 0.965 and VALID.fullmatch(chars[:i] + "1" + chars[i + 1 :]):
                            tokens[i] = "1"
                            scores[i] = round(top, 4)
                            if top <= 0.99:
                                uncertain.add(i)
                    elif scores[i] >= 0.56 and diagonal(pieces[i][2]):
                        scores[i] = max(scores[i], 0.9)
                    elif scores[i] < 0.8:
                        uncertain.add(i)
                elif top >= 0.986 and scores[i] < 0.89:
                    tokens[i] = winner
                    scores[i] = round(top, 4)
                elif scores[i] < 0.985:
                    uncertain.add(i)
        elif min(scores) < 0.9 or not VALID.fullmatch(chars):
            # Connected strokes or specks can cause an extra CTC emission.
            # Re-read at another width and only trust strong, aligned alternatives.
            short = cv2.resize(
                strip, (round(strip.shape[1] * 0.88), 32), interpolation=cv2.INTER_AREA
            )
            other = self.seq.recognize(short)
            second = "".join(p[1] for p in other)
            if second != chars:
                if (
                    len(pieces) == len(other) <= 31
                    and VALID.fullmatch(second)
                    and min(p[2] for p in other) > 0.93
                ):
                    matches = []
                    probs = self.glyph.probabilities([normalize(part) for _, _, part in pieces])
                    for (_, _, part), p in zip(pieces, probs):
                        matches.append(geometry(part) or SYMBOLS[int(p.argmax())])
                    if "".join(matches) == second:
                        tokens = list(second)
                        scores = [round(p[2], 4) for p in other]
                    else:
                        uncertain.add(int(np.argmin(scores)))
                else:
                    uncertain.add(int(np.argmin(scores)))
        uncertain.update(i for i, v in enumerate(scores) if v < 0.86)
        if angle is not None:
            self.review.refine(tokens, scores, uncertain, pieces, angle, self.glyph, crop, context)
        chars = "".join(tokens)
        if not VALID.fullmatch(chars) and len(tokens) == len(pieces):
            # Crossing strokes in a four can look like a plus. An isolated
            # slant may also be a one. Only accept a unique syntax repair
            # supported by both digit readers. The result remains tentative.
            changes = []
            for i in sorted(uncertain):
                if tokens[i] not in "+*/" or geometry(pieces[i][2]):
                    continue
                if not VALID.fullmatch(chars[:i] + "0" + chars[i + 1 :]):
                    continue
                mark = normalize(pieces[i][2])
                p = self.glyph.probabilities([mark])[0]
                q = self.review.net.probabilities([mark])[0]
                c = SYMBOLS[int(p.argmax())]
                if (
                    c.isdigit()
                    and int(q.argmax()) == int(p.argmax())
                    and min(p.max(), q.max()) >= 0.8
                ):
                    changes.append((i, c, round(float(min(p.max(), q.max())), 4)))
            if len(changes) == 1:
                i, c, s = changes[0]
                tokens[i] = c
                scores[i] = s
                chars = "".join(tokens)
        if not any(ch.isdigit() for ch in chars):
            return dict(found=False, issue=GUIDE)
        result = assessed(chars, mode, sorted(uncertain))
        result["scores"] = scores
        return result
