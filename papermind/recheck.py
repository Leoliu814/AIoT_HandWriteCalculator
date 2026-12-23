"""Targeted post-checks for handwriting. Never use the right-hand answer as an OCR hint."""

from pathlib import Path
import numpy as np
import cv2

from .model import GlyphNet, SYMBOLS, normalize

PATH = Path(__file__).resolve().parents[1] / "models" / "review.npz"


def upper_shape(part):
    """Look for a top loop, both sides of an open bowl, or a flat seven with one stem."""
    mask = cv2.resize(part, (36, 48), interpolation=cv2.INTER_AREA)
    ink = np.uint8(mask > 100) * 255
    if part.shape[0] > 1.42 * part.shape[1]:
        # Some tall nines have an open, right-facing head. Trace the centre
        # of the ink down the top half. The stroke first moves left, then
        # turns back toward the descending stem. A seven has no such return.
        rows = ink[:27] > 0
        counts = rows.sum(1)
        centers = (rows * np.arange(36)).sum(1) / np.maximum(counts, 1)
        valley = int(np.argmin(np.where(counts[5:18] > 0, centers[5:18], 99))) + 5
        head = centers[:5][counts[:5] > 0]
        bend = centers[valley - 1 : valley + 2][counts[valley - 1 : valley + 2] > 0]
        stem = centers[valley + 5 : valley + 10][counts[valley + 5 : valley + 10] > 0]
        if (
            len(head) >= 3
            and len(bend) >= 2
            and len(stem) >= 3
            and bend.mean() < 9
            and head.mean() - bend.mean() > 8
            and stem.mean() - bend.mean() > 12
            and np.count_nonzero(counts[: valley + 1]) >= valley - 1
        ):
            return "hook"
    cnts, links = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)[-2:]
    if links is not None:
        for c, l in zip(cnts, links[0]):
            if l[3] < 0:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if (
                w >= 5
                and h >= 4
                and y + h * 0.5 < 26
                and y + h <= 36
                and 28 <= cv2.contourArea(c) <= 620
            ):
                return "loop"
    # A loop often remains open at one edge under uneven light or a thin pen.
    rows = ink[6:26] > 0
    left = np.argmax(rows, axis=1)
    right = 35 - np.argmax(rows[:, ::-1], axis=1)
    span = right - left + 1
    split = (span - rows.sum(1) >= 5) & rows.any(1)
    if np.count_nonzero(split) >= 7:
        return "bowl"
    if (
        np.count_nonzero(split) <= 2
        and np.count_nonzero(np.any(ink[:10] > 0, axis=0)) >= 24
        and np.count_nonzero(np.any(ink[11:21] > 0, axis=0)) <= 21
    ):
        return "bar"
    return ""


def alternate_ink(crop, context):
    """Revisit the original grayscale samples inside the deskewed strip.
    A stricter local cut can restore the white centre of a small handwritten nine
    when the low contrast mask has made adjacent dark strokes touch.
    """
    if not context or "rect" not in context:
        return crop
    y, x = context["top"], context["left"]
    h, w = crop.shape
    if context["matrix"] is None:
        view = context["rect"][y : y + h, x : x + w]
    else:
        mat = context["matrix"].copy()
        mat[:, 2] -= (x, y)
        view = cv2.warpAffine(context["rect"], mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
    k = max(7, min(47, (h // 2) | 1))
    # Morphological closing estimates the paper even across broad strokes.
    light = cv2.morphologyEx(
        view, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    )
    ink = cv2.subtract(light, view)
    ink[crop < 68] = 0
    return ink


def core_mask(original, shade):
    if not shade.size:
        return original
    cutoff = max(9, round(0.52 * cv2.minMaxLoc(shade)[1]))
    a = cv2.threshold(shade, cutoff, 255, cv2.THRESH_BINARY)[1]
    if cv2.countNonZero(a) < 0.43 * cv2.countNonZero(original):
        return original
    x, y, w, h = cv2.boundingRect(a)
    if w < original.shape[1] * 0.51 or h < original.shape[0] * 0.72:
        return original
    return a[y : y + h, x : x + w]


def straight_cross(part):
    """Support a plus sign with a faded stroke, without using the numerical result."""
    h, w = part.shape
    if not 0.42 * h < w < 1.75 * h or min(h, w) < 8:
        return False
    ink = cv2.resize(part, (36, 48), interpolation=cv2.INTER_AREA) > 86
    widths = ink.sum(1)
    y = int(np.argmax(widths))
    if not 13 <= y <= 34 or widths[y] < 26:
        return False
    centers = (ink * np.arange(36)).sum(1) / np.maximum(widths, 1)
    stem = []
    coverage = []
    for bounds in (slice(1, y - 5), slice(y + 5, 47)):
        n = widths[bounds]
        axis = centers[bounds][n > 0]
        coverage.append(float(len(axis)) / len(n))
        if len(axis) < max(4, 0.40 * len(n)) or np.mean(n > 16) > 0.10 or np.ptp(axis) > 9:
            return False
        if not 6 < np.mean(axis) < 29:
            return False
        stem.append(np.mean(axis))
    return max(coverage) > 0.82 and abs(stem[0] - stem[1]) < 8


class DigitReview:
    def __init__(self):
        self.net = GlyphNet(PATH)

    def refine(self, tokens, scores, uncertain, pieces, tilt, glyph, crop, context):
        if len(pieces) != len(tokens) or not 3 <= len(tokens) <= 31:
            return
        # Leave unambiguous ordinary digits alone. The secondary CNN is never
        # used to reinterpret operators, page markings or joined symbols.
        ids = []
        shapes = {}
        for i, (_, _, part) in enumerate(pieces):
            c = tokens[i]
            if not c.isdigit() or min(part.shape) < 3:
                continue
            if c in "79":
                shapes[i] = upper_shape(part)
            conflict = (c == "7" and shapes[i] in ("loop", "bowl", "hook")) or (
                c == "9" and shapes[i] == "bar"
            )
            weak = i in uncertain or scores[i] < 0.96
            if conflict or weak:
                ids.append(i)
        if not ids:
            return
        tone = alternate_ink(crop, context)
        marks = [
            (
                pieces[i][2]
                if shapes.get(i) == "hook"
                else core_mask(pieces[i][2], tone[:, pieces[i][0] : pieces[i][1]])
            )
            for i in ids
        ]
        imgs = [normalize(m) for m in marks]
        extra = self.net.probabilities(imgs)
        prior = glyph.probabilities(imgs)
        for i, p, q in zip(ids, prior, extra):
            c = tokens[i]
            d = SYMBOLS[int(q.argmax())]
            other = SYMBOLS[int(p.argmax())]
            conf = float(q.max())
            old = float(p.max())
            if not d.isdigit():
                continue
            if (
                c in "79"
                and d == "9"
                and other == "9"
                and shapes.get(i) == "hook"
                and old > 0.72
                and conf > 0.80
            ):
                tokens[i] = "9"
                scores[i] = round(conf, 4)
                uncertain.discard(i)
                continue
            if c == d:
                if c in "79" and conf >= 0.99 and other == c and old >= 0.97:
                    scores[i] = round(max(conf, scores[i]), 4)
                    uncertain.discard(i)
                continue
            pair = {c, d} == {"7", "9"}
            topology = shapes.get(i, "")
            supports = (d == "9" and topology in ("loop", "bowl", "hook")) or (
                d == "7" and topology == "bar"
            )
            if pair and supports and conf > 0.97 and other == d and old > 0.92:
                tokens[i] = d
                scores[i] = round(conf, 4)
                uncertain.discard(i)
            elif (
                i in uncertain
                and (c in "79" or d in "79" or (abs(tilt) >= 4.0 and conf >= 0.99))
                and other == d
                and old >= 0.84
                and conf > 0.945
                and scores[i] < 0.975
            ):
                tokens[i] = d
                scores[i] = round(conf, 4)
                if conf > 0.997 and old > 0.995 and (c in "79" or d in "79"):
                    uncertain.discard(i)
            elif pair and supports and conf >= 0.97 and scores[i] < 0.93:
                uncertain.add(i)
