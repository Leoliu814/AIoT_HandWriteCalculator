"""Deterministic handwritten-equation pages built only from public data.

Glyph sources
  digits 0-9       MNIST test split, fetched and md5-verified by train/digits.py
  letters x f y    EMNIST letters test split (NIST, public): 28x28, case-merged
  + - * / =        the project's operator strokes (same construction as train/lines.py)
  ( ) ?            parametric strokes drawn here with the same jitter

Each sample is written twice: the full photo-like page, and a tight clean
crop of each line, so line location and line reading can be evaluated apart.

The reference solver below exists only to compute ground truth. It is written
independently of papermind.equations so the two can cross-check each other.

Run with -I because it reads downloaded files:
  python -I tools/eq_samples.py --emnist <dir with emnist-letters-test-*.gz> \
      --out local/equations/probe --count 240 [--pairs 60] [--seed 4711]
"""

import argparse
import gzip
import hashlib
import json
import re
import struct
import sys
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))
from digits import mnist  # noqa: E402

PROVENANCE = {
    "mnist": "https://ossci-datasets.s3.amazonaws.com/mnist/ (see train/digits.py; test split)",
    "emnist": "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip (emnist-letters test split, IDX)",
    "operators": "AIoT_HandWriteCalculator train/lines.py op(), MIT licence",
    "parens_question": "parametric strokes in this file (parentheses: cubic-Bezier arcs; "
    "the first probe/bench sets, generated 2026-12-23, used angular 5-point polylines)",
}
LETTERS = "xfy"


def load_letters(idx_dir):
    """Return {letter: [28x28 uint8, upright]} for the letters used in equations.

    idx_dir holds the EMNIST letters test split as gzip'd IDX files.
    """
    idx_dir = Path(idx_dir)
    with gzip.open(idx_dir / "emnist-letters-test-images-idx3-ubyte.gz") as f:
        magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
        if (magic, rows, cols) != (2051, 28, 28):
            raise SystemExit("unexpected EMNIST image header %r" % ((magic, rows, cols),))
        images = np.frombuffer(f.read(), np.uint8).reshape(count, rows, cols)
    with gzip.open(idx_dir / "emnist-letters-test-labels-idx1-ubyte.gz") as f:
        magic, n = struct.unpack(">II", f.read(8))
        if (magic, n) != (2049, count):
            raise SystemExit("unexpected EMNIST label header")
        labels = np.frombuffer(f.read(), np.uint8)
    wanted = set(LETTERS)
    out = {c: [] for c in wanted}
    # EMNIST stores each image transposed; transpose back to an upright glyph.
    for label, im in zip(labels, images):
        ch = chr(ord("a") + int(label) - 1)
        if ch in wanted:
            out[ch].append(im.T.copy())
    missing = [c for c, v in out.items() if not v]
    if missing:
        raise SystemExit("EMNIST letters file has no samples for %r" % missing)
    return out


def op(rng, ch):
    """Operator ink on black, with the stroke jitter of the project's training data."""
    m = np.zeros((80, 86), np.uint8)
    t = int(rng.integers(4, 11))

    def stroke(p):
        st = np.int32(np.array(p) + rng.normal(0, 2, (len(p), 2)))
        cv2.polylines(m, [st], False, 255, t, cv2.LINE_AA)

    if ch == "+":
        stroke([(14, 39), (40, 40), (71, 40)])
        stroke([(42, 13), (43, 40), (43, 68)])
    elif ch == "-":
        stroke([(10, 39), (42, 40), (74, 40)])
    elif ch == "=":
        delta = int(rng.integers(8, 16))
        for sign in (-1, 1):
            x = int(rng.integers(-4, 5))
            stroke([(12 + x, 40 + delta * sign), (43 + x, 40 + delta * sign), (73 + x, 40 + delta * sign)])
    elif ch == "/":
        if rng.random() < 0.22:
            stroke([(71, 11), (44, 40), (14, 69)])
        else:
            stroke([(11, 40), (44, 40), (75, 40)])
            for y in (15, 65):
                cv2.circle(m, (int(rng.normal(43, 3)), y), int(rng.integers(4, 9)), 255, -1, cv2.LINE_AA)
    elif ch == "*":
        stroke([(16, 16), (43, 40), (66, 65)])
        stroke([(70, 15), (43, 40), (18, 64)])
    elif ch in "()":
        # A curved bracket: 16 samples along a cubic Bezier bow, with the same jitter.
        bow = float(rng.uniform(28, 40))
        p0, p3 = (62.0, 5.0), (62.0, 75.0)
        p1, p2 = (62.0 - bow, 22.0), (62.0 - bow, 58.0)
        pts = []
        for k in range(16):
            s, u = k / 15.0, 1.0 - k / 15.0
            pts.append((u**3 * p0[0] + 3 * u * u * s * p1[0] + 3 * u * s * s * p2[0] + s**3 * p3[0],
                        u**3 * p0[1] + 3 * u * u * s * p1[1] + 3 * u * s * s * p2[1] + s**3 * p3[1]))
        if ch == ")":
            pts = [(120.0 - x, y) for x, y in pts]
        stroke(pts)
    elif ch == "?":
        cv2.putText(m, "?", (34, 64), cv2.FONT_HERSHEY_SIMPLEX, 1.9, 255, max(2, t - 2), cv2.LINE_AA)
    else:
        raise ValueError("no glyph for %r" % ch)
    return m


class Glyphs:
    def __init__(self, letters, digits):
        self.letters = letters
        self.digits = digits

    def ink(self, ch, rng):
        if ch.isdigit():
            bank = self.digits[int(ch)]
        elif ch in self.letters:
            bank = self.letters[ch]
        else:
            return op(rng, ch)
        return bank[int(rng.integers(len(bank)))]


def tight(im):
    x, y, w, h = cv2.boundingRect(np.uint8(im > 72))
    return im[y : y + h, x : x + w]


def line_ink(text, rng, glyphs, size):
    """Center-aligned glyphs on one midline. Ink is 255 on 0."""
    pieces = []
    x = size
    for ch in text:
        im = tight(glyphs.ink(ch, rng))
        h, w = im.shape
        scale = size * (0.78 if ch in "+-*/=?" else 1.0) / max(h, w)
        tw, th = max(2, round(w * scale)), max(2, round(h * scale))
        im = cv2.resize(im, (tw, th), interpolation=cv2.INTER_CUBIC)
        cy = size + round(rng.normal(0, 0.047) * size)
        pieces.append((im, x, int(max(0, cy - th // 2))))
        x += tw + max(-2, round(size * rng.uniform(0.11, 0.38)))
    canvas = np.zeros((2 * size, x + size), np.uint8)
    for im, px, py in pieces:
        sub = canvas[py : py + im.shape[0], px : px + im.shape[1]]
        np.maximum(im, sub, out=sub)
    ys, xs = np.nonzero(canvas)
    return canvas[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


# ---------------------------------------------------------------- ground truth
def linear(text):
    """Parse an expression in x into (a, b) meaning a*x + b. Exact."""
    s, pos = text.replace(" ", ""), 0

    def num():
        nonlocal pos
        if s.startswith("x", pos):
            pos += 1
            return Fraction(1), Fraction(0)
        if s[pos] == "(":
            pos += 1
            a, b = add()
            assert s[pos] == ")", text
            pos += 1
            return a, b
        j = pos
        while j < len(s) and s[j].isdigit():
            j += 1
        assert j > pos, text
        v = Fraction(int(s[pos:j]))
        pos = j
        return Fraction(0), v

    def factor():
        nonlocal pos
        if s[pos] == "-":
            pos += 1
            a, b = factor()
            return -a, -b
        a, b = num()
        while pos < len(s) and s[pos] in "*/":
            o = s[pos]
            pos += 1
            c, d = factor()
            assert a * c == 0, "not linear: " + text
            if o == "*":
                a, b = a * d + b * c, b * d
            else:
                assert c == 0 and d != 0, text
                a, b = a / d, b / d
        return a, b

    def term():
        nonlocal pos
        a, b = factor()
        while pos < len(s) and s[pos] not in "+-)":
            c, d = factor()  # implicit multiplication: 3x, 2(x+1)
            assert a * c == 0, "not linear: " + text
            a, b = a * d + b * c, b * d
        return a, b

    def add():
        nonlocal pos
        a, b = term()
        while pos < len(s) and s[pos] in "+-":
            o = s[pos]
            pos += 1
            c, d = term()
            a, b = (a + c, b + d) if o == "+" else (a - c, b - d)
        return a, b

    a, b = add()
    assert pos == len(s), text
    return a, b


def fmt(v):
    v = Fraction(v)
    return str(v.numerator) if v.denominator == 1 else "%d/%d" % (v.numerator, v.denominator)


def solve_lines(lines):
    """Ground truth for a page: one equation, or a definition plus a query."""
    if len(lines) == 2:
        definition, query = lines
        a, b = linear(definition.split("=")[1])
        arg = Fraction(int(query[2:])) if query.startswith("x=") else Fraction(int(query[2:-3]))
        return {"kind": "function", "answer": fmt(a * arg + b)}
    left, right = lines[0].split("=")
    if re.fullmatch(r"\d+/x", left):
        return {"kind": "equation", "answer": "x=" + fmt(Fraction(int(left[:-2]), int(right)))}
    if "x" not in lines[0]:
        return {"kind": "arithmetic", "answer": fmt(linear(right)[1])}
    a, b = linear(left)
    c, d = linear(right)
    a, b = a - c, b - d
    if a == 0:
        return {"kind": "equation", "answer": "infinite" if b == 0 else "none"}
    return {"kind": "equation", "answer": "x=" + fmt(-b / a)}


# ---------------------------------------------------------------- templates
def pick(rng, lo, hi):
    return int(rng.integers(lo, hi + 1))


def sample_template(name, rng):
    """Return the list of line strings for one page. The unknown is always x."""
    if name == "ax+b=c":
        a, x, b = pick(rng, 2, 9), pick(rng, 1, 12), pick(rng, 1, 30)
        return ["%dx+%d=%d" % (a, b, a * x + b)]
    if name == "ax-b=c":
        a, x, b = pick(rng, 2, 9), pick(rng, 2, 12), pick(rng, 1, 15)
        return ["%dx-%d=%d" % (a, x, a * x - b)]
    if name == "x+b=c":
        x, b = pick(rng, 1, 20), pick(rng, 1, 30)
        return ["x+%d=%d" % (b, x + b)]
    if name == "ax+b=cx+d":
        a, c, x, d = pick(rng, 5, 9), pick(rng, 1, 4), pick(rng, 1, 10), pick(rng, 1, 20)
        return ["%dx+%d=%dx+%d" % (a, (a - c) * x + d, c, d)]
    if name == "c-ax=b":
        a, x, b = pick(rng, 2, 9), pick(rng, 1, 9), pick(rng, 1, 20)
        return ["%d-%dx=%d" % (a * x + b, a, b)]
    if name == "a(x+b)=c":
        a, x, b = pick(rng, 2, 9), pick(rng, 1, 9), pick(rng, 1, 12)
        return ["%d(x+%d)=%d" % (a, b, a * (x + b))]
    if name == "a(x-b)=c":
        a, x, b = pick(rng, 2, 9), pick(rng, 3, 15), pick(rng, 1, 9)
        return ["%d(x-%d)=%d" % (a, b, a * (x - b))]
    if name == "(x+b)/a=c":
        a, c = pick(rng, 2, 9), pick(rng, 2, 9)
        x = pick(rng, 1, a * c - 1)
        return ["(x+%d)/%d=%d" % (a * c - x, a, c)]
    if name == "x/a+b=c":
        a, k, b = pick(rng, 2, 9), pick(rng, 2, 9), pick(rng, 1, 20)
        return ["x/%d+%d=%d" % (a, b, k + b)]
    if name == "a*x+b=c":
        a, x, b = pick(rng, 2, 9), pick(rng, 1, 12), pick(rng, 1, 30)
        return ["%d*x+%d=%d" % (a, b, a * x + b)]
    if name == "-x+b=c":
        x, c = pick(rng, 1, 12), pick(rng, 0, 15)
        return ["-x+%d=%d" % (x + c, c)]
    if name == "fraction":
        a, p, b = pick(rng, 2, 4), pick(rng, 1, 3), pick(rng, 1, 10)
        return ["%dx+%d=%d" % (a, b, p + b)]
    if name == "c/x=d":
        k, d = pick(rng, 2, 12), pick(rng, 2, 9)
        return ["%d/x=%d" % (k * d, d)]
    if name == "two_digit":
        a, x, b = pick(rng, 10, 25), pick(rng, 2, 9), pick(rng, 1, 20)
        return ["%dx+%d=%d" % (a, b, a * x + b)]
    if name == "arith":
        a, b = pick(rng, 10, 99), pick(rng, 10, 99)
        return ["%d+%d=%d" % (a, b, a + b)]
    if name == "f(x)=ax+b / f(n)=?":
        a, n, b = pick(rng, 2, 9), pick(rng, 1, 9), pick(rng, 1, 15)
        return ["f(x)=%dx+%d" % (a, b), "f(%d)=?" % n]
    if name == "y=ax-b / x=n":
        a, n, b = pick(rng, 2, 9), pick(rng, 3, 12), pick(rng, 1, 15)
        return ["y=%dx-%d" % (a, b), "x=%d" % n]
    if name == "y=x/a+b / x=n":
        a, k, b = pick(rng, 2, 9), pick(rng, 2, 9), pick(rng, 1, 15)
        return ["y=x/%d+%d" % (a, b), "x=%d" % (a * k)]
    raise KeyError(name)


SINGLE = [
    "ax+b=c", "ax-b=c", "x+b=c", "ax+b=cx+d", "c-ax=b", "a(x+b)=c", "a(x-b)=c",
    "(x+b)/a=c", "x/a+b=c", "a*x+b=c", "-x+b=c", "fraction", "c/x=d", "two_digit", "arith",
]
PAIRS = ["f(x)=ax+b / f(n)=?", "y=ax-b / x=n", "y=x/a+b / x=n"]


def build(text_lines, rng, glyphs, photo):
    """Return (page 1280x720 gray, [clean line crop gray])."""
    sizes = [pick(rng, 52, 92) for _ in text_lines]
    inks = []
    for text, size in zip(text_lines, sizes):
        ink = line_ink(text, rng, glyphs, size)
        if ink.shape[1] > 900:
            # A long line at a large size would run off the page: write it smaller.
            f = 900.0 / ink.shape[1]
            ink = cv2.resize(ink, (900, max(2, round(ink.shape[0] * f))), interpolation=cv2.INTER_AREA)
        inks.append(ink)
    w, h = 1280, 720
    page = np.zeros((h, w), np.uint8)
    ys = [230, 450] if len(inks) == 2 else [pick(rng, 250, 470)]
    for ink, cy in zip(inks, ys):
        ih, iw = ink.shape
        left, top = pick(rng, 100, w - 100 - iw), int(cy - ih / 2)
        page[top : top + ih, left : left + iw] = ink
    mat = cv2.getRotationMatrix2D((w / 2, h / 2), float(rng.uniform(-8, 8) if photo else rng.uniform(-3, 3)), 1.0)
    mat[0, 1] += float(rng.uniform(-0.04, 0.04))
    warped = cv2.warpAffine(page, mat, (w, h), flags=cv2.INTER_LINEAR)
    shade = np.linspace(228, 189, w, dtype=np.float32) * float(rng.uniform(0.85, 1.0))
    img = np.clip(shade[None, :] - warped * 0.65 + rng.normal(0, 2.2 if photo else 1.0, warped.shape), 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (5, 5), float(rng.uniform(0.6, 1.3) if photo else 0.88))
    if photo:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, pick(rng, 68, 92)])[1], 0)
    crops = []
    for ink in inks:
        g = cv2.copyMakeBorder(np.uint8(220 - ink * 0.71), 18, 18, 18, 18, cv2.BORDER_CONSTANT, value=220)
        crops.append(cv2.GaussianBlur(g, (5, 5), 0.85))
    return img, crops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emnist", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=240, help="single-line pages")
    ap.add_argument("--pairs", type=int, default=0, help="extra two-line function pages")
    ap.add_argument("--seed", type=int, default=4711)
    args = ap.parse_args()

    glyphs = Glyphs(load_letters(args.emnist), [d for d in _digits()])
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    samples = []
    for i in range(args.count + args.pairs):
        pair = i >= args.count
        name = (PAIRS if pair else SINGLE)[i % len(PAIRS if pair else SINGLE)]
        text_lines = sample_template(name, rng)
        photo = i % 2 == 1
        img, crops = build(text_lines, rng, glyphs, photo)
        sid = "s%04d" % i
        cv2.imwrite(str(out / (sid + ".png")), img)
        crop_files = []
        for j, c in enumerate(crops):
            cf = "crops/%s_%d.png" % (sid, j)
            cv2.imwrite(str(out / cf), c)
            crop_files.append(cf)
        truth = solve_lines(text_lines)
        samples.append(
            dict(
                id=sid,
                file=sid + ".png",
                crops=crop_files,
                lines=text_lines,
                template=name,
                photo=photo,
                kind=truth["kind"],
                answer=truth["answer"],
            )
        )
    meta = dict(
        provenance=PROVENANCE,
        seed=args.seed,
        count=args.count,
        pairs=args.pairs,
        image_size=[1280, 720],
        parens_style="arc",
        emnist_sha256=hashlib.sha256(
            (Path(args.emnist) / "emnist-letters-test-images-idx3-ubyte.gz").read_bytes()
        ).hexdigest(),
        samples=samples,
    )
    (out / "manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf8")
    print("wrote %d samples to %s" % (len(samples), out))


def _digits():
    x, y = mnist(test=True)
    return [x[y == i] for i in range(10)]


if __name__ == "__main__":
    main()
