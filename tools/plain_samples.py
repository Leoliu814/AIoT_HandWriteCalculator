"""Generate plain-paper input fixtures with no predefined locations or markers."""

import sys, json
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from papermind.free import FreeReader, find_strip
from train.digits import mnist

SHAPES = json.loads((ROOT / "assets" / "strokes.json").read_text())
SHAPES["="] = [[[20, 41], [52, 40], [89, 38]], [[20, 68], [56, 67], [86, 66]]]
SHAPES["SLASH"] = [[[86, 22], [51, 55], [23, 90]]]
EXAMPLES = {"change": "12-7", "order": "128+36*2", "mistake": "12*8=86", "right": "36/4=9"}


def draw(ch, pen=7):
    img = np.zeros((112, 112), np.uint8)
    for pts in SHAPES[ch]:
        cv2.polylines(
            img, [np.int32(pts)], False, 255, pen + (3 if len(pts) == 2 else 0), cv2.LINE_AA
        )
    return img


def digits(test=True):
    x, y = mnist(test)
    return [x[y == i] for i in range(10)]


def line(text, random, dataset=None, size=62, gap=0.22, slash=False):
    pieces = []
    span = size
    pen = int(random.integers(5, 10))
    for c in text:
        if c.isdigit() and dataset is not None:
            im = dataset[int(c)][int(random.integers(len(dataset[int(c)])))]
        else:
            im = draw("SLASH" if c == "/" and slash else c, pen)
        x, y, w, h = cv2.boundingRect(np.uint8(im > 72))
        scale = (size * random.uniform(0.9, 1.05) / max(h, w)) * (0.78 if c in "+*-/" else 1)
        tw, th = max(2, round(w * scale * random.uniform(0.85, 1.12))), max(2, round(h * scale))
        u = cv2.resize(im[y : y + h, x : x + w], (tw, th), interpolation=cv2.INTER_CUBIC)
        off = round(random.normal(0, 0.047) * size)
        pieces.append((u, span, size + off - th // 2))
        span += tw + max(-2, round(size * random.uniform(gap * 0.4, gap * 1.35)))
    bg = np.zeros((2 * size, span + size), np.uint8)
    for im, x, y in pieces:
        sub = bg[y : y + im.shape[0], x : x + im.shape[1]]
        np.maximum(im, sub, out=sub)
    return bg


def photo(
    text,
    seed=0,
    dataset=None,
    angle=6,
    border=True,
    size=64,
    gap=0.21,
    slash=False,
    rules=False,
    resolution=(960, 540),
):
    rng = np.random.default_rng(seed)
    w, h = resolution
    ink = line(text, rng, dataset, size=size, gap=gap, slash=slash)
    if ink.shape[1] > 0.82 * w:
        ink = cv2.resize(
            ink,
            (round(w * 0.82), round(ink.shape[0] * w * 0.82 / ink.shape[1])),
            interpolation=cv2.INTER_AREA,
        )
    page = np.full((h, w), 244, np.uint8)
    if rules:
        for y in range(8, h, 51):
            cv2.line(page, (0, y), (w - 1, y), 208, 1)
    x = round((w - ink.shape[1]) * rng.uniform(0.18, 0.82))
    y = round((h - ink.shape[0]) * rng.uniform(0.26, 0.74))
    sub = page[y : y + ink.shape[0], x : x + ink.shape[1]]
    sub[:] = cv2.subtract(sub, (ink * rng.uniform(0.60, 0.9)).astype(np.uint8))
    if border:
        page[:25, :] = 68
        page[-35:, :] = 105
        page[:, :42] = 76
        page[:, -53:] = 85
    mat = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 0.88 if border else 1.0)
    mat[0, 1] += rng.uniform(-0.055, 0.055)
    img = cv2.warpAffine(page, mat, (w, h), borderValue=90 if border else 244)
    img = cv2.GaussianBlur(img, (5, 5), rng.uniform(0.3, 1.22))
    light = np.linspace(*rng.uniform(0.58, 1, 2), num=w, dtype=np.float32)
    if seed % 3 == 1:
        light *= np.clip(0.64 + np.abs(np.arange(w) - w * 0.38) * 0.0028, 0.65, 1.0)
    img = np.clip(img * light + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", img, [1, 87])[1], 0)


def tilted_line(text, angle, narrow=False):
    """Make a centred, unmarked line for camera-path tests without accessing a camera."""
    rng = np.random.default_rng(2170)
    digits = None
    if narrow:
        digits = [[draw(str(i))] for i in range(10)]
        # Thin, tall seven and a nine with an open right side.
        for d, pts in [
            (7, [(32, 19), (46, 17), (71, 15), (62, 40), (55, 66), (52, 95)]),
            (
                9,
                [
                    (65, 20),
                    (55, 16),
                    (44, 20),
                    (38, 29),
                    (36, 39),
                    (40, 49),
                    (47, 52),
                    (57, 48),
                    (65, 39),
                    (65, 60),
                    (62, 79),
                    (58, 94),
                ],
            ),
        ]:
            glyph = np.zeros((112, 112), np.uint8)
            cv2.polylines(glyph, [np.int32(pts)], False, 255, 5, cv2.LINE_AA)
            digits[d] = [glyph]
    src = line(text, rng, dataset=digits, size=68, gap=0.28)
    h, w = src.shape
    mat = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    mat[:, 2] += (480 - w / 2, 270 - h / 2)
    ink = cv2.warpAffine(src, mat, (960, 540))
    return cv2.GaussianBlur(np.uint8(220 - ink * 0.71), (5, 5), 0.85)


def main():
    reader = FreeReader()
    for i, (name, text) in enumerate(EXAMPLES.items()):
        im = photo(
            text, i + 1, angle=[-5, 7, 0, 3][i], border=i % 2 == 0, resolution=(1280, 720), size=94
        )
        out = ROOT / "assets" / ("plain-" + name + ".jpg")
        cv2.imencode(".jpg", im, [1, 91])[1].tofile(str(out))
        saved = cv2.imdecode(np.fromfile(str(out), np.uint8), 0)
        print(name, text, reader.detect(saved))


if __name__ == "__main__":
    main()
