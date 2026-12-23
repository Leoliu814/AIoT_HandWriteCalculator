"""Generated multi-problem pages and uneven digit heights for offline and board QA."""

from pathlib import Path
import numpy as np
import cv2
from plain_samples import line, draw

ROOT = Path(__file__).resolve().parents[1]
DEMO = [
    ("23*19", 340, 206, 76),
    ("72/8=9", 895, 206, 62),
    ("49-35", 340, 485, 70),
    ("7+9=17", 895, 485, 69),
]


def simulated(entries, angle=0, seed=117, digital=False, digits=None, size=(1280, 720)):
    w, h = size
    rng = np.random.default_rng(seed)
    page = np.zeros((h, w), np.uint8)
    for text, cx, cy, height in entries:
        ink = line(text, rng, dataset=digits, size=height, gap=0.27)
        x, y, r, b = cv2.boundingRect(ink)
        ink = ink[y : y + b, x : x + r]
        left, top = int(cx - r / 2), int(cy - b / 2)
        if left < 0 or top < 0 or left + r > w or top + b > h:
            raise ValueError("Problem clipped in test input")
        target = page[top : top + b, left : left + r]
        np.maximum(target, ink, out=target)
    mat = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    ink = cv2.warpAffine(page, mat, (w, h))
    if digital:
        return 255 - ink
    shade = np.linspace(228, 189, w, dtype=np.float32)
    img = np.clip(shade[None, :] - ink * 0.65 + rng.normal(0, 1.1, ink.shape), 0, 255).astype(
        np.uint8
    )
    return cv2.GaussianBlur(img, (5, 5), 0.88)


def long_tail(text, angle=0, seed=7):
    """Generic open upper bowl with a long descender among shorter symbols."""
    rng = np.random.default_rng(seed)
    pieces = []
    for c in text:
        if c == "9":
            a = np.zeros((200, 88), np.uint8)
            cv2.polylines(
                a,
                [
                    np.int32(
                        [
                            (67, 42),
                            (63, 25),
                            (55, 16),
                            (46, 16),
                            (34, 22),
                            (23, 34),
                            (18, 48),
                            (20, 57),
                            (31, 61),
                            (50, 58),
                            (63, 59),
                            (69, 65),
                            (68, 98),
                            (58, 138),
                            (41, 187),
                        ]
                    )
                ],
                False,
                255,
                6,
                cv2.LINE_AA,
            )
            sizes = (41, 168)
        else:
            a = draw(c, 6)
            sizes = {"1": (22, 76), "*": (45, 74), "+": (60, 60), "-": (53, 9), "=": (53, 26)}.get(
                c, (51, 81)
            )
        x, y, w, h = cv2.boundingRect(a)
        scale = rng.uniform(0.92, 1.07)
        pieces.append(
            cv2.resize(a[y : y + h, x : x + w], (round(sizes[0] * scale), round(sizes[1] * scale)))
        )
    page = np.zeros((720, 1280), np.uint8)
    gaps = rng.integers(26, 59, len(pieces) - 1)
    left = int((1280 - sum(p.shape[1] for p in pieces) - sum(gaps)) / 2)
    for i, p in enumerate(pieces):
        y = 360 - p.shape[0] // 2 + int(rng.integers(-5, 5))
        page[y : y + len(p), left : left + p.shape[1]] = p
        if i < len(gaps):
            left += p.shape[1] + gaps[i]
    mat = cv2.getRotationMatrix2D((640, 360), angle, 1.0)
    ink = cv2.warpAffine(page, mat, (1280, 720))
    return cv2.GaussianBlur(np.uint8(208 - ink * 0.43), (5, 5), 1.28)


def spaced_pair(scenario, gap, seed):
    rng = np.random.default_rng(seed + 603)
    h = 64
    txt = (
        ["23*19", "7+9"]
        if scenario == "long_tail"
        else [["9+7", "12-3"], ["7+9=16", "8*2"], ["23*19", "9/3"]][seed % 3]
    )

    if gap < 0.5 and scenario != "stacked" and "=" in txt[0]:
        txt = ["7+9", "16*2"]

    def one(t):
        a = line(t, rng, size=h, gap=0.27)
        x, y, w, d = cv2.boundingRect(a)
        return a[y : y + d, x : x + w]

    a, b = [one(t) for t in txt]
    if scenario == "long_tail":
        s = cv2.resize(208 - long_tail(txt[0], 0, seed), None, fx=0.8, fy=0.8)
        x, y, w, d = cv2.boundingRect(s)
        a = s[y : y + d, x : x + w] * 2
    page = np.zeros((720, 1280), np.uint8)

    def paste(im, cx, cy):
        hh, ww = im.shape
        l = int(cx) - ww // 2
        u = int(cy) - hh // 2
        page[u : u + hh, l : l + ww] = im

    if scenario == "stacked":
        paste(a, 640, 360 - (gap + 1) * h / 2)
        paste(b, 640, 360 + (gap + 1) * h / 2)
    else:
        paste(a, 640 - (a.shape[1] + gap * h) / 2, 340)
        paste(b, 640 + (b.shape[1] + gap * h) / 2, 340 + (0.48 * h if scenario == "uneven" else 0))
    ang = [0, 6, -6, 12, -12][seed % 5]
    img = cv2.warpAffine(page, cv2.getRotationMatrix2D((640, 360), ang, 1), (1280, 720))
    f = cv2.GaussianBlur(np.uint8(206 - img * 0.6), (5, 5), 0.8)
    if gap < 0.5 and scenario != "stacked":
        # The two parts are one continuous expression. Keep valid controls.
        txt = ["".join(txt)]
    return txt, f, ang


if __name__ == "__main__":
    image = simulated(DEMO, angle=0)
    cv2.imencode(".jpg", image, [1, 93])[1].tofile(str(ROOT / "assets" / "plain-multi.jpg"))
