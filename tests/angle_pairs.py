"""Paired rotation tests on the same handwriting. No real camera data is used."""

import sys
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import plain_samples as paper
from papermind.free import FreeReader
from papermind.arithmetic import solve


def handwriting(rng, d):
    """Additional pen-style 7s and 9s on a blank canvas."""
    m = np.zeros((112, 112), np.uint8)
    t = int(rng.integers(3, 10))
    angle = rng.uniform(-0.2, 0.22)

    def line(pts):
        points = np.float32(pts)
        points[:, 0] += angle * (points[:, 1] - 54)
        points += rng.normal(0, 1.6, points.shape)
        cv2.polylines(m, [np.int32(points)], False, 255, t, cv2.LINE_AA)

    if d == 7:
        x = rng.uniform(66, 85)
        pts = [
            (24, 21),
            (45, 18),
            (x, 18),
            (x - 9, 36),
            (x - 22, 67),
            (x - 29 + rng.uniform(-9, 7), 95),
        ]
        if rng.random() < 0.34:
            pts.insert(0, (22, rng.uniform(26, 37)))
        line(pts)
        if rng.random() < 0.28:
            line([(x - 33, 58), (x - 4, 55)])
    else:
        wi = rng.uniform(16, 27)
        he = rng.uniform(15, 25)
        phase = rng.uniform(-0.28, 0.10)
        gap = rng.uniform(-0.45, 0.30)
        path = np.linspace(phase, np.pi * 2 + phase - gap, 29)
        x, y = 53, 18 + he
        pts = np.stack([x + wi * np.cos(path), y - he * np.sin(path)], 1)
        line(pts)
        tail = rng.uniform(15.0, 48.0)
        line(
            [
                (x + wi, y - 8),
                (x + wi - 1, y + 4),
                (x + wi - 4, 61),
                (x + wi - tail * 0.36, 80),
                (x + wi - tail, 94),
            ]
        )
    return m


def collections(dev):
    # Different MNIST test digits are used for development and the final comparison.
    digits = paper.digits()
    digits = [a[: len(a) // 3] if dev else a[len(a) // 3 :] for a in digits]
    return digits


def samples(n, seed, dev=False, angles=(0, 5, -5, 10, -10, 18, -18, 25, -25, 33, -33)):
    digits = collections(dev)
    nrng = np.random.default_rng(seed)
    noise = nrng.normal(0, 2.6, (760, 1320)).astype(np.int16)
    for i in range(n):
        rng = np.random.default_rng(seed + i * 2701)
        a, b = map(int, rng.integers(1, 100, 2))
        op = str(rng.choice(list("+-*/")))
        group = ["mixed", "focus", "pen"][i % 3]
        if i % 3 != 0:
            a = int(
                rng.choice(
                    [7, 9, 79, 97, 77, 99, int(rng.integers(1, 9)) * 10 + int(rng.choice([7, 9]))]
                )
            )
            b = int(rng.choice([9, 7, 97, 79, int(rng.integers(1, 100))]))
        text = str(a) + op + str(b)
        if i % 5 == 0:
            text += "="
        elif i % 5 == 1 and solve(text).denominator == 1:
            text += "=" + str(int(solve(text)) + int(i % 2))
        elif i % 5 == 2:
            text += str(rng.choice(["+", "-", "*"])) + str(rng.choice([7, 9]))
        source = digits
        if group == "pen":
            source = list(digits)
            source[7] = [handwriting(rng, 7) for _ in range(5)]
            source[9] = [handwriting(rng, 9) for _ in range(5)]
        W, H = (1280, 720) if i % 4 == 0 else (768, 432)
        height = int(rng.uniform(0.043, 0.142) * H)
        gap = float(rng.uniform(0.115, 0.40))
        line = paper.line(text, rng, source, size=height, gap=gap, slash=False)
        if line.shape[1] > 0.72 * W:
            line = cv2.resize(
                line,
                (round(0.72 * W), round(0.72 * W * line.shape[0] / line.shape[1])),
                interpolation=cv2.INTER_AREA,
            )
        x0, y0, w, h = cv2.boundingRect(line)
        mid = (x0 + w / 2, y0 + h / 2)
        cx, cy = W * rng.uniform(0.426, 0.574), H * rng.uniform(0.454, 0.546)
        shade = np.linspace(*rng.uniform(0.60, 1, 2), num=W).astype(np.float32)
        if i % 6 == 1:
            shade *= np.clip(0.65 + np.abs(np.arange(W) / W - 0.33) * 2, 0.65, 1.0)
        shade = (shade * 240).astype(np.int16)
        off = int(rng.integers(36))
        back = np.clip(shade[None, :] + noise[off : off + H, off : off + W], 0, 255).astype(
            np.uint8
        )
        contrast = float(rng.uniform(0.42, 0.81))
        sigma = float(rng.uniform(0.46, 1.27))
        quality = int(rng.integers(65, 94))
        line = cv2.GaussianBlur(line, (5, 5), sigma)
        line = (line * contrast).astype(np.uint8)
        for ang in angles:
            mat = cv2.getRotationMatrix2D(mid, ang, 1.0)
            mat[:, 2] += np.float64([cx - mid[0], cy - mid[1]])
            corners = (
                np.float64([[x0, y0, 1], [x0 + w, y0, 1], [x0 + w, y0 + h, 1], [x0, y0 + h, 1]])
                @ mat.T
            )
            if np.any(corners.min(0) < 2) or np.any(corners.max(0) > [W - 2, H - 2]):
                continue
            ink = cv2.warpAffine(line, mat, (W, H), flags=cv2.INTER_LINEAR)
            gray = cv2.subtract(back, ink)
            gray = cv2.imdecode(cv2.imencode(".jpg", gray, [1, quality])[1], 0)
            yield i, group, text, ang, gray


def summary(rows):
    stats = {}
    for k, rows1 in rows.items():
        n = len(rows1)
        stats[k] = dict(
            total=n,
            exact=sum(o[0] == o[1] for o in rows1),
            correct_auto=sum(o[0] == o[1] and o[2] for o in rows1),
            wrong_auto=sum(o[0] != o[1] and o[2] for o in rows1),
            swaps=sum(
                sum((a, b) in [("7", "9"), ("9", "7")] for a, b in zip(o[0], o[1]))
                for o in rows1
                if len(o[0]) == len(o[1])
            ),
            same_length=sum(len(o[0]) == len(o[1]) for o in rows1),
            count79=sum(o[0].count("7") + o[0].count("9") for o in rows1),
        )
    return stats


def read(reader, frame):
    data = reader.detect(frame)
    return (
        data.get("text", ""),
        bool(data.get("outcome")) and not data.get("provisional", False),
        data.get("tilt"),
    )


def run(n, seed, dev, angles, output):
    reader = FreeReader()
    cv2.setNumThreads(1)
    stats = {}
    entries = []
    t = time.monotonic()
    for i, g, s, ang, frame in samples(n, seed, dev, angles):
        txt, auto, tilt = read(reader, frame)
        entries.append((i, g, s, ang, txt, auto, tilt))
        for key in [str(abs(ang)), g + ("/front" if ang == 0 else "/rotated")]:
            stats.setdefault(key, []).append((s, txt, auto))
    report = dict(n=n, seed=seed, dev=dev, angles=angles, metrics=summary(stats), cases=entries)
    print("seconds", round(time.monotonic() - t, 1), "cases", len(entries))
    for key in sorted(report["metrics"]):
        print(key, report["metrics"][key])
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(report, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=360)
    p.add_argument("--seed", type=int, default=940611)
    p.add_argument("--dev", action="store_true")
    p.add_argument(
        "--angles", type=int, nargs="+", default=[0, 5, -5, 10, -10, 18, -18, 25, -25, 33, -33]
    )
    p.add_argument("--output", type=Path, default=ROOT / "local" / "angle-cases.json")
    args = p.parse_args()
    run(args.count, args.seed, args.dev, args.angles, args.output)
