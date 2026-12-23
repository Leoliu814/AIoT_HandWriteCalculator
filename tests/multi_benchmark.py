"""Independent generated multiple-problem scenes. Counts measure exact reading including order."""

import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from problem_samples import simulated
from plain_samples import digits
from papermind.free import FreeReader
from papermind.arithmetic import solve


def scenes(count, seed):
    data = digits()
    for i in range(count):
        rng = np.random.default_rng(seed + i * 10007)
        kind = ["rows", "adjacent", "grid", "dense", "different"][i % 5]
        use_mnist = i % 2 == 1
        if kind == "rows":
            positions = [(615, 153), (645, 352), (582, 542)]
        elif kind == "adjacent":
            positions = [(385, 350), (896, 354)]
        elif kind == "grid":
            positions = [(367, 218), (919, 216), (367, 505), (919, 503)]
        elif kind == "dense":
            positions = [
                (367, y) if j == 0 else (919, y) for y in (176, 355, 536) for j in range(2)
            ]
        else:
            positions = [(513, 205), (766, 480)]
        angle = int(rng.integers(-14, 15))
        entries = []
        for k, (cx, cy) in enumerate(positions):
            a, b = int(rng.integers(1, 100)), int(rng.integers(1, 10))
            op = str(rng.choice(list("+-*/")))
            if op == "/":
                a = int(rng.integers(1, 10)) * b
            text = f"{a}{op}{b}"
            if (i + k) % 7 == 0:
                text += "="
            elif (i + k) % 5 == 1:
                text += "=" + str(int(solve(text)) + int(i % 3 == 0))
            if kind in ("rows", "different"):
                size = int(rng.uniform(51, 83))
            else:
                size = int(rng.uniform(42, 64))
            if len(text) > 5:
                size = min(size, 51)
            entries.append(
                (text, int(cx + rng.integers(-26, 26)), int(cy + rng.integers(-13, 13)), size)
            )
        frame = simulated(entries, angle, seed + i, digits=data if use_mnist else None)
        frame = cv2.imdecode(cv2.imencode(".jpg", frame, [1, int(rng.integers(72, 96))])[1], 0)
        yield i, kind, use_mnist, angle, [e[0] for e in entries], frame


def run(count, seed, output):
    cv2.setNumThreads(1)
    reader = FreeReader()
    records = []
    counts = {}
    for i, kind, mnist, angle, want, frame in scenes(count, seed):
        result = reader.detect(frame)
        observed = result.get("lines", [result] if result.get("found") else [])
        got = [e.get("text", "") for e in observed]
        records.append((i, kind, mnist, angle, want, got))
        for label in (kind, "MNIST" if mnist else "paths", "all"):
            score = counts.setdefault(
                label,
                dict(
                    pages=0, count_match=0, all_exact=0, all_results=0, problems=0, exact_in_order=0
                ),
            )
            score["pages"] += 1
            score["problems"] += len(want)
            score["exact_in_order"] += sum(a == b for a, b in zip(want, got))
            score["count_match"] += int(len(got) == len(want))
            score["all_exact"] += int(want == got)
            score["all_results"] += int(want == got and all(e.get("outcome") for e in observed))
    print(json.dumps(counts, ensure_ascii=False))
    report = dict(seed=seed, count=count, metrics=counts)
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf8")
    (ROOT / "local").mkdir(exist_ok=True)
    (ROOT / "local" / "multi-cases.json").write_text(json.dumps(records), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=310738)
    p.add_argument("--count", type=int, default=300)
    p.add_argument("--output", type=Path, default=ROOT / "local" / "multi-benchmark.json")
    a = p.parse_args()
    run(a.count, a.seed, a.output)
