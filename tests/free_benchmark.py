"""Repeatable unmarked line tests using unseen MNIST digit images."""

import sys, json
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import plain_samples as ps
from papermind.free import FreeReader
from papermind.arithmetic import solve, evaluate


def run(n=1000, seed=51723):
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    reader = FreeReader()
    digits = ps.digits(True)

    def counts():
        return dict(
            total=0,
            located=0,
            exact_read=0,
            accepted=0,
            tentative=0,
            correct_tentative=0,
            correct_result=0,
            wrong_result=0,
            review_or_no_output=0,
        )

    stats = dict(seed=seed, **counts(), without_page_edges=counts(), with_page_edges=counts())
    failures = []
    local = ROOT / "local"
    local.mkdir(exist_ok=True)
    for idx in range(n):
        a, b, c = rng.integers(1, 100), rng.integers(1, 100), rng.integers(1, 10)
        op = rng.choice(list("+-*/"))
        text = str(a) + op + str(b)
        if idx % 4 == 0:
            text += rng.choice(list("+-*/")) + str(c)
        if idx % 4 == 1:
            text += "="
        if idx % 4 == 2 and solve(text).denominator == 1:
            text += "=" + str(int(solve(text)) + int(idx % 8 == 2))
        args = dict(
            seed=idx + seed,
            size=int(rng.integers(32, 89)),
            angle=int(rng.integers(-15, 16)),
            gap=round(float(rng.uniform(0.1, 0.46)), 3),
            slash=idx % 3 == 0,
            border=idx % 3 != 0,
            rules=idx % 9 == 0,
        )
        frame = ps.photo(text, dataset=digits, **args)
        obj = reader.detect(frame)
        expr, _, answer = text.partition("=")
        truth = evaluate(expr, answer, "check" if answer else "calculate")
        group = stats["with_page_edges" if args["border"] else "without_page_edges"]
        for dest in (stats, group):
            dest["total"] += 1
            dest["located"] += int(obj["found"])
            dest["exact_read"] += int(obj.get("text") == text)
            if obj.get("provisional"):
                dest["tentative"] += 1
                dest["correct_tentative"] += int(obj["outcome"] == truth)
                dest["review_or_no_output"] += 1
            elif obj.get("outcome"):
                dest["accepted"] += 1
                dest["correct_result" if obj["outcome"] == truth else "wrong_result"] += 1
            else:
                dest["review_or_no_output"] += 1
        if obj.get("text") != text or not obj.get("outcome") or obj.get("provisional"):
            failures.append((idx, text, obj, args))
    print(stats)
    print(
        "wrong outputs",
        [
            (i, t, d["text"])
            for i, t, d, args in failures
            if d.get("outcome") and not d.get("provisional")
        ][:15],
    )
    print(
        "other",
        [
            (i, t, d.get("text"))
            for i, t, d, args in failures
            if not d.get("outcome") or d.get("provisional")
        ][:15],
    )
    (local / "free-failures.json").write_text(
        json.dumps(failures, ensure_ascii=False, indent=1), encoding="utf8"
    )
    (ROOT / "docs" / "free-benchmark.json").write_text(json.dumps(stats, indent=2), encoding="utf8")


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
