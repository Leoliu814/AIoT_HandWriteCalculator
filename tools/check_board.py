"""A real acceptance test. Only reports metrics. No captured pixels leave local memory."""

import argparse
from datetime import datetime
from pathlib import Path
from statistics import median
import hashlib
import json
import sys
import time
import base64

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from device import Board
from plain_samples import tilted_line
from problem_samples import DEMO, simulated, long_tail, spaced_pair
from papermind.arithmetic import evaluate


def angles(board):
    """Pass generated JPEGs to the standard camera OCR path. No lens access."""
    rows = []
    for text, narrow in (("97+79", True), ("77+99=177", True), ("79-97", False)):
        expr, _, answer = text.partition("=")
        expect = evaluate(expr, answer, "check" if answer else "calculate")
        for angle in (0, 5, -5, 12, -12, 25, -25, 33, -33):
            photo = tilted_line(text, angle, narrow)
            jpg = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 92])[1]
            reply = board.call("photo", ink=base64.b64encode(jpg).decode("ascii"), mode="auto")
            ok = reply.get("text") == text and reply.get("outcome") == expect
            rows.append(
                dict(
                    text=text,
                    narrow=narrow,
                    angle=angle,
                    detected=reply.get("text"),
                    tilt=reply.get("tilt"),
                    ms=reply["ms"],
                    passed=ok,
                )
            )
    return dict(
        total=len(rows),
        passed=sum(r["passed"] for r in rows),
        median_ms=median(r["ms"] for r in rows),
        rows=rows,
    )


def problem_checks(board):
    """Exercise the photo path on generated pixels, without opening the lens."""
    pages = [
        ("four", DEMO, 0),
        ("tilted", DEMO, -10),
        ("rows", [("12+7", 510, 170, 63), ("97-79", 635, 344, 64), ("12*8=86", 671, 522, 77)], 9),
        ("side", [("99+77", 410, 350, 64), ("42-9", 825, 352, 69)], 5),
        ("identical", [("9+9", 640, 279, 71), ("9+9", 640, 441, 71)], 0),
        (
            "six",
            [
                (s, x, y, 57)
                for s, (x, y) in zip(
                    ["1+1", "2+2", "3+3", "4*4", "5+5", "6+6"],
                    [(340, 170), (923, 170), (345, 357), (925, 357), (343, 540), (927, 540)],
                )
            ],
            -5,
        ),
    ]
    rows = []

    def check(name, photo, expected, angle):
        encoded = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 92])[1]
        reply = board.call("photo", ink=base64.b64encode(encoded).decode("ascii"), mode="auto")
        got = reply.get("lines", [reply])
        texts = [d.get("text", "") for d in got]
        passed = texts == expected
        for d, text in zip(got, expected):
            expr, _, answer = text.partition("=")
            passed = passed and d.get("outcome") == evaluate(
                expr, answer, "check" if answer else "calculate"
            )
        rows.append(
            dict(
                scene=name,
                angle=angle,
                expected=expected,
                read=texts,
                provisional=sum(bool(d.get("provisional")) for d in got),
                ms=reply["ms"],
                passed=passed,
            )
        )

    for name, items, deg in pages:
        check(name, simulated(items, deg), [p[0] for p in items], deg)
    for kind, spacing, seed in [
        ("aligned", 1.0, 0),
        ("uneven", 1.0, 1),
        ("long_tail", 1.45, 3),
        ("aligned", 0.32, 0),
    ]:
        expected, frame, deg = spaced_pair(kind, spacing, seed)
        check("compact_" + kind if spacing > 0.5 else "single_control", frame, expected, deg)
    for text in ("23*19", "9*12", "99-77=22", "123-9"):
        for deg in (0, 12, -12):
            check("long_tail", long_tail(text, deg), [text], deg)
    return dict(total=len(rows), passed=sum(r["passed"] for r in rows), rows=rows)


def main():
    args = argparse.ArgumentParser()
    args.add_argument(
        "--camera",
        action="store_true",
        help="Read live frames without displaying or saving images",
    )
    args.add_argument("--report", action="store_true", help="Write docs/board.json")
    args.add_argument(
        "--angles", action="store_true", help="Run rotated synthetic JPEGs on the UnitV2"
    )
    args.add_argument(
        "--problems",
        action="store_true",
        help="Test long nines and multi-problem photo recognition without accessing the camera",
    )
    cfg = args.parse_args()
    b = Board()
    data = {
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "review_sha256": hashlib.sha256((ROOT / "models/review.npz").read_bytes()).hexdigest(),
        "glyph_sha256": hashlib.sha256((ROOT / "models/glyphs.npz").read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256((ROOT / "models/line.npz").read_bytes()).hexdigest(),
    }
    try:
        data["selftest"] = b.selftest()
        if not data["selftest"]["passed"]:
            raise RuntimeError("Embedded recognition self-test failed")
        raw = json.loads((ROOT / "assets/strokes.json").read_text())
        buf = np.full((224, 896), 255, np.uint8)
        for i, ch in enumerate("12-7"):
            for stroke in raw[ch]:
                cv2.polylines(buf, [np.int32(stroke) + [i * 112, 0]], False, 0, 7, cv2.LINE_AA)
        before = b.pad(buf, "calculate")
        cv2.line(buf, (279, 25), (279, 85), 0, 7)
        after = b.pad(buf, "calculate")
        assert before["outcome"]["result"] == "5" and after["outcome"]["result"] == "19"
        data["pad"] = [{k: d[k] for k in ("device", "outcome", "ms")} for d in [before, after]]
        if cfg.angles:
            data["angles"] = angles(b)
            if data["angles"]["passed"] != data["angles"]["total"]:
                raise RuntimeError(
                    "Rotated samples failed: "
                    + str([r for r in data["angles"]["rows"] if not r["passed"]])
                )
        if cfg.problems:
            data["problems"] = problem_checks(b)
            if data["problems"]["passed"] != data["problems"]["total"]:
                raise RuntimeError(
                    "Problem samples failed: "
                    + str([r for r in data["problems"]["rows"] if not r["passed"]])
                )
        if cfg.camera:
            info = b.start(True)
            sizes = []
            times = []
            processing = []
            located = 0
            calculated = 0
            stable_outputs = 0
            previous = None
            for _ in range(20):
                now = time.monotonic()
                d = b.call("frame", mode="auto")
                times.append(round((time.monotonic() - now) * 1000))
                processing.append(d["ms"])
                raw = base64.b64decode(d["image"])
                preview = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), 0)
                if preview is None or preview.shape != (432, 768):
                    raise RuntimeError("Malformed preview")
                sizes.append(d["size"])
                located += int(d["found"])
                calculated += int(bool(d.get("outcome")))
                current = d.get("text") if d.get("outcome") else None
                stable_outputs += int(current is not None and current == previous)
                previous = current
            data["capture"] = {
                "frames": len(sizes),
                "resolution": sizes[0],
                "preview_px": [768, 432],
                "first_response_ms": times[0],
                "subsequent_median_ms": median(times[1:]),
                "processing_median_ms": median(processing),
                "candidate_frames": located,
                "frames_with_result": calculated,
                "adjacent_result_matches": stable_outputs,
                "saved_images": 0,
                "uid": info["uid"],
            }
    finally:
        b.close()
    if cfg.report:
        (ROOT / "docs" / "board.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8"
        )
    print(json.dumps(data, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
