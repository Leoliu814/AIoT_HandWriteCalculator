#!/usr/bin/env python3
"""Record, once, what the showcase page (tools/eq_showcase.py) replays.

    OMP_NUM_THREADS=2 .venv-eq-paddle/bin/python tools/eq_showcase_data.py [--out local/qa/showcase]

Writes, under the output directory:
  cases.json, cases/*.jpg, crops/*.jpg   the user's four problems (local/qa/user_page/cases), each
                                         read by the formula model: where its lines are on the page,
                                         a crop and the reading of each line, the answer, the times
  photo_lines.json, photo/*.jpg          the six lines of the user's photo, as crops
  frames.json, frames/*.jpg              frames of the camera simulation made from those problems
                                         (laid on a sheet, dimmed, blurred, noised, JPEG), each read
  locate.json, locate/*.jpg              one poor frame: the lines found as is (in pieces) and found
                                         after the page light is divided out (whole)

The user's page is used to test only. The frames come from the camera simulation below: no camera
is involved, and no camera frame is ever saved. Lines are located on camera_view(flatten(page)),
so every box and crop is a fraction of that view (pipeline.EquationReader.detect does the same).
Needs the venv with paddleocr (.venv-eq-paddle); the seeds are fixed, so the pictures and the
readings come out the same again, the times aside.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from papermind.equations.enhance import camera_view, flatten  # noqa: E402
from papermind.equations.locate import locate_lines  # noqa: E402
from papermind.equations.ocr import make_ocr  # noqa: E402
from papermind.equations.pipeline import EquationReader  # noqa: E402

USER = ROOT / "local" / "qa" / "user_page"  # the user's own test page, used to test only
FOLDERS = ("cases", "crops", "photo", "frames", "locate")
JPEG = [cv2.IMWRITE_JPEG_QUALITY, 84]
QUALITY = {
    "good": dict(paper=(205, 230), ramp=(0.0, 0.12), blur=(0.0, 0.6, 0.8, 1.0), noise=(1, 4), jpeg=(80, 92)),
    "poor": dict(paper=(140, 190), ramp=(0.1, 0.35), blur=(0.8, 1.2, 1.6, 2.2), noise=(4, 10), jpeg=(50, 75)),
}
FRAME_SEED, FRAME_COUNT, FRAME_KEEP = 77000, 24, 6  # per problem: frames read, frames kept to show
LOCATE_SEEDS, LOCATE_SEED = range(60000, 60120), range(3100, 3300)  # poor frames looked at


def camera(image, rng, spec, span=0.55):
    """The problem on a 1280x720 sheet as a camera frames it, then dimmed, blurred, noised, compressed."""
    height, width = image.shape[:2]
    sheet_w, sheet_h = 1280, 720
    scale = span * sheet_w / width
    new_w, new_h = max(1, int(width * scale)), max(1, int(height * scale))
    small = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    level = int(np.percentile(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 90))
    sheet = np.full((sheet_h, sheet_w), level, np.uint8)
    x0 = (sheet_w - new_w) // 2 + rng.randint(-80, 80)
    y0 = (sheet_h - new_h) // 2 + rng.randint(-20, 20)
    x0, y0 = max(0, min(x0, sheet_w - new_w)), max(0, min(y0, sheet_h - new_h))
    sheet[y0 : y0 + new_h, x0 : x0 + new_w] = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    tilt = rng.uniform(-0.035, 0.035)
    corners = np.float32([[0, 0], [sheet_w, 0], [sheet_w, sheet_h], [0, sheet_h]])
    moved = corners + np.float32([[rng.uniform(-1, 1) * 12, 0], [rng.uniform(-1, 1) * 12, 0], [0, 0], [0, 0]])
    moved[0, 1] += tilt * sheet_h
    moved[3, 1] -= tilt * sheet_h
    sheet = cv2.warpPerspective(sheet, cv2.getPerspectiveTransform(corners, moved), (sheet_w, sheet_h), borderMode=cv2.BORDER_REPLICATE)
    gray = sheet.astype(np.float32) * (rng.uniform(*spec["paper"]) / float(level))
    gray = gray * np.linspace(1.0, 1.0 - rng.uniform(*spec["ramp"]), sheet_w, dtype=np.float32)[None, :]
    sigma = float(rng.choice(spec["blur"]))
    if sigma:
        gray = cv2.GaussianBlur(gray, (0, 0), sigma)
    gray = gray + np.random.default_rng(rng.randrange(1 << 30)).normal(0.0, rng.uniform(*spec["noise"]), gray.shape)
    ok, encoded = cv2.imencode(".jpg", np.clip(gray, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, rng.randint(*spec["jpeg"])])
    return cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)


def save(path, image, width):
    """Write a picture no wider than `width` pixels; its size as written."""
    scale = min(1.0, width / float(image.shape[1]))
    image = cv2.resize(image, (max(1, int(round(image.shape[1] * scale))), max(1, int(round(image.shape[0] * scale)))), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), image, JPEG)
    return [image.shape[1], image.shape[0]]


def cut(view, box, mx=0.03, my=0.12):
    """(x, y, w, h) of a line box in pixels, and the crop around it (the located box already holds
    about a fifth of the ink height on every side)."""
    height, width = view.shape[:2]
    x, y, w, h = box[0] * width, box[1] * height, box[2] * width, box[3] * height
    left, top = max(0, int(x - max(4, mx * w))), max(0, int(y - max(6, my * h)))
    right, bottom = min(width, int(x + w + max(4, mx * w)) + 1), min(height, int(y + h + max(6, my * h)) + 1)
    return x, y, w, h, view[top:bottom, left:right]


def boxes(lines):
    return [{"box": [round(float(value), 5) for value in line["box"]], "angle": round(float(line.get("angle") or 0), 1)} for line in lines]


def read_problems(reader, manifest, out):
    """The four problems, line by line, and the frames of the camera simulation made from them."""
    cases, films = [], []
    images = {sample["id"]: cv2.imread(str(USER / "cases" / sample["file"]), cv2.IMREAD_COLOR) for sample in manifest["samples"]}
    for sample in manifest["samples"]:
        image = images[sample["id"]]
        result = reader.detect(image)
        view = camera_view(flatten(image))
        height, width = view.shape[:2]
        px = [cut(view, line["box"])[:4] for line in result["lines"]]
        # the page shown: the lines that were read, with a margin
        x0, x1 = min(p[0] for p in px), max(p[0] + p[2] for p in px)
        y0, y1 = min(p[1] for p in px), max(p[1] + p[3] for p in px)
        margin = int(0.45 * (y1 - y0))
        left, top = max(0, int(x0) - int(1.4 * margin)), max(0, int(y0) - margin)
        right, bottom = min(width, int(x1) + int(1.4 * margin)), min(height, int(y1) + margin)
        page_w, page_h = save(out / "cases" / (sample["id"] + ".jpg"), view[top:bottom, left:right], 960)
        span_w, span_h = float(right - left), float(bottom - top)
        lines = []
        for index, (line, (x, y, w, h)) in enumerate(zip(result["lines"], px)):
            detail = line.get("ocr") or {}
            crop_w, crop_h = save(out / "crops" / ("%s_%d.jpg" % (sample["id"], index)), cut(view, [x / width, y / height, w / width, h / height])[4], 640)
            lines.append(
                {
                    "text": line["normalized"],
                    "latex": detail.get("raw") or "",
                    "box": [round((x - left) / span_w, 5), round((y - top) / span_h, 5), round(w / span_w, 5), round(h / span_h, 5)],
                    "crop": "crops/%s_%d.jpg" % (sample["id"], index),
                    "crop_size": [crop_w, crop_h],
                    "angle": round(float(line.get("angle") or 0), 1),
                    "ms": round(float(detail.get("ms") or 0), 1),
                    "score": line.get("score"),
                    "repaired": bool(line.get("repaired")),
                    "note": line.get("repair") or "",
                    "tail": detail.get("tail") or "",
                }
            )
        cases.append(
            {
                "id": sample["id"],
                "note": sample["template"],
                "kind": result["kind"],
                "truth": sample["lines"],
                "read": [line["text"] for line in lines],
                "answer": result["answer"],
                "expected": sample["answer"],
                "solved": result["answer"] == sample["answer"],
                "display": result["display"],
                "steps": result["steps"],
                "issue": result["issue"],
                "ms": result["ms"],
                "timing": result.get("timing"),
                "page": "cases/%s.jpg" % sample["id"],
                "page_size": [page_w, page_h],
                "lines": lines,
            }
        )
        print("%s %s read %s answer %r ms %.0f" % (sample["id"], "ok " if cases[-1]["solved"] else "MISS", cases[-1]["read"], result["answer"], result["ms"]))
        # the frames: every fourth one is kept to be shown, each with its reading
        rng = random.Random(FRAME_SEED + int(sample["id"][1:]))
        rows = []
        for index in range(FRAME_COUNT):
            frame = camera(image, rng, QUALITY["good"])
            item = reader.detect(frame)
            if index % 4 == 0 and len(rows) < FRAME_KEEP:
                size = save(out / "frames" / ("%s_%d.jpg" % (sample["id"], len(rows))), frame, 520)
                rows.append(
                    {
                        "file": "frames/%s_%d.jpg" % (sample["id"], len(rows)),
                        "size": list(size),
                        "read": [line["normalized"] for line in item["lines"]],
                        "answer": item["answer"] if item["found"] else "",
                        "ms": item["ms"],
                    }
                )
        films.append(
            {
                "id": sample["id"],
                "note": sample["template"],
                "expected": sample["answer"],
                "display": cases[-1]["display"],
                "same": sum(1 for row in rows if row["answer"] == rows[0]["answer"]),
                "right": sum(1 for row in rows if row["answer"] == sample["answer"]),
                "frames": rows,
            }
        )
        print("%s frames kept %d, same answer %d, right %d" % (sample["id"], len(rows), films[-1]["same"], films[-1]["right"]))
    return cases, films


def locate_pair(images, manifest, out):
    """The poor frame that breaks into the most pieces as is, once the flattened page finds every
    line whole: the two pictures with their boxes."""
    best = None
    for sample in manifest["samples"]:
        want = len(sample["lines"])
        for seed in LOCATE_SEEDS:
            frame = camera(images[sample["id"]], random.Random(seed), QUALITY["poor"])
            raw, flat = locate_lines(frame), locate_lines(flatten(frame))
            if len(raw) > want and len(flat) == want and (best is None or len(raw) > best[0]):
                best = (len(raw), sample["id"], seed, frame, raw, flat)
    if best is None:
        print("no poor frame where only the flattened page finds every line whole")
        return None
    pieces, cid, seed, frame, raw, flat = best
    save(out / "locate" / "raw.jpg", frame, 720)
    save(out / "locate" / "flat.jpg", flatten(frame), 720)
    record = {"problem": cid, "seed": seed, "quality": "poor", "lines": len(flat), "raw": boxes(raw), "flat": boxes(flat)}
    print("poor frame %s seed %d: %d pieces as is, %d lines flattened" % (cid, seed, pieces, len(flat)))
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(ROOT / "local" / "qa" / "showcase"), help="输出目录")
    args = parser.parse_args(argv)
    out = Path(args.out)
    for folder in FOLDERS:
        (out / folder).mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    manifest = json.load(open(USER / "cases" / "manifest.json", encoding="utf8"))
    reader = EquationReader(make_ocr("formula", threads=2), stable_frames=1)
    images = {sample["id"]: cv2.imread(str(USER / "cases" / sample["file"]), cv2.IMREAD_COLOR) for sample in manifest["samples"]}
    reader.detect(images["u01"])  # loads the model: not a reading's time

    cases, films = read_problems(reader, manifest, out)
    note = "The user's own four problems (local/qa/user_page/cases), read by the formula model. Used to test only."
    json.dump({"date": time.strftime("%Y-%m-%d"), "backend": "formula", "note": note, "cases": cases}, open(out / "cases.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
    json.dump(
        {"note": "Frames of the camera simulation made from the user's four problems (tools/eq_showcase_data.py: quality 'good'), each read by the formula model. Not camera frames.", "frames": films},
        open(out / "frames.json", "w", encoding="utf8"),
        ensure_ascii=False,
        indent=1,
    )

    # the six lines of the whole photo, as crops
    view = camera_view(flatten(cv2.imread(str(USER / "img" / "page.jpeg"), cv2.IMREAD_COLOR)))
    lines = locate_lines(view)
    names = ["photo/line%d.jpg" % (index + 1) for index in range(len(lines))]
    sizes = [save(out / name, cut(view, line["box"], my=0.2)[4], 640) for name, line in zip(names, lines)]
    json.dump({"crops": names, "sizes": sizes}, open(out / "photo_lines.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
    print("photo lines cropped:", len(sizes))

    record = locate_pair(images, manifest, out)
    if record:
        json.dump(record, open(out / "locate.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
    reader.close()
    print("wrote %s in %.0f s" % (out, time.monotonic() - started))
    return 0


if __name__ == "__main__":
    sys.exit(main())
