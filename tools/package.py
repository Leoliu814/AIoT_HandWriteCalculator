"""Package the trial for a new machine without device identities or local training caches."""

import hashlib
import json
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
# Explicit paths keep previous editions, pairing data, screenshots of real camera
# frames, development logs and raw training sets out of the distribution.
INCLUDE = (
    "README.md",
    "LICENSE",
    ".gitattributes",
    "Start_PaperMind.cmd",
    "app.py",
    "edge.py",
    "unit_camera.py",
    "live.py",
    "device.py",
    "requirements.txt",
    "requirements-test.txt",
    "requirements-train.txt",
    ".gitignore",
    "assets/strokes.json",
    "assets/plain-change.jpg",
    "assets/plain-order.jpg",
    "assets/plain-mistake.jpg",
    "assets/plain-right.jpg",
    "assets/plain-multi.jpg",
    "docs/board.json",
    "docs/angles.json",
    "docs/regression.json",
    "docs/multi-benchmark.json",
    "docs/spacing.txt",
    "docs/multi.png",
    "docs/preview.json",
    "docs/free-benchmark.json",
    "docs/board-pad.png",
    "docs/selftest.png",
    "docs/photo.png",
    "docs/tilted.png",
    "docs/TESTS.md",
    "docs/unit-tests.txt",
    "models/line.npz",
    "models/line-training.json",
    "models/glyphs.npz",
    "models/review.npz",
    "models/review-training.json",
    "models/training.json",
    "papermind/__init__.py",
    "papermind/model.py",
    "papermind/arithmetic.py",
    "papermind/sequence.py",
    "papermind/free.py",
    "papermind/groups.py",
    "papermind/recheck.py",
    "tests/test_papermind.py",
    "tests/test_angles.py",
    "tests/test_problems.py",
    "tests/spacing.py",
    "tests/multi_benchmark.py",
    "tests/browser_problems.py",
    "tests/angle_pairs.py",
    "tests/compare_angles.py",
    "tests/test_preview.py",
    "tests/preview_rate.py",
    "tests/browser_smoke.py",
    "tests/free_benchmark.py",
    "tools/pair.py",
    "tools/check_board.py",
    "tools/plain_samples.py",
    "tools/problem_samples.py",
    "tools/package.py",
    "train/digits.py",
    "train/train.py",
    "train/verify_digits.py",
    "train/lines.py",
    "web/index.html",
    "web/style.css",
    "web/app.js",
    "web/logo.svg",
)


def make():
    files = [ROOT / name for name in INCLUDE]
    if len(set(files)) != len(files):
        raise ValueError("Duplicate file name")
    for path in files:
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise ValueError("Bad file: " + str(path))
    output = ROOT / "output" / "PaperMind-v2.3.zip"
    output.parent.mkdir(exist_ok=True, parents=True)
    # Extraction can reset all filesystem timestamps. Use the recorded acceptance
    # time for every member, so an unchanged trial can be repacked identically.
    report = json.loads((ROOT / "docs/board.json").read_text(encoding="utf8"))
    stamp = datetime.fromisoformat(report["time"]).timetuple()[:6]
    with ZipFile(output, "w") as bundle:
        for path in sorted(files):
            assert path.resolve().is_relative_to(ROOT)
            entry = ZipInfo("PaperMind/" + path.relative_to(ROOT).as_posix(), stamp)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            bundle.writestr(entry, path.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=8)
    with ZipFile(output) as bundle:
        assert bundle.testzip() is None
        assert len(bundle.namelist()) == len(files)
        for path in files:
            assert path.read_bytes() == bundle.read(
                "PaperMind/" + path.relative_to(ROOT).as_posix()
            )
    print(
        len(files),
        "files",
        output.stat().st_size,
        "bytes",
        hashlib.sha256(output.read_bytes()).hexdigest(),
    )
    return output


if __name__ == "__main__":
    make()
