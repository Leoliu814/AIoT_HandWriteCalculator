"""Run equations_live.py --headless over probe pages with the mock OCR and check every line.

    .venv/bin/python tests/equations_live_smoke.py [pages]

Starts the real command in a subprocess, parses the JSON lines it prints and checks
that they are well-formed, that the recognized lines equal the manifest and (when the
real solver exists) that the answers equal the manifest. Exit code 0 when all is fine.
"""

import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PROBE = ROOT / "local" / "equations" / "probe"
REQUIRED = {
    "frame": int,
    "found": bool,
    "stable": bool,
    "kind": str,
    "answer": str,
    "lines": list,
    "steps": list,
    "issue": str,
    "ms": (int, float),
    "backend": str,
}
LINE_KEYS = ("text", "normalized", "score", "repaired", "box", "angle")


def solver_available():
    return importlib.util.find_spec("papermind.equations.solver") is not None


def check(records, samples, with_solver):
    """Problems found in the parsed output. Empty when everything is fine."""
    frames = [item for item in records if not item.get("summary")]
    summaries = [item for item in records if item.get("summary")]
    problems = []
    if len(summaries) != 1 or records[-1].get("summary") is not True:
        problems.append("expected exactly one summary line at the end")
    for item in frames:
        label = "frame %s" % item.get("frame")
        for key, kind in REQUIRED.items():
            value = item.get(key)
            if not isinstance(value, kind) or (kind is not bool and isinstance(value, bool)):
                problems.append("%s: %r is not a %s" % (label, item.get(key), kind.__name__))
        if not isinstance(item.get("solution"), (dict, type(None))):
            problems.append("%s: solution is not a dict or None" % label)
        if not item["found"]:
            problems.append("%s: nothing found" % label)
        for line in item["lines"]:
            for key in LINE_KEYS:
                if key not in line:
                    problems.append("%s: line lacks %s" % (label, key))
            x, y, w, h = line["box"]
            inside = 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1 and x + w <= 1.0001
            if not (inside and y + h <= 1.0001):
                problems.append("%s: box %r is not inside the frame" % (label, line["box"]))
        sample = samples.get(item.get("name"))
        if sample is None:
            problems.append("%s: unknown page %r" % (label, item.get("name")))
            continue
        if [line["normalized"] for line in item["lines"]] != sample["lines"]:
            read = [line["normalized"] for line in item["lines"]]
            problems.append("%s: read %r, expected %r" % (label, read, sample["lines"]))
        if item["backend"] != "mock":
            problems.append("%s: backend %r" % (label, item["backend"]))
    if with_solver:
        def correct(item):
            sample = samples.get(item.get("name"))
            return bool(sample) and (item["answer"], item["kind"]) == (sample["answer"], sample["kind"])

        right = sum(1 for item in frames if correct(item))
        if frames and right < 0.97 * len(frames):
            problems.append("answers match for only %d of %d frames" % (right, len(frames)))
        return problems, right
    return problems, None


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    pages = int(argv[0]) if argv and argv[0].isdigit() else 40
    manifest = PROBE / "manifest.json"
    if not manifest.is_file():
        print("probe pages are missing: %s" % manifest, file=sys.stderr)
        return 2
    data = json.loads(manifest.read_text(encoding="utf8"))
    samples = {sample["file"]: sample for sample in data["samples"]}
    with_solver = solver_available()
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "report.json"
        command = [
            sys.executable,
            str(ROOT / "equations_live.py"),
            "--source",
            str(PROBE),
            "--headless",
            "--backend",
            "mock:" + str(manifest),
            "--max-frames",
            str(pages),
            "--report",
            str(report),
        ]
        run = subprocess.run(command, capture_output=True, text=True, cwd=str(ROOT), timeout=600)
        saved = json.loads(report.read_text(encoding="utf8")) if report.is_file() else None
    records = []
    for number, line in enumerate(run.stdout.splitlines(), 1):
        try:
            item = json.loads(line)
        except ValueError:
            print("line %d is not JSON: %r" % (number, line[:80]), file=sys.stderr)
            return 1
        if not isinstance(item, dict):
            print("line %d is not a JSON object" % number, file=sys.stderr)
            return 1
        records.append(item)
    problems, right = check(records, samples, with_solver)
    frames = [item for item in records if not item.get("summary")]
    if run.returncode != 0:
        problems.append("exit code %d: %s" % (run.returncode, run.stderr.strip()[-300:]))
    if saved is None or len(saved.get("frames", [])) != len(frames):
        problems.append("report file does not hold every frame")
    summary = records[-1] if records and records[-1].get("summary") else {}
    if summary.get("frames") != pages:
        problems.append("summary counts %r frames, expected %d" % (summary.get("frames"), pages))
    note = "" if with_solver else " (solver module absent: answers not checked)"
    bad = {problem.split(":")[0] for problem in problems if problem.startswith("frame")}
    clean = len(frames) - len(bad)
    if right is None:
        answers = "answers not checked"
    else:
        answers = "answers %s/%d match the manifest" % (right, len(frames))
    print(
        "equations_live smoke: %d/%d frames well-formed and read correctly%s; %s; %s ms per frame"
        % (clean, pages, note, answers, summary.get("ms"))
    )
    for problem in problems[:20]:
        print("  " + problem)
    return 0 if not problems and len(frames) == pages else 1


if __name__ == "__main__":
    sys.exit(main())
