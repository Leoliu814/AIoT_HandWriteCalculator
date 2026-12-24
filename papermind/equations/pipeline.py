"""End-to-end reading of one frame: locate lines, recognise them, solve the page.

The grammar and solver modules are imported lazily inside functions so this image
side works (and is testable with the mock OCR) before they exist.
"""

import importlib
import os
import time
from collections import deque

from .enhance import FLAT, camera_view, flatness, flatten
from .locate import locate_lines
from .ocr import MARGINS, make_ocr, pad_crop

GUIDE = "未发现算式，请将手写算式完整放入画面"
REPAIR_PENALTY = 0.8
MISSING = "缺少求解模块 papermind.equations.grammar / solver"
DETAIL = ("raw", "tail", "decoded", "ascii", "ms", "decode_ms", "passes", "noscore")  # what a backend may report per line
STAGES = ("locate", "ocr", "decode", "solve", "total")


def _module(name):
    return importlib.import_module("papermind.equations." + name)


def _ms(start, end):
    return round((end - start) * 1000, 2)


def _timing(start, located, recognised, end, results):
    """Stage times of one reading in ms. decode is the backend's own decoding time per line
    (part of ocr), None when the backend does not report one; ocr also holds its page choice."""
    decode = [float(item["decode_ms"]) for item in results if item.get("decode_ms") is not None]
    return {
        "locate": _ms(start, located),
        "ocr": _ms(located, recognised),
        "decode": round(sum(decode), 2) if decode else None,
        "solve": _ms(recognised, end),
        "total": _ms(start, end),
    }


def _roots(solution):
    """The roots of an equation with several, the approximations when there are any."""
    return solution.get("approximate") or solution["roots"]


def canonical_answer(solution, kind):
    """Answer in the spelling of the probe manifest: "x=5", "x=2 或 x=-2", "7", "none" or ""."""
    if not isinstance(solution, dict) or not solution:
        return ""
    if "x" in solution:
        return "x=" + str(solution["x"])
    if solution.get("roots"):
        return "x=" + " 或 x=".join(str(root) for root in _roots(solution))
    if solution.get("infinite"):
        return "infinite"
    if solution.get("none"):
        return "none"
    for key in ("value", "result"):
        if key in solution:
            return str(solution[key])
    if solution.get("problems"):
        return "；".join(problem["answer"] for problem in solution["problems"] if problem.get("answer"))
    return ""


def answer_text(solution, kind, steps=()):
    """Short answer for the user: "x = 5", "f(3) = 7", "23×19 = 437", "方程无解" ..."""
    if not isinstance(solution, dict) or not solution:
        return ""
    if "x" in solution:
        return "x = " + str(solution["x"]).replace("-", "−")
    if solution.get("roots"):
        sign = "≈" if solution.get("approximate") else "="
        return (" 或 ").join("x %s %s" % (sign, str(root)) for root in _roots(solution)).replace("-", "−")
    if solution.get("infinite"):
        return "x 可以取任意值"
    if solution.get("none"):
        return "方程无解"
    if solution.get("problems"):
        return "；".join(problem["display"] for problem in solution["problems"] if problem.get("display"))
    if "value" in solution:
        return steps[-1] if steps else "f(%s) = %s" % (solution.get("at", "?"), solution["value"])
    if "slope" in solution:
        return "k = %s，b = %s" % (solution["slope"], solution.get("intercept", "0"))
    if "result" in solution:
        expression = str(solution.get("expression") or "")
        text = str(solution["result"])
        if expression:
            text = "%s = %s" % (expression, text)
        verdict = {True: "  ✓", False: "  ✗"}.get(solution.get("correct"), "")
        return text + verdict
    if "lines" in solution:
        return "；".join(filter(None, (answer_text(s, "arithmetic") for s in solution["lines"])))
    return ""


def _extended(text):
    """Whether the grammar of powers and decimals takes the line (polynomial.kind), when that
    module is there; the linear repair leaves such a line alone."""
    try:
        kind = getattr(_module("polynomial"), "kind", None)
    except ImportError:
        return False
    if kind is None:
        return False
    try:
        return bool(kind(text))
    except Exception:
        return False


class EquationReader:
    """Read handwritten equations from frames and keep track of stable readings."""

    def __init__(self, ocr=None, stable_frames=2, margin=None, enhance=True):
        if ocr is None:
            ocr = make_ocr(os.environ.get("PAPERMIND_EQUATION_OCR", "auto"))
        self.ocr = ocr
        # Flatten the page light before locating lines: what a camera frame needs (enhance.py).
        self.enhance = bool(enhance)
        self.stable_frames = max(1, int(stable_frames))
        self.history = deque(maxlen=self.stable_frames)
        self.backend = getattr(self.ocr, "name", type(self.ocr).__name__)
        # Paper margin (ink heights) added around every crop before recognition, see ocr.MARGINS.
        self.margin = float(
            getattr(self.ocr, "margin", MARGINS.get(self.backend, 0.0)) if margin is None else margin
        )

    def reset(self):
        """Forget recent frames; the next reading needs stable_frames frames again."""
        self.history.clear()

    def _normalise(self, lines):
        """Canonical text per line, then grammar repair for lines that are not valid."""
        try:
            grammar, solver = _module("grammar"), _module("solver")
        except ImportError:
            for line in lines:
                line["normalized"] = line["text"].strip()
            missing = dict(kind="unknown", lines=[], solution=None, steps=[], issue=MISSING)
            return lines, missing, False
        valid = getattr(grammar, "valid_text", None)
        texts = []
        for line in lines:
            text = grammar.normalize(line["text"])
            if valid is not None and text and not valid(text) and not _extended(text):
                fixed, edits, note = grammar.repair(text)
                if fixed and fixed != text:
                    line.update(repaired=True, repair=note, edits=edits)
                    line["score"] = round(line["score"] * REPAIR_PENALTY, 4)
                    text = fixed
            line["normalized"] = text
            texts.append(text)
        try:
            page = solver.solve_page(texts)
        except Exception:  # the solver promises not to raise; stay usable anyway
            page = dict(kind="unknown", lines=texts, solution=None, steps=[], issue="这道题无法识别")
        # The solver repairs too. Whatever it changed beyond our own repair is flagged.
        final_texts = page.get("lines", [])
        for line, text, final in zip(lines, texts, final_texts) if len(final_texts) == len(texts) else ():
            if final != text:
                line.update(normalized=final)
                if not line.get("repaired"):
                    score = round(line["score"] * REPAIR_PENALTY, 4)
                    line.update(repaired=True, repair="求解前自动修正", score=score)
        return lines, page, True

    def _read(self, located, margin=None):
        """(lines, results): the recognised lines of located crops, dicts with an "image".

        Lines that read as nothing are dropped. A line keeps its geometry, text, score and
        repair flag (set when the backend or the pipeline repaired it) and, under "ocr",
        what the backend reported about it: its raw reading and its times.
        """
        margin = self.margin if margin is None else margin
        crops = [line["image"] for line in located]
        if margin > 0:
            crops = [pad_crop(crop, margin) for crop in crops]
        results = self.ocr.read_lines(crops)
        lines = []
        for line, ocr in zip(located, results):
            item = {key: value for key, value in line.items() if key != "image"}
            repaired = bool(ocr.get("repaired"))
            item.update(
                text=str(ocr.get("text") or ""),
                normalized="",
                score=float(ocr.get("score") or 0.0),
                repaired=repaired,
                repair=str(ocr.get("note") or "") if repaired else "",
                edits=int(ocr.get("edits") or 0),
            )
            detail = {key: ocr[key] for key in DETAIL if ocr.get(key) is not None}
            if detail:
                item["ocr"] = detail
            if item["text"].strip():
                lines.append(item)
        return lines, results

    def _solve(self, lines):
        """The page fields of a result: normalise, repair, solve."""
        lines, page, solver_ok = self._normalise(lines)
        lines = [line for line in lines if line["normalized"]]
        found = bool(lines)
        solution = page.get("solution") if found else None
        kind = page.get("kind", "unknown") if found else "unknown"
        return dict(
            found=found,
            lines=lines,
            kind=kind,
            solution=solution,
            answer=canonical_answer(solution, kind),
            display=answer_text(solution, kind, page.get("steps", [])),
            steps=list(page.get("steps", [])) if found else [],
            issue=(page.get("issue") or "") if found else GUIDE,
            repaired=any(line.get("repaired") for line in lines),
            solver=solver_ok,
        )

    def detect(self, image, mode="auto"):
        """Read one BGR or grayscale frame. Never raises on odd pixels.

        timing holds the stage times in ms: locate, ocr (read_lines: preprocessing, inference,
        decoding and the backend's page choice), decode (the decoding part as the backend
        reports it, else None), solve (normalise, repair, solve_page) and total.
        """
        clock = time.perf_counter
        start = clock()
        if self.enhance and flatness(image) < FLAT:
            # Nothing in view (a covered lens, a dark desk): no lines to find, and reading the
            # noise would cost seconds per frame.
            located, after_locate = [], clock()
        else:
            located = locate_lines(camera_view(flatten(image)) if self.enhance else image)
            after_locate = clock()
        lines, results = self._read(located)
        after_ocr = clock()
        result = self._solve(lines)
        end = clock()
        texts = [line["normalized"] for line in result["lines"]]
        key = tuple(sorted(texts))
        self.history.append(key)
        run = 0
        for previous in reversed(self.history):
            if previous != key:
                break
            run += 1
        result.update(
            located=len(located),
            stable=bool(key) and run >= self.stable_frames,
            run=run,
            mode=mode,
            backend=self.backend,
            timing=_timing(start, after_locate, after_ocr, end, results),
        )
        result["ms"] = round(result["timing"]["total"], 1)
        return result

    def read_crops(self, crops, margin=None):
        """Read line crops located elsewhere: detect() without the page image.

        The same recognition, repair and solving on crops you supply, with the same result
        fields except the stability of a frame sequence (no stable, run or mode). For
        measurements against the locator's crops: the manifest's own clean line crops.
        margin 0 reads them as they are.
        """
        clock = time.perf_counter
        start = clock()
        lines, results = self._read([{"image": crop} for crop in crops], margin)
        after_ocr = clock()
        result = self._solve(lines)
        end = clock()
        result.update(
            located=len(crops),
            backend=self.backend,
            timing=_timing(start, start, after_ocr, end, results),
        )
        result["ms"] = round(result["timing"]["total"], 1)
        return result

    def close(self):
        self.ocr.close()
