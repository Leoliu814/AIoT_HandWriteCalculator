"""Image side of PaperMind equations: line location, mock OCR, pipeline, sources and web UI.

Only generated inputs and the public probe pages are used. No camera, device, network
or OCR model is needed; the grammar and solver are used when they exist and stubbed
with unittest.mock for the logic that must stay deterministic.
"""

import contextlib
import io
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from fractions import Fraction
from pathlib import Path
from types import ModuleType
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import equations_live  # noqa: E402
from papermind.equations import (  # noqa: E402
    EquationReader,
    LineOCR,
    NearestCropOCR,
    OCRResult,
    list_backends,
    locate,
    make_ocr,
    pipeline,
    sources,
)
from papermind.equations import ocr as ocr_module  # noqa: E402

PROBE = ROOT / "local" / "equations" / "probe"
MANIFEST = PROBE / "manifest.json"
SIMILAR = 0.85
CAMERA_HINT = "系统设置 → 隐私与安全性 → 相机"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
RECORD_TYPES = {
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
MOCK = "mock:" + str(MANIFEST)


def probe():
    return json.loads(MANIFEST.read_text(encoding="utf8"))["samples"]


def page(sample):
    return cv2.imread(str(PROBE / sample["file"]), cv2.IMREAD_GRAYSCALE)


def read(ocr, lines):
    return [ocr.read_line(line["image"])["text"] for line in lines]


def crop_match(line, crop):
    """Similarity between a located line and a ground-truth crop file."""
    reference = cv2.imread(str(PROBE / crop), cv2.IMREAD_GRAYSCALE)
    return ocr_module.crop_similarity(line["image"], reference)


def fake_camera(opened=False):
    """A cv2.VideoCapture stand-in."""
    capture = mock.Mock()
    capture.isOpened.return_value = opened
    capture.read.return_value = (False, None)
    return capture


def stubs():
    """Minimal grammar and solver modules that accept "ax+b=c" lines and fix O -> 0."""
    grammar = ModuleType("papermind.equations.grammar")
    solver = ModuleType("papermind.equations.solver")
    equation = re.compile(r"(\d*)x([+-]\d+)=(\d+)")
    signs = str.maketrans({"×": "*", "÷": "/", "−": "-", "X": "x"})

    def normalize(text):
        return (text or "").translate(signs).replace(" ", "")

    def equate(text):
        return equation.fullmatch(normalize(text))

    def repair(text):
        fixed = normalize(text).replace("O", "0")
        return (fixed, 1, "O→0") if fixed != normalize(text) and equate(fixed) else (None, 0, "无法识别")

    def solve_page(lines):
        match = equate(lines[0]) if len(lines) == 1 else None
        if not match:
            return dict(kind="unknown", lines=list(lines), solution=None, steps=[], issue="有一行看不懂")
        value = Fraction(int(match[3]) - int(match[2]), int(match[1] or 1))
        return dict(
            kind="equation",
            lines=[match[0]],
            solution={"x": str(value)},
            steps=["x = %s" % value],
            issue="",
        )

    grammar.normalize, grammar.valid_text, grammar.repair = normalize, equate, repair
    solver.solve_page = solve_page
    modules = {"papermind.equations.grammar": grammar, "papermind.equations.solver": solver}
    return mock.patch.dict(sys.modules, modules)


class ScriptedOCR(LineOCR):
    """Returns the next scripted text for every frame, whatever the line image."""

    name = "scripted"

    def __init__(self, texts, score=0.97):
        super().__init__()
        self.texts = list(texts)
        self.score = score
        self.frames = 0

    def read_lines(self, lines):
        self.frames += 1
        text = self.texts.pop(0) if len(self.texts) > 1 else self.texts[0]
        return [OCRResult(text, self.score) for _ in lines]


def real_solver():
    try:
        from papermind.equations import solver  # noqa: F401
    except ImportError:
        return None
    return solver


def well_formed(test, item):
    """The JSON line of one frame has every key with the right type."""
    for key, kind in RECORD_TYPES.items():
        value = item.get(key)
        right_type = isinstance(value, kind) and not (kind is not bool and isinstance(value, bool))
        test.assertTrue(right_type, (key, value))
    test.assertTrue(item["solution"] is None or isinstance(item["solution"], dict))
    for line in item["lines"]:
        for key in ("text", "normalized", "score", "repaired", "box", "angle"):
            test.assertIn(key, line)
        x, y, w, h = line["box"]
        test.assertTrue(0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1, line["box"])
        test.assertTrue(x + w <= 1.0001 and y + h <= 1.0001, line["box"])


@unittest.skipUnless(MANIFEST.is_file(), "probe pages are not available")
class LocatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = probe()

    def test_every_probe_line_is_located_and_matches_its_crop(self):
        """Every ground-truth line must be found, in order, with a crop like the ground truth."""
        good, worst, sims = 0, [], []
        for sample in self.samples:
            lines = locate.locate_lines(page(sample))
            if len(lines) != len(sample["lines"]):
                worst.append((sample["id"], "count", len(lines)))
                continue
            scores = [crop_match(line, crop) for line, crop in zip(lines, sample["crops"])]
            sims.extend(scores)
            if min(scores) >= SIMILAR:
                good += 1
            else:
                worst.append((sample["id"], [round(s, 3) for s in scores]))
        rate = good / len(self.samples)
        print(
            "\nlocator: %d/%d pages fully located (crop similarity >= %.2f), median %.3f"
            % (good, len(self.samples), SIMILAR, np.median(sims))
        )
        self.assertGreaterEqual(rate, 0.97, worst[:10])

    def test_geometry_is_reported_in_frame_units(self):
        for sample in self.samples[::25]:
            image = page(sample)
            lines = locate.locate_lines(image)
            self.assertEqual(len(lines), len(sample["lines"]))
            for line, crop in zip(lines, sample["crops"]):
                ref_h = cv2.imread(str(PROBE / crop), 0).shape[0]  # ink height plus 2 x 18 px margin
                x, y, w, h = line["box"]
                inside = 0 <= x and 0 <= y and x + w <= 1 and y + h <= 1
                self.assertTrue(inside, (sample["id"], line["box"]))
                self.assertLessEqual(abs(line["angle"]), locate.MAX_TILT + 0.5)
                error = abs(line["height"] - (ref_h - 36)) / ref_h
                self.assertLess(error, 0.2, (sample["id"], line["height"]))
                quad = np.float32(line["quad"])
                self.assertEqual(quad.shape, (4, 2))
                self.assertLessEqual(float(quad[:, 0].min()), x + 0.001)
                self.assertLessEqual(float(quad[:, 1].min()), y + 0.001)
                self.assertGreaterEqual(float(quad[:, 0].max()), x + w - 0.001)
                self.assertGreaterEqual(float(quad[:, 1].max()), y + h - 0.001)
                self.assertLessEqual(float(quad[:, 1].max()) - float(quad[:, 1].min()), h + 0.1)
                self.assertEqual(line["image"].dtype, np.uint8)
                self.assertEqual(line["image"].ndim, 2)
                self.assertEqual([type(v) for v in line["box"]], [float] * 4)

    def test_reading_order_follows_the_page(self):
        pairs = [s for s in self.samples if len(s["lines"]) == 2]
        self.assertTrue(pairs)
        for sample in pairs[::4]:
            tops = [line["box"][1] for line in locate.locate_lines(page(sample))]
            self.assertEqual(tops, sorted(tops), sample["id"])

    def test_blank_noisy_ruled_and_edged_pages_hold_no_lines(self):
        blank = np.full((720, 1280), 214, np.uint8)
        noise = np.random.default_rng(0).normal(0, 7, blank.shape)
        ruled = blank.copy()
        for y in range(30, 700, 34):
            cv2.line(ruled, (0, y), (1279, y), 168, 2)
        frame = blank.copy()
        cv2.rectangle(frame, (10, 8), (1268, 710), 50, 11)
        sheet = blank.copy()
        sheet[:60] = 70
        sheet[-50:] = 70
        sheet[:, :40] = 70
        cv2.rectangle(sheet, (40, 60), (1238, 669), 90, 4)
        cases = [blank, np.zeros((720, 1280), np.uint8), np.clip(blank + noise, 0, 255).astype(np.uint8)]
        cases += [ruled, frame, sheet, cv2.GaussianBlur(sheet, (0, 0), 1.2)]
        for image in cases:
            with self.subTest(shape=image.shape):
                self.assertEqual(locate.locate_lines(image), [])

    def test_sheet_on_a_dark_desk(self):
        """A bright sheet with an equation on a dark desk: the sheet edges are not lines."""
        sample = self.samples[0]
        ink = cv2.imread(str(PROBE / sample["crops"][0]), 0)
        sheet = np.full((500, 900), 205, np.uint8)
        h, w = ink.shape
        dark = np.clip(2 * ink.astype(np.int16) - 255, 0, 255).astype(np.uint8)
        sheet[200 : 200 + h, 250 : 250 + w] = np.minimum(sheet[200 : 200 + h, 250 : 250 + w], dark)
        padding = ((110, 110), (190, 190))
        white = np.pad(np.full((500, 900), 255, np.uint8), padding)
        matrix = cv2.getRotationMatrix2D((640, 360), 6.0, 1.0)
        mask = cv2.warpAffine(white, matrix, (1280, 720))
        padding = ((110, 110), (190, 190))
        paper = cv2.warpAffine(np.pad(sheet, padding), matrix, (1280, 720), borderValue=255)
        image = np.where(mask > 0, paper, 55).astype(np.uint8)
        lines = locate.locate_lines(image)
        self.assertEqual(read(NearestCropOCR(MANIFEST), lines), [sample["lines"][0]])

    def test_other_frame_sizes(self):
        image = page(self.samples[1])
        for size in ((1920, 1080), (640, 360)):
            with self.subTest(size=size):
                lines = locate.locate_lines(cv2.resize(image, size, interpolation=cv2.INTER_AREA))
                self.assertEqual(read(NearestCropOCR(MANIFEST), lines), ["5x-8=39"])
        self.assertEqual(locate.locate_lines(image[0, :]), [])
        self.assertEqual(len(locate.locate_lines(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))), 1)
        floating = image.astype(np.float32) / 255.0
        self.assertEqual(locate.locate_lines(floating)[0]["image"].dtype, np.uint8)
        self.assertEqual(read(NearestCropOCR(MANIFEST), locate.locate_lines(floating)), ["5x-8=39"])

    @staticmethod
    def blobs(centres):
        """Blob stats (x, y, w, h, area) from (cx, cy, w, h, area) rows."""
        out = np.float32(centres)
        out[:, 0] -= out[:, 2] / 2
        out[:, 1] -= out[:, 3] / 2
        return out

    def test_a_line_of_multi_part_glyphs_is_not_split(self):
        """f(7)=? arrives as nine blobs (the f, the bracket, the 7, a bracket in two pieces, two
        bars of the =, the hook and the dot of the ?). Their centres sit far off the line, so a
        line fitted through them shed three of them and the chain came out as two lines."""
        st = self.blobs(
            [
                (546.2, 446.9, 85.0, 86.2, 1635), (633.8, 453.8, 50.0, 87.5, 1160), (726.2, 451.9, 85.0, 86.2, 1726),
                (816.9, 419.4, 36.2, 36.2, 346), (817.5, 466.9, 35.0, 41.2, 367), (899.4, 460.6, 66.2, 11.2, 532),
                (900.6, 441.2, 61.2, 12.5, 500), (975.0, 442.5, 42.5, 47.5, 473), (976.2, 481.2, 12.5, 12.5, 92),
            ]
        )
        cx, cy = locate._centres(st)
        unit, ids = 53.1, np.arange(len(st))
        parts = locate._split(ids, cx, cy, np.sqrt(st[:, 4]), unit)
        self.assertEqual([len(part) for part in parts], [9])
        merged = locate._merge(parts, st, unit)
        self.assertEqual([len(group) for group, _ in merged], [9])
        self.assertLess(abs(np.degrees(np.arctan(merged[0][1][0]))), 2.5)  # the page is tilted about a degree

    def test_touching_lines_are_still_split(self):
        """A chain that jumped from one line onto a touching one is cut into the two lines."""
        top = [(x, 400 + 0.05 * x, 40, 60, 1500) for x in range(100, 601, 100)]
        bottom = [(x, 600 + 0.05 * x, 40, 60, 1500) for x in range(250, 551, 100)]
        st = self.blobs(top + bottom)
        cx, cy = locate._centres(st)
        unit, ids = 50.0, np.arange(len(st))
        parts = locate._split(ids, cx, cy, np.sqrt(st[:, 4]), unit)
        self.assertEqual(sorted(len(part) for part in parts), [4, 6])
        self.assertEqual([len(group) for group, _ in locate._merge(parts, st, unit)], [6, 4])

    def test_two_line_pages_of_the_bench_set(self):
        """Real pages whose second line f(7)=? used to be cut into a line and a scrap."""
        path = ROOT / "local" / "equations" / "bench" / "manifest.json"
        if not path.is_file():
            self.skipTest("bench pages are not available")
        with open(path, encoding="utf8") as handle:
            samples = {s["id"]: s for s in json.load(handle)["samples"]}
        reader = NearestCropOCR(path)
        for sid in ("s0636", "s0690"):
            image = cv2.imread(str(path.parent / samples[sid]["file"]), cv2.IMREAD_GRAYSCALE)
            lines = locate.locate_lines(image)
            self.assertEqual(len(lines), 2, sid)
            self.assertEqual(read(reader, lines), samples[sid]["lines"])


@unittest.skipUnless(MANIFEST.is_file(), "probe pages are not available")
class MockOCRTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = probe()
        cls.ocr = NearestCropOCR(MANIFEST)

    def test_reads_every_ground_truth_crop(self):
        worst = 1.0
        for sample in self.samples:
            for crop, text in zip(sample["crops"], sample["lines"]):
                result = self.ocr.read_line(cv2.imread(str(PROBE / crop), cv2.IMREAD_GRAYSCALE))
                self.assertEqual(result["text"], text, sample["id"])
                worst = min(worst, result["score"])
        self.assertGreaterEqual(worst, self.ocr.threshold)
        print(
            "\nmock: lowest score on ground-truth crops %.3f, threshold %.2f"
            % (worst, self.ocr.threshold)
        )

    def test_rejects_blank_cut_and_edge_crops(self):
        image = page(self.samples[4])
        line = locate.locate_lines(image)[0]["image"]
        width = line.shape[1]
        self.assertEqual(self.ocr.read_line(np.full((80, 300), 220, np.uint8))["text"], "")
        self.assertEqual(self.ocr.read_line(None)["text"], "")
        bad = [
            line[:, : int(width * 0.85)],
            line[:, int(width * 0.15) :],
            line[: line.shape[0] // 2],
            image[60:140, 80:600],
            cv2.flip(line, 1),
        ]
        for crop in bad:
            with self.subTest(shape=crop.shape):
                result = self.ocr.read_line(crop)
                self.assertLess(result["score"], self.ocr.threshold, round(result["score"], 3))
                self.assertEqual(result["text"], "")

    def test_batch_and_timing(self):
        crops = [cv2.imread(str(PROBE / s["crops"][0]), 0) for s in self.samples[:3]]
        results = self.ocr.read_lines(crops)
        self.assertEqual([r["text"] for r in results], [s["lines"][0] for s in self.samples[:3]])
        for result in results:
            self.assertIsInstance(result, OCRResult)
            self.assertGreaterEqual(result["ms"], 0.0)
            self.assertTrue(0.0 <= result["score"] <= 1.0)
        self.ocr.close()

    def test_line_ocr_defaults(self):
        class Counting(LineOCR):
            def _recognize(self, line_img):
                return "2x+1", 0.5, {"probs": [[0.5]], "alphabet": "x"}

        counter = Counting()
        image = np.full((40, 200), 220, np.uint8)
        results = counter.read_lines([image, image])
        self.assertEqual([r["text"] for r in results], ["2x+1", "2x+1"])
        self.assertEqual(results[0]["probs"], [[0.5]])
        self.assertEqual(results[0]["alphabet"], "x")
        self.assertGreaterEqual(results[0]["ms"], 0.0)
        self.assertEqual(counter.read_line(np.zeros((0, 0), np.uint8))["text"], "")
        with self.assertRaises(NotImplementedError):
            LineOCR()._recognize(image)
        self.assertEqual(OCRResult("x", 1.23456)["score"], 1.2346)

    def test_registry(self):
        self.assertEqual(list_backends(), ["formula", "paddle", "p2t", "vision", "mock"])
        self.assertEqual(ocr_module.AUTO[0], "formula")  # the default real backend: handwritten formulas
        for name in list_backends():
            expected = "papermind.equations.backend_" + name
            if name == "mock":
                expected = "papermind.equations.ocr"
            self.assertEqual(ocr_module.BACKENDS[name].split(":")[0], expected)
        with self.assertRaises(ImportError) as caught:
            make_ocr("nope")
        self.assertIn("nope", str(caught.exception))
        for name in ocr_module.AUTO:
            try:
                backend = make_ocr(name)
            except ImportError as exc:
                self.assertIn(name, str(exc))
                self.assertIn("backend_" + name, str(exc))
            else:
                backend.close()
        broken = {"broken": "papermind.equations.ocr:NoSuchClass"}
        with mock.patch.dict(ocr_module.BACKENDS, broken):
            with self.assertRaises(ImportError) as caught:
                make_ocr("broken")
        self.assertIn("NoSuchClass", str(caught.exception))
        self.assertNotIn("broken", list_backends())

    def test_make_ocr_mock_and_kwargs(self):
        backend = make_ocr("mock:" + str(PROBE), threshold=0.8)
        self.assertEqual(backend.name, "mock")
        self.assertEqual(backend.threshold, 0.8)
        first = cv2.imread(str(PROBE / "crops" / (self.samples[0]["id"] + "_0.png")), 0)
        self.assertEqual(backend.read_line(first)["text"], self.samples[0]["lines"][0])
        self.assertIn("mock", backend.describe())
        self.assertEqual(make_ocr(MOCK, device="mps", threshold=0.5).threshold, 0.5)
        self.assertEqual(make_ocr(MOCK, device="cpu").name, "mock")


class PipelineLogicTests(unittest.TestCase):
    """Deterministic pipeline behaviour with stubbed grammar and solver."""

    def setUp(self):
        patch = stubs()
        patch.start()
        self.addCleanup(patch.stop)
        if MANIFEST.is_file():
            self.page = page(probe()[0])
        else:
            self.page = np.full((720, 1280), 214, np.uint8)
            for x in range(400, 800, 60):
                cv2.putText(self.page, "8", (x, 360), cv2.FONT_HERSHEY_SIMPLEX, 2.2, 20, 7, cv2.LINE_AA)
        self.blank = np.full((720, 1280), 214, np.uint8)

    def test_repair_keeps_raw_text_and_lowers_score(self):
        reader = EquationReader(ScriptedOCR(["3x + 5 = 2O"], score=0.96), stable_frames=1)
        result = reader.detect(self.page)
        self.assertTrue(result["found"])
        self.assertEqual(result["lines"][0]["text"], "3x + 5 = 2O")
        self.assertTrue(result["lines"][0]["repaired"])
        self.assertEqual(result["lines"][0]["normalized"], "3x+5=20")
        self.assertEqual(result["lines"][0]["repair"], "O→0")
        self.assertAlmostEqual(result["lines"][0]["score"], 0.96 * pipeline.REPAIR_PENALTY, places=4)
        self.assertTrue(result["repaired"])
        self.assertEqual(result["solution"], {"x": "5"})
        self.assertEqual(result["answer"], "x=5")
        self.assertEqual(result["display"], "x = 5")
        self.assertEqual(result["backend"], "scripted")
        self.assertGreaterEqual(result["ms"], 0.0)

    def test_valid_lines_are_not_touched(self):
        reader = EquationReader(ScriptedOCR(["3x+5=20"]), stable_frames=1)
        line = reader.detect(self.page)["lines"][0]
        self.assertFalse(line["repaired"])
        self.assertEqual(line["score"], 0.97)
        self.assertEqual(line["normalized"], "3x+5=20")
        self.assertEqual((line["repair"], line["edits"]), ("", 0))
        self.assertEqual(line["ocr"], {"ms": 0.0})  # LineOCR always reports the recognition time

    def test_timing_stages_and_backend_report(self):
        """Stage times per frame; what the backend reported about a line is kept under "ocr"."""

        class Reporting(LineOCR):
            name = "reporting"

            def read_lines(self, lines):
                first = OCRResult(
                    "3x+5=20", 0.8, 12.5, repaired=True, edits=1, note="O→0", raw="3x+5=2O",
                    decode_ms=3.25, nbest=["3x+5=20"],
                )
                rest = [OCRResult("3x+5=20", 0.9, 5.0, decode_ms=1.5) for _ in lines[1:]]
                return [first] + rest

        reader = EquationReader(Reporting(), stable_frames=1)
        result = reader.detect(self.page)
        timing = result["timing"]
        self.assertEqual(tuple(timing), pipeline.STAGES)
        for stage in ("locate", "ocr", "decode", "solve", "total"):
            self.assertGreaterEqual(timing[stage], 0.0, stage)
        self.assertEqual(timing["decode"], 3.25 + 1.5 * (result["located"] - 1))
        self.assertAlmostEqual(
            timing["total"], timing["locate"] + timing["ocr"] + timing["solve"], places=1
        )
        # the page shows the total to 0.1 ms; equal to the rounding, not to "within 0.05": a total
        # of exactly 10.25 rounds to 10.2, and the two disagree on that boundary (seen on a busy Mac)
        self.assertEqual(result["ms"], round(timing["total"], 1))
        line = result["lines"][0]
        self.assertEqual((line["repaired"], line["repair"], line["edits"]), (True, "O→0", 1))
        self.assertEqual(line["score"], 0.8)  # repaired by the backend: not lowered a second time
        self.assertEqual(line["ocr"], {"raw": "3x+5=2O", "ms": 12.5, "decode_ms": 3.25})
        self.assertTrue(result["repaired"])
        self.assertEqual(result["answer"], "x=5")
        plain = EquationReader(ScriptedOCR(["3x+5=20"]), stable_frames=1).detect(self.page)
        self.assertIsNone(plain["timing"]["decode"])  # the backend reports no decoding time

    def test_unreadable_line_is_reported_not_solved(self):
        reader = EquationReader(ScriptedOCR(["hello"]), stable_frames=1)
        result = reader.detect(self.page)
        self.assertTrue(result["found"])
        self.assertEqual(result["kind"], "unknown")
        self.assertIsNone(result["solution"])
        self.assertEqual(result["answer"], "")
        self.assertTrue(result["issue"])

    def test_stability_needs_consecutive_identical_frames(self):
        texts = ["3x+5=20", "3x+5=21", "3x+5=21", "3x+5=21", "3x+5=21"]
        reader = EquationReader(ScriptedOCR(texts), stable_frames=3)
        self.assertEqual([reader.detect(self.page)["stable"] for _ in texts], [False] * 3 + [True] * 2)
        self.assertFalse(reader.detect(self.blank)["stable"])
        self.assertFalse(reader.detect(self.page)["stable"])
        self.assertFalse(reader.detect(self.page)["stable"])
        self.assertTrue(reader.detect(self.page)["stable"])
        reader.reset()
        self.assertFalse(reader.detect(self.page)["stable"])
        self.assertEqual(reader.detect(self.page)["run"], 2)
        single = EquationReader(ScriptedOCR(["3x+5=20"]), stable_frames=1)
        self.assertTrue(single.detect(self.page)["stable"])

    def test_blank_frame(self):
        result = EquationReader(ScriptedOCR(["3x+5=20"]), stable_frames=2).detect(self.blank)
        self.assertFalse(result["found"])
        self.assertEqual(result["lines"], [])
        self.assertEqual(result["issue"], pipeline.GUIDE)
        self.assertEqual(result["kind"], "unknown")
        self.assertEqual(result["steps"], [])
        self.assertFalse(result["stable"])
        self.assertEqual(result["located"], 0)

    def test_without_solver_modules(self):
        real = pipeline._module
        missing = ImportError("No module named 'papermind.equations.grammar'")
        with mock.patch.object(pipeline, "_module", side_effect=missing):
            result = EquationReader(ScriptedOCR(["3x+5=20"]), stable_frames=1).detect(self.page)
        self.assertEqual(pipeline._module, real)
        self.assertFalse(result["solver"])
        self.assertTrue(result["found"])
        self.assertEqual(result["lines"][0]["normalized"], "3x+5=20")
        self.assertEqual(result["kind"], "unknown")
        self.assertEqual(result["issue"], pipeline.MISSING)

    def test_solver_crash_is_contained(self):
        solver = sys.modules["papermind.equations.solver"]
        with mock.patch.object(solver, "solve_page", side_effect=RuntimeError("boom")):
            result = EquationReader(ScriptedOCR(["3x+5=20"]), stable_frames=1).detect(self.page)
        self.assertEqual(result["kind"], "unknown")
        self.assertIsNone(result["solution"])
        self.assertTrue(result["issue"])

    def test_answer_texts(self):
        steps = ["f(x) = 3x + 5", "f(4) = 3 × 4 + 5", "f(4) = 17"]
        cases = [
            ({"x": "5"}, "equation", [], "x=5", "x = 5"),
            ({"x": "-3/4"}, "equation", [], "x=-3/4", "x = −3/4"),
            ({"infinite": True}, "equation", [], "infinite", "x 可以取任意值"),
            ({"none": True}, "equation", [], "none", "方程无解"),
            ({"value": "17", "at": "4"}, "function", steps, "17", "f(4) = 17"),
            ({"value": "17", "at": "4"}, "function", [], "17", "f(4) = 17"),
            ({"slope": "3", "intercept": "5"}, "function", [], "", "k = 3，b = 5"),
            ({"expression": "23×19", "result": "437"}, "arithmetic", [], "437", "23×19 = 437"),
            (
                {"expression": "7+9", "result": "16", "correct": False},
                "arithmetic",
                [],
                "16",
                "7+9 = 16  ✗",
            ),
            ({"lines": [{"result": "1"}, {"result": "2"}]}, "arithmetic", [], "", "1；2"),
            (None, "unknown", [], "", ""),
        ]
        for solution, kind, trace, answer, display in cases:
            with self.subTest(solution=solution):
                self.assertEqual(pipeline.canonical_answer(solution, kind), answer)
                self.assertEqual(pipeline.answer_text(solution, kind, trace), display)


@unittest.skipUnless(MANIFEST.is_file() and real_solver(), "probe pages or the real solver are missing")
class RealSolverIntegrationTests(unittest.TestCase):
    def test_all_probe_pages_are_solved(self):
        """End to end with the mock OCR and the real grammar and solver: answers must match."""
        samples = probe()
        reader = EquationReader(make_ocr(MOCK), stable_frames=1)
        good, wrong = 0, []
        for sample in samples:
            result = reader.detect(cv2.cvtColor(page(sample), cv2.COLOR_GRAY2BGR))
            ok = result["answer"] == sample["answer"] and result["kind"] == sample["kind"]
            good += ok
            if not ok:
                read_text = [line["normalized"] for line in result["lines"]]
                wrong.append((sample["id"], sample["answer"], result["answer"], read_text))
        print(
            "\nend to end (mock OCR + real solver): %d/%d pages solved correctly"
            % (good, len(samples))
        )
        self.assertGreaterEqual(good / len(samples), 0.97, wrong[:10])

    def test_real_grammar_repair_and_display(self):
        reader = EquationReader(ScriptedOCR(["3x+5=2O"]), stable_frames=1)
        result = reader.detect(cv2.cvtColor(page(probe()[0]), cv2.COLOR_GRAY2BGR))
        self.assertEqual(result["lines"][0]["normalized"], "3x+5=20")
        self.assertTrue(result["lines"][0]["repaired"])
        self.assertEqual(result["answer"], "x=5")
        self.assertEqual(result["display"], "x = 5")
        self.assertTrue(result["steps"])
        self.assertTrue(result["steps"][-1].replace(" ", "").endswith("x=5"), result["steps"])

    def test_read_crops_reads_what_was_located_elsewhere(self):
        """read_crops is detect() without the page: the same reading of the clean line crops."""
        reader = EquationReader(make_ocr(MOCK), stable_frames=1)
        for sample in probe()[:40]:
            result = reader.detect(page(sample))  # a grayscale frame
            crops = [cv2.imread(str(PROBE / crop), cv2.IMREAD_GRAYSCALE) for crop in sample["crops"]]
            clean = reader.read_crops(crops)
            self.assertEqual([line["normalized"] for line in clean["lines"]], sample["lines"])
            self.assertEqual((clean["answer"], clean["kind"]), (sample["answer"], sample["kind"]))
            self.assertEqual(result["answer"], clean["answer"])
            self.assertEqual(clean["located"], len(crops))
            self.assertEqual(clean["timing"]["locate"], 0.0)
            for key in ("stable", "run", "mode", "box"):
                self.assertNotIn(key, clean)
                self.assertNotIn(key, clean["lines"][0])


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        for name in ("b.png", "a.jpg", "c.jpeg"):
            cv2.imwrite(str(self.dir / name), np.full((36, 48, 3), 120, np.uint8))
        (self.dir / "notes.txt").write_text("not an image", encoding="utf8")

    def test_image_source_reads_sorted_once(self):
        source = sources.ImageSource(self.dir)
        source.open()
        names = []
        while True:
            ok, frame, meta = source.read()
            if not ok:
                self.assertEqual(meta, {"end": True})
                break
            self.assertEqual(frame.shape, (36, 48, 3))
            names.append((meta["name"], meta["seq"]))
        self.assertEqual(names, [("a.jpg", 1), ("b.png", 2), ("c.jpeg", 3)])
        self.assertEqual(source.describe(), "图片目录 %s（3 张）" % self.dir)
        single = sources.ImageSource(self.dir / "a.jpg")
        single.open()
        self.assertEqual(single.read()[2]["name"], "a.jpg")
        self.assertEqual(single.read()[1], None)
        for path in (self.dir / "missing.png", self.dir / "notes.txt"):
            with self.subTest(path=path.name), self.assertRaises(sources.SourceError):
                sources.ImageSource(path).open()

    def test_image_source_paces_and_loops(self):
        source = sources.ImageSource(self.dir, loop=True, fps=200)
        source.open()
        ok, _, first = source.read()
        self.assertTrue(ok)
        # Not ready 5 ms after a frame. The clock is set again on purpose: on a busy machine more
        # than 5 ms can pass between two calls, and the next frame would be due.
        source.last = time.monotonic()
        self.assertEqual(source.read(), (False, None, {}))
        time.sleep(0.02)
        self.assertEqual(source.read()[2]["seq"], 2)
        start, count = time.monotonic(), 0
        while time.monotonic() - start < 0.15:
            if source.read()[0]:
                count += 1
            else:
                time.sleep(0.002)
        self.assertTrue(1 <= count <= 40, count)

    def test_image_source_repeats_each_image(self):
        source = sources.ImageSource(self.dir, repeat=2)
        source.open()
        names = []
        while True:
            ok, frame, meta = source.read()
            if not ok:
                self.assertEqual(meta, {"end": True})
                break
            self.assertTrue(frame is not None)
            names.append((meta["name"], meta["seq"]))
        self.assertEqual(names, [("a.jpg", 1), ("a.jpg", 2), ("b.png", 3), ("b.png", 4), ("c.jpeg", 5), ("c.jpeg", 6)])
        self.assertEqual(sources.make_source(str(self.dir), repeat=3).repeat, 3)
        self.assertEqual(sources.make_source(str(self.dir)).repeat, 1)

    def test_video_source(self):
        path = self.dir / "tiny.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 12.0, (64, 48))
        for i in range(8):
            writer.write(np.full((48, 64, 3), i * 25, np.uint8))
        writer.release()
        source = sources.VideoSource(path)
        source.open()
        seen, deadline = [], time.monotonic() + 5
        while time.monotonic() < deadline:
            ok, frame, meta = source.read()
            if not ok:
                if meta.get("end"):
                    break
                time.sleep(0.002)
                continue
            seen.append((meta["seq"], int(frame[0, 0, 0])))
        source.close()
        self.assertGreaterEqual(len(seen), 5, seen)
        self.assertEqual(seen[0][1], 0, seen)
        self.assertEqual([seq for seq, _ in seen], list(range(1, len(seen) + 1)))
        self.assertEqual([value for _, value in seen], sorted(value for _, value in seen))
        with self.assertRaises(sources.SourceError):
            sources.VideoSource(self.dir / "missing.mp4").open()
        looped = sources.VideoSource(path, loop=True)
        looped.open()
        count, deadline = 0, time.monotonic() + 1.2
        while time.monotonic() < deadline:
            ok, _, meta = looped.read()
            if ok:
                count += 1
            else:
                self.assertNotIn("end", meta)
                time.sleep(0.002)
        looped.close()
        self.assertGreaterEqual(count, 9, count)

    def test_camera_hint_when_the_camera_is_closed(self):
        capture = fake_camera(False)
        with mock.patch.object(sources.cv2, "VideoCapture", return_value=capture):
            with self.assertRaises(sources.SourceError) as caught:
                sources.CameraSource(0).open()
        self.assertIn(CAMERA_HINT, str(caught.exception))
        capture.release.assert_called_once()
        self.assertEqual(sources.CameraSource(0).describe(), "摄像头 0")

    def test_camera_hands_out_only_the_newest_frame(self):
        counter = [0]

        def capture_read():
            counter[0] += 1
            time.sleep(0.004)
            return True, np.full((30, 40, 3), min(250, counter[0]), np.uint8)

        capture = fake_camera(True)
        capture.read.side_effect = capture_read
        with mock.patch.object(sources.cv2, "VideoCapture", return_value=capture):
            source = sources.CameraSource(1, 640, 480)
            source.open()
            time.sleep(0.12)
            ok, frame, meta = source.read()
            self.assertTrue(ok)
            self.assertGreaterEqual(meta["seq"], 3)
            self.assertEqual(int(frame[0, 0, 0]), min(250, meta["seq"]))
            time.sleep(0.05)
            newer = source.read()[2]["seq"]
            self.assertGreater(newer, meta["seq"])
            source.close()
            self.assertFalse(source.thread.is_alive())
        capture.release.assert_called_once()
        capture.set.assert_any_call(cv2.CAP_PROP_FRAME_WIDTH, 640)
        capture.set.assert_any_call(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    def test_camera_death_is_reported(self):
        capture = fake_camera(True)
        with mock.patch.object(sources.cv2, "VideoCapture", return_value=capture):
            source = sources.CameraSource()
            source.open()
            caught, deadline = None, time.monotonic() + 6
            while caught is None and time.monotonic() < deadline:
                try:
                    source.read()
                except sources.SourceError as exc:
                    caught = exc
                else:
                    time.sleep(0.01)
            source.close()
        self.assertIsNotNone(caught, "the dead camera was never reported")
        self.assertIn("画面读取失败", str(caught))
        capture.release.assert_called_once()

    def test_unitv2_protocol(self):
        device = mock.Mock()
        device.DeviceError = type("DeviceError", (Exception,), {})
        device.route_ready.return_value = False
        board = mock.Mock()
        board.camera = True
        jpeg = cv2.imencode(".jpg", np.full((72, 128, 3), 170, np.uint8))[1].tobytes()
        board.call.side_effect = [{"seq": 7, "jpeg": jpeg, "age": 12}, device.DeviceError("UnitV2 响应超时")]
        with mock.patch.dict(sys.modules, {"device": device}):
            with self.assertRaises(sources.SourceError) as caught:
                sources.UnitV2Source(board).open()
            self.assertIn("UnitV2", str(caught.exception))
            board.start.assert_not_called()
            device.route_ready.return_value = True
            source = sources.UnitV2Source(board)
            source.open()
            board.start.assert_called_once_with(True)
            ok, frame, meta = source.read()
            self.assertTrue(ok)
            self.assertEqual(frame.shape, (72, 128, 3))
            self.assertEqual(meta["seq"], 7)
            board.call.assert_called_with("preview", mode="auto", turns=0, after=-1, generation=1)
            with self.assertRaises(sources.SourceError) as caught:
                source.read()
            board.call.assert_called_with("preview", mode="auto", turns=0, after=7, generation=1)
            self.assertIn("超时", str(caught.exception))
            source.close()
            board.close.assert_called_once_with()

    def test_factory(self):
        self.assertEqual(sources.make_source("camera").index, 0)
        self.assertIsInstance(sources.make_source("camera:2", 320, 240), sources.CameraSource)
        self.assertEqual(sources.make_source("unitv2").name, "unitv2")
        self.assertEqual(sources.make_source("video:/tmp/x.mp4").path, Path("/tmp/x.mp4"))
        self.assertEqual(sources.make_source(str(self.dir)).name, "image")
        self.assertEqual(sources.make_source("/tmp/x.mp4").path, Path("/tmp/x.mp4"))
        with self.assertRaises(ValueError):
            sources.make_source("camera:x")


class WebUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = equations_live.Server(("127.0.0.1", 0), equations_live.Handler)
        cls.port = cls.httpd.server_address[1]
        cls.url = "http://127.0.0.1:%d/" % cls.port
        cls.shared = equations_live.Shared("test source", "mock", 2)
        cls.httpd.shared = cls.shared
        serve = cls.httpd.serve_forever
        cls.thread = threading.Thread(target=serve, kwargs={"poll_interval": 0.1}, daemon=True)
        cls.thread.start()
        frame = np.full((720, 1280, 3), 205, np.uint8)
        cv2.putText(frame, "3x+5=20", (500, 380), cv2.FONT_HERSHEY_SIMPLEX, 2.4, 30, 8, cv2.LINE_AA)
        box = [0.39, 0.47, 0.22, 0.08]
        quad = [[0.39, 0.47], [0.61, 0.47], [0.61, 0.55], [0.39, 0.55]]
        line = {"text": "3x+5=20", "normalized": "3x+5=20", "repaired": False, "quad": quad}
        line["score"] = 0.98
        line["box"] = box
        cls.result = {
            "found": True,
            "located": 1,
            "lines": [line],
            "kind": "equation",
            "solution": {"x": "5"},
            "answer": "x=5",
            "display": "x = 5",
            "steps": ["3x = 20 − 5", "x = 15 ÷ 3", "x = 5"],
            "issue": "",
            "repaired": False,
            "stable": True,
            "run": 2,
            "mode": "auto",
            "solver": True,
            "backend": "mock",
            "ms": 12.5,
        }
        note = "12.0 fps  12 ms  backend=mock"
        cls.shared.publish(equations_live.annotate(frame, cls.result, note), cls.result, 12.0, 1)

    @classmethod
    def tearDownClass(cls):
        with cls.shared.cv:
            cls.shared.closed = True
            cls.shared.cv.notify_all()
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(2)

    def get(self, path, headers=None, timeout=5):
        request = urllib.request.Request(self.url.rstrip("/") + path, headers=headers or {})
        return OPENER.open(request, timeout=timeout)

    def test_status_and_state(self):
        with self.get("/api/status") as response:
            self.assertEqual(response.status, 200)
            status = json.load(response)
        self.assertEqual(status["app"], "PaperMind equations")
        self.assertEqual(status["backend"], "mock")
        self.assertEqual(status["source"], "test source")
        self.assertEqual(status["frames"], 1)
        with self.get("/api/state") as response:
            self.assertEqual(response.headers["Content-Type"], "application/json; charset=utf-8")
            state = json.load(response)
        self.assertEqual(state["status"], "stable")
        self.assertEqual(state["statusText"], "稳定")
        self.assertEqual(state["display"], "x = 5")
        self.assertEqual(state["lines"][0]["normalized"], "3x+5=20")
        self.assertEqual(state["steps"], self.result["steps"])
        self.assertEqual(state["frames"], 1)
        self.assertEqual(state["fps"], 12.0)
        self.assertEqual(state["needed"], 2)
        self.assertEqual(state["source"], "test source")
        self.assertEqual(state["error"], "")

    def test_page_uses_a_nonce_allowed_by_the_csp(self):
        with self.get("/") as response:
            html = response.read().decode("utf8")
            headers = response.headers
            policy = headers["Content-Security-Policy"]
        self.assertIn("<title>PaperMind", html)
        self.assertNotIn("__NONCE__", html)
        nonce = re.search(r'<script nonce="([^"]+)"', html).group(1)
        self.assertIn("script-src 'nonce-%s'" % nonce, policy)
        self.assertIn("frame-ancestors 'none'", policy)
        for header in ("X-Content-Type-Options", "Referrer-Policy", "X-Frame-Options", "Cache-Control"):
            self.assertIn(header, headers)
        self.assertNotIn("http://", html.replace(self.url, ""))
        self.assertNotIn("https://", html)
        self.assertNotIn("<link", html)

    def test_stream_is_mjpeg(self):
        with self.get("/stream", timeout=5) as response:
            expected = "multipart/x-mixed-replace; boundary=frame"
            self.assertEqual(response.headers["Content-Type"], expected)
            self.assertEqual(response.headers["X-Frame-Options"], "DENY")
            data = response.read(4096)
        head = b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
        self.assertTrue(data.startswith(head), data[:60])
        self.assertIn(b"\xff\xd8\xff", data)

    def test_foreign_host_and_origin_are_rejected(self):
        foreign = [
            {"Host": "evil.example:%d" % self.port},
            {"Host": "127.0.0.1:1"},
            {"Origin": "http://evil.example"},
        ]
        for headers in foreign:
            with self.subTest(headers=headers), self.assertRaises(urllib.error.HTTPError) as caught:
                self.get("/api/state", headers)
            self.assertEqual(caught.exception.code, 403)
        with self.get("/api/state", {"Origin": "http://127.0.0.1:%d" % self.port}) as response:
            self.assertEqual(response.status, 200)
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.get("/nope")
        self.assertEqual(caught.exception.code, 404)
        with self.get("/favicon.ico") as response:
            self.assertEqual(response.status, 204)

    def test_annotate_draws_ascii_only(self):
        frame = np.full((120, 200, 3), 200, np.uint8)
        line = dict(self.result["lines"][0], normalized="3×x=20")
        image = equations_live.annotate(frame, dict(self.result, answer="x=−5", lines=[line]))
        self.assertEqual(image.shape, (120, 200, 3))
        self.assertLess(int(image.min()), 200)
        self.assertEqual(int(frame.min()), 200)
        self.assertEqual(equations_live.ascii("x=−5 ÷ ×"), "x=?5 ? ?")
        for status in ("stable", "reading", "none", "invalid"):
            self.assertIn(status, equations_live.STATUS_CN)
            self.assertIn(status, equations_live.STATUS_EN)
        found = dict(found=True, stable=True)
        self.assertEqual(equations_live.status_of(dict(found=False)), "none")
        self.assertEqual(equations_live.status_of(dict(found=True, stable=False)), "reading")
        self.assertEqual(equations_live.status_of(dict(found, solution=None)), "invalid")
        self.assertEqual(equations_live.status_of(dict(found, solution={"x": "1"})), "stable")
        gray = equations_live.annotate(frame[:, :, 0], dict(found=False, lines=[]))
        self.assertEqual(gray.shape, (120, 200, 3))

    def test_demo_test_and_home_pages(self):
        """/demo and /test are fixed; / is the test page, or the demo page once the server runs with --demo."""
        title = lambda html: re.search(r"<title>(.*?)</title>", html).group(1)  # noqa: E731
        test, demo = "PaperMind · 方程实时测试", "PaperMind · 手写算式实时演示"
        with self.get("/demo") as response:
            html = response.read().decode("utf8")
            headers = response.headers
            self.assertEqual(response.headers["Content-Type"], "text/html; charset=utf-8")
            nonce = re.search(r'<script nonce="([^"]+)"', html).group(1)
            self.assertIn("script-src 'nonce-%s'" % nonce, headers["Content-Security-Policy"])
            self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])
        self.assertEqual(title(html), demo)
        self.assertNotIn("__NONCE__", html)
        self.assertEqual(html.count("<script"), 1)  # the nonce allows this one script and no other
        self.assertNotIn("http://", html.replace("http://www.w3.org/2000/svg", ""))  # that is the SVG namespace, never fetched
        self.assertNotIn("https://", html)  # no external asset: self-contained, like the test page
        self.assertNotIn("<link", html)
        self.assertIn("<aside", html)  # the result panel
        for element in ("status", "answer", "kind", "lines", "steps", "backend", "source", "frames", "frame",
                        "fps", "ms", "issue", "run"):
            self.assertIn('id="%s"' % element, html)
            self.assertIn('id="%s"' % element, equations_live.PAGE)
        for href in ('href="/demo"', 'href="/test"', 'href="/report"'):
            self.assertIn(href, html)
        self.assertIn('id="fullscreen"', html)
        self.assertIn("requestFullscreen", html)
        for path in ("/", "/test"):
            with self.get(path) as response:
                self.assertEqual(title(response.read().decode("utf8")), test)
        self.httpd.home = "demo"
        try:
            for path, expected in (("/", demo), ("/test", test), ("/demo", demo)):
                with self.get(path) as response:
                    self.assertEqual(response.status, 200)
                    self.assertEqual(title(response.read().decode("utf8")), expected)
        finally:
            self.httpd.home = "test"

    def test_report_route(self):
        """/report is the slide show, served as generated; without it the page of every number, and
        without both a page that says how to generate them. /report/data is the page of every number."""
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "equations-report.html"
            show = Path(tmp) / "equations-showcase.html"
            with mock.patch.object(equations_live, "REPORT", report), \
                    mock.patch.object(equations_live, "SHOWCASE", show):
                # nothing generated yet: how to generate them
                with self.get("/report") as response:
                    fallback = response.read().decode("utf8")
                    headers = response.headers
                self.assertEqual((response.status, headers["Content-Type"]), (200, "text/html; charset=utf-8"))
                for text in ("tools/eq_showcase.py", "tools/eq_report.py", 'href="/demo"', 'href="/report/data"'):
                    self.assertIn(text, fallback)
                with self.get("/report/data") as response:
                    self.assertEqual(response.read().decode("utf8"), fallback)
                # only the page of every number: /report falls back to it
                body = "<!doctype html>\n<html><head><title>报告</title></head><body><p>86%</p></body></html>\n"
                report.write_bytes(body.encode("utf8"))
                for path in ("/report", "/report/data"):
                    with self.get(path) as response:
                        self.assertEqual(response.read(), body.encode("utf8"))
                        headers = response.headers
                    self.assertEqual((response.status, headers["Content-Type"]), (200, "text/html; charset=utf-8"))
                # the slide show too: each page at its own address
                slides = b"<!doctype html>\n<html><head><title>\xe5\xb1\x95\xe7\xa4\xba</title></head><body><section>a</section></body></html>\n"
                show.write_bytes(slides)
                for path, expected in (("/report", slides), ("/report/data", body.encode("utf8"))):
                    with self.get(path) as response:
                        self.assertEqual(response.read(), expected)
                        headers = response.headers
                for header in ("Content-Security-Policy", "X-Frame-Options", "X-Content-Type-Options",
                               "Referrer-Policy", "Cache-Control"):
                    self.assertIn(header, headers)
                self.assertEqual(headers["Content-Security-Policy"], self.security_policy())
                # A page with a script of its own: the nonce the CSP names allows exactly these.
                show.write_bytes(
                    b'<html><body><h1>r</h1><script>console.log(1)</script>\n'
                    b'<script type="module" src="x.js"></script><script nonce="kept">2</script>'
                    b"<script data-nonce='a'>3</script></body></html>"
                )
                with self.get("/report") as response:
                    served = response.read()
                    policy = response.headers["Content-Security-Policy"]
                nonce = re.search(rb'<script nonce="([^"]+)">console', served).group(1)
                self.assertEqual(
                    served,
                    b'<html><body><h1>r</h1><script nonce="' + nonce + b'">console.log(1)</script>\n'
                    b'<script type="module" src="x.js" nonce="' + nonce + b'"></script>'
                    b'<script nonce="kept">2</script><script data-nonce=\'a\' nonce="' + nonce + b'">3</script>'
                    b"</body></html>",
                )
                self.assertIn("script-src 'nonce-%s'" % nonce.decode(), policy)
                # The placeholder our own pages use works too.
                report.write_bytes(b"<html><body><p>r</p><script nonce=\"__NONCE__\">1</script></body></html>")
                with self.get("/report/data") as response:
                    served = response.read()
                    policy = response.headers["Content-Security-Policy"]
                nonce = re.search(rb'<script nonce="([^"]+)">1</script>', served).group(1)
                self.assertNotIn(b"__NONCE__", served)
                self.assertIn("script-src 'nonce-%s'" % nonce.decode(), policy)

    def security_policy(self):
        """The CSP of a response without a script of its own."""
        with self.get("/api/state") as response:
            return response.headers["Content-Security-Policy"]

    def test_nonce_scripts(self):
        nonce = b"abc"
        body = b"<p>a < script is not a tag</p><SCRIPT\n class=x>alert(1)</SCRIPT><script nonce='k'>y</script>"
        self.assertEqual(
            equations_live.nonce_scripts(body, nonce),
            b"<p>a < script is not a tag</p><SCRIPT\n class=x nonce=\"abc\">alert(1)</SCRIPT>"
            b'<script nonce=\'k\'>y</script>',
        )

    def test_demo_flag_and_startup_lines(self):
        parser = equations_live.build_parser()
        self.assertFalse(parser.parse_args(["--web"]).demo)
        self.assertTrue(parser.parse_args(["--demo"]).demo)
        self.assertIn("--demo", equations_live.__doc__)
        for page in ("/demo", "/test", "/report", "/report/data"):
            self.assertIn(page, equations_live.__doc__)
        lines = equations_live.startup_lines("http://127.0.0.1:8766", "demo")
        self.assertIn("http://127.0.0.1:8766/", lines[0])
        self.assertIn("演示", lines[0])
        self.assertIn("测试", equations_live.startup_lines("http://127.0.0.1:8766", "test")[0])
        for page, word in (("/demo", "演示"), ("/test", "测试"), ("/report", "展示页"), ("/report/data", "详细数据")):
            self.assertIn("http://127.0.0.1:8766" + page, lines[1])
            self.assertIn(word, lines[1])


@unittest.skipUnless(MANIFEST.is_file(), "probe pages are not available")
class LiveProgramTests(unittest.TestCase):
    def run_main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = equations_live.main(argv)
        records = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
        return code, records, err.getvalue()

    def test_headless_over_probe_pages(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "report.json"
            argv = ["--source", str(PROBE), "--headless", "--backend", MOCK, "--stable", "1"]
            code, records, err = self.run_main(argv + ["--max-frames", "6", "--report", str(report)])
            saved = json.loads(report.read_text(encoding="utf8"))
        self.assertEqual(code, 0, err)
        self.assertEqual(len(records), 7)
        summary = records[-1]
        self.assertTrue(summary["summary"])
        self.assertEqual((summary["frames"], summary["found"], summary["backend"]), (6, 6, "mock"))
        self.assertEqual(saved["summary"]["frames"], 6)
        self.assertEqual(len(saved["frames"]), 6)
        samples = {sample["file"]: sample for sample in probe()}
        for item in records[:-1]:
            sample = samples[item["name"]]
            well_formed(self, item)
            self.assertTrue(item["found"] and item["stable"])
            self.assertEqual([line["normalized"] for line in item["lines"]], sample["lines"])
            if item["kind"] != "unknown":
                self.assertEqual(item["answer"], sample["answer"])

    def test_loop_and_save_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv = ["--source", str(PROBE / "s0000.png"), "--headless", "--loop", "--backend", MOCK]
            code, records, err = self.run_main(argv + ["--max-frames", "3", "--save-dir", tmp])
            saved = sorted(path.name for path in Path(tmp).iterdir())
        self.assertEqual(code, 0, err)
        self.assertEqual(len(records), 4)
        self.assertEqual([item["stable"] for item in records[:-1]], [False, True, True])
        self.assertEqual(saved, ["frame_0001.jpg", "frame_0002.jpg", "frame_0003.jpg"])

    def test_camera_that_cannot_open_exits_with_the_hint(self):
        with mock.patch.object(sources.cv2, "VideoCapture", return_value=fake_camera(False)):
            code, records, err = self.run_main(["--source", "camera", "--headless", "--backend", MOCK])
        self.assertEqual((code, records), (2, []))
        self.assertIn(CAMERA_HINT, err)

    def test_missing_unitv2_and_bad_arguments(self):
        device = mock.Mock()
        device.route_ready.return_value = False
        with mock.patch.dict(sys.modules, {"device": device}):
            code, records, err = self.run_main(["--source", "unitv2", "--headless", "--backend", MOCK])
        self.assertEqual((code, records), (2, []))
        self.assertIn("UnitV2", err)
        missing = ImportError("没有可用的 OCR 后端：easyocr（缺少依赖）")
        with mock.patch.object(equations_live, "make_ocr", side_effect=missing):
            argv = ["--source", str(PROBE), "--headless", "--backend", "auto"]
            code, records, err = self.run_main(argv)
        self.assertEqual((code, records), (2, []))
        self.assertIn("OCR 后端不可用", err)
        code, records, err = self.run_main(["--source", "camera:x", "--headless", "--backend", MOCK])
        self.assertEqual((code, records), (2, []))
        self.assertTrue(err.strip())
        code, _, err = self.run_main(["--window", "--headless"])
        self.assertEqual(code, 2)
        self.assertEqual(self.run_main(["--web", "--window"])[0], 2)
        self.assertEqual(self.run_main(["--web", "--headless"])[0], 2)

    def test_hold_repeats_each_image(self):
        """--hold keeps every image for several frames, like a camera on the same page."""
        argv = ["--source", str(PROBE / "s0000.png"), "--headless", "--backend", MOCK]
        code, records, err = self.run_main(argv + ["--hold", "3"])
        self.assertEqual(code, 0, err)
        self.assertEqual([item["stable"] for item in records[:-1]], [False, True, True])
        self.assertEqual([item["name"] for item in records[:-1]], ["s0000.png"] * 3)
        self.assertEqual([item["seq"] for item in records[:-1]], [1, 2, 3])
        self.assertTrue(all(item["timing"]["total"] > 0 for item in records[:-1]))
        self.assertIsNone(records[0]["lines"][0]["raw"])
        parser = equations_live.build_parser()
        self.assertEqual((parser.parse_args([]).hold, parser.parse_args([]).threads), (1, 2))
        self.assertFalse(parser.parse_args(["--web"]).window or parser.parse_args(["--web"]).headless)

    def test_native_stdout_logs_stay_off_the_json_lines(self):
        """A native library writing to fd 1 (OpenCV's camera backends do) must not get between
        the JSON lines: fd 1 goes to stderr, Python's prints keep the real stdout."""
        script = (
            "import os, sys; sys.path.insert(0, %r); import equations_live as live; "
            "live.isolate_stdout(); os.write(1, b'native log\\n'); print('{\"frame\": 1}', flush=True)"
        ) % (str(ROOT),)
        run = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, timeout=60, cwd=str(ROOT)
        )
        self.assertEqual((run.returncode, run.stdout), (0, '{"frame": 1}\n'), run.stderr[-400:])
        self.assertEqual(run.stderr.strip().splitlines()[-1:], ["native log"])
        # not the process's own stdout (a test or a wrapper captured it): left alone
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            equations_live.isolate_stdout()
            print("still captured")
        self.assertEqual(buffer.getvalue(), "still captured\n")

    def test_backend_resolution(self):
        args = equations_live.build_parser().parse_args(["--source", str(PROBE)])
        with mock.patch.dict("os.environ", {"PAPERMIND_EQUATION_OCR": "mock"}):
            self.assertEqual(equations_live.resolve_backend(args), MOCK)
        args.backend = MOCK
        self.assertEqual(equations_live.resolve_backend(args), MOCK)
        args.backend, args.source = None, "/nonexistent"
        with mock.patch.dict("os.environ", {"PAPERMIND_EQUATION_OCR": "paddle"}):
            self.assertEqual(equations_live.resolve_backend(args), "paddle")
        missing = Path("/nonexistent/manifest.json")
        with mock.patch.dict("os.environ", {"PAPERMIND_EQUATION_OCR": "mock"}):
            with mock.patch.object(equations_live, "DEFAULT_MANIFEST", missing):
                with self.assertRaises(ImportError):
                    equations_live.resolve_backend(args)
        with mock.patch.dict("os.environ", {}):
            self.assertEqual(equations_live.resolve_backend(args), "auto")

    def test_web_mode_pages(self):
        """--web: what / serves follows --demo, every address is printed, /test and /report answer."""
        real = equations_live.Server.serve_forever
        test, demo = "PaperMind · 方程实时测试", "PaperMind · 手写算式实时演示"
        for extra, home in (([], test), (["--demo"], demo)):
            titles = {}

            def serve(httpd, **kwargs):
                worker = threading.Thread(target=real, args=(httpd,), kwargs=kwargs, daemon=True)
                worker.start()
                base = "http://127.0.0.1:%d" % httpd.server_port
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                try:
                    for path in ("/", "/demo", "/test", "/report", "/report/data", "/api/state"):
                        with opener.open(base + path, timeout=10) as response:
                            body = response.read().decode("utf8")
                            found = re.search(r"<title>(.*?)</title>", body)
                            titles[path] = found.group(1) if found else "status %d" % response.status
                finally:
                    httpd.shutdown()
                raise KeyboardInterrupt  # ends run_web's serve loop

            out = io.StringIO()
            argv = ["--source", str(PROBE / "s0000.png"), "--backend", MOCK, "--web", "--port", "0"] + extra
            missing = Path("/nonexistent/equations-report.html")
            absent = Path("/nonexistent/equations-showcase.html")
            with mock.patch.object(equations_live.Server, "serve_forever", serve), \
                    mock.patch.object(equations_live, "REPORT", missing), \
                    mock.patch.object(equations_live, "SHOWCASE", absent), contextlib.redirect_stdout(out):
                code = equations_live.main(argv)
            self.assertEqual(code, 0, out.getvalue())
            self.assertEqual((titles["/"], titles["/demo"], titles["/test"]), (home, demo, test))
            how_to = "PaperMind · 展示页和详细数据"  # nothing generated: the page that says how to
            self.assertEqual((titles["/report"], titles["/report/data"]), (how_to, how_to))
            self.assertEqual(titles["/api/state"], "status 200")
            printed = out.getvalue()
            self.assertIn("http://127.0.0.1:", printed)
            for word in ("演示", "测试", "展示页", "详细数据", "/demo", "/test", "/report", "/report/data", "按 Ctrl+C 停止"):
                self.assertIn(word, printed)
            self.assertIn("演示页" if extra else "测试页", printed)

    def test_smoke_script(self):
        script = str(ROOT / "tests" / "equations_live_smoke.py")
        command = [sys.executable, script, "12"]
        run = subprocess.run(command, capture_output=True, text=True, timeout=300, cwd=str(ROOT))
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("12/12", run.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
