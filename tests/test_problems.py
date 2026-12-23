"""Offline tests for long digits, provisional calculations and page layouts."""

import base64
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from papermind.free import FreeReader, assessed, find_strip
from problem_samples import DEMO, simulated, long_tail, spaced_pair
from check_board import problem_checks
import app


class ProblemsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.reader = FreeReader()

    def test_tall_digit_positions(self):
        for text in ("23*19", "9*12", "19*9", "123-9", "99+77", "99-77=22"):
            for angle in (0, 6, -6, 12, -12):
                with self.subTest(text=text, angle=angle):
                    row = self.reader.detect(long_tail(text, angle))
                    self.assertEqual(row.get("text"), text)
                    self.assertTrue(row["outcome"])
                    if text == "23*19":
                        self.assertEqual(row["outcome"]["result"], "437")

    def test_trial_for_valid_expression(self):
        for text, mode, correct in [
            ("23*19", "auto", None),
            ("23*19=437", "auto", True),
            ("23*19=438", "check", False),
        ]:
            obj = assessed(text, mode, [2, 4])
            self.assertTrue(obj["provisional"])
            self.assertEqual(obj["outcome"]["result"], "437")
            self.assertIs(obj["outcome"]["correct"], correct)
            self.assertEqual(obj["uncertain"], [2, 4])

    def test_trial_does_not_bypass_arithmetic_errors(self):
        for text in ("23*", "7/0", "7++1", "928", "8*3==24"):
            row = assessed(text, warnings=[0])
            self.assertIsNone(row["outcome"])
            self.assertFalse(row["provisional"])
            self.assertTrue(row["issue"])

    def test_two_columns_are_read_across(self):
        for angle in (0, 5, -5, 12, -12, 16, -16):
            with self.subTest(angle=angle):
                obj = self.reader.detect(simulated(DEMO, angle))
                self.assertEqual([row["text"] for row in obj["lines"]], [x[0] for x in DEMO])
                self.assertEqual(
                    [row["outcome"]["result"] for row in obj["lines"]], ["437", "9", "14", "16"]
                )
                self.assertTrue(obj["lines"][1]["outcome"]["correct"])
                self.assertFalse(obj["lines"][3]["outcome"]["correct"])
                self.assertEqual(obj["text"], obj["lines"][0]["text"])
                for row in obj["lines"]:
                    self.assertNotIn("lines", row)
                    x, y, w, h = row["box"]
                    self.assertTrue(0 <= x < x + w <= 1.0001 and 0 <= y < y + h <= 1.0001)
                self.assertLess(len(base64.b64encode(json.dumps(obj).encode())), 7600)

    def test_identical_text_remains_two_problems(self):
        rows = [("9+9", 563, 258, 73), ("9+9", 563, 437, 73)]
        obj = self.reader.detect(simulated(rows))
        self.assertEqual([r["text"] for r in obj["lines"]], ["9+9", "9+9"])
        self.assertNotEqual(*(r["box"] for r in obj["lines"]))

    def test_photo_pad_and_board_inputs(self):
        for digital in (True, False):
            rows = [("12+7", 298, 135, 60), ("36/4=9", 901, 145, 59), ("7+9=14", 342, 327, 55)]
            image = simulated(rows, digital=digital, size=(1200, 400))
            encoded = base64.b64encode(cv2.imencode(".png", image)[1]).decode()
            dest = "/api/pad" if digital else "/api/photo"
            obj = app.process(dest, dict(image=encoded, mode="auto"))
            self.assertEqual([r["text"] for r in obj["lines"]], [x[0] for x in rows])
            self.assertEqual([r["outcome"]["correct"] for r in obj["lines"]], [None, True, False])

    def test_one_error_does_not_hide_other_rows(self):
        obj = self.reader.detect(simulated([("12/0", 610, 237, 74), ("9+7", 610, 463, 74)]))
        self.assertEqual(len(obj["lines"]), 2)
        self.assertIn("除数", obj["lines"][0]["issue"])
        self.assertIsNone(obj["lines"][0]["outcome"])
        self.assertEqual(obj["lines"][1]["outcome"]["result"], "16")

    def test_compact_pairs_vs_continuous_expressions(self):
        for seed in range(5):
            for gap in (0.32, 1.0):
                truth, photo, _ = spaced_pair("aligned", gap, seed)
                obj = self.reader.detect(photo)
                rows = obj.get("lines", [obj])
                self.assertEqual([r["text"] for r in rows], truth)
                self.assertTrue(all(r.get("outcome") for r in rows))
                if len(truth) > 1:
                    self.assertLess(rows[0]["box"][0], rows[1]["box"][0])
                    self.assertTrue(all(len(r["scores"]) == len(r["text"]) for r in rows))

    def test_board_suite_without_hardware(self):
        def local_call(op, ink, mode):
            self.assertEqual(op, "photo")
            img = cv2.imdecode(np.frombuffer(base64.b64decode(ink), np.uint8), 0)
            return self.reader.detect(img, mode)

        report = problem_checks(SimpleNamespace(call=local_call))
        self.assertEqual(report["total"], 22)
        self.assertEqual(report["passed"], 22)


if __name__ == "__main__":
    unittest.main(verbosity=2)
