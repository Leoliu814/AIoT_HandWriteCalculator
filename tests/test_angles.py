"""Camera OCR tests with generated ink only. No board, network or MNIST download."""

import base64
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from papermind.free import FreeReader, columns, find_strip
from papermind.recheck import upper_shape, straight_cross
from plain_samples import tilted_line
from tools.check_board import angles


def photo(text, angle, narrow):
    frame = tilted_line(text, angle, narrow)
    return cv2.imdecode(cv2.imencode(".jpg", frame, [1, 92])[1], 0)


class AngleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.reader = FreeReader()

    def test_open_nine_and_seven(self):
        for narrow, head in ((True, "hook"), (False, "loop")):
            _, crop, _, _ = find_strip(photo("7+9", 0, narrow))
            shapes = [p for _, _, p in columns(crop)]
            self.assertEqual(len(shapes), 3)
            self.assertEqual(upper_shape(shapes[0]), "bar")
            self.assertTrue(straight_cross(shapes[1]))
            self.assertEqual(upper_shape(shapes[2]), head)

    def test_short_expression_roll(self):
        for angle in (0, 3, -3, 8, -8, 16, -16, 25, -25, 33, -33):
            for expr in ("7+9", "9+7"):
                with self.subTest(angle=angle, expr=expr):
                    row = self.reader.detect(photo(expr, angle, True))
                    self.assertEqual(row.get("text"), expr)
                    self.assertEqual(row["outcome"]["result"], "16")
                    self.assertAlmostEqual(row["tilt"], -angle, delta=3.5)

    def test_swapped_order_and_double_digits(self):
        for angle in (0, 5, -5, 12, -12, 25, -25, 33, -33):
            for expr, expected, narrow in (
                ("97+79", "176", True),
                ("79-97", "-18", False),
                ("77+99", "176", True),
            ):
                with self.subTest(angle=angle, expr=expr):
                    row = self.reader.detect(photo(expr, angle, narrow))
                    self.assertEqual(row.get("text"), expr)
                    self.assertEqual(row["outcome"]["result"], expected)

    def test_wrong_answers_remain_wrong(self):
        for angle in (0, 5, -5, 33, -33):
            for text, correct in (("77+99=177", False), ("9+7=16", True), ("7+9=14", False)):
                with self.subTest(angle=angle, text=text):
                    row = self.reader.detect(photo(text, angle, True))
                    self.assertEqual(row.get("text"), text)
                    self.assertIs(row["outcome"]["correct"], correct)

    def test_cutoff_ends_do_not_form_a_shorter_sum(self):
        frame = tilted_line("97+79", 0, True)
        cols = np.flatnonzero(np.any(frame < 150, axis=0))
        runs = np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1)
        left, right = (int(np.median(run)) for run in (runs[0], runs[-1]))
        for crop in (frame[:, left:], frame[:, :right]):
            row = self.reader.detect(crop)
            self.assertFalse(row.get("outcome"))
            self.assertIn("完整入镜", row.get("issue", ""))

    def test_confident_front_skips_secondary_net(self):
        # A clear seven with no loop must keep the original path.
        strip, crop, _, _ = find_strip(photo("7+7", 0, True))
        raw = [(i * 19, char, 0.999) for i, char in enumerate("7+7")]
        with patch.object(self.reader.review.net, "probabilities") as review:
            row = self.reader._combine(raw, crop, strip, "auto", 0.0, {})
            review.assert_not_called()
        self.assertEqual(row["text"], "7+7")
        self.assertEqual(row["outcome"]["result"], "14")

    def test_crossing_four_at_the_start_is_not_an_operator(self):
        # Simulate a weak CTC proposal. Even when two strokes form a cross,
        # a leading four should get a chance to pass the digit classifier.
        strip, crop, _, tilt = find_strip(photo("49-35", 16, False))
        raw = [(i * 19, c, 0.75 if i == 0 else 0.999) for i, c in enumerate("+9-35")]
        with patch("papermind.free.straight_cross", return_value=True) as cross:
            row = self.reader._combine(raw, crop, strip, "auto", tilt, {})
            cross.assert_not_called()
        self.assertEqual(row["text"], "49-35")
        self.assertEqual(row["outcome"]["result"], "14")

    def test_same_jpegs_as_hardware_suite_on_local_reader(self):
        # Replay the board suite locally without opening a device or socket.
        def local_call(op, ink, mode):
            self.assertEqual(op, "photo")
            data = np.frombuffer(base64.b64decode(ink, validate=True), dtype=np.uint8)
            return self.reader.detect(cv2.imdecode(data, 0), mode)

        report = angles(SimpleNamespace(call=local_call))
        self.assertEqual(report["total"], 27)
        self.assertEqual(report["passed"], report["total"])

    def test_no_glyph_edits_without_aligned_segments(self):
        tokens = list("77+9")
        scores = [0.55, 0.80, 0.99, 0.96]
        flags = {0, 1}
        _, crop, _, _ = find_strip(photo("7+9", -5, True))
        self.reader.review.refine(
            tokens, scores, flags, columns(crop), 5.0, self.reader.glyph, crop, {}
        )
        self.assertEqual("".join(tokens), "77+9")
        self.assertEqual(flags, {0, 1})


if __name__ == "__main__":
    unittest.main(verbosity=2)
