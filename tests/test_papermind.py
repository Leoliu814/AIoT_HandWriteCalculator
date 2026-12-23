"""Standalone tests. No internet, camera, pairing or printed layout required."""

import base64
from fractions import Fraction
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from papermind.arithmetic import solve, evaluate, InputError
from papermind.free import FreeReader, assessed, find_strip
from papermind.sequence import LineNet
import plain_samples as ps
import app


def pad(text, seed=146):
    ink = ps.line(text, np.random.default_rng(seed), size=72)
    return cv2.copyMakeBorder(255 - ink, 26, 26, 53, 53, cv2.BORDER_CONSTANT, value=255)


def payload(img):
    return base64.b64encode(cv2.imencode(".png", img)[1]).decode()


class ArithmeticTests(unittest.TestCase):
    def test_precedence(self):
        self.assertEqual(solve("128+36×2"), 200)
        self.assertEqual(solve("24÷3×2"), 16)
        self.assertEqual(solve("6-3+1"), 4)
        self.assertEqual(solve("-9+2*3"), -3)

    def test_long(self):
        self.assertEqual(solve("123456789-12345678"), 111111111)
        self.assertEqual(solve("1000000000000-7"), 999999999993)
        with self.assertRaises(InputError):
            solve("1" * 19)

    def test_fraction(self):
        self.assertEqual(solve("7/3"), Fraction(7, 3))
        self.assertEqual(evaluate("7÷3")["result"], "7/3")
        self.assertEqual(evaluate("7÷3")["approx"], "≈ 2.333333")
        self.assertEqual(evaluate("-1/4")["result"], "-0.25")
        self.assertEqual(solve("1/3*3"), 1)

    def test_illegal(self):
        for s in (
            "",
            "a",
            "1+",
            "1--2",
            "12 1",
            "2(3)",
            "//",
            "*6",
            "1/0",
            "12/00",
            "1.5",
            "2**3",
            "__import__('os')",
            "1−−7",
            None,
        ):
            with self.subTest(s=s), self.assertRaises(InputError):
                solve(s)

    def test_answer(self):
        self.assertTrue(evaluate("36÷4", "09", "check")["correct"])
        self.assertFalse(evaluate("12×8", "86", "check")["correct"])
        self.assertTrue(evaluate("3-7", "-4", "check")["correct"])
        self.assertIsNone(evaluate("9*9", "87")["correct"])
        for expr, ans in [("1/3", "1"), ("4+8", ""), ("1+2", "2+1"), ("1+2", "1000000000000")]:
            with self.assertRaises(InputError):
                evaluate(expr, ans, "check")

    def test_auto(self):
        self.assertEqual(assessed("12+7")["outcome"]["result"], "19")
        self.assertEqual(assessed("12+7=")["outcome"]["result"], "19")
        self.assertTrue(assessed("12+7=19")["outcome"]["correct"])
        self.assertFalse(assessed("12+7=9")["outcome"]["correct"])
        self.assertTrue(assessed("3-12=-9")["outcome"]["correct"])
        self.assertIsNone(assessed("12+7==19")["outcome"])
        self.assertIsNone(assessed("12")["outcome"])
        self.assertIsNone(assessed("6/0")["outcome"])
        tentative = assessed("12+7", warnings=[2])
        self.assertEqual(tentative["outcome"]["result"], "19")
        self.assertTrue(tentative["provisional"])
        self.assertEqual(tentative["uncertain"], [2])
        self.assertIsNone(assessed("12/0", warnings=[1])["outcome"])


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.reader = FreeReader()

    def test_unmarked_examples(self):
        for key, text in ps.EXAMPLES.items():
            with self.subTest(key=key):
                frame = cv2.imdecode(
                    np.fromfile(str(ROOT / "assets" / ("plain-" + key + ".jpg")), np.uint8), 1
                )
                data = self.reader.detect(frame)
                self.assertEqual(data.get("text"), text)
                self.assertTrue(data["outcome"])
                self.assertNotIn("corners", data)
                self.assertNotIn("cells", data)

    def test_scattered_position(self):
        for x, y in ((4, 10), (410, 30), (170, 220), (32, 327)):
            im = pad("12+7", 1)
            page = np.full((560, 960), 244, np.uint8)
            page[y : y + len(im), x : x + im.shape[1]] = im
            with self.subTest(x=x, y=y):
                self.assertEqual(self.reader.detect(page).get("text"), "12+7")

    def test_light_and_rotation(self):
        for seed in range(5):
            im = ps.photo("12+7=19", seed, angle=seed * 7 - 14, border=seed % 2 == 0, size=55)
            with self.subTest(seed=seed):
                obj = self.reader.detect(im)
                self.assertEqual(obj.get("text"), "12+7=19")
                self.assertTrue(obj["outcome"]["correct"])

    def test_close_crop(self):
        for text in (
            "1+1",
            "12+7",
            "37/3",
            "13+4/8",
            "1000-1=999",
            "8/2=4",
            "5*5",
            "9/3",
            "23+7=30",
        ):
            im = ps.line(text, np.random.default_rng(148))
            x, y, w, h = cv2.boundingRect(im)
            for m in (4, 14, 32):
                page = cv2.copyMakeBorder(
                    255 - im[y : y + h, x : x + w], m, m, m, m, cv2.BORDER_CONSTANT, value=255
                )
                with self.subTest(text=text, m=m):
                    self.assertEqual(self.reader.detect(page).get("text"), text)

    def test_spacing(self):
        for gap in (0.12, 0.26, 0.5, 0.91):
            photo = ps.photo("12-7", seed=3, angle=0, size=70, border=False, gap=gap)
            with self.subTest(gap=gap):
                self.assertEqual(self.reader.detect(photo).get("text"), "12-7")

    def test_negative_frames(self):
        rng = np.random.default_rng(27)
        empty = np.full((450, 620), 224, np.uint8)
        frames = [
            empty,
            0 * empty,
            np.clip(empty + rng.normal(0, 2, empty.shape), 0, 255).astype(np.uint8),
        ]
        frame = empty.copy()
        cv2.rectangle(frame, (35, 70), (550, 380), 0, 3)
        frames.append(frame)
        for y in range(30, 443, 30):
            cv2.line(empty, (4, y), (600, y), 21, 2)
        for im in frames:
            self.assertFalse(self.reader.detect(im).get("outcome"))

    def test_tiny(self):
        img = np.full((366, 620), 243, np.uint8)
        cv2.putText(img, "18-2", (212, 142), 0, 0.41, 43, 1, cv2.LINE_AA)
        self.assertFalse(self.reader.detect(img).get("outcome"))

    def test_direct_pad(self):
        buf = np.full((224, 896), 255, np.uint8)
        for i, ch in enumerate("12-7"):
            for stroke in ps.SHAPES[ch]:
                cv2.polylines(buf, [np.int32(stroke) + [i * 112, 0]], False, 0, 7, cv2.LINE_AA)
        data = app.process("/api/pad", {"image": payload(buf)})
        self.assertEqual(data["outcome"]["result"], "5")
        cv2.line(buf, (279, 25), (279, 85), 0, 7)
        self.assertEqual(
            app.process("/api/pad", {"image": payload(buf)})["outcome"]["result"], "19"
        )

    def test_manual(self):
        self.assertTrue(app.process("/api/review", dict(text="36÷4=9"))["outcome"]["correct"])
        self.assertFalse(app.process("/api/review", dict(text="12x8=86"))["outcome"]["correct"])
        self.assertEqual(
            app.process("/api/review", dict(text="9-2=", mode="calculate"))["outcome"]["result"],
            "7",
        )

    def test_rotate_photo(self):
        img = ps.photo("12+7", seed=4)
        for k in range(4):
            data = app.process("/api/photo", dict(image=payload(np.rot90(img, k)), turns=k))
            self.assertEqual(data["text"], "12+7")

    def test_api_rejects_bad_input(self):
        for obj in [{"image": ""}, {"image": "%%%%"}, {"mode": "bad"}, {"image": 1}, {"turns": 9}]:
            with self.assertRaises(ValueError):
                app.process("/api/photo", obj)
        with self.assertRaises(ValueError):
            app.process("/api/review", {"text": "2**a"})
        with self.assertRaises(ValueError):
            app.process("/api/pad", {"image": payload(np.zeros((1024, 900), np.uint8))})

    def test_read_on_paper_without_edges(self):
        im = pad("6+7=")
        out = self.reader.detect(im)
        self.assertEqual(out.get("text"), "6+7=")
        self.assertEqual(out["outcome"]["result"], "13")

    def test_single_digit_no_result(self):
        self.assertIsNone(self.reader.detect(pad("7")).get("outcome"))

    def test_division_and_one(self):
        for text in ("18/2=9", "7/7=1", "2/1", "7/3", "10/2-3"):
            for slash in (True, False):
                with self.subTest(text=text, slash=slash):
                    im = ps.photo(text, seed=192, angle=-8, border=False, slash=slash)
                    obj = self.reader.detect(im)
                    self.assertEqual(obj["text"], text)
                    self.assertTrue(obj["outcome"])

    def test_ruled_notebook(self):
        for text in ("-7+2", "12-7=5", "12-7=9", "3-12=-9", "12*8=86"):
            for angle in (-4, 4):
                with self.subTest(text=text, angle=angle):
                    im = ps.photo(
                        text, seed=193 if angle < 0 else 195, angle=angle, border=False, rules=True
                    )
                    obj = self.reader.detect(im)
                    self.assertEqual(obj["text"], text)
                    self.assertTrue(obj["outcome"])

    def test_unreliable_digit_still_calculates(self):
        from unittest.mock import patch
        from papermind.model import SYMBOLS

        strip, crop, _, _ = find_strip(pad("12+7"))
        raw = [(i * 23, ch, 0.91 if i == 3 else 1.0) for i, ch in enumerate("12+7")]
        prob = np.zeros((1, len(SYMBOLS)))
        prob[0, SYMBOLS.index("9")] = 0.85
        prob[0, SYMBOLS.index("7")] = 0.15
        with patch.object(self.reader.glyph, "probabilities", return_value=prob):
            obj = self.reader._combine(raw, crop, strip, "auto")
        self.assertIn(3, obj["uncertain"])
        self.assertTrue(obj["provisional"])
        self.assertEqual(obj["outcome"]["result"], "19")

    def test_frame_without_page_edges(self):
        from edge import read_cam
        from unittest.mock import Mock

        frames = Mock()
        plain = ps.photo("12+7=19", seed=194, angle=0, border=False, resolution=(1280, 720))
        frames.get.return_value = cv2.cvtColor(plain, cv2.COLOR_GRAY2BGR)
        data = read_cam(self.reader, frames, "auto")
        self.assertTrue(data["outcome"]["correct"])
        self.assertEqual(data["size"], [1280, 720])
        decoded = np.frombuffer(base64.b64decode(data["image"]), np.uint8)
        self.assertEqual(cv2.imdecode(decoded, 0).shape, (432, 768))

    def test_repeats(self):
        for text in ("11+11", "22+22", "100+11"):
            with self.subTest(text=text):
                self.assertEqual(self.reader.detect(pad(text)).get("text"), text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
