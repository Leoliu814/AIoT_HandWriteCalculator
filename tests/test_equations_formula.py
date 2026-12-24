"""The handwritten-formula backend without its model: LaTeX to a line, and the second read of
the end of a long line (backend_formula). The model is a stand-in that answers by image width.
"""

import unittest
from unittest import mock

import numpy as np

from papermind.equations import backend_formula as bf


class Fake:
    """What FormulaRecognition.predict answers: one {"res": {"rec_formula": …}} per image.

    The first call is the lines themselves, every later call the right halves: `tail` then.
    """

    def __init__(self, lines="", tail=""):
        self.lines, self.tail, self.widths, self.calls = lines, tail, [], 0

    def predict(self, input):
        self.calls += 1
        self.widths += [image.shape[1] for image in input]
        return [{"res": {"rec_formula": self.lines if self.calls == 1 else self.tail}} for _ in input]


def page(width, height, blocks):
    """White image with black columns: blocks of (start, end) are ink."""
    image = np.full((height, width), 255, np.uint8)
    for start, end in blocks:
        image[:, start:end] = 0
    return image


LONG_LINE = page(600, 40, [(40, 120), (160, 240), (280, 300), (370, 560)])  # widest gap 300..370
WHOLE = "4^{3}+16\\times5-8="


def reader(table, default):
    """A FormulaOCR whose model is the stand-in. Built past __init__, which wants paddleocr."""
    ocr = bf.FormulaOCR.__new__(bf.FormulaOCR)
    ocr.pad, ocr.flat, ocr.stretch = 0.5, False, True
    ocr._loaded = Fake(table, default)
    return ocr


class ToLine(unittest.TestCase):
    def test_latex_as_line(self):
        for latex, text in (
            ("x^{2}+3x-5=7", "x^2+3x-5=7"),
            ("4^{3}+16\\times5-8=", "4^3+16*5-8="),
            ("12+5+8\\div 4-3.2=", "12+5+8/4-3.2="),
            ("f(7)=", "f(7)="),
            ("x=\\frac{3}{4}", "x=(3)/(4)"),
            ("", ""),
        ):
            with self.subTest(latex=latex):
                self.assertEqual(bf.to_line(latex), text)

    def test_outside_the_grammar_is_nothing(self):
        for latex in ("\\sqrt{2}+x=7", "x_1=2", "a+b=3", "\\pi=3", "x\\neq2"):
            with self.subTest(latex=latex):
                self.assertEqual(bf.to_line(latex), "")
        self.assertEqual(bf.to_line("\\frac{3}{4}"), "(3)/(4)")  # known characters only
        self.assertEqual(bf.to_line("y=2x"), "y=2x")


class TailCrop(unittest.TestCase):
    def test_cut_in_the_widest_blank_column_of_the_middle(self):
        part = bf.tail_crop(LONG_LINE)
        self.assertEqual(part.shape, (40, 265))  # cut at the centre of 300..370
        self.assertTrue(part[:, :35].min() == 255)  # the gap, on the left of the part

    def test_no_wide_gap_the_middle_of_the_line(self):
        image = page(600, 40, [(0, 300), (305, 330), (335, 600)])  # gaps of 5 px
        self.assertEqual(bf.tail_crop(image).shape, (40, 300))

    def test_a_short_line_has_no_tail_to_reread(self):
        self.assertIsNone(bf.tail_crop(page(199, 40, [(0, 100)])))
        self.assertIsNone(bf.tail_crop(page(100, 40, [(0, 100)])))

    def test_a_colour_crop(self):
        image = np.stack([LONG_LINE] * 3, axis=2)
        self.assertEqual(bf.tail_crop(bf._gray(image)).shape, (40, 265))


class ReadLines(unittest.TestCase):
    def test_a_digit_after_the_last_equals_is_dropped_when_the_end_reads_bare(self):
        ocr = reader("4^{3}+16\\times5-8=7", "5-8=")
        result = ocr.read_lines([LONG_LINE])[0]
        self.assertEqual(result["text"], "4^3+16*5-8=")
        self.assertEqual(result["raw"], "4^{3}+16\\times5-8=7")
        self.assertEqual(result["tail"], "5-8=")
        self.assertTrue(result["repaired"])
        self.assertEqual(result["note"], bf.TAIL_NOTE)
        self.assertEqual(result["score"], 1.0)
        self.assertEqual(len(ocr._loaded.widths), 2)  # the line, then its right half
        self.assertLess(ocr._loaded.widths[1], ocr._loaded.widths[0])
        self.assertGreater(result["ms"], 0)

    def test_the_end_reads_the_digit_too_then_it_stays(self):
        ocr = reader("4^{3}+16\\times5-8=7", "5-8=7")
        result = ocr.read_lines([LONG_LINE])[0]
        self.assertEqual(result["text"], "4^3+16*5-8=7")
        self.assertEqual(result["tail"], "5-8=7")
        self.assertNotIn("repaired", result)

    def test_the_end_reads_as_nothing_then_it_stays(self):
        for tail in ("", "\\sqrt{2}"):
            with self.subTest(tail=tail):
                result = reader("4^{3}+16\\times5-8=7", tail).read_lines([LONG_LINE])[0]
                self.assertEqual(result["text"], "4^3+16*5-8=7")
                self.assertEqual(result["tail"], tail)
                self.assertNotIn("repaired", result)

    def test_an_equation_whose_answer_is_one_digit_is_reread_and_kept(self):
        ocr = reader("x^{2}+3x-5=7", "3x-5=7")
        result = ocr.read_lines([LONG_LINE])[0]
        self.assertEqual(result["text"], "x^2+3x-5=7")
        self.assertEqual(len(ocr._loaded.widths), 2)

    def test_two_digits_after_the_equals(self):
        ocr = reader("x+10=14", "10=14")
        self.assertEqual(ocr.read_lines([LONG_LINE])[0]["text"], "x+10=14")
        ocr = reader("x+10=14", "10=")
        self.assertEqual(ocr.read_lines([LONG_LINE])[0]["text"], "x+10=")

    def test_nothing_after_the_equals_no_second_read(self):
        ocr = reader("12+5+814-3.2=", "ought not be asked")
        self.assertEqual(ocr.read_lines([LONG_LINE])[0]["text"], "12+5+814-3.2=")
        self.assertEqual(len(ocr._loaded.widths), 1)

    def test_a_short_line_is_not_reread(self):
        ocr = reader("x=7", "ought not be asked")
        result = ocr.read_lines([page(300, 80, [(0, 100), (150, 200)])])[0]
        self.assertEqual(result["text"], "x=7")
        self.assertEqual(len(ocr._loaded.widths), 1)

    def test_empty_and_missing_lines(self):
        ocr = reader("4^{3}+16\\times5-8=7", "5-8=")
        nothing, gone, line = ocr.read_lines([None, np.zeros((0, 0), np.uint8), LONG_LINE])
        self.assertEqual(dict(nothing), {"text": "", "score": 0.0, "ms": 0.0})
        self.assertEqual(dict(gone), dict(nothing))
        self.assertEqual(line["text"], "4^3+16*5-8=")
        self.assertEqual(len(ocr._loaded.widths), 2)

    def test_several_lines_in_order(self):
        ocr = reader("x^{2}+3x-5=7", "3x-5=7")
        results = ocr.read_lines([LONG_LINE, page(300, 80, [(0, 100)]), LONG_LINE[:, ::-1].copy()])
        self.assertEqual([item["text"] for item in results[:2]], ["x^2+3x-5=7", "x^2+3x-5=7"])
        self.assertEqual(len(ocr._loaded.widths), 5)  # three lines, two right halves

    def test_one_line_through_read_line(self):
        ocr = reader("4^{3}+16\\times5-8=7", "5-8=")
        result = ocr.read_line(LONG_LINE)
        self.assertEqual(result["text"], "4^3+16*5-8=")
        self.assertEqual(result["note"], bf.TAIL_NOTE)
        self.assertEqual(result["tail"], "5-8=")

    def test_the_model_is_not_there(self):
        with self.assertRaises(ImportError):
            bf.FormulaOCR().read_lines([LONG_LINE])


class Model(unittest.TestCase):
    def test_the_model_is_not_installed(self):
        with mock.patch.object(bf.importlib.util, "find_spec", return_value=None):
            with self.assertRaises(ImportError):
                bf.FormulaOCR()
        with mock.patch.object(bf.FormulaOCR, "_load", return_value=Fake()), mock.patch.object(
            bf.FormulaOCR, "__init__", lambda self: None
        ):
            ocr = bf.FormulaOCR()
            ocr.pad, ocr.flat, ocr.stretch = 0.5, False, True
            self.assertEqual(ocr.read_lines([np.zeros((0, 0), np.uint8)])[0]["text"], "")  # nothing to read

    def test_a_named_directory_of_the_model(self):
        with self.assertRaises(ImportError):
            bf.model_dir("/nonexistent/PP-FormulaNet")
        with self.assertRaises(ImportError):
            bf.model_dir("no-such-model")


if __name__ == "__main__":
    unittest.main()
