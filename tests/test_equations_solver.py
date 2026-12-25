"""Standalone tests for the equation grammar and solver.

No internet, camera, model or images required; the page manifests are skipped when they are absent.
"""

from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import random
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
from papermind.arithmetic import evaluate
from papermind.equations.grammar import (
    ALPHABET,
    looks_like_equation,
    normalize,
    parse_line,
    repair,
    valid_text,
)
from papermind.equations.solver import (
    EquationError,
    evaluate_function,
    parse_linear,
    solve_equation,
    solve_page,
)

# "problems" is a page with several problems; test_equations_polynomial covers it and the pages
# the linear solver alone rejects (powers, decimals, non-linear lines), which it now solves.
KINDS = {"equation", "function", "arithmetic", "problems", "unknown"}
KEYS = {"kind", "lines", "solution", "steps", "issue"}
SHIELD = "这道题无法识别"
JUNK = "@#&,;:'\"<>[]{}\\^_`%$"
MINUS = "−"

# (line, x) with the answers worked out by hand.
EQUATIONS = [
    ("3x+5=20", "5"),
    ("2(x-4)=10", "9"),
    ("(x+3)/2=5", "7"),
    ("x/3+2=7", "15"),
    ("12-3x=0", "4"),
    ("5x+2=2x+14", "4"),
    ("24/x=6", "4"),
    ("-x+9=8", "1"),
    ("x+15=16", "1"),
    ("5x-8=39", "47/5"),
    ("8x+40=2x+10", "-5"),
    ("54-5x=14", "8"),
    ("8(x+8)=104", "5"),
    ("9(x-5)=90", "15"),
    ("(x+10)/3=9", "17"),
    ("x/9+10=16", "54"),
    ("2*x+27=33", "3"),
    ("4x+3=5", "1/2"),
    ("48/x=8", "6"),
    ("25x+10=135", "5"),
    ("2x-4=0", "2"),
    ("7x=3", "3/7"),
    ("3x+10=1", "-3"),
    ("5(x-2)+3=2x+7", "14/3"),
    ("12(x-3)-4(x+1)=0", "5"),
    ("-(x-2)=6", "-4"),
    ("0.5x+1=2", "2"),
    ("0.25x+0.75=2", "5"),
    ("1.5x=3", "2"),
    ("3.5x-1=6", "2"),
    ("2x/3+1=5", "6"),
    ("x/3+1/2=2", "9/2"),
    ("18=6/x", "1/3"),
    ("48/x+2=8", "8"),
    ("48/x=-6", "-8"),
    ("100=4x", "25"),
    ("5=2x+1", "2"),
    ("-3x=-12", "4"),
    ("20-5x=0", "4"),
    ("4x-2x=10", "5"),
    ("x*5=35", "7"),
    ("1x+16=9x+32", "-2"),
    ("3 X + 5 = 20", "5"),
    ("３ｘ＋５＝２０", "5"),
]


def random_linear(rng, depth=0):
    """(text, a, b) for a random expression meaning a·x + b, built without the solver."""
    choice = rng.randint(0, 7 if depth < 2 else 1)
    if choice == 0:
        number = rng.randint(0, 20)
        return str(number), Fraction(0), Fraction(number)
    if choice == 1:
        return "x", Fraction(1), Fraction(0)
    text, a, b = random_linear(rng, depth + 1)
    if choice == 2:
        return "(%s)" % text, a, b
    if choice == 3:
        return "-(%s)" % text, -a, -b
    other, c, d = random_linear(rng, depth + 1)
    if choice == 4:
        return "(%s)+(%s)" % (text, other), a + c, b + d
    if choice == 5:
        return "(%s)-(%s)" % (text, other), a - c, b - d
    if choice == 6:
        if a * c:
            return text, a, b
        return "(%s)(%s)" % (text, other), a * d + b * c, b * d
    divisor = rng.randint(1, 9)
    return "(%s)/%d" % (text, divisor), a / divisor, b / divisor


def digits(text):
    return "".join(ch for ch in text if ch.isdigit())


class NormalizeTests(unittest.TestCase):
    def test_alphabet(self):
        self.assertEqual(ALPHABET, "0123456789xfy()+-*/=.?")

    def test_ascii(self):
        self.assertEqual(normalize(" 3 x + 5 = 20 "), "3x+5=20")
        self.assertEqual(normalize("x\t=\u00a04\r\n"), "x=4")
        self.assertEqual(normalize("12\u200b+7"), "12+7")

    def test_look_alikes(self):
        self.assertEqual(normalize("X-5=10"), "x-5=10")
        self.assertEqual(normalize("Y=2X"), "y=2x")
        self.assertEqual(normalize("F(X)=X+1"), "f(x)=x+1")
        for mark in "×·✕╳✖":
            with self.subTest(mark=mark):
                self.assertEqual(normalize("2%s3" % mark), "2*3")
        self.assertEqual(normalize("6÷3"), "6/3")
        for dash in "−–—－‒―":
            with self.subTest(dash=dash):
                self.assertEqual(normalize("5%s2" % dash), "5-2")
        self.assertEqual(normalize("1＋2＝3"), "1+2=3")
        self.assertEqual(normalize("（x＋3）÷2＝5"), "(x+3)/2=5")

    def test_full_width_and_other_digits(self):
        self.assertEqual(normalize("３ｘ＋５＝２０"), "3x+5=20")
        self.assertEqual(normalize("ｆ（ｘ）＝２ｘ"), "f(x)=2x")
        self.assertEqual(normalize("٣x+٥=٢٠"), "3x+5=20")
        self.assertEqual(normalize("f(3)？"), "f(3)?")

    def test_empty_and_junk_kept(self):
        self.assertEqual(normalize(None), "")
        self.assertEqual(normalize(""), "")
        self.assertEqual(normalize("   "), "")
        self.assertEqual(normalize("a=b"), "a=b")
        self.assertEqual(normalize("3x:5"), "3x:5")
        self.assertEqual(normalize("x~5"), "x~5")
        self.assertEqual(normalize(12), "12")

    def test_times_is_never_the_unknown(self):
        self.assertEqual(normalize("×+5=20"), "*+5=20")
        self.assertFalse(looks_like_equation("×4=8"))
        self.assertTrue(looks_like_equation("x4=8"))

    def test_times_sign_rule(self):
        # x with a digit on both sides is a times sign
        for text, want in (
            ("12x7=84", "12*7=84"),
            ("2x3x4", "2*3*4"),
            ("12X7=84", "12*7=84"),
            ("1.5x2", "1.5*2"),
            ("３ｘ５", "3*5"),
            ("(2)x(3)", "(2)x(3)"),
        ):
            with self.subTest(text=text):
                self.assertEqual(normalize(text), want)
        # the unknown stays the unknown
        for text, want in (
            ("3x+5=20", "3x+5=20"),
            ("2*x=6", "2*x=6"),
            ("x/3+2=7", "x/3+2=7"),
            ("12x=24", "12x=24"),
            ("5x+2=2x+14", "5x+2=2x+14"),
            ("3x(x+1)", "3x(x+1)"),
            ("x4=8", "x4=8"),
            ("2x(3+1)=8", "2x(3+1)=8"),
            ("x2", "x2"),
            ("2)x3", "2)x3"),
        ):
            with self.subTest(text=text):
                self.assertEqual(normalize(text), want)
        self.assertEqual(parse_line("12x7=84")[:1], ("arithmetic",))
        self.assertEqual(parse_line("3x+5=20")[:1], ("equation",))
        self.assertEqual(solve_page(["12x7=84"])["solution"]["result"], "84")
        self.assertEqual(solve_page(["3x+5=20"])["solution"], {"x": "5"})


class GrammarTests(unittest.TestCase):
    def test_looks_like_equation(self):
        for text in ("3x+5=20", "y=3x-2", "f(x)=2x+1", "x=4", "f(3)=", "f(3)=?", "F(X)=1", "５ｘ＝１"):
            with self.subTest(text=text):
                self.assertTrue(looks_like_equation(text))
        for text in ("12+7", "12+7=19", "f(3)", "3x+5", "", None, "3×4=12", "abc=1"):
            with self.subTest(text=text):
                self.assertFalse(looks_like_equation(text))

    def test_valid_lines(self):
        for text in (
            "3x+5=20",
            "x=1",
            "-x=5",
            "2(x-4)=10",
            "(x+3)/2=5",
            "x/3+2=7",
            "12-3x=0",
            "5x+2=2x+14",
            "24/x=6",
            "1.5x+1=2",
            "4=x*2",
            "x=4",
            "f(x)=2x+1",
            "y=3x-2",
            "y=5",
            "f(x)=x/3",
            "f(3)=?",
            "f(3)=",
            "f(3)",
            "f(-2)=?",
            "f(0.5)",
            "f(2+3)=?",
            "12+7",
            "12+7=",
            "12+7=19",
            "3-7=-4",
            "7/3",
            "1.5+2.5=4",
            "(1+2)*3=9",
            "12",
        ):
            with self.subTest(text=text):
                self.assertTrue(valid_text(text))

    def test_invalid_lines(self):
        for text in (
            "",
            None,
            "3x+5",
            "3x=5=6",
            "x=",
            "=5",
            "x",
            "y",
            "f",
            "f(x)",
            "a=5",
            "y=2y+1",
            "f(y)=2x",
            "f(x)=y",
            "f(3)=5",
            "f(3)=??",
            "3..5=1",
            "3.5.6=1",
            "1/(x+1",
            "2**3=8",
            "3x++5=20",
            "3--2=1",
            "x=4.",
            "12+7=10+9",
            "x" * 65 + "=1",
            "3x+5=20junk",
            "__import__('os')",
        ):
            with self.subTest(text=text):
                self.assertFalse(valid_text(text))

    def test_valid_text_normalizes_first(self):
        self.assertTrue(valid_text(" 3 X ＋ 5 ＝ 20 "))
        self.assertTrue(valid_text("f(３)＝？"))

    def test_parse_line_kinds(self):
        self.assertEqual(parse_line("3x+5=20")[0], "equation")
        self.assertEqual(parse_line("4=2x")[0], "equation")
        self.assertEqual(parse_line("x=4+3")[0], "equation")
        self.assertEqual(parse_line("f(x)=2x+1")[:2], ("definition", "f"))
        self.assertEqual(parse_line("y=3x-2")[:2], ("definition", "y"))
        self.assertEqual(parse_line("f(3)=?")[:2], ("query", "f"))
        self.assertEqual(parse_line("f(3)=")[:2], ("query", "f"))
        self.assertEqual(parse_line("f(3)")[:2], ("query", "f"))
        self.assertEqual(parse_line("x=4")[:2], ("query", "x"))
        self.assertEqual(parse_line("x=-4")[:2], ("query", "x"))
        self.assertEqual(parse_line("12+7=19")[:1], ("arithmetic",))
        self.assertEqual(parse_line("12+7")[:1], ("arithmetic",))
        self.assertIsNone(parse_line("3x+5"))


class RepairTests(unittest.TestCase):
    def test_valid_text_is_free(self):
        self.assertEqual(repair("3x+5=20"), ("3x+5=20", 0, ""))
        self.assertEqual(repair(" 3 X ＋ 5 ＝ 2O "), ("3x+5=20", 1, "O→0"))
        self.assertEqual(repair("３ｘ＋５＝２０"), ("3x+5=20", 0, ""))

    def test_letters_to_digits_and_signs(self):
        for text, fixed in (
            ("3x+5=2O", "3x+5=20"),
            ("o5=x", "05=x"),
            ("x+Q=5", "x+0=5"),
            ("x+l=5", "x+1=5"),
            ("f(I)=?", "f(1)=?"),
            ("x=|5", "x=15"),
            ("Zx=4", "2x=4"),
            ("x=Q", "x=0"),
            ("x=z", "x=2"),
            ("x+S=8", "x+5=8"),
            ("x+s=8", "x+5=8"),
            ("Bx=16", "8x=16"),
            ("g/x=3", "9/x=3"),
            ("q-x=4", "9-x=4"),
            ("3xT5=20", "3x+5=20"),
            ("3xt5=20", "3x+5=20"),
            ("3x:5=20", "3x-5=20"),
            ("x~5=1", "x-5=1"),
        ):
            with self.subTest(text=text):
                candidate, edits, note = repair(text)
                self.assertEqual((candidate, edits), (fixed, 1))
                self.assertIn("→", note)
                self.assertTrue(valid_text(fixed))

    def test_times_chosen_by_context(self):
        self.assertEqual(repair("3×4=12"), ("3*4=12", 0, ""))
        self.assertEqual(repair("3*4=12"), ("3*4=12", 0, ""))
        self.assertEqual(repair("3×+5=20")[:2], ("3x+5=20", 1))
        self.assertEqual(repair("3*+5=20")[:2], ("3x+5=20", 1))
        self.assertEqual(repair("2×=6")[:2], ("2x=6", 1))
        self.assertEqual(repair("2*=6")[:2], ("2x=6", 1))
        # 3x4 is a times sign between two digits (test_times_sign_rule); x+1 is still no line.
        self.assertEqual(repair("3x4"), ("3*4", 0, ""))
        self.assertEqual(repair("x+1"), (None, 0, "无法识别"))

    def test_stray_symbols_and_double_equals(self):
        for text, fixed, edits in (
            (".3x+5=20", "3x+5=20", 1),
            ("3x+5=20.", "3x+5=20", 1),
            ("'3x+5=20'", "3x+5=20", 2),
            ("3x+5=20,", "3x+5=20", 1),
            ("x=4..", "x=4", 2),
            ("(3x+5=20", "3x+5=20", 1),
            ("=3x+5=20", "3x+5=20", 1),
            ("f(3)=?.", "f(3)=?", 1),
            ("12+7==19", "12+7=19", 1),
            ("12+7===19", "12+7=19", 2),
        ):
            with self.subTest(text=text):
                self.assertEqual(repair(text)[:2], (fixed, edits))

    def test_two_edits(self):
        self.assertEqual(repair("3x+5=Ol")[:2], ("3x+5=01", 2))
        self.assertEqual(repair("5x+Q=l5")[:2], ("5x+0=15", 2))
        self.assertEqual(repair("x+O=5.")[:2], ("x+0=5", 2))
        self.assertEqual(repair("3xT5=2O")[:2], ("3x+5=20", 2))

    def test_never_invents_an_equals_sign(self):
        for text in ("3x+5", "3x+5 20", "3x", "x+1", "f(x)2x+1", "y3x", "3*+5"):
            with self.subTest(text=text):
                self.assertEqual(repair(text), (None, 0, "无法识别"))
        # A times sign between digits makes an arithmetic line, never an equation.
        for text, product in (("3x520", "3*520"), ("2x 10", "2*10")):
            with self.subTest(text=text):
                self.assertEqual(repair(text), (product, 0, ""))

    def test_never_changes_a_digit(self):
        self.assertEqual(repair("3x+5=21"), ("3x+5=21", 0, ""))
        self.assertEqual(repair("3x+5=20x")[:2], ("3x+5=20x", 0))
        self.assertEqual(repair("2O+5=25")[:2], ("20+5=25", 1))
        self.assertEqual(repair("12x=O")[:2], ("12x=0", 1))

    def test_gives_up_beyond_two_edits(self):
        for text in (
            "3x+5=Ol.",
            "x=4...",
            "3x+5=2O..",
            "'(3x+5=20).'",
            "f(x)=2x+lll",
            "3x+=5",
            "3x++5=20",
            "x*+*=y",
            "3x+5=a",
        ):
            with self.subTest(text=text):
                self.assertEqual(repair(text), (None, 0, "无法识别"))

    def test_fewest_edits_win(self):
        self.assertEqual(repair("x=4.")[:2], ("x=4", 1))
        self.assertEqual(repair("x=4..")[:2], ("x=4", 2))
        self.assertIn("去掉", repair("x=4.")[2])
        self.assertEqual(repair("3x+5=2O"), ("3x+5=20", 1, "O→0"))
        self.assertEqual(repair("3x+5=2OO")[:2], ("3x+5=200", 2))

    def test_long_lines_are_not_repaired(self):
        self.assertIsNone(repair("3x+5=2O" + "1" * 40)[0])
        self.assertIsNone(repair("x" * 200)[0])


class ParseLinearTests(unittest.TestCase):
    def test_forms(self):
        for expr, a, b in (
            ("x", 1, 0),
            ("3x", 3, 0),
            ("12x", 12, 0),
            ("2*x", 2, 0),
            ("3x+5", 3, 5),
            ("3x-5", 3, -5),
            ("5-3x", -3, 5),
            ("-x+3", -1, 3),
            ("+x", 1, 0),
            ("2(x+1)", 2, 2),
            ("2(x-1)", 2, -2),
            ("-(x-1)", -1, 1),
            ("x/3", Fraction(1, 3), 0),
            ("x/3+2", Fraction(1, 3), 2),
            ("(x+3)/2", Fraction(1, 2), Fraction(3, 2)),
            ("0.5x+1.5", Fraction(1, 2), Fraction(3, 2)),
            ("12(x-3)-4(x+1)", 8, -40),
            ("3x*2", 6, 0),
            ("(x+1)*3", 3, 3),
            ("x/2/2", Fraction(1, 4), 0),
            ("2/4*x", Fraction(1, 2), 0),
            ("1.5x", Fraction(3, 2), 0),
            ("x+x", 2, 0),
            ("2(x)-3", 2, -3),
            ("(2)(3)x", 6, 0),
        ):
            with self.subTest(expr=expr):
                self.assertEqual(parse_linear(expr), (Fraction(a), Fraction(b)))

    def test_normalizes_first(self):
        self.assertEqual(parse_linear("2 X ＋ 1"), (Fraction(2), Fraction(1)))
        self.assertEqual(parse_linear("２（ｘ＋１）"), (Fraction(2), Fraction(2)))

    def test_errors(self):
        for expr in (
            "",
            None,
            "y",
            "y+1",
            "f(x)",
            "x*x",
            "(x+1)(x-1)",
            "x(x+1)",
            "x/x",
            "48/x",
            "1/(x+1)",
            "12/(3x)",
            "x/0",
            "x/(2-2)",
            "2**3",
            "3x+",
            "(x+1",
            "x++1",
            "a",
            "1..2x",
            "x" * 65,
        ):
            with self.subTest(expr=expr), self.assertRaises(EquationError):
                parse_linear(expr)

    def test_message_is_chinese(self):
        for expr, message in (
            ("x/0", "除数不能为 0"),
            ("x*x", "不是一元一次方程"),
            ("1/(x+1)", "分母中不能含有 x"),
            ("48/x", "分母中不能含有 x"),
            ("y", "算式看不懂，请检查运算符和括号"),
            ("x+", "算式看不懂，请检查运算符和括号"),
        ):
            with self.subTest(expr=expr), self.assertRaises(EquationError) as caught:
                parse_linear(expr)
            self.assertEqual(str(caught.exception), message)
            self.assertIsInstance(caught.exception, ValueError)

    def test_random_expressions(self):
        rng = random.Random(11)
        for _ in range(400):
            text, a, b = random_linear(rng)
            with self.subTest(text=text):
                self.assertEqual(parse_linear(text), (a, b))


class SolveEquationTests(unittest.TestCase):
    def test_every_form(self):
        for line, x in EQUATIONS:
            with self.subTest(line=line):
                self.assertEqual(solve_equation(line), {"x": x})
                page = solve_page([line])
                self.assertEqual(page["kind"], "equation")
                self.assertEqual(page["solution"], {"x": x})
                self.assertEqual(page["issue"], "")

    def test_page_steps(self):
        page = solve_page(["3x+5=20"])
        self.assertEqual(page["lines"], ["3x+5=20"])
        self.assertEqual(page["steps"], ["3x = 20 %s 5" % MINUS, "3x = 15", "x = 15 ÷ 3", "x = 5"])
        self.assertEqual(
            solve_page(["5x+2=2x+14"])["steps"],
            ["5x %s 2x = 14 %s 2" % (MINUS, MINUS), "3x = 12", "x = 12 ÷ 3", "x = 4"],
        )
        self.assertEqual(
            solve_page(["2(x-4)=10"])["steps"],
            ["2x %s 8 = 10" % MINUS, "2x = 10 + 8", "2x = 18", "x = 18 ÷ 2", "x = 9"],
        )
        self.assertEqual(
            solve_page(["(x+3)/2=5"])["steps"], ["x + 3 = 10", "x = 10 %s 3" % MINUS, "x = 7"]
        )
        self.assertEqual(
            solve_page(["x/3+2=7"])["steps"],
            ["x ÷ 3 = 7 %s 2" % MINUS, "x ÷ 3 = 5", "x = 5 × 3", "x = 15"],
        )
        self.assertEqual(solve_page(["24/x=6"])["steps"], ["24 ÷ x = 6", "x = 24 ÷ 6", "x = 4"])
        self.assertEqual(solve_page(["12-3x=0"])["steps"][-1], "x = 4")

    def test_last_step_is_the_answer(self):
        for line, x in EQUATIONS:
            page = solve_page([line])
            with self.subTest(line=line):
                self.assertTrue(page["steps"])
                self.assertEqual(page["steps"][-1], "x = " + x.replace("-", MINUS))

    def test_none_and_infinite(self):
        self.assertEqual(solve_equation("x+1=x+2"), {"none": True})
        self.assertEqual(solve_equation("2x+4=2(x+2)"), {"infinite": True})
        self.assertEqual(solve_equation("x=x"), {"infinite": True})
        self.assertEqual(solve_equation("5/x=0"), {"none": True})
        self.assertEqual(solve_equation("12/x=8/x"), {"none": True})
        self.assertEqual(solve_equation("0/x=0"), {"infinite": True})
        self.assertEqual(solve_equation("0x=1"), {"none": True})
        self.assertEqual(solve_equation("0x+1=1"), {"infinite": True})
        page = solve_page(["x+1=x+2"])
        self.assertEqual(
            (page["kind"], page["solution"], page["issue"]), ("equation", {"none": True}, "")
        )
        self.assertIn("无解", page["steps"][-1])
        page = solve_page(["2x+4=2(x+2)"])
        self.assertEqual((page["kind"], page["solution"]), ("equation", {"infinite": True}))
        self.assertIn("任意值", page["steps"][-1])
        page = solve_page(["0x+1=1"])
        self.assertEqual(
            (page["solution"], page["steps"][-1]), ({"infinite": True}, "等式总成立，x 可以取任意值")
        )

    def test_division_by_zero_and_non_linear(self):
        # solve_equation itself stays the linear one; a page with a non-linear line goes to polynomial.py
        for line, message in (
            ("x/0=5", "除数不能为 0"),
            ("x/(3-3)=1", "除数不能为 0"),
            ("6/x=2x", "不是一元一次方程"),
            ("x*x=4", "不是一元一次方程"),
            ("(x+1)(x-1)=0", "不是一元一次方程"),
            ("1/(x+1)=5", "分母中的 x 要单独出现"),
        ):
            with self.subTest(line=line), self.assertRaises(EquationError) as caught:
                solve_equation(line)
            self.assertEqual(str(caught.exception), message)
        for line, message in (("x/0=5", "除数不能为 0"), ("x/(3-3)=1", "除数不能为 0")):
            with self.subTest(line=line):
                page = solve_page([line])
                self.assertEqual(
                    (page["kind"], page["solution"], page["steps"]), ("equation", None, [])
                )
                self.assertEqual(page["issue"], message)

    def test_errors(self):
        for line, message in (
            ("3x+5", "缺少等号"),
            ("3x=5=6", "每道题只写一个等号"),
            ("x=", "等号两边都要写上内容"),
            ("=5", "等号两边都要写上内容"),
            ("3+5=8", "算式中没有未知数 x"),
            ("3x+5=", "等号两边都要写上内容"),
        ):
            with self.subTest(line=line), self.assertRaises(EquationError) as caught:
                solve_equation(line)
            self.assertEqual(str(caught.exception), message)
        for line in ("", None, "f(x)=2x+1", "y=2x", "3x+", "a=1", "x" * 65 + "=1"):
            with self.subTest(line=line), self.assertRaises(EquationError):
                solve_equation(line)

    def test_random_equations(self):
        rng = random.Random(5)
        for _ in range(400):
            left, right = random_linear(rng), random_linear(rng)
            a, b = left[1] - right[1], right[2] - left[2]
            expected = {"x": str(b / a)} if a else {"infinite": True} if not b else {"none": True}
            line = "%s=%s" % (left[0], right[0])
            if "x" not in line:
                with self.subTest(line=line), self.assertRaises(EquationError):
                    solve_equation(line)
                continue
            with self.subTest(line=line):
                self.assertEqual(solve_equation(line), expected)
                # x=<number> on its own is a query for a function, so the page leaves it alone
                if not (left[0] == "x" and right[1] == 0):
                    self.assertEqual(solve_page([line])["solution"], expected)


class EvaluateFunctionTests(unittest.TestCase):
    def test_contract_example(self):
        self.assertEqual(
            evaluate_function("f(x)=2x+1", "f(3)=?"),
            {"value": "7", "definition": "2x+1", "at": "3"},
        )
        self.assertEqual(
            evaluate_function("y=3x-2", "x=4"), {"value": "10", "definition": "3x-2", "at": "4"}
        )

    def test_query_forms(self):
        for query in ("f(3)=?", "f(3)=", "f(3)"):
            with self.subTest(query=query):
                self.assertEqual(
                    evaluate_function("f(x)=2x+1", query),
                    {"value": "7", "definition": "2x+1", "at": "3"},
                )

    def test_values(self):
        for definition, query, value, at in (
            ("y=x/4+1", "x=2", "3/2", "2"),
            ("f(x)=x-5", "f(2)=?", "-3", "2"),
            ("f(x)=2x", "f(0.5)=?", "1", "0.5"),
            ("y=5", "x=4", "5", "4"),
            ("f(x)=2x+1", "f(2+3)=?", "11", "5"),
            ("f(x)=2x+1", "f(-3)=?", "-5", "-3"),
            ("F(X)=2X+1", "f(3)=?", "7", "3"),
            ("y = 3x - 2", "x = 4", "10", "4"),
            ("y=2(x-3)", "x=1", "-4", "1"),
            ("f(x)=-x", "x=4", "-4", "4"),
            ("f(x)=7", "f(9)=?", "7", "9"),
            ("y=0.5x", "x=3", "3/2", "3"),
            ("y=x/9+6", "x=63", "13", "63"),
        ):
            with self.subTest(definition=definition, query=query):
                self.assertEqual(
                    evaluate_function(definition, query),
                    {
                        "value": value,
                        "definition": normalize(definition).partition("=")[2],
                        "at": at,
                    },
                )

    def test_errors(self):
        for definition, query in (
            ("y=1/x", "x=4"),
            ("y=x*x", "x=4"),
            ("3x+5=20", "f(3)=?"),
            ("f(y)=2x", "x=4"),
            ("y=2x", "x"),
            ("y=2x", "f(x)=?"),
            ("y=2x", "f(y)=?"),
            ("y=2x", "x=4+3"),
            ("y=2x", "x="),
            ("y=2x", "=4"),
            ("y=2x", "4"),
            ("y=2x", ""),
            ("y=2x", None),
            ("", "x=4"),
            (None, "x=4"),
            ("f(x)=2x+1", "f(1/0)=?"),
        ):
            with self.subTest(definition=definition, query=query), self.assertRaises(EquationError):
                evaluate_function(definition, query)
        with self.assertRaises(EquationError) as caught:
            evaluate_function("y=1/x", "x=4")
        self.assertTrue(str(caught.exception).startswith("不是一次函数"))
        with self.assertRaises(EquationError) as caught:
            evaluate_function("f(x)=2x+1", "f(1/0)=?")
        self.assertEqual(str(caught.exception), "除数不能为 0")


class SolvePageFunctionTests(unittest.TestCase):
    def test_both_orders(self):
        for lines in (["f(x)=2x+1", "f(3)=?"], ["f(3)=?", "f(x)=2x+1"]):
            with self.subTest(lines=lines):
                page = solve_page(lines)
                self.assertEqual(page["kind"], "function")
                self.assertEqual(page["solution"], {"value": "7", "definition": "2x+1", "at": "3"})
                self.assertEqual(page["issue"], "")
                self.assertEqual(page["lines"], lines)
        self.assertEqual(
            solve_page(["x=4", "y=3x-2"])["solution"],
            {"value": "10", "definition": "3x-2", "at": "4"},
        )
        self.assertEqual(solve_page(["y=3x-2", "x=4"])["solution"]["value"], "10")

    def test_query_forms_on_a_page(self):
        for query in ("f(3)=?", "f(3)=", "f(3)"):
            with self.subTest(query=query):
                page = solve_page(["f(x)=2x+1", query])
                self.assertEqual((page["kind"], page["solution"]["value"]), ("function", "7"))

    def test_fraction_values(self):
        page = solve_page(["y=x/4+1", "x=2"])
        self.assertEqual(page["solution"], {"value": "3/2", "definition": "x/4+1", "at": "2"})
        self.assertEqual(solve_page(["f(x)=3x", "x=1"])["solution"]["value"], "3")

    def test_steps(self):
        self.assertEqual(
            solve_page(["f(x)=2x+1", "f(3)=?"])["steps"],
            ["f(x) = 2x + 1", "f(3) = 2 × 3 + 1", "f(3) = 7"],
        )
        self.assertEqual(
            solve_page(["y=3x-2", "x=4"])["steps"],
            ["y = 3x %s 2" % MINUS, "x = 4 时，y = 3 × 4 %s 2" % MINUS, "y = 10"],
        )

    def test_definition_only(self):
        for line, slope, intercept in (
            ("f(x)=2x+1", "2", "1"),
            ("y=3x-2", "3", "-2"),
            ("y=x/4-3", "1/4", "-3"),
            ("y=5", "0", "5"),
        ):
            with self.subTest(line=line):
                page = solve_page([line])
                self.assertEqual(
                    (page["kind"], page["solution"]),
                    ("function", {"slope": slope, "intercept": intercept}),
                )
                self.assertEqual(page["issue"], "")
                self.assertTrue(page["steps"])

    def test_bad_pages(self):
        for lines, message in (
            (["x=4"], "请先写函数表达式"),
            (["f(3)=?"], "请先写函数表达式"),
            (["f(3)="], "请先写函数表达式"),
            (["f(x)=2x+1", "f(1/0)=?"], "除数不能为 0"),
        ):
            with self.subTest(lines=lines):
                page = solve_page(lines)
                self.assertIn(page["kind"], KINDS)
                self.assertIsNone(page["solution"])
                self.assertIn(message, page["issue"])


class SolvePageArithmeticTests(unittest.TestCase):
    def test_calculate_and_check(self):
        for line in (
            "12+7",
            "12+7=",
            "12+7=19",
            "36÷4=9",
            "12*8=86",
            "7/3",
            "3-7=-4",
            "1000-1=999",
            "8/2=4",
            "23+7",
        ):
            with self.subTest(line=line):
                page = solve_page([line])
                expression, _, answer = normalize(line).partition("=")
                self.assertEqual(
                    page["solution"],
                    evaluate(expression, answer, "check" if answer else "calculate"),
                )
                self.assertEqual((page["kind"], page["issue"]), ("arithmetic", ""))
        self.assertTrue(solve_page(["12+7=19"])["solution"]["correct"])
        self.assertFalse(solve_page(["12*8=86"])["solution"]["correct"])
        self.assertEqual(solve_page(["12+7"])["solution"]["result"], "19")
        self.assertEqual(solve_page(["7/3"])["solution"]["result"], "7/3")
        self.assertEqual(solve_page(["36÷4=9"])["lines"], ["36/4=9"])

    def test_input_errors_become_issues(self):
        # decimals, brackets and long numbers are now computed by polynomial.evaluate_arithmetic
        for line, message in (("1/0", "除数不能为 0"),):
            with self.subTest(line=line):
                page = solve_page([line])
                self.assertEqual(
                    (page["kind"], page["solution"], page["issue"]), ("arithmetic", None, message)
                )

    def test_several_arithmetic_lines(self):
        page = solve_page(["12+7=19", "3*4"])
        self.assertEqual(page["kind"], "arithmetic")
        self.assertEqual(
            page["solution"], {"lines": [evaluate("12+7", "19", "check"), evaluate("3*4")]}
        )
        self.assertEqual(page["steps"], ["12+7 = 19", "3×4 = 12"])
        # a line the integer evaluator cannot take makes this a page of problems, each with its own verdict
        page = solve_page(["95+96=191", "48/0", "6*7"])
        self.assertEqual(page["kind"], "problems")
        self.assertEqual([p["solution"] for p in page["solution"]["problems"]][1:], [None, evaluate("6*7")])
        self.assertEqual(page["solution"]["problems"][1]["issue"], "除数不能为 0")
        self.assertEqual(page["issue"], "除数不能为 0")


class SolvePageUnknownTests(unittest.TestCase):
    def test_nothing_recognized(self):
        junk = [1, 2.5, True, None, [], {}, set()]
        for lines in (
            [],
            [""],
            ["", "  "],
            [None],
            None,
            12,
            1.5,
            [["3x+5=20"]],
            junk,
            object(),
            iter([]),
            "",
        ):
            with self.subTest(lines=lines):
                page = solve_page(lines)
                self.assertEqual(set(page), KEYS)
                self.assertEqual(
                    (page["kind"], page["lines"], page["solution"]), ("unknown", [], None)
                )
                self.assertEqual(page["issue"], "没有识别到算式")

    def test_unreadable(self):
        for lines, message in (
            (["junk"], "有一行看不懂"),
            (["3x+5"], "有一行看不懂"),
            (["a=5"], "有一行看不懂"),
            (["3x=5=6"], "有一行看不懂"),
            (["x" * 100], "算式太长了"),
            (["1" * 70 + "+1"], "算式太长了"),
            (["3x+5=20"] * 13, "一次最多写 12 行"),
        ):
            with self.subTest(lines=lines):
                page = solve_page(lines)
                self.assertEqual(
                    (page["kind"], page["solution"], page["steps"]), ("unknown", None, [])
                )
                self.assertIn(message, page["issue"])

    def test_string_and_generator_input(self):
        self.assertEqual(solve_page("3x+5=20")["solution"], {"x": "5"})
        page = solve_page("f(x)=2x+1\nf(3)=?\n")
        self.assertEqual((page["kind"], page["lines"]), ("function", ["f(x)=2x+1", "f(3)=?"]))
        page = solve_page(text for text in ["  ", "y=3x-2", None, "x=4"])
        self.assertEqual((page["kind"], page["solution"]["value"]), ("function", "10"))
        page = solve_page([b"3x+5=20"])
        self.assertEqual(page["solution"], {"x": "5"})
        page = solve_page(iter(["12+7"] * 50))
        self.assertEqual(page["issue"], "一次最多写 12 行")

    def test_repair_is_applied(self):
        for lines, fixed in (
            (["3x+5=2O"], "3x+5=20"),
            (["l2+7"], "12+7"),
            (["12+7==19"], "12+7=19"),
            (["f(l)=?", "f(x)=2x+1"], "f(1)=?"),
        ):
            with self.subTest(lines=lines):
                page = solve_page(lines)
                self.assertIn(fixed, page["lines"])
                self.assertEqual(page["issue"], "")
        self.assertEqual(solve_page(["3x+5=2O"])["solution"], {"x": "5"})
        self.assertEqual(solve_page(["l2+7"])["solution"]["result"], "19")
        self.assertTrue(solve_page(["12+7==19"])["solution"]["correct"])
        self.assertEqual(solve_page(["f(l)=?", "f(x)=2x+1"])["solution"]["value"], "3")
        page = solve_page(["f(x)=2x+l", "f(3)=?"])
        self.assertEqual((page["kind"], page["solution"]["value"]), ("function", "7"))


class RobustnessTests(unittest.TestCase):
    def check(self, page):
        self.assertIsInstance(page, dict)
        self.assertEqual(set(page), KEYS)
        self.assertIn(page["kind"], KINDS)
        self.assertIsInstance(page["lines"], list)
        self.assertIsInstance(page["steps"], list)
        self.assertIsInstance(page["issue"], str)
        self.assertNotEqual(page["issue"], SHIELD)
        self.assertTrue(all(isinstance(text, str) and text for text in page["lines"]))
        self.assertTrue(all(isinstance(step, str) for step in page["steps"]))
        self.assertTrue(page["solution"] is None or isinstance(page["solution"], dict))
        if page["solution"] is None:
            self.assertTrue(page["issue"])
        else:
            self.assertIn(page["kind"], KINDS - {"unknown"})

    def test_adversarial_pages(self):
        junk = [1, 2.5, True, None, [], {}, set(), bytes([255]), complex(1, 2)]
        pages = [
            ["(" * 30 + "x" + ")" * 30 + "=1"],
            ["(" * 40 + "x" + ")" * 40 + "=1"],
            ["x" * 60 + "=1"],
            ["9" * 60 + "x=1"],
            ["1" * 60 + "/x=1"],
            ["x" * 40],
            ["l" * 40],
            ["O" * 40],
            [":" * 40],
            ["x~" * 20],
            ["3x+5=20", "3x+5=20", "junk"],
            ["f(x)=" + "(" * 20 + "x" + ")" * 20],
            ["x/0/0/0/0"],
            ["x-(x-(x-(x-(x-(x))))"],
            junk,
            "3x+5=20",
            b"3x+5=20",
            {"3x+5=20": 1},
            range(5),
            object(),
        ]
        for lines in pages:
            with self.subTest(lines=lines):
                self.check(solve_page(lines))
        self.assertEqual(solve_page(["(" * 30 + "x" + ")" * 30 + "=1"])["solution"], {"x": "1"})

    def test_raising_iterable_hits_the_last_resort(self):
        class Boom:
            def __iter__(self):
                raise RuntimeError("boom")

        page = solve_page(Boom())
        self.assertEqual((page["kind"], page["solution"]), ("unknown", None))
        self.assertEqual(page["issue"], SHIELD)

    def test_functions_only_raise_equation_error(self):
        texts = (
            "", None, "x" * 300, "(((", "a", "__import__('os')", "x/0", "f(x)", "1.2.3", "Ｘ" * 80
        )
        for text in texts:
            with self.subTest(text=text):
                self.assertIsInstance(normalize(text), str)
                self.assertIsInstance(valid_text(text), bool)
                self.assertIsInstance(looks_like_equation(text), bool)
                fixed, edits, note = repair(text)
                self.assertTrue(fixed is None or isinstance(fixed, str))
                self.assertIsInstance(edits, int)
                self.assertIsInstance(note, str)
                for call in (
                    lambda: solve_equation(text),
                    lambda: parse_linear(text),
                    lambda: evaluate_function(text, text),
                ):
                    try:
                        call()
                    except EquationError:
                        pass

    def test_fuzz(self):
        rng = random.Random(20260401)
        pool = ALPHABET + JUNK
        strings = [
            "".join(rng.choice(pool) for _ in range(rng.randint(0, 40))) for _ in range(2000)
        ]
        started = time.perf_counter()
        for index, text in enumerate(strings):
            shapes = [[text], text]
            if index % 10 == 0:
                shapes += [[text, "f(x)=2x+1"], ["y=3x-2", text], [text, text], [text, "12+7"]]
            for lines in shapes:
                with self.subTest(text=text):
                    self.check(solve_page(lines))
        self.assertLess(time.perf_counter() - started, 30)

    def test_fuzz_repair_keeps_its_promises(self):
        rng = random.Random(7)
        pool = ALPHABET + JUNK + "OlIQZSBgqTt"
        for _ in range(600):
            text = "".join(rng.choice(pool) for _ in range(rng.randint(0, 40)))
            with self.subTest(text=text):
                candidate, edits, note = repair(text)
                self.assertIsInstance(note, str)
                self.assertLessEqual(edits, 2)
                if candidate is None:
                    self.assertEqual(edits, 0)
                    continue
                self.assertTrue(valid_text(candidate))
                if "=" not in normalize(text):
                    self.assertNotIn("=", candidate)
                self.assertFalse(Counter(digits(normalize(text))) - Counter(digits(candidate)))
        for text in ("x" * 40, "l" * 40, "=" * 40, "3x+5=2O" * 5):
            started = time.perf_counter()
            repair(text)
            self.assertLess(time.perf_counter() - started, 1)


class ManifestTests(unittest.TestCase):
    """Every generated page in local/equations must be solved exactly as its manifest says."""

    def pages(self, name):
        path = ROOT / "local" / "equations" / name / "manifest.json"
        if not path.exists():
            self.skipTest("manifest not generated: %s" % path)
        with path.open(encoding="utf8") as handle:
            return json.load(handle)["samples"]

    def solve(self, name):
        samples = self.pages(name)
        self.assertTrue(samples)
        for sample in samples:
            lines, answer = sample["lines"], sample["answer"]
            with self.subTest(name=name, id=sample["id"]):
                page = solve_page(lines)
                self.assertEqual(page["kind"], sample["kind"])
                self.assertEqual(page["lines"], lines)
                self.assertEqual(page["issue"], "")
                self.assertTrue(page["steps"])
                if sample["kind"] == "equation":
                    self.assertEqual(
                        page["solution"],
                        {"x": answer[2:]} if answer.startswith("x=") else {answer: True},
                    )
                elif sample["kind"] == "function":
                    self.assertEqual(set(page["solution"]), {"value", "definition", "at"})
                    self.assertEqual(page["solution"]["value"], answer)
                else:
                    expression, _, written = lines[0].partition("=")
                    self.assertEqual(page["solution"], evaluate(expression, written, "check"))
                    self.assertEqual(page["solution"]["result"], answer)
        return samples

    def test_probe(self):
        self.assertGreaterEqual(len(self.solve("probe")), 1)

    def test_bench(self):
        self.assertGreaterEqual(len(self.solve("bench")), 1)

    def test_templates_are_covered(self):
        templates = {
            sample["template"] for name in ("probe", "bench") for sample in self.pages(name)
        }
        for template in (
            "ax+b=c",
            "ax-b=c",
            "x+b=c",
            "ax+b=cx+d",
            "c-ax=b",
            "a(x+b)=c",
            "a(x-b)=c",
            "(x+b)/a=c",
            "x/a+b=c",
            "a*x+b=c",
            "-x+b=c",
            "fraction",
            "c/x=d",
            "two_digit",
            "arith",
            "f(x)=ax+b / f(n)=?",
            "y=ax-b / x=n",
            "y=x/a+b / x=n",
        ):
            with self.subTest(template=template):
                self.assertIn(template, templates)


if __name__ == "__main__":
    unittest.main(verbosity=2)
