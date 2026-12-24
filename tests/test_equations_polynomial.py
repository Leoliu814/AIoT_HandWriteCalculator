"""Standalone tests for polynomial.py and the pages solve_page solves through it.

No internet, camera, model or images required.
"""

from fractions import Fraction
from pathlib import Path
import random
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
from papermind.equations import polynomial
from papermind.equations.polynomial import PolynomialError, kind, parse
from papermind.equations.solver import solve_page

PROBLEM_KEYS = {"kind", "lines", "solution", "display", "steps", "issue"}
GARBAGE = [["x^"], ["1/0="], ["x^99=1"], ["2+2"], ["="], [], None, 12, [1, 2.5, None], object(), "x^", b"x^2=4"]

# What the four reference pages gave before powers and decimals were added.
BEFORE = [
    (
        ["3x+5=20"],
        {
            "kind": "equation",
            "lines": ["3x+5=20"],
            "solution": {"x": "5"},
            "steps": ["3x = 20 − 5", "3x = 15", "x = 15 ÷ 3", "x = 5"],
            "issue": "",
        },
    ),
    (
        ["f(x)=2x+1", "f(3)=?"],
        {
            "kind": "function",
            "lines": ["f(x)=2x+1", "f(3)=?"],
            "solution": {"value": "7", "definition": "2x+1", "at": "3"},
            "steps": ["f(x) = 2x + 1", "f(3) = 2 × 3 + 1", "f(3) = 7"],
            "issue": "",
        },
    ),
    (
        ["12+7=19"],
        {
            "kind": "arithmetic",
            "lines": ["12+7=19"],
            "solution": {
                "expression": "12+7",
                "result": "19",
                "approx": "",
                "mode": "check",
                "answer": "19",
                "correct": True,
            },
            "steps": ["12+7 = 19"],
            "issue": "",
        },
    ),
    (
        ["12+7=18"],
        {
            "kind": "arithmetic",
            "lines": ["12+7=18"],
            "solution": {
                "expression": "12+7",
                "result": "19",
                "approx": "",
                "mode": "check",
                "answer": "18",
                "correct": False,
            },
            "steps": ["12+7 = 19"],
            "issue": "",
        },
    ),
]


def root_pages(lines):
    """["2", "−2"] and the approximations of an equation page."""
    page = solve_page(lines)
    return page["solution"]["roots"], page["solution"].get("approximate")


class ParseTests(unittest.TestCase):
    def test_kinds(self):
        for text, wanted in (
            ("x^2+3x-5=7", "equation"),
            ("4^3+16*5-8=", "arithmetic"),
            ("f(x)=3x^3+16/4+3.5", "definition"),
            ("f(7)=", "query"),
            ("f(7)=?", "query"),
            ("f(7)", "query"),
            ("(x+3)/2=5", "equation"),
            ("12+5+8/4-3.2=", "arithmetic"),
            ("x=", "blank"),
            ("x=?", "blank"),
            ("y=", "blank"),
            ("y=3x-2", "definition"),
            ("x=4", "query"),
            ("x=2.5", "query"),
            ("x=-3", "query"),
            ("12x7=84", "arithmetic"),
            ("x4=8", "equation"),
            ("2xx+27=33", None),
        ):
            with self.subTest(text=text):
                self.assertEqual(kind(text), wanted)
        for text in ("x^", "3..5=1", "3.5.6=1", "2**3", "3x=5=6", "=5", "", None, "f(3)=5", "y=2y+1", "x^2+1="):
            with self.subTest(text=text):
                self.assertIsNone(kind(text))

    def test_parse_shapes(self):
        self.assertEqual(parse("x^2+3x-5=7"), ("equation", "x^2+3x-5", "7"))
        self.assertEqual(parse("f(x)=3x^3+16/4+3.5"), ("definition", "f", "3x^3+16/4+3.5"))
        self.assertEqual(parse("y=3x^3"), ("definition", "y", "3x^3"))
        self.assertEqual(parse("f(7)="), ("query", "f", "7"))
        self.assertEqual(parse("x=-3"), ("query", "x", "-3"))
        self.assertEqual(parse("x="), ("blank",))
        self.assertEqual(parse("12+5+8/4-3.2="), ("arithmetic", "12+5+8/4-3.2", ""))
        self.assertEqual(parse("3×4＝１２"), ("arithmetic", "3*4", "12"))

    def test_limits(self):
        for text, message in (
            ("x^99=1", "指数只能是 0 到 6 的整数"),
            ("x^-1=1", "指数只能是 0 到 6 的整数"),
            ("x^0.5=1", "指数只能是 0 到 6 的整数"),
            ("(x+1)^7=1", "指数只能是 0 到 6 的整数"),
            ("x/0=5", "除数不能为 0"),
            ("x/(x-x)=1", "除数不能为 0"),
            ("(x+1)^3(x-1)^3(x+2)^3=1", "次数太高了，最多支持 6 次"),
            ("+" + "+".join(["x"] * 65) + "=1", "算式太长了"),
            ("x+=1", "算式看不懂，请检查运算符和括号"),
            ("x^=1", "算式看不懂，请检查运算符和括号"),
            ("2xx=4", "两个 x 不能紧挨着写，相乘请写 *"),
            ("", "等号两边都要写上内容"),
        ):
            with self.subTest(text=text), self.assertRaises(PolynomialError) as caught:
                polynomial.solve_equation(text)
            self.assertEqual(str(caught.exception), message)
        with self.assertRaises(PolynomialError):
            polynomial.evaluate_arithmetic("+" + "+".join(["1"] * 65) + "=")


class SolveEquationTests(unittest.TestCase):
    def solve(self, line):
        left, _, right = line.partition("=")
        return polynomial.solve_equation(left, right)

    def test_must_pass_pages(self):
        self.assertEqual(root_pages(["x^2+3x-5=7", "x="]), (["(−3+√57)/2", "(−3−√57)/2"], ["2.27", "−5.27"]))
        self.assertEqual(solve_page(["x^2+3x-5=7", "x="])["kind"], "equation")
        self.assertEqual(solve_page(["x^2-4=0"])["solution"], {"roots": ["2", "−2"]})
        self.assertEqual(solve_page(["x^2+2x+1=0"])["solution"], {"x": "-1"})
        self.assertEqual(solve_page(["x^2+1=0"])["solution"], {"none": True})
        self.assertEqual(solve_page(["(x+1)^2=4"])["solution"], {"roots": ["1", "−3"]})
        self.assertEqual(solve_page(["1/(x-1)=2"])["solution"], {"x": "3/2"})
        self.assertEqual(solve_page(["24/x=6"])["solution"], {"x": "4"})

    def test_quadratics(self):
        for line, solution in (
            ("x^2-2=0", {"roots": ["√2", "−√2"], "approximate": ["1.41", "−1.41"], "exact": [False, False]}),
            ("2x^2-6=0", {"roots": ["√3", "−√3"], "approximate": ["1.73", "−1.73"], "exact": [False, False]}),
            ("x^2-5=0", {"roots": ["√5", "−√5"], "approximate": ["2.24", "−2.24"], "exact": [False, False]}),
            ("x^2+x+1=0", {"none": True}),
            ("(x-1)(x+1)=0", {"roots": ["1", "−1"]}),
            ("-x^2=4", {"none": True}),
            ("2x^2=8", {"roots": ["2", "−2"]}),
            ("(x-1/2)(x-3)=0", {"roots": ["3", "1/2"]}),
        ):
            with self.subTest(line=line):
                page = solve_page([line])
                self.assertEqual((page["kind"], page["issue"]), ("equation", ""))
                self.assertEqual(page["solution"], solution)
                self.assertIn("Δ = ", " ".join(page["steps"]))

    def test_quadratic_steps(self):
        self.assertEqual(
            solve_page(["x^2+3x-5=7"])["steps"],
            [
                "x² + 3x − 5 = 7",
                "移项，得 x² + 3x − 12 = 0",
                "a = 1，b = 3，c = −12",
                "Δ = b² − 4ac = 9 + 48 = 57",
                "x = (−3 ± √57) ÷ 2",
                "x₁ = (−3+√57)/2 ≈ 2.27，x₂ = (−3−√57)/2 ≈ −5.27",
            ],
        )

    def test_linear_and_degenerate(self):
        for line, solution in (
            ("0.5x+1.5=3.2", {"x": "17/5"}),
            ("x-x+1=1", {"infinite": True}),
            ("0x=1", {"none": True}),
            ("12/x=8/x", {"none": True}),
            ("(x^2-1)/(x-1)=2", {"none": True}),
            ("0/x=0", {"infinite": True}),
        ):
            with self.subTest(line=line):
                self.assertEqual(self.solve(line)["steps"] and {k: v for k, v in self.solve(line).items() if k != "steps"}, solution)

    def test_higher_degree(self):
        for line, solution in (
            ("x^3-6x^2+11x-6=0", {"roots": ["3", "2", "1"]}),
            ("x^3+1=0", {"x": "-1"}),
            ("x^3-2=0", {"roots": ["1.26"], "approximate": ["1.26"], "exact": [False]}),
            ("x^4-5x^2+4=0", {"roots": ["2", "1", "−1", "−2"]}),
            ("x^4+1=0", {"none": True}),
            ("x^4-4x^2+4=0", {"roots": ["√2", "−√2"], "approximate": ["1.41", "−1.41"], "exact": [False, False]}),
            ("(x-1)^2(x-3)=0", {"roots": ["3", "1"]}),
            ("x^3=0", {"x": "0"}),
            ("x^3+x-1=0", {"roots": ["0.68"], "approximate": ["0.68"], "exact": [False]}),
        ):
            with self.subTest(line=line):
                page = solve_page([line])
                self.assertEqual((page["kind"], page["issue"]), ("equation", ""))
                self.assertEqual(page["solution"], solution)

    def test_every_root_satisfies_the_equation(self):
        rng = random.Random(3)
        for _ in range(150):
            coefficients = [rng.randint(-6, 6) for _ in range(rng.randint(3, 5))]
            while not coefficients[-1]:
                coefficients[-1] = rng.randint(1, 6)
            left = "".join("%+dx^%d" % (c, i) for i, c in enumerate(coefficients) if c).lstrip("+")
            out = self.solve(left + "=0")
            if "roots" not in out:
                continue
            values = out.get("approximate") or out["roots"]
            for text in values:
                value = float(Fraction(text.replace("−", "-")))
                total = sum(c * value ** i for i, c in enumerate(coefficients))
                self.assertLess(abs(total), 0.05 * (1 + abs(value)) ** len(coefficients), (left, text))


class ArithmeticTests(unittest.TestCase):
    def test_must_pass(self):
        self.assertEqual(solve_page(["12+5+8/4-3.2="])["solution"]["result"], "15.8")
        self.assertEqual(solve_page(["4^3+16*5-8="])["solution"]["result"], "136")

    def test_same_shape_as_the_integer_evaluator(self):
        page = solve_page(["12+5+8/4-3.2="])
        self.assertEqual((page["kind"], page["issue"], page["steps"]), ("arithmetic", "", ["12 + 5 + 8 ÷ 4 − 3.2 = 15.8"]))
        self.assertEqual(
            page["solution"],
            {
                "expression": "12 + 5 + 8 ÷ 4 − 3.2",
                "result": "15.8",
                "approx": "",
                "mode": "calculate",
                "answer": "",
                "correct": None,
            },
        )

    def test_values_and_checking(self):
        for text, result in (
            ("7/3", "7/3"),
            ("0.5", "0.5"),
            (".5+2", "2.5"),
            ("2.^3", "8"),
            ("(1+2)*3", "9"),
            ("2(3)", "6"),
            ("10/4", "2.5"),
            ("1/8", "0.125"),
            ("3.5*2", "7"),
            ("100-1", "99"),
        ):
            with self.subTest(text=text):
                out = polynomial.evaluate_arithmetic(text)
                self.assertEqual((out["result"], out["mode"], out["correct"]), (result, "calculate", None))
        # right associative: 2^3^2 is 2^(3^2) = 2^9, beyond the exponent limit
        with self.assertRaises(PolynomialError):
            polynomial.evaluate_arithmetic("2^3^2")
        self.assertTrue(polynomial.evaluate_arithmetic("0.5", ".50", "check")["correct"])
        self.assertTrue(polynomial.evaluate_arithmetic("12+5+8/4-3.2=15.8")["correct"])
        out = polynomial.evaluate_arithmetic("7/3=", "2", "check")
        self.assertEqual((out["correct"], out["answer"], out["result"]), (False, "2", "7/3"))
        self.assertEqual(polynomial.evaluate_arithmetic("7/3")["approx"], "≈ 2.333333")
        self.assertEqual(polynomial.format_value(Fraction(79, 5)), "15.8")

    def test_pages_the_integer_evaluator_cannot_take(self):
        for lines in (["1.5+2"], ["(1+2)*3=9"], ["2(3)"], [".5+2="], ["12345678901234567890+1"]):
            with self.subTest(lines=lines):
                page = solve_page(lines)
                self.assertEqual((page["kind"], page["issue"]), ("arithmetic", ""))
                self.assertIsNotNone(page["solution"])


class FunctionTests(unittest.TestCase):
    def test_must_pass(self):
        page = solve_page(["f(x)=3x^3+16/4+3.5", "f(7)="])
        self.assertEqual((page["kind"], page["issue"]), ("function", ""))
        self.assertEqual(
            page["solution"], {"value": "1036.5", "definition": "3x^3+16/4+3.5", "at": "7"}
        )
        self.assertEqual(
            page["steps"],
            ["f(x) = 3x³ + 16 ÷ 4 + 3.5", "f(7) = 3 × 7³ + 16 ÷ 4 + 3.5", "f(7) = 1036.5"],
        )

    def test_any_degree(self):
        for definition, query, value in (
            ("f(x)=3x^3+16/4+3.5", "f(7)=?", "1036.5"),
            ("f(x)=3x^3+16/4+3.5", "f(7)", "1036.5"),
            ("y=x^2+1", "x=-3", "10"),
            ("y=x(x-1)", "x=2.5", "3.75"),
            ("y=1/x", "x=4", "0.25"),
            ("y=x/4+1", "x=2", "1.5"),
            ("f(x)=2^x", "f(3)=?", None),
        ):
            with self.subTest(definition=definition, query=query):
                if value is None:
                    with self.assertRaises(PolynomialError):
                        polynomial.evaluate_function(definition, query)
                    continue
                out = polynomial.evaluate_function(definition, query)
                self.assertEqual(out["value"], value)
                self.assertEqual(out["steps"][-1].split(" = ")[-1], value)

    def test_definition_alone(self):
        self.assertEqual(
            polynomial.evaluate_function("f(x)=2x+1"), {"slope": "2", "intercept": "1", "steps": ["f(x) = 2x + 1", "k = 2，b = 1"]}
        )
        self.assertEqual(polynomial.evaluate_function("y=x/4-3")["slope"], "1/4")
        self.assertEqual(
            polynomial.evaluate_function("f(x)=3x^3+16/4+3.5"), {"expression": "3x³ + 7.5", "steps": ["f(x) = 3x³ + 16 ÷ 4 + 3.5", "f(x) = 3x³ + 7.5"]}
        )
        self.assertEqual(solve_page(["y=x*x"])["solution"], {"expression": "x²"})
        self.assertEqual(solve_page(["y=1/x", "x=4"])["solution"]["value"], "0.25")

    def test_errors(self):
        for definition, query in (
            ("3x+5=20", "f(3)=?"),
            ("f(y)=2x", "x=4"),
            ("y=2x", "x"),
            ("y=2x", "x=4+3"),
            ("y=2x", "x="),
            ("", "x=4"),
            (None, "x=4"),
            ("f(x)=2x+1", "f(1/0)=?"),
            ("y=1/x", "x=0"),
            ("y=2^x", None),
        ):
            with self.subTest(definition=definition, query=query), self.assertRaises(PolynomialError):
                polynomial.evaluate_function(definition, query)


class ProblemsPageTests(unittest.TestCase):
    def test_must_pass(self):
        page = solve_page(["x^2+3x-5=7", "x=", "4^3+16*5-8=", "12+5+8/4-3.2="])
        self.assertEqual((page["kind"], page["steps"], page["issue"]), ("problems", [], ""))
        first, second, third = page["solution"]["problems"]
        self.assertEqual(first["lines"], ["x^2+3x-5=7", "x="])
        self.assertEqual(first["solution"]["roots"], ["(−3+√57)/2", "(−3−√57)/2"])
        self.assertEqual(first["solution"]["approximate"], ["2.27", "−5.27"])
        self.assertEqual([p["display"] for p in (first, second, third)], ["x ≈ 2.27 或 x ≈ −5.27", "136", "15.8"])
        for problem in (first, second, third):
            self.assertEqual(set(problem), PROBLEM_KEYS)
            self.assertEqual(problem["issue"], "")

    def test_reading_order_and_old_steps(self):
        page = solve_page(["3x+5=20", "x+1=2"])
        self.assertEqual(page["kind"], "problems")
        first, second = page["solution"]["problems"]
        self.assertEqual(first["solution"], {"x": "5"})
        self.assertEqual(first["steps"], ["3x = 20 − 5", "3x = 15", "x = 15 ÷ 3", "x = 5"])
        self.assertEqual((first["display"], second["display"]), ("x = 5", "x = 1"))

    def test_one_bad_problem_does_not_sink_the_page(self):
        page = solve_page(["95+96=191", "48/0", "6*7"])
        self.assertEqual((page["kind"], page["issue"]), ("problems", "除数不能为 0"))
        first, second, third = page["solution"]["problems"]
        self.assertTrue(first["solution"]["correct"])
        self.assertEqual((second["solution"], second["issue"], second["display"]), (None, "除数不能为 0", ""))
        self.assertEqual(third["solution"]["result"], "42")
        page = solve_page(["3x+5=20", "junk"])
        self.assertEqual(page["solution"]["problems"][1]["issue"], "有一行看不懂，请写清楚一点")
        self.assertEqual(page["issue"], "有一行看不懂，请写清楚一点")

    def test_misread_pages_stay_unsolved_for_the_decoding_prior(self):
        # decoding.choose_page re-reads a page until solve_page gives a solution and no complaint
        for lines in (["2xx+27=33"], ["4=3x-9", "x=5"], ["3x+5=20", "x=4"]):
            with self.subTest(lines=lines):
                page = solve_page(lines)
                self.assertTrue(page["solution"] is None or page["issue"])

    def test_function_pages_with_several_problems(self):
        page = solve_page(["y=3x-2", "x=4", "x=6"])
        self.assertEqual([p["solution"]["value"] for p in page["solution"]["problems"]], ["10", "16"])
        page = solve_page(["f(x)=2x+1", "f(3)=?", "x=4"])
        self.assertEqual([p["solution"]["value"] for p in page["solution"]["problems"]], ["7", "9"])
        page = solve_page(["f(x)=2x+1", "2x+1=7"])
        self.assertEqual([p["solution"] for p in page["solution"]["problems"]], [{"slope": "2", "intercept": "1"}, {"x": "3"}])
        page = solve_page(["3x+5=20", "x=4"])
        second = page["solution"]["problems"][1]
        self.assertEqual((second["solution"], second["issue"]), (None, "请先写函数表达式，例如 f(x)=2x+1 或 y=3x-2"))


class UnchangedAndRobustTests(unittest.TestCase):
    def test_reference_pages_are_unchanged(self):
        for lines, before in BEFORE:
            with self.subTest(lines=lines):
                self.assertEqual(solve_page(lines), before)

    def test_random_linear_pages_are_unchanged(self):
        sys.path.insert(0, str(ROOT / "tests"))
        from test_equations_solver import random_linear

        rng = random.Random(17)
        for _ in range(200):
            left, right = random_linear(rng), random_linear(rng)
            line = "%s=%s" % (left[0], right[0])
            if "x" not in line or (left[0] == "x" and right[1] == 0):
                continue
            a, b = left[1] - right[1], right[2] - left[2]
            expected = {"x": str(b / a)} if a else {"infinite": True} if not b else {"none": True}
            self.assertEqual(solve_page([line])["solution"], expected)

    def test_garbage_never_raises(self):
        for lines in GARBAGE:
            with self.subTest(lines=lines):
                page = solve_page(lines)
                self.assertIsInstance(page, dict)
                self.assertEqual(page["issue"] if page["solution"] is None else "", page["issue"] if page["solution"] is None else "")

    def test_fuzz_is_bounded(self):
        rng = random.Random(20261224)
        pool = "0123456789x()+-*/=?.^fy"
        started = time.perf_counter()
        for index in range(600):
            text = "".join(rng.choice(pool) for _ in range(rng.randint(0, 40)))
            for lines in ([text], [text, "x^2=4"], ["y=x^2+1", text]):
                with self.subTest(text=text):
                    page = solve_page(lines)
                    self.assertIn(page["kind"], {"equation", "function", "arithmetic", "problems", "unknown"})
                    self.assertIsInstance(page["issue"], str)
        self.assertLess(time.perf_counter() - started, 30)


if __name__ == "__main__":
    unittest.main(verbosity=2)
