"""Standalone tests for papermind.equations.decoding and the model backends.

No model is loaded: the CTC decoder runs on synthetic probability arrays, and the backends are
only checked for import, registration and their behaviour without their venv. The integration
test over the scouts' probability dumps is skipped, with a message, when the files are missing.

    .venv/bin/python -m unittest tests.test_equations_decoding -v
"""

import json
import random
import sys
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
from papermind.equations import decoding, ocr
from papermind.equations.decoding import (
    CHARS,
    GRAMMAR,
    choose_page,
    decode_ctc,
    greedy_ctc,
    latex_to_ascii,
    pick_candidate,
    read_probs,
    repair_text,
)
from papermind.equations.grammar import normalize, valid_text
from papermind.equations.solver import solve_page

BAKEOFF = ROOT / "local" / "equations" / "bakeoff"
DUMPS = {
    "paddle_en": BAKEOFF / "paddle" / "probs_en_PP-OCRv5_mobile_rec.npz",
    "paddle_latin": BAKEOFF / "paddle" / "probs_latin_PP-OCRv5_mobile_rec.npz",
    "easyocr": BAKEOFF / "easyocr" / "probs_area64_allow.npz",
}
ALPHA = "\x000123456789xXfy()<>+=*-/?"  # blank, then one class per character; X and x are two classes
DEEP = "(((x)))=1"  # valid for grammar.valid_text, deeper than the decoder's DEPTH
LINES = [
    "3x+5=20", "x=1", "-x=5", "2(x-4)=10", "(x+3)/2=5", "x/3+2=7", "12-3x=0", "5x+2=2x+14",
    "24/x=6", "1.5x+1=2", "4=x*2", "x=4", "x=-4", "x=4+3", "f(x)=2x+1", "y=3x-2", "y=5", "f(x)=x/3",
    "f(3)=?", "f(3)=", "f(3)", "f(-2)=?", "f(0.5)", "f(2+3)=?", "12+7", "12+7=", "12+7=19", "3-7=-4",
    "7/3", "1.5+2.5=4", "(1+2)*3=9", "12", "1000-1=999", "12(x-3)-4(x+1)=0", "48/x=-6", "18=6/x",
    "((x+1))=2", "2x/3+1=5", "x/3+1/2=2", "12x7=84", "2x3x4=24", "(2)(3)x=6", "x2=2", "2(3)=6", "3.5x+1.5=5",
    "y=x/4+1", "4=3x-9",
]
NOT_LINES = [
    "", "3x+5", "3x=5=6", "x=", "=5", "x", "y", "f", "f(x)", "a=5", "y=2y+1", "f(y)=2x", "f(x)=y",
    "f(3)=5", "f(3)=??", "3..5=1", "3.5.6=1", "7.42.3", "91=.0", "1/(x+1", "2**3=8", "3x++5=20",
    "3--2=1", "x=4.", "12+7=10+9", "(11+2)=(11+2)", "3x+5=20junk", "((x))", "2*-3",
    "3.", ".5", "5.", "++x", "f(3)=?=", "x^2+1=0", "3x:5=20", "__import__('os')", "f(3", "9(x+6=81",
    "(2)(3)x", "x2", "3.5x+1.5",  # expressions in x without '=' are not lines
]


def frames(steps, alpha=ALPHA, noise=1e-4):
    """[T, C] probabilities. Every step is a character (0.9), a blank "_<p>", or {class: p};
    every other class gets `noise`."""
    index = {char: position for position, char in enumerate(alpha)}
    rows = []
    for step in steps:
        row = np.full(len(alpha), noise)
        if isinstance(step, dict):
            row[0] = 1.0 - sum(step.values())
            for char, probability in step.items():
                row[index[char]] = probability
        else:
            row[0] = float(step[1:]) if step.startswith("_") else 0.1
            if not step.startswith("_"):
                row[index[step]] = 0.9
        rows.append(row / row.sum())
    return np.array(rows)


def spread(text, repeat=3):
    """Each character of text held for `repeat` frames, a blank frame between characters."""
    steps = []
    for char in text:
        steps += [char] * repeat + ["_0.97"]
    return steps


def brackets():
    """9 X + 6 = 8 1 with ( and ) carrying 42% against < and > at 55%: the argmax is wrong."""
    return frames(
        ["9"] * 3 + [{"<": 0.55, "(": 0.42}] * 3 + ["X"] * 3 + ["+"] * 3 + ["6"] * 3
        + [{">": 0.55, ")": 0.42}] * 3 + ["="] * 3 + ["8"] * 3 + ["1"] * 3
    )


def outcome(lines, answer):
    """True when solve_page(lines) gives the answer written in a probe manifest."""
    page = solve_page(lines)
    if answer.startswith("x="):
        return page["solution"] == {"x": answer[2:]}
    if answer in ("infinite", "none"):
        return page["solution"] == {answer: True}
    if page["kind"] == "function":
        return (page["solution"] or {}).get("value") == answer
    if page["kind"] == "arithmetic" and page["solution"] and "correct" in page["solution"]:
        return page["solution"]["correct"] is True and page["solution"]["result"] == answer
    return False


class NfaTests(unittest.TestCase):
    def test_prefix_oracle(self):
        digits, items = set("0123456789"), set("(0123456789x")
        for prefix, allowed in (
            ("", set("(+-0123456789fxy")),
            ("3", set("(*+-./") | digits | {"=", "x"}),  # a line never starts with 3)
            ("3.", digits),
            ("3.5", set("(*+-/") | digits | {"=", "x"}),
            ("3x", set("(*+-/") | digits | {"=", "x"}),
            ("3x+", items),
            ("3x*", items),
            ("3x/", items),
            ("3x=", set("(+-") | digits | {"x"}),
            ("(", set("(+-") | digits | {"x"}),
            ("(x", set("()*+-/") | digits | {"x"}),
            ("(x+3)", set("(*+-/") | digits | {"=", "x"}),
            ("f", {"("}),
            ("f(", set("(+-") | digits | {"x"}),
            ("f(x", {")"}),
            ("f(x)", {"="}),
            ("f(3", set("()*+-./") | digits),
            ("f(3)", {"="}),
            ("f(3)=", {"?"}),
            ("f(3)=?", set()),
            ("y", {"="}),
            ("y=", set("(+-") | digits | {"x"}),
            ("x=", set("(+-") | digits | {"x"}),
            ("x=-", set("(") | digits | {"x"}),
            ("x=4.", digits),
            ("12+7=", set("(+-") | digits | {"x"}),
            ("12+7=19", set("(*+-./") | digits | {"x"}),
            ("junk", set()),
            ("x" * 65, set()),
        ):
            with self.subTest(prefix=prefix):
                self.assertEqual(GRAMMAR.allowed(prefix), frozenset(allowed))

    def test_completeness_along_a_line(self):
        flags = [GRAMMAR.is_complete("3x+5=20"[: end]) for end in range(9)]
        self.assertEqual(flags, [False, True, False, False, False, False, True, True, True])
        cases = (("f(3)", True), ("f(3)=", True), ("f(3)=?", True), ("9(x+6=81", False), ("9(x+6)=81", True))
        for prefix, complete in cases:
            with self.subTest(prefix=prefix):
                self.assertEqual(GRAMMAR.is_complete(prefix), complete)

    def test_accepts_matches_valid_text(self):
        for text in LINES:
            with self.subTest(text=text):
                self.assertTrue(valid_text(text))
                self.assertTrue(GRAMMAR.accepts(text))
        for text in NOT_LINES:
            with self.subTest(text=text):
                self.assertFalse(valid_text(text))
                self.assertFalse(GRAMMAR.accepts(text))
        for text in (" 3 X ＋ 5 ＝ 20 ", "f(３)＝？", "12X7=84", "３ｘ５"):
            with self.subTest(text=text):
                self.assertTrue(GRAMMAR.accepts(text))
        # the decoder caps the nesting at DEPTH; grammar.valid_text itself does not
        self.assertTrue(valid_text(DEEP))
        self.assertFalse(GRAMMAR.accepts(DEEP))
        self.assertTrue(decoding.LineGrammar(depth=3).accepts(DEEP))

    def test_random_strings_agree_with_valid_text(self):
        rng = random.Random(20261224)
        pool = CHARS + "<>SOlI^"
        for _ in range(4000):
            text = "".join(rng.choice(pool) for _ in range(rng.randint(0, 10)))
            with self.subTest(text=text):
                self.assertEqual(GRAMMAR.accepts(text), valid_text(text))

    def test_every_prefix_of_random_expressions_agrees(self):
        rng = random.Random(7)
        for _ in range(400):
            pieces = []
            for _ in range(rng.randint(1, 4)):
                pieces.append(
                    rng.choice(
                        [
                            "(%d*x+%d)" % (rng.randint(0, 9), rng.randint(0, 20)),
                            str(rng.randint(0, 200)),
                            "%dx" % rng.randint(1, 9),
                            "x",
                            "(%d+%d)" % (rng.randint(0, 9), rng.randint(0, 9)),
                        ]
                    )
                )
                pieces.append(rng.choice("+-*/"))
            pieces.pop()
            text = "".join(pieces) + rng.choice(["", "=", "=", "="])
            for end in range(len(text) + 1):
                prefix = text[:end]
                with self.subTest(prefix=prefix):
                    self.assertEqual(GRAMMAR.is_complete(prefix), valid_text(prefix))

    def test_every_allowed_step_keeps_the_prefix_alive(self):
        rng = random.Random(5)
        for _ in range(300):
            prefix = ""
            for _ in range(rng.randint(1, 12)):
                allowed = GRAMMAR.allowed(prefix)
                if not allowed:
                    break
                prefix += rng.choice(sorted(allowed))
                self.assertNotEqual(GRAMMAR.mask(prefix), 0, prefix)


class CtcTests(unittest.TestCase):
    def test_argmax_is_wrong_but_the_grammar_picks_the_brackets(self):
        probs = brackets()
        self.assertEqual(greedy_ctc(probs, ALPHA), "9<X+6>=81")
        out = decode_ctc(probs, ALPHA)
        self.assertEqual(out["text"], "9(x+6)=81")
        self.assertTrue(out["complete"])
        self.assertTrue(0 < out["score"] <= 1)
        self.assertEqual(out["nbest"][0][0], "9(x+6)=81")
        texts = [text for text, _ in out["nbest"]]
        self.assertEqual(len(texts), len(set(texts)))
        logs = [logp for _, logp in out["nbest"]]
        self.assertEqual(logs, sorted(logs, reverse=True))
        self.assertLessEqual(logs[0], 0)

    def test_classes_outside_the_grammar_are_never_emitted(self):
        # S, $ and K carry most of the mass where 5 and x were written.
        alpha = "\x00" + "0123456789xXS$K()+-*/="
        index = {char: position for position, char in enumerate(alpha)}
        rows = []
        for char, rival in (("5", "S"), ("x", "$"), ("+", "+"), ("4", "K"), ("=", "="), ("1", "1"), ("9", "K")):
            for _ in range(3):
                row = np.full(len(alpha), 1e-5)
                row[0] = 0.2
                row[index[char]] = 0.8 if rival == char else 0.3
                if rival != char:
                    row[index[rival]] = 0.5
                rows.append(row / row.sum())
        probs = np.array(rows)
        self.assertEqual(greedy_ctc(probs, alpha), "S$+K=1K")
        self.assertEqual(decode_ctc(probs, alpha)["text"], "5x+4=19")

    def test_repeated_digits_need_a_blank_in_between(self):
        # 1 1 _ 1 1: four frames of "1" with one blank between are two characters.
        probs = frames(
            ["1"] * 2 + ["_0.6"] + ["1"] * 2 + ["_0.99"]
            + ["x"] * 4 + ["_0.99"] + ["+"] * 3 + ["_0.99"] + ["2"] * 3 + ["_0.99"]
            + ["="] * 3 + ["_0.99"] + ["2"] * 5 + ["_0.99"] + ["4"] * 3
        )
        self.assertEqual(greedy_ctc(probs, ALPHA), "11x+2=24")
        out = decode_ctc(probs, ALPHA)
        self.assertEqual(out["text"], "11x+2=24")
        # without the blank the run of "1" is one character; four frames of x are one x
        solid = frames(["1"] * 4 + ["_0.99"] + ["x"] * 4 + ["_0.99"] + ["2"] * 3, noise=1e-8)
        out = decode_ctc(solid, ALPHA)
        self.assertFalse(out["complete"])
        self.assertEqual(out["partial"], "1*2")  # the times rule applies to prefixes too
        self.assertEqual(decode_ctc(frames(spread("11x+2=24")), ALPHA)["text"], "11x+2=24")
        self.assertEqual(decode_ctc(frames(spread("100-1=99")), ALPHA)["text"], "100-1=99")

    def test_length_prior(self):
        probs = frames(spread("11x+2=24"))
        for penalty in (0.0, 0.05, 0.5, {digit: 0.05 for digit in "0123456789"}, {")": 3.0}):
            with self.subTest(penalty=penalty):
                self.assertEqual(decode_ctc(probs, ALPHA, length_penalty=penalty)["text"], "11x+2=24")
        plain = decode_ctc(probs, ALPHA)
        self.assertEqual(plain["score"], round(float(np.exp(plain["nbest"][0][1] / len("11x+2=24"))), 4))
        self.assertEqual(decoding.LENGTH_PENALTY.keys(), set("0123456789"))

    def test_unfinished_prefix_is_reported_not_accepted(self):
        # nothing complete can be had at a reasonable cost: the best prefix is reported, no line
        out = decode_ctc(frames(spread("9(x+6"), noise=1e-8), ALPHA)
        self.assertEqual((out["text"], out["complete"], out["nbest"], out["partial"]), ("", False, [], "9(x+6"))
        # a cheap completion exists (drop the x): it wins, as it does on real crops
        out = decode_ctc(frames(spread("3x+5="), noise=1e-8), ALPHA)
        self.assertEqual((out["text"], out["complete"], out["partial"]), ("3+5=", True, "3x+5="))
        out = decode_ctc(frames(spread("3x+5=2")), ALPHA)
        self.assertEqual((out["text"], out["complete"]), ("3x+5=2", True))

    def test_x_between_digits_follows_the_times_rule(self):
        self.assertEqual(decode_ctc(frames(spread("12x7=84")), ALPHA)["text"], "12*7=84")
        self.assertEqual(decode_ctc(frames(spread("3x+5=20")), ALPHA)["text"], "3x+5=20")
        self.assertEqual(decode_ctc(frames(spread("3X(x+1)=8")), ALPHA)["text"], "3x(x+1)=8")

    def test_edge_cases(self):
        self.assertEqual(decode_ctc(np.zeros((0, len(ALPHA))), ALPHA)["text"], "")
        with self.assertRaises(ValueError):
            decode_ctc(np.zeros((3, 5)), ALPHA)
        out = decode_ctc(frames(["_1.0"] * 10), ALPHA)  # every frame blank: the empty line is not a line
        self.assertEqual((out["text"], out["complete"], out["partial"]), ("", False, ""))
        raw = frames(spread("7/3")) * 2.0  # rows that do not sum to one are renormalised
        self.assertEqual(decode_ctc(raw, ALPHA)["text"], "7/3")
        self.assertEqual(decode_ctc(frames(spread("7/3")), list(ALPHA))["text"], "7/3")
        self.assertEqual(decode_ctc(frames(spread("f(3)=?")), ALPHA)["text"], "f(3)=?")
        narrow = decode_ctc(brackets(), ALPHA, beam=1)
        self.assertEqual(narrow["text"], "9(x+6)=81")

    def test_read_probs_fields(self):
        result = read_probs(brackets(), ALPHA)
        self.assertEqual(result["text"], "9(x+6)=81")
        self.assertTrue(0 < result["score"] <= 1)
        self.assertEqual(result["raw"], "9<X+6>=81")
        self.assertEqual(
            (result["decoded"], result["repaired"], result["edits"], result["note"]),
            ("9(x+6)=81", False, 0, ""),
        )
        self.assertEqual(result["nbest"][0][0], "9(x+6)=81")
        self.assertEqual(set(result), {"text", "score", "raw", "decoded", "repaired", "edits", "note", "nbest"})
        nothing = read_probs(frames(spread("<><>"), noise=1e-8), ALPHA)  # only classes outside the grammar
        self.assertEqual((nothing["text"], nothing["score"], nothing["repaired"]), ("", 0.0, False))


class RepairTextTests(unittest.TestCase):
    def test_valid_lines_are_untouched(self):
        untouched = ("3x+5=20", " 3 X ＋ 5 ＝ 20 ", "(X+10)÷3=9", "5×3=15", "2·x=6", "3✕4=12", "12X7=84", "48/x=8",
                     "y=3x-2", "f(3)=?")
        for raw in untouched:
            with self.subTest(raw=raw):
                self.assertEqual(
                    repair_text(raw),
                    {"text": normalize(raw), "edits": 0, "note": "", "score": 1.0, "raw": raw},
                )
                self.assertTrue(valid_text(normalize(raw)))

    def test_observed_confusions(self):
        for raw, text, edits, note in (
            ("9<X+6>=81", "9(x+6)=81", 2, "尖括号→圆括号"),  # ( read as <, ) read as >
            ("<x+10)/3=7", "(x+10)/3=7", 1, "尖括号→圆括号"),
            ("8<x+8>=52", "8(x+8)=52", 2, "尖括号→圆括号"),
            ("4<x-2=32", "4(x-2)=32", 2, "尖括号→圆括号，补上右括号"),
            ("9(x+6=81", "9(x+6)=81", 1, "补上右括号"),  # ) dropped before =
            ("4(x-2=32", "4(x-2)=32", 1, "补上右括号"),
            # ) and the division sign merged into one glyph
            ("(x+10/3=9", "(x+10)/3=9", 1, "补上右括号"),
            ("12+7====19", "12+7=19", 3, "重复的等号→一个"),
            ("3x+5=2O", "3x+5=20", 1, "O→0"),  # 5 read as S or $, 2 as z: grammar.repair
            ("x+z3=40", "x+23=40", 1, "z→2"),
            ("5x+4=5S", "5x+4=55", 1, "S→5"),
            ("x+/5=16", "", 0, "无法识别"),  # 1 read as /: a digit is never changed
        ):
            with self.subTest(raw=raw):
                out = repair_text(raw)
                self.assertEqual((out["text"], out["edits"], out["note"]), (text, edits, note))
                self.assertEqual(out["raw"], raw)
                self.assertEqual(out["score"], round(0.8 ** edits, 4) if text else 0.0)
                self.assertEqual(bool(text), valid_text(text))

    def test_never_changes_digits_or_invents_an_equals(self):
        for raw in ("3x+5", "3x520", "2x 10", "x+1", "f(x)2x+1", "y3x", "3*+5", "3x+=5"):
            with self.subTest(raw=raw):
                out = repair_text(raw)
                self.assertNotIn("=", out["text"])
        for raw in ("43+19=92", "3x+5=21", "x+15=16", "8x+40=2x+10", "4x=4"):
            with self.subTest(raw=raw):
                self.assertEqual(repair_text(raw)["text"], raw)  # wrong digits stay wrong
        self.assertEqual(repair_text("3x520")["text"], "3*520")
        self.assertEqual(repair_text("3x+5")["text"], "")

    def test_missing_bracket_goes_to_the_natural_place(self):
        for raw, text in (
            ("(x+14/2=8", "(x+14)/2=8"),
            ("2(x-7=4", "2(x-7)=4"),
            ("(x+4/2=3", "(x+4)/2=3"),
            ("(x+26=7", "(x+26)=7"),
            ("8(X+8=104", "8(x+8)=104"),
            ("f(3=?", "f(3)=?"),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(repair_text(raw)["text"], text)
        # one bracket too many is not guessed away
        self.assertEqual(repair_text("6x+5>-60")["text"], "")
        self.assertEqual(repair_text("8x+8)=52")["text"], "")

    def test_odd_input(self):
        for raw in (None, "", "   ", 12, b"3x+5=20", "junk", "a=b", "x" * 80, "(", "((((", "<", ">"):
            with self.subTest(raw=raw):
                out = repair_text(raw)
                self.assertEqual(set(out), {"text", "edits", "note", "score", "raw"})
                self.assertTrue(out["text"] == "" or valid_text(out["text"]))
                self.assertEqual(bool(out["text"]), out["score"] > 0)
        self.assertEqual(repair_text(None), {"text": "", "edits": 0, "note": "无法识别", "score": 0.0, "raw": ""})
        self.assertEqual(repair_text(12)["text"], "12")
        started = time.perf_counter()
        for raw in ("3x+", "((", "<" * 20, "3x+5=2O" * 5):
            repair_text(raw)
        self.assertLess(time.perf_counter() - started, 2)

    def test_pick_candidate(self):
        self.assertEqual(pick_candidate([("9<x-5>=90", 1.0), ("9(x-5)=90", 1.0)])["text"], "9(x-5)=90")
        self.assertEqual(pick_candidate([("4=x/4+5", 1.0), ("y=x/4+5", 1.0)])["text"], "4=x/4+5")  # a tie keeps the first
        self.assertEqual(pick_candidate([("Sx+4=19", 1.0)])["text"], "5x+4=19")
        self.assertEqual(pick_candidate([("8(x+6", 1.0), ("8x+6=80", 1.0)])["text"], "8x+6=80")  # unreadable last
        self.assertEqual(pick_candidate(["3x+5=20", "3x+5=2O"])["text"], "3x+5=20")
        self.assertEqual(pick_candidate([("3x+5=20", 0.2), ("3x+5=2O", 0.9)])["text"], "3x+5=20")
        self.assertEqual(pick_candidate([("3x+5=2O", 0.9), ("3x+5=2OS", 0.2)])["edits"], 1)  # fewest edits first
        self.assertEqual(pick_candidate([("9<x+6=81", 1.0), ("9(x+6=81", 0.5)])["edits"], 1)
        self.assertEqual(pick_candidate([("9<x+6=81", 1.0), ("4=3x-9", 0.5)])["text"], "4=3x-9")
        self.assertEqual(pick_candidate([]), {"text": "", "score": 0.0, "raw": "", "edits": 0})
        best = pick_candidate([("Sx+4=19", 0.6)])
        self.assertEqual(best, {"text": "5x+4=19", "score": round(0.6 * 0.8, 4), "raw": "Sx+4=19", "edits": 1})

    def test_latex_to_ascii(self):
        for latex, text in (
            (r"9 \times x+27=33", "9 * x+27=33"),
            (r"x \div 9+10=16", "x / 9+10=16"),
            (r"\frac{x+3}{2}=5", "(x+3)/(2)=5"),
            (r"\dfrac{1}{2}+\frac{2}{\frac{3}{4}}", "(1)/(2)+(2)/((3)/(4))"),
            (r"\left( x+3 \right)=7", "( x+3 )=7"),
            (r"$3\mathbf{x}+5=20$", "3x+5=20"),
            (r"9 \langle x-5 \rangle=9 0", "9 < x-5 >=9 0"),
            (r"4 \cdot 5=20", "4 * 5=20"),
            (r"3x \ne 4", "3x != 4"),
            (r"x \le y", "x <= y"),
            (r"2\quad+\qquad 2", "2 +  2"),
            (r"5x+4=\textcircled{1}", "5x+4=\\textcircled1"),
            (r"\[ 7/3 \]", "[ 7/3 ]"),
        ):
            with self.subTest(latex=latex):
                self.assertEqual(latex_to_ascii(latex), text)
        self.assertEqual(latex_to_ascii(None), "")
        self.assertEqual(repair_text(latex_to_ascii(r"9 \langle x-5 \rangle=9 0"))["text"], "9(x-5)=90")
        self.assertEqual(repair_text(latex_to_ascii(r"\frac{x+3}{2}=5"))["text"], "(x+3)/(2)=5")
        for latex in (r"x^{2}=4", r"x^2=4", r"x^{2}+1=0"):  # never a valid linear line
            with self.subTest(latex=latex):
                self.assertFalse(valid_text(latex_to_ascii(latex)))
                self.assertEqual(repair_text(latex_to_ascii(latex))["text"], "")


class PageTests(unittest.TestCase):
    @staticmethod
    def line(text, logp, *others):
        return {"text": text, "score": 0.5, "nbest": [(text, logp)] + [(other, logp - gap) for other, gap in others]}

    def test_solvable_pages_are_left_alone(self):
        results = [self.line("3x+5=20", -2.0, ("3x+5=21", 3.0)), self.line("12+7=19", -1.0)]
        before = [dict(result) for result in results]
        self.assertEqual(choose_page(results), before)
        self.assertEqual(choose_page([]), [])
        blank = {"text": "", "score": 0.0, "nbest": []}
        self.assertEqual(choose_page([dict(blank)]), [blank])

    def test_other_reading_is_taken_when_the_page_does_not_solve(self):
        page = choose_page([self.line("2xx+27=33", -2.0, ("2*x+27=33", 1.5))])
        self.assertEqual(page[0]["text"], "2*x+27=33")
        self.assertTrue(page[0]["page"])
        self.assertEqual(page[0]["score"], round(float(np.exp(-3.5 / len("2*x+27=33"))), 4))
        self.assertEqual(solve_page([page[0]["text"]])["solution"], {"x": "3"})
        page = choose_page([self.line("4=3x-9", -3.0, ("y=3x-9", 2.0)), self.line("x=5", -1.0)])
        self.assertEqual([result["text"] for result in page], ["y=3x-9", "x=5"])
        self.assertNotIn("page", page[1])
        self.assertEqual(solve_page([result["text"] for result in page])["solution"]["value"], "6")

    def test_margin_window_and_size_limits(self):
        page = choose_page([self.line("2xx+27=33", -2.0, ("2*x+27=33", 8.0))])  # too far below the best
        self.assertEqual(page[0]["text"], "2xx+27=33")
        self.assertNotIn("page", page[0])
        many = [self.line("2xx+27=33", -2.0, ("2*x+27=33", 1.0)) for _ in range(4)]
        self.assertEqual([result["text"] for result in choose_page(many)], ["2xx+27=33"] * 4)
        silent = {"text": "", "score": 0.0, "nbest": []}  # nothing complete was decoded
        self.assertEqual(choose_page([silent, self.line("x=5", -1.0)]), [silent, self.line("x=5", -1.0)])


class BackendTests(unittest.TestCase):
    """The backends without their venvs: import, registration, and the pieces that need no model."""

    def error(self, call):
        """The ImportError that call raises."""
        with self.assertRaises(ImportError) as caught:
            call()
        return str(caught.exception)

    def test_registration(self):
        from papermind.equations import backend_p2t, backend_paddle, backend_vision

        backends = (
            (backend_paddle, "paddle", backend_paddle.PaddleOCR),
            (backend_p2t, "p2t", backend_p2t.Pix2Text),
            (backend_vision, "vision", backend_vision.AppleVision),
        )
        for module, name, cls in backends:
            with self.subTest(name=name):
                self.assertIn(name, ocr.BACKENDS)
                self.assertEqual(ocr.BACKENDS[name], module.__name__)
                self.assertIs(ocr._backend_class(module), cls)
                self.assertTrue(issubclass(cls, ocr.LineOCR))
                self.assertEqual(cls.name, name)

    def test_missing_dependencies_raise_import_error(self):
        from papermind.equations import backend_p2t, backend_paddle, backend_vision

        self.assertIn("找不到", self.error(lambda: backend_paddle.PaddleOCR(model="no_such_model")))
        for module, name, build, needle in (
            ("paddle", "paddle", backend_paddle.PaddleOCR, ".venv-eq-paddle"),
            ("pix2text", "p2t", backend_p2t.Pix2Text, ".venv-eq-p2t"),
            ("Vision", "vision", backend_vision.AppleVision, "pyobjc"),
        ):
            try:
                __import__(module)
            except ImportError:  # the venv of this backend is not the one running the tests
                with self.subTest(module=module):
                    self.assertIn(needle, self.error(build))
                    self.assertIn(needle, self.error(lambda: ocr.make_ocr(name)))
        if sys.platform != "darwin":
            self.assertEqual(self.error(backend_vision.AppleVision), "此平台没有 Apple Vision")

    def test_stock_resize_matches_the_scout(self):
        import cv2
        from papermind.equations import backend_paddle

        rng = np.random.default_rng(1)
        gray = rng.integers(0, 256, (71, 503), dtype=np.uint8)
        bgr = np.repeat(gray[:, :, None], 3, axis=2)  # what cv2.imread gives for a gray PNG
        height, width = 48, 320
        target = int(height * max(width / height, gray.shape[1] / gray.shape[0]))
        wanted = np.ceil(height * gray.shape[1] / gray.shape[0])  # the scout's formula, written out again
        resized = target if wanted > target else int(wanted)
        planar = cv2.resize(bgr, (resized, height)).astype("float32").transpose(2, 0, 1) / 255
        expected = np.zeros((3, height, target), dtype=np.float32)
        expected[:, :, :resized] = (planar - 0.5) / 0.5
        got = backend_paddle.stock_resize(gray)
        self.assertEqual(got.shape, (1, 3, 48, target))
        self.assertTrue(np.allclose(got[0], expected, atol=1e-5))
        self.assertEqual(backend_paddle.stock_resize(np.zeros((40, 60), np.uint8)).shape, (1, 3, 48, 320))
        self.assertEqual(backend_paddle.stock_resize(np.zeros((40, 9000), np.uint8)).shape[-1], 3200)

    def test_decoding_speed_on_random_probabilities(self):
        rng = np.random.default_rng(3)
        probs = rng.random((40, 438))
        probs /= probs.sum(axis=1, keepdims=True)
        alphabet = ["<blank>"] + list(CHARS) + ["c%d" % i for i in range(438 - 1 - len(CHARS))]
        started = time.perf_counter()
        for _ in range(20):
            decode_ctc(probs, alphabet)
        self.assertLess((time.perf_counter() - started) / 20, 0.2)


class DumpIntegrationTests(unittest.TestCase):
    """Over the scouts' probability dumps: constrained decoding must not do worse than the raw text."""

    @staticmethod
    def samples():
        with open(ROOT / "local" / "equations" / "probe" / "manifest.json", encoding="utf8") as handle:
            manifest = json.load(handle)["samples"]
            return {(sample["id"], index): sample for sample in manifest for index in range(len(sample["crops"]))}

    def check(self, name):
        path = DUMPS[name]
        if not path.exists():
            self.skipTest("概率文件还没有生成，跳过集成测试：%s" % path)
        samples = self.samples()
        pages, raw = {}, {"exact": 0, "solved": 0}
        with np.load(path, allow_pickle=False) as dump:
            alphabet = [str(label) for label in dump["alphabet"]]
            blank = int(np.asarray(dump["blank_index"]).reshape(-1)[0])
            for key, text in zip(dump["keys"], dump["text"]):
                key, text = str(key), str(text)
                sample = samples[(key[:-2], int(key[-1]))]
                truth = normalize(sample["lines"][int(key[-1])])
                raw["exact"] += normalize(text) == truth
                result = read_probs(dump[key], alphabet, blank=blank)
                pages.setdefault(key[:-2], {"answer": sample["answer"], "raw": [], "new": []})
                pages[key[:-2]]["raw"].append(repair_text(text)["text"])
                pages[key[:-2]]["new"].append(result)
        raw["solved"] = sum(outcome(page["raw"], page["answer"]) for page in pages.values())
        exact = solved = 0
        for key, page in pages.items():
            for index, result in enumerate(page["new"]):
                exact += result["text"] == normalize(samples[(key, index)]["lines"][index])
            solved += outcome([result["text"] for result in choose_page(page["new"])], page["answer"])
        return raw, exact, solved, len(samples), len(pages)

    def check_not_worse(self, name):
        """Constrained decoding is never below text repair on the same dump: lines and pages."""
        raw, exact, solved, crops, pages = self.check(name)
        self.assertGreaterEqual(exact, raw["exact"], "constrained %d < raw %d of %d crops" % (exact, raw["exact"], crops))
        self.assertGreaterEqual(solved, raw["solved"], "page step %d < text repair %d of %d pages" % (solved, raw["solved"], pages))

    def test_paddle_en_dump(self):
        self.check_not_worse("paddle_en")

    def test_paddle_latin_dump(self):
        self.check_not_worse("paddle_latin")

    def test_easyocr_dump(self):
        self.check_not_worse("easyocr")


if __name__ == "__main__":
    unittest.main(verbosity=2)
