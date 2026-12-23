"""Bounded, exact arithmetic. No eval and no executable input."""

import re
from fractions import Fraction

DISPLAY = str.maketrans({"*": "×", "/": "÷", "-": "−"})
ASCII = str.maketrans({"×": "*", "x": "*", "X": "*", "÷": "/", "−": "-", "＋": "+", "－": "-"})


class InputError(ValueError):
    pass


def canonical(s):
    if not isinstance(s, str) or len(s) > 32:
        raise InputError("算式太长了")
    return s.strip().translate(ASCII)


def format_value(v):
    if v.denominator == 1:
        return str(v.numerator)
    # Terminating decimals with up to six digits after the point.
    if 1000000 % v.denominator == 0:
        whole, remainder = divmod(abs(v.numerator), v.denominator)
        tail = ("%06d" % (remainder * 1000000 // v.denominator)).rstrip("0")
        return ("-" if v < 0 else "") + str(whole) + "." + tail
    return "%d/%d" % (v.numerator, v.denominator)


def solve(text):
    text = canonical(text)
    if not text:
        raise InputError("请先写下算式")
    if len(text) > 18:
        raise InputError("算式部分请控制在 18 个字符内")
    if not re.fullmatch(r"-?[0-9]+(?:[+*/-][0-9]+)*", text):
        raise InputError("请检查运算符，数字之间只写一个运算符")
    parts = re.findall(r"[0-9]+|[+*/-]", text.lstrip("-"))
    term = Fraction(int(parts[0]) * (-1 if text.startswith("-") else 1))
    total = Fraction(0)
    for op, token in zip(parts[1::2], parts[2::2]):
        value = int(token)
        if op == "*":
            term *= value
        elif op == "/":
            if value == 0:
                raise InputError("除数不能为 0")
            term /= value
        else:
            total += term
            term = Fraction(value if op == "+" else -value)
    return total + term


def evaluate(expression, answer="", mode="calculate"):
    if mode not in ("calculate", "check"):
        raise InputError("请选择计算或批改")
    expression = canonical(expression)
    value = solve(expression)
    out = {
        "expression": expression.translate(DISPLAY),
        "result": format_value(value),
        "approx": "",
        "mode": mode,
        "answer": "",
        "correct": None,
    }
    if "/" in out["result"]:
        out["approx"] = "≈ " + ("%.6f" % float(value)).rstrip("0").rstrip(".")
    if mode == "check":
        answer = canonical(answer)
        if not answer:
            raise InputError("请在等号右边写下整数答案")
        if len(answer) > 12 or not re.fullmatch(r"-?[0-9]+", answer):
            raise InputError("等号右边请写整数，含负号最多 12 个字符")
        if value.denominator != 1:
            raise InputError("这道题的结果不是整数，请选择「计算」查看")
        out.update(answer=answer.translate(DISPLAY), correct=int(answer) == value)
    return out
