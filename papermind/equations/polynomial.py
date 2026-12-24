"""Exact parser and polynomial machinery for expressions in x with powers and decimals.

Every expression is a rational function of x: (numerator, denominator), polynomials with
Fraction coefficients, lists of lowest degree first. Nothing here raises anything but
PolynomialError and every loop is bounded.
"""

import re
from fractions import Fraction
from math import gcd, isqrt

from .grammar import MAX_LINE, normalize

MAX_DEGREE = 6
MAX_TOKENS = 64
ROOT_CAP = 10 ** 7  # rational roots are searched while |a0| and |an| stay below this
EPS = Fraction(1, 10 ** 9)
MINUS = "−"
_SUPER = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
_SUB = "₀₁₂₃₄₅₆"
_RANK = {"+": 1, "-": 1, "*": 2, "/": 2}
_SYMBOL = {"+": " + ", "-": " − ", "*": " × ", "/": " ÷ "}
_ANSWER = re.compile(r"-?(?:\d+\.?\d*|\.\d+)")

CHARS = "只支持数字、小数点、运算符和未知数 x"
DOT = "小数点写的位置不对"
EMPTY = "算式是空的"
SYNTAX = "算式看不懂，请检查运算符和括号"
TOO_LONG = "算式太长了"
ZERO = "除数不能为 0"
EXPO = "指数只能是 0 到 6 的整数"
TWO_X = "两个 x 不能紧挨着写，相乘请写 *"
DEGREE = "次数太高了，最多支持 6 次"
HARD = "这道题太复杂了，暂时算不出来"


class PolynomialError(ValueError):
    """A line this module cannot handle; args[0] is a short Chinese message."""


ZERO_POLY = [Fraction(0)]
ONE_POLY = [Fraction(1)]


# ---------------------------------------------------------------- polynomials


def _trim(p):
    while len(p) > 1 and not p[-1]:
        p = p[:-1]
    return p


def _poly(values):
    """Polynomial from coefficients of lowest degree first; [] is the zero polynomial."""
    return _trim([Fraction(v) for v in values] or [Fraction(0)])


def _add(p, q):
    size = max(len(p), len(q))
    return _trim([(p[i] if i < len(p) else 0) + (q[i] if i < len(q) else 0) for i in range(size)])


def _mul(p, q):
    if len(p) + len(q) - 2 > MAX_DEGREE:
        raise PolynomialError(DEGREE)
    out = [Fraction(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a:
            for j, b in enumerate(q):
                out[i + j] += a * b
    return _trim(out)


def _divmod(p, q):
    """(quotient, remainder); q is not the zero polynomial."""
    rest, out = list(p), [Fraction(0)] * max(1, len(p) - len(q) + 1)
    while len(rest) >= len(q) and rest != ZERO_POLY:
        k, c = len(rest) - len(q), rest[-1] / q[-1]
        out[k] = c
        for i, v in enumerate(q):
            rest[i + k] -= c * v
        rest = _trim(rest)
    return _trim(out), rest


def _gcd_poly(p, q):
    """Monic gcd of two polynomials; 1 when both are zero."""
    while q != ZERO_POLY:
        p, q = q, _divmod(p, q)[1]
    return [v / p[-1] for v in p] if p != ZERO_POLY else ONE_POLY


def _normal(num, den):
    """num/den in lowest terms, denominator monic; a constant denominator becomes 1."""
    if num == ZERO_POLY:
        return ZERO_POLY, ONE_POLY
    if den != ONE_POLY:
        common = _gcd_poly(num, den)
        if len(common) > 1:
            num, den = _divmod(num, common)[0], _divmod(den, common)[0]
        lead = den[-1]
        num, den = [v / lead for v in num], [v / lead for v in den]
        if len(den) == 1:
            return num, ONE_POLY
    return num, den


def _primitive(p):
    """Same roots, integer coefficients without a common factor, leading coefficient positive."""
    k = 1
    for v in p:
        k = k * v.denominator // gcd(k, v.denominator)
    ints = [int(v * k) for v in p]
    g = 0
    for v in ints:
        g = gcd(g, v)
    if ints[-1] < 0:
        g = -g
    return [Fraction(v // g) for v in ints]


def _squarefree(p):
    """Each distinct factor of p once: the same real roots, all of them simple."""
    return _divmod(p, _gcd_poly(p, [(i + 1) * v for i, v in enumerate(p[1:])]))[0]


def _power(p, exponent):
    out = ONE_POLY
    for _ in range(exponent):
        out = _mul(out, p)
    return out


def _eval(p, x):
    """Value of p at x by Horner's rule."""
    value = Fraction(0)
    for c in reversed(p):
        value = value * x + c
    return value


# ---------------------------------------------------------------- parsing


def _scan(text):
    """(kind, text) tokens of a normalized expression: numbers (3, 3.5, .5, 2.), x, + - * / ^ ( ).

    PolynomialError for any other character, a misplaced point or more than MAX_TOKENS tokens.
    """
    tokens, i, size = [], 0, len(text)
    while i < size:
        ch = text[i]
        if ch.isdigit() or ch == ".":
            start = i
            if ch == "." and (i + 1 == size or not text[i + 1].isdigit() or tokens and tokens[-1][0] == "num"):
                raise PolynomialError(DOT)
            while i < size and text[i].isdigit():
                i += 1
            if i < size and text[i] == ".":
                if i + 1 < size and text[i + 1] == ".":
                    raise PolynomialError(DOT)
                i += 1
                while i < size and text[i].isdigit():
                    i += 1
            tokens.append(("num", text[start:i]))
        elif ch == "x" and tokens and tokens[-1][0] == "x":
            raise PolynomialError(TWO_X)  # xx is a misread * far more often than a product
        elif ch == "x" or ch in "+-*/^()=?":
            tokens.append((ch, ch))
            i += 1
        else:
            raise PolynomialError(CHARS)
        if len(tokens) > MAX_TOKENS:
            raise PolynomialError(TOO_LONG)
    return tokens


class _Reader:
    """Recursive descent over one token list.

    expression = [+|-] term (+|-) term*
    term = factor ((*|/) factor | factor)*, where two neighbouring factors also multiply
    factor = (-|+) factor | power, so a minus binds looser than ^
    power = atom (^ factor)?, right associative
    atom = number | x | ( expression )
    """

    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def head(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self):
        token = self.head()
        self.pos += 1
        return token

    def expression(self):
        sign = ""
        if self.head() and self.head()[0] in "+-":
            sign = self.take()[0]
        node = self.term()
        if sign == "-":
            node = ("neg", node)
        while self.head() and self.head()[0] in "+-":
            op = self.take()[0]
            node = (op, node, self.term())
        return node

    def term(self):
        node = self.factor()
        while True:
            head = self.head()
            if head and head[0] in "*/":
                self.pos += 1
                node = (head[0], node, self.factor())
            elif head and head[0] in "x(" or head and head[0] == "num":  # 3x, 3(x+1), (x+1)(x-1), x4
                node = ("*", node, self.power())
            else:
                return node

    def factor(self):
        if self.head() and self.head()[0] == "-":
            self.pos += 1
            return ("neg", self.factor())
        if self.head() and self.head()[0] == "+":
            self.pos += 1
        return self.power()

    def power(self):
        node = self.atom()
        if self.head() and self.head()[0] == "^":
            self.pos += 1
            return ("^", node, self.factor())
        return node

    def atom(self):
        token = self.take()
        if token is None:
            raise PolynomialError(SYNTAX)
        if token[0] == "num":
            return ("num", token[1])
        if token[0] == "x":
            return ("x",)
        if token[0] == "(":
            node = self.expression()
            if self.take() != (")", ")"):
                raise PolynomialError(SYNTAX)
            return ("(", node)
        raise PolynomialError(SYNTAX)


def _value(node):
    """(numerator, denominator) of one AST node."""
    op = node[0]
    if op == "num":
        return _poly([Fraction(node[1])]), ONE_POLY
    if op == "x":
        return _poly([0, 1]), ONE_POLY
    if op == "(":
        return _value(node[1])
    if op == "neg":
        num, den = _value(node[1])
        return [-v for v in num], den
    if op == "^":
        exponent = _integer(node[2])
        num, den = _value(node[1])
        if (len(num) - 1) * exponent > MAX_DEGREE or (len(den) - 1) * exponent > MAX_DEGREE:
            raise PolynomialError(DEGREE)
        return _normal(_power(num, exponent), _power(den, exponent))
    left, right = _value(node[1]), _value(node[2])
    if op == "+":
        return _normal(_add(_mul(left[0], right[1]), _mul(right[0], left[1])), _mul(left[1], right[1]))
    if op == "-":
        return _normal(_add(_mul(left[0], right[1]), [-v for v in _mul(right[0], left[1])]), _mul(left[1], right[1]))
    if op == "*":
        return _normal(_mul(left[0], right[0]), _mul(left[1], right[1]))
    if right[0] == ZERO_POLY:
        raise PolynomialError(ZERO)
    return _normal(_mul(left[0], right[1]), _mul(left[1], right[0]))


def _integer(node):
    """The exponent of a power as an int from 0 to MAX_DEGREE."""
    num, den = _value(node)
    if len(num) > 1 or len(den) > 1:
        raise PolynomialError(EXPO)
    value = num[0] / den[0]
    if value.denominator != 1 or not 0 <= value <= MAX_DEGREE:
        raise PolynomialError(EXPO)
    return int(value)


def _parse(text):
    """AST of one expression without '='; PolynomialError says what is wrong with it.

    Nodes: ("num", text) | ("x",) | ("(", node) | ("neg", node) | ("^", node, exponent node) |
    (op, left, right) with op in + - * /.
    """
    text = normalize(text)
    if not text:
        raise PolynomialError(EMPTY)
    if len(text) > MAX_LINE:
        raise PolynomialError(TOO_LONG)
    tokens = _scan(text)
    reader = _Reader(tokens)
    node = reader.expression()
    if reader.pos != len(tokens):
        raise PolynomialError(SYNTAX)
    return node


def _ok(text):
    try:
        _parse(text)
    except PolynomialError:
        return False
    return True


def _call(text):
    """A bare call f(…) as a query, or None."""
    return ("query", "f", text[2:-1]) if _ok(text[2:-1]) else None


def parse(text):
    """Classify one line; None when it is not in this grammar, else
    ("equation", left, right) | ("definition", "f" or "y", body) | ("query", "f" or "x", argument)
    | ("blank",) | ("arithmetic", expression, answer text or "").
    """
    text = normalize(text)
    if not text or len(text) > MAX_LINE:
        return None
    left, sign, right = text.partition("=")
    try:
        if not sign:
            if left.startswith("f(") and left.endswith(")") and "x" not in left:
                return _call(left)
            return ("arithmetic", left, "") if "x" not in left and _ok(left) else None
        if "=" in right or not left:
            return None
        if left in ("f(x)", "y"):
            if not right:
                return ("blank",) if left == "y" else None
            return ("definition", "f" if left == "f(x)" else "y", right) if _ok(right) else None
        if left == "x":
            if right in ("", "?"):
                return ("blank",)
            if "x" not in right and _ANSWER.fullmatch(right):
                return ("query", "x", right) if _ok(right) else None
            return None
        if left.startswith("f(") and left.endswith(")") and "x" not in left and right in ("", "?"):
            return _call(left)
        if "x" in text:
            return ("equation", left, right) if right and _ok(left) and _ok(right) else None
        if right and not _ANSWER.fullmatch(right):
            return None
        return ("arithmetic", left, right) if _ok(left) else None
    except PolynomialError:
        return None


def kind(text):
    """One of "equation" | "definition" | "query" | "blank" | "arithmetic", or None."""
    line = parse(text)
    return line[0] if line else None


# ---------------------------------------------------------------- display


def format_value(value):
    """Integer, terminating decimal with the least digits ("15.8"), or "7/3"; ASCII minus."""
    value = Fraction(value)
    if value.denominator == 1:
        return str(value.numerator)
    rest, twos, fives = value.denominator, 0, 0
    while not rest % 2:
        rest, twos = rest // 2, twos + 1
    while not rest % 5:
        rest, fives = rest // 5, fives + 1
    if rest != 1:
        return "%d/%d" % (value.numerator, value.denominator)
    places = max(twos, fives)
    units = str(abs(value.numerator) * 10 ** places // value.denominator).rjust(places + 1, "0")
    return ("-" if value < 0 else "") + units[:-places] + "." + units[-places:]


def _show(value):
    return format_value(value).replace("-", MINUS)


def _root(value):
    """An exact root as the linear solver writes it: "3/2", "−5"."""
    return str(value).replace("-", MINUS)


def _dec2(value):
    """A value rounded to two places: "2.27", "−5.27"."""
    hundredths = round(value * 100)
    return (MINUS if hundredths < 0 else "") + "%d.%02d" % divmod(abs(hundredths), 100)


def _wrap(node, minimum, argument):
    """Parenthesize a child that binds more loosely than its parent."""
    rank = _RANK.get(node[0], 1 if node[0] == "neg" else 3)
    text = _render(node, argument)
    return "(" + text + ")" if rank < minimum else text


def _render(node, argument="x"):
    """Display form as written: × ÷ −, superscripts, 3x³; x replaced by argument."""
    op = node[0]
    if op == "num":
        return format_value(Fraction(node[1]))
    if op == "x":
        return argument
    if op == "(":
        return "(" + _render(node[1], argument) + ")"
    if op == "neg":
        return MINUS + _wrap(node[1], 2, argument)
    if op == "^":
        base = _render(node[1], argument)
        exponent = _integer(node[2])
        return base if exponent == 1 else base + str(exponent).translate(_SUPER)
    if op == "*" and node[1][0] == "num" and node[2][0] in ("x", "^") and argument == "x":
        return _render(node[1], argument) + _render(node[2], argument)
    return _wrap(node[1], _RANK[op], argument) + _SYMBOL[op] + _wrap(node[2], _RANK[op] + 1, argument)


def _term(coef, power):
    """One term of an expanded polynomial: "x³", "6x²", "11x", "6"."""
    text = format_value(coef)
    if not power:
        return text.replace("-", MINUS)
    head = "" if coef == 1 else "(" + text + ")" if "/" in text else text
    return head + "x" + ("" if power == 1 else str(power).translate(_SUPER))


def _poly_text(p):
    """Expanded polynomial, zero terms left out: "x³ − 6x² + 11x − 6"."""
    parts = []
    for power in range(len(p) - 1, -1, -1):
        value = p[power]
        if not value:
            continue
        if parts:
            parts.append(" %s " % ("+" if value > 0 else MINUS))
        elif value < 0:
            parts.append(MINUS)
        parts.append(_term(abs(value), power))
    return "".join(parts) or "0"


# ---------------------------------------------------------------- numbers and functions


def _constant(num, den):
    """The Fraction of an expression that must not depend on x."""
    if len(num) > 1 or len(den) > 1:
        raise PolynomialError("这一行的结果不是一个数")
    return num[0] / den[0]


def evaluate_arithmetic(text, answer=None, mode=None):
    """papermind.arithmetic.evaluate's dict, exact, with decimals and powers.

    text is a numeric line with or without "=answer"; answer and mode are optional and override.
    A result is a decimal when its denominator only has factors 2 and 5, else a fraction.
    """
    text = normalize(text)
    if "=" in text:
        text, _, written = text.partition("=")
        if "=" in written:
            raise PolynomialError("每道题只写一个等号")
        if written or answer is None:
            answer = written
    answer = normalize(answer)
    if mode is None:
        mode = "check" if answer else "calculate"
    if mode not in ("calculate", "check"):
        raise PolynomialError("请选择计算或批改")
    node = _parse(text)
    value = _constant(*_value(node))
    result = format_value(value)
    out = {
        "expression": _render(node),
        "result": result,
        "approx": "",
        "mode": mode,
        "answer": "",
        "correct": None,
    }
    if "/" in result:
        out["approx"] = "≈ " + ("%.6f" % float(value)).rstrip("0").rstrip(".")
    if mode == "check":
        if not answer:
            raise PolynomialError("请在等号右边写下答案")
        if not _ANSWER.fullmatch(answer):
            raise PolynomialError("等号右边请写数字")
        out.update(answer=answer.replace("-", MINUS), correct=Fraction(answer) == value)
    return out


def evaluate_function(definition, query=None):
    """A definition with or without a query.

    {"value", "definition", "at", "steps"} | {"slope", "intercept", "steps"} for a linear
    definition alone | {"expression", "steps"} for any other definition alone.
    """
    line = parse(definition)
    if not line or line[0] != "definition":
        raise PolynomialError("函数表达式请写成 f(x)=2x+1 或 y=3x-2")
    name, body = line[1], _parse(line[2])
    label = "f(x)" if name == "f" else "y"
    steps = ["%s = %s" % (label, _render(body))]
    num, den = _value(body)
    if query is None or query == "":
        if den == ONE_POLY and len(num) <= 2:
            slope, intercept = (num[1] if len(num) > 1 else Fraction(0)), num[0]
            return {
                "slope": str(slope),
                "intercept": str(intercept),
                "steps": steps + ["k = %s，b = %s" % (_show(slope), _show(intercept))],
            }
        expression = _poly_text(num) if den == ONE_POLY else _render(body)
        if expression != _render(body):
            steps.append("%s = %s" % (label, expression))
        return {"expression": expression, "steps": steps}
    line = parse(query)
    if not line or line[0] != "query":
        raise PolynomialError("代入的值请写成 f(3)=? 或 x=3")
    value = _constant(*_value(_parse(line[2])))
    if _eval(den, value) == 0:
        raise PolynomialError("代入后分母为 0，算不出来")
    shown = line[2] if _ANSWER.fullmatch(line[2]) else format_value(value)
    at = shown.replace("-", MINUS)
    inner = "(%s)" % at if shown.startswith("-") or "/" in shown else at
    result = format_value(_eval(num, value) / _eval(den, value))
    if name == "f":
        final = "f(%s) = %s" % (at, _show(Fraction(result)))
        middle = "f(%s) = %s" % (at, _render(body, inner))
    else:
        final = "y = %s" % _show(Fraction(result))
        middle = "x = %s 时，y = %s" % (at, _render(body, inner))
    return {
        "value": result,
        "definition": normalize(definition).partition("=")[2],
        "at": shown,
        "steps": steps + ([] if middle == final else [middle]) + [final],
    }


# ---------------------------------------------------------------- solving


def _root_text(record):
    value, text, about = record
    if value is not None:
        return _root(value)
    return text or _dec2(about)


def _root_step(record):
    """A root after its label: " = 2", " = (−3+√57)/2 ≈ 2.27", " ≈ 2.09"."""
    value, text, about = record
    if value is not None:
        return " = " + _root(value)
    return " = %s ≈ %s" % (text, _dec2(about)) if text else " ≈ " + _dec2(about)


def _approx_list(records):
    """x ≈ 0.64 或 x ≈ 1.67"""
    return " 或 ".join("x%s" % _root_step(record) for record in records)


def _listing(records):
    """x₁ = 2，x₂ = −5"""
    return "，".join("x%s%s" % (_SUB[index + 1], _root_step(record)) for index, record in enumerate(records))


def _tidy(steps):
    """Drop a step that only repeats the one before it."""
    return [step for index, step in enumerate(steps) if index == 0 or step != steps[index - 1]]


def _solution_of(records):
    """{"x": "5"} for one exact root, {"roots": [...]} for several, with "approximate" and "exact"
    lists as soon as one root is irrational or numeric; {"none": True} without real roots.
    """
    records.sort(key=lambda r: r[0] if r[0] is not None else r[2], reverse=True)
    if not records:
        return {"none": True}
    if all(record[0] is not None for record in records):
        if len(records) == 1:
            return {"x": str(records[0][0])}
        return {"roots": [_root(record[0]) for record in records]}
    return {
        "roots": [_root_text(record) for record in records],
        "approximate": [_dec2(record[0] if record[0] is not None else record[2]) for record in records],
        "exact": [record[0] is not None for record in records],
    }


def _square_part(n):
    """(s, m) with n = s²·m; a square factor above 3163² may stay inside m."""
    s, m, d = 1, n, 2
    while d * d <= m and d < 3163:
        exponent = 0
        while not m % d:
            m, exponent = m // d, exponent + 1
        s *= d ** (exponent // 2)
        m *= d ** (exponent % 2)
        d += 1 if d == 2 else 2
    return s, m


def _radical(head, coef, rest, divisor, plus):
    """(−3+√57)/2, √2, (−√3)/2 … for the root (head ± coef·√rest) / divisor."""
    term = "√%d" % rest if coef == 1 else "%d√%d" % (coef, rest)
    body = "%d%s%s" % (head, "+" if plus else "-", term) if head else ("" if plus else "-") + term
    return ("(%s)/%d" % (body, divisor) if divisor != 1 else body).replace("-", MINUS)


def _quadratic(a, b, c):
    """Roots of ax² + bx + c (integers, a > 0), largest first, and the textbook trace."""
    a, b, c = int(a), int(b), int(c)
    disc = b * b - 4 * a * c
    four = -4 * a * c
    middle = (" + %d" % four if four > 0 else " %s %d" % (MINUS, -four)) if four else ""
    steps = [
        "a = %s，b = %s，c = %s" % (_show(a), _show(b), _show(c)),
        "Δ = b² − 4ac = %d%s = %s" % (b * b, middle, _show(disc)),
    ]
    if disc < 0:
        return [], steps + ["Δ < 0，方程没有实数根"]
    if disc == 0:
        root = Fraction(-b, 2 * a)
        return [(root, None, None)], steps + [
            "Δ = 0，方程有两个相等的实数根",
            "x = %s ÷ %s = %s" % (_root(-b), _root(2 * a), _root(root)),
        ]
    side = isqrt(disc)
    if side * side == disc:
        records = [(Fraction(-b + side, 2 * a), None, None), (Fraction(-b - side, 2 * a), None, None)]
    else:
        square, rest = _square_part(disc)
        divisor = gcd(gcd(abs(b), square), 2 * a)
        head, coef, divisor = -b // divisor, square // divisor, 2 * a // divisor
        root = isqrt(rest * 10 ** 8)
        records = [
            (
                None,
                _radical(head, coef, rest, divisor, plus),
                Fraction(head * 10 ** 4 + (root * coef if plus else -root * coef), divisor * 10 ** 4),
            )
            for plus in (True, False)
        ]
    return records, steps + [
        "x = (%s ± %s) ÷ %s" % (_root(-b), _root(side) if side * side == disc else _radical(0, coef, rest, 1, True), _root(2 * a)),
        _listing(records),
    ]


def _factor(root):
    """(x − 1), (x + 2), x, (x − 1/2)."""
    return "x" if not root else "(x %s %s)" % (MINUS if root > 0 else "+", _show(abs(root)))


def _factored(factors, rest):
    """The polynomial as a product: (x − 1)(x² − 5x + 6), x²(x − 3), 2(x − 2)(x + 1)."""
    zeros = factors.count(Fraction(0))
    text = (("x" + ("" if zeros == 1 else str(zeros).translate(_SUPER))) if zeros else "") + "".join(
        _factor(root) for root in factors if root
    )
    if len(rest) > 1:
        return text + "(" + _poly_text(rest) + ")"
    lead = format_value(rest[0])
    return (("(" + lead + ")" if "/" in lead else lead).replace("-", MINUS) + text) if rest != ONE_POLY else text


def _divisors(n):
    out, d = [], 1
    while d * d <= n:
        if not n % d:
            out.append(d)
            if d * d != n:
                out.append(n // d)
        d += 1
    return out


def _rational_root(p):
    """A rational root of an integer polynomial by the rational root theorem, or None."""
    candidates = {
        Fraction(numerator, denominator)
        for numerator in _divisors(abs(int(p[0])))
        for denominator in _divisors(int(p[-1]))
    }
    for candidate in sorted(candidates | {-c for c in candidates}):
        if _eval(p, candidate) == 0:
            return candidate
    return None


def _variations(chain, x, side):
    """Sign changes of a Sturm chain at x, seen from the right (side 1) or the left (side −1)."""
    signs = []
    for index, poly in enumerate(chain):
        value = _eval(poly, x)
        if not value and index == 0:
            value = side * _eval(chain[1], x)
        if value:
            signs.append(1 if value > 0 else -1)
    return sum(1 for u, v in zip(signs, signs[1:]) if u != v)


def _bisect(chain, p, a, b):
    """The one root of p inside the open interval (a, b), within EPS (exactly, when hit)."""
    for _ in range(600):
        if b - a < EPS:
            break
        mid = (a + b) / 2
        if _eval(p, mid) == 0:
            return mid
        if _variations(chain, a, 1) - _variations(chain, mid, -1):
            b = mid
        else:
            a = mid
    return (a + b) / 2


def _real_roots(p):
    """Each distinct real root of a squarefree integer polynomial, within EPS, smallest first.

    Sturm's theorem isolates the roots inside (−M, M); each isolating interval is then bisected.
    """
    chain = [p, [(i + 1) * v for i, v in enumerate(p[1:])]]
    while len(chain[-1]) > 1:
        remainder = [-v for v in _divmod(chain[-2], chain[-1])[1]]
        if remainder == ZERO_POLY:
            break
        chain.append(remainder)
    bound = int(max(abs(v) for v in p[:-1]) / p[-1]) + 2
    out, stack = [], [(Fraction(-bound), Fraction(bound))]
    for _ in range(20000):
        if not stack:
            break
        a, b = stack.pop()
        count = _variations(chain, a, 1) - _variations(chain, b, -1)
        if count <= 0:
            continue
        if count == 1:
            out.append(_bisect(chain, p, a, b))
            continue
        mid = (a + b) / 2
        if _eval(p, mid) == 0:
            out.append(mid)
        stack += [(a, mid), (mid, b)]
    else:
        raise PolynomialError(HARD)
    return sorted(out)


def _higher(p):
    """Roots of a primitive polynomial of degree 3 or more: rational roots factored out first."""
    rest, factors, roots, steps = list(p), [], [], []
    if rest[0] == 0:
        while rest[0] == 0:
            rest, factors = rest[1:], factors + [Fraction(0)]
        roots.append((Fraction(0), None, None))
        steps.append(_factored(factors, rest) + " = 0")
    while len(rest) > 3:
        prim = _primitive(rest)
        if max(abs(int(prim[0])), int(prim[-1])) > ROOT_CAP:
            break
        found = _rational_root(prim)
        if found is None:
            break
        factors.append(found)
        roots.append((found, None, None))
        while True:
            quotient, remainder = _divmod(rest, [-found, 1])
            if remainder != ZERO_POLY:
                break
            rest = quotient
        steps.append(_factored(factors, rest) + " = 0")
    more = []
    if len(rest) == 2:
        prim = _primitive(rest)
        root = -prim[0] / prim[1]
        roots.append((root, None, None))
        steps += ["%s = 0" % _poly_text(prim), "x = %s" % _root(root)]
    elif len(rest) == 3:
        prim = _primitive(rest)
        more, trace = _quadratic(prim[2], prim[1], prim[0])
        steps += ["%s = 0" % _poly_text(prim)] + trace
    elif len(rest) > 3:
        prim = _primitive(rest)
        text, squarefree = "%s = 0" % _poly_text(prim), _primitive(_squarefree(prim))
        if len(squarefree) == 3:  # a repeated quadratic factor: still exact
            steps.append(text + " 可化为 %s = 0" % _poly_text(squarefree))
            more, trace = _quadratic(squarefree[2], squarefree[1], squarefree[0])
            steps += trace
        elif len(squarefree) > 3:
            for value in _real_roots(squarefree):
                candidate = value.limit_denominator(10 ** 6)
                more.append((candidate, None, None) if _eval(squarefree, candidate) == 0 else (None, None, value))
            if more:
                steps.append(text + " 没有有理数根，数值解为 %s" % _approx_list(more))
            else:
                steps.append(text + " 没有实数根")
    roots += more
    roots.sort(key=lambda r: r[0] if r[0] is not None else r[2], reverse=True)
    return roots, steps + ([_listing(roots)] if roots else [])


def _solve_poly(p):
    """Real roots of a primitive integer polynomial, largest first, and its trace."""
    if len(p) == 2:
        root = -p[0] / p[1]
        steps = (
            ["%s = %s" % (_term(p[1], 1), _root(-p[0])), "x = %s ÷ %s" % (_root(-p[0]), _root(p[1]))]
            if p[1] != 1
            else []
        )
        return [(root, None, None)], steps + ["x = %s" % _root(root)]
    if len(p) == 3:
        return _quadratic(p[2], p[1], p[0])
    return _higher(p)


def _close(u, v):
    return abs((u[0] if u[0] is not None else u[2]) - (v[0] if v[0] is not None else v[2])) < Fraction(1, 10 ** 6)


def _exclude(num, den, records):
    """(kept, dropped): the records that are not roots of den, and those den rules out."""
    forbidden, kept = _squarefree(_primitive(den)), num
    while kept != ZERO_POLY and len(_gcd_poly(kept, forbidden)) > 1:
        kept = _divmod(kept, _gcd_poly(kept, forbidden))[0]
    kept = _solve_poly(_primitive(kept))[0] if len(kept) > 1 else []
    return (
        [record for record in records if any(_close(record, other) for other in kept)],
        [record for record in records if not any(_close(record, other) for other in kept)],
    )


def _restricted(node, out=None):
    """Product of the distinct numerator factors of every divisor: where a line is undefined."""
    out = ONE_POLY if out is None else out
    op = node[0]
    if op in ("num", "x"):
        return out
    if op in ("(", "neg", "^"):
        return _restricted(node[1], out)
    if op == "/":
        divisor = _value(node[2])[0]
        common = _gcd_poly(out, divisor)
        return _restricted(node[2], _restricted(node[1], _mul(out, _divmod(divisor, common)[0])))
    return _restricted(node[2], _restricted(node[1], out))


def solve_equation(left_text, right_text=None):
    """Solution of left(x) = right(x), exactly, with a "steps" trace.

    {"x": "5"} | {"roots": [...]} | {"roots": [...], "approximate": [...], "exact": [...]} |
    {"infinite": True} | {"none": True}. "x" keeps the ASCII minus of the linear solver; root
    strings use "−". right_text may be omitted when left_text is the whole line.
    """
    line = normalize(left_text)
    if right_text is None and "=" in line:
        left_text, _, right_text = line.partition("=")
    left_text, right_text = normalize(left_text), normalize(right_text)
    if not left_text or not right_text:
        raise PolynomialError("等号两边都要写上内容")
    if "x" not in left_text + right_text:
        raise PolynomialError("算式中没有未知数 x")
    lhs, rhs = _parse(left_text), _parse(right_text)
    left, right = _value(lhs), _value(rhs)
    front, back = _mul(left[0], right[1]), _mul(right[0], left[1])
    num, den = _add(front, [-v for v in back]), _restricted(rhs, _restricted(lhs))
    steps = ["%s = %s" % (_render(lhs), _render(rhs))]
    if len(den) > 1:
        steps.append("去分母，得 %s = %s" % (_poly_text(front), _poly_text(back)))
    if num == ZERO_POLY:
        return dict({"infinite": True}, steps=_tidy(steps + ["0 = 0", "等式总成立，x 可以取任意值"]))
    num = _primitive(num)
    if len(num) == 1:
        return dict({"none": True}, steps=steps + ["%s = 0" % _poly_text(num), "等式不成立，方程无解"])
    standard = "%s = 0" % _poly_text(num)
    if steps[-1].replace(MINUS, "-").replace(" ", "") != standard.replace(MINUS, "-").replace(" ", ""):
        steps.append("移项，得 " + standard)
    records, trace = _solve_poly(num)
    steps += trace
    if len(den) > 1:
        records, dropped = _exclude(num, den, records)
        steps += ["x = %s 使分母为 0，舍去" % _root_text(record) for record in dropped]
    return dict(_solution_of(records), steps=_tidy(steps))
