"""Exact solver for one-variable equations and functions. Fractions only, no eval.

The linear solver runs first and a page it solves is returned unchanged. Whatever it rejects
(powers, decimals in arithmetic, several problems on one page) goes through polynomial.py.
"""

from fractions import Fraction
from itertools import islice
from math import gcd

from ..arithmetic import InputError, evaluate
from . import polynomial
from .grammar import MAX_LINE, normalize, parse_expression, parse_line, repair, tokenize
from .polynomial import PolynomialError

MAX_PAGE = 12
NOT_FUNCTION = "不是一次函数，x 的次数只能是 1"
UNREADABLE = "有一行看不懂，请写清楚一点"
NO_FUNCTION = "请先写函数表达式，例如 f(x)=2x+1 或 y=3x-2"
BOTH_SIDES = "等号两边都要写上内容"
_RANK = {"+": 1, "-": 1, "*": 2, "/": 2}
_SYMBOL = {"+": " + ", "-": " − ", "*": " × ", "/": " ÷ "}


class EquationError(ValueError):
    """A line the solver cannot handle; args[0] is a short Chinese message."""


def _product(p, q):
    """(a, b, c) * (d, e, f) for the forms a·x + b + c/x, or None once x² or 1/x² shows up."""
    a, b, c = p
    d, e, f = q
    if a * d or c * f:
        return None
    return a * e + b * d, a * f + b * e + c * d, b * f + c * e


def _quotient(p, q, inverse):
    """p / q: the divisor is a number, or a bare x term when inverse is allowed."""
    d, e, f = q
    if d or f:
        if not inverse:
            raise EquationError("分母中不能含有 x")
        if e or f:
            raise EquationError("分母中的 x 要单独出现")
        return _product(p, (Fraction(0), Fraction(0), 1 / d))
    if not e:
        raise EquationError("除数不能为 0")
    return tuple(v / e for v in p)


def _form(node, inverse=False):
    """(a, b, c) meaning a·x + b + c/x for one parsed expression; c stays 0 unless inverse."""
    op = node[0]
    if op == "num":
        return Fraction(0), Fraction(node[1]), Fraction(0)
    if op == "x":
        return Fraction(1), Fraction(0), Fraction(0)
    if op == "(":
        return _form(node[1], inverse)
    if op == "neg":
        return tuple(-v for v in _form(node[1], inverse))
    left, right = _form(node[1], inverse), _form(node[2], inverse)
    if op == "+":
        return tuple(u + v for u, v in zip(left, right))
    if op == "-":
        return tuple(u - v for u, v in zip(left, right))
    value = _product(left, right) if op == "*" else _quotient(left, right, inverse)
    if value is None:
        raise EquationError("不是一元一次方程")
    return value


def _linear(expr, inverse=False):
    """Form of one expression in x; EquationError says what is wrong with it."""
    text = normalize(expr)
    if len(text) > MAX_LINE:
        raise EquationError("算式太长了")
    if not text:
        raise EquationError("算式是空的")
    tokens = tokenize(text)
    if tokens is None:
        raise EquationError("只支持数字、运算符和未知数 x")
    tree = parse_expression(tokens)
    if tree is None:
        raise EquationError("算式看不懂，请检查运算符和括号")
    return _form(tree, inverse)


def parse_linear(expr):
    """(a, b) meaning a·x + b for one expression in x; EquationError when it is not linear in x."""
    a, b, _ = _linear(expr)
    return a, b


def _sides(text):
    """(left form, right form, normalized text) of one line holding exactly one '='."""
    text = normalize(text)
    if len(text) > MAX_LINE:
        raise EquationError("算式太长了")
    if "=" not in text:
        raise EquationError("缺少等号")
    left, _, right = text.partition("=")
    if "=" in right:
        raise EquationError("每道题只写一个等号")
    if not left or not right:
        raise EquationError("等号两边都要写上内容")
    if "x" not in text:
        raise EquationError("算式中没有未知数 x")
    return _linear(left, True), _linear(right, True), text


def _solution(left, right):
    """Solution dict for left(x) = right(x); both are (a, b, c) forms."""
    a, b, c = (u - v for u, v in zip(left, right))
    if c:
        if a:
            raise EquationError("不是一元一次方程")
        return {"none": True} if not b else {"x": str(-c / b)}
    if not a:
        return {"infinite": True} if not b else {"none": True}
    return {"x": str(-b / a)}


def solve_equation(text):
    """{"x": "5"} | {"x": "7/3"} | {"infinite": True} | {"none": True} for one line "left=right"."""
    left, right, _ = _sides(text)
    return _solution(left, right)


def _function_form(tree):
    """(slope, intercept) of a function body; division by zero keeps its own message."""
    try:
        a, b, _ = _form(tree)
    except EquationError as exc:
        raise EquationError(str(exc) if str(exc) == "除数不能为 0" else NOT_FUNCTION) from None
    return a, b


def _literal(tree):
    """The text of a (signed) number tree, or "" for anything else."""
    if tree[0] == "num":
        return tree[1]
    return "-" + tree[1][1] if tree[0] == "neg" and tree[1][0] == "num" else ""


def evaluate_function(definition, query):
    """{"value", "definition", "at"} for "f(x)=…" or "y=…" and a query such as "f(3)=?" or "x=4".
    """
    line = parse_line(definition)
    if not line or line[0] != "definition":
        raise EquationError("函数表达式请写成 f(x)=2x+1 或 y=3x-2")
    slope, intercept = _function_form(line[2])
    line = parse_line(query)
    if not line or line[0] != "query":
        raise EquationError("代入的值请写成 f(3)=? 或 x=3")
    value = _form(line[2])[1]
    return {
        "value": str(slope * value + intercept),
        "definition": normalize(definition).partition("=")[2],
        "at": _literal(line[2]) or str(value),
    }


def _show(value):
    return str(value).replace("-", "−")


def _ascii(step):
    """A display step back in the normalized alphabet, without spaces."""
    return step.replace("÷", "/").replace("×", "*").replace("−", "-").replace(" ", "")


def _term(a):
    return "x" if a == 1 else "−x" if a == -1 else _show(a) + "x"


def _side(form, term=_term):
    """a·x + c/x + b with zero terms left out and a minus sign in place of each negative term."""
    a, b, c = form
    parts = []
    for value, piece in ((a, term), (c, lambda v: "%s ÷ x" % _show(v)), (b, _show)):
        if value:
            sign = ("−" if not parts else " − ") if value < 0 else ("" if not parts else " + ")
            parts.append(sign + piece(abs(value)))
    return "".join(parts) or "0"


def _moved(right, moved):
    """right with the constant `moved` taken over to the other side."""
    if not moved:
        return _show(right)
    if not right:
        return _show(-moved)
    return "%s %s %s" % (_show(right), "−" if moved > 0 else "+", _show(abs(moved)))


def _tidy(steps):
    """Drop a step that only repeats the one before it."""
    return [step for i, step in enumerate(steps) if i == 0 or step != steps[i - 1]]


def _divide(value):
    return "(" + _show(value) + ")" if value < 0 or value.denominator != 1 else _show(value)


def _linear_steps(left, right, text):
    """Textbook trace for an equation without 1/x: expand, move terms, combine, isolate x."""
    a, b = left[0], left[1]
    d, e = right[0], right[1]
    if not a and d:
        a, b, d, e = d, e, a, b
    k = 1
    for value in (a, b, d, e):
        k = k * value.denominator // gcd(k, value.denominator)
    unit = not d and k > 1 and a * k == 1 and b.denominator == e.denominator == 1
    if not unit:
        a, b, d, e = (value * k for value in (a, b, d, e))
        k = 1
    term = (lambda coef: "x ÷ %d" % k) if unit else _term
    p, total = a - d, e - b
    steps = []
    both = "%s = %s" % (_side((a, b, 0), term), _side((d, e, 0), term))
    if _ascii(both) != text:
        steps.append(both)
    moved = False
    if d:
        steps.append("%s %s %s = %s" % (term(a), "−" if d > 0 else "+", term(abs(d)), _moved(e, b)))
        moved = True
    elif b and p:
        steps.append("%s = %s" % (term(p), _moved(e, b)))
        moved = True
    if not p:
        verdict = "等式不成立，方程无解" if total else "等式总成立，x 可以取任意值"
        return _tidy(steps + ["0 = %s" % _show(total), verdict])
    if moved:
        steps.append("%s = %s" % (term(p), _show(total)))
    final = "x = %s" % _show(total / p)
    if unit:
        if total:
            steps.append("x = %s × %d" % (_show(total), k))
    elif abs(p) != 1:
        steps.append("x = %s ÷ %s" % (_show(total), _divide(p)))
    return _tidy(steps + [final])


def _inverse_steps(left, right, text):
    """Trace for an equation with x alone in a divisor, such as 48/x = 8."""
    if not left[2]:
        left, right = right, left
    _, b, c = left
    _, e, f = right
    steps = []
    both = "%s = %s" % (_side(left), _side(right))
    if _ascii(both) != text:
        steps.append(both)
    c, e = c - f, e - b
    if b and not f:
        steps.append("%s ÷ x = %s" % (_show(c), _moved(e + b, b)))
    if not e:
        return _tidy(steps + ["%s ÷ x = 0" % _show(c), "除以 x 不可能等于 0，方程无解"])
    combined = "%s ÷ x = %s" % (_show(c), _show(e))
    if not steps or _ascii(steps[-1]) != _ascii(combined):
        steps.append(combined)
    final = "x = %s" % _show(c / e)
    if abs(e) != 1:
        steps.append("x = %s ÷ %s" % (_show(c), _divide(e)))
    return _tidy(steps + [final])


def _render(node, argument="x"):
    """Display form of a parsed expression with x replaced by argument; 2x stays 2x."""
    op = node[0]
    if op == "num":
        return node[1]
    if op == "x":
        return argument
    if op == "(":
        return "(" + _render(node[1], argument) + ")"
    if op == "neg":
        return "−" + _wrap(node[1], 2, argument)
    if op == "*" and node[1][0] == "num" and node[2] == ("x",) and argument == "x":
        return node[1][1] + "x"
    left = _wrap(node[1], _RANK[op], argument)
    return left + _SYMBOL[op] + _wrap(node[2], _RANK[op] + 1, argument)


def _wrap(node, minimum, argument):
    """Parenthesize a child that binds more loosely than its parent."""
    rank = _RANK.get(node[0], 1 if node[0] == "neg" else 3)
    text = _render(node, argument)
    return "(" + text + ")" if rank < minimum else text


def _function_steps(name, body, result):
    """["y = 3x − 2", "x = 4 时，y = 3 × 4 − 2", "y = 10"] in the notation the pupil used."""
    at, value = result["at"], _show(result["value"])
    inner = "(%s)" % _show(at) if at.startswith("-") or "/" in at else at
    head = "%s = %s" % ("f(x)" if name == "f" else "y", _render(body))
    if name == "f":
        middle, final = "f(%s) = %s" % (at, _render(body, inner)), "f(%s) = %s" % (at, value)
    else:
        middle, final = "x = %s 时，y = %s" % (at, _render(body, inner)), "y = %s" % value
    return [head] + ([] if middle == final else [middle]) + [final]


def _arithmetic_page(texts, page):
    """papermind.arithmetic.evaluate on numeric lines: its dict, or {"lines": [...]} for several."""
    page["kind"] = "arithmetic"
    results, issues, steps = [], [], []
    for text in texts:
        expression, _, answer = text.partition("=")
        try:
            out = evaluate(expression, answer, "check" if answer else "calculate")
        except InputError as exc:
            results.append(None)
            issues.append(str(exc))
        else:
            results.append(out)
            steps.append("%s = %s" % (out["expression"], _show(out["result"])))
    page["solution"] = results[0] if len(results) == 1 else {"lines": results}
    page["issue"] = "；".join(dict.fromkeys(issues))
    page["steps"] = steps


def _page_lines(lines):
    """([(normalized text, parse_line or None)], issue) for one page.

    The issue is only set when the page itself is hopeless: unreadable, too long or too many lines.
    """
    if isinstance(lines, (str, bytes, bytearray)):
        lines = [lines]
    try:
        items = list(islice(lines, MAX_PAGE + 1))
    except TypeError:
        return [], "没有识别到算式"
    if len(items) > MAX_PAGE:
        return [], "一次最多写 %d 行" % MAX_PAGE
    out = []
    for item in items:
        if isinstance(item, (bytes, bytearray)):
            item = item.decode("utf8", "ignore")
        if not isinstance(item, str):
            continue
        for piece in item.splitlines():
            if len(piece) > MAX_LINE * 8:
                return out, "算式太长了"
            text = normalize(piece)
            if not text:
                continue
            if len(text) > MAX_LINE:
                return out, "算式太长了"
            line = parse_line(text)
            if line is None and polynomial.kind(text) is None:  # a line of the wider grammar stays
                fixed, _, _ = repair(text)
                if fixed is not None:
                    text, line = fixed, parse_line(fixed)
            out.append((text, line))
    return out, ""


def _solve(items, page):
    """Fill page for the parsed lines of one page; every EquationError becomes an issue."""
    texts = [text for text, _ in items]
    kinds = [line[0] if line else "" for _, line in items]
    if "" in kinds:
        page["issue"] = "有一行看不懂，请写清楚一点"
    elif len(items) == 1:
        _single(items[0], page)
    elif len(items) == 2 and kinds.count("definition") == 1 and kinds.count("query") == 1:
        _function_page(texts, kinds, page)
    elif set(kinds) == {"arithmetic"}:
        _arithmetic_page(texts, page)
    else:
        page["issue"] = "请写一个方程，或一行函数表达式加一行代入的值（如 f(3)=? 或 x=4）"


def _single(item, page):
    """Fill page for a page with exactly one line."""
    text, line = item
    kind = line[0]
    if kind == "arithmetic":
        _arithmetic_page([text], page)
    elif kind == "query":
        page["issue"] = "请先写函数表达式，例如 f(x)=2x+1 或 y=3x-2"
    elif kind == "equation":
        page["kind"] = "equation"
        try:
            left, right, text = _sides(text)
            page["solution"] = _solution(left, right)
            trace = _inverse_steps if left[2] or right[2] else _linear_steps
            page["steps"] = trace(left, right, text)
        except EquationError as exc:
            page["issue"] = str(exc)
    else:
        page["kind"] = "function"
        try:
            slope, intercept = _function_form(line[2])
            page["solution"] = {"slope": str(slope), "intercept": str(intercept)}
            page["steps"] = [
                "%s = %s" % ("f(x)" if line[1] == "f" else "y", _render(line[2])),
                "k = %s，b = %s" % (_show(slope), _show(intercept)),
            ]
        except EquationError as exc:
            page["issue"] = str(exc)


def _function_page(texts, kinds, page):
    """Fill page for one definition and one query, in either order."""
    page["kind"] = "function"
    definition, query = (texts[kinds.index(name)] for name in ("definition", "query"))
    try:
        page["solution"] = evaluate_function(definition, query)
        name, body = parse_line(definition)[1:3]
        page["steps"] = _function_steps(name, body, page["solution"])
    except EquationError as exc:
        page["issue"] = str(exc)


def _unpack(out):
    """(solution without its steps, steps) for a dict of polynomial.py."""
    return {key: value for key, value in out.items() if key != "steps"}, out.get("steps", [])


def _arithmetic(text):
    """(solution, steps, issue) for one arithmetic line: the integer evaluator, else the exact one."""
    expression, _, answer = text.partition("=")
    try:
        out = evaluate(expression, answer, "check" if answer else "calculate")
    except InputError:
        try:
            out = polynomial.evaluate_arithmetic(text)
        except PolynomialError as exc:
            return None, [], str(exc)
    return out, ["%s = %s" % (out["expression"], _show(out["result"]))], ""


def _equation(text):
    """(solution, steps, issue) for one equation: the linear trace when it applies, else polynomial.py."""
    try:
        left, right, normalized = _sides(text)
        solution = _solution(left, right)
        trace = _inverse_steps if left[2] or right[2] else _linear_steps
        return solution, trace(left, right, normalized), ""
    except EquationError:
        pass
    left, _, right = text.partition("=")
    try:
        return _unpack(polynomial.solve_equation(left, right)) + ("",)
    except PolynomialError as exc:
        return None, [], str(exc)


def _linear_function(definition, query):
    """(solution, steps) through the linear machinery; EquationError when it does not apply."""
    line = parse_line(definition)
    if not line or line[0] != "definition":
        raise EquationError("函数表达式请写成 f(x)=2x+1 或 y=3x-2")
    if query is None:
        slope, intercept = _function_form(line[2])
        return {"slope": str(slope), "intercept": str(intercept)}, [
            "%s = %s" % ("f(x)" if line[1] == "f" else "y", _render(line[2])),
            "k = %s，b = %s" % (_show(slope), _show(intercept)),
        ]
    solution = evaluate_function(definition, query)
    return solution, _function_steps(line[1], line[2], solution)


def _function(definition, query):
    """(solution, steps, issue) for a definition with or without a query."""
    if definition is None:
        return None, [], NO_FUNCTION
    try:
        return _linear_function(definition, query) + ("",)
    except EquationError:
        pass
    try:
        return _unpack(polynomial.evaluate_function(definition, query)) + ("",)
    except PolynomialError as exc:
        return None, [], str(exc)


def _split(texts):
    """[(kind, lines, (definition, query) or (None, None))] in reading order.

    A definition takes the query written after it and stays in force for later queries; an
    equation takes the blank (x=) after it; every other line is a problem of its own.
    """
    out, scope, index = [], None, 0
    while index < len(texts):
        text = texts[index]
        after = texts[index + 1] if index + 1 < len(texts) else None
        following = polynomial.kind(after)
        kind, lines, data = polynomial.kind(text), [text], (None, None)
        index += 1
        if kind == "equation" and after in ("x=", "x=?"):
            lines.append(after)
            index += 1
        elif kind == "definition":
            scope, kind, data = index - 1, "function", (text, None)
            if following == "query":
                lines.append(after)
                data, index = (text, after), index + 1
        elif kind == "query":
            kind = "function"
            if following == "definition":  # the value is written above its function
                lines.append(after)
                data, index = (after, text), index + 1
            elif scope is not None:
                lines, data = [texts[scope], text], (texts[scope], text)
        elif kind not in ("equation", "arithmetic"):
            kind = "unknown"
        out.append((kind, lines, data))
    return out


def _display(solution, steps, definition=None):
    """Short answer for one problem: "x = 5", "x ≈ 2.27 或 x ≈ −5.27", "136", "f(7) = 1036.5"."""
    if not solution:
        return ""
    if "x" in solution:
        return "x = " + _show(solution["x"])
    if solution.get("infinite"):
        return "x 可以取任意值"
    if solution.get("none"):
        return "方程无解"
    if "roots" in solution:
        exact = solution.get("exact") or [True] * len(solution["roots"])
        return " 或 ".join(
            "x = %s" % root if ok else "x ≈ %s" % value
            for root, value, ok in zip(solution["roots"], solution.get("approximate") or solution["roots"], exact)
        )
    if "value" in solution:
        return steps[-1] if steps else "f(%s) = %s" % (solution.get("at", "?"), solution["value"])
    if "slope" in solution:
        return "k = %s，b = %s" % (solution["slope"], solution.get("intercept", "0"))
    if "result" in solution:
        return str(solution["result"]) + {True: "  ✓", False: "  ✗"}.get(solution.get("correct"), "")
    if "expression" in solution:
        return "%s = %s" % ("f(x)" if normalize(definition).startswith("f(") else "y", solution["expression"])
    return ""


def _problem(kind, lines, data):
    """One problem of a page: {"kind", "lines", "solution", "display", "steps", "issue"}."""
    definition, query = data
    if kind == "arithmetic":
        solution, steps, issue = _arithmetic(lines[0])
    elif kind == "equation":
        solution, steps, issue = _equation(lines[0])
    elif kind == "function":
        solution, steps, issue = _function(definition, query)
    else:
        solution, steps, issue = None, [], BOTH_SIDES if polynomial.kind(lines[0]) == "blank" else UNREADABLE
    return {
        "kind": kind,
        "lines": lines,
        "solution": solution,
        "display": _display(solution, steps, definition),
        "steps": steps,
        "issue": issue,
    }


def _extended(items, page):
    """Second chance through polynomial.py for a page the linear solver could not solve.

    One problem keeps the page's usual shape; several give kind="problems", each with its own
    solution or issue, and the page issue repeats the issues of the problems it could not solve;
    a page where nothing is solved keeps the linear solver's complaint.
    """
    try:
        problems = [_problem(*problem) for problem in _split([text for text, _ in items])]
    except Exception:
        return
    if len(problems) == 1:
        one = problems[0]
        # a line outside the old grammar reports what the exact solver saw wrong with it
        if one["solution"] is not None or any(line is None for _, line in items):
            page.update(kind=one["kind"], solution=one["solution"], steps=one["steps"], issue=one["issue"])
        return
    if not any(problem["solution"] is not None for problem in problems):
        return
    # The page-level issue keeps decoding's page prior (a solution and no complaint) honest.
    issues = list(dict.fromkeys(problem["issue"] for problem in problems if problem["issue"]))
    page.update(kind="problems", solution={"problems": problems}, steps=[], issue="；".join(issues))


def solve_page(lines):
    """Classify and solve a page; never raises.

    {"kind": "equation" | "function" | "arithmetic" | "problems" | "unknown", "lines": [...],
    "solution": dict or None, "steps": [...], "issue": "" or a Chinese message}. A line that
    fails the grammar goes through grammar.repair first. Several problems give kind="problems"
    with solution={"problems": [{"kind", "lines", "solution", "display", "steps", "issue"},
    ...]}, steps=[] and issue "" when every problem is solved, else the problems' own issues.
    """
    page = {"kind": "unknown", "lines": [], "solution": None, "steps": [], "issue": ""}
    try:
        items, issue = _page_lines(lines)
        page["lines"] = [text for text, _ in items]
        if issue:
            page["issue"] = issue
        elif not items:
            page["issue"] = "没有识别到算式"
        else:
            _solve(items, page)
            if page["issue"] or page["solution"] is None:
                _extended(items, page)
    except Exception:
        page.update(kind="unknown", solution=None, steps=[], issue="这道题无法识别")
    return page
