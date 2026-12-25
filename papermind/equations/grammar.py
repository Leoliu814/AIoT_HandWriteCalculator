"""Line grammar for handwritten linear equations: normalization, validation and OCR repair."""

import re
import unicodedata

ALPHABET = "0123456789xfy()+-*/=.?"
MAX_LINE = 64
REPAIR_MAX = 40

TRANSLATE = str.maketrans(
    {
        "X": "x",
        "Y": "y",
        "F": "f",
        "×": "*",
        "✕": "*",
        "╳": "*",
        "✖": "*",
        "·": "*",
        "⋅": "*",
        "∗": "*",
        "÷": "/",
        "⁄": "/",
        "∕": "/",
        "−": "-",
        "–": "-",
        "—": "-",
        "－": "-",
        "‒": "-",
        "―": "-",
        "＋": "+",
        "＝": "=",
        "（": "(",
        "）": ")",
        "？": "?",
    }
)
_TOKEN = re.compile(r"\d+(?:\.\d+)?|[xfy()+\-*/=?.]")
_CHARS = frozenset(ALPHABET)
_ANSWER = re.compile(r"-?\d+(?:\.\d+)?")
_FIX = {
    "O": "0",
    "o": "0",
    "Q": "0",
    "l": "1",
    "I": "1",
    "|": "1",
    "!": "1",
    "Z": "2",
    "z": "2",
    "S": "5",
    "s": "5",
    "B": "8",
    "g": "9",
    "q": "9",
    "T": "+",
    "t": "+",
    "†": "+",
    ":": "-",
    "~": "-",
}


DIGITS = "0123456789"


def _times_sign(chars):
    """An x with a digit on both sides is a multiplication sign: 12x7 -> 12*7.

    3x+5, x/3, 12x and 3x(x+1) keep their x: only a digit right after the x turns it into *.
    """
    last = len(chars) - 1
    return [
        "*" if ch == "x" and 0 < i < last and chars[i - 1] in DIGITS and chars[i + 1] in DIGITS else ch
        for i, ch in enumerate(chars)
    ]


def normalize(text):
    """Canonical ASCII: no whitespace, x y f in lower case, look-alike operators as * / - + = ( ).

    Full-width and other digits become ASCII as well. Anything else is kept, so junk stays visible.
    An x between two digits is written as a times sign (12x7 -> 12*7). "" for None.
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    chars = []
    for ch in unicodedata.normalize("NFKC", text).translate(TRANSLATE):
        if ch.isspace() or unicodedata.category(ch) == "Cf":
            continue
        chars.append(str(unicodedata.decimal(ch)) if ch.isdecimal() else ch)
    return "".join(_times_sign(chars))


def looks_like_equation(text):
    """True when the line holds an unknown (x, y or f) and an equals sign."""
    text = normalize(text)
    return "=" in text and any(ch in text for ch in "xfy")


def tokenize(line):
    """Number and single-character tokens of a normalized line, or None for any other character."""
    if len(line) > MAX_LINE or not _CHARS.issuperset(line):
        return None
    return _TOKEN.findall(line)


class _Bad(Exception):
    """Syntax error inside one expression."""


class _Reader:
    """Recursive descent over one token list.

    expression = [+|-] term (+|-) term*
    term = item (*|/ item | item)*, where two neighbouring items multiply: 3x, 2(x+1), (x+1)(x-1)
    item = number | x | ( expression )
    """

    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def head(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def expression(self):
        sign = ""
        if self.head() in ("+", "-"):
            sign, self.pos = self.head(), self.pos + 1
        node = self.term()
        if sign == "-":
            node = ("neg", node)
        while self.head() in ("+", "-"):
            op, self.pos = self.head(), self.pos + 1
            node = (op, node, self.term())
        return node

    def term(self):
        node = self.item()
        while True:
            op = self.head()
            if op in ("*", "/"):
                self.pos += 1
                node = (op, node, self.item())
            elif op in ("x", "(") or (op is not None and op[0].isdigit()):
                node = ("*", node, self.item())
            else:
                return node

    def item(self):
        op = self.head()
        self.pos += 1
        if op == "x":
            return ("x",)
        if op is not None and op[0].isdigit():
            return ("num", op)
        if op == "(":
            node = self.expression()
            if self.head() != ")":
                raise _Bad
            self.pos += 1
            return ("(", node)
        raise _Bad


def parse_expression(tokens):
    """Tree of one token list, or None when the tokens are not an expression in x.

    Nodes: ("num", text), ("x",), ("(", node), ("neg", node), (op, left, right) with op in + - * /.
    """
    reader = _Reader(tokens)
    try:
        node = reader.expression()
    except _Bad:
        return None
    return node if reader.pos == len(tokens) else None


def _call(tokens):
    """Argument tree of tokens shaped f(…), or None; f(x) itself is not a call."""
    if len(tokens) < 3 or tokens[:2] != ["f", "("] or tokens[-1] != ")":
        return None
    inside = tokens[2:-1]
    if "x" in inside:
        return None
    return parse_expression(inside)


def _rest(left, right):
    """Sides of a '=' whose left side is neither f(x), f(…) nor y: an equation or arithmetic."""
    front = parse_expression(left)
    if front is None:
        return None
    if "x" in left or "x" in right:
        back = parse_expression(right)
        return ("equation", front, back) if back else None
    answer = "".join(right)
    if not right or _ANSWER.fullmatch(answer):
        return ("arithmetic", front, answer)
    return None


def _parse(line):
    """parse_line on a line that normalize() has already handled."""
    tokens = tokenize(line)
    if not tokens:
        return None
    parts = [[]]
    for token in tokens:
        if token == "=":
            parts.append([])
        else:
            parts[-1].append(token)
    if len(parts) == 1:
        argument = _call(tokens)
        if argument:
            return ("query", "f", argument)
        tree = parse_expression(tokens)
        return ("arithmetic", tree, "") if tree and "x" not in tokens else None
    if len(parts) != 2:
        return None
    left, right = parts
    if not left:
        return None
    if left == ["f", "(", "x", ")"] or left == ["y"]:
        body = parse_expression(right)
        return ("definition", "f" if left[0] == "f" else "y", body) if body else None
    argument = _call(left)
    if argument:
        return ("query", "f", argument) if right in ([], ["?"]) else None
    if left == ["x"] and right and "x" not in right:
        argument = parse_expression(right)
        if argument and _ANSWER.fullmatch("".join(right)):
            return ("query", "x", argument)
    return _rest(left, right)


def parse_line(text):
    """Classify one line.

    ("equation", left tree, right tree) | ("definition", "f" or "y", body tree) | ("query", "f" or
    "x", argument tree) | ("arithmetic", tree, answer text or "") | None when not in the grammar.
    """
    return _parse(normalize(text))


def valid_text(text):
    """True when normalize(text) is one syntactically valid line."""
    return _parse(normalize(text)) is not None


def _stray(ch):
    return not ch.isalnum()


def _edits(line):
    """Every string one edit away from line, each with a note: (text, note)."""
    out = []
    for i, ch in enumerate(line):
        if ch in _FIX:
            out.append((line[:i] + _FIX[ch] + line[i + 1 :], "%s→%s" % (ch, _FIX[ch])))
        elif ch == "*":
            out.append((line[:i] + "x" + line[i + 1 :], "×→x"))
    for match in re.finditer("==", line):
        out.append((line[: match.start()] + "=" + line[match.end() :], "==→="))
    if line and _stray(line[0]):
        out.append((line[1:], "去掉开头的「%s」" % line[0]))
    if len(line) > 1 and _stray(line[-1]):
        out.append((line[:-1], "去掉末尾的「%s」" % line[-1]))
    return out


def repair(text):
    """Grammar-guided fix of OCR confusions: (valid line or None, edits, note).

    One edit replaces a look-alike (O→0, l→1, T→+, …), turns a × that must be the unknown into x,
    shortens a run of '=' or drops a stray symbol at either end. Nothing is inserted and digits and
    letters stay, so a missing '=' is never invented. At most two edits; fewest wins, then the
    candidate whose edits turn the fewest letters into digits. Nothing found: (None, 0, "无法识别").
    """
    start = normalize(text)
    seen = {start}
    frontier = [(start, ())]
    for depth in range(3):
        good = [(cand, notes) for cand, notes in frontier if _parse(cand)]
        if good:
            good.sort(key=lambda item: (sum(note[-1].isdigit() for note in item[1]), item[0]))
            cand, notes = good[0]
            return cand, depth, "，".join(notes)
        if depth == 2 or len(start) > REPAIR_MAX:
            break
        frontier = [
            (new, notes + (note,))
            for cand, notes in frontier
            for new, note in _edits(cand)
            if new not in seen and not seen.add(new)
        ]
    return None, 0, "无法识别"
