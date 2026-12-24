"""Robust line reading on top of grammar.py: a prefix oracle, constrained CTC decoding, text repair.

The line grammar is compiled once into a small NFA (Thompson construction, edges labelled with
character sets). For any prefix the NFA tells which characters may follow and whether the prefix is
already a complete line. decode_ctc lets a CTC beam search emit only allowed characters, so
confusions outside the grammar (``<`` for ``(``, ``S`` for ``5``) can no longer be produced;
repair_text does the same for a backend's single best string.
"""

import heapq
import itertools
import math
import re

import numpy as np

from . import grammar
from .grammar import ALPHABET, MAX_LINE, normalize, valid_text
from .solver import solve_page

DEPTH = 2  # nesting of parentheses the decoder allows
CHARS = "0123456789xfy()+-*/=.?"  # the grammar's characters, fixed order
BEAM = 30
NBEST = 10
# A mild prior against run-on digits such as 3+2 read as 32 (0 switches it off); swept in eq_eval.py.
LENGTH_PENALTY = {digit: 0.05 for digit in grammar.DIGITS}
REPAIR_PENALTY = 0.8  # score factor per repair edit, the same as pipeline.REPAIR_PENALTY
ENTRY_FLOOR = 1e-7  # hypotheses and characters below this fraction of the best are dropped
COMPLETE_FLOOR = 1e-3  # a complete line this far below the best hypothesis is not taken as read
LABEL_FLOOR = 0.0  # a character needs at least this probability on a frame to be emitted there
PAGE_WINDOW = 5  # n-best readings considered per line when a page does not solve
PAGE_MARGIN = 4.0  # nats of path probability a page may give up to become solvable
_DIGITS = grammar.DIGITS
_POSITION = {char: index for index, char in enumerate(CHARS)}


# ------------------------------------------------------------------ NFA
class NFA:
    """Tiny Thompson NFA. Fragments are (start, end) state ids; edges carry sets of characters."""

    def __init__(self):
        self.edges = []  # state -> [(frozenset of characters, target)]
        self.eps = []  # state -> [target]

    def state(self):
        self.edges.append([])
        self.eps.append([])
        return len(self.eps) - 1

    def char(self, chars):
        """One edge for any of chars."""
        start, end = self.state(), self.state()
        self.edges[start].append((frozenset(chars), end))
        return start, end

    def concat(self, *parts):
        for (_, end), (start, _) in zip(parts, parts[1:]):
            self.eps[end].append(start)
        return parts[0][0], parts[-1][1]

    def alt(self, *parts):
        start, end = self.state(), self.state()
        for head, tail in parts:
            self.eps[start].append(head)
            self.eps[tail].append(end)
        return start, end

    def star(self, part):
        start, end = self.state(), self.state()
        head, tail = part
        self.eps[start] += [head, end]
        self.eps[tail] += [head, end]
        return start, end

    def opt(self, part):
        start, end = self.state(), self.state()
        head, tail = part
        self.eps[start] += [head, end]
        self.eps[tail].append(end)
        return start, end


class _Builder:
    """Expressions as grammar._Reader reads them.

    expression = [+|-] term (+|-) term*,  term = item (*|/ item | item)*,  item = number | x | (expression).
    A term is built per layer: layer 0 has not read an x yet and jumps to layer 1 as soon as it
    does, so the fragment from the layer-0 entry to the layer-1 exit accepts exactly the
    expressions that contain an x.
    A fragment is never shared between terms or between alternatives of the line: the end state of
    a shared fragment would lead everywhere at once, and a prefix could reach the accept state
    before the line is finished.
    """

    def __init__(self, nfa):
        self.nfa = nfa
        self.memo = {}

    def _number(self):
        nfa = self.nfa
        whole = nfa.concat(nfa.char(_DIGITS), nfa.star(nfa.char(_DIGITS)))
        frac = nfa.concat(nfa.char("."), nfa.char(_DIGITS), nfa.star(nfa.char(_DIGITS)))
        nfa.eps[whole[1]].append(frac[0])
        return whole[0], (whole[1], frac[1])

    def decimal(self):
        """-?digits(.digits)? as one fragment, the shape of grammar._ANSWER."""
        nfa = self.nfa
        whole = nfa.concat(nfa.opt(nfa.char("-")), nfa.char(_DIGITS), nfa.star(nfa.char(_DIGITS)))
        frac = nfa.concat(nfa.char("."), nfa.char(_DIGITS), nfa.star(nfa.char(_DIGITS)))
        start, end = nfa.state(), nfa.state()
        nfa.eps[start].append(whole[0])
        nfa.eps[whole[1]] += [frac[0], end]
        nfa.eps[frac[1]].append(end)
        return start, end

    def top(self, depth, layer, with_x):
        """A private copy of one expression: its end state leads wherever the caller wires it."""
        self.memo.clear()
        return self.expression(depth, layer, with_x)

    def has_x(self, depth):
        """Private copy accepting exactly the expressions with at least one x, built in one go."""
        self.memo.clear()
        return self.expression(depth, 0, True)[0], self.expression(depth, 1, True)[1]

    def numbers(self, depth):
        return self.top(depth, 1, False)

    def any_expression(self, depth):
        return self.nfa.alt(self.has_x(depth), self.numbers(depth))

    def term(self, depth, layer, with_x):
        """(entry, narrower, after_digit, after_other, exit) of one term.

        Items after the first may be implicit: 3x, 2(x+1), x2, (2)3. Two loop states tell what
        the last item ended with. After a digit only x or '(' may follow without an operator:
        another digit would just prolong the number, so without this 7.42.3 could pass as 7.42
        times 3.
        """
        key = ("term", depth, layer, with_x)
        if key not in self.memo:
            nfa = self.nfa
            items, narrower, after_digit, after_other, end = (nfa.state() for _ in range(5))
            start, lasts = self._number()
            nfa.eps[items].append(start)
            for last in lasts:
                nfa.eps[last].append(after_digit)
            seen = self.term(depth, 1, True)[3] if with_x and layer == 0 else after_other
            if with_x:
                unknown = nfa.char("x")
                for entry in (items, narrower):
                    nfa.eps[entry].append(unknown[0])
                nfa.eps[unknown[1]].append(seen)
            if depth:
                opening, closing = nfa.char("("), nfa.char(")")
                for entry in (items, narrower):
                    nfa.eps[entry].append(opening[0])
                same = self.expression(depth - 1, layer, with_x)  # entered in this layer only
                nfa.eps[opening[1]].append(same[0])
                nfa.eps[same[1]].append(closing[0])
                nfa.eps[closing[1]].append(after_other)
                if with_x and layer == 0:  # an x inside moves the path to layer 1
                    inner_x = nfa.char(")")
                    nfa.eps[self.expression(depth - 1, 1, True)[1]].append(inner_x[0])
                    nfa.eps[inner_x[1]].append(seen)
            for loop in (after_digit, after_other):
                nfa.edges[loop].append((frozenset("*/"), items))
                nfa.eps[loop] += [narrower, end]
            nfa.eps[after_other].append(items)
            self.memo[key] = (items, narrower, after_digit, after_other, end)
        return self.memo[key]

    def expression(self, depth, layer, with_x):
        key = (depth, layer, with_x)
        if key not in self.memo:
            nfa = self.nfa
            start, end = nfa.state(), nfa.state()
            term = self.term(depth, layer, with_x)
            nfa.eps[start].append(term[0])
            nfa.edges[start].append((frozenset("+-"), term[0]))
            nfa.eps[term[4]].append(end)
            nfa.edges[term[4]].append((frozenset("+-"), term[0]))
            self.memo[key] = (start, end)
        return self.memo[key]


def _line(nfa, depth):
    """Fragment for one complete line, mirroring grammar.parse_line."""
    b = _Builder(nfa)
    answer = b.decimal()
    ask = nfa.opt(nfa.concat(nfa.char("="), nfa.opt(nfa.char("?"))))
    equation = lambda left, right: nfa.concat(left, nfa.char("="), right)
    return nfa.alt(
        b.numbers(depth),  # 12+7
        equation(b.numbers(depth), nfa.opt(answer)),  # 12+7= | 12+7=19 | 3-7=-4
        equation(b.any_expression(depth), b.has_x(depth)),  # 12-3x=0 | 5x+2=2x+14
        equation(b.has_x(depth), b.any_expression(depth)),  # x=4+3
        nfa.concat(*(nfa.char(c) for c in "f(x)="), b.any_expression(depth)),  # f(x)=2x+1
        equation(nfa.char("y"), b.any_expression(depth)),  # y=3x-2
        nfa.concat(  # f(3) | f(3)= | f(3)=?
            nfa.char("f"), nfa.char("("), b.numbers(depth), nfa.char(")"), ask
        ),
        equation(nfa.char("x"), answer),  # x=4
    )


class LineGrammar:
    """Prefix oracle for one line: which characters may follow a prefix, is it already complete.

    State sets are Python ints used as bitmasks; everything is cached, so a step is a dict lookup.
    """

    def __init__(self, depth=DEPTH):
        nfa = NFA()
        start, self.accept = _line(nfa, depth)
        self.size = len(nfa.eps)
        self.edges = nfa.edges
        self._close = []  # epsilon closure of each state
        for state in range(self.size):
            mask, stack = 1 << state, [state]
            while stack:
                for nxt in nfa.eps[stack.pop()]:
                    if not mask >> nxt & 1:
                        mask |= 1 << nxt
                        stack.append(nxt)
            self._close.append(mask)
        self.initial = self._close[start]
        self._views = {}
        self._prefix = {}
        self._plans = {}

    def _view(self, mask):
        """(allowed characters, {character: next mask}, complete?) of a closed state set."""
        view = self._views.get(mask)
        if view is None:
            steps = {}
            rest = mask
            while rest:
                low = rest & -rest
                rest ^= low
                for chars, target in self.edges[low.bit_length() - 1]:
                    for ch in chars:
                        steps[ch] = steps.get(ch, 0) | 1 << target
            for ch, targets in steps.items():
                total = 0
                while targets:
                    low = targets & -targets
                    targets ^= low
                    total |= self._close[low.bit_length() - 1]
                steps[ch] = total
            view = self._views[mask] = (frozenset(steps), steps, bool(mask >> self.accept & 1))
        return view

    def step(self, mask, ch):
        """State set after reading ch, 0 when the grammar does not allow it here."""
        return self._view(mask)[1].get(ch, 0)

    def next_chars(self, mask):
        return self._view(mask)[0]

    def complete(self, mask):
        return self._view(mask)[2]

    def plan(self, mask):
        """((character, its index in CHARS, next mask), ...) for the decoder."""
        plan = self._plans.get(mask)
        if plan is None:
            allowed = self.next_chars(mask)
            plan = self._plans[mask] = tuple(
                (ch, index, self.step(mask, ch)) for index, ch in enumerate(CHARS) if ch in allowed
            )
        return plan

    def mask(self, prefix):
        """State set after a normalized prefix (cached), 0 once the prefix leaves the grammar."""
        mask = self._prefix.get(prefix)
        if mask is None:
            if len(prefix) > MAX_LINE:
                mask = 0
            else:
                mask = self.step(self.mask(prefix[:-1]), prefix[-1]) if prefix else self.initial
            if len(self._prefix) > 65536:
                self._prefix.clear()
            self._prefix[prefix] = mask
        return mask

    def allowed(self, prefix):
        """Characters that may follow prefix."""
        mask = self.mask(prefix)
        return self.next_chars(mask) if mask else frozenset()

    def is_complete(self, prefix):
        """True when prefix is a whole valid line."""
        mask = self.mask(prefix)
        return bool(mask) and self.complete(mask)

    def accepts(self, text):
        return self.is_complete(normalize(text))


GRAMMAR = LineGrammar()


# ------------------------------------------------------------------ CTC decoding
_class_maps = {}


def _labels(alphabet):
    return list(alphabet) if isinstance(alphabet, str) else [str(ch) for ch in alphabet]


def _class_map(alphabet, blank=0):
    """(matrix [C, K], labels) mapping model classes onto CHARS through normalize().

    Classes holding the same character (X and x, or a dictionary that lists × twice) add up.
    """
    labels = _labels(alphabet)
    key = (tuple(labels), blank)
    got = _class_maps.get(key)
    if got is None:
        matrix = np.zeros((len(labels), len(CHARS)))
        for index, label in enumerate(labels):
            char = normalize(label)
            if index != blank and len(char) == 1 and char in CHARS:
                matrix[index, CHARS.index(char)] = 1.0
        got = _class_maps[key] = (matrix, labels)
        if len(_class_maps) > 8:
            _class_maps.pop(next(iter(_class_maps)))
    return got


def greedy_ctc(probs, alphabet, blank=0):
    """Plain CTC decode of [T, C] probabilities: argmax, collapse repeats, drop blank."""
    labels = _labels(alphabet)
    out, previous = [], -1
    for index in np.asarray(probs).argmax(axis=1):
        index = int(index)
        if index != previous and index != blank:
            out.append(labels[index])
        previous = index
    return "".join(out)


def _penalties(length_penalty):
    """Per-character factor of the length prior: a number counts for every character, a mapping
    such as {digit: 0.1} only for the characters it lists."""
    if isinstance(length_penalty, dict):
        return [math.exp(-length_penalty.get(ch, 0.0)) for ch in CHARS]
    factor = math.exp(-length_penalty)
    return [factor] * len(CHARS)


def decode_ctc(
    probs, alphabet, blank=0, beam=BEAM, length_penalty=LENGTH_PENALTY, nbest=NBEST, label_floor=LABEL_FLOOR
):
    """Grammar-constrained CTC prefix beam search.

    probs: [T, C] class probabilities per step; alphabet: the C labels (the blank's label is
    ignored). Classes go through grammar.normalize (X and x are one character, ÷ is /). A
    hypothesis is extended only by a character the line grammar allows after its prefix; blank is
    always allowed. Every emitted character costs `length_penalty` nats (a number, or a mapping
    from character to penalty) and needs at least `label_floor` probability on its frame.
    -> {"text", "score", "nbest": [(text, logp)], "complete",
    "partial"}: only complete lines are ranked, score is the path probability per character
    (0..1), partial is the best unfinished prefix ("" when unused).
    """
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != len(alphabet):
        raise ValueError("probs 必须是 [步数, 类别数]")
    empty = {"text": "", "score": 0.0, "nbest": [], "complete": False, "partial": ""}
    if probs.shape[0] == 0:
        return empty
    sums = probs.sum(axis=1, keepdims=True)
    if not np.allclose(sums, 1.0, atol=1e-3) or (sums <= 0).any():
        probs = probs / np.where(sums > 0, sums, 1.0)
    matrix, _ = _class_map(alphabet, blank)
    factors = np.array(_penalties(length_penalty))
    plans = {}
    gram = GRAMMAR
    beams = {"": [1.0, 0.0, gram.initial]}  # text -> [prob ending in blank, ending in a char, mask]
    for row in probs:
        mapped = row @ matrix
        values = mapped.tolist()
        weighted = (mapped * factors).tolist()
        p_blank = float(row[blank])
        best = max(p_b + p_nb for p_b, p_nb, _ in beams.values())
        fresh = {}
        for prefix, (p_b, p_nb, mask) in beams.items():
            total = p_b + p_nb
            if total < best * ENTRY_FLOOR:
                continue
            same = fresh.get(prefix)
            if same is None:
                same = fresh[prefix] = [total * p_blank, 0.0, mask]
            else:
                same[0] += total * p_blank
            plan = plans.get(mask)
            if plan is None:
                plan = plans[mask] = gram.plan(mask)
            limit = max(best * ENTRY_FLOOR / total, label_floor)
            last = prefix[-1:]
            if p_nb and last:  # the same character again: the text does not change, so always allowed
                again = values[_POSITION[last]]
                if again >= limit:
                    same[1] += p_nb * again
            for ch, index, nxt in plan:
                p = values[index]
                if p < limit:
                    continue
                if ch == last:  # after a blank the same character is a new one
                    if not p_b:
                        continue
                    mass = p_b * weighted[index]
                else:
                    mass = total * weighted[index]
                text = prefix + ch
                extended = fresh.get(text)
                if extended is None:
                    fresh[text] = extended = [0.0, 0.0, nxt]
                extended[1] += mass
        if len(fresh) > beam:
            kept = heapq.nlargest(beam, ((v[0] + v[1], k, v) for k, v in fresh.items()))
            beams = {text: value for _, text, value in kept}
        else:
            beams = fresh
    ranked = sorted(
        ((v[0] + v[1], text, v[2]) for text, v in beams.items()), key=lambda t: (-t[0], t[1])
    )
    out = dict(empty)
    out["partial"] = normalize(ranked[0][1])
    done, seen = [], set()
    for total, text, mask in ranked:
        text = normalize(text)
        if total < ranked[0][0] * COMPLETE_FLOOR:  # far below the best hypothesis: not really read
            break
        if len(text) <= MAX_LINE and gram.complete(mask) and text not in seen:
            seen.add(text)
            done.append((total, text))
    if done:
        total, text = done[0]
        out.update(text=text, complete=True)
        out["score"] = round(math.exp(math.log(total) / len(text)), 4)
        out["nbest"] = [(t, round(math.log(p), 4)) for p, t in done[:nbest]]
    return out


# ------------------------------------------------------------------ text repair
_ANGLE = str.maketrans({"<": "(", ">": ")"})


def _fixable(text):
    """True when grammar.repair has something to work on: look-alikes, *, == or a stray end."""
    if not text:
        return False
    stray = lambda ch: not ch.isalnum()
    return (
        not set(text) <= set(ALPHABET)
        or "*" in text
        or "==" in text
        or stray(text[0])
        or (len(text) > 1 and stray(text[-1]))
    )


def _closing_spots(text):
    """Where a missing ')' can go: after an item inside an open group, most likely places first.

    Before * or / comes first ((x+3)/2), then before = (9(x+6)=81), then before + or -, then the end.
    """
    spots, depth = [], 0
    for pos in range(len(text) + 1):
        before = text[pos - 1] if pos else ""
        nxt = text[pos] if pos < len(text) else ""
        if depth and before and (before in _DIGITS or before in "x)") and (not nxt or nxt in "+-*/="):
            rank = 3 if not nxt else 0 if nxt in "*/" else 1 if nxt == "=" else 2
            spots.append((rank, pos))
        if nxt:
            depth += (nxt == "(") - (nxt == ")")
    return [pos for _, pos in sorted(spots)]


def _extra_edits(text):
    """(new text, edits, note) for what grammar.repair cannot do."""
    if "<" in text or ">" in text:
        yield text.translate(_ANGLE), text.count("<") + text.count(">"), "尖括号→圆括号"
    for pos in _closing_spots(text):
        yield text[:pos] + ")" + text[pos:], 1, "补上右括号"
    for run in re.finditer("={2,}", text):
        yield text[: run.start()] + "=" + text[run.end() :], run.end() - run.start() - 1, "重复的等号→一个"


def _extra_repair(text):
    """Up to three of the edits above, each followed by grammar.repair: (line, edits, note) or None."""
    best, frontier = None, [(text, 0, "")]
    for depth in range(1, 4):
        following = []
        for candidate, edits, note in frontier:
            for new, count, what in _extra_edits(candidate):
                used, said = edits + count, note + "，" + what if note else what
                line = new if valid_text(new) else None
                if line is None and _fixable(new):
                    line, more, base = grammar.repair(new)
                    if line is not None:
                        used, said = used + more, said + "，" + base
                if line is not None:
                    if best is None or used < best[1]:
                        best = (line, used, said)
                elif depth < 3:
                    following.append((new, used, said))
        if best is not None and best[1] <= depth:
            return best
        frontier = following
    return best or (None, 0, "")


def repair_text(raw):
    """Valid line from any backend's best string: {"text", "edits", "note", "score", "raw"}.

    normalize() already turns ÷ × · ✕ X into / * x; grammar.repair fixes look-alikes. On top of
    that < and > become parentheses, a missing ')' is put back and repeated '=' are joined. Digits
    are never changed and no '=' is invented. text is "" when nothing valid is within reach;
    score is 1.0 for an untouched line and REPAIR_PENALTY ** edits afterwards; raw is kept for display.
    """
    text = normalize(raw)
    out = {"text": "", "edits": 0, "note": "", "score": 0.0}
    out["raw"] = raw if isinstance(raw, str) else ""
    if text and valid_text(text):
        return dict(out, text=text, score=1.0)
    # An unmatched '(' is a lost ')' far more often than a stray '(': try the bracket fixes before
    # grammar.repair, which would rather drop the '(' and read (x+10)/3=9 as x+10/3=9.
    fixed = None
    if text.count("(") > text.count(")") or "<" in text or ">" in text:
        fixed, edits, note = _extra_repair(text)
    if fixed is None:
        fixed, edits, note = grammar.repair(text)
    if fixed is None:
        fixed, edits, note = _extra_repair(text)
    if fixed is None:
        return dict(out, note="无法识别")
    return dict(out, text=fixed, edits=edits, note=note, score=round(REPAIR_PENALTY ** edits, 4))


def pick_candidate(candidates):
    """Best of a few alternative strings: valid without edits, then fewest edits, then confidence.

    candidates: (text, confidence) pairs or plain strings. -> {"text", "score", "raw", "edits"}.
    Strings that cannot be repaired rank last.
    """
    best = None
    for index, candidate in enumerate(candidates or ()):
        pair = isinstance(candidate, (tuple, list)) and len(candidate) == 2
        text, confidence = candidate if pair else (candidate, 1.0)
        confidence = float(confidence or 0.0)
        fixed = repair_text(text)
        valid = bool(fixed["text"]) and not fixed["edits"]  # a line that needed no repair ranks first
        key = (not valid, fixed["edits"] if fixed["text"] else 99, -confidence, index)
        if best is None or key < best[0]:
            score = round(confidence * fixed["score"], 4)
            best = (key, dict(text=fixed["text"], score=score, raw=str(text), edits=fixed["edits"]))
    return best[1] if best else {"text": "", "score": 0.0, "raw": "", "edits": 0}


# ------------------------------------------------------------------ LaTeX
_FONT = re.compile(
    r"\\(?:mathrm|text|mathbf|mathit|operatorname|mathcal|mathbb|mathsf|mathtt|boldsymbol|textnormal"
    r"|textrm|textbf|textit|textsf|texttt|mathscr|mathfrak)(?![A-Za-z])"
)
_FRAC = re.compile(r"\\(?:dfrac|tfrac|cfrac|frac)(?![A-Za-z])")
_COMMAND = re.compile(r"\\([A-Za-z]+)(?![A-Za-z])")
_SYMBOLS = {
    "times": "*", "ast": "*", "cdot": "*", "bullet": "*", "star": "*", "div": "/",
    "langle": "<", "rangle": ">", "ne": "!=", "neq": "!=",
    "le": "<=", "leq": "<=", "ge": ">=", "geq": ">=",
}


def _group(text, pos):
    r"""Argument of a LaTeX command at text[pos]: a balanced {…}, a \command or one character."""
    while pos < len(text) and text[pos] == " ":
        pos += 1
    if pos >= len(text):
        return "", pos
    if text[pos] == "{":
        depth = 0
        for end in range(pos, len(text)):
            depth += (text[end] == "{") - (text[end] == "}")
            if depth == 0:
                return text[pos + 1 : end], end + 1
        return text[pos + 1 :], len(text)
    if text[pos] == "\\":
        found = re.match(r"\\[A-Za-z]+|\\.", text[pos:])
        return found.group(0), pos + found.end()
    return text[pos], pos + 1


def _replace_command(text, pattern, render):
    r"""Replace each \command matching pattern; render(text, end) reads its arguments -> (out, end)."""
    out, pos = [], 0
    while pos < len(text):
        found = pattern.match(text, pos) if text[pos] == "\\" else None
        if found:
            piece, pos = render(text, found.end())
            out.append(piece)
        else:
            out.append(text[pos])
            pos += 1
    return "".join(out)


def _fraction(text, pos):
    top, pos = _group(text, pos)
    bottom, pos = _group(text, pos)
    return "(%s)/(%s)" % (latex_to_ascii(top), latex_to_ascii(bottom)), pos


def latex_to_ascii(text):
    r"""LaTeX of a formula recogniser (Pix2Text) as plain ASCII: notation only, never a guessed glyph.

    \left, \right, $, {, } and font wrappers (\mathbf, \mathrm, …) are dropped, \frac{a}{b}
    becomes (a)/(b), \times \cdot \ast \star become *, \div /, \langle < and \rangle >. A
    superscript keeps its ^ (x^{2} -> x^2), so nothing non-linear can become a valid line. Any
    other \command stays where grammar.repair can see it.
    """
    text = re.sub(r"\\left\s*|\\right\s*", "", text or "")
    text = _replace_command(text, _FRAC, _fraction)
    text = _COMMAND.sub(lambda found: _SYMBOLS.get(found.group(1), found.group(0)), text)
    text = _replace_command(text, _FONT, lambda t, pos: _group(t, pos))
    text = re.sub(r"\\hspace\*?\s*\{[^{}]*\}", " ", text)
    text = re.sub(r"\\(?:quad|qquad|enspace|thinspace|hfill|vfill)|\\[,;:! ]", " ", text)
    text = text.replace("$", "")
    text = re.sub(r"\\([(){}\[\]=+\-*/<>.,;:!])", r"\1", text)
    return text.replace("{", "").replace("}", "")


# ------------------------------------------------------------------ line and page results
def read_probs(probs, alphabet, blank=0, **options):
    """One line from per-step CTC probabilities, with the fields of an OCRResult.

    Constrained decoding first; its text then goes through repair_text. raw is the plain greedy
    string for display, decoded the constrained text before repair, nbest the other readings.
    """
    decoded = decode_ctc(probs, alphabet, blank=blank, **options)
    fixed = repair_text(decoded["text"] or decoded["partial"])
    return dict(
        text=fixed["text"],
        score=round(decoded["score"] * fixed["score"], 4) if decoded["complete"] else 0.0,
        raw=greedy_ctc(probs, alphabet, blank=blank),
        decoded=decoded["text"],
        repaired=fixed["edits"] > 0,
        edits=fixed["edits"],
        note=fixed["note"],
        nbest=decoded["nbest"],
    )


def _readings(result, window):
    """[(text, log probability)] of one line: its other complete readings, best first."""
    out, seen = [], set()
    for text, logp in result.get("nbest") or ():
        if text and text not in seen:
            seen.add(text)
            out.append((text, float(logp)))
    return out[:window]


def _solvable(texts):
    """True when solve_page accepts the page: a solution and no complaint."""
    page = solve_page(texts)
    return page["solution"] is not None and not page["issue"] and page["kind"] != "unknown"


def choose_page(results, window=PAGE_WINDOW, margin=PAGE_MARGIN):
    """Swap in other readings until the page as a whole solves; returns the same list of results.

    solve_page's verdict is a page-level prior: a page it rejects (a product of two x, an
    equation next to a bare "x=4", …) is unlikely to be what was written, so other readings of
    each line are tried, within `margin` nats of the best combination. A page that already solves
    is left alone, as is any page of more than three lines or with a line that has no reading.
    """
    results = list(results)
    if not 1 <= len(results) <= 3:
        return results
    readings = [_readings(result, window) for result in results]
    if not all(readings):
        return results
    texts = [options[0][0] for options in readings]
    if _solvable(texts):
        return results
    top = sum(options[0][1] for options in readings)
    combos = sorted((sum(logp for _, logp in combo), combo) for combo in itertools.product(*readings))
    for total, combo in reversed(combos):
        if total < top - margin:
            break
        if not _solvable([text for text, _ in combo]):
            continue
        for result, (text, logp), before in zip(results, combo, texts):
            if text != before:
                result.update(
                    text=text,
                    score=round(math.exp(logp / len(text)), 4),
                    note=(result.get("note") or "") + "按整页一致性改选",
                    page=True,
                )
        break
    return results
