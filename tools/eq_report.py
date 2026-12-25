#!/usr/bin/env python3
"""Self-contained statistics and sample-browser page for the handwritten-equation work.

    .venv/bin/python tools/eq_report.py [--out output/equations-report.html] [--unit-tests N]

Reads what the evaluation tools wrote (local/equations/results, the bake-off summaries under
local/equations/bakeoff, local/qa/demo_query_forms.json, the sample folders, docs/) and writes ONE
html file with everything inline: no external script, style, font or image and no network request
(the page carries a Content-Security-Policy that allows data: images and inline style and script
only). Every number on the page is read from those files at generation time. A missing file removes
or marks its section (未运行 / 未复现) instead of failing. --unit-tests N only writes how many unit
tests a separate run of the test suite passed; without it the page says 未运行.

The five bundled photos assets/plain-*.jpg are recognised at generation time with the original
recogniser (papermind.free.FreeReader). Thumbnails are crops of each page around its located line
boxes with a margin, embedded 600 px wide (shown at about 300 px, sharp when a card is opened
large), JPEG quality 60, as data URIs. Nothing is installed, trained or committed.
"""

import argparse
import base64
import collections
import datetime
import difflib
import html
import importlib.util
import json
import re
import statistics
import sys
import time
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))  # papermind.free reads the bundled photos

THUMB_W, THUMB_Q = 600, 60
PAGE_SIZE = 60  # sample cards rendered at a time
MAX_GALLERY = 24
WIDTHS = (("s", 350), ("m", 520), ("l", 760), ("xl", 1100))  # one SVG per CSS width bucket
BLUE, ORANGE, GREEN, RED, PURPLE, GREY = "#0072b2", "#e69f00", "#009e73", "#d55e00", "#cc79a7", "#9aa5b1"
INK, INK2, INK3, GRID, TRACK = "#1f2933", "#52606d", "#8a94a0", "#e3e8ec", "#eef2f5"
KINDS = ("equation", "function", "arithmetic")
KIND_CN = {"equation": "一元一次方程", "function": "函数求值", "arithmetic": "算术批改"}
KIND_SHORT = {"equation": "方程", "function": "函数", "arithmetic": "算术"}
STAGES = ("locate", "ocr", "decode", "solve", "total")
STAGE_CN = {"locate": "找行", "ocr": "识别", "decode": "约束解码", "solve": "求解", "total": "合计"}
OUTCOME_CN = collections.OrderedDict(
    [
        ("value", "给出了错误的数值答案"),
        ("refuse", "拒绝并提示“请写一个方程…”"),
        ("unbalanced", "判为“等式不成立”"),
        ("none", "答成“无解”"),
    ]
)
TPL_CN = {
    "ax+b=c": "标准形",
    "ax-b=c": "减法",
    "x+b=c": "系数为 1",
    "ax+b=cx+d": "两边都有 x",
    "c-ax=b": "未知项前是减号",
    "a(x+b)=c": "括号",
    "a(x-b)=c": "括号内是减",
    "(x+b)/a=c": "括号整体除以常数",
    "x/a+b=c": "x 除以常数再加 b",
    "a*x+b=c": "写出乘号",
    "-x+b=c": "x 前是负号",
    "fraction": "解是分数",
    "c/x=d": "x 在分母",
    "two_digit": "两位数系数",
    "arith": "纯算术，判断对错",
    "f(x)=ax+b / f(n)=?": "定义 f(x)，另一行写 f(n)=?",
    "y=ax-b / x=n": "定义 y=…，另一行写 x=n",
    "y=x/a+b / x=n": "定义 y=x/a+b，另一行写 x=n",
}
DECODE_STAGES = (
    ("raw top-1", "模型原始输出"),
    ("text repair", "+ 文字纠错"),
    ("constrained CTC", "+ 文法约束解码"),
    ("+ page consistency", "+ 整页一致性"),
)
LAYOUT_CN = {
    "rows": "三行",
    "adjacent": "并排两题",
    "grid": "两行两列",
    "dense": "三行两列",
    "different": "不同字号和位置",
    "paths": "程序笔画图",
    "MNIST": "MNIST 数字图",
}
PHOTOS = (
    ("change", "plain-change.jpg", "换题：给减号添一竖"),
    ("order", "plain-order.jpg", "先乘后加"),
    ("right", "plain-right.jpg", "答案写对了"),
    ("mistake", "plain-mistake.jpg", "答案写错了"),
    ("multi", "plain-multi.jpg", "同屏四题"),
)
TOC = (
    ("real", "真实手写页"),
    ("steady", "找行与读数"),
    ("summary", "合成页基准"),
    ("capability", "能力范围"),
    ("bykind", "按类别"),
    ("method", "方法带来的提升"),
    ("models", "模型选型"),
    ("latency", "延迟分解"),
    ("errors", "错误分析"),
    ("query", "查询行写法"),
    ("legacy", "原来的简单算术"),
    ("samples", "样本浏览器"),
    ("provenance", "数据来源与局限"),
)
REAL_ROOT = "local/qa/user_page"  # the user's own handwritten test page, used to test only
DIV_ROOT = "local/qa/div_sign"  # the same problems with ÷ for /, rendered in handwriting-style fonts
REAL_IMG_W = 640  # the problem images of that page are embedded at most this wide
REAL_KIND = {"function": "函数求值", "equation": "方程", "arithmetic": "四则运算"}
QUALITY_CN = {"good": "较好的画面", "poor": "较差的画面"}
STATUS_CN = {"none": "没有读数", "reading": "读数中", "stable": "稳定", "invalid": "读到的不是算式"}
LEVEL_CN = collections.OrderedDict((("desk", "轻微"), ("hand", "中等"), ("wild", "剧烈")))
# the short names of the shake table above and the keys of jitter_sim2.json
JITTER_KEYS = {
    "frames": "frames_per_page",
    "raw_wrong": "raw_pages_that_showed_a_wrong_answer",
    "steady_wrong": "steady_pages_that_showed_a_wrong_answer",
    "capture_ok": "capture_agreed",
    "capture_right": "capture_agreed_and_right",
}


# ------------------------------------------------------------------ small helpers
def esc(value):
    return html.escape(str(value), quote=True)


def stamp_of(path):
    try:
        return datetime.datetime.fromtimestamp(Path(path).stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    except OSError:
        return ""


def fmt_int(value):
    return "–" if value is None else "{:,}".format(int(value))


def fmt_ms(value):
    """Milliseconds with one decimal, two below 1 ms (the solver's 0.06 ms must not become 0.1)."""
    if value is None:
        return "–"
    return ("%.2f" % value) if abs(value) < 1 else ("%.1f" % value)


def pct(value, digits=1):
    """A percentage that is already in percent units (as share() returns): 87.47 -> "87.5%"."""
    return "–" if value is None else ("%." + str(digits) + "f%%") % value


def pctf(value, digits=1):
    """A fraction (0.8747) as a percentage."""
    return "–" if value is None else pct(100.0 * value, digits)


def share(part, whole):
    """Percentage, or None when either side is missing."""
    return (100.0 * part / whole) if whole and part is not None else None


def frac(solved, pages):
    return "%s / %s" % (fmt_int(solved), fmt_int(pages))


def frac_pct(solved, pages):
    return "%s · %s" % (frac(solved, pages), pct(share(solved, pages)))


def get(data, *keys, default=None):
    """Nested dict lookup that stops at the first missing key."""
    for key in keys:
        data = data.get(key) if isinstance(data, dict) else None
        if data is None:
            return default
    return data


class Numbers:
    """Every figure the page shows, by key: <span class="nv" data-k=key>text</span> plus one JSON block,
    so that tests/equations_report_smoke.py can compare them with the result files."""

    def __init__(self):
        self.values = {}

    def reg(self, key, text):
        text = str(text)
        if key in self.values and self.values[key] != text:
            raise ValueError("number %s is both %r and %r" % (key, self.values[key], text))
        self.values[key] = text
        return text

    def span(self, key, text, cls="nv"):
        return '<span class="%s" data-k="%s">%s</span>' % (cls, esc(key), esc(self.reg(key, text)))


NUM = Numbers()


class Sources:
    """Result files under one root, with a row per file for the provenance table."""

    def __init__(self, root):
        self.root = Path(root)
        self.rows = []
        self.missing = []

    def _absent(self, rel, status, used):
        self.rows.append((rel, status, "", used))
        self.missing.append(rel)
        return None

    def json(self, rel, used=""):
        path = self.root / rel
        if not path.is_file():
            return self._absent(rel, "缺少", used)
        try:
            with open(path, encoding="utf8") as handle:
                data = json.load(handle)
        except (OSError, ValueError) as error:
            return self._absent(rel, "读取失败：" + str(error)[:50], used)
        stamp = data.get("generated") if isinstance(data, dict) else None
        self.rows.append((rel, "已读取", stamp or stamp_of(path), used))
        return data

    def text(self, rel, used=""):
        path = self.root / rel
        if not path.is_file():
            return self._absent(rel, "缺少", used)
        try:
            with open(path, encoding="utf8") as handle:
                data = handle.read()
        except OSError as error:
            return self._absent(rel, "读取失败：" + str(error)[:50], used)
        self.rows.append((rel, "已读取", stamp_of(path), used))
        return data

    def file(self, rel, used=""):
        path = self.root / rel
        if not path.is_file():
            return self._absent(rel, "缺少", used)
        self.rows.append((rel, "已读取", stamp_of(path), used))
        return path


def missing(text):
    return '<p class="missing">%s</p>' % text


def tag(text, cls=""):
    return '<span class="tag %s">%s</span>' % (cls, esc(text))


def plain(text):
    return esc(re.sub(r"<[^>]+>", "", text))


def table(headers, rows, caption="", cls=""):
    out = ['<div class="tbl-wrap"><table class="tbl %s">' % cls]
    if caption:
        out.append("<caption>%s</caption>" % caption)
    out.append("<thead><tr>" + "".join('<th scope="col">%s</th>' % h for h in headers) + "</tr></thead><tbody>")
    for row in rows:
        out.append(
            "<tr>"
            + "".join('<td data-label="%s">%s</td>' % (plain(h), cell) for h, cell in zip(headers, row))
            + "</tr>"
        )
    out.append("</tbody></table></div>")
    return "".join(out)


def figure(caption, inner, cls=""):
    return '<figure class="fig %s">%s<figcaption>%s</figcaption></figure>' % (cls, inner, caption)


def section(num, sid, title, lead, body):
    return (
        '<section id="%s" class="sec" aria-labelledby="%s-h"><h2 id="%s-h"><span class="no" aria-hidden="true">%d</span>'
        "%s</h2>%s%s</section>"
        % (sid, sid, sid, num, title, ('<p class="lead">%s</p>' % lead) if lead else "", body or "")
    )


def img(thumb, alt, cls="thumb", width=None):
    if not thumb:
        return '<span class="thumb none">（缺少图片）</span>'
    uri, w, h = thumb
    show = width or w
    return '<img class="%s" src="%s" alt="%s" width="%d" height="%d" decoding="async">' % (
        cls, uri, esc(alt), show, max(1, round(h * show / float(w)))
    )


# ------------------------------------------------------------------ page records
def load_grammar():
    """papermind.equations.grammar is pure Python; loaded by file so the report does not import the rest."""
    path = REPO / "papermind" / "equations" / "grammar.py"
    if not path.is_file():
        return None, None
    try:
        spec = importlib.util.spec_from_file_location("_eq_report_grammar", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.normalize, module.ALPHABET
    except Exception:  # noqa: BLE001 - any failure falls back to the built-in rule
        return None, None


_FALLBACK = str.maketrans({"X": "x", "Y": "y", "F": "f", "×": "*", "÷": "/", "−": "-", "（": "(", "）": ")"})


def fallback_normalize(text):
    return re.sub(r"\s+", "", str(text)).translate(_FALLBACK)


def outcome(page):
    """Where a wrong page ended up: a wrong value, a refusal, 不成立 or 无解."""
    solution = page.get("solution") or {}
    if page.get("issue"):
        return "refuse"
    if solution.get("none"):
        return "none"
    if solution.get("correct") is False:
        return "unbalanced"
    return "value"


def got_text(page):
    """What the reader printed, short."""
    return "未识别，提示重写" if page.get("issue") else str(page.get("got") or "")


def answer_text(page):
    text = str(page.get("answer") or "")
    return text + "（应判等式成立）" if page.get("kind") == "arithmetic" else text


def solution_text(page):
    solution = page.get("solution")
    if page.get("issue"):
        return page["issue"]
    if not solution:
        return "（无解答）"
    if solution.get("none"):
        return "无解"
    if solution.get("infinite"):
        return "无穷多解"
    if "x" in solution:
        return "x = " + str(solution["x"])
    if "value" in solution:
        return "代入 %s 得 %s" % (solution.get("at", "?"), solution["value"])
    if "result" in solution:
        verdict = {True: "（等式成立）", False: "（等式不成立）"}.get(solution.get("correct"), "")
        return "%s = %s%s" % (solution.get("expression") or "", solution["result"], verdict)
    return json.dumps(solution, ensure_ascii=False)


def diff_tokens(truth, read, normalize):
    """[[flag, text, note]] of one read line against the written one: flag 0 equal, 1 changed or extra
    (note: the written character, "" when extra), 2 dropped (text "", note: the character)."""
    target = normalize(truth)
    if target == read:
        return [[0, read, ""]] if read else []
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, target, read, autojunk=False).get_opcodes():
        if op == "equal":
            out.append([0, target[i1:i2], ""])
            continue
        left, right = target[i1:i2], read[j1:j2]
        for k in range(max(len(left), len(right))):
            if k < len(right):
                out.append([1, right[k], left[k] if k < len(left) else ""])
            else:
                out.append([2, "", left[k]])
    merged = []
    for item in out:
        if merged and item[0] == 0 and merged[-1][0] == 0:
            merged[-1][1] += item[1]
        else:
            merged.append(list(item))
    return merged


def page_tokens(page, normalize):
    """Tokens per read line; a page whose line count is off marks every character as different."""
    truth, lines = page.get("truth") or [], page.get("lines") or []
    if not lines:
        return []
    if len(truth) == len(lines) and page.get("located") == len(truth):
        return [diff_tokens(t, line["normalized"], normalize) for t, line in zip(truth, lines)]
    return [[[1, line["normalized"], ""]] for line in lines] + [[[2, "", t]] for t in truth[len(lines):]]


def tokens_html(tokens):
    out = []
    for flag, text, note in tokens:
        if flag == 0:
            out.append(esc(text))
        elif flag == 1:
            title = "写的是 " + note if note else "多出的字符"
            out.append(
                '<span class="tk ch" title="%s">%s%s</span>'
                % (esc(title), esc(text), ("<sup>%s</sup>" % esc(note)) if note else "")
            )
        else:
            out.append('<span class="tk del" title="%s">‹%s›</span>' % (esc("漏读 " + note), esc(note)))
    return "".join(out)


def read_html(page, normalize):
    tokens = page_tokens(page, normalize)
    if not tokens:
        return '<div class="eq mute">（没有找到算式）</div>'
    return "".join('<div class="eq">%s</div>' % tokens_html(t) for t in tokens)


def cause(page, normalize):
    """Why a page went wrong, with the rule of tools/eq_live_bench.py (cause), so that the gallery can be
    chosen per cause. The per-page counts are compared with the file's own wrong_causes."""
    if not page.get("located"):
        return "没定位到任何一行"
    if not page.get("located_ok"):
        return "定位行数不对"
    if len(page["lines"]) != len(page["truth"]):
        return "定位到的行读不出"
    ops = []
    for truth, line in zip(page["truth"], page["lines"]):
        truth = normalize(truth)
        matcher = difflib.SequenceMatcher(None, truth, line["normalized"], autojunk=False)
        for op, i1, i2, j1, j2 in matcher.get_opcodes():
            if op != "equal":
                ops.append("%s→%s" % (truth[i1:i2] or "∅", line["normalized"][j1:j2] or "∅"))
    if not ops:
        return "每行都读对，整页却没解出"
    if any(op.startswith("f") or op.startswith("y") for op in ops):
        return "函数名 f 或 y 读错"
    if "(→∅" in ops and ")→∅" in ops:
        return "括号整个丢失"
    if any(op[:1] in "()" or "→(" in op or "→)" in op for op in ops):
        return "一个括号读错"
    if any(op.startswith("*→x") or op.startswith("*→X") for op in ops):
        return "乘号读成 x"
    if any(op.startswith("∅") for op in ops):
        return "多出一个字符"
    if any(op.startswith("x→") or op.endswith("→x") for op in ops):
        return "x 与数字混淆"
    return "数字或运算符读错"


def page_causes(report, normalize, real_grammar):
    """({cause: [page]} of the wrong pages in file order, does their count equal wrong_causes)."""
    groups = collections.OrderedDict()
    for page in report["pages"]:
        if not page["ok"]:
            groups.setdefault(cause(page, normalize), []).append(page)
    counted = {name: len(pages) for name, pages in groups.items()}
    return groups, (counted == dict(report.get("wrong_causes") or {})) if real_grammar else None


def pick_gallery(groups, limit=MAX_GALLERY):
    """Up to `limit` wrong pages, going round the causes (most frequent first) and round the templates
    inside each cause, so that the gallery covers different causes and different kinds of page."""
    ordered = sorted(groups.items(), key=lambda item: (-len(item[1]), item[0]))
    queues = []
    for _, pages in ordered:
        by_template = collections.OrderedDict()
        for page in pages:
            by_template.setdefault(page["template"], []).append(page)
        queues.append(by_template)
    chosen, used = [], set()
    while len(chosen) < limit and any(q for q in queues):
        for queue in queues:
            if len(chosen) >= limit:
                break
            for template in list(queue):
                if queue[template]:
                    page = queue[template].pop(0)
                    if page["id"] not in used:
                        used.add(page["id"])
                        chosen.append(page)
                    if not queue[template]:
                        del queue[template]
                    break
    return chosen


# ------------------------------------------------------------------ thumbnails
def crop_around(image, boxes):
    """(uri, width, height): the page around the union of its boxes ([x, y, w, h] fractions), THUMB_W wide."""
    height, width = image.shape
    if boxes:
        x0, x1 = min(b[0] for b in boxes), max(b[0] + b[2] for b in boxes)
        y0, y1 = min(b[1] for b in boxes), max(b[1] + b[3] for b in boxes)
        unit = max(0.02, statistics.median(b[3] for b in boxes))
    else:
        x0, y0, x1, y1, unit = 0.3, 0.36, 0.7, 0.64, 0.14  # nothing located: the middle of the page
    margin_x, margin_y = max(0.015, 0.6 * unit), 0.45 * unit
    left, right = max(0.0, x0 - margin_x), min(1.0, x1 + margin_x)
    top, bottom = max(0.0, y0 - margin_y), min(1.0, y1 + margin_y)
    crop = image[int(top * height) : max(int(top * height) + 1, int(bottom * height)), int(left * width) : max(int(left * width) + 1, int(right * width))]
    scale = THUMB_W / crop.shape[1]
    size = (THUMB_W, max(1, int(round(crop.shape[0] * scale))))
    crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    ok, buffer = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, THUMB_Q])
    if not ok:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode("ascii"), size[0], size[1]


def thumb_of(path, boxes):
    if not path or not Path(path).is_file():
        return None
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return crop_around(image, boxes) if image is not None else None


def file_image(path, width=THUMB_W, color=False):
    """A whole image file as a data-URI thumbnail (the clean line crops of the first sample sets).

    Never enlarged: a smaller image keeps its size. color keeps the colours of a photo (the
    user's handwritten problems); the default is gray.
    """
    if not path or not Path(path).is_file():
        return None
    image = cv2.imread(str(path), cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    width = max(1, min(int(width), image.shape[1]))
    scale = width / float(image.shape[1])
    size = (width, max(1, int(round(image.shape[0] * scale))))
    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, THUMB_Q])
    return ("data:image/jpeg;base64," + base64.b64encode(buffer).decode("ascii"), size[0], size[1]) if ok else None


# ------------------------------------------------------------------ inline SVG charts
def tw(text, size):
    """Rough text width at `size` px: 1 em per CJK character, 0.56 em per other."""
    return sum(size * (1.0 if ord(ch) > 0x2E7F else 0.56) for ch in str(text))


def on(fill):
    """Readable text colour on a fill."""
    r, g, b = (int(fill[i : i + 2], 16) / 255.0 for i in (1, 3, 5))
    return INK if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.45 else "#ffffff"


def T(x, y, text, size=15, anchor="start", fill=INK, weight=None):
    attrs = ['x="%.1f"' % x, 'y="%.1f"' % y, 'font-size="%s"' % size, 'text-anchor="%s"' % anchor, 'fill="%s"' % fill]
    if weight:
        attrs.append('font-weight="%s"' % weight)
    return "<text %s>%s</text>" % (" ".join(attrs), esc(text))


def R(x, y, w, h, fill, hatch=False, extra=""):
    w = max(0.0, w)
    out = '<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="%s"%s/>' % (x, y, w, h, fill, (" " + extra) if extra else "")
    if hatch and w > 0:
        out += '<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="url(#hatch)"/>' % (x, y, w, h)
    return out


def L(x1, y1, x2, y2, stroke=GRID, width=1, dash=None):
    extra = ' stroke-dasharray="%s"' % dash if dash else ""
    return '<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="%s"%s/>' % (x1, y1, x2, y2, stroke, width, extra)


def M(cx, cy, fill, square):
    return R(cx - 5, cy - 5, 10, 10, fill, False, 'rx="1.5"') if square else '<circle cx="%.1f" cy="%.1f" r="5.5" fill="%s"/>' % (cx, cy, fill)


def legend(items, width, y=14):
    """Legend wrapped to `width` for items [(name, fill, hatched)]: (svg, baseline of its last row)."""
    out, x = [], 0
    for name, fill, hatched in items:
        w = 24 + tw(name, 14)
        if x and x + w > width:
            x, y = 0, y + 22
        out.append(R(x, y - 11, 13, 13, fill, hatched, 'rx="2"') + T(x + 19, y, name, 14))
        x += w + 14
    return "".join(out), y


def chart(name, title, desc, draw, buckets=None, **kw):
    """The same chart drawn once per CSS width bucket (all four, or those in `buckets`); the style sheet
    shows the one that fits."""
    parts = []
    for cls, width in WIDTHS:
        if buckets and cls not in buckets:
            continue
        body, height = draw(width, **kw)
        tid = "c-%s-%s" % (name, cls)
        parts.append(
            '<svg class="cv %s" style="aspect-ratio:%d / %d" viewBox="0 0 %d %d" role="img" aria-labelledby="%s %s" '
            'focusable="false"><title id="%s">%s</title><desc id="%s">%s</desc>%s</svg>'
            % (cls, width, height, width, height, tid, tid + "d", tid, esc(title), tid + "d", esc(desc), body)
        )
    return '<div class="charts">%s</div>' % "".join(parts)


def draw_hbars(width, rows, ref=None, ref_label="", vmax=100.0):
    """Horizontal bars, the value written after each. rows: (label, value, value text, fill, hatched
    [, a shorter label for narrow widths]). Narrow: label and value above the bar (two lines when long)."""
    narrow = width < 480
    body = []
    if narrow:
        top = 34 if ref is not None else 4
        y = top
        for row in rows:
            label = (row[5] if len(row) > 5 else None) or row[0]
            text = row[2]
            by = y + 28
            body.append(T(0, y + 18, label, 15))
            if tw(label, 15) + tw(text, 15) + 16 <= width:
                body.append(T(width, y + 18, text, 15, "end", INK, "600"))
            else:
                body.append(T(width, y + 38, text, 15, "end", INK, "600"))
                by = y + 48
            w = max(1.5, width * max(0.0, row[1]) / vmax)
            body.append(R(0, by, width, 14, TRACK) + R(0, by, w, 14, row[3], row[4]))
            y = by + 22
        if ref is not None:
            body.append(L(width * ref / vmax, top - 4, width * ref / vmax, y - 6, INK3, 1, "4 3") + T(width * ref / vmax, top - 11, ref_label, 13, "middle", INK2))
        return "".join(body), y + 2
    row_h, top = (50, 34) if ref is not None else (40, 10)
    label_w = min(int(max(tw(row[0], 15) for row in rows) + 18), int(width * 0.46))
    value_w = int(max(tw(row[2], 14) for row in rows) + 14)
    px, bw, bottom = label_w, width - label_w - value_w, 26
    for value in (0, 25, 50, 75, 100):
        x = px + bw * value / vmax
        body.append(L(x, top, x, top + row_h * len(rows)))
        body.append(T(x, top + row_h * len(rows) + 19, "%d%%" % value, 13, "middle", INK2))
    for index, row in enumerate(rows):
        y = top + index * row_h
        w = max(1.5, bw * max(0.0, row[1]) / vmax)
        cy = y + row_h / 2
        body.append(T(px - 12, cy + 5, row[0], 15, "end"))
        body.append(R(px, cy - 9, bw, 18, TRACK) + R(px, cy - 9, w, 18, row[3], row[4]))
        body.append(T(px + w + 9, cy + 5, row[2], 14, "start", INK, "600"))
    if ref is not None:
        x = px + bw * ref / vmax
        body.append(L(x, top - 4, x, top + row_h * len(rows), INK3, 1, "4 3") + T(x, top - 11, ref_label, 13, "middle", INK2))
    return "".join(body), top + row_h * len(rows) + bottom


def draw_hbars2(width, rows, vmax):
    """Horizontal bars, two per row (one per sample set). rows: (label, [(value, text, fill, hatched)]).
    Narrow: the label above, then each bar with its value at the right edge of the row."""
    narrow = width < 480
    top = 10
    body = []
    if narrow:
        value_w = int(max(tw(b[1], 13) for row in rows for b in row[1]) + 8)
        bw = width - value_w
        y = top
        for label, bars in rows:
            body.append(T(0, y + 18, label, 15))
            by = y + 27
            for value, text, fill, hatched in bars:
                w = max(1.5, bw * max(0.0, value) / vmax)
                body.append(R(0, by, bw, 13, TRACK) + R(0, by, w, 13, fill, hatched))
                body.append(T(width, by + 11, text, 13, "end", INK, "600"))
                by += 20
            y = by + 19
        return "".join(body), y + 1
    row_h = 56
    label_w = min(int(max(tw(row[0], 15) for row in rows) + 18), int(width * 0.46))
    value_w = int(max(tw(b[1], 13) for row in rows for b in row[1]) + 14)
    px, bw, bottom = label_w, width - label_w - value_w, 26
    for value in range(0, int(vmax) + 1, 20):
        x = px + bw * value / vmax
        body.append(L(x, top, x, top + row_h * len(rows)) + T(x, top + row_h * len(rows) + 19, str(value), 13, "middle", INK2))
    for index, (label, bars) in enumerate(rows):
        y = top + index * row_h
        body.append(T(px - 12, y + row_h / 2 + 5, label, 15, "end"))
        for b, (value, text, fill, hatched) in enumerate(bars):
            w = max(1.5, bw * max(0.0, value) / vmax)
            by = y + 8 + b * 20
            body.append(R(px, by, bw, 13, TRACK) + R(px, by, w, 13, fill, hatched))
            body.append(T(px + w + 8, by + 11, text, 13, "start", INK, "600"))
    return "".join(body), top + row_h * len(rows) + bottom


def draw_vgroups(width, groups, series, vmax=100.0, tick=None, value=None):
    """Grouped vertical bars. groups: (name, short name for narrow widths or None, [value or None per
    series], [count per series], extra lines under the name: [(wide text, narrow text)]);
    series: (name, fill, hatched). The value is written above each bar, the count above that (not narrow).
    `tick` labels the axis, `value` the bars."""
    narrow = width < 480
    tick = tick or (lambda v: "%d%%" % v)
    value_fmt = value or (lambda v: "%.1f%%" % v)
    marks, legend_y = legend(series, width)
    ticks = (0, 0.25, 0.5, 0.75, 1.0)
    left = max(46, int(max(tw(tick(vmax * v), 13) for v in ticks)) + 14)
    right = 10
    # room for the value label of the last group's last bar, which is centred on its bar
    half = max(tw(value_fmt(v), 14) for g in groups for v in g[2] if v is not None) / 2.0 if groups else 0
    group_w = (width - left - right) / max(1, len(groups))
    right = int(max(10, half + 5 - group_w / 2 + (min(46.0, group_w * 0.3) + group_w * 0.16) / 2))
    top = legend_y + 82
    extra_lines = max(len(g[4]) for g in groups) if groups else 0
    bottom = 30 + 19 * extra_lines
    plot_h = 210 if narrow else 250
    body = [marks]
    plot_w = width - left - right
    for value in ticks:
        y = top + plot_h * (1 - value)
        body.append(L(left, y, width - right, y) + T(left - 8, y + 5, tick(vmax * value), 13, "end", INK2))
    group_w = plot_w / max(1, len(groups))
    bar_w = min(46.0, group_w * 0.3)
    for index, (name, tiny, values, counts, extra) in enumerate(groups):
        base = left + index * group_w
        body.append(T(base + group_w / 2, top + plot_h + 22, (tiny or name) if narrow else name, 13 if narrow else 14, "middle", INK))
        for row, text in enumerate(extra):
            body.append(T(base + group_w / 2, top + plot_h + 22 + 19 * (row + 1), text[1] if narrow else text[0], 13, "middle", INK2))
        for s, value in enumerate(values):
            cx = base + group_w / 2 + (s - (len(series) - 1) / 2.0) * (bar_w + group_w * 0.16)
            lift = 0 if s % 2 == 0 else 34
            if value is None:
                body.append(T(cx, top + plot_h - 8 - lift, "未测", 13, "middle", INK3))
                continue
            bar_h = plot_h * max(0.0, value) / vmax
            body.append(R(cx - bar_w / 2, top + plot_h - bar_h, bar_w, bar_h, series[s][1], series[s][2]))
            if not narrow and counts[s]:
                body.append(T(cx, top + plot_h - bar_h - 24 - lift, counts[s], 13, "middle", INK2))
            body.append(T(cx, top + plot_h - bar_h - 8 - lift, value_fmt(value), 13 if narrow else 14, "middle", INK, "600"))
    return "".join(body), top + plot_h + bottom


def draw_lines(width, series, xs, xlabels, ymin, ymax, yticks, show_legend=True, end_labels=False, every=1):
    """Lines with markers and a value label at every `every`-th point; a label that would overlap another
    is moved away from its point. series: (name, fill, hatched, [(x, y, label)])."""
    narrow = width < 480
    marks, legend_y = legend([(s[0], s[1], s[2]) for s in series], width) if show_legend else ("", 0)
    left = 46
    right = int(max(tw(s[0], 14) for s in series) + 26) if end_labels and not narrow else 14
    top, plot_h = legend_y + 46, 210 if narrow else 280
    bottom = 19 * max(len(x) for x in xlabels) + 6
    x0, x1 = min(xs), max(xs)
    half = max(tw(p[2], 13) / 2.0 for s in series for p in s[3])  # the widest value label
    pad = min(half + 6, (width - left - right) * 0.2)  # keeps the labels of the first and last point inside
    plot_w = width - left - right - 2 * pad
    body = [marks]
    for value in yticks:
        y = top + plot_h * (1 - (value - ymin) / float(ymax - ymin))
        body.append(L(left, y, width - right, y) + T(left - 8, y + 5, "%d%%" % value, 13, "end", INK2))
    last_tick = -1000
    for index, x in enumerate(xs):
        cx = left + pad + plot_w * (x - x0) / float(x1 - x0)
        if narrow and cx - last_tick < 34:
            continue  # too close to the previous tick label on a narrow screen
        last_tick = cx
        for row, text in enumerate(xlabels[index]):
            body.append(T(cx, top + plot_h + 21 + row * 18, text, 13, "middle", INK2))
    labels = []
    for name, fill, hatched, points in series:
        coords = [
            (left + pad + plot_w * (x - x0) / float(x1 - x0), top + plot_h * (1 - (y - ymin) / float(ymax - ymin))) for x, y, _ in points
        ]
        body.append(
            '<polyline fill="none" stroke="%s" stroke-width="2.6" stroke-linejoin="round" points="%s"/>'
            % (fill, " ".join("%.1f,%.1f" % point for point in coords))
        )
        for index, ((x, y, text), (cx, cy)) in enumerate(zip(points, coords)):
            body.append(M(cx, cy, fill, hatched))
            if index % every == 0 and text:
                labels.append([cx, cy, text, tw(text, 13) / 2.0])
        if end_labels and not narrow:
            body.append(T(coords[-1][0] + 15, coords[-1][1] + 5, name, 14, "start", fill, "600"))
    placed = []
    for cx, cy, text, half_w in sorted(labels, key=lambda item: (item[0], item[1])):
        above = not any(abs(p[0] - cx) < 0.5 and p[5] == 0 for p in placed)
        ly = cy - 15 if above else cy + 24
        for _ in range(6):
            l, r, t, b = cx - half_w - 3, cx + half_w + 3, ly - 12, ly + 4
            if not any(l < p[2] and p[1] < r and t < p[4] and p[3] < b for p in placed):
                break
            ly = ly - 17 if above else ly + 17
        if above and ly < top - 30:
            ly = top - 30
        l, r, t, b = cx - half_w - 3, cx + half_w + 3, ly - 12, ly + 4
        body.append(T(cx, ly, text, 13, "middle", INK, "600"))
        placed.append([cx, l, r, t, b, 0 if above else 1])
    return "".join(body), top + plot_h + bottom


def draw_stacked(width, segments):
    """One bar split into its parts. segments: (name, value, value text, fill, hatched). A part too
    narrow for its label gets the label above, stacked when several such parts sit side by side."""
    total = sum(s[1] for s in segments) or 1.0
    height = 34
    inside, outside, x = [], [], 0.0
    for name, value, text, fill, hatched in segments:
        w = width * value / total
        label = "%s %s" % (name, text)
        if w >= tw(label, 14) + 10:
            inside.append((x, w, fill, hatched, label))
        elif w >= 0.05:
            to_end = x + w > width * 0.6
            lx = min(width, x + w + 1) if to_end else max(0.0, x + w - 1)
            l = lx - tw(label, 13) if to_end else lx
            level = 0
            while any(l < o[1] and o[0] < l + tw(label, 13) and level == o[4] for o in outside):
                level += 1
            outside.append((l, l + tw(label, 13), x, w, level, lx, label, to_end))
            inside.append((x, w, fill, hatched, None))
        else:
            inside.append((x, w, fill, hatched, None))
        x += w
    top = 38 + 17 * max([o[4] for o in outside] + [0])
    body = []
    for x, w, fill, hatched, label in inside:
        body.append(R(x, top, w, height, fill, hatched))
        if label:
            body.append(T(x + w / 2, top + height / 2 + 5, label, 14, "middle", on(fill), "600"))
    for l, r, x, w, level, lx, label, to_end in outside:
        ly = top - 22 - 17 * level
        body.append(L(x + w / 2, top - 5, lx, ly + 4, INK3) + T(lx, ly, label, 13, "end" if to_end else "start", INK2))
    return "".join(body), top + height + 6


def mini_bar(value, ref, fill, hatched):
    body = R(0, 0, 100, 10, TRACK) + (R(0, 0, 100.0 * value, 10, fill, hatched) if value is not None else "")
    if ref is not None:
        body += (
            '<line x1="%.1f" y1="-1" x2="%.1f" y2="11" stroke="%s" stroke-width="1.2" vector-effect="non-scaling-stroke" '
            'stroke-dasharray="3 2"/>' % (100.0 * ref, 100.0 * ref, INK3)
        )
    return '<svg class="mini" viewBox="0 0 100 10" preserveAspectRatio="none" aria-hidden="true">%s</svg>' % body


# ------------------------------------------------------------------ bake-off lookups
def warm_p50(block, *keys):
    value = get(block, *keys)
    return None if value is None else float(value)


def lat_paddle(doc):
    lat = get(doc, "latency_ms", default={}) or {}
    for key in ("en_PP-OCRv5_mobile_rec/binarize/2t", "en_PP-OCRv5_mobile_rec/binarize/1t", "en_PP-OCRv5_mobile_rec/asis/1t"):
        p50 = get(lat, key, "warm", "p50_ms")
        if p50 is not None:
            return float(p50)
    return warm_p50(doc, "ms_per_crop_in_eval", "en_PP-OCRv5_mobile_rec", "binarize", "median") or warm_p50(
        doc, "ms_per_crop_in_eval", "en_PP-OCRv5_mobile_rec", "asis", "median"
    )


def lat_vision(doc):
    lat = get(doc, "latency_ms", default={}) or {}
    for key in ("vision/rev3/nolc/pad", "vision/rev3/lc/pad"):
        p50 = get(lat, key, "warm_fresh_process_ms", "p50")
        if p50 is not None:
            return float(p50)
        p50 = get(lat, key, "warm_in_full_run", "p50")
        if p50 is not None:
            return float(p50)
    return None


def lat_p2t(doc):
    lat = get(doc, "latency_ms", default={}) or {}
    for key in ("pix2text/mfr-1.5/asis", "pix2text/mfr-1.5/pad"):
        p50 = get(lat, key, "warm_fresh_process_ms", "p50")
        if p50 is not None:
            return float(p50)
        p50 = get(lat, key, "warm_in_full_run", "p50")
        if p50 is not None:
            return float(p50)
    return None


def lat_easyocr(doc):
    lat = get(doc, "latency_ms", default={}) or {}
    for key in ("fp32/1thread", "fp32/2threads"):
        values = [v for v in (get(lat, key, "warm_p50_ms") or []) if v is not None]
        if values:
            return float(statistics.median(values))
    return None


def lat_trocr(doc):
    for variant in ("greedy_asis",):
        p50 = get(doc, "latency_ms", "warm_per_call_from_eval_sweep", variant, "p50_ms")
        if p50 is not None:
            return float(p50)
    return None


def ms_line(value):
    return "未测" if value is None else ("%.0f ms / 行" % value if value >= 100 else "%.1f ms / 行" % value)


def decode_stage(doc, model, suffix):
    """One stage of one model in a decoding summary: the entry whose name starts with `model` and ends
    with `suffix` ("PaddleOCR en · text repair" is model "PaddleOCR en", suffix "text repair")."""
    prefix = model + " · "
    for name, value in (get(doc, "stages") or {}).items():
        if name.startswith(prefix) and name.endswith(suffix):
            return value
    return None


# ------------------------------------------------------------------ collecting
def collect(src, args):
    normalize, alphabet = load_grammar()
    live = collections.OrderedDict()
    for name in ("bench2_pad", "probe2_pad", "bench2", "probe2"):
        live[name] = src.json(
            "local/equations/results/live_%s.json" % name, "第 3、5、6、8、9 节，样本浏览器" if name.endswith("_pad") else "第 6 节（留白裁剪的对照）"
        )
    data = {
        "src": src,
        "generated": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "normalize": normalize or fallback_normalize,
        "real_grammar": normalize is not None,
        "alphabet": alphabet,
        "live": live,
        "decode": {
            "probe": src.json("local/equations/results/decoding_summary.json", "第 6、7 节"),
            "bench": src.json("local/equations/results/decoding_bench_summary.json", "第 6 节"),
        },
        "bakeoff": {
            "paddle": src.json("local/equations/bakeoff/paddle/summary.json", "第 7 节（每行耗时）"),
            "p2t": src.json("local/equations/bakeoff/p2t/summary.json", "第 7 节（每行耗时）"),
            "easyocr": src.json("local/equations/bakeoff/easyocr/summary.json", "第 7 节（每行耗时）"),
            "trocr": src.json("local/equations/bakeoff/trocr/summary.json", "第 7 节（整行读对、每行耗时）"),
        },
        "query": src.json("local/qa/demo_query_forms.json", "第 10 节"),
        "legacy": {
            "regression": src.json("docs/regression.json", "第 11 节（公布数据）"),
            "multi": src.json("docs/multi-benchmark.json", "第 11 节（公布数据）"),
            "free": src.json("docs/free-benchmark.json", "第 11 节（公布数据）"),
            "board": src.json("docs/board.json", "第 11 节（板端耗时）"),
            "spacing": src.text("docs/spacing.txt", "第 11 节（间距测试）"),
        },
        "repro": {
            key: src.json("local/equations/arith_repro/%s.json" % name, "第 11 节（本机复现）")
            for key, name in (("front", "front"), ("multi", "multi-benchmark"), ("rotation", "rotation"), ("mild", "mild"))
        },
        "manifests": collections.OrderedDict(
            (name, src.json("local/equations/%s/manifest.json" % name, "第 13 节（样本集说明）"))
            for name in ("probe", "bench", "probe2", "bench2")
        ),
        "causes": {},
        "thumbs": {},
        "unit_tests": args.unit_tests,
    }
    # The real handwritten page (the user's own test page) and the rules of the live reading.
    steady_source = src.text("papermind/equations/steady.py", "第 2 节（投票与定格的默认参数）")
    formula_source = src.text("papermind/equations/backend_formula.py", "第 1 节（公式模型的名称）")
    data["real"] = src.json(REAL_ROOT + "/real_results.json", "第 1、2 节（用户手写页：逐行识别、四道题、找行、稳定读数）")
    data["real_before"] = src.json(REAL_ROOT + "/real_results_before_tail.json", "第 1 节（行尾补读之前的同一组测量）")
    data["formula_probe2"] = src.json(REAL_ROOT + "/formula_probe2.json", "第 1 节（公式模型在合成页上）")
    data["jitter"] = src.json("local/qa/jitter_sim2.json", "第 2 节（上一版识别模型的抖动模拟）")
    data["div"] = src.json("local/qa/div_sign/div_sign.json", "第 1 节（÷ 写法的核对）")
    data["board_live"] = src.json("local/qa/board_check_live.json", "第 11 节（这次在真机上重跑的自检）")
    data["camera"] = src.json(REAL_ROOT + "/camera_stats.json", "第 11、13 节（真机相机的画面统计，只有数字）")
    data["rate_log"] = src.text("local/qa/unitv2/rate.log", "第 11 节（真机取帧的帧率）")
    data["vote"] = (init_defaults(steady_source, "Steady"), init_defaults(steady_source, "Capture"))
    data["formula_model"] = source_constant(formula_source, "DEFAULT_MODEL")
    for name, report in live.items():
        if report and isinstance(report.get("pages"), list) and isinstance(report.get("accuracy"), dict):
            data["causes"][name] = page_causes(report, data["normalize"], data["real_grammar"])
    png = src.file("docs/multi.png", "第 11 节（原应用截图）")
    data["multi_png"] = None
    if png is not None:
        if png.stat().st_size <= 400 * 1024:
            data["multi_png"] = "data:image/png;base64," + base64.b64encode(png.read_bytes()).decode("ascii")
        else:
            data["multi_png"] = "too-large"
    if args.no_photos:
        data["photos"], data["photo_error"] = None, "生成时用了 --no-photos，没有运行原项目的识别器。"
    else:
        data["photos"], data["photo_error"] = read_photos(src)

    def thumb(set_name, page):
        key = (set_name, page.get("id"))
        if key not in data["thumbs"]:
            path = src.root / "local" / "equations" / set_name / str(page.get("file") or "")
            data["thumbs"][key] = thumb_of(path, [line["box"] for line in page.get("lines") or [] if line.get("box")])
        return data["thumbs"][key]

    data["thumb"] = thumb
    return data


def read_photos(src):
    """The bundled photos through the original recogniser: [(key, file name, caption, result, thumb)], error."""
    entries = [(key, src.file("assets/" + name, "第 11 节（随包样图）"), caption) for key, name, caption in PHOTOS]
    if any(path is None for _, path, _ in entries):
        return [], "缺少 assets/plain-*.jpg。"
    try:
        from papermind.free import FreeReader

        reader = FreeReader()
    except Exception as error:  # noqa: BLE001 - shown on the page instead of failing
        return [], "无法运行原项目的识别器 papermind.free.FreeReader（%s）。" % str(error)[:100]
    out = []
    for key, path, caption in entries:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        try:
            result = reader.detect(image, "auto")
            rows = result.get("lines") or [result]
            out.append((key, path.name, caption, result, crop_around(image, [row["box"] for row in rows if row.get("box")])))
        except Exception as error:  # noqa: BLE001
            out.append((key, path.name, caption, {"error": str(error)[:100]}, None))
    return out, ""


# ------------------------------------------------------------------ sections
def kpi(label, value, sub="", note=""):
    return '<div class="kpi"><div class="k-label">%s</div><div class="k-value">%s</div>%s%s</div>' % (
        label,
        value,
        ('<div class="k-sub">%s</div>' % sub) if sub else "",
        ('<div class="k-note">%s</div>' % note) if note else "",
    )


def live_ready(report):
    return bool(report) and isinstance(report.get("pages"), list) and isinstance(report.get("accuracy"), dict)


# ------------------------------------------------------------------ the real handwritten page
def init_defaults(source, cls):
    """Numeric default arguments of a class's __init__ in a source text, read without importing it."""
    if not source:
        return {}
    head = re.search(r"^class %s\b.*?def __init__\((.*?)\)\s*:" % re.escape(cls), source, re.S | re.M)
    if not head:
        return {}
    return {name: float(value) for name, value in re.findall(r"(\w+)\s*=\s*(-?\d+(?:\.\d+)?)", head.group(1))}


def source_constant(source, name):
    """The string value of `NAME = "..."` in a source text, or None."""
    match = re.search(r"^%s\s*=\s*[\"']([^\"']+)[\"']" % re.escape(name), source or "", re.M)
    return match.group(1) if match else None


def mark(ok):
    """对 / 错 written out with its sign, so the meaning does not rest on colour."""
    return '<span class="mark %s">%s</span>' % ("ok" if ok else "bad", "✓ 对" if ok else "✗ 错")


def real_image(C, name):
    """A problem cut out of the user's page: 640 px wide at most, in colour."""
    return file_image(C["src"].file(REAL_ROOT + "/cases/" + name, "第 1 节（题目图片）"), width=REAL_IMG_W, color=True)


def formula_note(C):
    """The formula model on the synthetic pages, against the previous recogniser that was chosen on them."""
    doc = C.get("formula_probe2")
    if not doc or not isinstance(doc.get("pages"), list):
        return missing("未运行：缺少 %s/formula_probe2.json，没有公式模型在合成页上的成绩。" % REAL_ROOT)
    pages = [page for page in doc["pages"] if isinstance(page, dict)]
    total_lines = sum(len(page.get("truth") or []) for page in pages)
    plain_ok = sum(1 for page in pages if get(page, "variants", "plain", "page_ok"))
    plain_lines = sum(get(page, "variants", "plain", "lines_ok") or 0 for page in pages)
    enh_ok = sum(1 for page in pages if get(page, "variants", "enh", "page_ok"))
    enh = "；先把纸面压平再识别时 %s 页" % NUM.span("fp_enh_ok", fmt_int(enh_ok)) if pages and get(pages[0], "variants", "enh") else ""
    text = (
        "<h3>公式模型在合成页上的成绩</h3>"
        "<p>合成页是用 MNIST 和 EMNIST 的字形拼出来的，运算符和括号是程序画的，和真实的手写纸面差别很大。"
        "公式模型 %s 在 <code>%s</code> 这批页面上整页解对 %s / %s 页（%s），%s 行里读对 %s 行（%s）%s。"
        % (
            esc(C.get("formula_model") or "手写公式模型"),
            esc(str(doc.get("set") or "合成页")),
            NUM.span("fp_plain_ok", fmt_int(plain_ok)),
            NUM.span("fp_pages", fmt_int(len(pages))),
            NUM.span("fp_plain_pct", pct(share(plain_ok, len(pages)))),
            NUM.span("fp_lines", fmt_int(total_lines)),
            NUM.span("fp_plain_lines", fmt_int(plain_lines)),
            NUM.span("fp_plain_line_pct", pct(share(plain_lines, total_lines))),
            enh,
        )
    )
    old = C["live"].get("probe2") or {}
    acc = old.get("accuracy") or {}
    text += "上一版识别模型 backend_paddle 当初就是在这批合成页上选出来的，"
    if acc.get("pages"):
        text += "它在同一批页面上整页解对 %s / %s 页（%s）、%s 行里读对 %s 行，" % (
            NUM.span("fp_old_solved", fmt_int(acc.get("solved"))),
            NUM.span("fp_old_pages", fmt_int(acc["pages"])),
            NUM.span("fp_old_pct", pctf(acc.get("accuracy"))),
            NUM.span("fp_old_lines", fmt_int(acc.get("lines"))),
            NUM.span("fp_old_line_exact", fmt_int(acc.get("line_exact"))),
        )
    text += "所以合成页上的排名没有带到真实手写上：在合成页上落后的公式模型，在用户的真实手写页上读对的行更多。</p>"
    return text


def sec_real(C):
    """(lead, body): the user's page line by line, its problems solved, the formula model on synthetic pages."""
    real = C.get("real")
    if not isinstance(real, dict):
        return None, missing("未运行：缺少 %s/real_results.json（用户手写页的逐行识别、四道题的求解、找行和读数稳定性）。" % REAL_ROOT)
    photo = real.get("photo") if isinstance(real.get("photo"), dict) else {}
    lines = [line for line in photo.get("lines") or [] if isinstance(line, dict)]
    cases = [case for case in real.get("cases") or [] if isinstance(case, dict)]
    if not lines or not cases:
        return None, missing("未运行：%s/real_results.json 里没有逐行结果或题目结果。" % REAL_ROOT)
    n_lines, n_cases = len(lines), len(cases)
    old = photo.get("old_exact")
    old = sum(1 for line in lines if line.get("old_exact")) if old is None else old
    new = photo.get("new_exact")
    new = sum(1 for line in lines if line.get("new_exact")) if new is None else new
    solved = real.get("cases_solved")
    solved = sum(1 for case in cases if case.get("solved")) if solved is None else solved
    lead = (
        "用户自己手写的一页（手机拍照，%s 行、%s 道题，只用来测试，没有参与训练）：上一版识别模型 backend_paddle 在这页上失败，%s 行里只读对 %s 行；"
        "换成 PaddleOCR 的手写公式模型 backend_formula（%s，输出 LaTeX，不给置信度）后读对 %s 行，%s 道题里解对 %s 道。"
        "求解器现在能算乘方和小数，一页可以写多道题。这一页用来看真实笔迹上错在哪里，不是统计意义上的准确率。"
        % (
            NUM.span("real_lines", fmt_int(n_lines)),
            NUM.span("real_cases", fmt_int(n_cases)),
            NUM.span("real_lines", fmt_int(n_lines)),
            NUM.span("real_old_lines", fmt_int(old)),
            esc(C.get("formula_model") or "手写公式模型"),
            NUM.span("real_new_lines", fmt_int(new)),
            NUM.span("real_cases", fmt_int(n_cases)),
            NUM.span("real_solved", fmt_int(solved)),
        )
    )
    strip = [
        ("上一版模型读对", "%s / %s 行（%s）" % (NUM.span("real_old_lines", fmt_int(old)), NUM.span("real_lines", fmt_int(n_lines)), NUM.span("real_old_pct", pct(share(old, n_lines))))),
        ("公式模型读对", "%s / %s 行（%s）" % (NUM.span("real_new_lines", fmt_int(new)), NUM.span("real_lines", fmt_int(n_lines)), NUM.span("real_new_pct", pct(share(new, n_lines))))),
        ("解对的题", "%s / %s" % (NUM.span("real_solved", fmt_int(solved)), NUM.span("real_cases", fmt_int(n_cases)))),
    ]
    parts = [
        '<div class="strip"><span class="strip-title">整页照片 <span class="mute">（%s）</span></span>%s</div>'
        % (esc(real.get("date") or "拍摄日期未记录"), "".join('<span class="strip-item"><span class="s-lab">%s</span> %s</span>' % item for item in strip))
    ]
    rows = []
    for index, line in enumerate(lines, 1):
        shown = "<code class=\"eq\">%s</code>" % esc(line.get("new") or "（没读出）")
        latex = str(line.get("new_latex") or "")
        if latex and latex.replace(" ", "") != str(line.get("new") or "").replace(" ", ""):
            shown += '<br><span class="mute">LaTeX：<code>%s</code></span>' % esc(latex)
        if line.get("new_tail"):
            shown += '<br><span class="mute">行尾补读：右半边读成 <code>%s</code>，= 后面多读的数字已去掉</span>' % esc(line["new_tail"])
        rows.append(
            (
                fmt_int(index),
                "<code class=\"eq\">%s</code>" % esc(line.get("truth") or ""),
                "<code class=\"eq\">%s</code>" % esc(line.get("old") or "（没读出）"),
                shown,
                mark(line.get("old_exact")),
                mark(line.get("new_exact")),
            )
        )
    parts.append(
        "<h3>整页照片逐行比较</h3>"
        + table(["行", "写的是", "上一版识别模型读成", "公式模型读成", "上一版", "公式模型"], rows,
                "上一版识别模型一栏是文法约束解码之后的文字；公式模型一栏是整行转成普通字符的写法，模型给出的 LaTeX 另列。"
                "对 = 与写下的一行逐字一致（比较时忽略空格，以及只包着一个数的括号）。")
    )
    wrong = [line for line in lines if not line.get("new_exact")]
    if wrong:
        items = []
        for line in wrong:
            truth = str(line.get("truth") or "")
            fixed = [str(case.get("id") or "") for case in cases if truth and truth in (case.get("truth") or []) and truth in (case.get("read") or [])]
            items.append(
                "<code class=\"eq\">%s</code> 读成 <code class=\"eq\">%s</code>%s"
                % (esc(truth), esc(line.get("new") or ""), "（裁成单题 %s 后读对）" % esc("、".join(fixed)) if fixed else "")
            )
        parts.append("<p>公式模型在整页照片里仍读错 %s 行：%s。</p>" % (NUM.span("real_new_wrong", fmt_int(len(wrong))), "；".join(items)))
    tails = [line for line in lines if line.get("new_tail")]
    if tails:
        before = C.get("real_before") if isinstance(C.get("real_before"), dict) else {}
        shaken = []
        for line in tails:
            for case in cases:
                if line.get("truth") not in (case.get("truth") or []):
                    continue
                row = next((item for item in before.get("stability") or [] if isinstance(item, dict) and item.get("id") == case.get("id")), None)
                if row:
                    right = "答案帧帧都对，" if row.get("frame_right") and row.get("frame_right") == (row.get("frames") or row.get("frame_right")) else ""
                    shaken.append("%s 这道题%s显示的文字在帧间变了 %s 次" % (esc(case.get("id")), right, NUM.span("tail_%s_changes" % case.get("id"), fmt_int(row.get("frame_changes")))))
        parts.append(
            "<p>模型会把一行末尾的 <code class=\"eq\">=</code> 后面多读出一位数字（%s），一道写对的题就被判成错。%s长行被缩到模型的画布宽度（384 像素）之后，行尾很小。"
            "现在凡是读成「= 加一两位数字」的长行，程序会把它的右半边放大重读一次：右半边的末尾是光秃秃的 <code class=\"eq\">=</code>，多读的数字就去掉，"
            "这一行记为自动修正；右半边也读到那个数字，就保留。</p>"
            % (
                "、".join('<code class="eq">%s</code> 的 LaTeX 是 <code>%s</code>' % (esc(line.get("new") or ""), esc(line.get("new_latex") or "")) for line in tails),
                ("加上这一步之前，同一组晃动的相机画面上，%s。" % "；".join(shaken)) if shaken else "",
            )
        )

    cards = []
    for case in cases:
        cid = str(case.get("id") or "")
        ok = bool(case.get("solved"))
        picture = real_image(C, cid + ".png")
        facts = [
            ("写的", "<code class=\"eq\">%s</code>" % esc("；".join(case.get("truth") or []))),
            ("读成", "<code class=\"eq\">%s</code>" % esc("；".join(case.get("read") or []))),
            ("答案", '<span class="ans">%s</span>' % esc(case.get("display") or case.get("answer") or "–")),
        ]
        if not ok and case.get("expected") not in (None, ""):
            facts.append(("应为", '<span class="ans">%s</span>' % esc(case.get("expected"))))
        steps = case.get("steps") or []
        if steps:
            facts.append(("步骤", '<ol class="steps">%s</ol>' % "".join("<li>%s</li>" % esc(step) for step in steps)))
        if case.get("ms") is not None:
            facts.append(("用时", "%s ms" % NUM.span("real_%s_ms" % cid, fmt_ms(case.get("ms")))))
        if case.get("issue"):
            facts.append(("提示", esc(case.get("issue"))))
        cards.append(
            '<div class="case %s">%s<div class="case-top"><span class="case-id">%s</span><span class="mute">%s</span>%s</div>'
            "<p class=\"case-note\">%s</p><dl class=\"case-facts\">%s</dl></div>"
            % (
                "ok" if ok else "bad",
                img(picture, "手写的题目 " + cid, "case-img") if picture else '<div class="case-img none">缺少题目图片</div>',
                esc(cid),
                esc(REAL_KIND.get(case.get("kind"), str(case.get("kind") or ""))),
                mark(ok),
                esc(case.get("note") or ""),
                "".join("<dt>%s</dt><dd>%s</dd>" % (esc(a), b) for a, b in facts),
            )
        )
    parts.append("<h3>每一道题：读入与求解</h3>" + '<div class="cases">%s</div>' % "".join(cards))
    if real.get("cold_ms") is not None:
        parts.append(
            '<p class="mute">用时是模型加载之后、每页一到两行的读数。程序启动后第一次读一页要先加载模型，这一页用了 %s ms。</p>'
            % NUM.span("real_cold_ms", fmt_ms(real["cold_ms"]))
        )
    misses = [case for case in cases if not case.get("solved")]
    if len(misses) == 1:
        miss = misses[0]
        truth = "".join(miss.get("truth") or [])
        read = "".join(miss.get("read") or [])
        text = "唯一没解对的是 <strong>%s</strong>（%s）：" % (esc(miss.get("id") or ""), esc(miss.get("note") or ""))
        if read == truth.replace("8/4", "814"):
            text += "除号写得很短，像一个 1，<code class=\"eq\">8/4</code> 被读成了 <code class=\"eq\">814</code>；"
        else:
            text += "题目读错了（<code class=\"eq\">%s</code> 读成 <code class=\"eq\">%s</code>）；" % (esc(truth), esc(read))
        text += (
            "整题读成 <code class=\"eq\">%s</code>，算出 %s，应为 %s。错在读题，不在求解。"
            % (esc(read), esc(miss.get("answer") or ""), esc(miss.get("expected") or ""))
        )
        parts.append('<p class="note">%s</p>' % text)
    elif misses:
        parts.append('<p class="note">没解对的题：%s。</p>' % "、".join("<strong>%s</strong>" % esc(str(m.get("id") or "")) for m in misses))
    parts.append(div_note(C, cases))
    parts.append(formula_note(C))
    return lead, "".join(parts)


def ink_image(path, width=440):
    """A page cut down to its ink (with a margin), `width` px wide, as a data URI; None without ink."""
    if not path or not Path(path).is_file():
        return None
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    ink = cv2.findNonZero(cv2.threshold(image, 127, 255, cv2.THRESH_BINARY_INV)[1])
    if ink is None:
        return None
    ys, xs = ink[:, 0, 1], ink[:, 0, 0]
    margin = max(12, int(0.35 * (ys.max() - ys.min())))
    top, bottom = max(0, int(ys.min()) - margin), min(image.shape[0], int(ys.max()) + margin)
    left, right = max(0, int(xs.min()) - margin), min(image.shape[1], int(xs.max()) + margin)
    crop = image[top:bottom, left:right]
    scale = min(1.0, width / float(crop.shape[1]))
    size = (max(1, int(round(crop.shape[1] * scale))), max(1, int(round(crop.shape[0] * scale))))
    crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".png", crop)
    return ("data:image/png;base64," + base64.b64encode(buffer).decode("ascii"), size[0], size[1]) if ok else None


def div_note(C, cases):
    """÷ written as a sign in handwriting-style fonts: is it read as division?"""
    doc = C.get("div")
    if not isinstance(doc, dict) or not isinstance(doc.get("rows"), list):
        return missing("未运行：缺少 %s/div_sign.json，没有 ÷ 写法的核对。" % DIV_ROOT)
    rows = [row for row in doc["rows"] if isinstance(row, dict)]
    if not rows:
        return missing("未运行：div_sign.json 里没有结果。")
    fonts = collections.OrderedDict()
    for row in rows:
        name = Path(str((doc.get("fonts") or {}).get(row.get("font")) or "")).stem or str(row.get("font") or "")
        item = fonts.setdefault(name, {"key": str(row.get("font") or ""), "frames": 0, "right": 0, "division": 0, "divisions": 0})
        item["frames"] += int(row.get("frames") or 0)
        item["right"] += int(row.get("right") or 0)
        for read in row.get("reads") or []:
            text = "".join(str(line or "") for line in read)
            for a, b in re.findall(r"(\d+)÷(\d+)", str(row.get("problem") or "")):
                item["divisions"] += 1
                item["division"] += int(("%s/%s" % (a, b)) in text)
    short = next((case for case in cases if "8/4" in "".join(case.get("truth") or []) and "814" in "".join(case.get("read") or [])), None)
    why = (
        "没解对的 <strong>%s</strong> 里，<code class=\"eq\">8/4</code> 的斜杠写得很短，被读成了 1。改成 ÷ 以后读得怎样？" % esc(short.get("id") or "")
        if short
        else "斜杠写得很短时会被读成 1。写成 ÷ 以后读得怎样？"
    )
    text = (
        "<h3>除号写成 ÷</h3><p>%s把四道题里的 / 改写成 ÷（* 改写成 ×），用 macOS 的 %s 种手写风格字体渲染成页面，每题一张干净图加三帧相机模拟的画面，共 %s 帧："
        "÷ 所在的位置读成除号 %s 次（共 %s 次），整题解对 %s 帧。</p>"
        % (
            why,
            NUM.span("div_fonts", fmt_int(len(fonts))),
            NUM.span("div_frames", fmt_int(sum(item["frames"] for item in fonts.values()))),
            NUM.span("div_division", fmt_int(sum(item["division"] for item in fonts.values()))),
            NUM.span("div_divisions", fmt_int(sum(item["divisions"] for item in fonts.values()))),
            NUM.span("div_right", fmt_int(sum(item["right"] for item in fonts.values()))),
        )
    )
    table_rows = []
    for index, (name, item) in enumerate(fonts.items()):
        key = re.sub(r"[^a-z0-9]+", "", item["key"].lower()) or str(index)
        table_rows.append(
            (
                esc(name),
                NUM.span("div_%s_frames" % key, fmt_int(item["frames"])),
                "%s / %s" % (NUM.span("div_%s_division" % key, fmt_int(item["division"])), fmt_int(item["divisions"])),
                "%s / %s" % (NUM.span("div_%s_right" % key, fmt_int(item["right"])), fmt_int(item["frames"])),
            )
        )
    text += table(["字体", "帧数", "÷ 读成除号", "整题解对"], table_rows, "每道题 4 帧：一张干净图，三帧调暗、虚化、加噪点、JPEG 压缩的相机模拟画面。")
    pictures = []
    for name, item in fonts.items():
        found = next((row for row in rows if str(row.get("font") or "") == item["key"] and "÷" in str(row.get("problem") or "") and "f(" not in str(row.get("problem") or "")), None)
        if found is None:
            continue
        index = rows.index(found) % 4 + 1
        picture = ink_image(C["src"].file("%s/div_%s_%d.png" % (DIV_ROOT, item["key"], index), "第 1 节（÷ 写法的核对，渲染的页面）"), width=440)
        if picture:
            pictures.append('<figure class="fig">%s<figcaption>%s：<code class="eq">%s</code></figcaption></figure>' % (img(picture, "渲染的页面 " + name, "div-img"), esc(name), esc(found.get("problem") or "")))
    if pictures:
        text += '<div class="div-pages">%s</div>' % "".join(pictures)
    text += (
        '<p class="note">这是字体渲染出来的字，不是真实手写。它只说明两件事：公式模型认识 ÷ 这个符号（LaTeX 里的 <code>\\div</code>），'
        "程序把它当作除法（<code>\\div</code> 转成 <code>/</code>，和斜杠写法走同一条求解路径）。真实手写的 ÷ 还没有在相机上测过。</p>"
    )
    return text


def camera_note(C):
    """The UnitV2 camera as it behaved while testing: frame rate from the run log, how the picture
    looked (statistics only: camera frames are never saved)."""
    stats = [item.get("stats") or {} for item in (get(C.get("camera"), "camera") or []) if isinstance(item, dict)]
    log = C.get("rate_log") if isinstance(C.get("rate_log"), str) else ""
    fps = re.search(r"frames only[^\n]*?: ([\d.]+) frames/s", log)
    opened = re.search(r"camera open in ([\d.]+) s", log)
    kib = re.search(r"JPEG bytes per frame: median=(\d+)", log)
    if not stats and not fps:
        return missing("未运行：没有真机相机的记录（local/qa/unitv2/rate.log、camera_stats.json）。")
    means = [item["mean"] for item in stats if isinstance(item.get("mean"), (int, float))]
    stds = [item["std"] for item in stats if isinstance(item.get("std"), (int, float))]
    sizes = sorted({tuple(item.get("size") or ()) for item in stats if len(item.get("size") or []) == 2})
    size = ("%d×%d" % sizes[0]) if len(sizes) == 1 else ""  # one frame size, as the camera gives it
    text = "<p>%s 真机取帧：" % tag("这次实测", "repro")
    if opened:
        text += "相机打开用时 %s 秒，" % NUM.span("cam_open", "%.1f" % float(opened.group(1)))
    if fps:
        text += "%s经 SSH 取回并解码 %s 帧/秒" % (
            size + " 像素的画面" if size else "画面",
            NUM.span("cam_fps", "%.1f" % float(fps.group(1))),
        )
        if kib:
            text += "，每帧约 %s KB" % NUM.span("cam_kib", fmt_int(round(int(kib.group(1)) / 1024.0)))
        text += "。"
    if means:
        dark = statistics.median(means) < 80 and statistics.median(stds) < 8
        text += (
            "测试时记下统计量的 %s 帧：平均亮度的中位数是 %s / 255，明暗起伏（标准差）%s，%s%s。相机帧一律不保存，这里只有数字。</p>"
            % (
                NUM.span("cam_frames", fmt_int(len(stats))),
                NUM.span("cam_mean", "%.1f" % statistics.median(means)),
                NUM.span("cam_std", "%.1f" % statistics.median(stds)),
                "偏暗、发平，笔迹和纸面几乎分不开" if dark else "",
                "；这几帧里找到的行数最多是 %s" % NUM.span("cam_lines", fmt_int(max(int(item.get("lines") or 0) for item in stats))) if any("lines" in item for item in stats) else "",
            )
        )
    return text


def vote_rules(C):
    """How the live reading and the capture work, with the defaults read from steady.py."""
    vote, capture = C.get("vote") or ({}, {})
    if not all(k in vote for k in ("window", "min_votes", "enter", "hold", "margin")) or not all(k in capture for k in ("duration", "agree")):
        return ""
    whole = lambda value: "%d%%" % round(100 * value)  # noqa: E731
    return (
        "投票是可选的：打开它（启动参数 <code>--steady 秒数</code>）之后，显示的读数才不是某一帧的结果，而是对最近 %s 秒里各帧读数的计票——"
        "一个读数要占这些帧的 %s 以上、并且至少出现在 %s 帧里，才会显示出来；"
        "显示之后只要还占 %s 就保持，另一个读数的得票要领先 %s 才能替换它。定格键不依赖投票是否打开：按下后，程序再读 %s 秒的画面对读数投一次票，"
        "得票超过 %s 的结果被冻结，不再随画面变化。"
        % (
            NUM.span("vote_window", "%g" % vote["window"]),
            NUM.span("vote_enter", whole(vote["enter"])),
            NUM.span("vote_min_votes", "%d" % round(vote["min_votes"])),
            NUM.span("vote_hold", whole(vote["hold"])),
            NUM.span("vote_margin", whole(vote["margin"] - 1)),
            NUM.span("capture_duration", "%g" % capture["duration"]),
            NUM.span("capture_agree", whole(capture["agree"])),
        )
    )


def sec_steady(C):
    """(lead, body): line location with the page flattened, the live reading on a shaken camera, the capture."""
    real = C.get("real")
    if not isinstance(real, dict):
        return None, missing("未运行：缺少 %s/real_results.json，没有找行和读数稳定性的结果。" % REAL_ROOT)
    capture = (C.get("vote") or ({}, {}))[1] or {}
    lead = (
        "相机画面里的光照不均匀，一行会断成几段。默认的做法最简单：每一帧都直接读、直接显示。"
        "对最近几秒的读数投票是一个可选模式（启动时加 <code>--steady 秒数</code> 才打开），定格键则总会对 %s 秒内的读数投一次票并把结果冻结。"
        "这里看三件事：先把纸面压平再找行，能多找到多少完整的行；逐帧读数在晃动的画面上稳不稳；可选的投票和定格各带来什么。"
        % (NUM.span("capture_duration", "%g" % capture["duration"]) if "duration" in capture else "一段")
    )
    parts = []
    rows = []
    for quality in ("good", "poor"):
        item = get(real, "locate", quality)
        if not isinstance(item, dict) or not item.get("frames"):
            continue
        frames = item["frames"]
        cells = [QUALITY_CN.get(quality, quality), NUM.span("locate_%s_frames" % quality, fmt_int(frames))]
        for key, name in (("raw", "raw"), ("flatten", "flat")):
            value = item.get(key)
            cells.append(
                "%s（%s）"
                % (
                    NUM.span("locate_%s_%s" % (name, quality), fmt_int(value)),
                    NUM.span("locate_%s_%s_pct" % (name, quality), pct(share(value, frames))),
                )
                if value is not None
                else "–"
            )
        rows.append(tuple(cells))
    if rows:
        parts.append(
            "<h3>找行：先把纸面的光照压平</h3>"
            + table(
                ["相机画面", "帧数", "直接找行：每行都完整找到的帧", "先压平再找行：每行都完整找到的帧"],
                rows,
                "四道题各做成一帧相机画面（调暗、虚化、加噪点、JPEG 压缩），分两种画面质量。找行是在干净的扫描图上调出来的；"
                "相机画面有光照渐变、灰纸和阴影，一行会断成几段，或者噪声被当成一行。"
                "把画面除以它自己的光照（<code>papermind/equations/enhance.py</code> 的 <code>flatten</code>），纸面处处变白之后再找行。",
            )
        )
    else:
        parts.append(missing("未运行：real_results.json 里没有找行（locate）的结果。"))

    stability = [row for row in real.get("stability") or [] if isinstance(row, dict)]
    if not stability:
        parts.append(missing("未运行：real_results.json 里没有稳定读数（stability）的结果。"))
    else:
        per_page = next((int(row["frames"]) for row in stability if row.get("frames")), 0)  # frames read for each problem, when the file says
        rows = []
        for row in stability:
            cid = str(row.get("id") or "")
            right = int(row.get("frame_right") or 0)
            total = int(row.get("frames") or 0)
            final = esc(row.get("vote_final") or "（没有读数）")
            if row.get("vote_support") is not None:
                final += '<br><span class="mute">占窗内 %s 的帧</span>' % NUM.span("stab_%s_vote_support" % cid, pctf(row.get("vote_support")))
            if row.get("capture_ok"):
                held = "成立"
                if row.get("capture_support") is not None:
                    held += '<br><span class="mute">占 %s 的帧</span>' % NUM.span("stab_%s_capture_support" % cid, pctf(row.get("capture_support")))
            else:
                held = "没有成立"
            rows.append(
                (
                    "<strong>%s</strong>" % esc(cid),
                    "%s / %s" % (NUM.span("stab_%s_frame_right" % cid, fmt_int(right)), NUM.span("stab_%s_frames" % cid, fmt_int(total)) if total else "–"),
                    NUM.span("stab_%s_answer_changes" % cid, fmt_int(row.get("answer_changes"))) if row.get("answer_changes") is not None else "–",
                    NUM.span("stab_%s_frame_changes" % cid, fmt_int(row.get("frame_changes"))),
                    NUM.span("stab_%s_vote_changes" % cid, fmt_int(row.get("vote_changes"))),
                    final,
                    mark(row.get("vote_right")),
                    "%s %s" % (held, mark(row.get("capture_right"))),
                )
            )
        frame_sum = sum(int(row.get("frame_changes") or 0) for row in stability)
        answer_sum = sum(int(row.get("answer_changes") or 0) for row in stability)
        wrong = [row for row in stability if int(row.get("frame_right") or 0) != (int(row.get("frames") or 0) or int(row.get("frame_right") or 1))]
        vote_sum = sum(int(row.get("vote_changes") or 0) for row in stability)
        still = sum(1 for row in stability if int(row.get("vote_changes") or 0) <= 1)
        cap_ok = sum(1 for row in stability if row.get("capture_ok"))
        cap_right = sum(1 for row in stability if row.get("capture_ok") and row.get("capture_right"))
        parts.append(
            "<h3>逐帧读数（默认）与投票后的读数（可选模式）</h3>"
            + table(
                ["题", "逐帧读对的帧数", "逐帧答案变化", "逐帧显示变化", "投票后读数变化", "投票后的读数", "投票后", "定格"],
                rows,
                "每题在晃动的相机画面上连续读同样多的帧。逐帧 = 每一帧单独给出并直接显示的结果（默认的做法）；投票后 = 打开投票之后显示的读数。"
                "答案变化 = 相邻两帧之间答案改变的次数；显示变化 = 答案写出来的文字改变的次数，答案相同而写法变了也算。投票后记的 1 次是读数第一次出现。"
                "定格 = 在其中一段画面上按一次定格键。",
            )
            + (
                "<p>默认逐帧显示时，%s 道题各 %s 帧，答案和显示的文字都没有变过（其中 %s 道题帧帧读对，%s 道题每一帧都读成同一个错题）："
                "逐帧读数本身已经稳定，打开可选的投票没有带来可见的差别（投票后的读数也都没有变，合计 %s 次变化，都是读数第一次出现）。定格 %s 次，%s 次给出的答案正确。</p>"
                % (
                    NUM.span("stab_pages", fmt_int(len(stability))),
                    NUM.span("stab_frames_each", fmt_int(per_page)),
                    NUM.span("stab_all_right", fmt_int(len(stability) - len(wrong))),
                    NUM.span("stab_wrong", fmt_int(len(wrong))),
                    NUM.span("stab_vote_changes", fmt_int(vote_sum)),
                    NUM.span("stab_capture_ok", fmt_int(cap_ok)),
                    NUM.span("stab_capture_right", fmt_int(cap_right)),
                )
                if not frame_sum and not answer_sum and per_page
                else "<p>默认逐帧显示时，%s 道题里 %s 道题帧帧读对；答案在相邻帧之间变了 %s 次，显示的文字变了 %s 次。打开可选的投票之后 %s 题里有 %s 题的读数从出现起没有再变（合计 %s 次变化，都是读数第一次出现）。定格 %s 次，%s 次给出的答案正确。</p>"
                % (
                    NUM.span("stab_pages", fmt_int(len(stability))),
                    NUM.span("stab_all_right", fmt_int(len(stability) - len(wrong))),
                    NUM.span("stab_answer_changes", fmt_int(answer_sum)),
                    NUM.span("stab_frame_changes", fmt_int(frame_sum)),
                    NUM.span("stab_pages", fmt_int(len(stability))),
                    NUM.span("stab_still", fmt_int(still)),
                    NUM.span("stab_vote_changes", fmt_int(vote_sum)),
                    NUM.span("stab_capture_ok", fmt_int(cap_ok)),
                    NUM.span("stab_capture_right", fmt_int(cap_right)),
                )
            )
        )
        rules = vote_rules(C)
        if rules:
            parts.append("<p>%s</p>" % rules)
        stuck = [
            row
            for row in stability
            if not row.get("vote_right")
            and row.get("vote_status") == "stable"
            and not int(row.get("frame_changes") or 0)
            and int(row.get("frame_distinct") or 0) == 1
        ]
        if stuck:
            parts.append(
                '<p class="note"><strong>%s 是稳定的误读，投票改不了。</strong>每一帧都把这题读成同一个错题（逐帧读对 %s 帧），票都投给了错的读数，'
                "投票只是把它稳定地显示出来。投票能压住画面抖动带来的变化，读错的字要靠识别本身读对。</p>"
                % (
                    esc("、".join(str(row.get("id") or "") for row in stuck)),
                    "、".join(NUM.span("stab_%s_frame_right" % row.get("id"), fmt_int(row.get("frame_right"))) for row in stuck),
                )
            )

    levels = get(C.get("jitter"), "levels")
    rows = []
    for key, name in LEVEL_CN.items():
        summary = get(levels, key, "summary")
        if not isinstance(summary, dict):
            continue
        span = lambda field, key=key, summary=summary: NUM.span(  # noqa: E731
            "jit_%s_%s" % (key, field), fmt_int(summary.get(JITTER_KEYS.get(field, field)))
        )
        rows.append(
            (
                "%s（%s）" % (name, key),
                "%s × %s" % (span("pages"), span("frames")),
                NUM.span("jit_%s_raw_changes" % key, "%.2f" % summary["raw_changes_per_page"]) if summary.get("raw_changes_per_page") is not None else "–",
                NUM.span("jit_%s_steady_changes" % key, "%.2f" % summary["steady_changes_per_page"]) if summary.get("steady_changes_per_page") is not None else "–",
                "%s → %s" % (span("raw_wrong"), span("steady_wrong")),
                span("capture_ok"),
                span("capture_right"),
            )
        )
    if rows:
        parts.append(
            "<h3>对照：上一版识别模型在合成页上的抖动模拟</h3>"
            + table(
                ["抖动", "页数 × 每页帧数", "答案变化（每页平均）：逐帧", "投票后", "显示过错误答案的页：逐帧 → 投票后", "定格成立", "其中正确"],
                rows,
                "上一版识别模型 backend_paddle 在 bench2 的合成页上，按轻微、中等、剧烈三档抖动（位移、转动、运动模糊、噪声、光照变化、JPEG 压缩）每页读一串帧，"
                "每页在随机时刻按一次定格。它说明投票在合成页上同样压住了逐帧的变化；真实手写页上的结果见上表。",
            )
        )
    return lead, "".join(parts)


def sec_summary(C):
    b2, p2 = C["live"].get("bench2_pad"), C["live"].get("probe2_pad")
    if not live_ready(b2):
        return missing("未运行：缺少 local/equations/results/live_bench2_pad.json（保留集 bench2 的端到端评测）。")
    acc, lat = b2["accuracy"], b2["latency_ms"]
    total = lat.get("total") or {}
    cards = [
        (
            "保留集 bench2 · 整页解对",
            '%s <span class="k-frac">/ %s</span>' % (NUM.span("b2_solved", acc["solved"]), NUM.span("b2_pages", acc["pages"])),
            NUM.span("b2_acc", pctf(acc.get("accuracy"))),
        ),
        (
            "行完全读对（bench2）",
            '%s <span class="k-frac">/ %s</span>' % (NUM.span("b2_line_exact", acc.get("line_exact")), NUM.span("b2_lines", acc.get("lines"))),
            NUM.span("b2_line_acc", pctf(acc.get("line_accuracy"))),
        ),
        (
            "每页耗时（bench2）",
            '%s <span class="k-unit">ms</span>' % NUM.span("b2_med_ms", fmt_ms(total.get("median"))),
            "p95 %s ms" % NUM.span("b2_p95_ms", fmt_ms(total.get("p95"))),
        ),
        ("有效帧率（bench2）", '%s <span class="k-unit">页 / 秒</span>' % NUM.span("b2_fps", "%.1f" % b2.get("fps", 0)), "读图 + 识别 + 求解的评测循环"),
    ]
    parts = [
        '<p class="note"><strong>这一节是合成页上的基准，用的是上一版识别模型。</strong>'
        "页面由 MNIST 和 EMNIST 的字形拼接而成，识别模型是换成公式模型之前的 backend_paddle（<code>%s</code>）；"
        "它说明合成页上的测试做到过什么，不代表真实手写上的表现。真实手写页的结果见第 1 节。</p>"
        % esc(b2.get("backend_text") or b2.get("backend") or "上一版识别模型"),
        '<div class="kpis">%s</div>' % "".join(kpi(*card) for card in cards),
    ]
    if live_ready(p2):
        pacc, ptotal = p2["accuracy"], p2["latency_ms"].get("total") or {}
        strip = [
            ("整页解对", "%s · %s" % (NUM.span("p2_solved_pages", frac(pacc["solved"], pacc["pages"])), NUM.span("p2_acc", pctf(pacc.get("accuracy"))))),
            ("行完全读对", NUM.span("p2_line_exact", frac(pacc.get("line_exact"), pacc.get("lines")))),
            ("每页耗时", "中位 %s ms · p95 %s ms" % (NUM.span("p2_med_ms", fmt_ms(ptotal.get("median"))), NUM.span("p2_p95_ms", fmt_ms(ptotal.get("p95"))))),
            ("有效帧率", '%s 页 / 秒' % NUM.span("p2_fps", "%.1f" % p2.get("fps", 0))),
        ]
        parts.append(
            '<div class="strip"><span class="strip-title">probe2 <span class="mute">（%s 页，对照）</span></span>%s</div>'
            % (NUM.span("p2_pages", fmt_int(pacc["pages"])), "".join('<span class="strip-item"><span class="s-lab">%s</span> %s</span>' % item for item in strip))
        )
    else:
        parts.append(missing("未运行：缺少 local/equations/results/live_probe2_pad.json，没有 probe2 的对照数字。"))
    photo = collections.Counter(bool(page.get("photo")) for page in b2["pages"])
    chips = [
        ("整页照片", "%d × %d" % tuple(b2.get("image_size") or [0, 0])),
        ("① 找行", "定位手写行、校正倾斜<br>中位 %s ms" % fmt_ms(get(lat, "locate", "median"))),
        ("② 识别", "%s 模型，%s 线程<br>中位 %s ms" % (esc(b2.get("backend") or "OCR"), esc(b2.get("threads") if b2.get("threads") is not None else "–"), fmt_ms(get(lat, "ocr", "median")))),
        ("内含约束解码", "在字符概率上只搜合法算式<br>中位 %s ms" % fmt_ms(get(lat, "decode", "median"))),
        ("③ 求解", "分数精确运算<br>中位 %s ms" % fmt_ms(get(lat, "solve", "median"))),
        ("答案 / 批改结论", "每页合计中位 %s ms" % fmt_ms(total.get("median"))),
    ]
    parts.append(
        '<h3>处理流程与各阶段耗时（bench2 中位数）</h3><ol class="flow">%s</ol>'
        % "".join('<li><span class="f-name">%s</span><span class="f-note">%s</span></li>' % (esc(a), b) for a, b in chips)
    )
    parts.append(
        '<p class="note">读法：整页解对 = 识别并求解后的整页结果与标准答案一致（方程的解、函数值，或算式“成立”的判断）；'
        "行完全读对 = 识别出的整行文字与真值逐字一致；每页耗时 = 从读入一帧到给出结果的中位数与 p95；"
        "有效帧率 = 评测循环每秒处理的页数。测试页是 %d × %d 的合成页面：bench2 的 %s 页里 %s 页模拟拍照（旋转、阴影、模糊、JPEG 压缩），"
        "%s 页只带轻微倾斜。数据文件 <code>live_bench2_pad.json</code>，生成于 %s，模型线程数 %s，运行时系统平均负载 %s。</p>"
        % (
            *tuple(b2.get("image_size") or [0, 0]),
            NUM.span("b2_pages_note", fmt_int(acc["pages"])),
            NUM.span("b2_photo", fmt_int(photo.get(True, 0))),
            NUM.span("b2_plain", fmt_int(photo.get(False, 0))),
            esc(b2.get("generated") or "–"),
            esc(b2.get("threads") if b2.get("threads") is not None else "–"),
            esc(" / ".join("%.2f" % v for v in b2.get("load_average") or [])) or "–",
        )
    )
    tests = C["unit_tests"]
    parts.append(
        '<p class="note">自动化测试：%s。</p>'
        % (NUM.span("unit_tests", "%d 项通过" % tests) if tests is not None else tag("未运行", "na") + " 生成页面时没有传入 <code>--unit-tests</code>")
    )
    return "".join(parts)


def sec_capability(C):
    b2, p2 = C["live"].get("bench2_pad"), C["live"].get("probe2_pad")
    if not live_ready(b2):
        return missing("未运行：缺少 local/equations/results/live_bench2_pad.json，没有按题型的统计。")
    acc = b2["accuracy"]
    overall = acc.get("accuracy")
    p2tpl = get(p2, "accuracy", "by_template") or {}
    kind_of, example = {}, {}
    for page in b2["pages"]:
        kind_of.setdefault(page["template"], page.get("kind"))
        if page.get("ok"):
            example.setdefault(page["template"], page)
    rows_html = []
    for name, cell in sorted((acc.get("by_template") or {}).items(), key=lambda kv: (kv[1]["accuracy"], kv[1]["solved"], kv[0])):
        page = example.get(name) or next((p for p in b2["pages"] if p["template"] == name), None)
        pcell = p2tpl.get(name) or {}
        sample_html = "–"
        if page:
            sample_html = '%s<span class="ex"><span class="ex-body"><span class="eqs">%s</span><span class="ex-a">答案 %s</span></span></span>' % (
                img(C["thumb"]("bench2", page), "手写样例：" + "，".join(page["truth"]), "thumb ex-img", 150),
                "<br>".join(esc(t) for t in page["truth"]),
                esc(answer_text(page)),
            )
        rows_html.append(
            (
                '<code class="tpl-name">%s</code><span class="desc">%s</span>%s'
                % (esc(name), esc(TPL_CN.get(name, "")), tag(KIND_SHORT.get(kind_of.get(name), "–"), "kind")),
                sample_html,
                "%s<span class=\"bl\">%s</span>" % (mini_bar(cell["accuracy"], overall, BLUE, False), NUM.span("b2_tpl_" + name, frac_pct(cell["solved"], cell["pages"]))),
                "%s<span class=\"bl\">%s</span>" % (mini_bar(pcell.get("accuracy"), None, ORANGE, True), NUM.span("p2_tpl_" + name, frac_pct(pcell.get("solved"), pcell.get("pages"))) if pcell else tag("未运行", "na")),
            )
        )
    caption = (
        "按 bench2（保留集）的解对率从低到高排列，最弱的在最上面；蓝色条里的虚线是 bench2 的整体解对率 %s，橙色斜线条是 probe2。"
        "样例取 bench2 中该题型第一页解对的页面，下面是它的标准答案。"
        % NUM.span("b2_acc_again", pctf(overall))
    )
    return table(["题型（模板名）", "真实样例（bench2）", "bench2 解对率", "probe2 解对率"], rows_html, caption, "tpl")


def sec_bykind(C):
    b2, p2 = C["live"].get("bench2_pad"), C["live"].get("probe2_pad")
    if not (live_ready(b2) and live_ready(p2)):
        return missing("未运行：需要 live_bench2_pad.json 与 live_probe2_pad.json 两个结果文件。")
    groups, rows = [], []
    pairs = [(kind, KIND_CN[kind]) for kind in KINDS] + [(None, "全部")]
    for kind, name in pairs:
        cells = [
            (get(p2, "accuracy", "by_kind", kind) if kind else p2["accuracy"]) or {},
            (get(b2, "accuracy", "by_kind", kind) if kind else b2["accuracy"]) or {},
        ]
        values = [share(c.get("solved"), c.get("pages")) if c.get("pages") else None for c in cells]
        counts = [frac(c.get("solved"), c.get("pages")) if c.get("pages") else "–" for c in cells]
        groups.append((name, None, values, counts, []))
        key = kind or "all"
        rows.append(
            (
                name,
                NUM.span("p2_kind_" + key, frac_pct(cells[0].get("solved"), cells[0].get("pages"))),
                NUM.span("b2_kind_" + key, frac_pct(cells[1].get("solved"), cells[1].get("pages"))),
                NUM.span("p2_kind_%s_pages" % key, fmt_int(cells[0].get("pages"))),
                NUM.span("b2_kind_%s_pages" % key, fmt_int(cells[1].get("pages"))),
            )
        )
    out = [
        figure(
            "整页解对率按类别。柱子上方是解对页数与比例；蓝色实心是 probe2，橙色斜线是保留集 bench2。",
            chart(
                "bykind",
                "按类别的整页解对率",
                "；".join("%s：probe2 %s，bench2 %s" % (name, counts[0], counts[1]) for name, _, _, counts, _ in groups),
                draw_vgroups,
                groups=groups,
                series=[("probe2（%s 页）" % fmt_int(p2["accuracy"]["pages"]), BLUE, False), ("bench2（%s 页，保留集）" % fmt_int(b2["accuracy"]["pages"]), ORANGE, True)],
            ),
        ),
        table(["类别", "probe2 解对", "bench2 解对", "probe2 页数", "bench2 页数"], rows, "解对页数 / 总页数 · 比例。"),
    ]
    return "".join(out)


def sec_method(C):
    probe, bench = C["decode"].get("probe"), C["decode"].get("bench")
    parts = []
    series, rows, shift = [], [], []
    for set_name, fill, hatched in (("probe", BLUE, False), ("bench", ORANGE, True)):
        doc = {"probe": probe, "bench": bench}[set_name]
        points = []
        for index, (suffix, _) in enumerate(DECODE_STAGES):
            stage = decode_stage(doc, "PaddleOCR en" + (" bench" if set_name == "bench" else ""), suffix) if doc else None
            if not stage or not stage.get("pages"):
                points = []
                break
            points.append((index, 100.0 * stage["solved"] / stage["pages"], frac(stage["solved"], stage["pages"]), stage))
        if points:
            label = "%s（%s 页）" % (set_name, fmt_int(points[0][3]["pages"]))
            series.append((label, fill, hatched, points))
            rows.append(
                (
                    esc(label),
                    *[
                        "%s<small>%s</small>"
                        % (NUM.span("stage_%s_%d" % (set_name, i), str(p[3]["solved"])), NUM.span("stage_%s_%d_lines" % (set_name, i), frac(p[3].get("exact"), p[3].get("crops"))))
                        for i, p in enumerate(points)
                    ],
                )
            )
            if set_name == "bench":
                names = []
                for p in points:
                    for name in (p[3].get("wrong_causes") or {}):
                        if name not in names:
                            names.append(name)
                shift = [
                    (
                        esc(name),
                        *[
                            NUM.span("shift_%d_%s" % (i, name), str((p[3].get("wrong_causes") or {}).get(name, 0)))
                            for i, p in enumerate(points)
                        ],
                    )
                    for name in names
                ]
    if series:
        values = [p[1] for s in series for p in s[3]]
        low, high = int(min(values)) // 10 * 10, min(100, int(max(values)) // 10 * 10 + 10)
        xlabels, xlabels_narrow = (
            [["模型原始输出"], ["+ 文字纠错"], ["+ 文法约束解码"], ["+ 整页一致性"]],
            [["模型", "原始输出"], ["+ 文字纠错"], ["+ 约束解码"], ["+ 整页", "一致性"]],
        )

        def draw(width, xlabels=xlabels):
            return draw_lines(
                width,
                [(s[0], s[1], s[2], [(p[0], p[1], p[2]) for p in s[3]]) for s in series],
                [0, 1, 2, 3],
                xlabels,
                low,
                high,
                list(range(low, high + 1, 10)),
                show_legend=False,
                end_labels=True,
            )

        def draw_narrow(width):
            return draw(width, xlabels_narrow)

        title = "解码各阶段的解对页数"
        desc = "；".join("%s：%s" % (s[0], " → ".join(p[2] for p in s[3])) for s in series)
        crops = "、".join("%s %s 张行图" % (s[0].split("（")[0], fmt_int(s[3][0][3].get("crops"))) for s in series)
        parts.append(
            "<h3>解码各阶段：每一步多解对多少页</h3>"
            + figure(
                "第一版样本（%s），输入是裁好的单行图、不经找行；每点标出解对页数，右侧是样本集的名字。"
                "这一版样本的括号是折线，所以绝对值低于最终结果，只用来看各阶段的相对提升。" % "、".join(s[0] for s in series),
                chart("stages", title, desc, draw, buckets=("l", "xl")) + chart("stages", title, desc, draw_narrow, buckets=("s", "m")),
            )
        )
        parts.append(
            table(
                ["样本集"] + [name for _, name in DECODE_STAGES],
                rows,
                "解对页数，下面一行是整行读对的行图数（%s）。" % crops,
            )
        )
    else:
        parts.append(missing("未运行：缺少 local/equations/results/decoding_summary.json 与 decoding_bench_summary.json，没有解码阶段的对比。"))
    pad_groups, pad_rows = [], []
    for set_name, label in (("probe2", "probe2"), ("bench2", "bench2（保留集）")):
        plain, pad = C["live"].get(set_name), C["live"].get(set_name + "_pad")
        if live_ready(plain) and live_ready(pad):
            a, b = plain["accuracy"], pad["accuracy"]
            pad_groups.append((label, None, [share(a["solved"], a["pages"]), share(b["solved"], b["pages"])], [frac(a["solved"], a["pages"]), frac(b["solved"], b["pages"])], []))
            pad_rows.append(
                (
                    label,
                    NUM.span("nopad_" + set_name, frac_pct(a["solved"], a["pages"])),
                    NUM.span("pad_" + set_name, frac_pct(b["solved"], b["pages"])),
                    "%+d 页" % (b["solved"] - a["solved"]),
                    NUM.span("nopad_%s_lines" % set_name, frac(a.get("line_exact"), a.get("lines"))) + " → " + NUM.span("pad_%s_lines" % set_name, frac(b.get("line_exact"), b.get("lines"))),
                )
            )
    parts.append("<h3>识别前给行图留白：保留集上的提升</h3>")
    if pad_groups:
        margin = get(C["live"].get("probe2_pad"), "margin")
        parts.append(
            figure(
                "同一批页面、同一条链路，只改一处：定位器裁出的行图在识别前补留白（%s 个字高）。柱子上方是解对页数。"
                % (esc(margin) if margin is not None else "若干"),
                chart(
                    "pad",
                    "留白裁剪前后的解对率",
                    "；".join("%s：不留白 %s，留白 %s" % (name, c[0], c[1]) for name, _, _, c, _ in pad_groups),
                    draw_vgroups,
                    groups=pad_groups,
                    series=[("行图原样", BLUE, False), ("识别前补留白", ORANGE, True)],
                ),
            )
        )
        parts.append(table(["样本集", "行图原样", "识别前补留白", "多解对", "行完全读对"], pad_rows, "解对页数 / 总页数 · 比例。"))
    else:
        parts.append(missing("未运行：需要 live_probe2.json 与 live_probe2_pad.json（或 bench2 的对应文件），没有留白裁剪的对照。"))
    if shift:
        parts.append(
            "<h3>错因怎样随阶段变化（第一版 bench，%s 页，解错的页数）</h3>" % NUM.span("gen1_bench_pages", fmt_int(get(bench, "pages")))
            + table(
                ["错误原因"] + [name for _, name in DECODE_STAGES],
                shift,
                "文法约束解码主要消掉的是括号读错；剩下的错误以数字读错为主，是识别模型本身的问题。",
                "shift",
            )
        )
    return "".join(parts)


def sec_models(C):
    doc, trocr = C["decode"].get("probe"), C["bakeoff"].get("trocr")
    if not doc and not trocr:
        return missing("未运行：缺少 local/equations/results/decoding_summary.json 与 local/equations/bakeoff/trocr/summary.json，没有模型选型的数据。")
    crops = get(doc, "crops") or get(trocr, "n")
    pages = get(doc, "pages")
    tr_exact = get(trocr, "exact") or {}
    tr_best = get(trocr, "best_variant")
    # key, name (wide), name (narrow), source, stage prefix, raw stage, best stage, latency, best post-processing, note
    specs = [
        ("p2t", "Pix2Text mfr-1.5", "Pix2Text", "开源", "Pix2Text · ", "LaTeX→ASCII", "+ text repair", lat_p2t(C["bakeoff"].get("p2t")), "LaTeX→ASCII + 文字纠错", "输出 LaTeX，转成 ASCII 后再纠错"),
        ("paddle", "PaddleOCR en_PP-OCRv5 mobile", "Paddle", "开源", "PaddleOCR en · ", "raw top-1", "+ page consistency", lat_paddle(C["bakeoff"].get("paddle")), "文字纠错 + 约束解码 + 整页一致性", "后处理之后解对最多，速度够快：选用"),
        ("vision", "Apple Vision", "Vision", "macOS 内置", "Apple Vision pad（rev3/nolc/pad） · ", "raw top-1 (pass 1)", "two passes + n-best choice", lat_vision(C["bakeoff"].get("p2t")), "两遍识别 + 候选选择", "只在 Apple 设备上有，作对比"),
        ("easyocr", "EasyOCR", "EasyOCR", "开源", "EasyOCR area64_allow · ", "raw top-1", "+ page consistency", lat_easyocr(C["bakeoff"].get("easyocr")), "文字纠错 + 约束解码 + 整页一致性", "原始读对太少，不可用"),
        ("trocr", "TrOCR handwritten", "TrOCR", "开源", None, None, None, lat_trocr(trocr), "–", "把算式读成英文单词"),
    ]
    models = []
    for key, name, tiny, source, prefix, raw_suffix, best_suffix, latency, post, note in specs:
        if key == "trocr":
            raw = tr_exact.get(tr_best) if tr_best in tr_exact else (max(tr_exact.values()) if tr_exact else None)
            raw_total, best = get(trocr, "n"), None
        else:
            model = prefix[:-3] if prefix.endswith(" · ") else prefix
            stage = decode_stage(doc, model, raw_suffix) if prefix and doc else None
            final = decode_stage(doc, model, best_suffix) if prefix and doc else None
            raw, raw_total, best = (stage or {}).get("exact"), (stage or {}).get("crops"), final
        models.append(
            {
                "key": key,
                "name": name,
                "tiny": tiny,
                "source": source,
                "raw": raw,
                "raw_total": raw_total or crops,
                "best": best,
                "latency": latency,
                "note": note,
                "post": post,
            }
        )
    models.sort(key=lambda m: -(m["raw"] if m["raw"] is not None else -1))
    bars = []
    for m in models:
        text = "未测"
        if m["raw"] is not None:
            NUM.reg("model_%s_raw" % m["key"], frac(m["raw"], m["raw_total"]))
            text = "%s · %s" % (frac(m["raw"], m["raw_total"]), pct(share(m["raw"], m["raw_total"])))
        bars.append((m["name"], share(m["raw"], m["raw_total"]) or 0.0, text, BLUE, False, m["name"].replace("en_PP-OCRv5", "en v5")))
    groups, rows = [], []
    for m in models:
        best_count = frac(get(m["best"], "solved"), get(m["best"], "pages")) if m["best"] else "–"
        best_pct = share(get(m["best"], "solved"), get(m["best"], "pages")) if m["best"] else None
        counts = [frac(m["raw"], m["raw_total"]) if m["raw"] is not None else "–", best_count]
        extra = [(ms_line(m["latency"]), "%.0f ms" % m["latency"])] if m["latency"] is not None else []
        groups.append((m["name"], m["tiny"], [share(m["raw"], m["raw_total"]), best_pct], counts, extra))
        examples = get(trocr, "failure_analysis", "examples_truth_vs_read_greedy_asis") or []
        if m["key"] == "trocr" and examples:
            m["note"] += "，例如 " + "；".join("%s 读成“%s”" % (esc(e.get("truth")), esc(e.get("trocr"))) for e in examples[:2])
        rows.append(
            (
                "<strong>%s</strong><small>%s</small>" % (esc(m["name"]), esc(m["source"])),
                tag("未测", "na") if m["raw"] is None else "%s（%s）" % (NUM.span("model_%s_raw" % m["key"], frac(m["raw"], m["raw_total"])), pct(share(m["raw"], m["raw_total"]))),
                tag("未测", "na") if m["latency"] is None else NUM.span("model_%s_ms" % m["key"], ms_line(m["latency"])),
                esc(m["post"]),
                tag("未测", "na") if m["best"] is None else "%s（%s）" % (NUM.span("model_%s_best" % m["key"], best_count), NUM.span("model_%s_best_pct" % m["key"], pct(best_pct))),
                esc(m["note"]),
            )
        )
    top = models[0] if models else None
    parts = [
        "<h3>同一批 %s 张单行手写图：模型原始输出整行读对的比例</h3>" % NUM.span("bakeoff_crops", fmt_int(crops)),
        figure(
            "第一版 probe 集的干净行图，不做任何后处理。最准的是 %s，但每行 %s（见下表）。"
            % (esc(top["name"]) if top else "–", ms_line(top["latency"]) if top else "未测"),
            chart("raw", "各模型原始输出的整行读对率", "；".join("%s %s" % (b[0], b[2]) for b in bars), draw_hbars, rows=bars),
        ),
        "<h3>原始输出对比各自最好的后处理</h3>",
        figure(
            "蓝柱是整行读对的比例（%s 张行图），橙柱是加上各自最好的后处理之后整页解对的比例（%s 页）。模型名下面是评测时测到的每行耗时。"
            % (NUM.span("bakeoff_crops_again", fmt_int(crops)), NUM.span("bakeoff_pages", fmt_int(pages))),
            chart(
                "best",
                "各模型原始输出与最好后处理的对比",
                "；".join("%s：原始 %s，最好后处理 %s" % (g[0], g[3][0], g[3][1]) for g in groups),
                draw_vgroups,
                groups=groups,
                series=[("原始输出：整行读对", BLUE, False), ("最好后处理：整页解对", ORANGE, True)],
            ),
        ),
        table(["模型", "整行读对（行图）", "每行耗时", "最好的后处理", "解对（整页）", "说明"], rows, "每行耗时取各自评测记录里的中位数；评测时机器负载不同，只宜看量级。"),
    ]
    vote = next((a for a in (get(doc, "agreement") or []) if len(a.get("models") or []) == 3), None)
    single = decode_stage(doc, "PaddleOCR en", "+ page consistency") if doc else None
    if vote and single:
        parts.append(
            '<p class="note">三个模型（%s）一起表决：%s；PaddleOCR en 单独用是 %s，没有更好，所以实时程序只用一个模型。三个模型里任一个读对的上限是 %s。</p>'
            % (
                "、".join(esc(m) for m in vote.get("models") or []),
                NUM.span("vote3", frac_pct(get(vote, "majority_vote", "solved"), get(vote, "majority_vote", "pages"))),
                NUM.span("single_paddle", frac_pct(single.get("solved"), single.get("pages"))),
                NUM.span("vote3_any", frac_pct(get(vote, "oracle: any model", "solved"), get(vote, "oracle: any model", "pages"))),
            )
        )
    return "".join(parts)


def sec_latency(C):
    b2 = C["live"].get("bench2_pad")
    if not live_ready(b2):
        return missing("未运行：缺少 local/equations/results/live_bench2_pad.json，没有分阶段耗时。")
    lat = b2["latency_ms"]
    colours = {"locate": BLUE, "ocr": ORANGE, "solve": GREEN}
    means = [(STAGE_CN[s], get(lat, s, "mean") or 0.0, "%s ms" % fmt_ms(get(lat, s, "mean")), colours[s], False) for s in ("locate", "ocr", "solve")]
    parts = [
        figure(
            "bench2 每页平均 %s ms 的构成（各阶段平均耗时可以相加；约束解码的 %s ms 计在识别里，不单独成段）。"
            % (NUM.span("b2_mean_ms", fmt_ms(get(lat, "total", "mean"))), NUM.span("b2_decode_mean", fmt_ms(get(lat, "decode", "mean")))),
            chart("mix", "每页平均耗时的构成", "；".join("%s %s" % (s[0], s[2]) for s in means), draw_stacked, segments=means),
        )
    ]
    vmax = 20 * max(1, int(max(get(lat, s, "p95") or 0 for s in STAGES) // 20) + 1)
    groups, rows = [], []
    for s in STAGES:
        cell = lat.get(s) or {}
        med, p95 = cell.get("median"), cell.get("p95")
        groups.append((STAGE_CN[s], None, [med, p95], ["", ""], []))
        rows.append(
            (
                "<strong>%s</strong><small>%s</small>" % (STAGE_CN[s], s),
                NUM.span("b2_ms_%s_med" % s, fmt_ms(med)),
                NUM.span("b2_ms_%s_p95" % s, fmt_ms(p95)),
                fmt_ms(cell.get("mean")),
                "含在“识别”里" if s == "decode" else "",
            )
        )
    parts.append(
        figure(
            "bench2 每页各阶段耗时：蓝柱是中位数，橙柱是 p95（95% 的页面不超过这个时间）。",
            chart(
                "latency",
                "各阶段耗时的中位数与 p95",
                "；".join("%s：中位 %s，p95 %s" % (g[0], g[3][0], g[3][1]) for g in groups),
                draw_vgroups,
                groups=groups,
                series=[("中位数", BLUE, False), ("p95（95% 的页面不超过）", ORANGE, True)],
                vmax=vmax,
                tick=lambda v: "%d ms" % v,
                value=lambda v: "%.1f ms" % v,
            ),
        )
    )
    parts.append(table(["阶段", "中位数 (ms)", "p95 (ms)", "平均 (ms)", "备注"], rows, "bench2，每页 %s 次读数的统计。" % NUM.span("b2_ms_n", fmt_int(get(lat, "total", "n")))))
    by_lines = b2.get("latency_by_lines") or {}
    line_rows = []
    for count in sorted(by_lines, key=lambda k: int(k)):
        cell = by_lines[count] or {}
        line_rows.append(
            (
                "%s 行页" % NUM.span("b2_lines_%s_pages" % count, fmt_int(cell.get("pages"))),
                NUM.span("b2_lines_%s_med" % count, fmt_ms(get(cell, "total", "median"))),
                NUM.span("b2_lines_%s_p95" % count, fmt_ms(get(cell, "total", "p95"))),
                NUM.span("b2_lines_%s_ocr" % count, fmt_ms(get(cell, "ocr", "median"))),
            )
        )
    if line_rows:
        parts.append(
            "<h3>单行页与双行页</h3>"
            + table(["页面", "每页中位 (ms)", "每页 p95 (ms)", "识别中位 (ms)"], line_rows, "双行页（函数题）要识别两行，耗时约翻倍。")
        )
    oracle, gap = b2.get("oracle"), b2.get("gap") or {}
    if oracle:
        parts.append(
            '<h3>找行的代价</h3><p class="note">同一进程里直接读清单自带的干净行图（不经找行）能解对 %s；整页定位后是 %s。'
            "找行让 %s 页由对变错，也让 %s 页由错变对，两者都错的有 %s 页。找行本身中位 %s ms。</p>"
            % (
                NUM.span("b2_oracle", frac_pct(oracle.get("solved"), oracle.get("pages"))),
                NUM.span("b2_solved_again", frac_pct(b2["accuracy"]["solved"], b2["accuracy"]["pages"])),
                NUM.span("b2_gap_locator", fmt_int(gap.get("locator_cost"))),
                NUM.span("b2_gap_live_right", fmt_int(gap.get("live_right_oracle_wrong"))),
                NUM.span("b2_gap_both", fmt_int(gap.get("both_wrong"))),
                fmt_ms(get(lat, "locate", "median")),
            )
        )
    parts.append(
        '<p class="note">首次读数（加载模型并预热）%s ms，不包含在上面的每页耗时里；读入一张图的中位数是 %s ms。'
        "评测时系统平均负载 %s（1 / 5 / 15 分钟），耗时数字对应这个负载。</p>"
        % (
            NUM.span("b2_load_ms", fmt_int(b2.get("load_ms"))),
            NUM.span("b2_read_ms", fmt_ms(get(b2, "read_ms", "median"))),
            esc(" / ".join("%.2f" % v for v in b2.get("load_average") or [])) or "–",
        )
    )
    return "".join(parts)


def sec_errors(C):
    b2, p2 = C["live"].get("bench2_pad"), C["live"].get("probe2_pad")
    if not live_ready(b2):
        return missing("未运行：缺少 local/equations/results/live_bench2_pad.json，没有错误分析。")
    groups, same = C["causes"].get("bench2_pad", ({}, None))
    wrong = [page for page in b2["pages"] if not page["ok"]]
    file_b2, file_p2 = b2.get("wrong_causes") or {}, (p2 or {}).get("wrong_causes") or {}
    names = list(file_b2)
    for name in file_p2:
        if name not in names:
            names.append(name)
    for name in groups:
        if name not in names:
            names.append(name)
    rows_chart = []
    for index, name in enumerate(names):
        a, b = file_b2.get(name, len(groups.get(name, []))), file_p2.get(name, 0)
        NUM.reg("b2_cause_%d" % index, fmt_int(a))
        NUM.reg("p2_cause_%d" % index, fmt_int(b))
        text_a = "%s 页 · %s" % (fmt_int(a), pct(share(a, len(wrong))))
        text_b = "%s 页" % fmt_int(b)
        rows_chart.append((name, [(a, text_a, BLUE, False), (b, text_b, ORANGE, True)]))
    vmax = 20 * (max([b[0] for r in rows_chart for b in r[1]] + [1]) // 20 + 1)
    counts = collections.Counter(outcome(page) for page in wrong)
    p2wrong = [page for page in (p2 or {}).get("pages", []) if not page["ok"]] if live_ready(p2) else []
    p2counts = collections.Counter(outcome(page) for page in p2wrong)
    outcome_rows = [
        (
            esc(text),
            NUM.span("b2_outcome_%s" % key, fmt_int(counts.get(key, 0))),
            NUM.span("b2_outcome_%s_pct" % key, pct(share(counts.get(key, 0), len(wrong)))),
            NUM.span("p2_outcome_%s" % key, fmt_int(p2counts.get(key, 0))) if live_ready(p2) else tag("未运行", "na"),
        )
        for key, text in OUTCOME_CN.items()
    ]
    outcome_rows.append(
        (
            "<strong>合计（解错的页）</strong>",
            NUM.span("b2_wrong", fmt_int(len(wrong))),
            "占 %s 页的 %s" % (NUM.span("b2_wrong_pages", fmt_int(b2["accuracy"]["pages"])), NUM.span("b2_wrong_pct", pct(share(len(wrong), b2["accuracy"]["pages"])))),
            NUM.span("p2_wrong", fmt_int(len(p2wrong))) if live_ready(p2) else tag("未运行", "na"),
        )
    )
    verdict = (
        "下面例子的逐页归因与结果文件里的汇总%s。" % ("<b>一致</b>" if same else "<b>不一致</b>")
        if same is not None
        else "逐页归因用的是内置的简化字符规范化，没有与结果文件核对。"
    )
    parts = [
        figure(
            "bench2 解错的 %s 页按原因分（蓝色实心），橙色斜线是 probe2 的解错页数（共 %s 页）。"
            % (NUM.span("b2_wrong_again", fmt_int(len(wrong))), NUM.span("p2_wrong_again", fmt_int(len(p2wrong))) if live_ready(p2) else "–"),
            chart(
                "causes",
                "解错页按原因分",
                "；".join("%s：bench2 %d，probe2 %d" % (r[0], r[1][0][0], r[1][1][0]) for r in rows_chart),
                draw_hbars2,
                rows=rows_chart,
                vmax=vmax,
            ),
        ),
        table(["解错后的去向", "bench2 页数", "占解错页", "probe2 页数"], outcome_rows, "测试集里的算式都是写对的，所以每个“等式不成立”都是误报。", "compact"),
    ]
    parts.append("<h3>解错的例子（最多 %d 页，轮流取自各原因、各题型）</h3>" % MAX_GALLERY)
    parts.append('<p class="note">%s点图片可以在样本浏览器里打开这一页。</p>' % verdict)
    chosen = pick_gallery(groups) if groups else wrong[:MAX_GALLERY]
    if chosen:
        parts.append('<div class="gallery">%s</div>' % "".join(gallery_item(C, "bench2", page, groups) for page in chosen))
    else:
        parts.append('<p class="note">bench2 没有解错的页。</p>')
    return "".join(parts)


def gallery_item(C, set_name, page, groups):
    why = next((name for name, pages in groups.items() if any(p is page for p in pages)), "")
    return (
        '<figure class="fail" data-cause="%s"><a class="fail-img" href="#samples" data-open="%s:%s" title="在样本浏览器里查看">%s</a>'
        '<figcaption><dl>'
        '<dt>实际写的</dt><dd class="eqs">%s</dd>'
        '<dt>识别成</dt><dd class="eqs">%s</dd>'
        '<dt>得到</dt><dd class="eqs %s">%s</dd>'
        '<dt>应为</dt><dd class="eqs">%s</dd>'
        "</dl>"
        '<p class="why">%s <span class="sid">%s · %s · %s</span></p></figcaption></figure>'
        % (
            esc(why),
            set_name,
            esc(page["id"]),
            img(C["thumb"](set_name, page), "手写：" + "，".join(page["truth"])),
            "<br>".join(esc(t) for t in page["truth"]),
            read_html(page, C["normalize"]),
            "bad" if not page["ok"] else "",
            esc(got_text(page)),
            esc(answer_text(page)),
            tag(why, "cause") if why else "",
            esc(set_name),
            esc(page["id"]),
            esc(KIND_SHORT.get(page.get("kind"), "")),
        )
    )


def query_ok(record):
    solution = record.get("solution") or {}
    return bool(solution) and not record.get("issue") and solution.get("value") is not None and str(solution["value"]) == str(record.get("answer"))


def sec_query(C):
    records = C["query"]
    if not isinstance(records, list) or not records:
        return missing("未运行：缺少 local/qa/demo_query_forms.json（查询行写法的临时样本），或文件为空。")
    groups = collections.OrderedDict()
    for record in records:
        truth = record.get("truth") or ["", ""]
        key = (re.sub(r"\d+", "n", truth[1] if len(truth) > 1 else ""), "y=…" if truth[0].startswith("y") else "f(x)=…")
        groups.setdefault(key, []).append(record)
    order = sorted(groups.items(), key=lambda kv: -sum(query_ok(r) for r in kv[1]))
    rows_chart, cards = [], []
    for (query, definition), items in order:
        solved = sum(query_ok(r) for r in items)
        key = ("y" if definition.startswith("y") else "fx") + "__" + {"x=n": "xn", "f(n)=": "fn_eq", "f(n)": "fn"}.get(query, re.sub(r"[^A-Za-z0-9]+", "-", query))
        label = "%s 配 %s" % (query, definition)
        NUM.reg("query_%s_solved" % key, fmt_int(solved))
        NUM.reg("query_%s_n" % key, fmt_int(len(items)))
        rows_chart.append((label, share(solved, len(items)), "%s · %s" % (frac(solved, len(items)), pct(share(solved, len(items)))), BLUE, False))
        good = next((r for r in items if query_ok(r)), None)
        bad = next((r for r in items if not query_ok(r)), None)
        cards.append(
            '<div class="form">%s<div class="form-body"><p class="form-head"><code class="eq">%s</code> 配定义行 <code class="eq">%s</code>：%s / %s 解对</p>%s</div></div>'
            % (
                query_thumb(C, good or items[0]),
                esc(query),
                esc(definition),
                NUM.span("query_%s_solved" % key, fmt_int(solved)),
                NUM.span("query_%s_n" % key, fmt_int(len(items))),
                query_fail(C, bad) if bad else '<p class="note">这一种写法没有解错的页。</p>',
            )
        )
    parts = [
        figure(
            "%s 页临时样本走真实链路的结果，共 %s 种写法。查询行不需要问号。"
            % (NUM.span("query_pages", fmt_int(len(records))), NUM.span("query_forms", fmt_int(len(order)))),
            chart("query", "各查询行写法的解对率", "；".join("%s %s" % (r[0], r[2]) for r in rows_chart), draw_hbars, rows=rows_chart),
        ),
        '<div class="forms">%s</div>' % "".join(cards),
        '<p class="note">推荐写 <code>x=4</code> 这种形式：它避开了整套系统里最弱的字符 <code>f</code>。只写 <code>x=</code> 后面空着不行，没有可代入的数。</p>',
    ]
    return "".join(parts)


def query_thumb(C, record):
    path = C["src"].root / "local" / "qa" / "query_forms" / str(record.get("file") or "")
    thumb = thumb_of(path, [line["box"] for line in record.get("lines") or [] if line.get("box")])
    return img(thumb, "手写：" + "，".join(record.get("truth") or []), "thumb form-img", 240)


def query_fail(C, record):
    solution = record.get("solution") if isinstance(record.get("solution"), dict) else {}
    got = str(solution.get("value")) if solution.get("value") is not None else ("未识别，提示重写" if record.get("issue") else "–")
    return '<p class="form-fail"><span class="s-lab">解错的例子</span> %s <span class="eqs">%s</span> 得到 <span class="eq bad">%s</span>，应为 <span class="eq">%s</span></p>' % (
        query_thumb(C, record),
        "".join('<span class="eq">%s</span>' % tokens_html(t) for t in page_tokens(record, C["normalize"])) or '<span class="eq mute">（没有找到算式）</span>',
        esc(got),
        esc(record.get("answer")),
    )


def parse_spacing(text):
    rows = []
    for line in (text or "").splitlines():
        match = re.match(r"^(\S+)\s+([\d.]+)\s+(\d+)\s*/\s*(\d+)", line.strip())
        if match:
            rows.append((match.group(1), float(match.group(2)), int(match.group(3)), int(match.group(4))))
    return rows


def sec_legacy(C):
    legacy, repro = C["legacy"], C["repro"]
    if not any(legacy.values()):
        return missing("未运行：docs/ 下没有原项目的测试数据（regression.json、multi-benchmark.json、free-benchmark.json、board.json、spacing.txt）。")
    parts = [
        '<p class="note">%s 原项目（PaperMind 2.3）公布在 docs/ 里的数字，识别和计算在 UnitV2 或电脑上完成，与上面的方程识别是两套模型。'
        "%s 本机这次重新运行原项目代码得到的结果；没有重跑的项目标为未复现。</p>" % (tag("原项目公布数据", "pub"), tag("本机复现", "repro"))
    ]
    # ---- single-problem regression and the angle chart
    reg = legacy["regression"]
    tests = []
    for key, name in (("front", "正面"), ("mild", "轻微倾斜"), ("rotation", "大角度")):
        block = get(reg, key) or {}
        cells = block.get("by_abs_angle") or {}
        angles = sorted((str(a) for a in cells), key=int)
        total = sum((cells[a] or {}).get("total", 0) for a in angles)
        exact = sum(((cells[a] or {}).get("v23") or {}).get("exact", 0) for a in angles)
        points = [
            (int(a), 100.0 * ((cells[a] or {}).get("v23") or {}).get("exact", 0) / cells[a]["total"])
            for a in angles
            if (cells[a] or {}).get("total")
        ]
        turned = sorted(a for a in (block.get("angles") or []) if a > 0)
        tests.append(
            {
                "key": key,
                "name": name,
                "angles": "、".join("%d°" % a for a in turned),
                "total": total,
                "exact": exact,
                "points": points,
                "wrong_auto": sum(((cells[a] or {}).get("v23") or {}).get("wrong_auto", 0) for a in angles),
            }
        )
    rows = []
    for t in tests:
        rows.append(
            (
                "<strong>%s</strong>" % t["name"] + ("<small>0° 和左右 %s</small>" % t["angles"] if t["angles"] else "<small>0°</small>"),
                NUM.span("pub_%s_total" % t["key"], fmt_int(t["total"])),
                NUM.span("pub_%s_exact" % t["key"], fmt_int(t["exact"])),
                NUM.span("pub_%s_pct" % t["key"], pct(share(t["exact"], t["total"]))),
                NUM.span("pub_%s_wrong" % t["key"], fmt_int(t["wrong_auto"])),
                repro_cell(repro, t["key"], "exact"),
                repro_cell(repro, t["key"], "wrong_auto"),
            )
        )
    series = [
        (t["name"], fill, hatch, [(p[0], p[1], "%.1f%%" % p[1]) for p in t["points"]])
        for t, fill, hatch in zip(tests, (BLUE, ORANGE, GREEN), (False, True, False))
        if t["points"]
    ]
    if series:
        xs = sorted({p[0] for s in series for p in s[3]})
        lows = [p[1] for s in series for p in s[3]]
        low, high = int(min(lows)) - 1, int(max(lows)) + 2

        def draw_angles(width):
            return draw_lines(width, series, xs, [["%d°" % x] for x in xs], low, high, list(range(low, high + 1)), show_legend=True, every=2 if width < 480 else 1)

        parts.append(
            "<h3>单题回归：纸面倾斜多少还能读对</h3>"
            + figure(
                "原项目公布数据。整行读对的比例随倾斜角度变化，每点上方是比例。",
                chart("angles", "单题整行读对率随倾斜角度的变化", "；".join("%s：%s" % (s[0], "，".join("%d° %s" % (p[0], p[2]) for p in s[3])) for s in series), draw_angles),
            )
        )
    parts.append(
        table(
            ["测试", "图数", "整行读对（2.3）", "比例", "普通输出中读错（2.3）", "本机复现：整行读对", "本机复现：普通输出中读错"],
            rows,
            "%s 逐图配对汇总（regression.json，v2.3）。%s 同一批图在本机重新运行原项目代码；没有重跑的测试标为未复现。普通输出指没有标成“试算”的读数。"
            % (tag("原项目公布数据", "pub"), tag("本机复现", "repro")),
            "legacy",
        )
    )
    # ---- multi-problem pages
    multi = get(legacy, "multi", "metrics") or {}
    if multi:
        bars, rows = [], []
        for key, name in LAYOUT_CN.items():
            cell = multi.get(key)
            if not cell:
                continue
            if key in ("paths", "MNIST"):
                continue
            NUM.reg("pub_multi_%s" % key, frac(cell["all_exact"], cell["pages"]))
            bars.append((name, share(cell["all_exact"], cell["pages"]), "%s · %s" % (frac(cell["all_exact"], cell["pages"]), pct(share(cell["all_exact"], cell["pages"]))), BLUE, False))
            rows.append((name, NUM.span("pub_multi_%s_again" % key, frac(cell["count_match"], cell["pages"])), NUM.span("pub_multi_%s" % key, frac(cell["all_exact"], cell["pages"])), fmt_int(cell["problems"]), NUM.span("pub_multi_%s_problems" % key, frac(cell["exact_in_order"], cell["problems"]))))
        all_cell = multi.get("all") or {}
        rmulti = get(repro, "multi", "metrics", "all") or {}
        rows.append(
            (
                "<strong>合计</strong>",
                NUM.span("pub_multi_all_count", frac(all_cell.get("count_match"), all_cell.get("pages"))),
                NUM.span("pub_multi_all", frac(all_cell.get("all_exact"), all_cell.get("pages"))),
                fmt_int(all_cell.get("problems")),
                NUM.span("pub_multi_all_problems", frac(all_cell.get("exact_in_order"), all_cell.get("problems"))),
            )
        )
        if rmulti:
            rows.append(
                (
                    "<strong>本机复现</strong>",
                    NUM.span("repro_multi_count", frac(rmulti.get("count_match"), rmulti.get("pages"))),
                    NUM.span("repro_multi_all", frac(rmulti.get("all_exact"), rmulti.get("pages"))),
                    fmt_int(rmulti.get("problems")),
                    NUM.span("repro_multi_problems", frac(rmulti.get("exact_in_order"), rmulti.get("problems"))),
                )
            )
        else:
            rows.append(("<strong>本机复现</strong>", tag("未复现", "na"), tag("未复现", "na"), tag("未复现", "na"), tag("未复现", "na")))
        parts.append(
            "<h3>多题页面：一页 1 到 6 道横式</h3>"
            + figure(
                "原项目公布数据。%s 页合成图、%s 道题，每页随机旋转并叠加阴影、噪声、模糊和压缩；整页读对要求每道题都读对且有结果。"
                % (NUM.span("pub_multi_pages", fmt_int(all_cell.get("pages"))), NUM.span("pub_multi_problems_n", fmt_int(all_cell.get("problems")))),
                chart("multi", "各布局的整页读对率", "；".join("%s %s" % (b[0], b[2]) for b in bars), draw_hbars, rows=bars),
            )
            + table(["布局", "题数一致", "整页读对", "题数", "逐题读对"], rows, "%s 多题统计（multi-benchmark.json）。%s" % (tag("原项目公布数据", "pub"), tag("本机复现", "repro")))
        )
    else:
        parts.append(missing("未运行：缺少 docs/multi-benchmark.json，没有多题页面的数据。"))
    # ---- free benchmark
    free = legacy["free"]
    if free:
        rows = [
            ("合成图", NUM.span("pub_free_total", fmt_int(free.get("total")))),
            ("定位到算式", NUM.span("pub_free_located", fmt_int(free.get("located")))),
            ("整行读对", NUM.span("pub_free_exact", fmt_int(free.get("exact_read")))),
            ("普通输出（未标试算）", NUM.span("pub_free_accepted", fmt_int(free.get("accepted")))),
            ("其中结果与算式一致", NUM.span("pub_free_correct", fmt_int(free.get("correct_result")))),
            ("其中结果不一致", NUM.span("pub_free_wrong", fmt_int(free.get("wrong_result")))),
            ("试算（橙色字符提示核对）", NUM.span("pub_free_tentative", fmt_int(free.get("tentative")))),
            ("其中试算结果一致", NUM.span("pub_free_tent_ok", fmt_int(free.get("correct_tentative")))),
            ("需复核或无输出", NUM.span("pub_free_review", fmt_int(free.get("review_or_no_output")))),
        ]
        segs = [
            ("结果一致", free.get("correct_result") or 0, fmt_int(free.get("correct_result")), GREEN, False),
            ("结果不一致", free.get("wrong_result") or 0, fmt_int(free.get("wrong_result")), RED, False),
            ("试算", free.get("tentative") or 0, fmt_int(free.get("tentative")), ORANGE, True),
            ("需复核或无输出", max(0, (free.get("total") or 0) - (free.get("correct_result") or 0) - (free.get("wrong_result") or 0) - (free.get("tentative") or 0)), fmt_int(max(0, (free.get("total") or 0) - (free.get("correct_result") or 0) - (free.get("wrong_result") or 0) - (free.get("tentative") or 0))), GREY, False),
        ]
        parts.append(
            "<h3>单题背景干扰：随机字距、边缘、横线、角度</h3>"
            + figure("原项目公布数据。%s 张合成图按输出去向分开。" % NUM.span("pub_free_total_again", fmt_int(free.get("total"))), chart("free", "单题背景干扰测试的输出去向", "；".join("%s %s" % (s[0], s[2]) for s in segs), draw_stacked, segments=segs))
            + table(["项目", "张数"], rows, "%s 单题背景干扰测试（free-benchmark.json）。没有重跑。" % tag("原项目公布数据", "pub"), "compact")
        )
    else:
        parts.append(missing("未运行：缺少 docs/free-benchmark.json，没有单题背景干扰的数据。"))
    # ---- spacing
    spacing = parse_spacing(legacy["spacing"])
    if spacing:
        layouts, gaps = collections.OrderedDict(), []
        for layout, gap, ok, total in spacing:
            layouts.setdefault(layout, {})[gap] = (ok, total)
            if gap not in gaps:
                gaps.append(gap)
        gaps.sort()
        srows = []
        for layout, cells in layouts.items():
            srows.append(
                (
                    "<code>%s</code>" % esc(layout),
                    *[
                        '<span class="cell%s">%s</span>' % (" low" if cells[g][0] < cells[g][1] else "", NUM.span("spacing_%s_%s" % (layout, g), "%d / %d" % cells[g]))
                        if g in cells
                        else "–"
                        for g in gaps
                    ],
                )
            )
        parts.append(
            "<h3>题目间距：并排两题之间留多少空白</h3>"
            + table(
                ["布局 / 空白（普通数字高度的倍数）"] + ["%g 倍" % g for g in gaps],
                srows,
                "%s 间距专项测试（spacing.txt）：读数、顺序正确且均有结果的图数。标橙的格子没有全部通过。合计 %s / %s。"
                % (tag("原项目公布数据", "pub"), NUM.span("spacing_total_ok", fmt_int(sum(r[2] for r in spacing))), NUM.span("spacing_total", fmt_int(sum(r[3] for r in spacing)))),
                "matrix",
            )
        )
    else:
        parts.append(missing("未运行：缺少 docs/spacing.txt，没有间距测试的数据。"))
    # ---- the real UnitV2
    board = legacy["board"]
    if board:
        rows = []
        for row in get(board, "selftest", "rows") or []:
            out = row.get("outcome") or {}
            rows.append(
                (
                    "<code>%s</code> <span class='mute'>自检样图</span>" % esc(row.get("key")),
                    "%s → %s%s" % (esc(out.get("expression") or "–"), esc(out.get("result") or "–"), "（批改：%s）" % ("正确" if out.get("correct") else "错误") if out.get("mode") == "check" else ""),
                    "通过" if row.get("passed") else "未通过",
                    NUM.span("board_%s_ms" % row.get("key"), fmt_int(row.get("ms"))),
                )
            )
        for index, row in enumerate(board.get("pad") or []):
            out = row.get("outcome") or {}
            rows.append(
                (
                    "<code>%s</code> <span class='mute'>手写板输入</span>" % esc(out.get("expression")),
                    "→ %s" % esc(out.get("result")),
                    "通过",
                    NUM.span("board_pad%d_ms" % index, fmt_int(row.get("ms"))),
                )
            )
        angles, problems = board.get("angles") or {}, board.get("problems") or {}
        rows.append(
            (
                "含 7、9 的倾斜算式",
                "%s / %s 通过" % (NUM.span("board_angles_passed", fmt_int(angles.get("passed"))), NUM.span("board_angles_total", fmt_int(angles.get("total")))),
                "",
                NUM.span("board_angles_median", fmt_int(angles.get("median_ms"))) + "（中位）",
            )
        )
        scenes = collections.OrderedDict()
        for row in problems.get("rows") or []:
            scenes.setdefault(row.get("scene"), []).append(row)
        for scene, items in scenes.items():
            passed = sum(1 for r in items if r.get("passed"))
            times = [r.get("ms") for r in items if r.get("ms") is not None]
            label = SCENE_CN.get(scene, scene)
            rows.append(
                (
                    "多题图 <code>%s</code>" % esc(label),
                    "%s / %s 通过" % (NUM.span("board_problems_%s_passed" % scene, fmt_int(passed)), fmt_int(len(items))),
                    "每页 %d 题" % len((items[0].get("expected") or [])),
                    "%s – %s ms" % (fmt_int(min(times)), fmt_int(max(times))) if times else "–",
                )
            )
        rows.append(
            (
                "<strong>多题与布局合计</strong>",
                "%s / %s 通过" % (NUM.span("board_problems_passed", fmt_int(problems.get("passed"))), NUM.span("board_problems_total", fmt_int(problems.get("total")))),
                "",
                "",
            )
        )
        parts.append(
            "<h3>真实 UnitV2 上的耗时</h3>"
            + table(
                ["检查项", "结果", "说明", "板端耗时 (ms)"],
                rows,
                "%s 板端报告（board.json，%s）。耗时是设备端单次处理时间，不含取帧、USB 传输和浏览器显示；这一轮测试用的是照片和手写板入口，没有打开摄像头。"
                % (tag("原项目公布数据", "pub"), esc(board.get("time") or "–")),
            )
        )
        live = C.get("board_live")
        if isinstance(live, dict) and isinstance(get(live, "angles"), dict) and isinstance(get(live, "problems"), dict):
            angles, problems = live["angles"], live["problems"]
            same = all((board.get(key) or {}).get(field) == live[key].get(field) for key in ("angles", "problems") for field in ("passed", "total"))
            parts.append(
                "<p>%s 这次把 UnitV2 接上，重跑了同一组自检（%s）：倾斜算式 %s / %s 通过，多题图 %s / %s 通过，%s。</p>"
                % (
                    tag("这次实测", "repro"),
                    esc(str(live.get("time") or "")[:10]),
                    NUM.span("live_angles_passed", fmt_int(angles.get("passed"))),
                    NUM.span("live_angles_total", fmt_int(angles.get("total"))),
                    NUM.span("live_problems_passed", fmt_int(problems.get("passed"))),
                    NUM.span("live_problems_total", fmt_int(problems.get("total"))),
                    "和公布的一致" if same else "和公布的不一样",
                )
            )
    else:
        parts.append(missing("未运行：缺少 docs/board.json，没有真实 UnitV2 的耗时数据。"))
    parts.append(camera_note(C))
    # ---- the five bundled photos, read now with the original recogniser
    parts.append("<h3>五张随包样图：本机用原项目的识别器读一遍</h3>")
    photos = C["photos"]
    if photos is None:
        parts.append(missing("未运行：%s" % esc(C["photo_error"])))
    elif not photos:
        parts.append(missing("未运行：%s" % (esc(C["photo_error"]) or "没有读到 assets/plain-*.jpg。")))
    else:
        selftest = {row.get("key"): row for row in get(board, "selftest", "rows") or []}
        cards = []
        for key, name, caption, result, thumb in photos:
            rows = result.get("lines") or [result]
            board_row = selftest.get(key) or {}
            board_ms = board_row.get("ms")
            texts = []
            for row in rows:
                out = row.get("outcome") or {}
                if result.get("error"):
                    texts.append('<span class="p-line bad">识别出错：%s</span>' % esc(result["error"]))
                    continue
                if out.get("mode") == "check":
                    verdict = '<span class="p-verdict good">✓ 批改：写对了</span>' if out.get("correct") else '<span class="p-verdict bad">✗ 批改：写的 %s 不对，应为 %s</span>' % (esc(out.get("answer")), esc(out.get("result")))
                else:
                    verdict = '<span class="p-verdict good">计算</span>'
                texts.append(
                    '<span class="p-line"><code class="eq">%s</code> → <strong>%s</strong>%s</span>'
                    % (esc(row.get("text") or "（未读到）"), esc(out.get("result") or "–"), verdict)
                )
            cards.append(
                '<figure class="photo">%s<figcaption><span class="p-cap">%s <span class="mute">%s</span></span>%s'
                "<span class=\"p-ms\">本机 %s ms%s</span></figcaption></figure>"
                % (
                    img(thumb, caption),
                    esc(caption),
                    esc(name),
                    "".join(texts) or '<span class="p-line mute">（没有读到算式）</span>',
                    fmt_int(result.get("ms")) if result.get("ms") is not None else "–",
                    ("，板端 UnitV2 %s ms" % NUM.span("photo_board_%s_ms" % key, fmt_int(board_ms))) if board_ms is not None else "",
                )
            )
        parts.append('<div class="photos">%s</div>' % "".join(cards))
    png = C["multi_png"]
    if png and png != "too-large":
        parts.append(
            figure(
                "原项目应用的截图（docs/multi.png）：同一屏识别四题，第四题 7+9=17 被标为需要订正。",
                '<img class="shot" src="%s" alt="PaperMind 应用截图：同屏识别四题" decoding="async">' % png,
            )
        )
    return "".join(parts)


SCENE_CN = {"four": "四题", "tilted": "倾斜四题", "rows": "三行", "side": "并排两题", "identical": "两道相同的题", "six": "六题", "compact_aligned": "紧凑对齐", "compact_uneven": "紧凑错位", "compact_long_tail": "紧凑长尾", "single_control": "单题对照", "long_tail": "长尾 9"}


def repro_metrics(repro, key, field):
    """(total, field) summed over the angle groups of a rerun file, or None when it was not rerun."""
    metrics = get(repro, key, "metrics")
    if not isinstance(metrics, dict):
        return None
    keys = [name for name in metrics if str(name).isdigit()]
    total = sum((metrics[name] or {}).get("total", 0) for name in keys)
    value = sum((metrics[name] or {}).get(field, 0) for name in keys)
    return (total, value) if total else None


def repro_cell(repro, key, field):
    """One cell of the 本机复现 columns: the value with its share, or 未复现."""
    count = repro_metrics(repro, key, field)
    if not count:
        return tag("未复现", "na")
    total, value = count
    if field == "exact":
        text = "%s（%s）" % (NUM.span("repro_%s_exact" % key, fmt_int(value)), NUM.span("repro_%s_pct" % key, pct(share(value, total))))
    else:
        text = NUM.span("repro_%s_wrong" % key, fmt_int(value))
    return '<span class="repro-cell">%s <small>共 %s 图</small></span>' % (text, fmt_int(total))


def sample_data(C):
    """([record] in a compact form, meta) of every page of bench2 and probe2 for the browser."""
    sets = [(name, C["live"].get(name + "_pad")) for name in ("bench2", "probe2")]
    templates = sorted({page["template"] for _, report in sets if live_ready(report) for page in report["pages"]})
    causes = []
    for name in ("bench2_pad", "probe2_pad"):
        for why, pages in (C["causes"].get(name) or ({}, None))[0].items():
            if why not in causes:
                causes.append(why)
    records = []
    for set_index, (name, report) in enumerate(sets):
        if not live_ready(report):
            continue
        for page in report["pages"]:
            thumb = C["thumb"](name, page)
            tokens = page_tokens(page, C["normalize"])
            why = cause(page, C["normalize"]) if not page["ok"] else None
            ms = page.get("ms") or {}
            records.append(
                [
                    set_index,
                    KINDS.index(page["kind"]) if page["kind"] in KINDS else 3,
                    templates.index(page["template"]) if page["template"] in templates else -1,
                    1 if page["ok"] else 0,
                    page["id"],
                    "\n".join(page.get("truth") or []),
                    tokens,
                    str(page.get("answer") or ""),
                    got_text(page),
                    causes.index(why) if why in causes else -1,
                    [get(ms, s) for s in STAGES],
                    thumb[0] if thumb else "",
                    "\n".join(str(line.get("raw") or "") for line in page.get("lines") or []),
                    " ".join("%.2f" % line["score"] for line in page.get("lines") or [] if line.get("score") is not None),
                    thumb[2] if thumb else 0,
                    1 if page.get("photo") else 0,
                ]
            )
    kind_count = [0] * (len(KINDS) + 1)
    tpl_count = [0] * len(templates)
    for r in records:
        kind_count[0] += 1
        kind_count[r[1] + 1] += 1
        if r[2] >= 0:
            tpl_count[r[2]] += 1
    meta = {"sets": ["bench2", "probe2"], "kinds": ["全部"] + [KIND_CN[k] for k in KINDS], "kind_count": kind_count, "tpls": templates, "tpl_count": tpl_count, "causes": causes, "n": len(records)}
    return records, meta


def sec_samples(C):
    records, meta = sample_data(C)
    if not records:
        return section(12, "samples", "样本浏览器", None, missing("未运行：缺少 local/equations/results/live_bench2_pad.json 与 live_probe2_pad.json，没有可浏览的样本。"))
    options = "".join('<option value="%d">%s（%d）</option>' % (i, esc(name), sum(1 for r in records if r[0] == i)) for i, name in enumerate(meta["sets"]))
    body = (
        '<div class="filters noprint" role="search">'
        '<label>样本集 <select id="f-set"><option value="">全部</option>%s</select></label>'
        '<label>类别 <select id="f-kind"><option value="">全部</option></select></label>'
        '<label>题型 <select id="f-template"><option value="">全部</option></select></label>'
        '<fieldset class="radios"><legend>结果</legend>'
        '<label><input type="radio" name="f-ok" value="" checked> 全部</label>'
        '<label><input type="radio" name="f-ok" value="ok"> ✓ 解对</label>'
        '<label><input type="radio" name="f-ok" value="bad"> ✗ 解错</label></fieldset>'
        '<label class="grow">搜索算式 <input type="search" id="f-search" placeholder="如 3x+5、f(3) 或 s0123" autocomplete="off"></label>'
        '<button type="button" id="f-reset" class="btn">清除筛选</button></div>'
        '<p class="status noprint" id="status" aria-live="polite"></p>'
        '<noscript><p class="missing">样本浏览器需要 JavaScript；上面的统计与图表不依赖它。</p></noscript>'
        '<div id="grid" class="grid"></div>'
        '<div class="more noprint"><button type="button" id="more" class="btn">再显示 @@PAGE@@ 页</button>'
        '<button type="button" id="all" class="btn">显示筛选后的全部</button></div>'
        '<div id="sentinel" aria-hidden="true"></div>'
    ).replace("@@PAGE@@", str(PAGE_SIZE)) % options
    dialog = (
        '<dialog id="detail" aria-labelledby="detail-title"><div class="d-head"><strong id="detail-title">样本</strong>'
        '<span id="detail-pos" class="mute"></span><button type="button" id="detail-close" class="btn">关闭</button></div>'
        '<div id="detail-body"></div><div class="d-foot"><button type="button" id="detail-prev" class="btn">← 上一张</button>'
        '<button type="button" id="detail-next" class="btn">下一张 →</button><span class="mute">方向键翻页，Esc 关闭</span></div></dialog>'
    )
    data = (
        json.dumps(records, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    )
    meta_json = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c").replace("&", "\\u0026")
    lead = (
        "bench2 与 probe2 的全部 %s 页，每页一张卡片：手写区域的裁剪、实际写的算式、识别成的文字（与真值不同的字符用红色波浪线标出，上方小字是写的字符），以及答案。"
        "点卡片看大图、解答和各阶段耗时。卡片滚动加载，每次 %d 页。" % (NUM.span("samples_n", fmt_int(meta["n"])), PAGE_SIZE)
    )
    return section(12, "samples",
        "样本浏览器",
        lead,
        body + dialog + '<script type="application/json" id="sample-meta">%s</script><script type="application/json" id="sample-data">%s</script>' % (meta_json, data),
    )


def sec_provenance(C):
    src, manifests = C["src"], C["manifests"]
    parts = []
    rows = []
    for name in ("probe", "bench", "probe2", "bench2"):
        manifest = manifests.get(name)
        if not manifest:
            rows.append(("<code>%s</code>" % name, tag("缺少", "na"), "", "", ""))
            continue
        samples = manifest.get("samples") or []
        style = manifest.get("parens_style", "polyline")
        counts = collections.Counter(s.get("kind") for s in samples)
        rows.append(
            (
                "<code>%s</code>" % name,
                NUM.span("set_%s_pages" % name, fmt_int(len(samples))),
                {"arc": "弧线括号（第二版）", "polyline": "折线括号（第一版）"}.get(style, esc(style)),
                "%s / %s / %s" % (fmt_int(counts.get("equation", 0)), fmt_int(counts.get("function", 0)), fmt_int(counts.get("arithmetic", 0))),
                {"probe": "模型选型与解码阶段研究", "bench": "解码阶段研究（较大的一组）", "probe2": "端到端评测（验证集）", "bench2": "端到端评测（保留集，合成页基准）"}[name],
            )
        )
    glyph_rows = [
        ("数字 0–9", "MNIST 测试集（公开的真实手写）", "由 train/digits.py 下载并校验"),
        ("字母 x、f、y", "EMNIST letters 测试集（NIST，公开）", "只取用到的三个字母"),
        ("+ − × ÷ =", "项目的合成笔画", "与 train/lines.py 的画法相同，带笔画抖动"),
        ("括号、问号", "合成笔画", "第二版的括号是贝塞尔弧线，第一版是折线"),
    ]
    alphabet = C["alphabet"]
    parts.append(
        "<h3>测试数据是怎样合成的</h3>"
        + table(
            ["符号", "来源", "说明"],
            [(a, b, c) for a, b, c in glyph_rows],
            "由 tools/eq_samples.py 确定性生成，每页带标准答案，没有使用任何个人手写数据，也没有训练。%s"
            % ("方程识别用的字符表：<code>%s</code>。" % esc(" ".join(alphabet)) if alphabet else ""),
            "glyphs",
        )
        + table(
            ["样本集", "页数", "括号", "方程 / 函数 / 算术", "用途"],
            rows,
            "四个样本集。第一版两组只用于模型选型；第二版（probe2、bench2）是合成页基准的依据。用户自己手写的一页（local/qa/user_page）是真实手写的唯一一组，见第 1 节。",
        )
    )
    first = None
    for name, label in (("probe", "第一版 probe：折线括号"), ("bench2", "第二版 bench2：弧线括号")):
        manifest = manifests.get(name)
        if not manifest:
            continue
        sample = next((s for s in manifest.get("samples") or [] if "(" in (s.get("lines") or [""])[0]), None)
        if sample and sample.get("crops"):
            thumb = file_image(src.root / "local" / "equations" / name / sample["crops"][0])
            if thumb:
                first = (first or []) + [(label, sample, thumb)]
    if first:
        parts.append(
            figure(
                "同一类括号题在两版样本里的样子。第一版把括号画成折线，看起来像尖括号，括号题的错误被高估，所以它只用于比较模型和解码阶段。",
                '<div class="parens">%s</div>'
                % "".join(
                    '<div>%s<p><code class="eq">%s</code><br><span class="mute">%s</span></p></div>' % (img(t, "行图：" + s["lines"][0], "parens-img"), esc(s["lines"][0]), esc(l))
                    for l, s, t in first
                ),
            )
        )
    pages = [p for p in (get(C["live"].get("bench2_pad"), "pages") or [])]
    picks = []
    for label, test in (("只带轻微倾斜的单行页", lambda p: not p.get("photo") and len(p["truth"]) == 1), ("模拟拍照的单行页", lambda p: p.get("photo") and len(p["truth"]) == 1), ("两行的函数题", lambda p: len(p["truth"]) == 2)):
        page = next((p for p in pages if test(p)), None)
        if page:
            picks.append((label, page))
    if picks:
        parts.append(
            figure(
                "bench2 里的三页（按定位到的行裁剪）：一半页面只带轻微倾斜，另一半模拟拍照——旋转、阴影、模糊和 JPEG 压缩。",
                '<div class="picks">%s</div>' % "".join('<div>%s<p>%s<br><code class="eq">%s</code></div>' % (img(C["thumb"]("bench2", p), "手写：" + p["truth"][0], "pick-img"), esc(l), esc(" ⏎ ".join(p["truth"]))) for l, p in picks),
            )
        )
    real = C.get("real") if isinstance(C.get("real"), dict) else {}
    real_lines = [line for line in get(real, "photo", "lines") or [] if isinstance(line, dict)]
    real_cases = [case for case in real.get("cases") or [] if isinstance(case, dict)]
    miss = [case for case in real_cases if not case.get("solved")]
    page_limit = "<strong>真实手写只有一页。</strong>用户自己手写的一页只说明这一页上识别错在哪里，不是准确率。当前用于真实手写的是公式模型 backend_formula，下面的合成页数字都来自上一版识别模型 backend_paddle。"
    if real_lines and real_cases:
        page_limit = (
            "<strong>真实手写只有一页。</strong>用户自己手写的 %s 行、%s 道题只说明这一页上识别错在哪里，不是准确率%s。"
            "当前用于真实手写的是公式模型 backend_formula，下面的合成页数字都来自上一版识别模型 backend_paddle。"
            % (
                NUM.span("real_lines", fmt_int(len(real_lines))),
                NUM.span("real_cases", fmt_int(len(real_cases))),
                "，没解对的题是 " + esc("、".join(str(case.get("id") or "") for case in miss)) if miss else "",
            )
        )
    limits = [
        page_limit,
        ("<strong>公式模型没有置信度。</strong>公式模型只输出 LaTeX 文本，不给每个字符的把握程度，上一版靠字符概率做的文法约束解码用不上，投票只能按帧计数。"),
        ("<strong>样本是合成的。</strong>数字和字母是真实公开手写，但运算符和括号是程序画的，每页只有一到两行、位置随机；真实纸面的反光、纸张纹理、笔和书写习惯都会让结果变差。"),
        ("<strong>第一版样本的括号是折线。</strong>probe、bench 两组把括号画成了折线，括号题的错误被高估；它们只用于模型选型和解码阶段研究。probe2、bench2 改为弧线括号，是合成页基准的依据。"),
        ("<strong>真机镜头前没有拿到识别成绩。</strong>UnitV2 接上并跑通过：取帧、实时页面和采集接口，板端自检也重跑了一遍（第 11 节）。"
         "但测试时相机画面偏暗、发平，而相机帧一律不保存，所以真实手写的成绩来自手机拍照和由它模拟出来的相机画面，不是 UnitV2 的镜头拍的。"),
        ("<strong>÷ 只用字体核对过。</strong>除号写成 ÷ 的那组页面是两种电脑字体渲染的，不是真实手写；它说明模型认识这个符号，不说明真机相机能读准它。"),
    ]
    parts.append("<h3>局限</h3><ul class=\"limits\">%s</ul>" % "".join("<li>%s</li>" % item for item in limits))
    same = (C["causes"].get("bench2_pad") or ({}, None))[1]
    tests = C["unit_tests"]
    checks = [
        ("自动化测试", NUM.span("unit_tests", "%d 项通过" % tests) if tests is not None else tag("未运行", "na")),
        ("bench2 解错页的逐页归因", "与结果文件的汇总一致" if same else ("与结果文件的汇总不一致" if same is False else tag("未核对", "na"))),
        ("样本缩略图", "%s / %s 页已生成" % (NUM.span("thumbs_ok", fmt_int(sum(1 for v in C["thumbs"].values() if v))), NUM.span("thumbs_all", fmt_int(len(C["thumbs"]))))),
        ("外部请求", "0（页面的内容安全策略只允许内嵌脚本、样式和 data: 图片）"),
        ("页面大小", '@@SIZE@@'),
    ]
    parts.append(
        "<h3>本页自检</h3>"
        + table(["检查", "结果"], [(a, b) for a, b in checks], "由 tools/eq_report.py 在生成时核对。")
        + table(
            ["文件", "状态", "时间", "用在哪"],
            [
                ("<code%s>%s</code>" % (" class=\"bad\"" if status != "已读取" else "", esc(path)), esc(status), esc(stamp or "–"), esc(used))
                for path, status, stamp, used in src.rows
            ],
            "本页读取的每一个文件（相对数据根目录）。标红而没有读到的，对应的数字在页面上标为未运行或未复现。",
            "files",
        )
    )
    return "".join(parts)


# ------------------------------------------------------------------ the page
HATCH = (
    '<svg width="0" height="0" style="position:absolute" aria-hidden="true" focusable="false"><defs>'
    '<pattern id="hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
    '<line x1="0" y1="0" x2="0" y2="7" stroke="#ffffff" stroke-width="2.4" stroke-opacity="0.82"/></pattern>'
    "</defs></svg>"
)

CSS = """
:root{
  --sans:-apple-system,BlinkMacSystemFont,"PingFang SC","Hiragino Sans GB","Microsoft YaHei","Noto Sans CJK SC","Source Han Sans SC","Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  --mono:ui-monospace,"SF Mono",Menlo,Consolas,"Liberation Mono","Courier New",monospace;
  --ink:#1f2933;--ink2:#52606d;--ink3:#7b8794;--line:#dfe5ea;--bg2:#f6f8fa;
  --blue:#0072b2;--orange:#e69f00;--green:#009e73;--red:#d55e00;
  --ok-bg:#e7f5f0;--ok-ink:#00694c;--bad-bg:#fcefe8;--bad-ink:#a33a00;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth;scroll-padding-top:84px;-webkit-text-size-adjust:100%}
body{margin:0;font-family:var(--sans);font-size:16px;line-height:1.65;color:var(--ink);background:#fff;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
img{max-width:100%}
a{color:var(--blue);text-decoration-thickness:1px;text-underline-offset:3px}
code,.eq,.mono{font-family:var(--mono)}
code{font-size:.92em;background:var(--bg2);padding:1px 6px;border-radius:5px}
code.bad{color:var(--bad-ink)}
.wrap{max-width:1200px;margin:0 auto;padding:0 20px}
.mute{color:var(--ink3)}
small{display:block;color:var(--ink2);font-size:14px;line-height:1.4;margin-top:2px}
h1,h2,h3{line-height:1.3;letter-spacing:-.01em}
h3{font-size:20px;margin:36px 0 12px}
.hero{padding:44px 0 30px;border-bottom:1px solid var(--line);background:linear-gradient(180deg,#ffffff 0%,#f7fafc 100%)}
.hero h1{font-size:34px;margin:6px 0 14px}
.hero .lede{font-size:19px;max-width:980px;margin:0 0 14px}
.eyebrow{font-size:15px;color:var(--blue);font-weight:600;letter-spacing:.06em;margin:0}
.meta{font-size:15px;color:var(--ink2);margin:0}
.toc{position:sticky;top:0;z-index:20;background:rgba(255,255,255,.95)}
.toc ul{list-style:none;margin:0 auto;padding:0 20px;max-width:1200px;display:flex;gap:4px;overflow-x:auto;white-space:nowrap;border-bottom:1px solid var(--line);scrollbar-width:none}
.toc ul::-webkit-scrollbar{display:none}
.toc a{display:block;padding:11px 10px;font-size:15px;color:var(--ink2);text-decoration:none;border-bottom:2px solid transparent}
.toc a.active,.toc a:hover{color:var(--blue);border-bottom-color:var(--blue)}
.sec{padding:40px 0 12px;border-bottom:1px solid var(--line)}
.sec:last-of-type{border-bottom:0}
.sec h2{font-size:28px;margin:0 0 10px;display:flex;align-items:center;gap:12px}
.sec h2 .no{flex:none;width:34px;height:34px;border-radius:50%;background:var(--blue);color:#fff;font-size:17px;font-weight:700;display:inline-flex;align-items:center;justify-content:center}
.lead{font-size:17px;color:var(--ink2);margin:0 0 18px}
.note{font-size:15px;color:var(--ink2);margin:14px 0}
.missing{border:1px dashed var(--orange);background:#fffaf0;border-radius:10px;padding:12px 16px;color:#7a4b00;margin:14px 0}
.tag{display:inline-block;font-size:14px;line-height:1.5;padding:0 9px;border-radius:999px;border:1px solid var(--line);background:var(--bg2);color:var(--ink2);white-space:nowrap;vertical-align:middle}
.tag.pub{background:#e8f1f8;border-color:#b9d6ea;color:#0b4f7a}
.tag.repro{background:var(--ok-bg);border-color:#b8e0d2;color:var(--ok-ink)}
.tag.na{background:#f1f3f5;border-color:#d5dbe0;color:var(--ink3)}
.tag.kind{margin-left:6px}
.tag.cause{background:var(--bad-bg);border-color:#f0c9b5;color:var(--bad-ink);white-space:normal}
.kpis{display:grid;grid-template-columns:repeat(2,1fr);gap:14px}
.kpi{background:var(--bg2);border:1px solid var(--line);border-radius:14px;padding:16px;min-width:0}
.k-label{font-size:15px;color:var(--ink2)}
.k-value{font-size:34px;font-weight:700;line-height:1.1;margin-top:6px;letter-spacing:-.02em;white-space:nowrap}
.k-frac{font-size:19px;color:var(--ink3);font-weight:600}
.k-unit{font-size:16px;color:var(--ink2);font-weight:600;margin-left:2px}
.k-sub{font-size:19px;color:var(--blue);font-weight:600;margin-top:4px}
.strip{display:flex;flex-wrap:wrap;gap:8px 22px;align-items:baseline;margin-top:14px;padding:12px 18px;border:1px solid var(--line);border-radius:12px;background:#fff}
.strip-title{font-weight:600}
.strip-item .s-lab{color:var(--ink2);font-size:15px;margin-right:4px}
.strip-item .nv{font-weight:600}
@media (min-width:680px){
  .kpis{grid-template-columns:repeat(4,1fr)}
  .kpi{padding:18px 20px 16px}
  .k-value{font-size:48px}
  .k-frac{font-size:24px}
  .k-unit{font-size:20px}
  .k-sub{font-size:22px}
}
.flow{list-style:none;margin:14px 0 0;padding:0;display:grid;grid-template-columns:repeat(2,1fr);gap:10px 22px}
.flow li{background:#fff;border:1px solid var(--line);border-radius:10px;padding:10px 12px;position:relative;min-width:0}
.flow li:nth-child(2n+1)::before{display:none}
.flow li+li::before{content:"→";position:absolute;left:-18px;top:50%;transform:translateY(-50%);color:var(--ink3);font-size:17px}
.f-name{display:block;font-weight:600}
.f-note{display:block;font-size:14px;color:var(--ink2);line-height:1.45}
@media (min-width:680px){.flow{grid-template-columns:repeat(3,1fr);gap:10px 26px}.flow li:nth-child(2n+1)::before{display:block}.flow li:nth-child(3n+1)::before{display:none}}
.charts{margin:8px 0}
.cv{display:none;width:100%;height:auto;font-family:var(--sans)}
.fig{margin:18px 0 22px}
.fig figcaption{font-size:15px;color:var(--ink2);margin-top:8px}
@media (max-width:479px){.cv.s{display:block}}
@media (min-width:480px) and (max-width:679px){.cv.m{display:block}}
@media (min-width:680px) and (max-width:959px){.cv.l{display:block}}
@media (min-width:960px){.cv.xl{display:block}}
.tbl-wrap{margin:12px 0 6px;overflow-x:auto}
table.tbl{width:100%;border-collapse:collapse;font-size:15px}
.tbl caption{caption-side:top;text-align:left;color:var(--ink2);font-size:15px;padding:4px 0 10px}
.tbl th{text-align:left;font-weight:600;color:var(--ink2);border-bottom:2px solid var(--ink);padding:8px 10px;vertical-align:bottom}
.tbl td{border-bottom:1px solid var(--line);padding:10px;vertical-align:middle}
.tbl tbody tr:last-child td{border-bottom:0}
.tbl tbody tr:nth-child(even){background:var(--bg2)}
.tbl .nv{font-weight:600}
.mini{display:block;width:100%;height:10px}
.tpl .desc{display:block;color:var(--ink2);font-size:15px}
.tpl .ex{display:flex;gap:12px;align-items:center;min-width:0}
.tpl .ex-body{display:flex;flex-direction:column;min-width:0}
.tpl .ex-img{flex:none;width:150px;height:auto;border:1px solid var(--line);border-radius:6px;background:#fff}
.tpl .ex-a{display:block;color:var(--ink2);font-size:15px}
.tpl .bl{display:block;font-size:14px;color:var(--ink2);margin-top:3px}
.eqs .eq{display:inline-block;font-size:16px;background:var(--bg2);padding:0 8px;border-radius:6px;margin:1px 0;line-height:1.5}
.tk.ch{color:var(--bad-ink);text-decoration:underline wavy var(--red) 1.5px;text-underline-offset:3px}
.tk.ch sup{color:var(--ink2);text-decoration:none;font-size:70%;margin-left:1px}
.tk.del{color:var(--ink3);border-bottom:2px dotted var(--red);padding:0 1px}
.eq.bad,.bad{color:var(--bad-ink)}
.eq.good{color:var(--ok-ink)}
.eq.mute,.mute{color:var(--ink3)}
.gallery{display:grid;grid-template-columns:1fr;gap:14px;margin:12px 0}
.fail{margin:0;border:1px solid var(--line);border-radius:12px;overflow:hidden;background:#fff;display:flex;flex-direction:column}
.fail-img{display:block;background:#fff;border-bottom:1px solid var(--line);line-height:0}
.fail-img img{width:100%;height:auto}
.fail figcaption{padding:10px 14px 12px}
.fail dl{margin:0;display:grid;grid-template-columns:auto 1fr;gap:3px 10px;align-items:baseline}
.fail dt{color:var(--ink3);font-size:14px;white-space:nowrap}
.fail dd{margin:0;min-width:0}
.fail .why{margin:10px 0 0;font-size:14px;color:var(--ink2);display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.fail .sid{color:var(--ink3)}
.forms{display:grid;grid-template-columns:1fr;gap:14px}
.form{display:flex;border:1px solid var(--line);border-radius:12px;overflow:hidden;background:#fff;min-width:0}
.form>.thumb{flex:none;width:240px;height:auto;align-self:flex-start;border-right:1px solid var(--line)}
.form-body{flex:1;min-width:0;padding:10px 14px 12px}
.form-head{margin:0 0 8px;font-size:16px}
.form-fail{margin:0;display:flex;flex-wrap:wrap;gap:6px 10px;align-items:center;font-size:15px}
.form-fail .thumb{width:120px;height:auto;border:1px solid var(--line);border-radius:6px}
.s-lab{color:var(--ink3);font-size:14px}
@media (min-width:680px){.gallery{grid-template-columns:repeat(2,1fr)}.forms{grid-template-columns:repeat(2,1fr)}}
@media (min-width:960px){.gallery{grid-template-columns:repeat(3,1fr)}}
@media (max-width:479px){.form{flex-direction:column}.form>.thumb{width:100%;border-right:0;border-bottom:1px solid var(--line)}}
.matrix td{text-align:center}
.matrix td:first-child{text-align:left}
.matrix .cell{display:inline-block;padding:1px 10px;border-radius:6px}
.matrix .cell.low{background:var(--bad-bg);color:var(--bad-ink);font-weight:600}
.photos{display:grid;grid-template-columns:repeat(2,1fr);gap:14px}
.photo{margin:0;border:1px solid var(--line);border-radius:12px;overflow:hidden;background:#fff;min-width:0}
.photo .thumb{display:block;width:100%;height:auto;border-bottom:1px solid var(--line)}
.photo figcaption{padding:8px 12px 10px;font-size:15px}
.p-cap{display:block;font-weight:600}
.p-line{display:block;margin-top:4px}
.p-verdict.good{display:block;color:var(--ok-ink)}
.p-verdict.bad{display:block;color:var(--bad-ink)}
.p-ms{display:block;color:var(--ink3);font-size:14px;margin-top:6px}
@media (min-width:960px){.photos{grid-template-columns:repeat(5,1fr)}}
.shot{display:block;width:100%;height:auto;border:1px solid var(--line);border-radius:8px}
.parens,.picks{display:grid;grid-template-columns:repeat(2,1fr);gap:14px}
.parens img,.picks img{display:block;width:100%;height:auto;border:1px solid var(--line);border-radius:8px;background:#fff}
.parens p,.picks p{margin:6px 0 0;font-size:15px}
@media (min-width:680px){.picks{grid-template-columns:repeat(3,1fr)}}
.limits{padding-left:22px;margin:8px 0}
.limits li{margin:6px 0}
.cases{display:grid;grid-template-columns:1fr;gap:14px;margin:12px 0 4px}
.case{background:#fff;border:1px solid var(--line);border-left:5px solid var(--line);border-radius:12px;padding:12px 14px;min-width:0}
.case.ok{border-left-color:var(--green)}
.case.bad{border-left-color:var(--red)}
.case .case-img{display:block;width:100%;max-width:640px;height:auto;margin:4px auto 8px;border:1px solid var(--line);border-radius:8px;background:#fff}
.case .case-img.none{padding:24px;text-align:center;color:var(--ink3);border-style:dashed}
.case-top{display:flex;flex-wrap:wrap;gap:6px 12px;align-items:baseline}
.case-id{font-family:var(--mono);font-weight:600}
.case-top .mark{margin-left:auto}
.case-note{margin:4px 0 8px;color:var(--ink2);font-size:15px}
.case-facts{display:grid;grid-template-columns:auto minmax(0,1fr);gap:6px 14px;margin:0}
.case-facts dt{color:var(--ink3);font-size:14px}
.case-facts dd{margin:0;min-width:0;overflow-wrap:anywhere}
.case-facts .ans{font-weight:600;font-size:17px}
.case-facts .eq{font-size:15px}
.div-pages{display:flex;flex-wrap:wrap;gap:8px 22px;align-items:flex-start;margin:10px 0}
.div-pages .fig{margin:0;min-width:0;max-width:100%}
.div-pages img{display:block;max-width:100%;height:auto;border:1px solid var(--line);border-radius:8px;background:#fff}
.div-pages figcaption{font-size:14px;color:var(--ink2);margin-top:6px}
.steps{margin:2px 0 0;padding-left:1.3em}
.steps li{margin:2px 0}
.mark{display:inline-block;font-weight:600;white-space:nowrap;font-size:14px}
.mark.ok{color:var(--ok-ink)}
.mark.bad{color:var(--bad-ink)}
@media (min-width:960px){.cases{grid-template-columns:repeat(2,1fr)}}
.filters{display:flex;flex-wrap:wrap;gap:10px 14px;align-items:flex-end;margin:6px 0 10px;padding:14px;border:1px solid var(--line);border-radius:12px;background:var(--bg2)}
.filters label{display:flex;flex-direction:column;gap:3px;font-size:15px;color:var(--ink2);min-width:0}
.filters select,.filters input[type=search]{font:inherit;font-size:16px;color:var(--ink);padding:6px 10px;border:1px solid #c5ced6;border-radius:8px;background:#fff;max-width:100%;min-width:0}
.filters input[type=search]{width:220px}
.filters .grow{flex:1 1 230px}
.filters .grow input{width:100%}
.filters .radios{display:flex;flex-direction:column;border:0;padding:0;margin:0;gap:2px}
.filters .radios legend{font-size:15px;color:var(--ink2);padding:0;margin-bottom:3px}
.filters .radios label{flex-direction:row;align-items:center;gap:6px;color:var(--ink)}
.filters input[type=radio]{margin:0;width:16px;height:16px}
.btn{font:inherit;font-size:15px;padding:7px 14px;border-radius:8px;border:1px solid #c5ced6;background:#fff;color:var(--ink);cursor:pointer}
.btn:hover{border-color:var(--blue);color:var(--blue)}
.btn:disabled{opacity:.45;cursor:default;border-color:#c5ced6;color:var(--ink)}
.status{font-size:15px;color:var(--ink2);margin:6px 0 12px}
.status b{color:var(--ink)}
.grid{display:grid;grid-template-columns:1fr;gap:14px}
.card{display:flex;flex-direction:column;text-align:left;font:inherit;color:var(--ink);background:#fff;border:1px solid var(--line);border-radius:12px;padding:0 0 8px;cursor:pointer;overflow:hidden;min-width:0}
.card:hover,.card:focus-visible{border-color:var(--blue);box-shadow:0 0 0 3px rgba(0,114,178,.16);outline:0}
.card.ok{border-left:5px solid var(--green)}
.card.bad{border-left:5px solid var(--red)}
.card .thumb{display:block;background:#fff;line-height:0;border-bottom:1px solid var(--line);min-height:8px}
.card .thumb img{display:block;width:100%;max-width:300px;height:auto;margin:0 auto}
.card .thumb.none{padding:24px;color:var(--ink3);text-align:center}
.card .foot{display:block;padding:8px 12px 2px}
.card .row{display:flex;gap:8px;align-items:baseline;margin:3px 0;min-width:0}
.card .lab{flex:none;color:var(--ink3);font-size:14px;width:2.6em}
.card .eqs{min-width:0;flex:1}
.card .verdict{flex:none;margin-left:auto;font-size:14px;font-weight:600;white-space:nowrap}
.card.ok .verdict{color:var(--ok-ink)}
.card.bad .verdict{color:var(--bad-ink)}
.more{display:flex;gap:10px;flex-wrap:wrap;justify-content:center;margin:16px 0 4px}
#sentinel{height:1px}
dialog{border:0;border-radius:14px;padding:0;width:min(94vw,880px);max-height:92vh;background:#fff;color:var(--ink);box-shadow:0 20px 60px rgba(0,0,0,.3)}
dialog[open]{display:flex;flex-direction:column}
dialog::backdrop{background:rgba(31,41,51,.55)}
.d-head{display:flex;align-items:center;gap:12px;padding:12px 18px;border-bottom:1px solid var(--line)}
.d-head strong{font-size:17px}
.d-head .btn{margin-left:auto}
#detail-body{padding:14px 18px 6px;overflow:auto;flex:1;min-height:0}
.d-img{display:block;width:100%;max-width:600px;height:auto;margin:0 auto 10px;border:1px solid var(--line);border-radius:8px}
.d-grid{display:grid;grid-template-columns:auto 1fr;gap:6px 14px;align-items:baseline;margin:0 0 10px}
.d-grid dt{color:var(--ink3);font-size:15px;white-space:nowrap}
.d-grid dd{margin:0;min-width:0}
.d-ms{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:15px;color:var(--ink2);margin:8px 0 10px}
.d-ms b{color:var(--ink)}
.d-foot{display:flex;gap:10px;align-items:center;padding:10px 18px;border-top:1px solid var(--line)}
.d-foot .mute{font-size:14px}
@media (min-width:680px){.grid{grid-template-columns:repeat(2,1fr)}}
@media (min-width:960px){.grid{grid-template-columns:repeat(3,1fr)}}
@media (max-width:479px){.hero h1{font-size:27px}.hero .lede{font-size:17px}.sec h2{font-size:23px}.kpi{padding:14px}}
@media (max-width:679px){
  .tbl thead{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0)}
  .tbl,.tbl tbody,.tbl tr,.tbl td{display:block;width:100%}
  .tbl tr{border:1px solid var(--line);border-radius:10px;padding:10px 12px;margin:10px 0;background:#fff}
  .tbl caption{display:block;width:auto}
  .tbl tbody tr:nth-child(even){background:#fff}
  .tbl td{border:0;padding:4px 0}
  .tbl td::before{content:attr(data-label) "：";color:var(--ink3)}
  .matrix td{text-align:left}
}
@media print{
  @page{size:A4 landscape;margin:10mm}
  html{scroll-padding-top:0}
  body{font-size:12px;line-height:1.45}
  .toc,.noprint,.hero .meta,dialog,#sentinel,.missing{display:none !important}
  .wrap{max-width:none;padding:0}
  .sec{padding:14px 0 6px}
  .sec h2{font-size:19px}
  .sec h2 .no{width:24px;height:24px;font-size:13px}
  h3{font-size:15px;margin:14px 0 6px}
  .hero{padding:0 0 10px}
  .hero h1{font-size:24px}
  .kpi{padding:10px}
  .k-value{font-size:30px}
  .k-frac{font-size:16px}
  .k-sub{font-size:15px}
  .k-label,.k-unit,.note,.tbl,.lead,.fig figcaption,.mute,small,.tag,.f-note{font-size:11px}
  .cv{display:none !important}
  .cv.xl{display:block !important}
  .tbl td,.tbl th{padding:4px 6px}
  .tbl tr,.kpi,.fig,.fail,.form,.photo{break-inside:avoid}
  .gallery{grid-template-columns:repeat(3,1fr)}
  .grid{grid-template-columns:repeat(4,1fr)}
  .card .thumb img{max-width:none}
  a{color:inherit;text-decoration:none}
}
"""

JS = r"""
(function () {
  "use strict";
  var PAGE = @@PAGE@@;
  var block = document.getElementById("sample-data");
  var metaEl = document.getElementById("sample-meta");
  var grid = document.getElementById("grid");
  var dialog = document.getElementById("detail");
  var body = document.getElementById("detail-body");
  var statusEl = document.getElementById("status");
  var STAGE_NAMES = ["找行", "识别", "约束解码", "求解", "合计"];
  var meta, data = null, hay = [], view = [], shown = 0, ready = false, current = -1, timer = 0;

  function $(id) { return document.getElementById(id); }
  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) { node.className = cls; }
    if (text !== undefined && text !== null) { node.textContent = String(text); }
    return node;
  }
  function fmt(n) { return String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ","); }
  function norm(s) {
    return String(s || "").toLowerCase().replace(/\s+/g, "").replace(/×/g, "*").replace(/÷/g, "/")
      .replace(/−/g, "-").replace(/（/g, "(").replace(/）/g, ")");
  }
  function haystack(rec) {
    var read = rec[6].map(function (line) { return line.map(function (t) { return t[1]; }).join(""); }).join(" ");
    return norm([rec[4], rec[5], read, rec[7], rec[8], rec[12], meta.sets[rec[0]], meta.tpls[rec[2]]].join(" "));
  }
  function picture(src, alt, cls, width, height) {
    var image = el("img", cls);
    if (!src) { return el("span", "thumb none", "（缺少图片）"); }
    image.src = src;
    image.alt = alt;
    image.width = width;
    image.height = height || 200;
    image.decoding = "async";
    return image;
  }
  function tokenLine(parent, tokens) {
    var line = el("div", "eq");
    tokens.forEach(function (t) {
      var span;
      if (t[0] === 0) {
        span = el("span", "", t[1]);
      } else if (t[0] === 1) {
        span = el("span", "tk ch", t[1]);
        span.title = t[2] ? "写的是 " + t[2] : "多出的字符";
        if (t[2]) { span.appendChild(el("sup", "", t[2])); }
      } else {
        span = el("span", "tk del", "‹" + t[2] + "›");
        span.title = "漏读 " + t[2];
      }
      line.appendChild(span);
    });
    parent.appendChild(line);
  }
  function textLines(parent, text, cls) {
    String(text || "").split("\n").forEach(function (line) { parent.appendChild(el("div", "eq " + (cls || ""), line)); });
  }

  /* ---- filtering and lazy rendering */
  function state() {
    var ok = document.querySelector('input[name="f-ok"]:checked');
    return { set: $("f-set").value, kind: $("f-kind").value, tpl: $("f-template").value, ok: ok ? ok.value : "", q: $("f-search").value };
  }
  function apply() {
    var s = state(), terms = s.q.trim().toLowerCase().split(/\s+/).map(norm).filter(Boolean), i, k, r, keep;
    view = [];
    for (i = 0; i < data.length; i++) {
      r = data[i];
      if (s.set !== "" && r[0] !== Number(s.set)) { continue; }
      if (s.kind !== "" && r[1] !== Number(s.kind)) { continue; }
      if (s.tpl !== "" && r[2] !== Number(s.tpl)) { continue; }
      if (s.ok === "ok" && r[3] !== 1) { continue; }
      if (s.ok === "bad" && r[3] !== 0) { continue; }
      keep = true;
      for (k = 0; k < terms.length; k++) { if (hay[i].indexOf(terms[k]) < 0) { keep = false; break; } }
      if (keep) { view.push(i); }
    }
    grid.textContent = "";
    shown = 0;
    closeDetail();
    more();
  }
  function more() {
    var end = Math.min(view.length, shown + PAGE), frag = document.createDocumentFragment();
    for (; shown < end; shown++) { frag.appendChild(card(data[view[shown]], shown)); }
    grid.appendChild(frag);
    update();
  }
  function renderAll() { while (shown < view.length) { more(); } }
  function update() {
    statusEl.textContent = "共 " + fmt(data.length) + " 页，筛选后 " + fmt(view.length) + " 页，已显示 " + fmt(Math.min(shown, view.length)) + " 页";
    if (!view.length) { statusEl.textContent += "：没有符合条件的样本"; }
    else if (view.length > shown) { statusEl.textContent += "，向下滚动继续加载"; }
    $("more").disabled = shown >= view.length;
    $("all").disabled = shown >= view.length;
  }
  function card(rec, index) {
    var b = el("button", "card " + (rec[3] ? "ok" : "bad")), foot = el("span", "foot"), row, eqs;
    b.type = "button";
    b.setAttribute("data-i", index);
    b.setAttribute("data-id", rec[4]);
    b.setAttribute("data-set", meta.sets[rec[0]]);
    b.setAttribute("aria-haspopup", "dialog");
    b.appendChild(picture(rec[11], "手写：" + rec[5].split("\n").join("，"), "thumb", 600, rec[14]));
    row = el("span", "row");
    row.appendChild(el("span", "lab", "写的"));
    eqs = el("span", "eqs");
    textLines(eqs, rec[5]);
    row.appendChild(eqs);
    row.appendChild(el("span", "verdict", rec[3] ? "✓ 解对" : "✗ 解错"));
    foot.appendChild(row);
    row = el("span", "row");
    row.appendChild(el("span", "lab", "读成"));
    eqs = el("span", "eqs");
    if (rec[6].length) { rec[6].forEach(function (tokens) { tokenLine(eqs, tokens); }); }
    else { eqs.appendChild(el("div", "eq mute", "（没有找到算式）")); }
    row.appendChild(eqs);
    foot.appendChild(row);
    row = el("span", "row");
    row.appendChild(el("span", "lab", rec[3] ? "答案" : "得到"));
    eqs = el("span", "eqs");
    textLines(eqs, rec[3] ? rec[7] : rec[8], rec[3] ? "" : "bad");
    if (!rec[3]) { textLines(eqs, "应为 " + rec[7], "mute"); }
    row.appendChild(eqs);
    foot.appendChild(row);
    b.appendChild(foot);
    return b;
  }

  /* ---- the detail dialog */
  function row(dl, name, fill) { var dt = el("dt", "", name), dd = el("dd"); fill(dd); dl.appendChild(dt); dl.appendChild(dd); }
  function openDetail(pos) {
    var rec = data[view[pos]], dl, ms;
    current = pos;
    body.textContent = "";
    $("detail-title").textContent = meta.sets[rec[0]] + " · " + rec[4] + " · " + (rec[3] ? "解对" : "解错");
    if (rec[11]) { body.appendChild(picture(rec[11], "手写：" + rec[5].split("\n").join("，"), "d-img", 600, rec[14])); }
    dl = el("dl", "d-grid");
    row(dl, "实际写的", function (dd) { textLines(dd, rec[5]); });
    row(dl, "识别成", function (dd) { rec[6].forEach(function (tokens) { tokenLine(dd, tokens); }); });
    row(dl, "模型原始输出", function (dd) { textLines(dd, rec[12]); });
    row(dl, "识别置信度", function (dd) { dd.appendChild(document.createTextNode(rec[13] || "–")); });
    row(dl, rec[3] ? "答案" : "得到", function (dd) { textLines(dd, rec[3] ? rec[7] : rec[8], rec[3] ? "good" : "bad"); });
    if (!rec[3]) {
      row(dl, "应为", function (dd) { textLines(dd, rec[7]); });
      row(dl, "错误原因", function (dd) { dd.appendChild(document.createTextNode(rec[9] >= 0 ? meta.causes[rec[9]] : "–")); });
    }
    body.appendChild(dl);
    ms = el("div", "d-ms");
    STAGE_NAMES.forEach(function (name, i) {
      ms.appendChild(document.createTextNode(name + " "));
      ms.appendChild(el("b", "", rec[10][i] === null ? "–" : rec[10][i] + " ms"));
    });
    body.appendChild(ms);
    body.appendChild(el("p", "mute", "题型 " + meta.tpls[rec[2]] + " · " + meta.kinds[rec[1] + 1] + " · " + (rec[15] ? "模拟拍照的页面" : "只带轻微倾斜的页面")));
    $("detail-pos").textContent = (pos + 1) + " / " + view.length;
    $("detail-prev").disabled = pos <= 0;
    $("detail-next").disabled = pos >= view.length - 1;
    if (!dialog.open) {
      if (typeof dialog.showModal === "function") { dialog.showModal(); } else { dialog.setAttribute("open", ""); }
    }
  }
  function closeDetail() {
    if (dialog.open) { dialog.close(); }
    current = -1;
  }

  /* ---- wiring, done once when the browser is first needed */
  function init() {
    var kinds, tpls, k;
    if (ready || !block || !metaEl) { return; }
    ready = true;
    meta = JSON.parse(metaEl.textContent);
    data = JSON.parse(block.textContent);
    kinds = $("f-kind");
    tpls = $("f-template");
    for (k = 1; k < meta.kinds.length; k++) { kinds.add(new Option(meta.kinds[k] + "（" + meta.kind_count[k] + "）", String(k - 1))); }
    for (k = 0; k < meta.tpls.length; k++) { tpls.add(new Option(meta.tpls[k] + "（" + meta.tpl_count[k] + "）", String(k))); }
    for (k = 0; k < data.length; k++) { hay.push(haystack(data[k])); }
    ["f-set", "f-kind", "f-template"].forEach(function (id) { $(id).addEventListener("change", apply); });
    Array.prototype.forEach.call(document.querySelectorAll('input[name="f-ok"]'), function (r) { r.addEventListener("change", apply); });
    $("f-search").addEventListener("input", function () { clearTimeout(timer); timer = setTimeout(apply, 160); });
    $("f-reset").addEventListener("click", function () {
      $("f-set").value = "";
      $("f-kind").value = "";
      $("f-template").value = "";
      document.querySelector('input[name="f-ok"][value=""]').checked = true;
      $("f-search").value = "";
      apply();
    });
    $("more").addEventListener("click", more);
    $("all").addEventListener("click", renderAll);
    grid.addEventListener("click", function (e) {
      var c = e.target && e.target.closest ? e.target.closest(".card") : null;
      if (c) { openDetail(Number(c.getAttribute("data-i"))); }
    });
    $("detail-close").addEventListener("click", closeDetail);
    $("detail-prev").addEventListener("click", function () { if (current > 0) { openDetail(current - 1); } });
    $("detail-next").addEventListener("click", function () { if (current < view.length - 1) { openDetail(current + 1); } });
    dialog.addEventListener("click", function (e) { if (e.target === dialog) { closeDetail(); } });
    dialog.addEventListener("keydown", function (e) {
      if (e.key === "ArrowLeft" && current > 0) { openDetail(current - 1); }
      else if (e.key === "ArrowRight" && current < view.length - 1) { openDetail(current + 1); }
    });
    apply();
  }
  document.addEventListener("click", function (e) {
    var a = e.target && e.target.closest ? e.target.closest("[data-open]") : null, parts, section;
    if (!a) { return; }
    e.preventDefault();
    parts = a.getAttribute("data-open").split(":");
    init();
    $("f-set").value = String(Math.max(0, meta.sets.indexOf(parts[0])));
    $("f-kind").value = "";
    $("f-template").value = "";
    document.querySelector('input[name="f-ok"][value=""]').checked = true;
    $("f-search").value = parts[1];
    apply();
    section = document.getElementById("samples");
    if (section && section.scrollIntoView) { section.scrollIntoView(); }
    if (view.length) { openDetail(0); }
  });
  if (block && "IntersectionObserver" in window) {
    new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) { if (entry.isIntersecting) { init(); } });
    }, { rootMargin: "500px" }).observe(document.getElementById("samples"));
    new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) { if (entry.isIntersecting && ready && shown < view.length) { more(); } });
    }, { rootMargin: "700px" }).observe($("sentinel"));
  }
  window.addEventListener("beforeprint", function () { init(); renderAll(); });

  /* ---- table of contents: mark the section being read */
  (function () {
    var links = Array.prototype.slice.call(document.querySelectorAll(".toc a")), ticking = false;
    var targets = links.map(function (a) { return document.getElementById(a.getAttribute("href").slice(1)); });
    function mark() {
      var y = window.scrollY + 140, index = 0, i;
      for (i = 0; i < targets.length; i++) { if (targets[i] && targets[i].offsetTop <= y) { index = i; } }
      links.forEach(function (a, i) { a.classList.toggle("active", i === index); });
      ticking = false;
    }
    window.addEventListener("scroll", function () {
      if (!ticking) { ticking = true; requestAnimationFrame(mark); }
    }, { passive: true });
    mark();
  }());
}());
"""

TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'; font-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'">
<meta name="referrer" content="no-referrer">
<meta name="color-scheme" content="light">
<title>@@TITLE@@</title>
<style>
@@CSS@@
</style>
</head>
<body>
@@HATCH@@
<header class="hero"><div class="wrap">
<p class="eyebrow">PaperMind · 手写算式识别 · 科研汇报数据页</p>
<h1>手写算式的识别与求解：<br class="noprint">真实手写页、读数稳定性与测试数据</h1>
<p class="lede">@@LEDE@@</p>
<p class="meta">页面生成于 @@GENERATED@@ · 页面里的每个数字都由 <code>tools/eq_report.py</code> 从结果文件读取 · 本页不访问网络</p>
</div></header>
<nav class="toc" aria-label="目录"><ul>@@TOC@@</ul></nav>
<main class="wrap">
@@SECTIONS@@
</main>
<footer class="wrap"><p class="meta">数据文件的清单与读取状态见第 13 节。@@SIZE@@</p></footer>
<script type="application/json" id="report-numbers">@@NUMBERS@@</script>
<script>
@@JS@@
</script>
</body>
</html>
"""


def hero_real(C):
    """The opening sentence: the two recognisers on the user's own page, and what the optional vote changed."""
    real = C.get("real")
    if not isinstance(real, dict) or not isinstance(real.get("photo"), dict):
        return ""
    lines = [line for line in real["photo"].get("lines") or [] if isinstance(line, dict)]
    cases = [case for case in real.get("cases") or [] if isinstance(case, dict)]
    if not lines or not cases:
        return ""
    old = real["photo"].get("old_exact")
    old = sum(1 for line in lines if line.get("old_exact")) if old is None else old
    new = real["photo"].get("new_exact")
    new = sum(1 for line in lines if line.get("new_exact")) if new is None else new
    solved = real.get("cases_solved")
    solved = sum(1 for case in cases if case.get("solved")) if solved is None else solved
    text = "用户自己手写的一页（%s 行、%s 道题）上，上一版识别模型只读对 %s 行；换成公式模型后读对 %s 行，%s 道题里解对 %s 道。" % (
        NUM.span("real_lines", fmt_int(len(lines))),
        NUM.span("real_cases", fmt_int(len(cases))),
        NUM.span("real_old_lines", fmt_int(old)),
        NUM.span("real_new_lines", fmt_int(new)),
        NUM.span("real_cases", fmt_int(len(cases))),
        NUM.span("real_solved", fmt_int(solved)),
    )
    stability = [row for row in real.get("stability") or [] if isinstance(row, dict)]
    if stability:
        wrong = [row for row in stability if int(row.get("frame_right") or 0) != (int(row.get("frames") or 0) or int(row.get("frame_right") or 1))]
        moved = sum(int(row.get("frame_changes") or 0) for row in stability if row not in wrong)
        cap_ok = sum(1 for row in stability if row.get("capture_ok"))
        cap_right = sum(1 for row in stability if row.get("capture_ok") and row.get("capture_right"))
        text += "在晃动的相机画面上，默认的逐帧直读让 %s 道题里的 %s 道题帧帧读对%s；定格 %s 次，%s 次正确。" % (
            NUM.span("stab_pages", fmt_int(len(stability))),
            NUM.span("stab_all_right", fmt_int(len(stability) - len(wrong))),
            "，答案在帧间变了 %s 次" % NUM.span("stab_moved", fmt_int(moved)) if moved else "",
            NUM.span("stab_capture_ok", fmt_int(cap_ok)),
            NUM.span("stab_capture_right", fmt_int(cap_right)),
        )
        if wrong:
            text += "其余 %s 道是每一帧都读成同一个错题，见第 2 节。" % NUM.span("stab_wrong", fmt_int(len(wrong)))
    return text


def build(C):
    """The whole page as one string."""
    NUM.values.clear()
    b2 = C["live"].get("bench2_pad")
    synthetic = "方程识别的端到端结果文件不存在，下面的数字来自还能读到的文件。"
    if live_ready(b2):
        acc, causes = b2["accuracy"], b2.get("wrong_causes") or {}
        top = max(causes, key=causes.get) if causes else None
        synthetic = "保留集 bench2 的 %s 页里 %s 页（%s）整页解对，每页中位 %s ms；解错的 %s 页里最多的原因是“%s”（%s 页）。" % (
            NUM.span("lede_pages", fmt_int(acc["pages"])),
            NUM.span("lede_solved", fmt_int(acc["solved"])),
            NUM.span("lede_acc", pctf(acc.get("accuracy"))),
            NUM.span("lede_ms", fmt_ms(get(b2, "latency_ms", "total", "median"))),
            NUM.span("lede_wrong", fmt_int(acc["pages"] - acc["solved"])),
            esc(top) if top else "–",
            NUM.span("lede_top", fmt_int(causes.get(top))) if top else "–",
        )
    if C["decode"].get("probe"):
        stages = [decode_stage(C["decode"]["probe"], "PaddleOCR en", suffix) for suffix, _ in DECODE_STAGES]
        if all(stages):
            synthetic += "在第一版样本上，约束解码和整页一致性把关把 PaddleOCR 的解对页数从 %s 提到 %s（probe 300 页）。" % (
                NUM.span("lede_stage0", fmt_int(stages[0]["solved"])),
                NUM.span("lede_stage3", fmt_int(stages[-1]["solved"])),
            )
    real = hero_real(C)
    lede = real or synthetic
    if real and live_ready(b2):
        acc = b2["accuracy"]
        lede += "后面合成页上的 %s（保留集 bench2，%s / %s 页）是上一版识别模型在生成页面上的基准成绩，不是真实手写上的表现。" % (
            NUM.span("lede_acc", pctf(acc.get("accuracy"))),
            NUM.span("lede_solved", fmt_int(acc["solved"])),
            NUM.span("lede_pages", fmt_int(acc["pages"])),
        )
    n_templates = len(get(b2, "accuracy", "by_template") or {})
    lead_real, body_real = sec_real(C)
    lead_steady, body_steady = sec_steady(C)
    sections = [
        section(1, "real", "真实手写页：换成公式模型之后", lead_real, body_real),
        section(2, "steady", "找行、逐帧读数与定格", lead_steady, body_steady),
        section(3, "summary", "合成页基准（上一版识别模型）", synthetic, sec_summary(C)),
        section(
            4, "capability", "能力范围：%d 种题型" % n_templates if n_templates else "能力范围",
            "每页一道一元一次方程、一道函数求值（定义行加查询行）或一道算术批改，共这些题型。下表按保留集上的解对率从低到高排列，每种题型配一页真实样例。",
            sec_capability(C),
        ),
        section(5, "bykind", "按类别", "三类任务在 probe2 与保留集 bench2 上的整页解对率。", sec_bykind(C)),
        section(
            6, "method", "方法带来的提升",
            "同一批样本上逐阶段比较：文字纠错、文法约束解码、整页一致性各多解对多少页；再看识别前给行图留白在保留集上的提升。",
            sec_method(C),
        ),
        section(
            7, "models", "模型选型",
            "在同一批单行手写图上比较候选识别模型：原始输出整行读对的比例、各自最好的后处理、每行耗时。",
            sec_models(C),
        ),
        section(8, "latency", "延迟分解", "一页从读入到给出答案，时间花在找行、识别（含约束解码）还是求解上。", sec_latency(C)),
        section(9, "errors", "错误分析", "保留集上解错的页按原因分、按去向分，并看一批真实的错例。", sec_errors(C)),
        section(10, "query", "查询行写法", "函数求值时第二行怎么写：不需要问号，各种写法的解对率。", sec_query(C)),
        section(
            11, "legacy", "原来的简单算术",
            "原项目的功能：拍下纸上的四则算式，计算或批改。这里列出它公布的测试数字和真实 UnitV2 上的耗时，以及本机复现和随包样图的识别结果。",
            sec_legacy(C),
        ),
    ]
    records, meta = sample_data(C)
    C["sample_count"] = len(records)
    sections.append(sec_samples(C))
    sections.append(section(13, "provenance", "数据来源与局限", "笔迹从哪里来、四个样本集各是什么、哪些没有测到。", sec_provenance(C)))
    toc = "".join('<li><a href="#%s">%s</a></li>' % (sid, esc(title)) for sid, title in TOC)
    numbers = json.dumps(NUM.values, ensure_ascii=False, separators=(",", ":"))
    page = (
        TEMPLATE.replace("@@TITLE@@", "PaperMind 手写算式识别 · 测试数据页")
        .replace("@@LEDE@@", lede)
        .replace("@@GENERATED@@", esc(C["generated"]))
        .replace("@@TOC@@", toc)
        .replace("@@SECTIONS@@", "".join(sections))
        .replace("@@NUMBERS@@", numbers.replace("<", "\\u003c").replace("&", "\\u0026"))
        .replace("@@CSS@@", CSS.strip())
        .replace("@@JS@@", JS.strip().replace("@@PAGE@@", str(PAGE_SIZE)))
        .replace("@@HATCH@@", HATCH)
        .replace("@@SIZE@@", "@@SIZE@@")
    )
    size = len(page.encode("utf8")) + 24
    page = page.replace("@@SIZE@@", "页面大小约 %.1f MB。" % (size / 1e6))
    return page


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(REPO / "output" / "equations-report.html"), help="输出的 html 文件")
    parser.add_argument("--unit-tests", type=int, default=None, metavar="N", help="单独运行单元测试得到的通过项数，写进页面；不给则写“未运行”")
    parser.add_argument("--root", default=None, help="数据根目录（默认仓库根目录；用来检查缺文件时的降级显示）")
    parser.add_argument("--no-photos", action="store_true", help="不运行原项目的识别器读随包样图")
    args = parser.parse_args(argv)
    cv2.setNumThreads(2)
    started = time.time()
    src = Sources(args.root or REPO)
    data = collect(src, args)
    page = build(data)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf8")
    thumbs = [value for value in data["thumbs"].values() if value]
    print(
        "wrote %s: %.2f MB, %d sample pages with %d thumbnails, %d numbers, %d input file(s) not read, %.1f s"
        % (out, out.stat().st_size / 1e6, data.get("sample_count", 0), len(thumbs), len(NUM.values), len(src.missing), time.time() - started)
    )
    for rel in src.missing:
        print("  not read: %s" % rel)
    return 0


if __name__ == "__main__":
    sys.exit(main())


