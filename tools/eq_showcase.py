#!/usr/bin/env python3
"""The showcase page: the results as slides for a talk, with a canned demonstration.

    .venv/bin/python tools/eq_showcase.py [--out output/equations-showcase.html] [--unit-tests N]

Writes one self-contained page (no network): thirteen slides flipped with the arrow keys, each with
one picture and its numbers. The demonstration replays recorded readings step by step (lines
located, lines read, solved) for the synthetic test pages of bench2 and for the user's own test
page. Nothing in it is live and nothing is a camera frame (those are never saved): the frames
shown are made by the camera simulation from the test page. The live demonstration is the /demo
page; the detailed statistics are /report/data (tools/eq_report.py).

Every number the page shows is read from the result files and registered under a key in a JSON
block; tests/equations_showcase_smoke.py compares them. The readings of the user's page, the
camera-simulation frames and the line-location pair are recorded once for this page under
local/qa/showcase by tools/eq_showcase_data.py (the user's page is used to test only).

On a screen from 1000 px wide each slide is exactly one screen (the demonstration keeps its three
steps down to a 600-pixel-high window: its tabs and buttons sit in the title row); on a phone the
slides follow one another and scroll.
"""

import argparse
import base64
import datetime
import json
import random
import re
import statistics
import sys
from pathlib import Path

import cv2

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
import eq_report as R  # noqa: E402  (the detailed page: its loaders and its number registry)

SHOW = "local/qa/showcase"  # recorded readings and simulated frames for this page
SHOW_FILES = ("cases.json", "frames.json", "locate.json", "photo_lines.json")
PICK_COUNT, PICK_SEED = 120, 20261224  # the pages of bench2 the audience can draw from
MODEL_OCR = "文字识别模型 PP-OCRv5 + 文法约束解码"
MODEL_FORMULA = "手写公式模型 PP-FormulaNet_plus-S"
KIND_CN = {"equation": "方程", "function": "函数", "arithmetic": "算术批改"}
SUPER = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
try:
    from papermind.equations import pipeline, solver
except Exception:  # noqa: BLE001 - without the solver a page simply shows no steps
    pipeline = solver = None


def n(key, text):
    return R.NUM.span(key, text)


def pretty(text):
    """A line as it is written: x^2 as x², * / - as × ÷ −."""
    return re.sub(r"\^(-?\d+)", lambda match: match.group(1).translate(SUPER), str(text or "")).replace("*", "×").replace("/", "÷").replace("-", "−")


# ------------------------------------------------------------------ pictures
def read(rel):
    path = R.REPO / rel
    return cv2.imread(str(path), cv2.IMREAD_COLOR) if path.is_file() else None


def jpeg_uri(image, width, quality=72):
    """The image no wider than `width`, as a JPEG data URI with its size; None without an image."""
    if image is None:
        return None
    scale = min(1.0, width / float(image.shape[1]))
    size = (max(1, int(round(image.shape[1] * scale))), max(1, int(round(image.shape[0] * scale))))
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return {"src": "data:image/jpeg;base64," + base64.b64encode(buffer).decode("ascii"), "w": size[0], "h": size[1]} if ok else None


def file_uri(rel, width, quality=76):
    return jpeg_uri(read(rel), width, quality)


def window(shape, boxes, pad=0.6):
    """(x, y, w, h) of the page around the union of its line boxes, with a margin."""
    height, width = shape[:2]
    if not boxes:
        return int(width * 0.2), int(height * 0.25), int(width * 0.6), int(height * 0.5)
    x0, x1 = min(b[0] for b in boxes) * width, max(b[0] + b[2] for b in boxes) * width
    y0, y1 = min(b[1] for b in boxes) * height, max(b[1] + b[3] for b in boxes) * height
    margin = pad * (y1 - y0)
    left, top = max(0, int(x0 - 1.4 * margin)), max(0, int(y0 - margin))
    return left, top, min(width, int(x1 + 1.4 * margin) + 1) - left, min(height, int(y1 + margin) + 1) - top


def solve(texts):
    """(steps, display, answer) of lines as they were read, in the spelling of the live page."""
    if solver is None or not texts:
        return [], "", ""
    try:
        page = solver.solve_page(list(texts))
    except Exception:  # noqa: BLE001 - a page that cannot be solved shows no steps
        return [], "", ""
    steps = [str(step) for step in page.get("steps") or []]
    display = pipeline.answer_text(page.get("solution"), page.get("kind"), steps) if pipeline else ""
    answer = pipeline.canonical_answer(page.get("solution"), page.get("kind")) if pipeline else ""
    return steps, display or str(page.get("issue") or ""), answer


# ------------------------------------------------------------------ records: what the demonstration replays
def synthetic(C, report, folder, wanted, page_w, crop_w=None, quality=70):
    """Test pages as the demonstration needs them: the page around its lines with its line boxes,
    each line's crop and recorded reading, the solution of the lines as read, the stage times.
    `report` names the result file (bench2_pad: the run with crop padding, the default), `folder`
    the sample set the images are in."""
    manifest = {sample.get("id"): sample for sample in R.get(C, "manifests", folder, "samples") or []}
    out = []
    for page in R.get(C, "live", report, "pages") or []:
        if page.get("id") not in wanted:
            continue
        image = read("local/equations/%s/%s" % (folder, page.get("file")))
        if image is None:
            continue
        height, width = image.shape[:2]
        boxes = [line["box"] for line in page.get("lines") or [] if line.get("box")]
        left, top, w, h = window(image.shape, boxes)
        lines = []
        for index, line in enumerate(page.get("lines") or []):
            crops = (manifest.get(page["id"]) or {}).get("crops") or []
            crop = read("local/equations/%s/%s" % (folder, crops[index])) if crop_w and index < len(crops) else None
            lines.append(
                {
                    "text": line.get("normalized") or line.get("text") or "",
                    "score": line.get("score"),
                    "ms": line.get("ms"),
                    "repaired": bool(line.get("repaired")),
                    "repair": line.get("repair") or "",
                    "crop": jpeg_uri(crop, crop_w, 80) if crop is not None else None,
                }
            )
        steps, display, answer = solve([line["text"] for line in lines])
        timing = page.get("ms") or {}
        out.append(
            {
                "id": page["id"],
                "set": folder,
                "kind": page.get("kind"),
                "template": page.get("template"),
                "model": "ocr",
                "page": jpeg_uri(image[top : top + h, left : left + w], page_w, quality),
                # the boxes as fractions of the page shown (the window starts at left, top)
                "boxes": [[(b[0] * width - left) / float(w), (b[1] * height - top) / float(h), b[2] * width / float(w), b[3] * height / float(h)] for b in boxes],
                "lines": lines,
                "truth": [str(text) for text in page.get("truth") or []],
                "read": [line["text"] for line in lines],
                "answer": answer,
                "display": display or str(page.get("got") or ""),
                "steps": steps,
                "ok": bool(page.get("ok")),
                "issue": str(page.get("issue") or ""),
                "cause": "" if page.get("ok") else R.cause(page, C["normalize"]),
                "ms": {key: timing.get(key) for key in ("locate", "ocr", "decode", "solve", "total")},
            }
        )
    return out


def real_records(C):
    """The user's four problems as recorded under local/qa/showcase: the formula model's readings."""
    out = []
    for case in R.get(C, "show", "cases", "cases") or []:
        if not isinstance(case, dict):
            continue
        lines = [
            {
                "text": line.get("text") or "",
                "latex": line.get("latex") or "",
                "ms": line.get("ms"),
                "repaired": bool(line.get("repaired")),
                "repair": line.get("note") or "",
                "crop": file_uri("%s/%s" % (SHOW, line.get("crop")), 460, 82),
            }
            for line in case.get("lines") or []
        ]
        timing = case.get("timing") or {}
        out.append(
            {
                "id": case.get("id"),
                "set": "real",
                "kind": case.get("kind"),
                "template": case.get("note"),
                "model": "formula",
                "page": file_uri("%s/%s" % (SHOW, case.get("page")), 960, 84),
                "boxes": [list(line.get("box") or []) for line in case.get("lines") or []],
                "lines": lines,
                "truth": list(case.get("truth") or []),
                "read": list(case.get("read") or []),
                "answer": case.get("answer") or "",
                "display": case.get("display") or "",
                "steps": [str(step) for step in case.get("steps") or []],
                "ok": bool(case.get("solved")),
                "issue": case.get("issue") or "",
                "cause": "" if case.get("solved") else "题目读错了",
                "expected": case.get("expected") or "",
                "ms": {key: timing.get(key) for key in ("locate", "ocr", "decode", "solve", "total")},
            }
        )
    return out


# ------------------------------------------------------------------ small pieces of page
def kpi(value, label, note="", tone=""):
    return '<div class="kpi"><b class="%s">%s</b><span>%s</span>%s</div>' % (tone, value, label, "<small>%s</small>" % note if note else "")


def figure(picture, caption, cls="", extra=""):
    if not picture:
        return '<figure class="fig %s"><div class="noimg">（缺少图片）</div><figcaption>%s</figcaption></figure>' % (cls, caption)
    return '<figure class="fig %s"><div class="shot"><img src="%s" width="%d" height="%d" alt="">%s</div><figcaption>%s</figcaption></figure>' % (
        cls,
        picture["src"],
        picture["w"],
        picture["h"],
        extra,
        caption,
    )


def svg_boxes(boxes, picture, cls=""):
    return '<svg class="boxes static" viewBox="0 0 %d %d" preserveAspectRatio="none" aria-hidden="true">%s</svg>' % (
        picture["w"],
        picture["h"],
        "".join(
            '<rect class="%s" x="%.2f" y="%.2f" width="%.2f" height="%.2f"/>' % (cls, b[0] * picture["w"], b[1] * picture["h"], b[2] * picture["w"], b[3] * picture["h"])
            for b in boxes
        ),
    )


def bars(rows, label_w=150, title=""):
    """Horizontal bars: rows of (label, 0..100, value text)."""
    width, row = 640, 44
    x0, x1 = label_w + 12, width - 150
    parts = ['<svg class="chart" viewBox="0 0 %d %d" role="img" aria-label="%s">' % (width, row * len(rows) + 6, R.esc(title))]
    for index, (label, value, text) in enumerate(rows):
        y = index * row + 8
        parts.append('<text class="c-lab" x="%d" y="%d">%s</text>' % (x0 - 12, y + 19, R.esc(label)))
        parts.append('<rect class="c-track" x="%d" y="%d" width="%d" height="24" rx="5"/>' % (x0, y, x1 - x0))
        parts.append('<rect class="c-bar" x="%d" y="%d" width="%.1f" height="24" rx="5"/>' % (x0, y, max(3.0, (x1 - x0) * value / 100.0)))
        parts.append('<text class="c-val" x="%d" y="%d">%s</text>' % (width, y + 19, R.esc(text)))
    parts.append("</svg>")
    return "".join(parts)


def columns(values, labels, title=""):
    """Columns that grow stage by stage: the decoding stages of the first-generation set."""
    width, height = 640, 220
    base, top = 180, 38
    slot = (width - 40) / float(len(values))
    peak = float(max(values)) or 1.0
    parts = ['<svg class="chart" viewBox="0 0 %d %d" role="img" aria-label="%s">' % (width, height, R.esc(title))]
    for index, (value, label) in enumerate(zip(values, labels)):
        x, h = 20 + slot * index + slot * 0.2, (base - top) * value / peak
        parts.append('<rect class="c-col%s" x="%.1f" y="%.1f" width="%.1f" height="%.1f" rx="5"/>' % (" last" if index == len(values) - 1 else "", x, base - h, slot * 0.6, h))
        parts.append('<text class="c-num" x="%.1f" y="%.1f">%s</text>' % (x + slot * 0.3, base - h - 8, R.esc(R.fmt_int(value))))
        parts.append('<text class="c-cap" x="%.1f" y="%d">%s</text>' % (x + slot * 0.3, base + 20, R.esc(label)))
    parts.append("</svg>")
    return "".join(parts)


def slide(number, sid, title, lead, body, source="", cls="", tools=""):
    """One slide: number and name, title, lead sentence (with `tools` at its right end, if any),
    the body that takes the rest of the screen, and the line saying where the numbers come from."""
    head = (
        '<div class="lead-row"><p class="lead">%s</p>%s</div>' % (lead, tools) if tools else '<p class="lead">%s</p>' % lead
    )
    return (
        '<section class="slide %s" id="%s" data-title="%s" aria-label="%s">'
        '<div class="kicker"><span class="no">%02d</span><span>PaperMind</span></div><h2>%s</h2>%s'
        '<div class="body">%s</div><p class="source">%s</p></section>'
        % (cls, sid, R.esc(R.plain(title)), R.esc(R.plain(title)), number, title, head, body, source)
    )


def absent(text):
    return '<p class="missing">%s</p>' % text


def photo_lines(C):
    return [line for line in R.get(C, "real", "photo", "lines") or [] if isinstance(line, dict)]


def real_cases(C):
    return [case for case in R.get(C, "real", "cases") or [] if isinstance(case, dict)]


def stability_rows(C):
    return [row for row in R.get(C, "real", "stability") or [] if isinstance(row, dict)]


# ------------------------------------------------------------------ the slides
EXAMPLES = (  # the opening page: the lines of an example, how it is written
    (("3x+5=20",), "3x+5=20"),
    (("x^2+3x-5=7",), "x²+3x−5=7"),
    (("f(x)=2x+1", "f(3)="), "f(x)=2x+1，f(3)="),
    (("59+99=158",), "59+99=158"),
)


def slide_home(records):
    band = [rec["lines"][0]["crop"] for rec in records if rec["lines"] and rec["lines"][0].get("crop")]
    chips = "".join(
        '<div class="chip-big"><code>%s</code><b>%s</b></div>' % (R.esc(written), R.esc(re.sub(r"\s+", " ", display or "")))
        for lines, written in EXAMPLES
        for _, display, _ in [solve(list(lines))]
    )
    return (
        '<section class="slide cover" id="home" data-title="开场" aria-label="开场"><div class="cover-in">'
        '<p class="brand-line">PaperMind · AIoT 手写计算器</p>'
        "<h1>拍下手写的算式，<br>读出来，解出来</h1>"
        '<p class="sub">M5Stack UnitV2 取景，电脑识别并求解：一元一次方程、一元二次方程、函数求值、四则运算</p>'
        '<div class="chips">%s</div><div class="band">%s</div>'
        '<p class="keys">→ 或空格：下一步　·　←：上一页　·　F：全屏　·　右侧圆点：跳页</p>'
        "</div></section>"
        % (chips, "".join('<img src="%s" alt="">' % picture["src"] for picture in band[:10]))
    )


def slide_demo(records):
    if not records:
        return slide(2, "demo", "一张手写页，三步出答案", "先找到行，再逐行识别，最后求解。", absent("未运行：缺少合成测试页的结果文件，没有可以回放的读数。"))
    tabs = "".join(
        '<button class="tab" type="button" data-kind="%s">%s</button>' % (key, name)
        for key, name in (("all", "全部"), ("equation", "方程"), ("function", "函数"), ("arithmetic", "算术"), ("real", "真实手写"))
    )
    body = (
        '<div class="demo-main"><div class="fit" id="demo-fit"><div class="paper" id="demo-paper"><img id="demo-img" alt="手写的一页">'
        '<svg class="boxes" id="demo-boxes" preserveAspectRatio="none" aria-hidden="true"></svg></div></div>'
        '<div class="stages">'
        '<div class="stage" id="stage-1"><h3><i>1</i>找行<span class="meta" id="meta-locate"></span></h3><p class="plain" id="text-locate"></p></div>'
        '<div class="stage" id="stage-2"><h3><i>2</i>识别<span class="meta" id="meta-ocr"></span></h3><div class="read-lines" id="read-lines"></div></div>'
        '<div class="stage grow" id="stage-3"><h3><i>3</i>求解<span class="meta" id="meta-solve"></span></h3><div class="answer" id="demo-answer"></div>'
        '<ol class="steps" id="demo-steps"></ol></div>'
        "</div></div>"
        '<div class="strip" id="demo-strip" aria-label="选择一页"></div>'
    )
    # the tabs and buttons sit at the right end of the lead sentence: the page keeps its height
    tools = (
        '<div class="demo-tools"><div class="tabs" id="demo-tabs">%s</div>'
        '<button class="button primary" id="demo-play" type="button">↺ 重来</button>'
        '<button class="button" id="demo-next" type="button">下一题</button>'
        '<button class="button" id="demo-loop" type="button" aria-pressed="false">连播</button>'
        '<span class="hint" id="demo-hint">按 → 走下一步</span></div>' % tabs
    )
    source = "回放的是已经记录的读数，不是实时画面：先放用户手写的测试页（%s），再是合成测试页（保留集 bench2，%s）。实时演示在 /demo。" % (MODEL_FORMULA, MODEL_OCR)
    return slide(2, "demo", "一张手写页，三步出答案", "点一下或按 →：先找到行，再逐行识别，最后求解并写出步骤。", body, source, cls="demo", tools=tools)


def slide_real(C):
    lines, crops = photo_lines(C), R.get(C, "show", "photo_lines", "crops") or []
    cases = real_cases(C)
    if not lines or not crops or not cases:
        return slide(3, "real", "真实的手写：换成手写公式模型", "同一页手写，两个模型各读一遍。", absent("未运行：缺少 %s/real_results.json 或 %s/photo_lines.json。" % (R.REAL_ROOT, SHOW)))
    old = sum(1 for line in lines if line.get("old_exact"))
    new = sum(1 for line in lines if line.get("new_exact"))
    solved = sum(1 for case in cases if case.get("solved"))
    rows = ""
    for line, crop in zip(lines, crops):
        picture = file_uri("%s/%s" % (SHOW, crop), 300, 82)
        rows += (
            '<div class="vs"><div class="shot">%s</div><code class="%s">%s</code><span class="win">→</span><code class="%s">%s</code></div>'
            % (
                '<img src="%s" width="%d" height="%d" alt="手写的一行">' % (picture["src"], picture["w"], picture["h"]) if picture else "（缺少图片）",
                "new" if line.get("old_exact") else "old",
                R.esc(pretty(line.get("old") or "（没读出）")),
                "new" if line.get("new_exact") else "old",
                R.esc(pretty(line.get("new") or "（没读出）")),
            )
        )
    miss = next((case for case in cases if not case.get("solved")), None)
    note = (
        '<p class="note">没解对的一题：%s 读成了 %s：斜杠写得太短，被当成了 1。除号写成 ÷ 就能读对，见第 11 页。</p>'
        % (R.esc(pretty(" ".join(miss.get("truth") or []))), R.esc(pretty(" ".join(miss.get("read") or []))))
        if miss
        else ""
    )
    body = (
        '<div class="two real"><div class="versus">%s</div><div class="side"><div class="kpis one">%s%s%s</div>%s</div></div>'
        % (
            rows,
            kpi("%s / %s 行" % (n("sc_real_old", R.fmt_int(old)), n("sc_real_lines", R.fmt_int(len(lines)))), "上一版识别模型读对", MODEL_OCR, "plain"),
            kpi("%s / %s 行" % (n("sc_real_new", R.fmt_int(new)), n("sc_real_lines", R.fmt_int(len(lines)))), "手写公式模型读对", MODEL_FORMULA),
            kpi("%s / %s 题" % (n("sc_real_solved", R.fmt_int(solved)), n("sc_real_cases", R.fmt_int(len(cases)))), "四道题里解对", "乘方、小数、一元二次方程", "plain"),
            note,
        )
    )
    source = "用户自己手写的一页（手机拍照，%s 行、%s 道题），只用来测试：它说明这一页上错在哪里，不是准确率。" % (
        n("sc_real_lines", R.fmt_int(len(lines))),
        n("sc_real_cases", R.fmt_int(len(cases))),
    )
    return slide(3, "real", "真实的手写：换成手写公式模型", "同一页手写，两个模型各读一遍：旧模型把上标拉平、小数点丢掉，手写公式模型按公式来读。", body, source)


def slide_steady(C):
    frames = [row for row in R.get(C, "show", "frames", "frames") or [] if isinstance(row, dict)]
    stability = {row.get("id"): row for row in stability_rows(C)}
    if not frames or not stability:
        return slide(4, "steady", "晃动的画面，答案不变", "每一帧都直接识别、直接显示。", absent("未运行：缺少 %s/frames.json 或 %s/real_results.json。" % (SHOW, R.REAL_ROOT)))
    rows = ""
    for row in frames:
        stats = stability.get(row.get("id")) or {}
        pictures = "".join(
            '<img src="%s" style="animation-delay:%.2fs" alt="相机模拟的一帧">' % (picture["src"], index * 0.27)
            for index, picture in enumerate(file_uri("%s/%s" % (SHOW, frame.get("file")), 260, 74) for frame in row.get("frames") or [])
            if picture
        )
        rows += (
            '<div class="film%s"><div class="thumb"><img src="%s" alt="手写的题目"></div><div class="frames">%s</div>'
            '<div class="verdict"><code>%s</code><small>整组 %s 帧里 %s 帧读对</small></div></div>'
            % (
                " miss" if not int(stats.get("frame_right") or 0) else "",
                file_uri("%s/cases/%s.jpg" % (SHOW, row.get("id")), 300, 80)["src"],
                pictures,
                R.esc(row.get("display") or ""),
                n("sc_stab_frames", R.fmt_int(stats.get("frames") or 0)),
                n("sc_film_%s_right" % row.get("id"), R.fmt_int(stats.get("frame_right") or 0)),
            )
        )
    changes = sum(int(row.get("answer_changes") or 0) + int(row.get("frame_changes") or 0) for row in stability.values())
    still = sum(1 for row in stability.values() if row.get("frame_right") == (row.get("frames") or row.get("frame_right")))
    times = [frame.get("ms") or 0 for row in frames for frame in row.get("frames") or []]
    body = (
        '<div class="films">%s</div><div class="kpis three">%s%s%s</div>'
        % (
            rows,
            kpi("%s / %s 题" % (n("sc_stab_still", R.fmt_int(still)), n("sc_stab_pages", R.fmt_int(len(stability)))), "帧帧读对的题", "每题连续读 %s 帧" % n("sc_stab_frames", R.fmt_int(next((row.get("frames") for row in stability.values() if row.get("frames")), 0)))),
            kpi(n("sc_stab_changes", R.fmt_int(changes)), "答案或显示在帧间变化的次数", "没有用滤波或投票"),
            kpi("%s ms" % n("sc_stab_ms", "%.0f" % statistics.median(times)), "每帧用时（中位）", MODEL_FORMULA),
        )
    )
    source = "画面由用户的四道题经相机模拟得到（调暗、虚化、加噪点、JPEG 压缩），逐帧用手写公式模型读；不是相机拍到的帧。详细数据在 /report/data。"
    return slide(4, "steady", "晃动的画面，答案不变", "每一帧都直接识别、直接显示，不靠滤波或投票。", body, source)


def slide_locate(C):
    locate = C["show"].get("locate") if isinstance(C["show"].get("locate"), dict) else None
    table = R.get(C, "real", "locate") or {}
    if not locate or not table:
        return slide(5, "locate", "画面发暗、有阴影，也能找到行", "先把纸面的光照压平，再找行。", absent("未运行：缺少 %s/locate.json 或 real_results.json。" % SHOW))
    raw = file_uri("%s/locate/raw.jpg" % SHOW, 760, 84)
    flat = file_uri("%s/locate/flat.jpg" % SHOW, 760, 84)
    good, poor = table.get("good") or {}, table.get("poor") or {}
    locating = [R.get(case, "timing", "locate") for case in R.get(C, "show", "cases", "cases") or [] if R.get(case, "timing", "locate")]
    body = (
        '<div class="pair">%s%s</div><div class="kpis three">'
        '<div class="kpi"><b class="plain">%s → %s</b><span>较好的画面：每行都完整找到的帧（共 %s 帧）</span></div>'
        '<div class="kpi"><b class="plain">%s → %s</b><span>较差的画面：每行都完整找到的帧（共 %s 帧）</span></div>%s</div>'
        % (
            figure(raw, "直接找行：断成 %s 段" % n("sc_loc_pieces", R.fmt_int(len(locate.get("raw") or []))), "shot-card", svg_boxes([b["box"] for b in locate.get("raw") or []], raw, "bad")),
            figure(flat, "压平光照之后：%s 行完整" % n("sc_loc_lines", R.fmt_int(len(locate.get("flat") or []))), "shot-card", svg_boxes([b["box"] for b in locate.get("flat") or []], flat)),
            n("sc_loc_good_raw", R.fmt_int(good.get("raw"))),
            n("sc_loc_good_flat", R.fmt_int(good.get("flatten"))),
            n("sc_loc_good_frames", R.fmt_int(good.get("frames"))),
            n("sc_loc_poor_raw", R.fmt_int(poor.get("raw"))),
            n("sc_loc_poor_flat", R.fmt_int(poor.get("flatten"))),
            n("sc_loc_poor_frames", R.fmt_int(poor.get("frames"))),
            kpi("%s ms" % n("sc_loc_ms", "%.0f" % statistics.median(locating)), "找行的用时（中位）", "整页先除以它自己的光照") if locating else "",
        )
    )
    source = "上面是一帧较差的相机模拟画面（用户测试页的第一题），两张图各画出了找到的行；数字是整组 48 帧的统计（real_results.json）。"
    return slide(5, "locate", "画面发暗、有阴影，也能找到行", "相机画面有光照渐变和阴影，一行会断成几段。把画面除以它自己的光照，纸面处处变白之后再找行。", body, source)


def slide_bench(C):
    b2 = C["live"].get("bench2_pad") or {}
    acc = b2.get("accuracy") if isinstance(b2, dict) else None
    if not acc:
        return slide(6, "bench", "合成测试集上的成绩", "750 页里解对 656 页。", absent("未运行：缺少 local/equations/results/live_bench2_pad.json。"))
    by_kind = acc.get("by_kind") or {}
    chart = bars(
        [
            (
                KIND_CN.get(key, key),
                100.0 * by_kind[key]["accuracy"],
                R.NUM.reg("sc_kind_%s" % key, "%s · %s" % (R.frac(by_kind[key]["solved"], by_kind[key]["pages"]), R.pct(100.0 * by_kind[key]["accuracy"]))),
            )
            for key in ("equation", "function", "arithmetic")
            if R.get(by_kind, key, "pages")
        ],
        title="按类别的整页解对率",
    )
    stages = [R.decode_stage(C["decode"].get("probe") or {}, "PaddleOCR en", suffix) for suffix, _ in R.DECODE_STAGES]
    step_chart = (
        '<figure class="fig">%s<figcaption>每一步多解对多少页（第一版样本 probe，%s 页）</figcaption></figure>'
        % (
            columns(
                [int(R.NUM.reg("sc_decode_%d" % index, R.fmt_int(stage["solved"]))) for index, stage in enumerate(stages)],
                ["模型原始输出", "+ 文字纠错", "+ 约束解码", "+ 整页一致性"],
                "约束解码各阶段解对的页数",
            ),
            R.NUM.reg("sc_decode_pages", R.fmt_int(stages[0].get("pages"))),
        )
        if all(stages)
        else absent("未运行：缺少 decoding_summary.json。")
    )
    body = (
        '<div class="kpis four">%s%s%s%s</div><div class="two charts"><figure class="fig">%s<figcaption>按类别的整页解对率</figcaption></figure>%s</div>'
        % (
            kpi(n("sc_bench_solved", R.fmt_int(acc.get("solved"))), "整页解对（保留集 bench2，%s 页）" % n("sc_bench_pages", R.fmt_int(acc.get("pages")))),
            kpi(n("sc_bench_pct", R.pctf(acc.get("accuracy"))), "整页解对率", "%s · 中位 %s ms" % (MODEL_OCR, n("sc_bench_ms", "%.0f" % R.get(b2, "latency_ms", "total", "median")))),
            kpi(n("sc_bench_line_pct", R.pct(100.0 * acc["line_exact"] / acc["lines"])) if acc.get("lines") else "–", "行完全读对", "%s / %s 行" % (n("sc_bench_line_exact", R.fmt_int(acc.get("line_exact"))), n("sc_bench_lines", R.fmt_int(acc.get("lines"))))),
            kpi("%s ms" % n("sc_bench_p95", "%.0f" % R.get(b2, "latency_ms", "total", "p95")), "每页耗时 p95", "电脑 CPU，2 线程"),
            chart,
            step_chart,
        )
    )
    source = "合成页由 MNIST 和 EMNIST 的字形拼成（运算符和括号是程序画的），识别用上一版文字识别模型 + 文法约束解码。原始数据在 local/equations/results/。"
    return slide(
        6,
        "bench",
        "合成测试集上 %s 的页解对" % n("sc_bench_pct", R.pctf(acc.get("accuracy"))),
        "保留集 bench2 的 %s 页，每页一道方程、函数或算术题。" % n("sc_bench_pages", R.fmt_int(acc.get("pages"))),
        body,
        source,
    )


def slide_models(C):
    """The two recognisers on the two kinds of page: why the demonstration runs the formula model."""
    lines = photo_lines(C)
    cases = real_cases(C)
    probe = C["live"].get("probe2") or {}
    pages = [page for page in (C.get("formula_probe2") or {}).get("pages") or [] if isinstance(page, dict)]
    b2 = C["live"].get("bench2_pad") or {}
    times = [case.get("ms") for case in cases if case.get("ms")]
    old_ms = R.get(b2, "latency_ms", "total", "median")
    if not (lines and pages and times and R.get(probe, "accuracy", "pages") and old_ms):
        return slide(7, "models", "两个模型，各有所长", "合成页上领先的不一定读得了真实手写。", absent("未运行：缺少 real_results.json、formula_probe2.json 或 live_bench2_pad.json。"))
    old_lines = sum(1 for line in lines if line.get("old_exact"))
    new_lines = sum(1 for line in lines if line.get("new_exact"))
    formula_solved = sum(1 for page in pages if R.get(page, "variants", "plain", "page_ok"))
    whole = len(pages)

    def meter(part, whole_count, cls=""):
        return '<span class="meter"><i class="%s" style="width:%.1f%%"></i></span>' % (cls, 100.0 * part / whole_count)

    body = (
        '<table class="face"><thead><tr><th></th><th>合成页 probe2（%s 页）</th><th>用户的手写页（%s 行）</th><th>每页耗时</th></tr></thead><tbody>'
        "<tr><th>%s</th><td><b>%s</b>%s</td><td><b class=\"bad\">%s</b>%s</td><td>约 %s ms</td></tr>"
        "<tr><th>%s</th><td><b class=\"bad\">%s</b>%s</td><td><b class=\"ok\">%s</b>%s</td><td>%s～%s ms</td></tr></tbody></table>"
        '<div class="two notes"><div class="card"><h3>合成页上领先的是文字识别模型</h3><p>合成页的字形是拼出来的（MNIST、EMNIST），运算符是程序画的。文字识别模型加上文法约束解码，在这种页面上解对率最高、速度最快。</p></div>'
        '<div class="card"><h3>真实手写要换模型</h3><p>真实手写有上标、连笔和小数点，文字识别模型把上标拉平、小数点丢掉。手写公式模型按公式来读，在这一页上读对的行多得多，代价是每页慢几百毫秒。</p></div></div>'
        % (
            n("sc_probe_pages", R.fmt_int(whole)),
            n("sc_real_lines", R.fmt_int(len(lines))),
            MODEL_OCR,
            n("sc_probe_solved", R.frac_pct(R.get(probe, "accuracy", "solved"), probe["accuracy"]["pages"])),
            meter(R.get(probe, "accuracy", "solved"), probe["accuracy"]["pages"]),
            n("sc_real_old", R.fmt_int(old_lines)),
            meter(old_lines, len(lines), "dim"),
            n("sc_bench_ms", "%.0f" % old_ms),
            MODEL_FORMULA,
            n("sc_formula_solved", R.frac_pct(formula_solved, whole)),
            meter(formula_solved, whole, "dim"),
            n("sc_real_new", R.fmt_int(new_lines)),
            meter(new_lines, len(lines)),
            n("sc_ms_min", "%.0f" % min(times)),
            n("sc_ms_max", "%.0f" % max(times)),
        )
    )
    source = "所以现场演示用手写公式模型；合成页上的成绩是上一版识别模型的基准，不代表真实手写上的表现。"
    return slide(7, "models", "两个模型，各有所长", "合成页上领先的不一定读得了真实手写：现场演示用手写公式模型。", body, source)


def slide_pick(C, pick):
    acc = R.get(C, "live", "bench2_pad", "accuracy") or {}
    if not pick or not acc:
        return slide(8, "pick", "抽一页，你来猜", "从合成测试集里随机抽一页。", absent("未运行：缺少合成测试页的结果文件。"))
    body = (
        '<div class="pick-main"><div class="fit" id="pick-fit"><div class="paper" id="pick-paper"><img id="pick-img" alt="合成测试页">'
        '<svg class="boxes" id="pick-boxes" preserveAspectRatio="none" aria-hidden="true"></svg></div></div>'
        '<div class="pick-side"><div id="pick-result" hidden><p class="diff" id="pick-read"></p><div class="answer" id="pick-answer"></div>'
        '<p class="plain" id="pick-cause"></p></div>'
        '<div class="score"><div><b id="score-drawn">0</b><span>已抽</span></div><div><b id="score-right">0</b><span>读对</span></div>'
        '<div><b id="score-rate">–</b><span>读对率</span></div></div>'
        '<div class="row"><button class="button primary" id="pick-draw" type="button">抽一页</button>'
        '<button class="button" id="pick-reveal" type="button">看答案</button></div></div></div>'
    )
    source = "从保留集 bench2 随机抽 %s 页（固定的随机种子，可复现），读数由 %s 给出；整集 %s 页解对 %s 页。" % (
        n("sc_pick_count", R.fmt_int(len(pick))),
        MODEL_OCR,
        n("sc_bench_pages", R.fmt_int(acc.get("pages"))),
        n("sc_bench_solved", R.fmt_int(acc.get("solved"))),
    )
    return slide(8, "pick", "抽一页，你来猜", "从合成测试集里随机抽一页：先看它写的是什么，按 → 看它读成什么、答得对不对，再按 → 抽下一页。", body, source, cls="pick")


def slide_scope(C, records):
    acc = R.get(C, "live", "bench2_pad", "accuracy") or {}
    by = acc.get("by_template") or {}
    if not by:
        return slide(9, "scope", "会做的题：18 种题型", "每种题型在保留集上的解对率。", absent("未运行：缺少 live_bench2_pad.json。"))
    example = {rec["template"]: rec for rec in records if rec.get("set") == "bench2"}
    rows = ""
    for index, key in enumerate(sorted(by, key=lambda name: (R.get(by, name, "accuracy") or 0, name))):
        item, rec = by[key], example.get(key)
        rows += (
            '<a class="tpl%s" href="#demo"%s title="点一下，看这类题怎么解"><span class="lab">%s</span><span class="track"><i style="width:%.1f%%"></i></span><b>%s</b></a>'
            % (
                "" if rec else " off",
                ' data-sample="%s"' % R.esc(rec["id"]) if rec else "",
                R.esc(R.TPL_CN.get(key, key)),
                100.0 * (item.get("accuracy") or 0.0),
                n("sc_tpl_%02d" % index, R.frac(item.get("solved"), item.get("pages"))),  # lowest score first
            )
        )
    body = (
        '<div class="tpls">%s</div><p class="note">每行是一种题型在保留集 bench2 上的成绩（%s 种题型，每种 %s～%s 页）。点一行，回到第 2 页看这类题的一页怎么解。</p>'
        % (
            rows,
            n("sc_tpl_count", R.fmt_int(len(by))),
            n("sc_tpl_min", R.fmt_int(min(item.get("pages") or 0 for item in by.values()))),
            n("sc_tpl_max", R.fmt_int(max(item.get("pages") or 0 for item in by.values()))),
        )
    )
    order = sorted(by, key=lambda name: (R.get(by, name, "accuracy") or 0, name))
    source = "解对率最高的是「%s」（%s），最低的是「%s」（%s）。" % (
        R.TPL_CN.get(order[-1], order[-1]),
        R.frac(R.get(by, order[-1], "solved"), R.get(by, order[-1], "pages")),
        R.TPL_CN.get(order[0], order[0]),
        R.frac(R.get(by, order[0], "solved"), R.get(by, order[0], "pages")),
    )
    return slide(9, "scope", "会做的题：18 种题型", "每行是一种题型在保留集上的解对率，从低到高；点一行可以看它怎么解。", body, source)


def slide_flow(C):
    rate = C.get("rate_log") if isinstance(C.get("rate_log"), str) else ""
    fps = re.search(r"frames only[^\n]*?: ([\d.]+) frames/s", rate)
    kib = re.search(r"JPEG bytes per frame: median=(\d+)", rate)
    board = C.get("board_live") if isinstance(C.get("board_live"), dict) else {}
    times = [case.get("ms") for case in real_cases(C) if case.get("ms")]
    if not times and not (fps and board):
        return slide(10, "flow", "整套流程与速度", "相机只管取景，识别和求解在电脑上。", absent("未运行：缺少 %s/real_results.json 和 local/qa/unitv2/rate.log，没有用时和帧率。" % R.REAL_ROOT))
    cold = R.get(C, "real", "cold_ms")
    tests = C.get("unit_tests")
    angles, problems = R.get(board, "angles") or {}, R.get(board, "problems") or {}
    body = (
        '<div class="flow"><div class="node"><b>纸面</b><span>手写算式</span></div><span class="arrow">→</span>'
        '<div class="node"><b>UnitV2</b><span>相机取景 1280×720，经 USB 送到电脑</span></div><span class="arrow">→</span>'
        '<div class="node"><b>电脑</b><span>压平纸面、找行、识别、求解</span></div><span class="arrow">→</span>'
        '<div class="node"><b>网页</b><span>实时显示答案和步骤</span></div></div>'
        '<div class="kpis four">%s%s%s%s</div><div class="kpis two">%s%s</div>'
        % (
            kpi("%s 帧/秒" % n("sc_cam_fps", "%.1f" % float(fps.group(1))) if fps else "–", "真机取帧", "只取帧、不识别时；每帧约 %s KB" % n("sc_cam_kib", "%d" % round(int(kib.group(1)) / 1024.0)) if kib else ""),
            kpi("%s～%s ms" % (n("sc_ms_min", "%.0f" % min(times)), n("sc_ms_max", "%.0f" % max(times))) if times else "–", "每页识别与求解", "手写公式模型，CPU 2 线程，一到两行"),
            kpi("%s s" % n("sc_cold", "%.1f" % (cold / 1000.0)) if cold else "–", "第一次读数", "含加载模型"),
            kpi(n("sc_tests", R.fmt_int(tests)) if tests else "–", "项自动化测试通过", "单元测试与浏览器检查", "plain"),
            kpi("%s / %s" % (n("sc_live_angles", R.fmt_int(angles.get("passed"))), R.fmt_int(angles.get("total"))) if angles else "–", "板端自检：倾斜算式", "2026-12-24 在真机上重跑", "plain") if angles else "",
            kpi("%s / %s" % (n("sc_live_problems", R.fmt_int(problems.get("passed"))), R.fmt_int(problems.get("total"))) if problems else "–", "板端自检：多题图", "相机同一时间只能被一个程序占用", "plain") if problems else "",
        )
    )
    source = "真机数据来自 2026-12-24 的实测记录（local/qa/unitv2/rate.log、board_check_live.json）。识别都在电脑上完成，UnitV2 只提供画面。"
    return slide(10, "flow", "整套流程与速度", "相机只管取景，识别和求解在电脑上，每页两三百毫秒。", body, source)


def slide_divide(C):
    div = C.get("div") if isinstance(C.get("div"), dict) else {}
    rows = [row for row in div.get("rows") or [] if isinstance(row, dict)]
    fonts = {str(key): Path(str(path)).stem for key, path in (div.get("fonts") or {}).items()}
    u02 = next((case for case in R.get(C, "show", "cases", "cases") or [] if "814" in "".join(case.get("read") or [])), None)
    if not rows or u02 is None:
        return slide(11, "divide", "除号：写 ÷ 更稳", "斜杠写得太短，会被读成 1。", absent("未运行：缺少 %s/div_sign.json 或 %s/cases.json。" % (R.DIV_ROOT, SHOW)))
    pictures = ""
    first = u02.get("lines") and u02["lines"][0]
    if first:
        pictures += figure(
            file_uri("%s/%s" % (SHOW, first.get("crop")), 560, 84),
            "用户写的：%s → 读成 %s，算出 %s，应为 %s"
            % (
                R.esc(pretty("".join(u02.get("truth") or []))),
                R.esc(pretty("".join(u02.get("read") or []))),
                R.esc(u02.get("answer") or ""),
                R.esc(u02.get("expected") or ""),
            ),
            "shot-card bad",
        )
    for index, row in enumerate(rows):
        key, problem = str(row.get("font") or ""), str(row.get("problem") or "")
        if "÷" not in problem or "f(" in problem:
            continue
        picture = R.ink_image(R.REPO / R.DIV_ROOT / ("div_%s_%d.png" % (key, index % 4 + 1)), width=560)
        if picture:
            pictures += figure({"src": picture[0], "w": picture[1], "h": picture[2]}, "%s 渲染：%s" % (R.esc(fonts.get(key, key)), R.esc(pretty(problem))), "shot-card")
    division = divisions = 0
    for row in rows:
        for read in row.get("reads") or []:
            text = "".join(str(line or "") for line in read)
            for a, b in re.findall(r"(\d+)÷(\d+)", str(row.get("problem") or "")):
                divisions += 1
                division += int(("%s/%s" % (a, b)) in text)
    body = (
        '<div class="trio">%s</div><div class="kpis two">%s%s</div>'
        % (
            pictures,
            kpi("%s / %s" % (n("sc_div_division", R.fmt_int(division)), n("sc_div_divisions", R.fmt_int(divisions))), "÷ 所在的位置读成除号", "两种手写风格的电脑字体"),
            kpi("%s / %s 帧" % (n("sc_div_right", R.fmt_int(sum(int(row.get("right") or 0) for row in rows))), n("sc_div_frames", R.fmt_int(sum(int(row.get("frames") or 0) for row in rows)))), "整题解对", "每题一张干净图加三帧相机模拟画面"),
        )
    )
    source = "字体渲染的字，不是真实手写：它说明模型认识 ÷、程序把它当作除法。真实手写的 ÷ 还没有在相机上测过。数据在 local/qa/div_sign/。"
    return slide(11, "divide", "除号：写 ÷ 更稳", "斜杠写得太短，会被读成 1；写成 ÷ 以后，同样的题能读对。", body, source)


def slide_limits(C):
    lines = photo_lines(C)
    if not lines:
        return slide(12, "limits", "还做不好的事", "先把没做到的说清楚。", absent("未运行：缺少 %s/real_results.json，没有测过的东西也就无从说起。" % R.REAL_ROOT))
    camera = [item.get("stats") or {} for item in R.get(C.get("camera"), "camera") or [] if isinstance(item, dict)]
    means = [item.get("mean") for item in camera if isinstance(item.get("mean"), (int, float))]
    dark = (
        "测试时相机画面偏暗、发平（平均亮度约 %s / 255），几乎看不出笔迹，所以真实手写的成绩来自手机拍照和由它模拟的相机画面。"
        % n("sc_cam_mean", "%.0f" % statistics.median(means))
        if means
        else "测试时相机画面偏暗、发平，几乎看不出笔迹，所以真实手写的成绩来自手机拍照和由它模拟的相机画面。"
    )
    cards = (
        '<div class="card"><h3>真实手写只测了一页</h3><p>用户自己手写的 %s 行、%s 道题只说明这一页上错在哪里，不是准确率。现场的反光、纸张、笔和书写习惯都会让结果变差。</p></div>'
        '<div class="card"><h3>真机镜头前还没有识别成绩</h3><p>%s</p></div>'
        '<div class="card"><h3>还不支持的写法</h3><p>根号、竖式分数、多元方程、一道题跨行。除号要写 ÷：斜杠写得短会被读成 1。</p></div>'
        % (
            n("sc_real_lines", R.fmt_int(len(lines))),
            n("sc_real_cases", R.fmt_int(len(real_cases(C)))),
            dark,
        )
    )
    body = '<div class="cards">%s</div><p class="note">下一步：多收几页真实手写来测；在真机镜头前测一遍手写的 ÷ 和一元二次方程。</p>' % cards
    source = "这些是这份展示里没有做到的事，和用到的数据一样如实列出。"
    return slide(12, "limits", "还做不好的事", "先把没做到的说清楚。", body, source)


def slide_end(C, files):
    tests = C.get("unit_tests")
    body = (
        '<div class="end"><div class="row big">'
        '<a class="button primary live" id="go-demo" href="/demo" hidden>现场演示（需要相机）</a>'
        '<a class="button live" id="go-data" href="/report/data" hidden>详细数据页</a>'
        '<button class="button" id="fullscreen-end" type="button">全屏</button></div>'
        '<p class="live" id="live-state" hidden></p>'
        '<div class="credits"><p><b>数据和模型</b>　MNIST、EMNIST（公开数据集）；PP-FormulaNet_plus-S、en_PP-OCRv5（PaddleOCR，Apache-2.0）。没有训练，用户的手写页只用来测试。</p>'
        '<p><b>这一页</b>　由 tools/eq_showcase.py 从 %s 个结果文件生成，生成于 %s；不访问网络。自动化测试 %s 项通过。</p></div></div>'
        % (
            n("sc_files", R.fmt_int(files)),
            R.esc(C["generated"]),
            n("sc_tests", R.fmt_int(tests)) if tests else "–",
        )
    )
    return (
        '<section class="slide end-slide" id="end" data-title="现场演示" aria-label="现场演示"><div class="cover-in">'
        '<p class="brand-line">PaperMind · 手写算式识别</p><h1>谢谢。下面现场演示</h1>'
        '<p class="sub">实时画面在演示页；每一页的数字和它的出处，都在详细数据页里。</p>%s</div></section>' % body
    )


# ------------------------------------------------------------------ assembly
def strip_ids(C):
    """One solved page of each kind of problem in bench2: the first, in file order."""
    seen, ids = set(), []
    for page in R.get(C, "live", "bench2_pad", "pages") or []:
        key = page.get("template")
        if page.get("ok") and key not in seen:
            seen.add(key)
            ids.append(page["id"])
    return ids


def collect(args):
    """Everything the page shows, from the result files."""
    src = R.Sources(R.REPO)
    C = R.collect(src, args)
    C["show"] = {name[:-5]: src.json("%s/%s" % (SHOW, name), "展示页（录下的读数和相机模拟的帧）") for name in SHOW_FILES}
    C["read_files"] = sum(1 for row in src.rows if row[1] == "已读取")
    return C


def records(C):
    """(the strip of the demonstration, the pages the audience can draw).

    The strip starts with the user's handwritten problems, read by the formula model (what the
    live demonstration uses), then one solved page of every kind from the test set.
    """
    ids = [page.get("id") for page in R.get(C, "live", "bench2_pad", "pages") or []]
    drawn = random.Random(PICK_SEED).sample(ids, min(PICK_COUNT, len(ids))) if ids else []
    wanted = set(strip_ids(C)) | set(drawn)
    pages = {rec["id"]: rec for rec in synthetic(C, "bench2_pad", "bench2", wanted, 720, 460, 72)}
    return real_records(C) + [pages[key] for key in strip_ids(C) if key in pages], [pages[key] for key in drawn if key in pages]


def build(C, strip, pick):
    R.NUM.values.clear()
    slides = [
        slide_home(strip),
        slide_demo(strip),
        slide_real(C),
        slide_steady(C),
        slide_locate(C),
        slide_bench(C),
        slide_models(C),
        slide_pick(C, pick),
        slide_scope(C, strip),
        slide_flow(C),
        slide_divide(C),
        slide_limits(C),
        slide_end(C, C.get("read_files") or 0),
    ]
    titles = [re.search(r'data-title="([^"]*)"', piece).group(1) for piece in slides]
    rail = "".join('<a href="#%s" title="%s"></a>' % (sid, R.esc(title)) for sid, title in zip(SLIDE_IDS, titles))
    numbers = json.dumps(R.NUM.values, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c").replace("&", "\\u0026")
    data = json.dumps({"strip": strip, "pick": pick, "models": {"ocr": MODEL_OCR, "formula": MODEL_FORMULA}}, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c").replace("&", "\\u0026")
    page = (
        TEMPLATE.replace("@@TITLE@@", "PaperMind · 手写算式识别 · 展示")
        .replace("@@RAIL@@", rail)
        .replace("@@SLIDES@@", "".join(slides))
        .replace("@@CSS@@", CSS.strip())
        .replace("@@DATA@@", data)
        .replace("@@NUMBERS@@", numbers)
        .replace("@@JS@@", JS.strip())
    )
    return page


SLIDE_IDS = ("home", "demo", "real", "steady", "locate", "bench", "models", "pick", "scope", "flow", "divide", "limits", "end")

TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; font-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'">
<title>@@TITLE@@</title>
<style>
@@CSS@@
</style>
</head>
<body>
<header class="bar">
 <span class="brand">PaperMind<span>手写算式识别 · 展示</span></span>
 <div class="tools">
  <a class="button live" href="/demo" hidden>现场演示</a>
  <a class="button live" href="/report/data" hidden>详细数据</a>
  <button class="button" id="fullscreen" type="button">全屏（F）</button>
 </div>
</header>
<main>
@@SLIDES@@
</main>
<nav class="rail" aria-label="页面">@@RAIL@@</nav>
<div class="dock">
 <button id="prev" type="button" aria-label="上一页">‹</button>
 <span class="count" id="count">1 / 13</span>
 <button id="next" type="button" aria-label="下一页（→）">›</button>
 <span class="title" id="dock-title"></span>
</div>
<script type="application/json" id="showcase-data">@@DATA@@</script>
<script type="application/json" id="showcase-numbers">@@NUMBERS@@</script>
<script>
@@JS@@
</script>
</body>
</html>
"""

CSS = r"""
:root{--bg:#0b1017;--panel:#121a25;--panel2:#17212e;--line:#26364a;--text:#eef3f8;--muted:#a3b3c6;--faint:#71839a;
--ok:#3ddc97;--warn:#ffb454;--bad:#ff6b6b;--accent:#9ad0ff;
--sans:system-ui,-apple-system,"Segoe UI","PingFang SC","Hiragino Sans GB","Microsoft YaHei UI","Noto Sans CJK SC",sans-serif;
--mono:ui-monospace,"SF Mono",Menlo,Consolas,"Liberation Mono","Courier New",monospace}
*{box-sizing:border-box}
html{color-scheme:dark;scroll-snap-type:y proximity}
body{margin:0;background:var(--bg);background-image:radial-gradient(120% 90% at 15% 0%,#17232f 0%,var(--bg) 55%);background-attachment:fixed;
color:var(--text);font-family:var(--sans);font-size:clamp(13px,.4vw + .74vh,24px);line-height:1.45;-webkit-font-smoothing:antialiased}
img{max-width:100%}
[hidden]{display:none!important}
.slide{min-height:100vh;min-height:100svh;display:grid;grid-template-rows:auto auto auto minmax(0,1fr) auto;gap:clamp(6px,1.2vh,16px);
padding:clamp(42px,5.6vh,72px) clamp(20px,5vw,104px) clamp(50px,8.4vh,96px);scroll-snap-align:start;position:relative}
.slide.active>.kicker{animation:rise .4s ease-out both}
.kicker{display:flex;align-items:center;gap:.7rem;font-size:.92rem;font-weight:700;letter-spacing:.1em;color:var(--accent)}
.kicker .no{display:inline-grid;place-items:center;min-width:2.1rem;height:2.1rem;padding:0 .5rem;border-radius:999px;background:rgba(154,208,255,.15);font-family:var(--mono);letter-spacing:0}
h2{margin:0;font-size:clamp(1.6rem,4vh + .35vw,3.5rem);line-height:1.12;letter-spacing:-.015em;font-weight:800}
.lead{margin:0;max-width:70rem;font-size:clamp(1.02rem,2vh,1.55rem);color:var(--muted)}
.lead-row{display:flex;align-items:center;justify-content:space-between;gap:clamp(.6rem,1.4vw,1.6rem);flex-wrap:wrap}
.lead-row>.lead{flex:1 1 14rem}
.body{min-height:0;display:grid;gap:clamp(.5rem,1.3vh,1.2rem);align-content:center}
#demo .body{grid-template-rows:minmax(0,1fr) auto;align-content:stretch}
#pick .body{grid-template-rows:minmax(0,1fr);align-content:stretch}
.demo-main,.pick-main{min-height:0;grid-template-rows:minmax(0,1fr)}
.stages{min-height:0}.stage.grow{min-height:0;display:grid;grid-template-rows:auto auto minmax(0,1fr)}
.source{margin:0;font-size:.84rem;color:var(--faint)}
.missing{color:var(--warn);background:rgba(255,180,84,.1);border:1px solid rgba(255,180,84,.4);border-radius:.7rem;padding:.7rem 1rem}
.note{margin:.2rem 0 0;color:var(--muted);font-size:.95rem}
.plain{margin:0;color:var(--text);font-size:clamp(.98rem,2vh,1.4rem)}
/* key numbers */
.kpis{display:grid;gap:clamp(.5rem,1.3vh,1.1rem)}
.kpis.four{grid-template-columns:repeat(4,minmax(0,1fr))}.kpis.three{grid-template-columns:repeat(3,minmax(0,1fr))}
.kpis.two{grid-template-columns:repeat(2,minmax(0,1fr))}.kpis.one{grid-template-columns:minmax(0,1fr)}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:1rem;padding:clamp(.5rem,1.5vh,1.2rem) clamp(.8rem,1.2vw,1.3rem);min-width:0}
.kpi b{display:block;font-size:clamp(1.6rem,4.8vh,4.1rem);line-height:1.05;font-weight:800;letter-spacing:-.02em;color:var(--ok);white-space:nowrap}
.kpi b.plain{color:var(--text)}
.kpi>span{display:block;margin-top:.3rem;color:var(--text);font-size:clamp(.88rem,1.8vh,1.2rem);font-weight:600}
.kpi>small{display:block;margin-top:.1rem;color:var(--faint);font-size:.82rem;line-height:1.35}
/* layouts */
.two{display:grid;grid-template-columns:minmax(0,1.3fr) minmax(0,1fr);gap:clamp(.8rem,2vw,2rem);align-items:center;min-height:0}
.two.real{grid-template-columns:minmax(0,1.5fr) minmax(0,1fr);align-items:center}
.two.charts{grid-template-columns:minmax(0,1fr) minmax(0,1fr);align-items:center}
.side{display:grid;gap:clamp(.5rem,1.3vh,1rem)}
.card{background:var(--panel);border:1px solid var(--line);border-radius:1rem;padding:clamp(.6rem,1.5vh,1.2rem) clamp(.9rem,1.3vw,1.4rem);min-width:0}
.card.wide{grid-column:1 / -1}
.card h3{margin:.1rem 0 .4rem;font-size:clamp(1.02rem,2.3vh,1.55rem)}
.card p{margin:0;color:var(--muted)}
.pair,.trio{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:clamp(.7rem,1.6vw,1.8rem);align-items:center;min-height:0}
.trio{grid-template-columns:1.2fr 1fr 1fr}
.fig{margin:0;min-width:0}
.shot{position:relative;border-radius:.8rem;overflow:hidden;background:#fff;line-height:0}
.shot img{display:block;width:100%;height:auto;max-height:34vh;object-fit:contain}
.pair .shot img,.trio .shot img{max-height:32vh}
.shot-card .shot{box-shadow:0 10px 30px rgba(0,0,0,.35)}
.shot-card.bad .shot{outline:3px solid var(--bad);outline-offset:-3px}
.shot-card figcaption{color:var(--muted)}
.fig figcaption{margin-top:.45rem;font-size:clamp(.86rem,1.7vh,1.1rem);color:var(--text);line-height:1.35}
.noimg{display:grid;place-items:center;min-height:8rem;border:1px dashed var(--line);border-radius:.8rem;color:var(--faint)}
.boxes{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
.boxes rect{fill:none;stroke:var(--ok);stroke-width:3;stroke-linejoin:round;vector-effect:non-scaling-stroke;opacity:0;transition:opacity .25s}
.boxes rect.bad{stroke:var(--bad)}
.boxes.static rect{opacity:1}
.found .boxes rect{opacity:1}
/* the demonstration */
.demo-main{display:grid;grid-template-columns:minmax(0,1.3fr) minmax(0,1fr);gap:clamp(.8rem,1.8vw,2rem);min-height:0}
.fit{position:relative;min-height:0}
.paper{position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);background:#f3f3f0;border-radius:.8rem;overflow:hidden;line-height:0;box-shadow:0 14px 40px rgba(0,0,0,.45)}
.paper img{display:block;width:100%;height:100%}
.stages{display:grid;grid-template-rows:auto minmax(0,auto) minmax(0,1fr);gap:clamp(.35rem,1vh,.8rem);min-height:0}
.stage{background:var(--panel);border:1px solid var(--line);border-radius:.9rem;padding:clamp(.45rem,1.2vh,.9rem) clamp(.7rem,1.1vw,1.1rem);opacity:.4;transition:opacity .25s;min-width:0}
.stage.on{opacity:1;border-color:rgba(61,220,151,.55)}
.stage h3{margin:0 0 .3rem;font-size:clamp(1rem,2.1vh,1.4rem);display:flex;gap:.6rem;align-items:center}
.stage h3 i{font-style:normal;display:inline-grid;place-items:center;width:1.7rem;height:1.7rem;border-radius:50%;background:var(--ok);color:#06231a;font-weight:800;font-size:.9rem;flex:none}
.stage h3 .meta{color:var(--faint);font-size:.82rem;font-weight:400;margin-left:auto;white-space:nowrap}
.read-lines{display:grid;gap:.35rem;max-height:min(24vh,15rem);overflow:auto;min-height:0}
.read-line{display:grid;grid-template-columns:minmax(3.5rem,34%) minmax(0,1fr);gap:.6rem;align-items:center}
.read-line img{width:100%;height:clamp(1.7rem,4.8vh,3.6rem);object-fit:contain;border-radius:.3rem;background:#fff;display:block}
.read-line code{font-family:var(--mono);font-size:clamp(1rem,2.9vh,2rem);font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.read-line small{grid-column:2;color:var(--faint);font-size:.8rem;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.read-line small.warn{color:var(--warn)}
.answer{font-size:clamp(1.5rem,5vh,3.6rem);font-weight:800;color:var(--ok);line-height:1.15;letter-spacing:-.01em}
.answer.warn{color:var(--warn)}
.steps{margin:.35rem 0 0;padding-left:1.35em;font-size:clamp(.92rem,1.9vh,1.3rem);color:var(--muted);overflow:auto;min-height:0}
.steps li{margin:.1rem 0;opacity:0;transform:translateY(4px);transition:opacity .3s,transform .3s}
.steps li.in{opacity:1;transform:none}
.demo-tools{display:flex;gap:.45rem;flex-wrap:wrap;align-items:center}
.tabs{display:flex;gap:.3rem;flex-wrap:wrap}
.tab{padding:.2rem .8rem;border-radius:999px;border:1px solid var(--line);background:transparent;color:var(--muted);cursor:pointer;font:inherit;font-size:.88rem}
.tab[aria-current]{background:var(--ok);color:#06231a;border-color:var(--ok);font-weight:700}
.strip{display:flex;gap:.45rem;overflow-x:auto;padding:.35rem .2rem;scrollbar-width:thin;scrollbar-color:var(--faint) transparent}
.chip{flex:none;display:grid;grid-template-rows:auto auto;gap:.1rem;width:8rem;padding:.25rem;border-radius:.6rem;border:1px solid var(--line);background:var(--panel);color:var(--muted);cursor:pointer;text-align:left;font:inherit}
.chip img{width:100%;height:clamp(1.9rem,4.6vh,3.2rem);object-fit:contain;border-radius:.4rem;background:#fff;display:block}
.chip span{font-family:var(--mono);font-size:.72rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;padding:0 .2rem}
.chip[aria-current]{border-color:var(--ok);color:var(--text)}
.chip.wrong span::after{content:" ✗";color:var(--bad)}
.hint{color:var(--faint);font-size:.85rem}
/* buttons */
.button{display:inline-flex;align-items:center;gap:.4rem;padding:.35rem 1rem;border-radius:999px;border:1px solid var(--line);background:var(--panel2);color:var(--text);font:inherit;font-weight:600;cursor:pointer;text-decoration:none;font-size:.92rem;white-space:nowrap}
.button:hover{filter:brightness(1.12)}
.button.primary{background:var(--ok);border-color:var(--ok);color:#06231a}
.button[aria-pressed="true"]{background:var(--ok);border-color:var(--ok);color:#06231a}
.row{display:flex;gap:.5rem;flex-wrap:wrap;align-items:center}
/* real handwriting: two models on the same line */
.versus{display:grid;gap:clamp(.2rem,.7vh,.6rem);min-width:0}
.vs{display:grid;grid-template-columns:minmax(6rem,27%) minmax(0,1fr) auto minmax(0,1fr);gap:.7rem;align-items:center;background:var(--panel);border:1px solid var(--line);border-radius:.7rem;padding:.2rem .6rem}
.vs .shot{background:#fff;border-radius:.3rem}
.vs .shot img{width:100%;height:clamp(1.9rem,6.4vh,4.8rem);object-fit:contain}
.versus{max-height:100%}
.vs code{font-family:var(--mono);font-size:clamp(.9rem,2.35vh,1.6rem);font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.vs code.old{color:var(--bad);text-decoration:line-through;text-decoration-thickness:2px}
.vs code.new{color:var(--ok)}
.vs .win{color:var(--faint)}
/* the frames of the camera simulation */
.films{display:grid;gap:clamp(.3rem,1vh,.8rem)}
.film{display:grid;grid-template-columns:minmax(5.5rem,13%) minmax(0,1fr) minmax(8rem,24%);gap:.8rem;align-items:center;background:var(--panel);border:1px solid var(--line);border-radius:.8rem;padding:.25rem .6rem}
.film .thumb img{display:block;width:100%;height:clamp(2.2rem,7.4vh,5.4rem);object-fit:contain;border-radius:.35rem;background:#fff}
.film .frames{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:.3rem}
.film .frames img{width:100%;height:clamp(1.9rem,6.6vh,4.8rem);object-fit:cover;border-radius:.25rem;display:block;background:#666;animation:sweep 3.4s ease-in-out infinite}
.film .verdict code{display:block;font-family:var(--mono);font-size:clamp(.95rem,2.6vh,1.8rem);font-weight:700;color:var(--ok);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.film.miss .verdict code{color:var(--bad)}
.film small{color:var(--faint)}
@keyframes sweep{0%,100%{filter:brightness(.7)}50%{filter:brightness(1.2)}}
@keyframes rise{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
.face{width:100%;border-collapse:collapse;font-size:clamp(.95rem,2.2vh,1.5rem)}
.face th,.face td{padding:clamp(.3rem,1.1vh,.8rem) .7rem;text-align:left;border-bottom:1px solid var(--line);vertical-align:middle;white-space:nowrap}
.face thead th{color:var(--faint);font-weight:600;font-size:.8em}
.face tbody th{font-weight:600}
.face td b{font-family:var(--mono);font-size:clamp(1.15rem,3vh,2rem);display:block}
.face td b.ok{color:var(--ok)}.face td b.bad{color:var(--bad)}
.meter{display:block;width:100%;min-width:9rem;height:.55rem;margin-top:.3rem;border-radius:999px;background:#1c2735;overflow:hidden}
.meter i{display:block;height:100%;border-radius:999px;background:var(--accent)}
.meter i.dim{background:#33506b}
.two.notes{grid-template-columns:repeat(2,minmax(0,1fr))}
/* charts */
.chart{display:block;width:100%;height:auto;max-height:min(27vh,17rem);margin:auto}
.c-lab{fill:var(--muted);font-size:15px;text-anchor:end}
.c-val{fill:var(--text);font-size:15px;font-weight:600;text-anchor:end}
.c-track{fill:#1c2735}.c-bar{fill:var(--ok)}
.c-col{fill:#3f7fb0}.c-col.last{fill:var(--ok)}
.c-num{fill:var(--text);font-size:17px;font-weight:700;text-anchor:middle}
.c-cap{fill:var(--muted);font-size:13px;text-anchor:middle}
.cmp{width:100%;border-collapse:collapse;font-size:clamp(.85rem,1.8vh,1.15rem)}
.cmp th,.cmp td{padding:.25rem .5rem;text-align:left;border-bottom:1px solid var(--line)}
.cmp th{color:var(--faint);font-weight:600}
/* draw a page */
.pick-main{display:grid;grid-template-columns:minmax(0,1.3fr) minmax(0,1fr);gap:clamp(.8rem,1.8vw,2rem);min-height:0}
.pick-side{display:grid;gap:clamp(.6rem,1.6vh,1.2rem);align-content:center}
.diff{margin:0;display:grid;gap:.25rem;font-family:var(--mono);font-size:clamp(1rem,2.7vh,1.9rem);font-weight:600}
.diff span{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.diff .lab{font-family:var(--sans);font-size:.82rem;font-weight:500;color:var(--faint)}
.tk{color:var(--muted)}.tk.ch{color:var(--bad);background:rgba(255,107,107,.15);border-radius:.2rem}
.tk.del{color:var(--warn)}
.score{display:flex;gap:clamp(1rem,3vw,2.6rem)}
.score b{display:block;font-size:clamp(1.8rem,5vh,3.6rem);line-height:1;color:var(--accent);font-weight:800}
.score span{color:var(--faint)}
/* the kinds of problem */
.tpls{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.25rem 1.6rem;align-content:center}
.tpl{display:grid;grid-template-columns:minmax(7.5em,38%) minmax(0,1fr) auto;gap:.7rem;align-items:center;padding:.12rem .3rem;border-radius:.4rem;color:var(--text);text-decoration:none;font-size:clamp(.86rem,1.8vh,1.15rem)}
.tpl:hover{background:var(--panel2)}
.tpl .lab{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:var(--muted)}
.tpl .track{display:block;height:.6rem;border-radius:999px;background:#1c2735;overflow:hidden}
.tpl .track i{display:block;height:100%;border-radius:999px;background:var(--accent)}
.tpl b{font-family:var(--mono);font-weight:600;white-space:nowrap}
.tpl.off{opacity:.6;cursor:default}
/* the flow */
.flow{display:flex;align-items:stretch;gap:.4rem;flex-wrap:wrap;justify-content:center}
.node{flex:1 1 8.5rem;max-width:17rem;background:var(--panel);border:1px solid var(--line);border-radius:.9rem;padding:clamp(.5rem,1.4vh,1rem) .9rem;text-align:center}
.node b{display:block;font-size:clamp(1.05rem,2.4vh,1.6rem)}
.node span{color:var(--muted);font-size:clamp(.82rem,1.6vh,1.05rem)}
.arrow{display:grid;place-items:center;color:var(--ok);font-size:1.5rem}
/* limits */
.cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:clamp(.6rem,1.4vh,1.1rem)}
/* cover and end */
.cover,.end-slide{grid-template-rows:minmax(0,1fr)}
.cover-in{display:grid;gap:clamp(.7rem,2vh,1.6rem);align-content:center;min-height:0}
.brand-line{margin:0;color:var(--accent);font-weight:700;letter-spacing:.08em}
h1{margin:0;font-size:clamp(2.1rem,7.6vh + .6vw,6.2rem);line-height:1.08;letter-spacing:-.02em;font-weight:800}
.sub{margin:0;max-width:60rem;font-size:clamp(1.05rem,2.5vh,1.9rem);color:var(--muted)}
.chips{display:flex;gap:.6rem;flex-wrap:wrap}
.chip-big{display:grid;gap:.05rem;padding:.45rem .9rem;border-radius:.8rem;background:var(--panel);border:1px solid var(--line)}
.chip-big code{font-family:var(--mono);color:var(--muted);font-size:clamp(.85rem,1.8vh,1.2rem)}
.chip-big b{color:var(--ok);font-size:clamp(1rem,2.3vh,1.6rem);white-space:nowrap}
.band{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:.6rem}
.band img{width:100%;height:clamp(2.4rem,8vh,5.6rem);object-fit:contain;border-radius:.5rem;background:#fff;padding:.25rem}
.keys{margin:0;color:var(--faint);font-size:clamp(.85rem,1.7vh,1.1rem)}
.end{display:grid;gap:clamp(.6rem,1.6vh,1.2rem)}
.end .row.big .button{font-size:clamp(1rem,2.4vh,1.5rem);padding:.55rem 1.4rem}
.credits p{margin:.2rem 0;color:var(--faint);font-size:.9rem}
.credits b{color:var(--muted)}
#live-state{margin:0;padding:.5rem .9rem;border-radius:.7rem;background:rgba(61,220,151,.1);border:1px solid rgba(61,220,151,.4);color:var(--ok);font-size:.95rem}
/* fixed parts */
.bar{position:fixed;left:0;right:0;top:0;z-index:5;display:flex;align-items:center;gap:.9rem;padding:.4rem clamp(.8rem,2vw,1.6rem);background:rgba(11,16,23,.84);backdrop-filter:blur(8px);border-bottom:1px solid var(--line);font-size:.9rem}
.bar .brand{font-weight:800;letter-spacing:-.2px;white-space:nowrap}
.bar .brand span{font-weight:500;color:var(--muted);margin-left:.6rem}
.bar .tools{margin-left:auto;display:flex;gap:.45rem;flex-wrap:wrap;justify-content:flex-end}
.dock{position:fixed;left:50%;bottom:.7rem;transform:translateX(-50%);z-index:5;display:flex;align-items:center;gap:.45rem;padding:.3rem .5rem;border-radius:999px;background:rgba(18,26,37,.93);border:1px solid var(--line);font-size:.9rem;max-width:calc(100vw - 1rem)}
.dock button{width:2rem;height:2rem;border-radius:50%;border:1px solid var(--line);background:transparent;color:var(--text);cursor:pointer;font-size:1.1rem;line-height:1;flex:none}
.dock .count{font-family:var(--mono);min-width:4.4rem;text-align:center}
.dock .title{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:40vw;color:var(--muted)}
.rail{position:fixed;right:.6rem;top:50%;transform:translateY(-50%);z-index:5;display:grid;gap:.5rem}
.rail a{width:.55rem;height:.55rem;border-radius:50%;background:var(--faint);opacity:.5}
.rail a[aria-current]{background:var(--ok);opacity:1;transform:scale(1.4)}
/* shown on a screen: each page is exactly one screen, and what does not fit scrolls inside its own box */
@media (min-width:1000px) and (min-height:560px){.slide{height:100vh;height:100svh}}
@media (max-width:1000px){
 .rail{display:none}.dock .title{display:none}
 .fit{min-height:38vh}
 .kpis.four,.kpis.three,.two,.two.real,.two.charts,.demo-main,.pick-main,.cards,.pair,.trio{grid-template-columns:minmax(0,1fr)}
 .tpls{grid-template-columns:minmax(0,1fr)}
 .slide{padding-top:52px;padding-bottom:72px}
 .band{grid-template-columns:repeat(3,minmax(0,1fr))}
 .face{display:block;overflow-x:auto;max-width:100%}
 .face th,.face td{white-space:nowrap}
 .band img:nth-child(n+6){display:none}
 .vs{grid-template-columns:minmax(3.4rem,24%) minmax(0,1fr) auto minmax(0,1fr)}
}
/* a short screen (up to a 768-pixel-high projector): the demonstration keeps its three steps */
@media (max-height:860px) and (min-width:1000px){
 #demo .lead{display:none}
 #stage-1{display:flex;align-items:baseline;gap:.7rem;flex-wrap:wrap;font-size:clamp(1rem,2.1vh,1.4rem)}
 #stage-1 h3{display:contents}
 #stage-1 .plain{order:1;font-size:clamp(.95rem,1.9vh,1.2rem)}
 #stage-1 .meta{order:2;margin-left:auto}
 .read-line small{display:none}
 .read-line img{height:clamp(1.7rem,4vh,3.6rem)}
 .chip img{height:clamp(1.7rem,3.8vh,3.2rem)}
}
@media (max-height:680px) and (min-width:1000px){
 .kpi{padding:.45rem .9rem}.kpis{gap:.45rem}.kpi>small{font-size:.76rem}
 .card{padding:.5rem .9rem}
}
/* a very short screen: the page chooser goes (下一题 and the tabs remain) */
@media (max-height:640px) and (min-width:1000px){#demo .strip{display:none}}
@media print{.bar,.dock,.rail{display:none}.slide{min-height:100vh;page-break-after:always}}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important;scroll-behavior:auto!important}}
"""

JS = r"""
(function () {
  "use strict";
  var SUPER = {"0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹", "-": "⁻"};
  function powers(text) {
    return String(text == null ? "" : text).replace(/\^(-?\d+)/g, function (match) {
      var out = "", i;
      for (i = 1; i < match.length; i += 1) { out += SUPER[match.charAt(i)] || match.charAt(i); }
      return out;
    });
  }
  function pretty(text) { return powers(text).replace(/\*/g, "×").replace(/\//g, "÷").replace(/-/g, "−"); }
  function written(text) { return powers(text).replace(/\*/g, "×").replace(/-/g, "−"); }
  function ms(value) { return value == null ? "" : (value < 1 ? value.toFixed(2) : String(Math.round(value))) + " ms"; }
  function byId(id) { return document.getElementById(id); }
  function node(tag, cls, text) {
    var element = document.createElement(tag);
    if (cls) { element.className = cls; }
    if (text != null) { element.textContent = text; }
    return element;
  }
  function served() { return /^https?:$/.test(location.protocol); }
  function find(list, id) {
    for (var i = 0; i < list.length; i += 1) { if (list[i].id === id) { return list[i]; } }
    return null;
  }

  var data = {strip: [], pick: []};
  var block = byId("showcase-data");
  if (block) { try { data = JSON.parse(block.textContent); } catch (error) { data = {strip: [], pick: []}; } }
  Array.prototype.forEach.call(document.querySelectorAll("a.live"), function (link) { link.hidden = !served(); });

  // ---- turning the pages
  var slides = Array.prototype.slice.call(document.querySelectorAll("section.slide"));
  var rail = Array.prototype.slice.call(document.querySelectorAll(".rail a"));
  var hooks = {}, current = -1;
  function update() {
    byId("count").textContent = (current + 1) + " / " + slides.length;
    byId("dock-title").textContent = slides[current].getAttribute("data-title") || "";
    rail.forEach(function (link, index) {
      if (index === current) { link.setAttribute("aria-current", "page"); } else { link.removeAttribute("aria-current"); }
    });
    slides.forEach(function (slide, index) { slide.classList.toggle("active", index === current); });
  }
  function hook(id) { return current >= 0 && hooks[slides[current].id] ? hooks[slides[current].id] : null; }
  function settle(index, scroll) {
    index = Math.max(0, Math.min(slides.length - 1, index));
    if (index === current) { return; }
    var leaving = hook();
    if (leaving && leaving.leave) { leaving.leave(); }
    current = index;
    update();
    if (scroll) { slides[index].scrollIntoView({block: "start"}); }
    try { history.replaceState(null, "", "#" + slides[index].id); } catch (error) { /* a page opened as a file keeps its address */ }
    var entering = hook();
    if (entering && entering.enter) { entering.enter(); }
  }
  function forward() {
    var here = hook();
    if (here && here.next && here.next()) { return; }
    settle(current + 1, true);
  }
  function fullscreen() {
    try {
      var pending = document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
      if (pending && pending.catch) { pending.catch(function () {}); }
    } catch (error) { /* not allowed here */ }
  }
  document.addEventListener("keydown", function (event) {
    var tag = event.target && event.target.tagName, key = event.key;
    if (event.ctrlKey || event.metaKey || event.altKey) { return; }
    if ((tag === "BUTTON" || tag === "A" || tag === "INPUT" || tag === "TEXTAREA") && (key === " " || key === "Enter")) { return; }
    if (key === "ArrowRight" || key === "ArrowDown" || key === "PageDown" || key === " " || key === "Enter") { event.preventDefault(); forward(); }
    else if (key === "ArrowLeft" || key === "ArrowUp" || key === "PageUp") { event.preventDefault(); settle(current - 1, true); }
    else if (key === "Home") { event.preventDefault(); settle(0, true); }
    else if (key === "End") { event.preventDefault(); settle(slides.length - 1, true); }
    else if (key === "f" || key === "F") { fullscreen(); }
  });
  // after a click the keys belong to the deck again, not to the button that was clicked
  document.addEventListener("click", function (event) {
    var button = event.target.closest && event.target.closest("button");
    if (button) { button.blur(); }
  });
  Array.prototype.forEach.call(document.querySelectorAll(".rail a"), function (link, index) {
    link.addEventListener("click", function (event) { event.preventDefault(); settle(index, true); });
  });
  byId("prev").addEventListener("click", function () { settle(current - 1, true); });
  byId("next").addEventListener("click", forward);
  Array.prototype.forEach.call(document.querySelectorAll("#fullscreen, #fullscreen-end"), function (button) { button.addEventListener("click", fullscreen); });
  if ("IntersectionObserver" in window) {
    var observer = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting && entry.intersectionRatio >= 0.3) { settle(slides.indexOf(entry.target), false); }
      });
    }, {threshold: [0.3]});
    slides.forEach(function (slide) { observer.observe(slide); });
  }
  var touch = null;
  document.addEventListener("touchstart", function (event) {
    touch = event.touches.length === 1 && !(event.target.closest && event.target.closest(".strip")) ? {x: event.touches[0].clientX, y: event.touches[0].clientY} : null;
  }, {passive: true});
  document.addEventListener("touchend", function (event) {
    if (!touch) { return; }
    var dx = event.changedTouches[0].clientX - touch.x, dy = event.changedTouches[0].clientY - touch.y;
    touch = null;
    if (Math.abs(dx) > 70 && Math.abs(dx) > 2 * Math.abs(dy)) { if (dx < 0) { forward(); } else { settle(current - 1, true); } }
  }, {passive: true});

  // a picture as large as its area allows, keeping its shape: the boxes are drawn over it
  function fit(area, paper, width, height) {
    if (!area || !paper || !width || !height) { return; }
    var scale = Math.min(area.clientWidth / width, area.clientHeight / height);
    paper.style.width = Math.floor(width * scale) + "px";
    paper.style.height = Math.floor(height * scale) + "px";
  }
  function watch(area, paper, record) {
    if (!area || !paper) { return; }
    fit(area, paper, record.page.w, record.page.h);
    if (area.__watched) { return; }
    area.__watched = true;
    if ("ResizeObserver" in window) { new ResizeObserver(function () { fit(area, paper, paper.__w || 1, paper.__h || 1); }).observe(area); }
    else { window.addEventListener("resize", function () { fit(area, paper, paper.__w || 1, paper.__h || 1); }); }
  }
  function rects(record) {
    var w = record.page.w, h = record.page.h;
    return record.boxes.map(function (b) {
      return '<rect x="' + (b[0] * w).toFixed(2) + '" y="' + (b[1] * h).toFixed(2) + '" width="' + (b[2] * w).toFixed(2) + '" height="' + (b[3] * h).toFixed(2) + '"/>';
    }).join("");
  }

  // ---- the demonstration: one page, three steps
  var Demo = (function () {
    var box = byId("demo");
    if (!box || !data.strip.length) { return {enter: function () {}, leave: function () {}, next: function () { return false; }}; }
    var paper = byId("demo-paper"), image = byId("demo-img"), svg = byId("demo-boxes"), area = byId("demo-fit");
    var stages = [byId("stage-1"), byId("stage-2"), byId("stage-3")];
    var rows = byId("read-lines"), steps = byId("demo-steps"), answer = byId("demo-answer"), hint = byId("demo-hint");
    var strip = byId("demo-strip"), loopButton = byId("demo-loop");
    var record = data.strip[0], stage = 0, timers = [], typer = null, loop = false, kind = "all";

    function later(delay, work) { timers.push(setTimeout(work, delay)); }
    function stop() { timers.forEach(clearTimeout); timers = []; if (typer) { clearInterval(typer); typer = null; } }
    function shown() {
      return kind === "all" ? data.strip : data.strip.filter(function (rec) { return rec.kind === kind || (kind === "real" && rec.set === "real"); });
    }
    function addRow(index) {
      var line = record.lines[index], row = node("div", "read-line"), code = node("code"), meta = node("small");
      if (line.crop) { var img = node("img"); img.src = line.crop.src; img.alt = "手写的一行"; row.appendChild(img); } else { row.appendChild(node("span")); }
      if (line.repair) { meta.className = "warn"; meta.textContent = line.repair; }
      else if (line.latex) { meta.textContent = "LaTeX：" + line.latex + (line.ms ? " · " + ms(line.ms) : ""); }
      else { meta.textContent = (line.score != null ? "置信度 " + Math.round(100 * line.score) + "%" : "") + (line.ms ? (line.score != null ? " · " : "") + ms(line.ms) : ""); }
      row.appendChild(code); row.appendChild(meta);
      rows.appendChild(row);
      return code;
    }
    function fillRows() {
      rows.replaceChildren();
      record.lines.forEach(function (line, index) { addRow(index).textContent = pretty(line.text); });
    }
    function typeNext(index, instant) {
      if (index >= record.lines.length) { later(instant ? 0 : 420, function () { reach(3, instant); }); return; }
      var code = addRow(index), text = pretty(record.lines[index].text), count = 0;
      if (instant) { code.textContent = text; typeNext(index + 1, true); return; }
      typer = setInterval(function () {
        count += 1; code.textContent = text.slice(0, count);
        if (count >= text.length) { clearInterval(typer); typer = null; later(280, function () { typeNext(index + 1, false); }); }
      }, 34);
    }
    function reach(next, instant) {
      stage = next;
      stages[next - 1].classList.add("on");
      if (next === 1) {
        paper.classList.add("found");
        byId("text-locate").textContent = "找到 " + record.lines.length + " 行，画上框";
        byId("meta-locate").textContent = ms(record.ms.locate);
      } else if (next === 2) {
        byId("meta-ocr").textContent = ms(record.ms.ocr) + " · " + (record.model === "formula" ? "手写公式模型" : "文字识别模型");
        typeNext(0, instant);
      } else {
        var wrong = record.ok === false;
        answer.className = "answer" + (wrong ? " warn" : "");
        answer.textContent = written(record.display || record.answer || "（没有解出）");
        if (wrong && record.expected) { answer.textContent += "　（应为 " + written(record.expected) + "）"; }
        byId("meta-solve").textContent = ms(record.ms.solve) + " · 合计 " + ms(record.ms.total);
        record.steps.forEach(function (step, index) {
          var item = node("li", "", written(step));
          steps.appendChild(item);
          later(instant ? 0 : 180 + 220 * index, function () { item.classList.add("in"); });
        });
        if (wrong) {
          var why = node("li", "", record.cause + (record.set === "real" ? "：斜杠写得太短，被当成了 1" : ""));
          steps.appendChild(why);
          later(instant ? 0 : 180 + 220 * record.steps.length, function () { why.classList.add("in"); });
        }
        if (loop) { later(3800 + 300 * record.steps.length, nextSample); }
      }
      hint.textContent = next < 3 ? "按 → 走下一步" : (loop ? "连播中：马上换下一题" : "按 → 翻到下一页");
    }
    function load(rec) {
      stop(); record = rec || record || data.strip[0]; stage = 0;
      image.src = record.page.src; image.alt = "手写的一页";
      svg.setAttribute("viewBox", "0 0 " + record.page.w + " " + record.page.h);
      svg.innerHTML = rects(record);
      paper.classList.remove("found");
      paper.__w = record.page.w; paper.__h = record.page.h;
      stages.forEach(function (item) { item.classList.remove("on"); });
      byId("meta-locate").textContent = ""; byId("meta-ocr").textContent = ""; byId("meta-solve").textContent = "";
      byId("text-locate").textContent = "……";
      rows.replaceChildren(); steps.replaceChildren();
      answer.textContent = ""; answer.className = "answer";
      drawStrip();
      watch(area, paper, record);
    }
    function play(rec) { load(rec); later(350, function () { reach(1, false); }); later(1500, function () { reach(2, false); }); }
    function nextSample() {
      var list = shown(), at = list.indexOf(record);
      play(list[(at + 1) % list.length]);
    }
    function drawStrip() {
      strip.replaceChildren();
      shown().forEach(function (rec) {
        var button = node("button", "chip" + (rec.ok ? "" : " wrong"));
        button.type = "button"; button.title = rec.template || rec.id;
        var img = node("img"); img.src = rec.page.src; img.alt = "";
        button.appendChild(img);
        button.appendChild(node("span", "", pretty((rec.lines[0] && rec.lines[0].text) || rec.id) + (rec.lines.length > 1 ? " …" : "")));
        if (rec === record) { button.setAttribute("aria-current", "true"); }
        button.addEventListener("click", function () { play(rec); });
        strip.appendChild(button);
      });
    }
    function step() {
      if (stage >= 3) { return false; }
      stop();
      if (stage === 2) { fillRows(); }
      reach(stage + 1, true);
      return true;
    }
    byId("demo-play").addEventListener("click", function () { play(); });
    byId("demo-next").addEventListener("click", nextSample);
    loopButton.addEventListener("click", function () {
      loop = !loop; loopButton.setAttribute("aria-pressed", String(loop));
      hint.textContent = loop ? "连播中：马上换下一题" : "按 → 翻到下一页";
      if (loop && stage >= 3) { later(900, nextSample); }
    });
    Array.prototype.forEach.call(byId("demo-tabs").querySelectorAll(".tab"), function (tab) {
      tab.addEventListener("click", function () {
        kind = tab.getAttribute("data-kind");
        Array.prototype.forEach.call(byId("demo-tabs").querySelectorAll(".tab"), function (item) {
          if (item === tab) { item.setAttribute("aria-current", "true"); } else { item.removeAttribute("aria-current"); }
        });
        if (shown().indexOf(record) < 0) { play(shown()[0]); } else { drawStrip(); }
      });
    });
    byId("demo-tabs").querySelector('.tab[data-kind="all"]').setAttribute("aria-current", "true");
    return {
      play: play,
      enter: function () { if (stage < 3) { play(); } else { fit(area, paper, record.page.w, record.page.h); } },
      leave: stop,
      next: step,
    };
  })();
  hooks.demo = Demo;

  // a kind of problem on the scope page: show a page of that kind being solved
  document.addEventListener("click", function (event) {
    var link = event.target.closest && event.target.closest("a.tpl[data-sample]");
    if (!link) { return; }
    event.preventDefault();
    var rec = find(data.strip, link.getAttribute("data-sample"));
    if (!rec) { return; }
    for (var index = 0; index < slides.length; index += 1) { if (slides[index].id === "demo") { break; } }
    if (index !== current) { settle(index, true); }
    Demo.play(rec);
  });

  // ---- draw a page from the test set: what did it read, was the answer right
  var Pick = (function () {
    var box = byId("pick");
    if (!box || !data.pick.length) { return {enter: function () {}, leave: function () {}, next: function () { return false; }}; }
    var paper = byId("pick-paper"), image = byId("pick-img"), svg = byId("pick-boxes"), area = byId("pick-fit");
    var record = null, shownYet = false, drawn = 0, right = 0, recent = [];
    function score() {
      byId("score-drawn").textContent = String(drawn);
      byId("score-right").textContent = String(right);
      byId("score-rate").textContent = drawn ? Math.round(100 * right / drawn) + "%" : "–";
    }
    function draw() {
      var pool = data.pick.filter(function (rec) { return recent.indexOf(rec.id) < 0; });
      if (!pool.length) { recent = []; pool = data.pick; }
      record = pool[Math.floor(Math.random() * pool.length)];
      recent.push(record.id);
      if (recent.length > 12) { recent.shift(); }
      shownYet = false; drawn += 1;
      image.src = record.page.src; image.alt = "合成测试页";
      svg.setAttribute("viewBox", "0 0 " + record.page.w + " " + record.page.h);
      svg.innerHTML = "";
      paper.classList.remove("found");
      paper.__w = record.page.w; paper.__h = record.page.h;
      byId("pick-result").hidden = true;
      byId("pick-draw").disabled = true; byId("pick-reveal").disabled = false;
      watch(area, paper, record);
      score();
    }
    function reveal() {
      if (shownYet || !record) { return false; }
      shownYet = true;
      if (record.ok) { right += 1; }
      svg.innerHTML = rects(record);
      paper.classList.add("found");
      var host = byId("pick-read"), same = record.truth.length === record.read.length && record.truth.every(function (text, index) { return text === record.read[index]; });
      host.replaceChildren();
      host.appendChild(node("span", "", (same ? "读到：" : "写的是：") + pretty(record.truth.join("　"))));
      if (!same) { host.appendChild(node("span", record.ok ? "tk" : "tk ch", "读成了：" + pretty(record.read.join("　") || "（没有找到算式）"))); }
      var answer = byId("pick-answer");
      answer.className = "answer" + (record.ok ? "" : " warn");
      answer.textContent = (record.ok ? "✓ " : "✗ ") + written(record.display || "（没有解出）") + (record.ok ? "" : "　应为 " + written(record.answer));
      byId("pick-cause").textContent = (record.ok ? "解对了" : "没解对：" + (record.cause || "")) + " · 用时 " + ms(record.ms && record.ms.total);
      byId("pick-result").hidden = false;
      byId("pick-draw").disabled = false; byId("pick-reveal").disabled = true;
      score();
      return true;
    }
    byId("pick-draw").addEventListener("click", draw);
    byId("pick-reveal").addEventListener("click", reveal);
    return {
      enter: function () { if (!record) { draw(); } else { fit(area, paper, record.page.w, record.page.h); } },
      leave: function () {},
      next: function () { if (!record) { draw(); } else if (!reveal()) { draw(); } return true; },
    };
  })();
  hooks.pick = Pick;

  // ---- the live server, when this page is served by it: numbers only, never a picture
  if (served()) {
    var live = byId("live-state");
    var brief = function (text) { return String(text || "").split("（")[0]; };
    setInterval(function () {
      fetch("/api/state", {cache: "no-store"}).then(function (response) { return response.ok ? response.json() : null; }).then(function (state) {
        if (!state || !live) { return; }
        live.hidden = false;
        live.textContent = "实时服务：运行中 · 后端 " + brief(state.backend) + " · " + Number(state.fps || 0).toFixed(1) + " 帧/秒"
          + (state.found ? " · 读到 " + (state.lines || []).length + " 行" : "")
          + (state.error ? " · " + state.error : "");
      }).catch(function () { if (live) { live.hidden = true; } });
    }, 2000);
  }

  var start = -1;
  if (location.hash) {
    slides.forEach(function (slide, index) { if ("#" + slide.id === location.hash) { start = index; } });
  }
  settle(start >= 0 ? start : 0, true);
})();
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(R.REPO / "output" / "equations-showcase.html"), help="输出的 html 文件")
    parser.add_argument("--unit-tests", type=int, default=None, metavar="N", help="单独运行单元测试得到的通过项数，写进页面；不给则写“–”")
    parser.add_argument("--root", default=str(R.REPO), help="数据根目录（测试时换成别的目录）")
    args = parser.parse_args(argv)
    args.no_photos = True  # the bundled photos go through the original recogniser: not needed here
    R.REPO = Path(args.root)
    C = collect(args)
    strip, pick = records(C)
    page = build(C, strip, pick)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf8")
    print("wrote %s: %.2f MB, %d pages to replay, %d to draw, %d numbers, %d result files read" % (
        out, out.stat().st_size / 1e6, len(strip), len(pick), len(R.NUM.values), C.get("read_files") or 0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
