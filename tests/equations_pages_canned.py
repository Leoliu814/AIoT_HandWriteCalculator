"""The two web pages against canned states: no OCR model, no camera.

    cd <repo> && .venv/bin/python tests/equations_pages_canned.py

A small server in this process serves the real page HTML (the nonce replaced, under the same
Content-Security-Policy as equations_live.py); its /api/state is whatever the check last set,
/stream answers one small JPEG and /api/capture freezes a canned result. A headless Chrome then
reads the test page (/) and the demo page (/demo) for each state:
  a page with several problems (one row per problem: its line(s), then its display, or its issue
  in the warn colour), an equation with two roots (exact and approximate: the display only),
  a function with a power, arithmetic with decimals and powers, lines without a confidence
  (no bar, no percentage, never "low"), camera hints (only while nothing is on display, in flow
  under the preview, never over the picture), a long backend label (it wraps), the vote texts,
  and the frozen capture card (the same rows).
For each state: what the DOM shows agrees with the state, no page error / console error /
failed request, and no horizontal overflow at 360, 390, 1024 and 1440 px.
"""

import json
import re
import secrets
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np
from playwright.sync_api import BrowserType, Page, sync_playwright

_original_launch = BrowserType.launch
_original_resize = Page.set_viewport_size


def launch(self, *args, **kwargs):
    kwargs.setdefault("channel", "chrome")  # the installed Google Chrome, no Chromium download
    return _original_launch(self, *args, **kwargs)


def set_viewport_size(self, size):
    """Resize, then wait two animation frames so that ResizeObserver-driven layout has run."""
    _original_resize(self, size)
    self.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")


BrowserType.launch = launch
Page.set_viewport_size = set_viewport_size

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "papermind" / "equations" / "web"
BACKEND = "formula（PP-FormulaNet_plus-S，2 线程，手写公式）"
DIAG = {"mean": 31.8, "std": 2.1, "sharpness": 43.2, "ink": 0.0, "advice": ["画面太暗：检查镜头是否被挡、纸面是否有光"]}
SUPER = dict(zip("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻"))
WIDTHS = ((360, 640), (390, 844), (1024, 768), (1440, 900))
STATUS = {"waiting": "等待画面", "stable": "稳定", "reading": "识别中", "none": "未发现算式", "invalid": "无法求解"}
KIND = {"test": {"equation": "一元一次方程", "function": "函数求值", "arithmetic": "算式", "problems": "多道题", "unknown": "未识别类型"},
        "demo": {"equation": "一元一次方程", "function": "函数求值", "arithmetic": "算术批改", "problems": "多道题", "unknown": "未识别类型"}}


def powers(text):
    return re.sub(r"\^(-?\d+)", lambda match: "".join(SUPER[ch] for ch in match.group(1)), text or "")


def pretty(text):
    """What the pages write for a recognised line: x^2 as x², × ÷ − where the state has * / -."""
    return powers(text).replace("*", "×").replace("/", "÷").replace("-", "−")


def written(text):
    """What the pages write for a text the solver wrote (answers, results): the same, but / stays,
    it is a fraction bar there (x = 47/5)."""
    return powers(text).replace("*", "×").replace("-", "−")


def flat(text):
    return " ".join((text or "").split())


def noscore(item):
    return bool(item.get("noscore") or (item.get("ocr") or {}).get("noscore"))


def line(text, raw=None, score=1.0, unscored=True, where="both", repaired=None, top=0.1):
    """A recognised line. `where` says where the no-confidence flag sits: the line, its ocr, or both."""
    item = {
        "text": text, "normalized": text, "score": score, "repaired": repaired is not None,
        "repair": repaired or "", "edits": 0, "angle": 0,
        "quad": [[0.08, top], [0.62, top], [0.62, top + 0.08], [0.08, top + 0.08]],
    }
    if raw is not None or where == "ocr":
        item["ocr"] = {"raw": raw} if raw is not None else {}
    if unscored:
        if where in ("both", "line"):
            item["noscore"] = True
        if where in ("both", "ocr"):
            item["ocr"]["noscore"] = True
    return item


def state(frames, **fields):
    base = {
        "status": "stable", "found": True, "stable": True, "run": 6, "needed": 2,
        "lines": [], "kind": "equation", "solution": None, "display": "", "answer": "", "steps": [], "issue": "",
        "source": "local/equations/probe（图片 12/300）", "backend": BACKEND, "frames": frames, "fps": 4.0,
        "support": 0.83, "confidence": 1.0, "votes": 5, "window_votes": 6, "candidates": [], "ms": 38.5,
        "held": 2.4, "window": 1.0, "error": "",
    }
    base.update(fields)
    return base


PROBLEMS = [
    {
        "kind": "equation", "lines": ["x^2+3x-5=7"],
        "solution": {"roots": ["(−3+√57)/2", "(−3−√57)/2"], "approximate": ["2.27", "−5.27"]},
        "display": "x ≈ 2.27 或 x ≈ −5.27",
        "steps": ["x² + 3x − 12 = 0", "x = (−3 ± √57)/2", "x ≈ 2.27 或 x ≈ −5.27"], "issue": "",
    },
    {
        "kind": "function", "lines": ["f(x)=3x^3+16/4+3.5", "f(7)="], "solution": {"value": "1057.5", "at": "7"},
        "display": "f(7) = 1057.5",
        "steps": ["f(7) = 3×7³ + 16÷4 + 3.5", "f(7) = 1029 + 4 + 3.5", "f(7) = 1057.5"], "issue": "",
    },
    {
        "kind": "arithmetic", "lines": ["4^3+16*5-8="],
        "solution": {"mode": "calc", "expression": "4³+16×5−8", "result": "136", "correct": None},
        "display": "4³+16×5−8 = 136  ✓", "steps": ["4³ + 16×5 − 8 = 64 + 80 − 8 = 136"], "issue": "",
    },
    {"kind": "unknown", "lines": ["x="], "solution": None, "display": "", "steps": [], "issue": "没有识别到算式"},
]
PROBLEM_LINES = [
    line("x^2+3x-5=7", "x^{2}+3x-5=7", top=0.08),
    line("f(x)=3x^3+16/4+3.5", "f(x)=3x^{3}+16/4+3.5", where="ocr", top=0.18),
    line("f(7)=", "f(7)=", where="ocr", top=0.28),
    line("4^3+16*5-8=", "4^{3}+16*5-8=", repaired="等号后缺少数字", top=0.38),
    line("x=", "x=", top=0.48),
]
PROBLEM_STEPS = [
    "1. x² + 3x − 12 = 0", "1. x = (−3 ± √57)/2", "1. x ≈ 2.27 或 x ≈ −5.27",
    "2. f(7) = 3×7³ + 16÷4 + 3.5", "2. f(7) = 1029 + 4 + 3.5", "2. f(7) = 1057.5",
    "3. 4³ + 16×5 − 8 = 64 + 80 − 8 = 136",
]
ARITHMETIC = {"lines": [
    {"mode": "calc", "expression": "15.8+3.5×2", "result": "22.8", "correct": None},
    {"mode": "check", "expression": "4³+16×5−8", "answer": "136", "result": "136", "correct": True},
]}
NOTHING = dict(status="none", found=False, stable=False, kind="unknown", lines=[], run=0, held=0.0, support=0.0,
               votes=0, display="", steps=[], issue="未发现算式，请将手写算式完整放入画面")
LINEAR = dict(lines=[line("5x+4=19", "5x+4=19", top=0.1)], solution={"x": 3}, display="x = 3", answer="x=3",
              steps=["5x = 15", "x = 3"])
SCENARIOS = [  # (name, state, options): options["capture"] also checks the frozen capture card of this state
    ("problems", state(101, kind="problems", solution={"problems": PROBLEMS}, lines=PROBLEM_LINES, steps=PROBLEM_STEPS),
     {"capture": True}),
    ("roots_exact", state(
        102, lines=[line("x^2-4=0", "x^{2}-4=0", top=0.12)], solution={"roots": ["2", "−2"], "approximate": []},
        display="x = 2 或 x = −2", answer="x=2", steps=["x² − 4 = 0", "(x − 2)(x + 2) = 0", "x = 2 或 x = −2"]),
     {"capture": True}),
    ("roots_approx", state(
        103, lines=[line("x^2+3x-5=7", "x^{2}+3x-5=7", top=0.12)],
        solution={"roots": ["(−3+√57)/2", "(−3−√57)/2"], "approximate": ["2.27", "−5.27"]},
        display="x ≈ 2.27 或 x ≈ −5.27", answer="",
        steps=["x² + 3x − 12 = 0", "x = (−3 ± √57)/2", "x ≈ 2.27 或 x ≈ −5.27"]), {}),
    ("function_reading", state(
        104, kind="function", status="reading", stable=False, held=0.6, support=0.5, votes=3,
        lines=[line("f(x)=3x^3+16/4+3.5", "f(x)=3x^{3}+16/4+3.5", where="ocr", top=0.1),
               line("f(7)=", None, where="ocr", top=0.2)],
        solution={"value": "1057.5", "at": "7"}, display="f(7) = 1057.5", answer="1057.5",
        steps=["f(7) = 3×7³ + 16÷4 + 3.5", "f(7) = 1029 + 4 + 3.5", "f(7) = 1057.5"],
        candidates=[{"lines": ["f(x)=3x^3+16/4+3.6", "f(7)="], "share": 0.17, "answer": ""}]), {}),
    ("arithmetic", state(
        105, kind="arithmetic",
        lines=[line("15.8+3.5*2=", None, score=0.93, unscored=False, top=0.1),
               line("4^3+16*5-8=", "4^{3}+16\\times 5-8", score=1.0, repaired="等号后缺少数字", top=0.2)],
        solution=ARITHMETIC, display="15.8+3.5×2 = 22.8；4³+16×5−8 = 136  ✓", answer="22.8；136",
        steps=["15.8 + 3.5×2 = 15.8 + 7 = 22.8", "4³ + 16×5 − 8 = 64 + 80 − 8 = 136  ✓"]), {"capture": True}),
    ("noscore_low_score", state(
        106, lines=[line("5x+4=19", "5x+4=19", score=0.3, top=0.1)], solution={"x": 3}, display="x = 3", answer="x=3",
        steps=["5x = 15", "x = 3"], confidence=0.3), {}),  # no confidence reported: a low score is never flagged
    ("diag_none", state(107, diag=DIAG, **NOTHING), {}),
    ("diag_reading", state(108, diag=DIAG, **dict(NOTHING, status="reading")), {}),
    ("diag_stable", state(109, diag=DIAG, **LINEAR), {}),  # something is on display: no hints
    ("problems_reading", state(
        110, kind="problems", status="reading", stable=False, held=0.4, support=0.5, votes=3,
        solution={"problems": PROBLEMS}, lines=PROBLEM_LINES, steps=PROBLEM_STEPS), {}),
    ("problems_empty", state(
        111, diag=DIAG, solution={"problems": []}, **NOTHING), {}),  # the key is there while nothing was read
    ("fraction", state(  # / is an operator in the line, a fraction bar in the answer
        112, lines=[line("5x-8=39", "5x-8=39", top=0.1)], solution={"x": "47/5"}, display="x = 47/5", answer="x=47/5",
        steps=["5x = 47", "x = 47/5"]), {"capture": True}),
    ("arithmetic_fraction", state(
        113, kind="arithmetic", lines=[line("22/4=", None, score=0.9, unscored=False, top=0.1)],
        solution={"lines": [{"mode": "calc", "expression": "22/4", "result": "11/2", "correct": None}]},
        display="22/4 = 11/2", answer="11/2", steps=["22/4 = 11/2 = 5.5"]), {}),
]


class Canned:
    def __init__(self):
        self.lock = threading.Lock()
        self.state = {}
        self.frozen = None
        self.capture = None
        image = np.full((180, 320, 3), 235, np.uint8)
        cv2.rectangle(image, (40, 60), (280, 120), (60, 60, 60), 3)
        self.jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def security(self, script=""):
        """The headers of equations_live.py: the inline page script is allowed by a per-response nonce."""
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
                         "connect-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'" + script)

    def reply(self, payload, mime="application/json; charset=utf-8", status=200, script=""):
        if not isinstance(payload, bytes):
            payload = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(payload)))
        self.security(script)
        self.end_headers()
        try:
            self.wfile.write(payload)
        except OSError:
            self.close_connection = True

    def page(self, path):
        nonce = secrets.token_urlsafe(16)
        body = path.read_text(encoding="utf8").replace("__NONCE__", nonce).encode("utf8")
        self.reply(body, "text/html; charset=utf-8", script="; script-src 'nonce-%s'" % nonce)

    def do_GET(self):
        path = urlsplit(self.path).path
        canned = self.server.canned
        if path in ("/", "/test"):
            return self.page(WEB / "index.html")
        if path == "/demo":
            return self.page(WEB / "demo.html")
        if path == "/api/state":
            with canned.lock:
                snapshot = dict(canned.state, frozen=canned.frozen)
            return self.reply(snapshot)
        if path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Connection", "close")
            self.security()
            self.end_headers()
            self.close_connection = True
            try:
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(canned.jpeg)
                                 + canned.jpeg + b"\r\n")
            except OSError:
                pass
            return
        if path == "/favicon.ico":
            self.send_response(204)
            self.security()
            self.end_headers()
            return
        if path in ("/report", "/report/data"):
            return self.reply("<!doctype html><title>PaperMind · 统计报告</title>".encode("utf8"), "text/html; charset=utf-8")
        return self.reply({"error": "Not found"}, status=404)

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        canned = self.server.canned
        path = urlsplit(self.path).path
        if path == "/api/capture":
            with canned.lock:
                canned.frozen = canned.capture
            return self.reply(canned.capture or {"ok": False, "message": "nothing canned"}, status=200 if canned.capture else 503)
        if path == "/api/capture/clear":
            with canned.lock:
                canned.frozen = None
            return self.reply({"ok": True})
        return self.reply({"error": "Not found"}, status=404)


DOM = """() => {
    const text = (selector, scope = document) => { const el = scope.querySelector(selector); return el ? el.innerText : null; };
    const rect = (el) => { const r = el.getBoundingClientRect(); return [Math.round(r.left), Math.round(r.top), Math.round(r.right), Math.round(r.bottom)]; };
    const lines = (host) => [...host.querySelectorAll('.line')].map((item) => ({code: text('code', item), score: text('.score', item),
        bar: Boolean(item.querySelector('.bar-score')), low: item.querySelectorAll('.low').length,
        raw: [...item.querySelectorAll('.raw')].map((el) => [el.className, el.innerText])}));
    const probs = (host) => [...host.querySelectorAll('.prob')].map((row) => [text('code', row), text('.result', row), row.querySelector('.result').className]);
    const rows = (host) => [...host.querySelectorAll('.row')].map((row) => [row.className, text('.expr', row), text('.verdict', row), text('.fix', row)]);
    const pin = document.getElementById('pin'), advice = document.getElementById('advice'), answer = document.getElementById('answer');
    const support = document.getElementById('support');
    const sizes = [...answer.querySelectorAll('.rows')].map((el) => getComputedStyle(el).fontSize);
    return {
        frames: text('#frames'), status: document.getElementById('status').className, statusText: text('#status'),
        run: text('#run'), kind: text('#kind'), issue: text('#issue'), backend: text('#backend'),
        lines: lines(document.getElementById('lines')),
        answer: text('#answer'), answerClass: answer.className, answerRect: rect(answer), sizes,
        probs: probs(answer), rows: rows(answer),
        steps: [...document.querySelectorAll('#steps li')].map((li) => li.innerText),
        support: support ? {hidden: support.hidden, text: text('#support-text'), low: support.classList.contains('low'),
                            bar: document.getElementById('support-bar').style.width} : null,
        candidates: text('#candidates'),
        advice: {hidden: advice.hidden, text: advice.innerText, rect: advice.hidden ? null : rect(advice)},
        frame: rect(document.getElementById('frame')), aside: rect(document.querySelector('aside')),
        boxes: document.querySelectorAll('#boxes polygon').length,
        pin: {hidden: pin.hidden, meta: text('#pin-meta'), kind: text('#pin-kind'),
              lines: lines(document.getElementById('pin-lines')),
              answer: text('#pin-answer'), probs: probs(document.getElementById('pin-answer')),
              rows: rows(document.getElementById('pin-answer')),
              steps: [...pin.querySelectorAll('#pin-steps li')].map((li) => li.innerText), issue: text('#pin-issue')},
    };
}"""

LAYOUT = """() => {
    const vw = window.innerWidth;
    const clipped = (el) => {  // inside something that scrolls or clips sideways: not the page's problem
        for (let node = el.parentElement; node && node !== document.body; node = node.parentElement) {
            if (/(auto|scroll|hidden)/.test(getComputedStyle(node).overflowX) && node.getBoundingClientRect().right <= vw + 1) return true;
        }
        return false;
    };
    const wide = [];
    for (const el of document.querySelectorAll('body *')) {
        const r = el.getBoundingClientRect();
        if (r.width && (r.right > vw + 1 || r.left < -1) && !clipped(el)) {
            wide.push(el.tagName.toLowerCase() + (el.id ? '#' + el.id : '.' + String(el.className).split(' ')[0]) + ' [' + Math.round(r.left) + ',' + Math.round(r.right) + ']');
        }
    }
    const all = [];
    for (const el of document.querySelectorAll('body *')) {
        const r = el.getBoundingClientRect();
        if (r.width && r.right > vw + 1 && all.length < 8) all.push(el.tagName.toLowerCase() + (el.id ? '#' + el.id : '.' + String(el.className).split(' ')[0]) + ' [' + Math.round(r.left) + ',' + Math.round(r.right) + ']');
    }
    return {vw, scrollWidth: document.documentElement.scrollWidth, bodyScroll: document.body.scrollWidth, wide, all};
}"""


IDLE = {"waiting": "等待画面", "none": "未发现算式", "invalid": "无法求解", "reading": "识别中", "ended": "无法求解"}


def expected(snapshot, kind, scores=True):
    """What the page must show for this reading: (lines, answer, advice shown). The answer is
    ("text", t) | ("probs", rows) | ("rows", rows)."""
    lines = []
    for item in snapshot.get("lines") or []:
        scored = not noscore(item)
        label = "" if kind == "demo" and (not scored or not scores) else "公式模型" if not scored else "置信度 %d%%" % round(100 * (item.get("score") or 0))
        raw = []
        if kind == "test" and (item.get("ocr") or {}).get("raw"):
            raw.append(["raw model", "模型原文：" + item["ocr"]["raw"]])
        if item.get("repaired"):
            raw.append(["raw", "已自动修正：" + (item.get("text") or "") + "（" + item["repair"] + "），请核对"])
        lines.append({"code": flat(pretty(item.get("normalized") or item.get("text"))), "score": label,
                      "bar": scored and kind == "test", "low": int(scored and kind == "test" and (item.get("score") or 0) < 0.85),
                      "raw": raw})
    solution = snapshot.get("solution") or {}
    problems = solution.get("problems") if isinstance(solution, dict) else None
    items = problems if isinstance(problems, list) and problems else None
    if items:
        text = [[flat(pretty("   ".join(problem["lines"]))), flat(written(problem["display"]) or problem["issue"] or "无法求解"),
                 "result" + ("" if problem["display"] else " warn")] for problem in items]
        table = [["row " + ("ok" if problem["display"] else "na"), flat(pretty("   ".join(problem["lines"]))),
                  flat(written(problem["display"]) or problem["issue"] or "无法求解"), None] for problem in items]
        answer = ("probs", text) if kind == "test" else ("rows", table)
    elif snapshot.get("kind") == "arithmetic" and solution and kind == "demo":
        table = []
        for index, item in enumerate(solution["lines"] if isinstance(solution.get("lines"), list) else [solution]):
            shown = pretty(snapshot["lines"][index]["normalized"]) if item is None else written(
                item["expression"] + (" = " + item["answer"] if item["mode"] == "check" else ""))
            if item is None:
                table.append(["row na", shown, "无法判断", None])
            elif item["correct"] is True:
                table.append(["row ok", shown, "✓ 正确", None])
            elif item["correct"] is False:
                table.append(["row bad", shown, "✗ 错误", "正解 " + written(item["result"])])
            else:
                table.append(["row calc", shown, "= " + written(item["result"]) + ("  " + item["approx"] if item.get("approx") else ""), None])
        answer = ("rows", table)
    elif kind == "demo" and not snapshot.get("solution"):
        answer = ("text", "无法求解" if snapshot.get("found") else IDLE.get(snapshot["status"], "—"))
    else:
        answer = ("text", flat(written(snapshot.get("display")) or snapshot.get("answer") or "—"))
    advice = bool((snapshot.get("diag") or {}).get("advice")) and snapshot["status"] in ("none", "reading") and not snapshot.get("error")
    return lines, answer, advice


def votes(snapshot, kind):
    """The vote texts of a state that polls with a window: (#run, #support text, the status text)."""
    found, stable = snapshot["found"], snapshot["status"] == "stable"
    run = "" if not found else ("已稳定显示 " + str(snapshot["held"]) + " 秒" if stable
                                else "读数还不稳定" if kind == "test" else "读数还不稳定 · " + str(round(100 * snapshot["support"])) + "% 的帧一致")
    scored = any(not noscore(item) for item in snapshot.get("lines") or [])
    support = ("" if not snapshot["window_votes"] else "过去 " + ("%g" % snapshot["window"]) + " 秒读到 " + str(snapshot["window_votes"]) + " 帧，"
               + (str(snapshot["votes"]) + " 帧是这一读法（" + str(round(100 * snapshot["support"])) + "%）"
                  + ("，平均置信度 " + str(round(100 * snapshot["confidence"])) + "%" if scored else "") if found else "还没有一致的读法"))
    name = snapshot["status"]
    status = ("读数不稳 " + str(round(100 * snapshot["support"])) + "%") if kind == "test" and snapshot["window_votes"] and found and name == "reading" \
        else STATUS.get(name, name)
    return run, support, status


def differences(snapshot, shown, kind, live=True):
    """Every difference between the reading and what the page shows (empty when they agree)."""
    lines, answer, advice = expected(snapshot, kind, scores=live)
    bad = []
    host = shown if live else shown["pin"]
    for index, want in enumerate(lines):
        have = host["lines"][index] if index < len(host["lines"]) else {}
        for key in want:
            if have.get(key) != want[key]:
                bad.append(["line %d %s" % (index, key), have.get(key), want[key]])
    if len(host["lines"]) != len(lines):
        bad.append(["line count", len(host["lines"]), len(lines)])
    if list(map(flat, shown["steps"] if live else host["steps"])) != list(map(flat, snapshot.get("steps") or [])):
        bad.append(["steps", shown["steps"] if live else host["steps"], snapshot.get("steps")])
    if answer[0] == "text":
        want = answer[1]
        if flat(host["answer"]) != want:
            bad.append(["answer", host["answer"], want])
    else:
        rows = host["probs"] if answer[0] == "probs" else host["rows"]
        if rows != answer[1]:
            bad.append(["rows", rows, answer[1]])
    if not live:
        return bad
    if snapshot["status"] not in shown["status"].split():
        bad.append(["status", shown["status"], snapshot["status"]])
    if kind == "demo" and shown["boxes"] != len(lines):
        bad.append(["boxes", shown["boxes"], len(lines)])
    if kind == "test" and shown["support"]["hidden"] != (not snapshot["window_votes"]):
        bad.append(["support box", shown["support"]["hidden"]])
    if kind == "test" and flat(shown["support"]["text"]) != flat(votes(snapshot, kind)[1]):
        bad.append(["support text", shown["support"]["text"], votes(snapshot, kind)[1]])
    if flat(shown["run"]) != flat(votes(snapshot, kind)[0]):
        bad.append(["run", shown["run"], votes(snapshot, kind)[0]])
    if flat(shown["statusText"]) != flat(votes(snapshot, kind)[2]):
        bad.append(["status text", shown["statusText"], votes(snapshot, kind)[2]])
    if flat(shown["kind"]) != flat(KIND[kind][snapshot["kind"]] if snapshot["found"] else "—"):
        bad.append(["kind", shown["kind"]])
    if kind == "test" and snapshot.get("candidates"):
        want = "\n".join("其他读法 " + pretty("   ".join(item["lines"])) + "（" + str(round(100 * item["share"])) + "% 的帧）" for item in snapshot["candidates"])
        if flat(shown["candidates"]) != flat(want):
            bad.append(["candidates", shown["candidates"], want])
    if advice != (not shown["advice"]["hidden"]):
        bad.append(["advice shown", not shown["advice"]["hidden"], advice])
    if advice and flat(shown["advice"]["text"]) != flat(" ".join(snapshot["diag"]["advice"])):
        bad.append(["advice text", shown["advice"]["text"]])
    if advice and shown["advice"]["rect"][1] < shown["frame"][3]:
        bad.append(["advice over the picture", shown["advice"]["rect"], shown["frame"]])
    if shown["backend"] != snapshot["backend"]:
        bad.append(["backend", shown["backend"]])
    if answer[0] == "rows":
        box, panel = shown["answerRect"], shown["aside"]
        if box[2] > panel[2] + 1 or box[3] > panel[3] + 1:
            bad.append(["rows outside the panel", box, panel])
    return bad


def overflow(facts):
    return facts["scrollWidth"] > facts["vw"] or facts["bodyScroll"] > facts["vw"] or facts["wide"]


def check_page(browser, base, path, kind, canned):
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    errors, console, failed = [], [], []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on("console", lambda msg: console.append(msg.type + ": " + msg.text) if msg.type in ("error", "warning") else None)
    page.on("requestfailed", lambda req: failed.append(req.url))
    results = {}
    try:
        page.goto(base + path, wait_until="domcontentloaded")
        for name, snapshot, options in SCENARIOS:
            problems, sizes = [], {}
            with canned.lock:
                canned.state, canned.frozen, canned.capture = snapshot, None, None
            page.wait_for_function("(n) => document.getElementById('frames').textContent === String(n)", arg=snapshot["frames"], timeout=8000)
            for width, height in WIDTHS:
                page.set_viewport_size({"width": width, "height": height})
                page.wait_for_timeout(300)  # the 0.2 s score-bar transition, the resize observers
                facts = page.evaluate(LAYOUT)
                if overflow(facts):
                    problems.append(["overflow %d" % width, facts])
                for item in differences(snapshot, page.evaluate(DOM), kind):
                    problems.append([str(width)] + item)
                if page.evaluate(DOM)["sizes"]:
                    sizes[width] = page.evaluate(DOM)["sizes"][0]
                    if width == 1440 and float(sizes[width].rstrip("px")) < 28:  # large, for a projector
                        problems.append(["rows too small %d" % width, sizes[width]])
            results[name] = {"problems": problems, "rows_font": sizes}
            if options.get("capture"):
                frozen = dict(snapshot, found=True, ok=True, votes=5, frames=6, support=0.83, confidence=1.0, message="")
                with canned.lock:
                    canned.capture = frozen
                page.click("#capture")
                page.wait_for_function("() => !document.getElementById('pin').hidden", timeout=8000)
                page.wait_for_function("() => !document.getElementById('capture').disabled", timeout=8000)
                pinned = []
                for width, height in ((390, 844), (1440, 900)):
                    page.set_viewport_size({"width": width, "height": height})
                    page.wait_for_timeout(300)
                    facts = page.evaluate(LAYOUT)
                    if overflow(facts):
                        pinned.append(["overflow %d" % width, facts])
                    for item in differences(frozen, page.evaluate(DOM), kind, live=False):
                        pinned.append([str(width)] + item)
                results[name]["pinned"] = pinned
                page.click("#release")
                page.wait_for_function("() => document.getElementById('pin').hidden", timeout=8000)
    finally:
        page.close()
    return {"states": results, "errors": errors, "console": console,
            "failed": [url for url in failed if "/stream" not in url]}


def run():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    server.canned = Canned()
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    base = "http://127.0.0.1:%d" % server.server_address[1]
    ok = True
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        for path, kind in (("/", "test"), ("/demo", "demo")):
            report = check_page(browser, base, path, kind, server.canned)
            print("== %s (%s) ==" % (path, kind))
            for name, facts in report["states"].items():
                print("%s %-20s rows %s" % ("PASS" if not facts["problems"] else "FAIL", name, facts["rows_font"]))
                for item in facts["problems"][:6]:
                    print("     ", json.dumps(item, ensure_ascii=False)[:900])
                ok = ok and not facts["problems"]
                if "pinned" in facts:
                    print("%s %-20s (pinned)" % ("PASS" if not facts["pinned"] else "FAIL", name))
                    for item in facts["pinned"][:6]:
                        print("     ", json.dumps(item, ensure_ascii=False)[:900])
                    ok = ok and not facts["pinned"]
            if report["errors"] or report["console"] or report["failed"]:
                ok = False
                print("FAIL errors %s console %s failed %s" % (report["errors"], report["console"], report["failed"]))
            else:
                print("PASS no page error, console error or failed request")
        browser.close()
    server.shutdown()
    print("PASS" if ok else "FAIL", "canned pages")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(run())
