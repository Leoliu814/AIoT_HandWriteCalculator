"""Web UI check of equations_live.py with Playwright and the installed Chrome, against a live server.

    cd <repo> && .venv/bin/python tests/equations_web_check.py
    .venv/bin/python tests/equations_web_check.py --source local/qa/arith_pages --demo
    .venv/bin/python tests/equations_web_check.py --python .venv-eq-paddle/bin/python \
        --backend formula --source local/equations/probe2

By default the server runs on .venv with the mock OCR, which answers from the manifest next to the
source (no model), so anyone can run it; --python and --backend select a real recogniser.
Starts the server (bound to 127.0.0.1 on a free port, --hold 5 --fps 4 --loop --steady 1.0, the pace
of the vote: every page is seen five frames in 1.25 s, and a few pages last for both page checks),
then checks in a headless Chrome, for the test page and for the
the demo page (/ and /demo; with --demo the server starts with --demo, so / is the demo page and
/test the test page):
  the preview renders (the MJPEG stream decodes to an image), the status reaches 稳定, the answer and
  the steps are shown and change with the page, the line boxes are drawn where /api/state says,
  the 识别中 -> 稳定 sequence is observed, no page error / console error / failed request, and no
  horizontal overflow at 390 px, 360 px and desktop width (after two animation frames);
  what a page shows agrees with /api/state once the page has polled that frame: the lines, the
  answer and the steps of a solved page; the reason of a page that cannot be solved, with no answer
  left over from the page before; on the demo page one drawn box per line, every verdict of an
  arithmetic page, the capture button (a pinned card holds the frozen result until it is cleared),
  and (demo page) the fullscreen button. A page with several problems shows one row per problem
  (its line(s), then its display or its issue); lines are shown as written (x², × ÷ −).
Then that /report, /report/data, /test and /demo answer 200 as text/html with a Content-Security-Policy,
that every script of those pages carries a nonce, that /report is the slide show when it was generated
(else the page of every number), and that / serves the expected page.
The watch goes on until an arithmetic page went by (--arith-wait seconds at most).
"""

import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import BrowserType, Error as PlaywrightError, Page, sync_playwright

_original_launch = BrowserType.launch


def launch(self, *args, **kwargs):
    kwargs.setdefault("channel", "chrome")  # the installed Google Chrome, no Chromium download
    return _original_launch(self, *args, **kwargs)


BrowserType.launch = launch

_original_resize = Page.set_viewport_size


def set_viewport_size(self, size):
    """Resize, then wait two animation frames so that ResizeObserver-driven layout has run."""
    _original_resize(self, size)
    self.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")


Page.set_viewport_size = set_viewport_size

FRAMES = "() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))"
TITLES = {"test": "PaperMind · 方程实时测试", "demo": "PaperMind · 手写算式实时演示"}
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
DOM = """() => {
    const text = (selector) => { const el = document.querySelector(selector); return el ? el.innerText : null; };
    const rows = (scope) => [...scope.querySelectorAll('.row')].map((row) => [row.className,
        ...['.expr', '.verdict', '.fix'].map((selector) => {
            const el = row.querySelector(selector); return el ? el.textContent : null; })]);
    const probs = (scope) => [...scope.querySelectorAll('.prob')].map((row) => [row.className,
        row.querySelector('code') ? row.querySelector('code').textContent : null,
        row.querySelector('.result') ? row.querySelector('.result').textContent : null]);
    const pin = document.getElementById('pin');
    return {
        frames: text('#frames'), status: document.getElementById('status').className,
        answer: text('#answer'), issue: text('#issue'), kind: text('#kind'),
        lines: [...document.querySelectorAll('#lines code')].map((code) => code.innerText),
        steps: [...document.querySelectorAll('#steps li')].map((li) => li.innerText),
        rows: rows(document.getElementById('answer')), probs: probs(document.getElementById('answer')),
        boxes: document.querySelectorAll('#boxes polygon').length,
        pin: pin ? {hidden: pin.hidden, answer: text('#pin-answer'), lines: [...pin.querySelectorAll('#pin-lines code')].map((code) => code.innerText),
                   steps: [...pin.querySelectorAll('#pin-steps li')].map((li) => li.innerText), rows: rows(pin),
                   probs: probs(pin)} : null,
    };
}"""


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def start_server(args, port):
    env = dict(os.environ, OMP_NUM_THREADS="2")
    argv = [
        args.python, "equations_live.py", "--source", args.source, "--backend", args.backend, "--web",
        "--port", str(port), "--hold", str(args.hold), "--fps", str(args.fps), "--loop", "--steady", str(args.steady),
    ] + args.extra + (["--demo"] if args.demo else [])
    os.makedirs(Path(args.tag).parent, exist_ok=True)
    log = open(args.tag + "_server.log", "w")
    proc = subprocess.Popen(argv, cwd=args.repo, env=env, stdout=log, stderr=subprocess.STDOUT)
    deadline = time.time() + 90
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return proc, log
        except OSError:
            if proc.poll() is not None:
                raise SystemExit("server exited with %d:\n%s" % (proc.returncode, read_log(log)))
            time.sleep(0.2)
    proc.kill()
    raise SystemExit("server did not open its port:\n%s" % read_log(log))


def read_log(log):
    log.flush()
    return Path(log.name).read_text(encoding="utf8", errors="replace")[-3000:]


def state(page):
    return page.evaluate("fetch('api/state', {cache: 'no-store'}).then(r => r.json())")


def flat(text):
    """Text as the eye reads it: innerText collapses runs of spaces, the state keeps them."""
    return " ".join((text or "").split())


SUPER = dict(zip("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻"))


def powers(text):
    return re.sub(r"\^(-?\d+)", lambda match: "".join(SUPER[ch] for ch in match.group(1)), text or "")


def pretty(text):
    """What the pages write for a recognised line: x^2 as x², × ÷ − where the state has * / -."""
    return powers(text).replace("*", "×").replace("/", "÷").replace("-", "−")


def written(text):
    """What the pages write for a text the solver wrote (answers, results): the same, but / stays,
    it is a fraction bar there (x = 47/5)."""
    return powers(text).replace("*", "×").replace("-", "−")


def problems(snapshot):
    """The problems of a page with several (solution.problems), else None."""
    solution = snapshot.get("solution") or {}
    items = solution.get("problems") if isinstance(solution, dict) else None
    return items if isinstance(items, list) and items else None


def settled(page):
    """(state, what the page shows) of one and the same frame. The page polls every 250 ms, so
    what it shows can still be that of the frame before: read both until they agree."""
    for _ in range(20):
        shown = page.evaluate(DOM)
        snapshot = state(page)
        if shown["frames"] == str(snapshot["frames"]):
            return snapshot, shown
        time.sleep(0.05)
    return snapshot, shown


def overlay(page, name):
    """Saturated pixels of the preview: the boxes and the status text (pages are grayscale)."""
    png = page.locator("#frame").screenshot()
    image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    cv2.imwrite(name, image)
    b, g, r = (image[:, :, i].astype(np.int16) for i in range(3))
    mask = (np.maximum(np.maximum(b, g), r) - np.minimum(np.minimum(b, g), r)) > 60
    return mask, cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)


def box_hits(mask, quad, size):
    """Share of the sample points along a quad (frame fractions) that lie on the overlay."""
    width, height = size
    points = np.float32(quad) * (width, height)
    hits = count = 0
    for a, b in zip(points, np.roll(points, -1, axis=0)):
        for t in np.linspace(0.0, 1.0, 60):
            x, y = (a + t * (b - a)).astype(int)
            x, y = min(max(x, 0), width - 1), min(max(y, 0), height - 1)
            count += 1
            hits += bool(mask[y, x])
    return hits / max(1, count)


def boxes_drawn(page, shots, name):
    """The state's line quads lie on drawn overlay. Retries when the page changed mid-shot."""
    best, ink = 0.0, 0
    for attempt in range(8):
        before = state(page)
        mask, dilated = overlay(page, "%s/preview_%s_%d.png" % (shots, name, attempt))
        after = state(page)
        size = mask.shape[1], mask.shape[0]
        for snapshot in (before, after):
            for line in snapshot["lines"]:
                best = max(best, box_hits(dilated, line["quad"], size))
        ink = int(mask.sum())
        if best >= 0.9 and ink > 300:
            return {"hits": round(best, 3), "overlay_pixels": ink, "image": list(size),
                    "text": [line["normalized"] for line in before["lines"]], "attempt": attempt}
        time.sleep(0.3)
    return {"hits": round(best, 3), "overlay_pixels": ink, "image": list(size)}


def layout(page, width, height, shots, name):
    page.set_viewport_size({"width": width, "height": height})
    page.evaluate(FRAMES)
    time.sleep(0.35)  # the 0.2 s score-bar transition
    page.evaluate(FRAMES)
    facts = page.evaluate(
        """() => {
            const vw = window.innerWidth;
            const out = {vw, scrollWidth: document.documentElement.scrollWidth,
                         bodyScroll: document.body.scrollWidth, wide: []};
            for (const el of document.querySelectorAll('body *')) {
                const r = el.getBoundingClientRect();
                if (r.width && (r.right > vw + 1 || r.left < -1)) {
                    out.wide.push(el.tagName.toLowerCase() + (el.id ? '#' + el.id : '') +
                        (typeof el.className === 'string' && el.className ? '.' + el.className.split(' ')[0] : '') +
                        ' [' + Math.round(r.left) + ',' + Math.round(r.right) + ']');
                }
            }
            const img = document.getElementById('frame').getBoundingClientRect();
            const panel = document.querySelector('aside').getBoundingClientRect();
            out.preview = [Math.round(img.width), Math.round(img.height)];
            out.stack = panel.top >= img.bottom - 1 || panel.left >= img.right - 1;
            out.frameImage = [document.getElementById('frame').naturalWidth,
                              document.getElementById('frame').naturalHeight];
            return out;
        }"""
    )
    page.screenshot(path="%s/page_%s_%d.png" % (shots, name, width), full_page=True)
    ok = facts["scrollWidth"] <= facts["vw"] and facts["bodyScroll"] <= facts["vw"] and not facts["wide"]
    return ok, facts


def fullscreen(page):
    """The button enters fullscreen and the F key leaves it, where the browser allows it."""
    if not page.evaluate("() => document.fullscreenEnabled"):
        return {"supported": False}
    try:
        page.click("#fullscreen")
        page.wait_for_function("() => document.fullscreenElement === document.documentElement", timeout=4000)
        label = page.inner_text("#fullscreen")
        page.keyboard.press("f")
        page.wait_for_function("() => !document.fullscreenElement", timeout=4000)
        page.wait_for_function("() => document.querySelector('#fullscreen span').textContent === '全屏'", timeout=4000)
    except PlaywrightError as exc:
        page.evaluate("() => document.exitFullscreen().catch(() => undefined)")
        return {"supported": True, "error": str(exc).splitlines()[0][:200]}
    return {"supported": True, "entered": True, "label": label, "after": page.inner_text("#fullscreen")}


def watch(page, arithmetic_wait, min_answers=3):
    """Follows the pages until min_answers different answers went by, and an arithmetic page was
    seen (or arithmetic_wait seconds passed). Returns [(state, what the page showed), ...], one
    per frame, and the stable solved states with a new answer."""
    samples, answers, previous = [], [], None
    started = time.time()
    while True:
        snapshot, shown = settled(page)
        if not samples or samples[-1][0]["frames"] != snapshot["frames"]:
            samples.append((snapshot, shown))
        if snapshot["status"] == "ended":
            break
        if snapshot["status"] == "stable" and snapshot["solution"]:
            key = snapshot["display"] or snapshot["answer"]
            if key != previous:
                answers.append(snapshot)
                previous = key
        elapsed = time.time() - started
        enough = len({a["display"] or a["answer"] for a in answers}) >= min_answers
        if enough and (any(a["kind"] == "arithmetic" for a in answers) or elapsed >= arithmetic_wait):
            break
        if elapsed >= max(90, arithmetic_wait + 30):
            break
        time.sleep(0.05)
    return samples, answers


def arithmetic_rows_ok(snapshot, shown):
    """The demo page shows every problem of an arithmetic page with its verdict, as /api/state says."""
    solution = snapshot["solution"]
    items = solution["lines"] if "lines" in solution else [solution]
    if len(shown["rows"]) != len(items):
        return False
    for index, (item, row) in enumerate(zip(items, shown["rows"])):
        classes, expr, verdict, fix = row
        tones = classes.split()
        if item is None:  # a line that could not be evaluated; the reason is the page's issue
            good = "na" in tones and verdict == "无法判断" and fix is None
            expr_wanted = (pretty(snapshot["lines"][index]["normalized"])
                           if len(snapshot["lines"]) == len(items) else None)
        else:
            expr_wanted = written(item["expression"] + (" = " + item["answer"] if item["mode"] == "check" else ""))
            if item["correct"] is True:
                good = "ok" in tones and verdict == "✓ 正确" and fix is None
            elif item["correct"] is False:
                good = "bad" in tones and verdict == "✗ 错误" and fix == "正解 " + written(item["result"])
            else:
                good = "calc" in tones and verdict == "= " + written(item["result"]) and fix is None
        if not good or expr != expr_wanted:
            return False
    return True


def problems_ok(snapshot, shown, kind):
    """A page with several problems: one row per problem, its line(s) then its display, or its
    issue in the warn colour, as /api/state says (.row on the demo page, .prob on the test page)."""
    items = problems(snapshot)
    rows = shown["rows"] if kind == "demo" else shown["probs"]
    if items is None or len(rows) != len(items):
        return False
    for item, row in zip(items, rows):
        classes, expr, verdict = row[0], flat(row[1]), flat(row[2])
        if expr != flat(pretty("   ".join(item.get("lines") or []))):
            return False
        if verdict != flat(written(item.get("display")) or item.get("issue") or "无法求解"):
            return False
        if kind == "demo" and ("ok" if item.get("display") else "na") not in classes.split():
            return False
        if kind == "test" and classes != "result" + ("" if item.get("display") else " warn"):
            return False
    return True


def pin_ok(frozen, shown, kind):
    """The pinned card shows the frozen result of the capture as /api/state reports it."""
    pin = shown["pin"]
    if pin is None or pin["hidden"]:
        return False
    if not frozen["found"]:
        return not pin["lines"] and not pin["steps"]
    read = [line["normalized"] or line["text"] for line in frozen["lines"]]
    if list(map(flat, pin["lines"])) != list(map(pretty, read)):  # both pages write × ÷ − and x²
        return False
    if list(map(flat, pin["steps"])) != list(map(flat, frozen["steps"])):
        return False
    if problems(frozen):
        return problems_ok(frozen, pin, kind)
    if kind == "demo" and frozen["kind"] == "arithmetic":
        return arithmetic_rows_ok(frozen, pin)
    # a reading that could not be solved: the demo page says 无法求解, the test page shows a dash
    return flat(pin["answer"]) == flat(frozen["display"] or frozen["answer"] or ("无法求解" if kind == "demo" else "—"))


def capture_round(page, kind, shots):
    """The capture button freezes a reading: the pinned card shows it (at a phone and at a desktop
    width, without overflow) until 清除 releases it."""
    try:
        page.click("#capture")
        page.wait_for_function("() => !document.getElementById('pin').hidden", timeout=15000)
        page.wait_for_function("() => !document.getElementById('capture').disabled", timeout=15000)
        snapshot, shown = settled(page)
        frozen = snapshot["frozen"]
        fits = [layout(page, width, height, shots, kind + "_pinned")[0] for width, height in ((390, 844), (1440, 900))]
        page.set_viewport_size({"width": 1440, "height": 900})
        page.click("#release")
        page.wait_for_function("() => document.getElementById('pin').hidden", timeout=10000)
    except PlaywrightError as exc:
        page.evaluate("() => fetch('/api/capture/clear', {method: 'POST'})")
        return {"ok": False, "error": str(exc).splitlines()[0][:200]}
    return {
        "ok": frozen is not None and pin_ok(frozen, shown, kind) and all(fits) and state(page)["frozen"] is None,
        "capture_ok": frozen is not None and frozen.get("ok"), "found": frozen is not None and frozen.get("found"),
        "shown": frozen is not None and (frozen.get("display") or frozen.get("message")),
        "meta": frozen and "%s/%s 帧一致 %.0f%%" % (frozen.get("votes"), frozen.get("frames"), 100 * (frozen.get("support") or 0)),
        "fits": fits,
    }


def agreement(samples, kind):
    """What each frame showed against /api/state, and whether an answer outlived its page."""
    mismatches, stale, bad_rows, bad_boxes = [], [], [], []
    solved, statuses, unsolved = [], [], {}
    for snapshot, shown in samples:
        name = snapshot["status"]
        if name == "ended":
            continue
        label = "frame %s (%s)" % (snapshot["frames"], name)
        statuses.append(name)
        if name not in shown["status"].split():
            mismatches.append([label, "status", shown["status"]])
        read = [line["normalized"] or line["text"] for line in snapshot["lines"]]
        if list(map(flat, shown["lines"])) != list(map(pretty, read)):  # both pages write × ÷ − and x²
            mismatches.append([label, "lines", shown["lines"]])
        if list(map(flat, shown["steps"])) != list(map(flat, snapshot["steps"])):
            mismatches.append([label, "steps", shown["steps"]])
        if kind == "demo" and shown["boxes"] != len(snapshot["lines"]):
            bad_boxes.append(label)
        if problems(snapshot):
            if not problems_ok(snapshot, shown, kind):
                bad_rows.append([label, "problems"])
        elif snapshot["solution"]:
            solved.append(snapshot["display"])
            if kind == "demo" and snapshot["kind"] == "arithmetic":
                if not arithmetic_rows_ok(snapshot, shown):
                    bad_rows.append(label)
            elif flat(shown["answer"]) != flat(snapshot["display"]):
                mismatches.append([label, "answer", shown["answer"], snapshot["display"]])
        else:  # nothing to solve: say why, and never keep the answer of the page before
            unsolved[name] = unsolved.get(name, 0) + 1
            reason = snapshot["issue"]
            if name == "invalid" and not (reason and flat(shown["issue"]) == flat(reason)):
                mismatches.append([label, "issue", shown["issue"], snapshot["issue"]])
            if any(display and display in shown["answer"] for display in solved):
                stale.append([label, shown["answer"]])
    kinds = {s["kind"] for s, _ in samples if s["status"] == "stable" and s["solution"]}
    return {
        "mismatches": mismatches[:12], "stale_answers": stale[:12],
        "arithmetic_bad_frames": bad_rows[:12], "box_count_bad_frames": bad_boxes[:12],
        "statuses": statuses, "unsolved_frames": unsolved, "kinds": sorted(kinds),
    }


def check_page(browser, base, path, kind, args, shots):
    """The UI checks against one page of the server."""
    name = kind
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    errors, console, failed = [], [], []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on("console", lambda msg: console.append(msg.type + ": " + msg.text) if msg.type in ("error", "warning") else None)
    page.on("requestfailed", lambda req: failed.append(req.url))
    checks = {"kind": kind}
    try:
        page.goto(base + path, wait_until="domcontentloaded")
        checks["title"] = page.title()
        # The page sends a CSP without 'unsafe-eval': waits must be functions, not expression strings.
        page.wait_for_function(
            "() => document.getElementById('frames').textContent !== '0'", timeout=120000
        )
        page.wait_for_function(
            "() => document.getElementById('status').classList.contains('stable')", timeout=60000
        )
        status = page.inner_text("#status")
        first, shown = settled(page)
        checks["stable_reached"] = {
            "status": status, "answer": flat(shown["answer"]), "kind": shown["kind"], "steps": shown["steps"],
            "lines": shown["lines"], "frames": shown["frames"], "backend": page.inner_text("#backend"),
            "source": page.inner_text("#source"),
        }
        checks["boxes"] = boxes_drawn(page, shots, name)
        samples, answers = watch(page, args.arith_wait, args.min_answers)
        checks["answers"] = [
            {"answer": a["display"] or a["answer"], "kind": a["kind"],
             "lines": [line["normalized"] for line in a["lines"]]}
            for a in answers
        ]
        checks["steps_seen"] = [a["steps"] for a in answers]
        checks["sequence"] = [snapshot["status"] for snapshot, _ in samples][:60]
        checks["agreement"] = agreement(samples, kind)
        checks["layout"] = {}
        for width, height in ((390, 844), (360, 640), (1440, 900), (1024, 768)):
            ok, facts = layout(page, width, height, shots, name)
            checks["layout"][str(width)] = dict(ok=ok, **facts)
        page.set_viewport_size({"width": 1440, "height": 900})
        checks["capture"] = capture_round(page, kind, shots)
        if kind == "demo":
            checks["fullscreen"] = fullscreen(page)
        checks["errors"] = errors
        checks["console"] = console
        checks["request_failed"] = [url for url in failed if "/stream" not in url]
        checks["final_state"] = state(page)
    finally:
        page.close()
    return checks


def routes(base, demo_home):
    """Every page answers; / is the demo page only when the server was started with --demo."""
    repo = Path(__file__).resolve().parent.parent
    showcase = repo / "output" / "equations-showcase.html"
    titles = {"/report": "PaperMind · 手写算式识别 · 展示" if showcase.is_file() else None, "/report/data": None}
    found = {}
    for path in ("/", "/demo", "/test", "/report", "/report/data"):
        with OPENER.open(base + path, timeout=10) as response:
            body = response.read().decode("utf8", "replace")
            title = re.search(r"<title>(.*?)</title>", body)
            found[path] = {
                "status": response.status,
                "type": response.headers.get("Content-Type", ""),
                "title": title.group(1) if title else "",
                "csp": "Content-Security-Policy" in response.headers,
                # a script without the nonce would be stopped by the CSP
                "scripts_without_nonce": len([tag for tag in re.findall(r"<script\b[^>]*>", body) if "nonce=" not in tag]),
            }
    found["ok"] = (
        all(item["status"] == 200 and item["type"].startswith("text/html") and item["csp"] and not item["scripts_without_nonce"]
            for item in found.values())
        and found["/demo"]["title"] == TITLES["demo"]
        and found["/test"]["title"] == TITLES["test"]
        and found["/"]["title"] == TITLES["demo" if demo_home else "test"]
        and bool(found["/report"]["title"])
        and bool(found["/report/data"]["title"])
        and (titles["/report"] is None or found["/report"]["title"] == titles["/report"])
    )
    return found


def verdict(checks, exit_code):
    """The PASS/FAIL lines of one page."""
    first, agree, answers = checks["stable_reached"], checks["agreement"], checks["answers"]
    sequence = checks["sequence"]
    screen = checks.get("fullscreen")
    return {
        "preview_renders": all(v["frameImage"][0] > 0 for v in checks["layout"].values()),
        "stable_status": first["status"] == "稳定",
        "answer_and_steps": bool(first["answer"] not in ("", "—") and first["steps"]),
        "answers_update": len(answers) >= 3 and len({a["answer"] for a in answers}) >= 3,
        "steps_update": len({tuple(steps) for steps in checks["steps_seen"]}) >= 3,
        "reading_then_stable": any(
            status == "reading" and "stable" in sequence[i + 1 : i + 4] for i, status in enumerate(sequence)
        ),
        "dom_matches_state": not agree["mismatches"],
        "no_stale_answer": not agree["stale_answers"],
        "arithmetic_verdicts": not agree["arithmetic_bad_frames"],
        "boxes_drawn": checks["boxes"]["hits"] >= 0.9,
        "no_page_errors": not checks["errors"] and not checks["console"] and not checks["request_failed"],
        "no_overflow": all(v["ok"] for v in checks["layout"].values()),
        "capture_button": checks["capture"]["ok"],
        "fullscreen": screen is None or screen.get("entered", not screen.get("supported", True)),
        "server_clean_exit": exit_code in (0, -2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--python", default=".venv/bin/python", help="runs equations_live.py (a real model needs its own venv)")
    parser.add_argument("--backend", default="mock", help="OCR backend: mock (no model), formula, paddle, ...")
    parser.add_argument("--source", default="local/equations/probe")
    parser.add_argument("--hold", type=int, default=5, help="--hold of the server: frames per page")
    parser.add_argument("--fps", type=float, default=4.0, help="--fps of the server")
    parser.add_argument("--steady", type=float, default=1.0, help="--steady of the server: the vote window (s)")
    parser.add_argument("--tag", default="/tmp/eq-live-diag/web")
    parser.add_argument("--extra", nargs="*", default=[])
    parser.add_argument("--demo", action="store_true", help="start the server with --demo: / is the demo page")
    parser.add_argument(
        "--arith-wait", type=float, default=30.0, help="keep watching this long for an arithmetic page (s)"
    )
    parser.add_argument(
        "--min-answers", type=int, default=3, help="different answers to wait for before the checks end"
    )
    args = parser.parse_args()
    shots = args.tag + "_shots"
    os.makedirs(shots, exist_ok=True)
    port = free_port()
    server, log = start_server(args, port)
    base = "http://127.0.0.1:%d" % port
    report = {"url": base + "/", "source": args.source, "demo_home": args.demo, "shots": shots, "pages": {}}
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            targets = [("/", "demo"), ("/test", "test")] if args.demo else [("/", "test"), ("/demo", "demo")]
            for path, kind in targets:
                report["pages"][path] = check_page(browser, base, path, kind, args, shots)
            browser.close()
        report["routes"] = routes(base, args.demo)
    finally:
        server.send_signal(signal.SIGINT)
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
    report["server_exit_code"] = server.returncode
    report["server_log_tail"] = read_log(log).splitlines()[-12:]
    good = {path: verdict(checks, server.returncode) for path, checks in report["pages"].items()}
    good["routes"] = {"ok": report["routes"]["ok"]}
    report["verdict"] = good
    Path(args.tag + "_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf8")
    for path, checks in report["pages"].items():
        first, agree = checks["stable_reached"], checks["agreement"]
        print("== %s: %s ==" % (path, checks["title"]))
        for key, ok in good[path].items():
            print("%s %s" % ("PASS" if ok else "FAIL", key))
        print("stable: %s | %s | %s | backend %s" % (
            first["answer"], first["lines"], first["kind"], first["backend"]))
        print("answers seen:", [a["answer"] for a in checks["answers"]])
        print("kinds seen stable: %s; unsolved frames: %s; statuses: %s" % (
            agree["kinds"], agree["unsolved_frames"], sorted(set(agree["statuses"]))))
        print("boxes:", {k: v for k, v in checks["boxes"].items() if k != "text"})
        for width, facts in checks["layout"].items():
            print("layout %s: ok=%s scrollWidth=%s vw=%s wide=%s preview=%s stack=%s" % (
                width, facts["ok"], facts["scrollWidth"], facts["vw"], facts["wide"][:4], facts["preview"],
                facts["stack"]))
        print("mismatches: %s; stale: %s; arithmetic rows wrong: %s; box count wrong: %s" % (
            agree["mismatches"][:3], agree["stale_answers"][:3], agree["arithmetic_bad_frames"][:3],
            agree["box_count_bad_frames"][:3]))
        print("capture:", {k: v for k, v in checks["capture"].items() if k != "shown"},
              "| pinned:", checks["capture"].get("shown"))
        if "fullscreen" in checks:
            print("fullscreen:", checks["fullscreen"])
        print("errors:", checks["errors"], "console:", checks["console"], "failed:", checks["request_failed"])
    print("routes:", json.dumps(report["routes"], ensure_ascii=False))
    print("server exit:", report["server_exit_code"])
    print("report:", args.tag + "_report.json", "shots:", shots)
    return 0 if all(ok for verdicts in good.values() for ok in verdicts.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
