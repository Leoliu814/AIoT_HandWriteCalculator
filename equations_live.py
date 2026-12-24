"""PaperMind 手写算式实时识别：定位 → 识别 → 解题，带网页预览。

    .venv-eq-paddle/bin/python equations_live.py --source camera --web --demo
    .venv-eq-paddle/bin/python equations_live.py --source local/equations/probe2 --backend paddle \\
        --web --demo --hold 3
    .venv-eq-paddle/bin/python equations_live.py --source unitv2 --web
    python equations_live.py --source local/equations/probe --headless --backend mock --max-frames 40

网页：/demo 演示页（深色大字，适合投影，点「全屏」或按 F），/test 实时测试页；/ 默认是测试页，
加 --demo 后是演示页；/report 展示页 output/equations-showcase.html（翻页式，回放测试集和用户
手写页已记录的读数；python tools/eq_showcase.py 生成），/report/data 详细数据 output/equations-report.html
（python tools/eq_report.py 生成）。两页都是自包含的文件，没有时显示生成方法。

默认后端 auto：formula 优先（PaddleOCR 的手写公式模型 PP-FormulaNet_plus-S，输出 LaTeX，没有置信度），
其次 paddle（同在 .venv-eq-paddle），再次 p2t、vision（都在 .venv-eq-p2t）。
每一帧直接识别、直接显示。--steady 秒数 可以改为显示过去这段时间的投票结果（默认 0，关闭）。
「采集」按钮（窗口里按 c）读按下后约 1.5 秒的画面，投票后冻结一个结果。
只用标准库 argparse 和 http.server。服务只绑定 127.0.0.1，画面默认不保存。
"""

import argparse
import json
import os
import re
import secrets
import sys
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from papermind.equations import diag  # noqa: E402
from papermind.equations.ocr import DEFAULT_MANIFEST, list_backends, make_ocr  # noqa: E402
from papermind.equations.pipeline import EquationReader  # noqa: E402
from papermind.equations.steady import Capture, Steady  # noqa: E402
from papermind.equations.sources import SourceError, make_source  # noqa: E402

WEB = ROOT / "papermind" / "equations" / "web"
PAGE = (WEB / "index.html").read_text(encoding="utf8")
DEMO = (WEB / "demo.html").read_text(encoding="utf8")
REPORT = ROOT / "output" / "equations-report.html"  # tools/eq_report.py writes it; read per request
SHOWCASE = ROOT / "output" / "equations-showcase.html"  # tools/eq_showcase.py writes it; read per request
PAGES_MISSING = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PaperMind · 展示页和详细数据</title>
<style>
body{font-family:system-ui,"PingFang SC","Microsoft YaHei UI",sans-serif;max-width:640px;margin:12vh auto;padding:0 24px;color:#182f2b;line-height:1.7}
h1{font-size:26px;margin:0 0 12px}code{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:15px;background:#eef2ef;padding:3px 8px;border-radius:6px}
pre{background:#f6f8f5;border:1px solid #dde5df;border-radius:12px;padding:14px 18px;overflow:auto;line-height:1.6}a{color:#12584c}
</style></head>
<body><h1>这一页还没有生成</h1>
<p>在项目目录下运行下面两行命令（用装了依赖的 Python），然后刷新本页：</p>
<pre><code>python tools/eq_showcase.py   # 展示页     output/equations-showcase.html
python tools/eq_report.py     # 详细数据   output/equations-report.html</code></pre>
<p>两页都是自包含的单个文件，不访问网络；<a href="/report">展示页</a> · <a href="/report/data">详细数据</a> ·
<a href="/demo">演示页</a> · <a href="/test">测试页</a></p>
</body></html>
"""
SCRIPT_TAG = re.compile(rb"<script\b[^>]*>", re.I)
BOUNDARY = b"frame"
POLL = 0.004
STREAM_WIDTH = 960
JPEG_QUALITY = 72
LINE_KEYS = ("text", "normalized", "score", "repaired", "repair", "edits", "box", "angle")
STATUS_CN = {
    "waiting": "等待画面",
    "stable": "稳定",
    "reading": "识别中",
    "none": "未发现算式",
    "invalid": "无法求解",
    "error": "出错",
    "ended": "输入已结束",
}
STATUS_EN = {
    "waiting": "WAITING",
    "stable": "STABLE",
    "reading": "READING",
    "none": "NO EQUATION",
    "invalid": "CANNOT SOLVE",
    "error": "ERROR",
    "ended": "FINISHED",
}
VOTE_FIELDS = {"support": 0.0, "confidence": 0.0, "votes": 0, "window_votes": 0, "candidates": []}
DIAG_FIELDS = {"diag": None}  # the latest picture check (diag.describe): None before the first one
DIAG_INTERVAL = 0.5  # seconds between two picture checks; the last one is published in between
READINGS = 5  # raw readings whose median time decides whether the recogniser is slow
SLOW_READ_MS = 350  # ms: a median above this makes the recogniser slow
CAPTURE_FRAMES = 3  # frames a capture votes on, two when the recogniser is slow: too few come in
COLORS = {
    "stable": (60, 180, 75),
    "reading": (0, 165, 255),
    "none": (150, 150, 150),
    "invalid": (40, 40, 220),
    "error": (40, 40, 220),
    "waiting": (150, 150, 150),
    "ended": (150, 150, 150),
}
WHITE = (255, 255, 255)


def status_of(result):
    """stable | reading | none | invalid for one reading; the vote (steady) sets its own."""
    if result.get("status"):
        return result["status"]
    if not result.get("found"):
        return "none"
    if not result.get("stable"):
        return "reading"
    return "stable" if result.get("solution") else "invalid"


def ascii(text):
    """OpenCV fonts draw ASCII only."""
    return "".join(ch if 32 <= ord(ch) < 127 else "?" for ch in str(text))


def put_text(image, text, origin, scale, color):
    """Text with a white outline so that it stays readable on bright paper."""
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE, 4, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def annotate(frame, result, note="", frozen=None):
    """Draw the line boxes, the recognised text and the answer onto a copy of the frame, and
    under them the result of the last capture while there is one."""
    image = frame.copy() if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    height, width = image.shape[:2]
    color = COLORS[status_of(result)]
    for line in result["lines"]:
        quad = np.int32(np.float32(line["quad"]) * (width, height))
        cv2.polylines(image, [quad], True, color, 2)
        origin = (int(quad[:, 0].min()), max(22, int(quad[:, 1].min()) - 6))
        put_text(image, ascii(line["normalized"])[:48], origin, 0.62, color)
    head = "%s  %s" % (STATUS_EN[status_of(result)], ascii(result.get("answer") or ""))
    put_text(image, head, (14, 32), 0.95, color)
    if note:
        put_text(image, ascii(note), (14, 60), 0.6, color)
    if frozen:
        pinned = frozen.get("answer") or frozen.get("message") or frozen.get("issue") or ""
        put_text(image, "CAPTURED  " + ascii(pinned), (14, 88), 0.8, (40, 40, 220))
    return image


def record(index, meta, result):
    """The JSON line of one processed frame. Text and boxes only, never pixels."""
    return {
        "frame": index,
        "name": meta.get("name"),
        "seq": meta.get("seq"),
        "found": result["found"],
        "stable": result["stable"],
        "run": result["run"],
        "kind": result["kind"],
        "answer": result["answer"],
        "display": result["display"],
        "solution": result["solution"],
        "lines": [
            dict(
                {key: line.get(key) for key in LINE_KEYS},
                raw=(line.get("ocr") or {}).get("raw"),
                decode_ms=(line.get("ocr") or {}).get("decode_ms"),
            )
            for line in result["lines"]
        ],
        "steps": result["steps"],
        "issue": result["issue"],
        "ms": result["ms"],
        "timing": result.get("timing"),
        "backend": result["backend"],
    }


class Shared:
    """The newest annotated frame and reading, shared between the engine and viewers."""

    def __init__(self, source, backend, needed, window=0.0, capture_ms=1500):
        self.cv = threading.Condition()
        self.seq = 0
        self.image = None
        self.jpeg = None
        self.closed = False
        self.frozen = None  # the result of the last capture, until it is released
        self.window = float(window)  # seconds the vote looks back over; 0.0: every frame is shown as read
        self.capture_ms = int(capture_ms)  # how long the capture button reads before it freezes
        self.state = {
            "status": "waiting",
            "statusText": STATUS_CN["waiting"],
            "found": False,
            "stable": False,
            "run": 0,
            "needed": needed,
            "window": self.window,
            "capture_ms": self.capture_ms,
            "lines": [],
            "kind": "unknown",
            "display": "",
            "answer": "",
            "steps": [],
            "issue": "",
            "source": source,
            "backend": backend,
            "frames": 0,
            "fps": 0.0,
            **VOTE_FIELDS,
            **DIAG_FIELDS,
            "ms": 0,
            "error": "",
            "frozen": None,
        }

    def publish(self, image, result, fps, frames, diag=None):
        """Keep the newest annotated frame; scale the stream copy down and encode it once.
        diag is the latest picture check of the engine, whatever frame it was taken on."""
        ratio = STREAM_WIDTH / image.shape[1]
        small = image
        if ratio < 1:
            small = cv2.resize(image, (STREAM_WIDTH, round(image.shape[0] * ratio)))
        ok, jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        status = status_of(result)
        state = dict(VOTE_FIELDS, **DIAG_FIELDS, **{key: value for key, value in result.items() if key != "mode"})
        state.update(
            status=status,
            statusText=STATUS_CN[status],
            fps=round(fps, 1),
            frames=frames,
            needed=self.state["needed"],
            source=self.state["source"],
            frozen=self.frozen,
            diag=diag,
            window=result.get("window", self.window),
            capture_ms=self.capture_ms,
            error="",
        )
        with self.cv:
            if ok:
                self.image = image
                self.jpeg = jpeg.tobytes()
                self.seq += 1
            self.state = state
            self.cv.notify_all()

    def finish(self, error=""):
        with self.cv:
            status = "error" if error else "ended"
            self.state = dict(self.state, status=status, statusText=STATUS_CN[status], stable=False)
            self.state["error"] = error
            self.cv.notify_all()

    def freeze(self, result):
        """Keep the result of a capture: the pages show it until it is released."""
        with self.cv:
            self.frozen = result
            self.state["frozen"] = result
            self.cv.notify_all()

    def release(self):
        """Let go of the captured result; the pages go back to the live reading."""
        with self.cv:
            self.frozen = None
            self.state["frozen"] = None
            self.cv.notify_all()

    def snapshot(self):
        with self.cv:
            return dict(self.state)

    def wait(self, seen, timeout):
        """Block until a frame newer than `seen` exists. Returns (seq, image, jpeg)."""
        with self.cv:
            self.cv.wait_for(lambda: self.closed or self.seq != seen, timeout)
            return self.seq, self.image, self.jpeg


class Engine:
    """Reads frames from a source, never more than the newest one, and publishes each result."""

    def __init__(
        self, source, reader, max_frames=None, save_dir=None, shared=None, on_record=None, steady=None, capture_ms=1500
    ):
        self.source = source
        self.reader = reader
        self.max_frames = max_frames
        self.save_dir = Path(save_dir) if save_dir else None
        self.shared = shared
        self.on_record = on_record
        self.steady = steady  # a Steady: the page shows what its window agrees on, not one frame
        self.capture_ms = capture_ms
        self.lock = threading.Lock()
        self.capture = None  # the Capture after a press of the button, while it collects frames
        self.captures = 0
        self.records = []
        self.stamps = []
        self.readings = deque(maxlen=READINGS)  # ms of the last raw readings, the first one left out
        self.diag = None  # the latest picture check, at most one every DIAG_INTERVAL seconds
        self.diag_at = float("-inf")  # when it was taken
        self.started = time.monotonic()
        self.stopped = threading.Event()
        self.error = ""

    def fps(self):
        now = time.monotonic()
        self.stamps = [stamp for stamp in self.stamps if now - stamp < 5.0]
        if len(self.stamps) >= 2:
            return (len(self.stamps) - 1) / (self.stamps[-1] - self.stamps[0])
        return 0.0

    def median_ms(self):
        """Median time of the last few raw readings in ms; 0.0 before the second frame."""
        return float(np.median(self.readings)) if self.readings else 0.0

    def check(self, frame):
        """Measure the picture at most twice a second; the last measurement is kept in between.
        Only numbers and hints come out of it (papermind.equations.diag), never pixels."""
        now = time.monotonic()
        if now - self.diag_at < DIAG_INTERVAL:
            return
        self.diag_at = now
        try:
            self.diag = diag.describe(frame)
        except Exception:  # advice only: a failed check must not stop the reading
            self.diag = None

    def step(self):
        """True: a frame was processed. False: none was ready. None: the input ended."""
        ok, frame, meta = self.source.read()
        if not ok:
            return None if meta.get("end") else False
        raw = self.reader.detect(frame)
        # With the vote on, the page shows what the last seconds agree on, not this frame alone.
        result = self.steady.update(raw) if self.steady is not None else raw
        index = len(self.records) + 1
        item = record(index, meta, raw)  # the records keep every frame as it was read
        self.records.append(item)
        self.stamps.append(time.monotonic())
        if index > 1:  # the first read includes loading the model, so its time says nothing
            self.readings.append(float(raw.get("ms") or 0.0))
        self.collect(raw)
        # The first read includes loading the model, so its time says nothing about the frame rate.
        if index == 1:
            note = "first read, loading the model  backend=%s" % raw["backend"]
        else:
            note = "%.1f fps  %.0f ms  backend=%s" % (self.fps(), raw["ms"], raw["backend"])
        if result.get("found") and result.get("window_votes"):
            note += "  %d of %d frames agree" % (result["votes"], result["window_votes"])
        image = annotate(frame, result, note, self.shared.frozen if self.shared is not None else None)
        if self.save_dir is not None:
            self.save_dir.mkdir(parents=True, exist_ok=True)
            name = str(self.save_dir / ("frame_%04d.jpg" % index))
            cv2.imwrite(name, image, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if self.shared is not None:
            self.check(frame)
            self.shared.publish(image, result, self.fps(), index, self.diag)
        if self.on_record is not None:
            self.on_record(item)
        if self.max_frames is not None and index >= self.max_frames:
            return None
        return True

    def start_capture(self):
        """The button: collect the readings after the press for capture_ms, then freeze one
        result. A press while a capture is under way joins it. Returns the Capture; its
        done_event is set once frozen holds the result (None when nothing could be read)."""
        with self.lock:
            if self.capture is not None and not self.capture.done_event.is_set():
                return self.capture
            self.captures += 1
            # A slow recogniser brings too few frames for three to vote in the time of a capture:
            # two are enough for it.
            frames = 2 if self.median_ms() > SLOW_READ_MS else CAPTURE_FRAMES
            capture = Capture(duration=self.capture_ms / 1000.0, min_frames=frames)
            capture.id = self.captures
            capture.frozen = None
            capture.done_event = threading.Event()
            self.capture = capture
            return capture

    def collect(self, result):
        """Give the reading of a frame to the capture under way; freeze its result when it ends."""
        capture = self.capture
        if capture is None or capture.done_event.is_set():
            return
        if capture.feed(result):
            capture.frozen = dict(capture.result, id=capture.id, at=time.time())
            if self.shared is not None:
                self.shared.freeze(capture.frozen)
            capture.done_event.set()

    def run(self):
        try:
            while not self.stopped.is_set():
                state = self.step()
                if state is None:
                    break
                if not state:
                    time.sleep(POLL)
        except SourceError as exc:
            self.error = str(exc)
        except Exception as exc:  # keep the program alive so the viewer shows what went wrong
            self.error = "处理出错：%s" % exc
        if self.capture is not None and not self.capture.done_event.is_set():
            self.capture.done_event.set()  # no more frames: the press is answered without a result
        if self.shared is not None:
            self.shared.finish(self.error)

    def summary(self):
        count = len(self.records)
        elapsed = time.monotonic() - self.started
        return {
            "summary": True,
            "frames": count,
            "found": sum(1 for item in self.records if item["found"]),
            "stable": sum(1 for item in self.records if item["stable"]),
            "solved": sum(1 for item in self.records if item["solution"]),
            "repaired": sum(1 for item in self.records if any(l["repaired"] for l in item["lines"])),
            "fps": round(count / elapsed, 1) if elapsed > 0 else 0.0,
            "ms": round(sum(item["ms"] for item in self.records) / count, 1) if count else 0.0,
            "backend": self.reader.backend,
            "source": self.source.describe(),
            "error": self.error,
        }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    server_version = "PaperMindEquations/1.0"

    def setup(self):
        super().setup()
        self.connection.settimeout(20)

    def handle(self):
        # Closing the page can reset an idle persistent connection.
        try:
            super().handle()
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            self.close_connection = True

    def log_message(self, *args):
        pass

    def local(self):
        host = self.headers.get("Host", "")
        port = self.server.server_port
        if host not in ["127.0.0.1:%d" % port, "localhost:%d" % port]:
            return False
        origin = self.headers.get("Origin")
        return origin is None or origin == "http://" + host

    def security(self, script=""):
        """The headers app.py sends; the inline page script is allowed by a per-response nonce."""
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
            "connect-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'"
            + script,
        )

    def reply(self, payload, mime="application/json; charset=utf-8", status=200, script=""):
        if not isinstance(payload, bytes):
            payload = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(payload)))
        self.security(script)
        self.end_headers()
        try:
            self.wfile.write(payload)
        except OSError:
            self.close_connection = True

    def page(self, html=PAGE):
        """One of our pages: the test page unless given, or the demo page."""
        nonce = secrets.token_urlsafe(16)
        body = html.replace("__NONCE__", nonce).encode("utf8")
        self.reply(body, "text/html; charset=utf-8", script="; script-src 'nonce-%s'" % nonce)

    def generated(self, path):
        """A page a tool wrote under output/, else a page that says how to make it. Such a page is
        self-contained; a script of its own is allowed by the nonce, like ours."""
        try:
            body = path.read_bytes()
        except OSError:
            return self.page(PAGES_MISSING)
        nonce = secrets.token_urlsafe(16) if SCRIPT_TAG.search(body) or b"__NONCE__" in body else ""
        if nonce:
            body = nonce_scripts(body, nonce.encode()).replace(b"__NONCE__", nonce.encode())
        self.reply(body, "text/html; charset=utf-8", script="; script-src 'nonce-%s'" % nonce if nonce else "")

    def showcase(self):
        """/report: the slide show (tools/eq_showcase.py); without it, the page with every number."""
        if not SHOWCASE.is_file():
            return self.generated(REPORT)
        return self.generated(SHOWCASE)

    def stream(self, shared):
        """MJPEG: every newly published annotated frame, in order, nothing queued."""
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=" + BOUNDARY.decode())
        self.send_header("Connection", "close")
        self.security()
        self.end_headers()
        self.close_connection = True
        seen = -1
        while not shared.closed:
            seq, _, jpeg = shared.wait(seen, 5.0)
            if seq == seen or jpeg is None:
                continue
            seen = seq
            try:
                head = b"--" + BOUNDARY + b"\r\nContent-Type: image/jpeg\r\n"
                self.wfile.write(head + b"Content-Length: %d\r\n\r\n" % len(jpeg) + jpeg + b"\r\n")
            except OSError:
                break

    def do_GET(self):
        if not self.local():
            return self.reply({"error": "forbidden"}, status=403)
        path = urlsplit(self.path).path
        shared = self.server.shared
        if path == "/demo" or (path == "/" and self.server.home == "demo"):
            return self.page(DEMO)
        if path in ("/", "/test"):
            return self.page()
        if path == "/report":
            return self.showcase()
        if path == "/report/data":
            return self.generated(REPORT)
        if path == "/api/state":
            return self.reply(shared.snapshot())
        if path == "/api/diag":
            return self.reply(shared.snapshot().get("diag") or {})  # the latest picture check
        if path == "/api/status":
            keys = ("status", "backend", "source", "frames")
            status = {"app": "PaperMind equations", "ok": True}
            status.update({key: shared.state.get(key) for key in keys})
            return self.reply(status)
        if path == "/stream":
            return self.stream(shared)
        if path == "/favicon.ico":
            self.send_response(204)
            self.security()
            self.end_headers()
            return
        return self.reply({"error": "Not found"}, status=404)

    def capture(self):
        """POST /api/capture: the readings of about capture_ms after the press, voted once.
        Answers with the frozen result; 503 when the engine stopped or gave no frame in time."""
        engine = self.server.engine
        if engine is None or engine.error or self.server.shared.state.get("status") == "ended":
            message = engine.error if engine is not None and engine.error else "画面已经结束，无法采集"
            return self.reply({"ok": False, "message": message}, status=503)
        holding = engine.start_capture()
        if not holding.done_event.wait(8.0):
            return self.reply({"ok": False, "message": "采集超时：这段时间没有读到画面"}, status=503)
        if holding.frozen is None:
            return self.reply({"ok": False, "message": "画面已经结束，这次采集没有结果"}, status=503)
        return self.reply(holding.frozen)

    def do_POST(self):
        if not self.local():
            return self.reply({"error": "forbidden"}, status=403)
        length = int(self.headers.get("Content-Length") or 0)
        if length > 4096:
            return self.reply({"error": "too large"}, status=413)
        self.rfile.read(length)  # nothing is sent; an unread body would be taken for a request
        path = urlsplit(self.path).path
        if path == "/api/capture":
            return self.capture()
        if path == "/api/capture/clear":
            self.server.shared.release()
            return self.reply({"ok": True})
        return self.reply({"error": "Not found"}, status=404)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    shared = None
    engine = None  # set by run_web; the capture button asks it to collect frames
    home = "test"  # what / serves: the test page, or the demo page with --demo


def nonce_scripts(body, nonce):
    """The report's own <script> tags, each allowed by the nonce the CSP names for this response."""

    def tag(match):
        head = match.group(0)[:-1]
        return match.group(0) if re.search(rb"\snonce\s*=", head, re.I) else head + b' nonce="' + nonce + b'">'

    return SCRIPT_TAG.sub(tag, body)


def startup_lines(base, home="test"):
    """The address lines run_web prints: the home page and every page of the server."""
    return [
        "PaperMind 手写算式实时识别  %s/  （%s页）" % (base, "演示" if home == "demo" else "测试"),
        "  演示 %s/demo   测试 %s/test   展示页 %s/report   详细数据 %s/report/data" % (base, base, base, base),
    ]


def resolve_backend(args):
    """The backend spec; the mock defaults to the manifest next to the source or the probe set."""
    backend = args.backend or os.environ.get("PAPERMIND_EQUATION_OCR") or "auto"
    if backend == "mock":
        candidates = (Path(args.source) / "manifest.json", DEFAULT_MANIFEST)
        found = next((path for path in candidates if path.is_file()), None)
        if found is None:
            raise ImportError("mock 后端需要 manifest.json，请用 --backend mock:路径 指定")
        backend = "mock:" + str(found)
    return backend


def start_engine(engine):
    """Run the engine in the background; the main thread keeps the server or the window."""
    worker = threading.Thread(target=engine.run, daemon=True, name="engine")
    worker.start()
    return worker


def isolate_stdout():
    """Headless output is JSON lines on stdout. Native libraries log to the C level stdout too
    (OpenCV's camera backends, the inference runtime), so fd 1 is pointed at stderr and Python's
    prints keep the real stdout. Nothing happens when stdout is not the process's own."""
    try:
        if sys.stdout.fileno() != 1:
            return
    except (AttributeError, OSError, ValueError):  # replaced by a test or a wrapper
        return
    try:
        keep = os.dup(1)
        os.dup2(2, 1)
    except OSError:
        return
    sys.stdout = os.fdopen(keep, "w", encoding="utf8", buffering=1)


def run_headless(engine, args):
    engine.on_record = lambda item: print(json.dumps(item, ensure_ascii=False), flush=True)
    engine.run()
    summary = engine.summary()
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if args.report:
        Path(args.report).write_text(
            json.dumps(
                {"frames": engine.records, "summary": summary}, ensure_ascii=False, indent=1
            ),
            encoding="utf8",
        )
    return 1 if engine.error and not engine.records else 0


def run_web(engine, args):
    try:
        httpd = Server(("127.0.0.1", args.port), Handler)
    except OSError:
        print("端口 %d 已被占用，请用 --port 指定其他端口" % args.port, file=sys.stderr)
        return 2
    httpd.shared = engine.shared
    httpd.engine = engine
    httpd.home = "demo" if args.demo else "test"
    worker = start_engine(engine)
    base = "http://127.0.0.1:%d" % httpd.server_port  # the bound port; --port 0 picks a free one
    for line in startup_lines(base, httpd.home):
        print(line, flush=True)
    url = base + "/"
    print("来源：%s；后端：%s。按 Ctrl+C 停止" % (engine.source.describe(), engine.reader.backend), flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        httpd.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        with engine.shared.cv:
            engine.shared.closed = True
            engine.shared.cv.notify_all()
        engine.stopped.set()
        worker.join(timeout=2)
        httpd.server_close()
    return 0


def run_window(engine, args):
    name = "PaperMind equations  (q / Esc to quit)"
    try:
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    except cv2.error as exc:
        print("无法打开窗口（没有显示器时请用 --web 或 --headless）：%s" % exc, file=sys.stderr)
        return 2
    worker = start_engine(engine)
    seen = -1
    try:
        while True:
            seq, image, _ = engine.shared.wait(seen, 0.2)
            if seq != seen and image is not None:
                seen = seq
                cv2.imshow(name, image)
            if not worker.is_alive():
                break
            key = cv2.waitKey(15) & 0xFF
            if key == ord("c"):
                engine.start_capture()  # the capture button of the window: c
            visible = cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) >= 1
            if key in (27, ord("q")) or not visible:
                break
    finally:
        engine.stopped.set()
        worker.join(timeout=2)
        cv2.destroyAllWindows()
    return 1 if engine.error else 0


def build_parser():
    backends = "、".join(["auto"] + list_backends())
    title = "PaperMind 手写方程实时测试：定位 → 识别 → 解方程"
    parser = argparse.ArgumentParser(prog="equations_live.py", description=title)
    parser.add_argument(
        "--source",
        default="camera",
        help="camera、camera:1、unitv2、video:文件 或 图片文件/目录（默认 camera）",
    )
    parser.add_argument(
        "--backend",
        default=None,
        help="OCR 后端：%s，或 mock[:manifest]（默认环境变量 PAPERMIND_EQUATION_OCR 或 auto，"
        "即 formula：手写公式模型）" % backends,
    )
    parser.add_argument("--threads", type=int, default=2, help="识别模型的 CPU 线程数（默认 2）")
    parser.add_argument("--stable", type=int, default=2, help="逐帧模式下连续多少帧读数一致才算稳定（默认 2）")
    parser.add_argument(
        "--steady",
        type=float,
        default=0.0,
        help="投票窗口的秒数：显示过去这段时间内各帧读数的投票结果，另一种读数要明显领先才切换。"
        "默认 0，即每一帧直接识别、直接显示（最简单的方案）",
    )
    parser.add_argument(
        "--capture-ms", type=int, default=1500, help="按下采集后读多少毫秒的画面再冻结结果（默认 1500）"
    )
    parser.add_argument("--max-frames", type=int, default=None, help="最多处理的帧数")
    parser.add_argument("--save-dir", default=None, help="把标注后的画面写入该目录（默认不保存）")
    parser.add_argument("--web", action="store_true", help="网页预览（默认；绑定 127.0.0.1）")
    parser.add_argument("--window", action="store_true", help="用 OpenCV 窗口显示")
    parser.add_argument(
        "--headless", action="store_true", help="不显示：每帧输出一行 JSON，最后输出一行汇总"
    )
    parser.add_argument("--report", default=None, help="无头模式下把全部结果写入该 JSON 文件")
    parser.add_argument("--loop", action="store_true", help="图片或视频播完后从头再来")
    parser.add_argument("--hold", type=int, default=1, help="每张图片连续送入几帧（默认 1）")
    parser.add_argument("--fps", type=float, default=None, help="图片源的播放帧率（默认网页/窗口 4 帧/秒，无头不限）")
    parser.add_argument("--port", type=int, default=8766, help="网页端口（默认 8766；0 表示自动分配空闲端口）")
    parser.add_argument(
        "--device", default=None, choices=["cpu", "mps"], help="识别模型的运行设备（默认由后端决定）"
    )
    parser.add_argument("--width", type=int, default=None, help="摄像头画面宽度")
    parser.add_argument("--height", type=int, default=None, help="摄像头画面高度")
    parser.add_argument("--open", action="store_true", help="自动打开浏览器")
    parser.add_argument(
        "--demo", action="store_true", help="首页 / 用演示页（同 /demo：深色大字，适合投影）；默认是测试页"
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if sum(bool(flag) for flag in (args.window, args.headless, args.web)) > 1:
        print("--web、--window 和 --headless 只能选一个", file=sys.stderr)
        return 2
    if args.headless:
        isolate_stdout()
    try:
        ocr = make_ocr(resolve_backend(args), device=args.device, threads=args.threads)
    except ImportError as exc:
        print("OCR 后端不可用：%s" % exc, file=sys.stderr)
        return 2
    reader = EquationReader(ocr, stable_frames=max(1, args.stable))
    fps = args.fps if args.fps is not None else (None if args.headless else 4.0)
    try:
        source = make_source(
            args.source, args.width, args.height, loop=args.loop, fps=fps, repeat=max(1, args.hold)
        )
        source.open()
    except (SourceError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    # Headless prints every frame as it was read: the vote is for the pages and the window.
    vote = Steady(window=args.steady) if args.steady > 0 and not args.headless else None
    shared = Shared(source.describe(), ocr.describe(), reader.stable_frames, args.steady if vote is not None else 0.0, args.capture_ms)
    engine = Engine(source, reader, args.max_frames, args.save_dir, shared, steady=vote, capture_ms=args.capture_ms)
    if args.headless:
        engine.shared = None
    try:
        if args.headless:
            return run_headless(engine, args)
        if args.window:
            return run_window(engine, args)
        return run_web(engine, args)
    except KeyboardInterrupt:
        return 130
    finally:
        source.close()
        ocr.close()


if __name__ == "__main__":
    sys.exit(main())
