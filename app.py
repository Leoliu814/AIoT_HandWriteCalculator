"""PaperMind local dashboard and private bridge to the camera."""

import argparse
import atexit
import base64
import json
import io
import os
import socket
import struct
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

import device
from papermind.free import FreeReader, assessed

ROOT = Path(__file__).resolve().parent
MAX_BYTES = 6600000
board = device.Board()
local_reader = FreeReader()
local_lock = threading.Lock()
cv2.setNumThreads(2)
atexit.register(board.close)

ASSETS = {
    "/": ("web/index.html", "text/html; charset=utf-8"),
    "/app.js": ("web/app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("web/style.css", "text/css; charset=utf-8"),
    "/logo.svg": ("web/logo.svg", "image/svg+xml"),
    "/strokes.json": ("assets/strokes.json", "application/json"),
    "/multi.jpg": ("assets/plain-multi.jpg", "image/jpeg"),
}
for key in ["change", "order", "right", "mistake"]:
    ASSETS["/" + key + ".jpg"] = ("assets/plain-" + key + ".jpg", "image/jpeg")


def unpack_image(content):
    if not isinstance(content, str) or len(content) > MAX_BYTES:
        raise ValueError("图片太大")
    try:
        raw = base64.b64decode(content, validate=True)
        with Image.open(io.BytesIO(raw), formats=["JPEG", "PNG"]) as im:
            if im.width > 2200 or im.height > 2200 or im.width * im.height > 3800000:
                raise ValueError("请缩小至 2000 像素以内")
            img = np.asarray(im.convert("L"))
        return img
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as e:
        raise ValueError("无法读取图片，请使用 JPG 或 PNG") from e


def orient_jpeg(raw, turns):
    """Attach EXIF orientation to a camera JPEG. No second lossy encoding."""
    if not turns:
        return raw
    orientation = (1, 6, 3, 8)[turns]
    tiff = b"MM" + struct.pack(">HIH", 42, 8, 1)
    tiff += struct.pack(">HHIHHI", 0x112, 3, 1, orientation, 0, 0)
    app1 = b"Exif\x00\x00" + tiff
    return raw[:2] + b"\xff\xe1" + struct.pack(">H", len(app1) + 2) + app1 + raw[2:]


def counter(body, key):
    n = body.get(key, 0)
    if type(n) is not int or not 0 <= n <= 4294967296:
        raise ValueError("帧编号无效")
    return n


def process(url, body):
    mode = body.get("mode", "auto")
    if mode not in ("check", "calculate", "auto"):
        raise ValueError("未知模式")
    turns = body.get("turns", 0)
    if not isinstance(turns, int) or not 0 <= turns <= 3:
        raise ValueError("旋转方向无效")
    if url == "/api/review":
        return assessed(body.get("text", ""), mode)
    if url in ("/api/pad", "/api/photo"):
        im = unpack_image(body.get("image"))
        if turns:
            im = np.ascontiguousarray(np.rot90(im, -turns))
        if url == "/api/pad" and (im.shape[0] > 512 or im.shape[1] > 1600):
            raise ValueError("手写板尺寸异常")
        if url == "/api/pad" and body.get("onBoard") is True:
            return board.pad(im, mode)
        t = time.perf_counter()
        with local_lock:
            result = local_reader.detect(im, mode, digital=url == "/api/pad")
        result.update(device="PC", ms=round((time.perf_counter() - t) * 1000, 1))
        return result
    if url == "/api/device/selftest":
        return board.selftest()
    if url == "/api/device/open":
        return board.start(True)
    if url == "/api/device/preview":
        return board.call(
            "preview",
            mode=mode,
            turns=turns,
            after=counter(body, "after"),
            generation=counter(body, "generation"),
        )
    if url == "/api/device/freeze":
        return board.call("freeze", mode=mode, turns=turns, seq=counter(body, "seq"))
    if url == "/api/device/frame":
        return board.call("frame", mode=mode, turns=turns)
    if url == "/api/device/keep":
        return board.call("keep")
    if url == "/api/device/close":
        board.close()
        return {"closed": True}
    raise ValueError("未知请求")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def setup(self):
        super().setup()
        self.connection.settimeout(20)

    def handle(self):
        # Closing the page can reset an idle persistent connection on Windows.
        try:
            super().handle()
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            self.close_connection = True

    def log_message(self, *args):
        pass

    def reply(self, payload, mime="application/json; charset=utf-8", status=200, meta=None):
        if not isinstance(payload, bytes):
            payload = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
        if status >= 400:
            self.close_connection = True
        self.send_response(status)
        if self.close_connection:
            self.send_header("Connection", "close")
        if meta is not None:
            head = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            self.send_header("X-PaperMind", base64.b64encode(head).decode("ascii"))
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
            "connect-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'",
        )
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def local(self):
        host = self.headers.get("Host", "")
        if host not in [
            "127.0.0.1:%d" % self.server.server_port,
            "localhost:%d" % self.server.server_port,
        ]:
            return False
        origin = self.headers.get("Origin")
        return origin is None or origin == "http://" + host

    def do_GET(self):
        if not self.local():
            return self.reply({}, status=403)
        path = urlsplit(self.path).path
        if path == "/api/status":
            return self.reply(
                {
                    "app": "PaperMind",
                    "route": device.route_ready(),
                    "paired": device.KEYS.is_file(),
                    "version": "2.3",
                    "camera": bool(board.camera),
                }
            )
        if path not in ASSETS:
            return self.reply({"error": "Not found"}, status=404)
        rel, mime = ASSETS[path]
        return self.reply((ROOT / rel).read_bytes(), mime)

    def do_POST(self):
        if not self.local() or self.headers.get_content_type() != "application/json":
            return self.reply({}, status=403)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BYTES:
                return self.reply({"error": "请求大小异常"}, status=413)
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("请求格式错误")
            path = urlsplit(self.path).path
            data = process(path, body)
            if path == "/api/device/preview":
                jpeg = orient_jpeg(data.pop("jpeg"), data["turns"])
                self.reply(jpeg, "image/jpeg", meta=data)
                return
            self.reply(data)
        except device.DeviceError as err:
            self.reply({"error": str(err)}, status=503)
        except (json.JSONDecodeError, UnicodeError):
            self.reply({"error": "请求格式错误"}, status=400)
        except (ValueError, cv2.error, TypeError) as err:
            self.reply(
                {"error": str(err) if isinstance(err, ValueError) else "无法识别，请重试"},
                status=400,
            )
        except Exception:
            self.reply({"error": "处理未完成，请重新打开页面或重试"}, status=500)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--open", action="store_true", help="Open the dashboard in your browser")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    url = "http://127.0.0.1:%d/" % args.port
    try:
        httpd = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError:
        import urllib.request

        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
            url + "api/status", timeout=2
        ) as r:
            if json.load(r).get("app") != "PaperMind":
                raise
        if args.open:
            webbrowser.open(url)
        return
    print("PaperMind  " + url, flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        board.close()


if __name__ == "__main__":
    main()
