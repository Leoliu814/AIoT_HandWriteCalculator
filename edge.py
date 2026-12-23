"""Runs inside the UnitV2 over a private SSH channel. No TCP listener or image files."""

import base64
import json
import os
import select
import sys
import threading
import time
import cv2
import numpy as np
from papermind.free import FreeReader


def send(payload, jpeg=None):
    if jpeg is not None:
        payload["jpegLength"] = len(jpeg)
    head = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    sys.stdout.buffer.write(b"PM1 " + head + b"\n" + (jpeg or b""))
    sys.stdout.buffer.flush()


class Frames:
    """Keep only the current image. Avoid displaying queued frames after a slow request."""

    def __init__(self, cap):
        self.cap = cap
        self.latest = None
        self.stop = threading.Event()
        self.failed = False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        try:
            while not self.stop.is_set():
                ok, frame = self.cap.read()
                if not ok:
                    break
                self.latest = (time.monotonic(), frame)
        finally:
            self.failed = True

    def get(self):
        end = time.monotonic() + 6
        while self.latest is None and time.monotonic() < end and not self.failed:
            time.sleep(0.02)
        if self.failed or self.latest is None or time.monotonic() - self.latest[0] > 2:
            raise RuntimeError("camera_timeout")
        return self.latest[1]

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2)
        if not self.thread.is_alive():
            self.cap.release()


def read_cam(reader, frames, mode, turns=0):
    frame = frames.get()
    if turns:
        frame = np.ascontiguousarray(np.rot90(frame, -turns))
    data = reader.detect(frame, mode)
    shape = (432, 768) if turns % 2 else (768, 432)
    thumb = cv2.resize(frame, shape, interpolation=cv2.INTER_LINEAR)
    ok, jpg = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 69])
    if not ok:
        raise RuntimeError("preview_failed")
    data.update(
        image=base64.b64encode(jpg).decode("ascii"),
        size=[int(frame.shape[1]), int(frame.shape[0])],
    )
    return data


def main(cap=None, fd=None):
    if os.geteuid() == 0:
        raise RuntimeError("Run as the device user")
    cv2.setNumThreads(1)
    frames = Frames(cap) if cap is not None else None
    try:
        if fd is not None:
            from unit_camera import NativeCamera
            from live import LiveFeed

            try:
                native = NativeCamera(fd)
            except (OSError, RuntimeError, ValueError):
                send({"nativeUnavailable": True})
                return
        reader = FreeReader()
        if fd is not None:
            frames = LiveFeed(native, reader)
        send(
            {
                "ready": True,
                "camera": bool(frames),
                "livePreview": fd is not None,
                "cv": cv2.__version__,
                "uid": os.getuid(),
            }
        )
        while select.select([sys.stdin], [], [], 15)[0]:
            raw = sys.stdin.buffer.readline(1400000)
            if not raw:
                break
            req = json.loads(raw)
            cmd = req["op"]
            if cmd == "stop":
                break
            mode = req.get("mode", "auto")
            jpeg = None
            if cmd == "preview" and fd is not None:
                data, jpeg = frames.preview(req["after"], req["turns"], mode, req["generation"])
            elif cmd == "freeze" and fd is not None:
                data = frames.freeze(req["seq"], req["turns"], mode)
            elif cmd == "keep":
                data = {"ready": True}
            elif cmd == "frame" and frames:
                data = read_cam(reader, frames, mode, req.get("turns", 0) % 4)
            elif cmd == "sample" and req.get("key") in ("change", "order", "mistake", "right"):
                data = reader.detect(cv2.imread("assets/plain-" + req["key"] + ".jpg"), mode)
            elif cmd == "pad" or (cmd == "photo" and frames is None):
                buf = np.frombuffer(base64.b64decode(req["ink"], validate=True), np.uint8)
                ink = cv2.imdecode(buf, 0)
                data = reader.detect(ink, mode, digital=(cmd == "pad"))
            else:
                data = {"error": "unknown_request"}
            data["device"] = "UnitV2"
            send(data, jpeg)
    except (BrokenPipeError, ConnectionError):
        pass
    except Exception as e:
        send({"error": str(e)[:120]})
    finally:
        if frames:
            frames.close()


if __name__ == "__main__":
    main()
