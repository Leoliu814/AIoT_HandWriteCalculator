"""UnitV2 live pipeline. The capture loop never waits for inference or the viewer."""

import threading
import time
from collections import deque

import cv2
import numpy as np


def decode(data, turns, color=False):
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), 1 if color else 0)
    if image is None:
        raise RuntimeError("camera_decode")
    if turns:
        image = cv2.rotate(
            image,
            (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE)[turns],
        )
    return image


def age(stamp):
    return max(0, round(1000 * (time.monotonic() - stamp)))


class LiveFeed:
    """The small ring is only for explicitly freezing the frame shown by the UI.
    Both the preview and classifier go straight to the newest frame each time.
    """

    def __init__(self, camera, reader):
        self.camera = camera
        self.reader = reader
        self.cv = threading.Condition()
        self.history = deque(maxlen=20)
        self.stopped = False
        self.failure = None
        self.request = None
        self.active_until = 0.0
        self.result = None
        self.worker = threading.Thread(target=self._infer, daemon=True, name="ocr")
        self.capture = threading.Thread(target=self._grab, daemon=True, name="capture")
        self.capture.start()
        self.worker.start()

    def _fail(self, reason):
        with self.cv:
            self.failure = reason
            self.cv.notify_all()

    def _grab(self):
        try:
            while not self.stopped:
                frame = self.camera.read()
                if frame is not None:
                    seq, stamp, jpeg = frame
                    with self.cv:
                        self.history.append((seq + 1, stamp, jpeg))
                        self.cv.notify_all()
        except Exception:
            self._fail("camera_disconnected")
        finally:
            self.camera.close()

    def _read(self, item, turns, mode):
        seq, stamp, data = item
        image = decode(data, turns)
        result = self.reader.detect(image, mode)
        result.update(seq=seq, device="UnitV2")
        return result

    def _infer(self):
        previous = None
        try:
            while True:
                with self.cv:
                    while not self.stopped:
                        if (
                            self.history
                            and self.request is not None
                            and time.monotonic() < self.active_until
                            and (self.history[-1][0], self.request) != previous
                        ):
                            break
                        self.cv.wait(timeout=1)
                    if self.stopped:
                        return
                    frame = self.history[-1]
                    request = self.request
                    previous = (frame[0], request)
                turns, mode, generation = request
                result = self._read(frame, turns, mode)
                with self.cv:
                    if self.request == request and not self.stopped:
                        self.result = (request, frame[1], result)
        except Exception:
            self._fail("inference_failed")

    def _latest(self, after=-1):
        end = time.monotonic() + 6
        with self.cv:
            while True:
                if self.failure or self.stopped:
                    raise RuntimeError(self.failure or "camera_stopped")
                if self.history and self.history[-1][0] != after:
                    item = self.history[-1]
                    if age(item[1]) < 1500:
                        return item
                remaining = end - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError("camera_timeout")
                self.cv.wait(remaining)

    def preview(self, after, turns, mode, generation):
        request = (turns, mode, generation)
        with self.cv:
            if self.request != request:
                self.request = request
                self.result = None
            self.active_until = time.monotonic() + 0.45
            self.cv.notify_all()
        seq, stamp, jpeg = self._latest(after)
        with self.cv:
            self.active_until = time.monotonic() + 0.45
            self.cv.notify_all()
            sample = self.result
        meta = dict(seq=seq, age=age(stamp), turns=turns, size=[1280, 720])
        if sample and sample[0] == request and sample[2]["seq"] <= seq:
            meta["inference"] = dict(sample[2], age=age(sample[1]))
        return meta, jpeg

    def freeze(self, seq, turns, mode):
        with self.cv:
            self.request = None
            self.result = None
            item = next((a for a in reversed(self.history) if a[0] == seq), None)
        if item is None:
            return dict(found=False, seq=seq, issue="定格画面已过期，请继续预览后重试")
        return self._read(item, turns, mode)

    def get(self):
        # Compatibility with the one-shot diagnostic command.
        return decode(self._latest()[2], 0, color=True)

    def close(self):
        with self.cv:
            self.stopped = True
            self.cv.notify_all()
        self.capture.join(timeout=1)
        self.worker.join(timeout=1)
        with self.cv:
            self.history.clear()
            self.result = None
