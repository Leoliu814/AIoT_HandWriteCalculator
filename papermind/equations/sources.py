"""Frame sources with one interface: open(), read() -> (ok, frame_bgr, meta), close(), describe().

read() hands out a frame at most once and only the newest one exists: camera and video
frames are captured in a thread and older ones are dropped while the reader is busy.
A finite source (images, a video file) ends with (False, None, {"end": True}).
"""

import threading
import time
from pathlib import Path

import cv2
import numpy as np

CAMERA_HINT = "无法打开相机。macOS 请到「系统设置 → 隐私与安全性 → 相机」允许终端访问相机后重试"
UNIT_HINT = "未找到 UnitV2 直连网卡。请用数据线连接 UnitV2，等待设备启动后重试"
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


class SourceError(Exception):
    """A source cannot be opened or died. str() is a Chinese message for the user."""


def _device():
    """The repo's device module (UnitV2 transport), imported only when it is needed."""
    import device

    return device


class Source:
    name = "source"

    def open(self):
        pass

    def read(self):
        """(True, frame_bgr, meta) for a new frame, (False, None, {}) when none is ready yet."""
        return False, None, {}

    def close(self):
        pass

    def describe(self):
        return self.name


class _Stream(Source):
    """A capture thread keeps only the newest frame of a blocking capture."""

    def __init__(self, loop=False):
        self.loop = loop
        self.lock = threading.Lock()
        self.latest = None
        self.served = 0
        self.seq = 0
        self.ended = False
        self.error = None
        self.stop = threading.Event()
        self.thread = None
        self.interval = 0.0  # seconds between captured frames; 0 means as fast as possible

    def _start(self):
        self.thread = threading.Thread(target=self._grab, daemon=True, name=self.name)
        self.thread.start()

    def _grab(self):
        due = time.monotonic()
        try:
            while not self.stop.is_set():
                if self.interval:
                    due += self.interval
                    self.stop.wait(max(0.0, due - time.monotonic()))
                frame = self._capture()
                if frame is None:
                    if self.loop and self._rewind():
                        continue
                    with self.lock:
                        self.ended = True
                    return
                with self.lock:
                    self.seq += 1
                    self.latest = (self.seq, frame)
        except Exception as exc:  # reported through read()
            with self.lock:
                self.error = exc

    def read(self):
        with self.lock:
            if self.error is not None:
                raise SourceError("画面读取失败：%s" % self.error) from self.error
            latest = self.latest
            if latest is not None and latest[0] != self.served:
                self.served = latest[0]
                return True, latest[1], {"seq": latest[0]}
            if self.ended:
                return False, None, {"end": True}
        return False, None, {}

    def close(self):
        """Stop capturing. True once the capture thread is gone, so the device is free."""
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=2.0)
            return not self.thread.is_alive()
        return True

    def _capture(self):
        raise NotImplementedError

    def _rewind(self):
        return False


class CameraSource(_Stream):
    """A webcam through cv2.VideoCapture. Fails with the macOS camera hint when closed off."""

    name = "camera"

    def __init__(self, index=0, width=None, height=None):
        super().__init__()
        self.index = int(index)
        self.width = width
        self.height = height
        self.cap = None
        self.failures = 0

    def open(self):
        self.cap = cv2.VideoCapture(self.index)
        if not self.cap.isOpened():
            self.cap.release()
            self.cap = None
            raise SourceError(CAMERA_HINT)
        if self.width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.width))
        if self.height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.height))
        self._start()

    def _capture(self):
        """Wait for the next frame; a camera that stops delivering is an error, not the end."""
        while not self.stop.is_set():
            ok, frame = self.cap.read()
            if ok:
                self.failures = 0
                return frame
            self.failures += 1
            if self.failures > 40:
                raise RuntimeError("camera_read_failed")
            self.stop.wait(0.01)
        return None

    def close(self):
        # Never release a device that the capture thread is still reading from.
        if super().close() and self.cap is not None:
            self.cap.release()
            self.cap = None

    def describe(self):
        return "摄像头 %d" % self.index


class VideoSource(_Stream):
    """A video file, played at its own pace; frames are skipped when reading is slower."""

    name = "video"

    def __init__(self, path, loop=False):
        super().__init__(loop)
        self.path = Path(path)
        self.cap = None

    def open(self):
        if not self.path.is_file():
            raise SourceError("找不到视频文件：%s" % self.path)
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            raise SourceError("无法打开视频：%s" % self.path)
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.interval = 1.0 / fps if 0 < fps <= 240 else 0.0
        self._start()

    def _capture(self):
        ok, frame = self.cap.read()
        return frame if ok else None

    def _rewind(self):
        """Back to the first frame; some codecs refuse to seek after the end, so reopen then."""
        if self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0):
            return True
        self.cap.release()
        self.cap = cv2.VideoCapture(str(self.path))
        return self.cap.isOpened()

    def close(self):
        if super().close() and self.cap is not None:
            self.cap.release()
            self.cap = None

    def describe(self):
        return "视频 %s" % self.path.name


class ImageSource(Source):
    """One image file or a directory of images, each image one frame, sorted by name.

    repeat > 1 hands the same image out that many times, like a camera that keeps seeing
    the same page, so a reading can become stable.
    """

    name = "image"

    def __init__(self, path, loop=False, fps=None, repeat=1):
        self.path = Path(path)
        self.loop = loop
        self.interval = 1.0 / float(fps) if fps else 0.0
        self.repeat = max(1, int(repeat))
        self.files = []
        self.index = 0
        self.left = 0
        self.current = None  # (name, frame) while an image is still being repeated
        self.seq = 0
        self.last = 0.0

    def open(self):
        if self.path.is_dir():
            files = sorted(p for p in self.path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        elif self.path.is_file():
            if self.path.suffix.lower() not in IMAGE_SUFFIXES:
                raise SourceError("不是图片文件：%s" % self.path)
            files = [self.path]
        else:
            raise SourceError("找不到图片或目录：%s" % self.path)
        if not files:
            raise SourceError("目录里没有图片：%s" % self.path)
        self.files = files

    def read(self):
        if self.interval and time.monotonic() - self.last < self.interval:
            return False, None, {}
        while self.left == 0 and self.index < len(self.files):
            path = self.files[self.index]
            self.index += 1
            frame = cv2.imread(str(path), cv2.IMREAD_COLOR)  # detect() only reads the frame
            if frame is not None:
                self.current, self.left = (path.name, frame), self.repeat
        if self.left == 0:
            if not self.loop:
                return False, None, {"end": True}
            self.index = 0
            return False, None, {}
        self.left -= 1
        self.seq += 1
        self.last = time.monotonic()
        name, frame = self.current
        return True, frame, {"seq": self.seq, "name": name}

    def describe(self):
        if len(self.files) == 1:
            return "图片 %s" % self.files[0].name
        return "图片目录 %s（%d 张）" % (self.path, len(self.files))


class UnitV2Source(Source):
    """The UnitV2 camera over the board's private SSH channel, same protocol as app.py.

    Each read() polls "preview" for the newest frame, which also keeps the board
    session alive (it ends after 15 seconds without a request).
    """

    name = "unitv2"

    def __init__(self, board=None):
        self.board = board if board is not None else _device().Board()
        self.seq = -1
        self.generation = 0

    def open(self):
        device = _device()
        if not device.route_ready():
            raise SourceError(UNIT_HINT)
        try:
            self.board.start(True)
        except device.DeviceError as exc:
            raise SourceError(str(exc)) from exc
        if not self.board.camera:
            raise SourceError("UnitV2 相机未能启动，请关闭占用相机的原厂预览后重试")
        self.generation += 1
        self.seq = -1

    def read(self):
        device = _device()
        try:
            data = self.board.call(
                "preview", mode="auto", turns=0, after=self.seq, generation=self.generation
            )
        except device.DeviceError as exc:
            raise SourceError(str(exc)) from exc
        jpeg = data.get("jpeg")
        if not jpeg:
            return False, None, {"seq": data.get("seq")}
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise SourceError("UnitV2 画面解码失败，请重新连接")
        self.seq = int(data.get("seq", self.seq + 1))
        return True, frame, {"seq": self.seq, "age": data.get("age"), "size": data.get("size")}

    def close(self):
        self.board.close()

    def describe(self):
        return "UnitV2 相机"


def make_source(spec, width=None, height=None, loop=False, fps=None, repeat=1):
    """Build a source from "camera", "camera:1", "unitv2", "video:PATH" or an image path."""
    kind, _, arg = spec.partition(":")
    if kind == "camera":
        return CameraSource(int(arg or 0), width, height)
    if kind == "unitv2":
        return UnitV2Source()
    if kind == "video":
        return VideoSource(arg, loop)
    return ImageSource(spec, loop, fps, repeat)
