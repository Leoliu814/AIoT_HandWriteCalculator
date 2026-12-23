"""Checks for asynchronous preview. Uses generated inputs only."""

import base64
import io
import json
from pathlib import Path
from queue import Queue, Empty
import sys
import threading
import time
import unittest
from unittest.mock import Mock

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app
import device
from live import LiveFeed, decode
from papermind.free import FreeReader


def fixture(name):
    return (ROOT / "assets" / ("plain-" + name + ".jpg")).read_bytes()


class Camera:
    def __init__(self):
        self.items = Queue()
        self.closed = False

    def push(self, seq, jpeg):
        self.items.put((seq - 1, time.monotonic(), jpeg))

    def read(self):
        try:
            return self.items.get(timeout=0.03)
        except Empty:
            return None

    def close(self):
        self.closed = True


class PreviewTests(unittest.TestCase):
    def test_preview_can_advance_while_ocr_is_blocked(self):
        camera = Camera()
        resume, busy = threading.Event(), threading.Event()

        def detect(image, mode):
            busy.set()
            resume.wait(3)
            return {"found": False}

        feed = LiveFeed(camera, Mock(detect=detect))
        try:
            camera.push(1, fixture("change"))
            first, jpeg = feed.preview(0, 0, "auto", 1)
            self.assertEqual(first["seq"], 1)
            self.assertTrue(busy.wait(1))
            camera.push(2, fixture("right"))
            nxt, jpeg = feed.preview(1, 0, "auto", 1)
            self.assertEqual(nxt["seq"], 2)
            self.assertEqual(jpeg, fixture("right"))
            self.assertNotIn("inference", nxt)
            self.assertFalse(resume.is_set())
        finally:
            resume.set()
            feed.close()
        self.assertTrue(camera.closed)
        self.assertFalse(feed.worker.is_alive())
        self.assertFalse(feed.capture.is_alive())

    def test_latest_and_frozen_frames(self):
        camera = Camera()
        feed = LiveFeed(camera, FreeReader())
        try:
            for i in range(1, 26):
                camera.push(i, fixture("order" if i == 22 else "right"))
            with feed.cv:
                self.assertTrue(
                    feed.cv.wait_for(lambda: feed.history and feed.history[-1][0] == 25, timeout=2)
                )
            result, _ = feed.preview(0, 0, "auto", 1)
            self.assertEqual(result["seq"], 25)
            with feed.cv:
                self.assertTrue(feed.cv.wait_for(lambda: feed.result is not None, timeout=2))
            self.assertTrue(feed.result[2]["outcome"]["correct"])
            old = feed.freeze(22, 0, "auto")
            self.assertEqual(old["seq"], 22)
            self.assertEqual(old["outcome"]["result"], "200")
            self.assertFalse(feed.freeze(2, 0, "auto")["found"])
            self.assertIsNone(feed.result)
        finally:
            feed.close()

    def test_rotate_discards_outdated_results(self):
        camera = Camera()
        stale = threading.Event()
        resume = threading.Event()

        def detect(im, mode):
            if im.shape[0] < im.shape[1]:
                stale.set()
                resume.wait(2)
            return {"found": False, "shape": im.shape}

        feed = LiveFeed(camera, Mock(detect=detect))
        try:
            camera.push(1, fixture("right"))
            feed.preview(0, 0, "auto", 7)
            self.assertTrue(stale.wait(1))
            camera.push(2, fixture("right"))
            meta, _ = feed.preview(1, 1, "auto", 8)
            self.assertNotIn("inference", meta)
            resume.set()
            with feed.cv:
                self.assertTrue(feed.cv.wait_for(lambda: feed.result is not None, timeout=2))
            self.assertEqual(feed.result[0], (1, "auto", 8))
            self.assertEqual(feed.result[2]["shape"], (1280, 720))
        finally:
            resume.set()
            feed.close()

    def test_rotation_matches_ocr_without_resampling(self):
        jpeg = fixture("order")
        for turns in range(4):
            result = app.orient_jpeg(jpeg, turns)
            self.assertTrue(result.endswith(jpeg[2:]))
            shown = ImageOps.exif_transpose(Image.open(io.BytesIO(result)))
            expected = decode(jpeg, turns)
            self.assertEqual(shown.size, expected.shape[::-1])
            self.assertLess(
                np.mean(np.abs(np.float32(shown.convert("L")) - np.float32(expected))), 1
            )

    def test_fragmented_binary_response(self):
        board = device.Board()
        jpeg = fixture("order")
        header = json.dumps({"seq": 22, "jpegLength": len(jpeg)}).encode()
        payload = b"PM1 " + header + b"\n" + jpeg
        board.channel = Mock()
        chunks = iter(payload[i : i + 1797] for i in range(0, len(payload), 1797))
        board.channel.recv.side_effect = lambda n: next(chunks)
        board.channel.recv_stderr_ready.return_value = False
        actual = board._receive(preview=True)
        self.assertEqual(actual["seq"], 22)
        self.assertEqual(actual["jpeg"], jpeg)
        self.assertEqual(board.buffer, b"")
        with self.assertRaises(device.DeviceError):
            board._read_image(4000000)

    def test_bad_sequence_ids(self):
        for key, url in (("generation", "preview"), ("after", "preview"), ("seq", "freeze")):
            for invalid in (1.2, True, None, -1, 2**40, "1"):
                with self.assertRaises(ValueError):
                    app.process("/api/device/" + url, {key: invalid})


if __name__ == "__main__":
    unittest.main(verbosity=2)
