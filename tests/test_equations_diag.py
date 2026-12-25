"""The picture check of the live program: numbers and hints on drawn frames, its wiring in the
engine and its endpoint. No camera and no model: frames are synthetic, readings are scripted.
"""

import json
import sys
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import equations_live  # noqa: E402
from papermind.equations import diag, steady  # noqa: E402

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
A, B = "3x+5=20", "3x+5=26"
QUAD = [[0.3, 0.4], [0.7, 0.4], [0.7, 0.5], [0.3, 0.5]]
DARK = "画面太暗：检查镜头是否被挡、纸面是否有光"
EMPTY = "画面里没有内容：请把纸放到镜头前 30～60 厘米处"
NO_INK = "没有看到笔迹：用深色的笔，或把纸移近一些"
FINE = "笔迹太细：把纸移近一些（30～60 厘米）"
BRIGHT = "画面过亮：请避开强光直射"


def blank(gray, width=1280, height=720):
    """A frame of one colour: a covered lens, a blank sheet."""
    return np.full((height, width, 3), gray, np.uint8)


def page(width=1280, height=720, paper=215, stroke=None):
    """A sheet of paper with two rows of thick L-shaped strokes; the strokes and their places
    shrink with the frame (14 px strokes 50 px long on the 1280x720 one)."""
    image = blank(paper, width, height)
    stroke = max(1, round(width / 90)) if stroke is None else stroke
    unit = width / 1280
    for row in range(2):
        for col in range(9):
            x, top = round((70 + col * 130) * unit), round((180 + row * 220) * height / 720)
            foot = round(50 * unit)
            cv2.line(image, (x, top), (x, top + foot), (0, 0, 0), stroke)
            cv2.line(image, (x, top + foot), (x + round(34 * unit), top + foot), (0, 0, 0), stroke)
    return image


def photo_like():
    """A page as a camera gives it: uneven light, soft edges, sensor noise."""
    light = np.linspace(0.8, 1.0, 1280, dtype=np.float32)[None, :, None]
    image = cv2.GaussianBlur(page(), (0, 0), 0.8).astype(np.float32) * light
    noise = np.random.default_rng(1).normal(0, 3, image.shape)
    return np.clip(image + noise, 0, 255).astype(np.uint8)


def reading(text, ms=5.0):
    """A frame result as EquationReader.detect() returns it for one line; ms is how long it took."""
    found = bool(text)
    line = dict(text=text, normalized=text, score=0.95, repaired=False, edits=0, quad=QUAD, box=[0.3, 0.4, 0.4, 0.1], angle=0.0)
    return dict(
        found=found,
        located=int(found),
        lines=[line] if found else [],
        kind="equation" if found else "unknown",
        solution={"x": text} if found else None,
        answer=text,
        display=text,
        steps=["%s -> %s" % (text, text)] if found else [],
        issue="" if found else "未发现算式",
        repaired=False,
        stable=False,
        run=1,
        mode="auto",
        solver=True,
        backend="fake",
        ms=ms,
        timing={"total": ms},
    )


class ListSource:
    """Hands out copies of one frame, like a camera that keeps seeing the same page. count None
    never ends; pause waits between frames, like a camera that delivers at a rate."""

    name = "list"

    def __init__(self, frame, count, pause=0.0):
        self.frame, self.count, self.pause, self.seq = frame, count, pause, 0

    def read(self):
        if self.pause:
            time.sleep(self.pause)
        if self.count is not None and self.seq >= self.count:
            return False, None, {"end": True}
        self.seq += 1
        return True, self.frame.copy(), {"seq": self.seq}

    def close(self):
        pass

    def describe(self):
        return "list source"


class ScriptedReader:
    """Reads a scripted list of frame results in order; the last one is repeated."""

    backend = "fake"

    def __init__(self, readings):
        self.readings = list(readings)

    def detect(self, frame):
        return dict(self.readings.pop(0) if len(self.readings) > 1 else self.readings[0])


def run_out(engine):
    while engine.step():
        pass


def build(readings, **options):
    """An engine on small drawn pages with the vote on, and its shared state."""
    shared = equations_live.Shared("list source", "fake", 2)
    engine = equations_live.Engine(
        ListSource(page(128, 72), len(readings)),
        ScriptedReader(readings),
        shared=shared,
        steady=steady.Steady(window=2.55),
        **options,
    )
    return engine, shared


class FrameTests(unittest.TestCase):
    def test_a_black_frame_is_too_dark(self):
        stats = diag.describe(blank(32))  # what the real camera gave: mean 32, nothing to see
        self.assertEqual((stats["width"], stats["height"], stats["mean"], stats["std"]), (1280, 720, 32.0, 0.0))
        self.assertEqual((stats["ink"], stats["sharpness"]), (0.0, 0.0))
        self.assertEqual(stats["advice"], [DARK])
        self.assertNotIn("stroke_px", stats)  # no ink: no stroke or glyph to measure
        self.assertNotIn("glyph_px", stats)

    def test_a_flat_frame_has_nothing_in_view(self):
        stats = diag.describe(blank(128))
        self.assertEqual((stats["mean"], stats["std"], stats["ink"]), (128.0, 0.0, 0.0))
        self.assertEqual(stats["advice"], [EMPTY])

    def test_a_page_without_ink_says_so(self):
        light = np.tile(np.linspace(150, 230, 1280).astype(np.uint8), (720, 1))  # light falls off
        stats = diag.describe(light)
        self.assertGreaterEqual(stats["std"], diag.FLAT_STD)  # there is variation ...
        self.assertEqual((stats["ink"], stats["advice"]), (0.0, [NO_INK]))  # ... but nothing written

    def test_a_page_with_thick_strokes_needs_no_advice(self):
        stats = diag.describe(page())
        self.assertEqual(stats["advice"], [])
        self.assertGreater(stats["ink"], 0)
        self.assertGreater(stats["sharpness"], 0)
        self.assertTrue(4.0 <= stats["stroke_px"] <= 20.0, stats["stroke_px"])  # 14 px strokes
        self.assertTrue(40.0 <= stats["glyph_px"] <= 80.0, stats["glyph_px"])  # 50 px + thickness
        self.assertIsInstance(stats["stroke_px"], float)

    def test_an_overexposed_frame_is_too_bright(self):
        over = blank(250)
        for index in range(12):  # lighter blocks: variation, but too little contrast to be ink
            cv2.rectangle(over, (60 + index * 100, 100), (90 + index * 100, 600), (215, 215, 215), -1)
        stats = diag.describe(over)
        self.assertGreater(stats["mean"], diag.BRIGHT_MEAN)
        self.assertEqual((stats["ink"], stats["advice"]), (0.0, [BRIGHT]))
        self.assertEqual(diag.describe(blank(250))["advice"], [BRIGHT, EMPTY])  # blank and blown out

    def test_advice_follows_the_numbers(self):
        def hints(mean, std, ink=0.01, stroke=4.0):
            stats = {"mean": mean, "std": std, "ink": ink}
            if ink:
                stats["stroke_px"] = stroke
            return diag.advice(stats)

        self.assertEqual(hints(32, 2.1, ink=0.0), [DARK])
        self.assertEqual(hints(45, 18.0, ink=0.0), [DARK])  # dim, with something in view
        self.assertEqual(hints(128, 0.0, ink=0.0), [EMPTY])
        self.assertEqual(hints(149, 25.0, ink=0.0), [NO_INK])
        self.assertEqual(hints(149, 25.0, ink=diag.NO_INK / 2), [NO_INK])  # specks are not writing
        self.assertEqual(hints(149, 25.0), [])
        self.assertEqual(hints(149, 25.0, stroke=diag.FINE_STROKE - 0.2), [FINE])
        self.assertEqual(hints(240, 30.0, ink=0.0), [BRIGHT])
        self.assertEqual(hints(240, 0.0, ink=0.0), [BRIGHT, EMPTY])
        self.assertEqual(hints(250, 12.0, ink=0.0, stroke=0.5), [BRIGHT])  # the light comes first
        for mean, std, ink in ((10, 0, 0), (100, 0, 0), (128, 20, 0), (128, 20, 0.1), (255, 0, 0)):
            self.assertLessEqual(len(hints(mean, std, ink, stroke=0.5)), diag.MAX_HINTS)

    def test_a_camera_frame_costs_under_5_ms(self):
        frame = photo_like()
        diag.describe(frame)  # warm
        times = []
        for _ in range(20):
            started = time.perf_counter()
            diag.describe(frame)
            times.append((time.perf_counter() - started) * 1000)
        self.assertGreater(diag.describe(frame)["ink"], 0)  # strokes were there, so they were measured
        self.assertLess(sorted(times)[len(times) // 2], 5.0)  # the median of 20 calls

    def test_the_numbers_are_json(self):
        for frame in (blank(32), page(), photo_like()):
            stats = diag.describe(frame)
            self.assertEqual(json.loads(json.dumps(stats, allow_nan=False)), stats)
        for value in diag.frame_stats(page()).values():
            self.assertIn(type(value), (int, float))  # not numpy

    def test_bgr_and_gray_frames_give_the_same_numbers(self):
        bgr = page()
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        self.assertEqual(diag.frame_stats(bgr), diag.frame_stats(gray))
        self.assertEqual(diag.describe(bgr), diag.describe(gray))

    def test_an_empty_frame_is_refused(self):
        with self.assertRaises(ValueError):
            diag.frame_stats(None)
        with self.assertRaises(ValueError):
            diag.frame_stats(np.zeros((0, 0, 3), np.uint8))


class EngineDiagTests(unittest.TestCase):
    def test_the_state_carries_the_picture_check_after_the_first_frame(self):
        engine, shared = build([reading(A)] * 5)
        self.assertIsNone(shared.snapshot()["diag"])  # before the first sample
        self.assertEqual(engine.median_ms(), 0.0)  # before the second frame
        run_out(engine)
        check = shared.snapshot()["diag"]
        self.assertEqual((check["width"], check["height"]), (128, 72))
        self.assertIsInstance(check["advice"], list)
        self.assertEqual(json.loads(json.dumps(shared.snapshot(), allow_nan=False))["diag"], check)

    def test_the_check_runs_at_most_twice_a_second(self):
        engine, shared = build([reading(A)] * 22)
        with mock.patch.object(diag, "describe", wraps=diag.describe) as spy:
            for _ in range(20):  # twenty frames in well under half a second ...
                engine.step()
            self.assertEqual(spy.call_count, 1)  # ... one measurement ...
            first = shared.snapshot()["diag"]
            self.assertEqual(len(engine.records), 20)
            self.assertEqual(engine.step(), True)  # ... and the next frame keeps it
            self.assertEqual(spy.call_count, 1)
            self.assertIs(shared.snapshot()["diag"], first)
            engine.diag_at -= 2 * equations_live.DIAG_INTERVAL  # half a second has passed
            self.assertEqual(engine.step(), True)
        self.assertEqual(spy.call_count, 2)
        self.assertIsNot(shared.snapshot()["diag"], first)

    def test_median_ms_follows_the_readings(self):
        times = (500.0, 7.0, 500.0, 9.0, 11.0)
        engine, _ = build([reading(A, ms=9000.0)] + [reading(A, ms=ms) for ms in times])
        run_out(engine)
        self.assertEqual(engine.median_ms(), 11.0)  # sorted 7, 9, 11, 500, 500; the first read
        # (9000: it loads the model) is left out
        engine, _ = build([reading(A, ms=ms) for ms in (400.0, 100.0, 700.0)])
        run_out(engine)
        self.assertEqual(engine.median_ms(), 400.0)
        engine, _ = build([reading(A, ms=ms) for ms in (100.0, 1.0, 2.0, 3.0, 4.0, 500.0)])
        run_out(engine)
        self.assertEqual(engine.median_ms(), 3.0)  # only the last five readings count

    def test_a_slow_recogniser_needs_two_frames_for_a_capture(self):
        engine, _ = build([reading(A, ms=500.0)] * 6)
        self.assertEqual(engine.start_capture().min_frames, 3)  # nothing read yet: the usual three
        for ms, frames in ((500.0, 2), (5.0, 3), (350.0, 3)):  # 350 is not over 350
            engine, _ = build([reading(A, ms=ms)] * 6)
            run_out(engine)
            self.assertEqual((ms, engine.start_capture().min_frames), (ms, frames))

    def test_the_capture_button_still_freezes_a_result(self):
        engine, shared = build([reading(A)] * 3 + [reading(B)] * 6, capture_ms=1)
        for _ in range(3):
            engine.step()
        holding = engine.start_capture()
        run_out(engine)
        self.assertTrue(holding.done_event.is_set())
        frozen = shared.snapshot()["frozen"]
        self.assertEqual((holding.min_frames, frozen["ok"], frozen["answer"], frozen["frames"]), (3, True, B, 3))
        self.assertEqual(shared.snapshot()["diag"]["width"], 128)
        self.assertEqual(shared.snapshot()["answer"], B)

    def test_without_a_shared_state_nothing_is_checked(self):
        engine = equations_live.Engine(ListSource(page(128, 72), 5), ScriptedReader([reading(A)]))
        run_out(engine)
        self.assertEqual(len(engine.records), 5)
        self.assertIsNone(engine.diag)


class DiagEndpointTests(unittest.TestCase):
    def serve(self, engine, shared):
        """The program's server on a free port; stopped with the test."""
        httpd = equations_live.Server(("127.0.0.1", 0), equations_live.Handler)
        httpd.shared, httpd.engine = shared, engine
        thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        thread.start()

        def stop():
            httpd.shutdown()
            httpd.server_close()
            thread.join(5)

        self.addCleanup(stop)
        return "http://127.0.0.1:%d" % httpd.server_address[1]

    def get(self, url, path):
        with OPENER.open(url + path, timeout=10) as response:
            return json.load(response)

    def test_the_route_answers_the_latest_check_or_nothing(self):
        shared = equations_live.Shared("list source", "fake", 2)
        engine = equations_live.Engine(ListSource(page(128, 72), 3), ScriptedReader([reading(A)]), shared=shared)
        url = self.serve(engine, shared)
        self.assertEqual(self.get(url, "/api/diag"), {})  # before the first sample
        self.assertIsNone(self.get(url, "/api/state")["diag"])
        for _ in range(3):
            engine.step()
        check = self.get(url, "/api/diag")
        self.assertEqual((check["width"], check["height"], check["advice"]), (128, 72, []))
        self.assertEqual(self.get(url, "/api/state")["diag"], check)

    def test_the_capture_button_still_answers_over_http(self):
        shared = equations_live.Shared("list source", "fake", 2)
        # a recogniser of 400 ms a frame: a slow one, so the capture votes on two frames at least
        engine = equations_live.Engine(
            ListSource(page(128, 72), None, pause=0.002),
            ScriptedReader([reading(A, ms=400.0)]),
            shared=shared,
            steady=steady.Steady(window=2.55),
            capture_ms=40,
        )
        url = self.serve(engine, shared)
        worker = equations_live.start_engine(engine)

        def halt():
            engine.stopped.set()
            worker.join(5)

        self.addCleanup(halt)
        deadline = time.monotonic() + 10
        while shared.snapshot()["diag"] is None and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertEqual(self.get(url, "/api/diag"), shared.snapshot()["diag"])
        request = urllib.request.Request(url + "/api/capture", data=b"", method="POST")
        with OPENER.open(request, timeout=15) as response:
            self.assertEqual(response.status, 200)
            frozen = json.load(response)
        self.assertEqual((frozen["ok"], frozen["answer"], frozen["message"]), (True, A, ""))
        self.assertGreaterEqual(frozen["frames"], 2)
        self.assertEqual(self.get(url, "/api/state")["frozen"]["answer"], A)


if __name__ == "__main__":
    unittest.main()
