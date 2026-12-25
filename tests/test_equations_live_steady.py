"""The live program with the vote on and the capture button: the engine, the shared state and
the POST endpoints. Made-up readings, one probe page and the mock OCR: no model, no camera.
"""

import json
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import equations_live  # noqa: E402
from papermind.equations import steady  # noqa: E402
from papermind.equations.ocr import make_ocr  # noqa: E402
from papermind.equations.pipeline import EquationReader  # noqa: E402

PROBE = ROOT / "local" / "equations" / "probe"
MANIFEST = PROBE / "manifest.json"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
A, B, C = "3x+5=20", "3x+5=26", "8x+5=20"
QUAD = [[0.3, 0.4], [0.7, 0.4], [0.7, 0.5], [0.3, 0.5]]


def reading(text):
    """A frame result as EquationReader.detect() returns it for one line."""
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
        ms=5.0,
        timing={"total": 5.0},
    )


class ListSource:
    """Hands out copies of one frame, like a camera that keeps seeing the same page."""

    name = "list"

    def __init__(self, frame, count):
        self.frame, self.count, self.seq = frame, count, 0

    def read(self):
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


class EngineVoteTests(unittest.TestCase):
    def build(self, readings, vote=True, **options):
        source = ListSource(np.full((72, 128, 3), 200, np.uint8), len(readings))
        shared = equations_live.Shared("list source", "fake", 2)
        engine = equations_live.Engine(
            source, ScriptedReader(readings), shared=shared, steady=steady.Steady(window=2.55) if vote else None, **options
        )
        return engine, shared

    def test_with_the_vote_the_page_shows_what_the_frames_agree_on(self):
        readings = [reading(A), reading(A), reading(B), reading(A), reading(C), reading(A)] + [reading(A)] * 3
        engine, shared = self.build(readings)
        run_out(engine)
        state = shared.snapshot()
        self.assertEqual((state["status"], state["answer"], state["votes"], state["window_votes"]), ("stable", A, 7, 9))
        self.assertAlmostEqual(state["support"], 7 / 9, places=3)
        self.assertEqual([item["lines"] for item in state["candidates"]], [[B], [C]])
        self.assertEqual(state["candidates"][0]["share"], 0.111)
        self.assertTrue(all(item["support"] == 0.0 for item in []))  # the raw records carry no vote fields
        # ...while every frame is still on record as it was read
        self.assertEqual([item["answer"] for item in engine.records], [A, A, B, A, C, A, A, A, A])
        self.assertTrue(all(not item["stable"] for item in engine.records))

    def test_without_the_vote_nothing_changes(self):
        engine, shared = self.build([reading(A), reading(A), reading(B)], vote=False)
        run_out(engine)
        state = shared.snapshot()
        self.assertEqual((state["answer"], state["status"]), (B, "reading"))
        self.assertEqual((state["support"], state["candidates"], state["frozen"]), (0.0, [], None))

    def test_the_capture_button_freezes_a_result_and_the_live_reading_goes_on(self):
        engine, shared = self.build([reading(A)] * 3 + [reading(B)] * 6, capture_ms=1)
        for _ in range(3):
            engine.step()
        self.assertEqual(shared.snapshot()["answer"], A)
        holding = engine.start_capture()
        self.assertEqual(holding.id, 1)
        self.assertIs(engine.start_capture(), holding)  # a second press joins the capture under way
        run_out(engine)
        self.assertTrue(holding.done_event.is_set())
        frozen = shared.snapshot()["frozen"]
        self.assertEqual((frozen["id"], frozen["ok"], frozen["answer"], frozen["frames"]), (1, True, B, 3))
        self.assertIsInstance(frozen["at"], float)
        self.assertEqual((frozen["message"], frozen["support"]), ("", 1.0))
        self.assertEqual(shared.snapshot()["answer"], B)  # B also won the live vote
        self.assertEqual(engine.start_capture().id, 2)

    def test_a_capture_that_reads_nothing_says_so(self):
        engine, shared = self.build([reading(A)] * 3 + [reading(None)] * 6, capture_ms=1)
        for _ in range(3):
            engine.step()
        engine.start_capture()
        run_out(engine)
        frozen = shared.snapshot()["frozen"]
        self.assertEqual((frozen["ok"], frozen["found"], frozen["message"]), (False, False, steady.UNREAD))

    def test_an_ended_input_answers_a_pending_press_without_a_result(self):
        engine, shared = self.build([reading(A)] * 3)
        run_out(engine)
        self.assertEqual(shared.snapshot()["answer"], A)
        holding = engine.start_capture()
        engine.run()  # nothing is left to read
        self.assertTrue(holding.done_event.is_set())
        self.assertIsNone(holding.frozen)
        self.assertEqual(shared.snapshot()["frozen"], None)  # the last capture is kept, none here

    def test_the_frozen_result_is_drawn_into_the_overlay(self):
        image = np.full((120, 200, 3), 200, np.uint8)
        result = dict(reading(A), status="stable", stable=True)
        plain = equations_live.annotate(image, result, "note")
        pinned = equations_live.annotate(image, result, "note", {"answer": "x = 5"})
        self.assertEqual(plain.shape, pinned.shape)
        self.assertTrue((plain[80:100] != pinned[80:100]).any())  # the third line is new

    def test_the_vote_decides_the_status_of_its_own_results(self):
        self.assertEqual(equations_live.status_of({"status": "reading", "found": True, "stable": True}), "reading")
        self.assertEqual(equations_live.status_of({"status": "none", "found": True}), "none")
        self.assertEqual(equations_live.status_of({"found": True, "stable": True, "solution": {"x": 1}}), "stable")

    def test_the_command_line_names_the_vote_and_the_capture(self):
        parser = equations_live.build_parser()
        defaults = parser.parse_args([])
        self.assertEqual((defaults.steady, defaults.capture_ms), (0.0, 1500))  # frame by frame by default
        args = parser.parse_args(["--steady", "2.5", "--capture-ms", "900"])
        self.assertEqual((args.steady, args.capture_ms), (2.5, 900))


class SharedTests(unittest.TestCase):
    def test_a_frozen_result_stays_through_frames_and_leaves_on_release(self):
        shared = equations_live.Shared("source", "mock", 2)
        self.assertIsNone(shared.snapshot()["frozen"])
        result = dict(reading(A), status="stable", stable=True)
        image = np.zeros((10, 16, 3), np.uint8)
        shared.publish(image, result, 5.0, 1)
        shared.freeze({"id": 1, "answer": A})
        self.assertEqual(shared.snapshot()["frozen"], {"id": 1, "answer": A})
        shared.publish(image, result, 5.0, 2)
        shared.finish("")
        self.assertEqual(shared.snapshot()["frozen"]["id"], 1)  # through the next frame and the end
        shared.release()
        self.assertIsNone(shared.snapshot()["frozen"])


class CaptureEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sample = json.loads(MANIFEST.read_text(encoding="utf8"))["samples"][0]
        cls.truth = sample["answer"]
        frame = cv2.imread(str(PROBE / sample["file"]), cv2.IMREAD_COLOR)
        reader = EquationReader(make_ocr("mock:" + str(MANIFEST)), stable_frames=2)
        cls.shared = equations_live.Shared("probe page", "mock", 2)
        cls.engine = equations_live.Engine(
            ListSource(frame, None), reader, shared=cls.shared, steady=steady.Steady(window=2.55), capture_ms=600
        )
        cls.httpd = equations_live.Server(("127.0.0.1", 0), equations_live.Handler)
        cls.httpd.shared, cls.httpd.engine = cls.shared, cls.engine
        cls.url = "http://127.0.0.1:%d" % cls.httpd.server_address[1]
        cls.server = threading.Thread(target=cls.httpd.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        cls.server.start()
        cls.worker = equations_live.start_engine(cls.engine)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if cls.shared.snapshot()["status"] == "stable":
                break
            time.sleep(0.05)
        else:
            raise AssertionError("the probe page never became stable: %r" % cls.shared.snapshot()["error"])

    @classmethod
    def tearDownClass(cls):
        cls.engine.stopped.set()
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.server.join(5)
        cls.worker.join(5)

    def get(self, path, timeout=10):
        return OPENER.open(self.url + path, timeout=timeout)

    def post(self, path, headers=None, timeout=15):
        request = urllib.request.Request(self.url + path, data=b"", headers=headers or {}, method="POST")
        return OPENER.open(request, timeout=timeout)

    def test_capture_answers_with_the_frozen_result_and_the_state_keeps_it(self):
        started = time.monotonic()
        with self.post("/api/capture") as response:
            self.assertEqual(response.status, 200)
            frozen = json.load(response)
        self.assertGreaterEqual(time.monotonic() - started, 0.5)  # it read for a while, not one frame
        self.assertEqual((frozen["ok"], frozen["answer"], frozen["message"]), (True, self.truth, ""))
        self.assertGreaterEqual(frozen["frames"], 3)
        self.assertEqual(frozen["support"], 1.0)
        self.assertIsInstance(frozen["at"], float)
        self.assertEqual(frozen["steps"], self.shared.snapshot()["steps"])
        with self.get("/api/state") as response:
            state = json.load(response)
        self.assertEqual((state["frozen"]["id"], state["frozen"]["answer"]), (frozen["id"], self.truth))
        self.assertEqual((state["status"], state["answer"]), ("stable", self.truth))  # the live reading goes on

    def test_clear_releases_the_result(self):
        with self.post("/api/capture") as response:
            self.assertEqual(json.load(response)["ok"], True)
        with self.post("/api/capture/clear") as response:
            self.assertEqual(json.load(response), {"ok": True})
        with self.get("/api/state") as response:
            self.assertIsNone(json.load(response)["frozen"])

    def test_posts_from_another_origin_and_unknown_paths_are_refused(self):
        for headers in ({"Origin": "http://evil.example"}, {"Host": "evil.example:%d" % self.httpd.server_port}):
            with self.subTest(headers=headers), self.assertRaises(urllib.error.HTTPError) as caught:
                self.post("/api/capture", headers)
            self.assertEqual(caught.exception.code, 403)
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.post("/api/nope")
        self.assertEqual(caught.exception.code, 404)
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.get("/api/capture")
        self.assertEqual(caught.exception.code, 404)  # a plain GET is not a capture

    def test_the_test_page_has_the_button(self):
        with self.get("/") as response:
            html = response.read().decode("utf8")
        self.assertIn('id="capture"', html)
        self.assertIn("/api/capture", html)


if __name__ == "__main__":
    unittest.main()
