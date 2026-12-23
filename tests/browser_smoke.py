"""Exercise real browser interaction, not just endpoint JSON.
python tests/browser_smoke.py [--device] [--running]
"""

import base64
import json
import os
import re
from pathlib import Path
import sys
import threading
import time
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import app


def launch(p):
    for filename in [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ]:
        if Path(filename).exists():
            return p.chromium.launch(headless=True, executable_path=filename)
    return p.chromium.launch(headless=True)


def replay(page, native=False):
    """Simulate the camera transport with real recognition on fixture pixels.
    Never inject precomputed equation strings, digits or answers into the page.
    """
    import cv2
    import numpy as np
    from unittest.mock import Mock
    from edge import read_cam

    frames = Mock()
    scenes = {}
    for name in ("order", "right", "mistake"):
        frame = np.fromfile(str(ROOT / "assets" / ("plain-" + name + ".jpg")), np.uint8)
        frames.get.return_value = cv2.imdecode(frame, cv2.IMREAD_COLOR)
        scenes[name] = read_cam(app.local_reader, frames, "auto")
        scenes[name]["device"] = "Simulation"
    frames.get.return_value = np.full((720, 1280, 3), 235, np.uint8)
    scenes["blank"] = read_cam(app.local_reader, frames, "auto")
    scene = "order"
    count = 0

    def simulate(route):
        nonlocal count
        if route.request.url.endswith("/open"):
            route.fulfill(json={"ready": True, "livePreview": native})
            return
        if native and route.request.url.endswith("/preview"):
            count += 1
            if scene == "disconnected":
                route.fulfill(status=503, json={"error": "模拟设备已断开"})
                return
            sample = dict(scenes[scene])
            jpg = base64.b64decode(sample.pop("image"))
            # Three preview ticks repeat a single result. They cannot confirm it.
            sample.update(age=60, seq=1 if count <= 3 else count)
            meta = json.dumps({"seq": count, "inference": sample}).encode()
            route.fulfill(
                body=jpg,
                content_type="image/jpeg",
                headers={"X-PaperMind": base64.b64encode(meta).decode()},
            )
            return
        if route.request.url.endswith("/frame"):
            count += 1
            if scene == "disconnected":
                route.fulfill(status=503, json={"error": "模拟设备已断开"})
                return
            route.fulfill(json=scenes[scene])
        else:
            route.fulfill(json={"ready": True})

    match = "**/api/device/*"
    page.route(match, simulate)
    try:
        page.locator("#start").click()
        expect(page.locator("#value")).to_have_text("200")
        assert count >= (4 if native else 2)
        scene = "blank"
        expect(page.locator("#value")).to_have_text("—")
        scene = "mistake"
        expect(page.locator("#verdict")).to_contain_text("需要订正")
        page.locator("#revise").click()
        page.locator("#correction").fill("12 × 8 = 96")
        page.locator("#reviewForm .primary").click()
        expect(page.locator("#verdict")).to_contain_text("正确")
        expect(page.locator("#pause")).to_have_text("继续预览")
        scene = "right"
        page.locator("#pause").click()
        expect(page.locator("#value")).to_have_text("9")
        expect(page.locator("#verdict")).to_contain_text("正确")
        page.locator("#autobox").click()
        expect(page.locator("#value")).to_have_text("—")
        page.locator("#check").click()
        expect(page.locator("#value")).to_have_text("9")
        page.locator("#autobox").click()
        scene = "disconnected"
        page.locator("#pause").click()
        expect(page.locator("#cameraHint")).to_contain_text("模拟设备已断开")
        expect(page.locator("#start")).to_be_enabled()
        expect(page.locator("#value")).to_have_text("—")
    finally:
        page.unroute(match, simulate)


def main():
    out = ROOT / "local" / "qa"
    out.mkdir(exist_ok=True, parents=True)
    server = None
    if "--running" in sys.argv:
        base = "http://127.0.0.1:8765/"
    else:
        server = app.ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = "http://127.0.0.1:%d/" % server.server_port

    def snap(name):
        page.screenshot(path=str(out / (name + ".png")), full_page=True)

    with sync_playwright() as p:
        browser = launch(p)
        page = browser.new_page(viewport={"width": 1440, "height": 900}, locale="zh-CN")
        errors = []
        page.on("pageerror", lambda ex: errors.append(str(ex)))
        page.set_default_timeout(5500)
        page.goto(base)

        def click(selector):
            page.locator(selector).click()

        def value(expected):
            expect(page.locator("#value")).to_have_text(expected)

        try:
            expect(page.locator("#stageTitle")).to_contain_text("普通白纸")
            assert page.locator("#quad,.grid,[href='/sheet.pdf']").count() == 0
            page.wait_for_timeout(400)
            snap("desktop")
            click('[data-tab="pad"]')
            value("5")
            if "--device" in sys.argv:
                page.locator("#boardSwitch").click()
                expect(page.locator("#latency")).to_contain_text("板端 ·", timeout=20000)
                value("5")
                snap("boardpad")
            for w, h in [(1280, 720), (950, 800), (390, 844), (360, 760)]:
                page.set_viewport_size(dict(width=w, height=h))
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), w
                snap("width" + str(w))
            page.set_viewport_size(dict(width=1440, height=900))
            box = page.locator("#inkpad").bounding_box()
            m = page.mouse
            m.move(box["x"] + box["width"] * 0.543, box["y"] + box["height"] * 0.335)
            m.down()
            m.move(box["x"] + box["width"] * 0.541, box["y"] + box["height"] * 0.662, steps=12)
            m.up()
            value("19")
            click("#calculate")
            if "--device" in sys.argv:
                expect(page.locator("#latency")).to_contain_text("板端 ·", timeout=20000)
                page.locator("#boardSwitch").click()
                expect(page.locator("#latency")).to_contain_text("本机", timeout=8000)
            expect(page.locator(".row")).to_have_count(1)
            snap("changed")
            click("#undo")
            value("5")
            click("#exampleMenu")
            click('[data-eg="order"]')
            value("200")
            click("#exampleMenu")
            click('[data-eg="mistake"]')
            value("96")
            click("#check")
            expect(page.locator("#verdict")).to_contain_text("需要订正")
            expect(page.locator(".row")).to_have_count(2)
            snap("mistake")
            click("#revise")
            page.locator("#correction").fill("12×8=96")
            click("#reviewForm .primary")
            expect(page.locator("#verdict")).to_contain_text("正确")
            click("#check")
            expect(page.locator(".row")).to_have_count(3)
            click("#filter")
            expect(page.locator(".row")).to_have_count(1)
            click("#filter")
            click("#clear")
            value("—")
            click('[data-tab="photo"]')
            click("#imageDemo")
            value("200")
            expect(page.locator("#toast")).to_be_hidden()
            snap("photo")
            # Send real generated pixels through photo upload, OCR and the UI.
            import cv2
            from tools.plain_samples import tilted_line

            for angle in (12, -16, 33):
                jpg = cv2.imencode(".jpg", tilted_line("97+79", angle, narrow=True))[1]
                with page.expect_response("**/api/photo"):
                    page.locator("#input").set_input_files(
                        {"name": "roll.jpg", "mimeType": "image/jpeg", "buffer": jpg.tobytes()}
                    )
                value("176")
                expect(page.locator("#press")).to_contain_text("已校正约")
                expect(page.locator("#press")).to_contain_text("°")
                expect(page.locator("#press")).to_have_attribute("title", re.compile("字高约"))
                if angle == -16:
                    snap("tilted")
                    page.set_viewport_size(dict(width=360, height=760))
                    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                    page.set_viewport_size(dict(width=1440, height=900))
            page.locator("#input").set_input_files(str(ROOT / "assets/plain-right.jpg"))
            value("9")
            click("#check")
            expect(page.locator("#verdict")).to_contain_text("正确")
            expect(page.locator(".row")).to_have_count(4)
            for _ in range(4):
                click("#rotate")
                page.wait_for_timeout(245)
            value("9")
            page.locator("#input").set_input_files(str(ROOT / "web/logo.svg"))
            expect(page.locator("#value")).to_have_text("—")
            click('[data-tab="unit"]')
            snap("unit")
            if "--device" in sys.argv:
                click("#selftest")
                expect(page.locator("#dialogTitle")).to_have_text("板端自检通过", timeout=30000)
                snap("selftest")
                click("#details .close")
                click("#start")
                expect(page.locator("#frame")).to_be_visible(timeout=30000)
                expect(page.locator("#frame")).to_have_js_property(
                    "naturalWidth", 1280, timeout=8000
                )
                expect(page.locator("#speed")).to_be_visible(timeout=6000)
                expect(page.locator("#speed")).to_contain_text("帧/秒", timeout=6000)
                click("#rotate")
                expect(page.locator("#frame")).to_have_js_property(
                    "naturalWidth", 720, timeout=10000
                )
                click("#project")
                from papermind.free import FreeReader
                import numpy as np, cv2

                reader = FreeReader()
                for i, ans in enumerate(["5", "19", "200", "96"]):
                    if i:
                        click("#nextTrial")
                    page.wait_for_timeout(160)
                    png = page.locator("#pagePreview").screenshot()
                    view = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), 0)
                    data = reader.detect(view)
                    assert data.get("outcome") and data["outcome"]["result"] == ans, data
                click("#screen .close")
                with page.expect_response("**/api/device/freeze", timeout=5000) as pending:
                    click("#pause")
                received = pending.value
                assert received.ok
                frozen = int(page.locator("#frame").get_attribute("data-seq"))
                assert received.json()["seq"] == frozen
                expect(page.locator("#speed")).to_be_hidden()
                expect(page.locator("#pause")).to_have_text("继续预览")
                if "--pause" in sys.argv:
                    page.wait_for_timeout(17000)
                click("#pause")
                expect(page.locator("#speed")).to_be_visible(timeout=6000)
                expect(page.locator("#speed")).to_contain_text("帧/秒", timeout=6000)
                resumed = int(page.locator("#frame").get_attribute("data-seq"))
                print("Frame sequence frozen, resumed:", frozen, resumed)
                assert resumed > frozen
                expect(page.locator("#pause")).to_be_visible()
                click("#stop")
                expect(page.locator("#start")).to_be_enabled(timeout=6000)
            click('[data-tab="pad"]')
            page.reload()
            expect(page.locator("#start")).to_be_visible()
            expect(page.locator(".row")).to_have_count(4)
            page.once("dialog", lambda d: d.accept())
            click("#emptyHistory")
            expect(page.locator(".row")).to_have_count(0)
            replay(page)
            replay(page, native=True)
            print("Offline camera simulation passed.")
            print("Browser OK. Device test:", "--device" in sys.argv, "Page errors:", errors)
            assert not errors
        except Exception:
            if page.locator("#screen").is_visible():
                page.keyboard.press("Escape")
            if page.locator("#frame").is_visible() and page.locator("#stop").is_visible():
                click("#stop")
            if not page.locator("#frame").is_visible():
                snap("error")
            print("JS errors", errors)
            raise
        finally:
            browser.close()
            if server:
                server.shutdown()
                app.board.close()


if __name__ == "__main__":
    main()
