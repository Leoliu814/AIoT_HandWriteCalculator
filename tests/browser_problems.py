"""Use actual pixels for multi-question tests and simulate only the camera transport."""

from pathlib import Path
import base64
import json
import sys
import threading

from playwright.sync_api import sync_playwright, expect
from browser_smoke import launch, app
from papermind.free import assessed

ROOT = Path(__file__).resolve().parents[1]


def run():
    output = ROOT / "local" / "qa"
    output.mkdir(parents=True, exist_ok=True)
    server = None
    if "--running" in sys.argv:
        base = "http://127.0.0.1:8765/"
    else:
        server = app.ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_port}/"
    errors = []
    try:
        with sync_playwright() as p:
            browser = launch(p)
            page = browser.new_page(viewport={"width": 1440, "height": 900}, locale="zh-CN")
            page.set_default_timeout(6000)
            page.on("pageerror", lambda ex: errors.append(str(ex)))
            page.goto(base)

            def loc(selector):
                return page.locator(selector)

            def click(selector):
                loc(selector).click()

            def content(selector, t):
                expect(loc(selector)).to_have_text(t)

            def shot(name):
                page.screenshot(path=str(output / (name + ".png")), full_page=True)

            try:
                click('[data-tab="photo"]')
                click("#multiDemo")
                expect(loc("#problemList button")).to_have_count(4)
                expect(loc("#markers button")).to_have_count(4)
                content("#value", "437")
                shot("multi")
                for w, h in [(1170, 810), (870, 800), (390, 844), (360, 760)]:
                    page.set_viewport_size(dict(width=w, height=h))
                    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), w
                    if w == 390:
                        shot("multi-mobile")
                page.set_viewport_size(dict(width=1440, height=900))
                loc("#markers button").nth(3).click()
                content("#value", "16")
                expect(loc("#verdict")).to_contain_text("需要订正")
                click("#revise")
                expect(loc("#correction")).to_have_value("7+9=17")
                loc("#correction").fill("7+9=16")
                click("#reviewForm .primary")
                expect(loc("#verdict")).to_contain_text("正确")
                loc("#problemList button").nth(2).click()
                content("#value", "14")
                click("#calculate")
                expect(loc(".row")).to_have_count(1)
                expect(loc(".row b")).to_have_text("49−35")
                loc("#problemList button").nth(3).click()
                content("#tokens", "7+9=16")
                click("#check")
                expect(loc(".row")).to_have_count(2)
                expect(loc(".row").first).to_contain_text("正确")
                loc("#input").set_input_files(str(ROOT / "assets/plain-order.jpg"))
                content("#value", "200")
                expect(loc("#problems")).to_be_hidden()
                expect(loc("#markers")).to_be_hidden()
                # Simulate an uncertain CTC token in the transport response.
                # The result, warning, and all subsequent edits use the actual engine.
                raw = (ROOT / "assets/plain-multi.jpg").read_bytes()
                frame = app.process("/api/photo", dict(image=base64.b64encode(raw).decode()))
                assert len(frame["lines"]) == 4
                frame["lines"][0].update(assessed(frame["lines"][0]["text"], warnings=[4]))
                frame.update(frame["lines"][0])
                frame["device"] = "UnitV2"
                state = {"seq": 0, "freeze": 0}

                def route(request):
                    op = request.request.url.rsplit("/", 1)[-1]
                    if op == "open":
                        request.fulfill(json={"ready": True, "livePreview": True})
                    elif op == "preview":
                        state["seq"] += 1
                        n = state["seq"]
                        meta = {"seq": n, "inference": dict(frame, seq=n, age=90)}
                        request.fulfill(
                            body=raw,
                            content_type="image/jpeg",
                            headers={
                                "X-PaperMind": base64.b64encode(json.dumps(meta).encode()).decode()
                            },
                        )
                    elif op == "freeze":
                        state["freeze"] += 1
                        request.fulfill(json=dict(frame, seq=request.request.post_data_json["seq"]))
                    else:
                        request.fulfill(json={"ready": True})

                page.route("**/api/device/*", route)
                click('[data-tab="unit"]')
                click("#start")
                content("#value", "437")
                assert state["seq"] >= 2
                expect(loc("#outTitle")).to_contain_text("试算")
                content("#tokens .low", "9")
                click("#pause")
                content("#pause", "继续预览")
                content("#value", "437")
                assert state["freeze"] == 1
                shot("trial")
                click("#calculate")
                expect(loc("#editDialog")).not_to_be_visible()
                expect(loc(".row")).to_have_count(3)
                expect(loc(".row").first).to_contain_text("试算")
                loc("#problemList button").nth(1).click()
                content("#value", "9")
                expect(loc("#verdict")).to_contain_text("正确")
                click("#pause")
                content("#value", "437")
                loc("#markers button").nth(2).click()
                content("#value", "14")
                content("#pause", "继续预览")
                click("#stop")
                expect(loc("#problems")).to_be_hidden()
                content("#value", "—")
                # Draw two rows using the same paths and rasterizer as the
                # pen demo. The full image is submitted to the real pad API.
                click('[data-tab="pad"]')
                content("#value", "5")
                click("#clear")
                page.evaluate(
                    """() => {
                    const row=(text,offset)=>word(text,1200,160).map(stroke=>({
                        ...stroke,pts:stroke.pts.map(([x,y])=>[x,y+offset])
                    }));
                    penLines=[...row('12+7',15),...row('7+9',206)];
                    paint();deferRead();
                }"""
                )
                expect(loc("#problemList button")).to_have_count(2)
                content("#value", "19")
                loc("#problemList button").nth(1).click()
                content("#value", "16")
                click("#revise")
                loc("#correction").fill("7+8")
                click("#reviewForm .primary")
                content("#value", "15")
                click("#clear")
                click("#undo")
                expect(loc("#problemList button")).to_have_count(2)
                content("#value", "15")
                click('[data-tab="photo"]')
                click('[data-tab="pad"]')
                expect(loc("#problemList button")).to_have_count(2)
                content("#value", "15")
                loc("#problemList button").first.click()
                content("#value", "19")
                assert not errors, errors
                print(
                    "Photo, pad restore, markers, edit, history, responsive layout, trial and simulated live selection OK"
                )
            except Exception:
                shot("problems-error")
                print("page errors", errors)
                raise
            finally:
                browser.close()
    finally:
        if server:
            server.shutdown()
            app.board.close()


if __name__ == "__main__":
    run()
