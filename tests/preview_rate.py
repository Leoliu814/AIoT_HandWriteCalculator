"""Probe the running UI without writing or reporting any live image or OCR text."""

import argparse, json, sys, time, statistics
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT)]
from browser_smoke import launch
from datetime import datetime


def summary(values):
    vals = sorted(values)
    return (
        dict(
            p50=round(statistics.median(vals), 1),
            p95=round(vals[int(0.95 * (len(vals) - 1))], 1),
            maximum=round(vals[-1], 1),
        )
        if vals
        else {}
    )


def run(label, port=8765, seconds=12):
    with sync_playwright() as p:
        browser = launch(p)
        page = browser.new_page(viewport={"width": 1360, "height": 900})
        page.goto("http://127.0.0.1:%d/" % port)
        status = page.evaluate("async()=>await (await fetch('/api/status')).json()")
        if status.get("camera"):
            browser.close()
            raise RuntimeError("请先停止正在使用的相机预览")
        page.evaluate(
            """()=>{
          const frame=document.getElementById("frame");
          window.pmProbe={ticks:[],ids:[],stats:[],requests:[],errors:0};
          frame.addEventListener("load",()=>{pmProbe.ticks.push(performance.now());pmProbe.ids.push(frame.dataset.seq||'')});
          frame.addEventListener("error",()=>pmProbe.errors++);
          const old=window.fetch;
          window.fetch=async(...args)=>{
            const t=performance.now(),r=await old(...args);
            const path=String(args[0]);
            if(path.includes('/device/')){
              const h=r.headers.get('X-PaperMind');
              if(h){const d=JSON.parse(new TextDecoder().decode(Uint8Array.from(atob(h),c=>c.charCodeAt(0))));pmProbe.stats.push([d.inference?.seq||null,d.inference?.ms,d.age,d.inference?.age,d.seq]);}
              if(path.endsWith('frame')&&!h)r.clone().json().then(d=>pmProbe.stats.push([0,d.ms,null,null,null])).catch(()=>{});
              pmProbe.requests.push([path,performance.now()-t,+r.headers.get('content-length')]);
            }
            return r;
          };
          window.pmProbe.started=performance.now();
        }"""
        )
        try:
            page.locator("#start").click()
            stop = time.monotonic() + 24
            while time.monotonic() < stop and page.evaluate("()=>window.pmProbe.ticks.length") < 4:
                page.wait_for_timeout(150)
            if page.evaluate("()=>window.pmProbe.ticks.length") < 4:
                raise RuntimeError(page.locator("#cameraHint").inner_text())
            page.wait_for_timeout(seconds * 1000)
            raw = page.evaluate("pmProbe")
            ticks = raw["ticks"]
            gaps = [b - a for a, b in zip(ticks[3:], ticks[4:])]
            req = [r for r in raw["requests"] if r[0].split("/")[-1] in ("frame", "preview")][3:]
            stats = raw["stats"][3:]
            data = dict(
                label=label,
                start=datetime.now().astimezone().isoformat(timespec="seconds"),
                shown=len(ticks),
                warm_intervals=len(gaps),
                warm_seconds=round(sum(gaps) / 1000, 2),
                fps=round(1000 * len(gaps) / sum(gaps), 2),
                interval_ms=summary(gaps),
                frame_response_ms=summary([r[1] for r in req]),
                first_load_ms=round(ticks[0] - raw["started"]),
                open_ms=round(next(r[1] for r in raw["requests"] if "open" in r[0])),
                inference_ms=summary([s[1] for s in stats if s[1]]),
                frame_bytes=summary([r[2] for r in req]),
                image_errors=raw["errors"],
                inference_count=(
                    len(set(d[0] for d in stats if d[0]))
                    if any(d[0] for d in stats)
                    else len(stats)
                ),
                age_at_board_ms=summary([s[2] for s in stats if s[2] != None]),
                result_age_ms=summary([s[3] for s in stats if s[3] != None]),
                unique_capture_ids=len(set(s[4] for s in stats if s[4] != None)),
            )
            print(data, flush=True)
            dest = ROOT / "local" / "preview-rate.json"
            dest.parent.mkdir(exist_ok=True)
            dest.write_text(json.dumps(data, indent=2), encoding="utf8")
            print("Report:", dest)
        finally:
            if page.locator("#stop").is_visible():
                page.locator("#stop").click()
                page.wait_for_timeout(950)
            browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Measure preview shown in Chrome on an idle, paired UnitV2."
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--seconds", type=int, default=12)
    options = parser.parse_args()
    if not 2 <= options.seconds <= 600:
        parser.error("use 2 to 600 seconds")
    run("local", options.port, options.seconds)
