"""Generate the showcase page (the slide show served at /report) from the real local data and check
it against its sources.

    .venv/bin/python tests/equations_showcase_smoke.py

Runs tools/eq_showcase.py into a temporary directory, then checks that
  the page was written and is under the size limit, with its thirteen slides in order, each with a
  title and (except the first and the last) a line saying where its numbers come from,
  it references nothing external, apart from two links to the live server and one request for its
  state, which the page only uses when that server serves it,
  every number printed in the page is the one registered for its key, and the registered numbers
  equal what the result files say (the user's page, the frames of the camera simulation, locating,
  the test set by kind and by template, the decoding stages, the two models, the board self-test,
  the camera's frame rate, ÷ in fonts, the number of tests given on the command line),
  the pages to replay start with the user's four problems, read by the formula model, and go on
  with one solved page per kind of problem from the test set; every page has its line boxes on the
  page, a crop and a reading per line, and an answer the solver gives again from those readings,
  the pages to draw are 120 distinct pages of the test set, the choice of a fixed seed,
  the four examples of the opening page are solved as shown,
  and a run against an empty data root still writes a page whose slides say 未运行.
Exit code 0 when all is fine, 2 when the local data is absent (nothing to check), 1 otherwise.
"""

import base64
import json
import random
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

RESULTS = ROOT / "local" / "equations" / "results"
QA = ROOT / "local" / "qa"
REAL = QA / "user_page"
SHOW = QA / "showcase"
LIMIT = 15 * 1024 * 1024
SLIDES = ("home", "demo", "real", "steady", "locate", "bench", "models", "pick", "scope", "flow", "divide", "limits", "end")
KINDS = ("equation", "function", "arithmetic")
DECODE = ("raw top-1", "text repair", "constrained CTC", "+ page consistency")
PICK_COUNT, PICK_SEED = 120, 20261224
LIVE_LINKS = {"/demo", "/report/data"}
EXAMPLES = (  # the opening page: the lines of each example, as written on the page
    (["3x+5=20"], "3x+5=20"),
    (["x^2+3x-5=7"], "x²+3x−5=7"),
    (["f(x)=2x+1", "f(3)="], "f(x)=2x+1，f(3)="),
    (["59+99=158"], "59+99=158"),
)
# what each slide must say about its data, so that nothing shown is taken for a live camera result
HONEST = {
    "demo": ("不是实时画面", "用户手写的测试页"),
    "real": ("只用来测试", "不是准确率"),
    "steady": ("不是相机拍到的帧",),
    "locate": ("相机模拟画面",),
    "bench": ("MNIST", "上一版文字识别模型",),
    "models": ("不代表真实手写上的表现",),
    "pick": ("合成测试集",),
    "scope": ("保留集 bench2",),
    "flow": ("UnitV2 只提供画面",),
    "divide": ("字体渲染的字，不是真实手写", "还没有在相机上测过"),
    "limits": ("真机镜头前还没有识别成绩",),
}


def load(path):
    with open(path, encoding="utf8") as handle:
        return json.load(handle)


# ---- formatting, on purpose written again here instead of imported from the generator
def num(value):
    return "{:,}".format(int(value))


def frac(solved, pages):
    return "%s / %s" % (num(solved), num(pages))


def pct(value):
    return "%.1f%%" % value


def frac_pct(solved, pages):
    return "%s · %s" % (frac(solved, pages), pct(100.0 * solved / pages))


def generate(out, *extra):
    command = [sys.executable, str(ROOT / "tools" / "eq_showcase.py"), "--out", str(out)] + list(extra)
    return subprocess.run(command, capture_output=True, text=True, cwd=str(ROOT), timeout=900)


def block(html, name):
    match = re.search(r'<script type="application/json" id="%s">(.*?)</script>' % re.escape(name), html, re.S)
    return json.loads(match.group(1)) if match else None


def shown_numbers(html):
    """{key: text} of every number printed as <span class="nv" data-k=key>text</span>."""
    return {m.group(1): m.group(2) for m in re.finditer(r'<span class="nv" data-k="([^"]+)">(.*?)</span>', html)}


def sections(html):
    """{id: the slide's html}, in the order of the page."""
    pieces = re.split(r'(?=<section class="slide)', html)[1:]
    found = {}
    for piece in pieces:
        found[re.match(r'<section class="slide[^"]*" id="([^"]+)"', piece).group(1)] = piece
    return found


def plain(html):
    return re.sub(r"<[^>]+>", "", html)


def written(text):
    supers = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
    return re.sub(r"\^(-?\d+)", lambda m: m.group(1).translate(supers), str(text or "")).replace("*", "×").replace("-", "−")


def solve(lines):
    """(answer, what the page shows, steps) of the lines as read, by the solver of the repository."""
    from papermind.equations import pipeline, solver

    page = solver.solve_page(list(lines))
    kind = page.get("kind", "unknown")
    return (
        pipeline.canonical_answer(page.get("solution"), kind),
        pipeline.answer_text(page.get("solution"), kind, page.get("steps", [])),
        [str(step) for step in page.get("steps") or []],
    )


# ---- the checks; each returns the problems it found
def check_page(html, size, tests):
    problems = []
    if size > LIMIT:
        problems.append("the page is %.1f MB, the limit is %.0f MB" % (size / 1e6, LIMIT / 1e6))
    found = sections(html)
    order = re.findall(r'<section class="slide[^"]*" id="([^"]+)"', html)
    if tuple(order) != SLIDES:
        problems.append("the slides are %s, not %s" % (order, SLIDES))
    for sid, piece in found.items():
        if "<h2>" not in piece and "<h1>" not in piece:
            problems.append("slide %s has no title" % sid)
        if sid not in ("home", "end"):
            source = re.search(r'<p class="source">(.*?)</p>', piece, re.S)
            if not source or len(plain(source.group(1)).strip()) < 20:
                problems.append("slide %s does not say where its numbers come from" % sid)
        if not re.search(r'data-title="[^"]+"', piece):
            problems.append("slide %s has no name for the page rail" % sid)
    for sid, needles in HONEST.items():
        text = plain(found.get(sid, ""))
        for needle in needles:
            if needle not in text:
                problems.append("slide %s does not say %r" % (sid, needle))
    numbers = block(html, "showcase-numbers")
    if not isinstance(numbers, dict) or not numbers:
        problems.append("the showcase-numbers block is missing or empty")
        return problems, None
    if numbers.get("sc_tests") != num(tests):
        problems.append("sc_tests: page says %r, the command line said %d" % (numbers.get("sc_tests"), tests))
    for key in ("sc_files",):
        if not (isinstance(numbers.get(key), str) and numbers[key].isdigit() and 0 < int(numbers[key])):
            problems.append("%s is %r, not a count of files" % (key, numbers.get(key)))
    return problems, numbers


def check_external(html):
    """As strict as the report page's check (tests/equations_report_smoke.py), with one exception
    each way: two links to the live server, and one request for its state; both are only used
    when that server serves the page, and the links are hidden until then."""
    problems = []
    low = html.lower()
    if "http:" in low or "https:" in low:
        problems.append("the page contains a URL scheme (http: or https:)")
    for tag in ("<link", "<iframe", "<object", "<embed", "<audio", "<video", "<source", "<track", "<base", "<portal"):
        if tag in low:
            problems.append("the page has a %s element" % tag)
    if re.search(r"<script[^>]*\ssrc\s*=", low):
        problems.append("the page loads an external script")
    if re.search(r"<img[^>]*\ssrc\s*=\s*[\"'](?!data:image/)", low):
        problems.append("the page has an image that is not a data: URI")
    for value in re.findall(r"\shref\s*=\s*[\"']([^\"']*)", low):
        if not value.startswith("#") and value not in LIVE_LINKS:
            problems.append("link to something other than a page anchor or the live server: %r" % value[:60])
    calls = re.findall(r"fetch\(\s*[\"']([^\"']*)", html)
    if calls != ["/api/state"]:
        problems.append("the page requests %r, not only /api/state" % calls)
    for piece in ('<a class="button primary live" id="go-demo" href="/demo" hidden>', '<a class="button live" id="go-data" href="/report/data" hidden>'):
        if piece not in html:
            problems.append("the link to the live server is not hidden until the server serves the page: %s" % piece[:40])
    without = re.sub(r"fetch\(\s*[\"']/api/state[\"']", "live_state(", low)  # the one call the page may make
    for token in ("srcset=", "@import", "@font-face", "fetch(", "xmlhttprequest", "websocket(", "sendbeacon", "eventsource(", "import(", "serviceworker", "importscripts"):
        if token in without:
            problems.append("the page contains %r" % token)
    if re.search(r"url\(\s*[\"']?(?!#|data:)", low):
        problems.append("a CSS url() that is not a fragment or a data: URI")
    if re.search(r"[\"'(]//[a-z0-9-]+\.[a-z]", html):
        problems.append("a protocol-relative URL")
    csp = re.search(r'<meta http-equiv="Content-Security-Policy" content="([^"]*)"', html)
    if not csp or "default-src 'none'" not in csp.group(1) or "connect-src 'self'" not in csp.group(1):
        problems.append("the Content-Security-Policy that forbids network access is missing or weaker than expected")
    return problems


def check_numbers(html, numbers):
    """Every number shown is the registered one, and every registered one is on the page."""
    problems = []
    shown = shown_numbers(html)
    for key, text in shown.items():
        if numbers.get(key) != text:
            problems.append("%s: the page shows %r, the registry says %r" % (key, text, numbers.get(key)))
    for key, text in numbers.items():
        if key not in shown and html.count(">%s<" % text) < 1:
            problems.append("%s (%r) is registered but not on the page" % (key, text))
    return problems, len(shown)


def check_values(numbers):
    """The registered numbers against the result files."""
    problems, checked = [], [0]

    def expect(key, value):
        checked[0] += 1
        if key not in numbers:
            problems.append("%s is not in the page" % key)
        elif numbers[key] != value:
            problems.append("%s: page says %r, the files say %r" % (key, numbers[key], value))

    def when(key, value):  # printed only when the files hold that measurement
        if key in numbers:
            expect(key, value)

    real_path = REAL / "real_results.json"
    if real_path.is_file():
        real = load(real_path)
        lines, cases, stability = real["photo"]["lines"], real["cases"], real["stability"]
        expect("sc_real_lines", num(len(lines)))
        expect("sc_real_old", num(sum(1 for line in lines if line.get("old_exact"))))
        expect("sc_real_new", num(sum(1 for line in lines if line.get("new_exact"))))
        expect("sc_real_solved", num(sum(1 for case in cases if case.get("solved"))))
        expect("sc_real_cases", num(len(cases)))
        for quality in ("good", "poor"):
            for name, key in (("raw", "raw"), ("flatten", "flat"), ("frames", "frames")):
                expect("sc_loc_%s_%s" % (quality, key), num(real["locate"][quality][name]))
        times = [case["ms"] for case in cases if case.get("ms")]
        expect("sc_ms_min", "%.0f" % min(times))
        expect("sc_ms_max", "%.0f" % max(times))
        when("sc_cold", "%.1f" % (real["cold_ms"] / 1000.0))
        frames = next((row.get("frames") for row in stability if row.get("frames")), None)
        if frames:
            expect("sc_stab_frames", num(frames))
            expect("sc_stab_pages", num(len(stability)))
            still = [row for row in stability if row.get("frame_right") == row.get("frames", row.get("frame_right"))]
            expect("sc_stab_still", num(len(still)))
            changes = sum(int(row.get("answer_changes") or 0) + int(row.get("frame_changes") or 0) for row in stability)
            expect("sc_stab_changes", num(changes))
            for row in stability:
                when("sc_film_%s_right" % row["id"], num(row["frame_right"]))
    cases_path = SHOW / "cases.json"
    if cases_path.is_file():
        locating = [case["timing"]["locate"] for case in load(cases_path)["cases"] if (case.get("timing") or {}).get("locate")]
        if locating:
            expect("sc_loc_ms", "%.0f" % statistics.median(locating))
    if (SHOW / "locate.json").is_file():
        locate = load(SHOW / "locate.json")
        expect("sc_loc_pieces", num(len(locate["raw"])))
        expect("sc_loc_lines", num(len(locate["flat"])))
    if (SHOW / "frames.json").is_file():
        times = [frame.get("ms") or 0 for row in load(SHOW / "frames.json")["frames"] for frame in row.get("frames") or []]
        if times:
            expect("sc_stab_ms", "%.0f" % statistics.median(times))
    bench_path = RESULTS / "live_bench2_pad.json"
    if bench_path.is_file():
        acc = load(bench_path)["accuracy"]
        expect("sc_bench_solved", num(acc["solved"]))
        expect("sc_bench_pages", num(acc["pages"]))
        expect("sc_bench_pct", pct(100.0 * acc["accuracy"]))
        expect("sc_bench_line_exact", num(acc["line_exact"]))
        expect("sc_bench_lines", num(acc["lines"]))
        expect("sc_bench_line_pct", pct(100.0 * acc["line_exact"] / acc["lines"]))
        total = load(bench_path)["latency_ms"]["total"]
        expect("sc_bench_ms", "%.0f" % total["median"])
        expect("sc_bench_p95", "%.0f" % total["p95"])
        for kind in KINDS:
            expect("sc_kind_%s" % kind, frac_pct(acc["by_kind"][kind]["solved"], acc["by_kind"][kind]["pages"]))
        by = acc["by_template"]
        expect("sc_tpl_count", num(len(by)))
        expect("sc_tpl_min", num(min(item["pages"] for item in by.values())))
        expect("sc_tpl_max", num(max(item["pages"] for item in by.values())))
        order = sorted(by, key=lambda name: (by[name]["accuracy"] or 0, name))
        for index, name in enumerate(order):
            expect("sc_tpl_%02d" % index, frac(by[name]["solved"], by[name]["pages"]))
    if (RESULTS / "decoding_summary.json").is_file():
        stages = load(RESULTS / "decoding_summary.json")["stages"]
        for index, suffix in enumerate(DECODE):
            stage = next(value for name, value in stages.items() if name.startswith("PaddleOCR en · ") and name.endswith(suffix))
            expect("sc_decode_%d" % index, num(stage["solved"]))
            if index == 0:
                expect("sc_decode_pages", num(stage["pages"]))
    if (RESULTS / "live_probe2.json").is_file() and (REAL / "formula_probe2.json").is_file():
        probe = load(RESULTS / "live_probe2.json")["accuracy"]
        expect("sc_probe_solved", frac_pct(probe["solved"], probe["pages"]))
        pages = load(REAL / "formula_probe2.json")["pages"]
        expect("sc_probe_pages", num(len(pages)))
        expect("sc_formula_solved", frac_pct(sum(1 for page in pages if page["variants"]["plain"]["page_ok"]), len(pages)))
    signs = QA / "div_sign" / "div_sign.json"
    if signs.is_file():
        rows = load(signs)["rows"]
        division = divisions = 0
        for row in rows:
            for read in row["reads"]:
                for a, b in re.findall(r"(\d+)÷(\d+)", row["problem"]):
                    divisions += 1
                    division += int(("%s/%s" % (a, b)) in "".join(read))
        expect("sc_div_division", num(division))
        expect("sc_div_divisions", num(divisions))
        expect("sc_div_right", num(sum(row["right"] for row in rows)))
        expect("sc_div_frames", num(sum(row["frames"] for row in rows)))
    board = QA / "board_check_live.json"
    if board.is_file():
        doc = load(board)
        expect("sc_live_angles", num(doc["angles"]["passed"]))
        expect("sc_live_problems", num(doc["problems"]["passed"]))
    camera = REAL / "camera_stats.json"
    if camera.is_file():
        stats = [item["stats"] for item in load(camera)["camera"]]
        when("sc_cam_mean", "%.0f" % statistics.median([item["mean"] for item in stats]))
    rate = QA / "unitv2" / "rate.log"
    if rate.is_file():
        log = rate.read_text(encoding="utf8")
        found = re.search(r"frames only[^\n]*?: ([\d.]+) frames/s", log)
        if found:
            expect("sc_cam_fps", "%.1f" % float(found.group(1)))
        found = re.search(r"JPEG bytes per frame: median=(\d+)", log)
        if found:
            expect("sc_cam_kib", "%d" % round(int(found.group(1)) / 1024.0))
    return problems, checked[0]


def check_records(data, numbers):
    """The pages to replay and to draw: what they hold, and where it comes from."""
    problems = []
    strip, pick = data.get("strip") or [], data.get("pick") or []
    ids = [page["id"] for page in load(RESULTS / "live_bench2_pad.json")["pages"]]
    expect_pick = random.Random(PICK_SEED).sample(ids, min(PICK_COUNT, len(ids)))
    if [rec["id"] for rec in pick] != expect_pick:
        problems.append("the pages to draw are not the %d pages seed %d chooses" % (PICK_COUNT, PICK_SEED))
    if len(set(rec["id"] for rec in pick)) != len(pick):
        problems.append("a page is drawn twice")
    if numbers.get("sc_pick_count") != num(len(pick)):
        problems.append("sc_pick_count: page says %r, there are %d pages" % (numbers.get("sc_pick_count"), len(pick)))
    cases_path = SHOW / "cases.json"
    real = load(cases_path)["cases"] if cases_path.is_file() else []
    bench = {page["id"]: page for page in load(RESULTS / "live_bench2_pad.json")["pages"]}
    if real:
        head = [rec for rec in strip if rec.get("set") == "real"]
        if [rec["id"] for rec in head] != [case["id"] for case in real]:
            problems.append("the replay does not start with the user's problems in order: %s" % [rec["id"] for rec in head])
        for rec, case in zip(head, real):
            if rec.get("model") != "formula":
                problems.append("%s is not marked as read by the formula model" % rec["id"])
            for key in ("truth", "read", "answer", "expected", "display", "steps"):
                if rec.get(key) != case.get(key):
                    problems.append("%s.%s on the page is not the recorded one" % (rec["id"], key))
            if rec.get("ok") != bool(case.get("solved")) or rec["ok"] != (rec["answer"] == rec["expected"]):
                problems.append("%s is not marked as solved or missed as recorded" % rec["id"])
            if [list(box) for box in rec["boxes"]] != [line["box"] for line in case["lines"]]:
                problems.append("%s: the line boxes on the page are not the recorded ones" % rec["id"])
    kinds = [rec for rec in strip if rec.get("set") != "real"]
    templates = [rec.get("template") for rec in kinds]
    if len(set(templates)) != len(templates) or len(kinds) != len(load(RESULTS / "live_bench2_pad.json")["accuracy"]["by_template"]):
        problems.append("the replay does not hold one page per kind of problem: %d pages, %d kinds" % (len(kinds), len(set(templates))))
    for rec in strip + pick:
        where = rec["id"]
        if not rec["page"]["src"].startswith("data:image/jpeg;base64,") or not base64.b64decode(rec["page"]["src"][23:71])[:2] == b"\xff\xd8":
            problems.append("%s: the page is not a JPEG data URI" % where)
        if rec.get("set") == "bench2":
            page = bench[rec["id"]]
            if rec["read"] != [line.get("normalized") or line.get("text") or "" for line in page["lines"]]:
                problems.append("%s: the readings are not the recorded ones" % where)
            if rec["ok"] != bool(page.get("ok")):
                problems.append("%s is not marked as solved or missed as recorded" % where)
        boxes = rec.get("boxes") or []
        if not boxes or any(not (-0.002 <= value <= 1.002) for box in boxes for value in box):
            problems.append("%s: a line box is not on the page: %s" % (where, boxes))
        if rec.get("set") == "real" and len(boxes) != len(rec["lines"]):
            problems.append("%s: %d boxes for %d lines" % (where, len(boxes), len(rec["lines"])))
        for line in rec["lines"]:
            crop = line.get("crop") or {}
            if not str(crop.get("src") or "").startswith("data:image/jpeg;base64,"):
                problems.append("%s: a line has no crop" % where)
        answer, display, steps = solve(rec["read"])
        if answer != rec["answer"] or steps != rec["steps"]:
            problems.append("%s: the solver gives %r from the readings, the page shows %r" % (where, answer, rec["answer"]))
        if rec["display"] != (display or rec["answer"]):
            problems.append("%s: the page shows %r, the solver's text is %r" % (where, rec["display"], display))
    return problems, len(strip), len(pick)


def check_examples(html):
    """The four examples of the opening page are solved as they are shown."""
    problems = []
    shown = re.findall(r'<div class="chip-big"><code>(.*?)</code><b>(.*?)</b></div>', html)
    if len(shown) != len(EXAMPLES):
        return ["the opening page shows %d examples, not %d" % (len(shown), len(EXAMPLES))]
    for (lines, written_as), (code, answer) in zip(EXAMPLES, shown):
        if code != written_as:
            problems.append("the opening page shows the example %r, not %r" % (code, written_as))
        _, display, _ = solve(lines)
        expected = re.sub(r"\s+", " ", written(display))
        if answer != expected:
            problems.append("example %s: the page shows %r, the solver says %r" % (code, answer, expected))
    return problems


def check_degraded(tmp):
    """No data at the root: still a page, with every slide saying what is missing."""
    empty = Path(tmp) / "empty-root"
    empty.mkdir()
    out = Path(tmp) / "empty" / "equations-showcase.html"
    run = generate(out, "--root", str(empty))
    if run.returncode != 0:
        return ["against an empty root the generator exited with %d: %s" % (run.returncode, run.stderr[-300:])]
    html = out.read_text(encoding="utf8")
    problems = []
    found = sections(html)
    if tuple(found) != SLIDES:
        problems.append("against an empty root the slides are %s" % list(found))
    for sid in SLIDES[1:-1]:
        if "未运行" not in found.get(sid, ""):
            problems.append("against an empty root slide %s does not say 未运行" % sid)
    data = block(html, "showcase-data")
    if not data or data.get("strip") or data.get("pick"):
        problems.append("against an empty root the page still has pages to replay")
    return problems


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if not (RESULTS / "live_bench2_pad.json").is_file() or not (REAL / "real_results.json").is_file():
        print("equations showcase smoke: SKIP, the local evaluation data is not here (%s, %s)" % (RESULTS / "live_bench2_pad.json", REAL / "real_results.json"))
        return 2
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "equations-showcase.html"
        run = generate(out, "--unit-tests", "321")
        if run.returncode != 0:
            print(run.stdout[-600:])
            print(run.stderr[-1500:])
            print("equations showcase smoke: FAIL, the generator exited with %d" % run.returncode)
            return 1
        html = out.read_text(encoding="utf8")
        size = out.stat().st_size
        problems, numbers = check_page(html, size, 321)
        problems += check_external(html)
        if numbers:
            found, printed = check_numbers(html, numbers)
            problems += found
            found, compared = check_values(numbers)
            problems += found
            data = block(html, "showcase-data")
            if not data:
                problems.append("the showcase-data block is missing")
            else:
                found, replay, draw = check_records(data, numbers)
                problems += found
        problems += check_examples(html)
        problems += check_degraded(tmp)
        read = re.search(r"(\d+) result files read", run.stdout)
        if read and numbers and numbers.get("sc_files") != read.group(1):
            problems.append("sc_files: the page says %s, the generator read %s files" % (numbers.get("sc_files"), read.group(1)))
    print(
        "equations showcase smoke: %s, %.2f MB, %d numbers printed, %d compared with the result files, %d pages to replay, %d to draw, %d problems"
        % ("PASS" if not problems else "FAIL", size / 1e6, printed, compared, replay, draw, len(problems))
    )
    for problem in problems[:40]:
        print("  " + problem)
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
