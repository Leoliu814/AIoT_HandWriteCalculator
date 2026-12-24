"""Generate the equations report page from the real local data and check it against its sources.

    .venv/bin/python tests/equations_report_smoke.py

Runs tools/eq_report.py into a temporary directory, then checks that
  the page was written and is under the size limit,
  it references nothing external: no URL scheme, no linked script, style, font or image, no loader call,
  the key numbers on the page equal what the result files say (headline, by kind, by template, wrong
  causes and their sum, decoding stages, crop padding, models, latency, query forms, the published
  arithmetic numbers) and every number printed in the page is the one registered for its key,
  every page of bench2 and probe2 is in the sample browser, with a JPEG data-URI thumbnail,
  and a run against an empty data root still writes a page whose sections say 未运行.
Exit code 0 when all is fine, 2 when the local data is absent (nothing to check), 1 otherwise.
"""

import ast
import base64
import collections
import json
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "local" / "equations"
RESULTS = LOCAL / "results"
LIMIT = 15 * 1024 * 1024
SECTIONS = ("real", "steady", "summary", "capability", "bykind", "method", "models", "latency", "errors", "query", "legacy", "samples", "provenance")
DECODE_PROBE = ("PaddleOCR en · raw top-1", "PaddleOCR en · text repair", "PaddleOCR en · constrained CTC", "PaddleOCR en · + page consistency")
DECODE_BENCH = tuple(name.replace("en ·", "en bench ·") for name in DECODE_PROBE)
MODELS = {  # key: (raw stage, best stage) in decoding_summary.json
    "p2t": ("Pix2Text · LaTeX→ASCII", "Pix2Text · + text repair"),
    "paddle": (DECODE_PROBE[0], DECODE_PROBE[3]),
    "vision": ("Apple Vision pad（rev3/nolc/pad） · raw top-1 (pass 1)", "Apple Vision pad（rev3/nolc/pad） · two passes + n-best choice"),
    "easyocr": ("EasyOCR area64_allow · raw top-1", "EasyOCR area64_allow · + page consistency"),
}
QUERY_FORMS = {  # (query pattern, definition): key in the page
    ("x=n", "y"): "y__xn",
    ("x=n", "f"): "fx__xn",
    ("f(n)=", "f"): "fx__fn_eq",
    ("f(n)", "f"): "fx__fn",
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


def ms(value):
    return ("%.2f" % value) if abs(value) < 1 else ("%.1f" % value)


def generate(out, *extra):
    command = [sys.executable, str(ROOT / "tools" / "eq_report.py"), "--out", str(out)] + list(extra)
    return subprocess.run(command, capture_output=True, text=True, cwd=str(ROOT), timeout=900)


def block(html, name):
    match = re.search(r'<script type="application/json" id="%s">(.*?)</script>' % re.escape(name), html, re.S)
    return json.loads(match.group(1)) if match else None


def shown_numbers(html):
    """{key: text} of every number printed as <span class="nv" data-k=key>text</span>."""
    return {m.group(1): m.group(2) for m in re.finditer(r'<span class="nv" data-k="([^"]+)">(.*?)</span>', html)}


# ---- the checks; each returns the problems it found
def check_external(html):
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
        if not value.startswith("#"):
            problems.append("link to something other than a page anchor: %r" % value[:60])
    for token in ("srcset=", "@import", "@font-face", "fetch(", "xmlhttprequest", "websocket(", "sendbeacon", "eventsource(", "import(", "serviceworker", "importscripts"):
        if token in low:
            problems.append("the page contains %r" % token)
    if re.search(r"url\(\s*[\"']?(?!#|data:)", low):
        problems.append("a CSS url() that is not a fragment or a data: URI")
    if re.search(r"[\"'(]//[a-z0-9-]+\.[a-z]", html):
        problems.append("a protocol-relative URL")
    csp = re.search(r'<meta http-equiv="Content-Security-Policy" content="([^"]*)"', html)
    if not csp or "default-src 'none'" not in csp.group(1) or "connect-src 'none'" not in csp.group(1):
        problems.append("the Content-Security-Policy that forbids network access is missing or weaker than expected")
    return problems


def check_numbers(html, numbers, shown):
    problems = []
    if numbers is None:
        return ["the page has no report-numbers block"]
    for key, text in shown.items():
        if key not in numbers:
            problems.append("%s is printed but not registered" % key)
        elif numbers[key] != text:
            problems.append("%s is printed as %r but registered as %r" % (key, text, numbers[key]))
    checked = [0]

    def expect(key, value):
        checked[0] += 1
        if key not in numbers:
            problems.append("%s is not in the page" % key)
        elif numbers[key] != value:
            problems.append("%s: page says %r, the files say %r" % (key, numbers[key], value))

    bench = load(RESULTS / "live_bench2_pad.json")
    probe = load(RESULTS / "live_probe2_pad.json")
    for report, key in ((bench, "b2"), (probe, "p2")):
        acc, lat = report["accuracy"], report["latency_ms"]
        pages = report["pages"]
        solved = sum(1 for page in pages if page["ok"])
        if solved != acc["solved"]:
            problems.append("%s: accuracy.solved is %d but %d pages are ok" % (key, acc["solved"], solved))
        expect(key + "_acc", pct(acc["accuracy"] * 100))
        expect(key + "_med_ms", ms(lat["total"]["median"]))
        expect(key + "_p95_ms", ms(lat["total"]["p95"]))
        expect(key + "_fps", "%.1f" % report["fps"])
        for kind, name in (("equation", "equation"), ("function", "function"), ("arithmetic", "arithmetic")):
            cell = acc["by_kind"][kind]
            expect(key + "_kind_" + name, frac_pct(cell["solved"], cell["pages"]))
            counted = sum(1 for page in pages if page["kind"] == kind and page["ok"])
            if counted != cell["solved"]:
                problems.append("%s %s: by_kind says %d, pages say %d" % (key, kind, cell["solved"], counted))
        wrong = [page for page in pages if not page["ok"]]
        causes = report["wrong_causes"]
        if sum(causes.values()) != len(wrong):
            problems.append("%s: wrong_causes sum to %d, but %d pages are wrong" % (key, sum(causes.values()), len(wrong)))
        for index, (name, count) in enumerate(causes.items()):
            expect(key + "_cause_%d" % index, num(count))
    acc = bench["accuracy"]
    expect("b2_solved", str(acc["solved"]))
    expect("b2_pages", str(acc["pages"]))
    expect("b2_line_exact", str(acc["line_exact"]))
    expect("b2_lines", str(acc["lines"]))
    expect("p2_solved_pages", frac(probe["accuracy"]["solved"], probe["accuracy"]["pages"]))
    expect("b2_wrong", num(len(bench["pages"]) - acc["solved"]))
    for name, cell in acc["by_template"].items():
        expect("b2_tpl_" + name, frac_pct(cell["solved"], cell["pages"]))
        expect("p2_tpl_" + name, frac_pct(probe["accuracy"]["by_template"][name]["solved"], probe["accuracy"]["by_template"][name]["pages"]))
    for stage in ("locate", "ocr", "decode", "solve", "total"):
        expect("b2_ms_%s_med" % stage, ms(bench["latency_ms"][stage]["median"]))
        expect("b2_ms_%s_p95" % stage, ms(bench["latency_ms"][stage]["p95"]))

    study = load(RESULTS / "decoding_summary.json")
    study_bench = load(RESULTS / "decoding_bench_summary.json")
    for index, (name, bench_name) in enumerate(zip(DECODE_PROBE, DECODE_BENCH)):
        expect("stage_probe_%d" % index, str(study["stages"][name]["solved"]))
        expect("stage_bench_%d" % index, str(study_bench["stages"][bench_name]["solved"]))
    crops = study["crops"]
    for key, (raw_name, best_name) in MODELS.items():
        raw, best = study["stages"][raw_name], study["stages"][best_name]
        expect("model_%s_raw" % key, frac(raw["exact"], raw["crops"]))
        expect("model_%s_best" % key, frac(best["solved"], best["pages"]))
        if raw["crops"] != crops:
            problems.append("model %s was measured on %s crops, the study has %s" % (key, raw["crops"], crops))
    trocr = load(LOCAL / "bakeoff" / "trocr" / "summary.json")
    expect("model_trocr_raw", frac(max(trocr["exact"].values()), trocr["n"]))

    for name, padded in (("probe2", probe), ("bench2", bench)):
        plain = load(RESULTS / ("live_%s.json" % name))
        expect("nopad_" + name, frac_pct(plain["accuracy"]["solved"], plain["accuracy"]["pages"]))
        expect("pad_" + name, frac_pct(padded["accuracy"]["solved"], padded["accuracy"]["pages"]))

    forms = collections.Counter()
    right = collections.Counter()
    for record in load(ROOT / "local" / "qa" / "demo_query_forms.json"):
        definition, query = record["truth"][0], re.sub(r"\d+", "n", record["truth"][1])
        solution = record.get("solution") or {}
        key = QUERY_FORMS[(query, definition[0])]
        forms[key] += 1
        right[key] += bool(solution) and not record.get("issue") and str(solution.get("value")) == str(record["answer"])
    for key in QUERY_FORMS.values():
        expect("query_%s_solved" % key, num(right[key]))
        expect("query_%s_n" % key, num(forms[key]))
    expect("query_forms", num(len(forms)))

    regression = load(ROOT / "docs" / "regression.json")
    for name in ("front", "mild", "rotation"):
        cells = regression[name]["by_abs_angle"]
        expect("pub_%s_exact" % name, num(sum(cell["v23"]["exact"] for cell in cells.values())))
        expect("pub_%s_total" % name, num(sum(cell["total"] for cell in cells.values())))
    multi = load(ROOT / "docs" / "multi-benchmark.json")["metrics"]["all"]
    expect("pub_multi_all", frac(multi["all_exact"], multi["pages"]))
    free = load(ROOT / "docs" / "free-benchmark.json")
    expect("pub_free_exact", num(free["exact_read"]))
    spacing = re.findall(r"^(\S+)\s+([\d.]+)\s+(\d+)\s*/\s*(\d+)", (ROOT / "docs" / "spacing.txt").read_text(encoding="utf8"), re.M)
    expect("spacing_total_ok", num(sum(int(row[2]) for row in spacing)))
    board = load(ROOT / "docs" / "board.json")
    expect("board_angles_median", num(board["angles"]["median_ms"]))
    repro = LOCAL / "arith_repro" / "front.json"
    if repro.is_file():
        cell = load(repro)["metrics"]["0"]
        expect("repro_front_exact", num(cell["exact"]))
    return problems, checked[0]


def check_samples(html):
    problems = []
    meta, records = block(html, "sample-meta"), block(html, "sample-data")
    if not records or not meta:
        return ["the sample browser has no data"]
    bench = load(RESULTS / "live_bench2_pad.json")["pages"]
    probe = load(RESULTS / "live_probe2_pad.json")["pages"]
    if len(records) != len(bench) + len(probe) or meta["n"] != len(records):
        problems.append("the browser holds %s pages, the files have %s" % (len(records), len(bench) + len(probe)))
    ids = [(meta["sets"][rec[0]], rec[4]) for rec in records]
    if ids != [("bench2", p["id"]) for p in bench] + [("probe2", p["id"]) for p in probe]:
        problems.append("the browser's pages are not bench2 then probe2 in file order")
    for index, rec in enumerate(records):
        label = "sample %d" % index
        if len(rec) != 16:
            problems.append("%s has %d fields" % (label, len(rec)))
            continue
        if not rec[11].startswith("data:image/jpeg;base64,"):
            problems.append("%s has no JPEG data-URI thumbnail" % label)
        elif not base64.b64decode(rec[11].split(",", 1)[1][:48]).startswith(b"\xff\xd8"):
            problems.append("%s thumbnail is not a JPEG" % label)
        truth = (bench + probe)[index]["truth"]
        if rec[5].split("\n") != truth:
            problems.append("%s shows %r, the file says %r" % (label, rec[5], truth))
        if bool(rec[3]) != (bench + probe)[index]["ok"]:
            problems.append("%s verdict differs from the file" % label)
    for set_index, pages in ((0, bench), (1, probe)):
        solved = sum(rec[3] for rec in records if rec[0] == set_index)
        if solved != sum(1 for page in pages if page["ok"]):
            problems.append("set %d: %d solved in the browser, %d in the file" % (set_index, solved, sum(1 for p in pages if p["ok"])))
    return problems


def check_degraded(folder):
    """An empty data root and one with a single result file must still give a page."""
    problems = []
    empty = Path(folder) / "empty-root"
    (empty / "docs").mkdir(parents=True)
    out = Path(folder) / "empty.html"
    run = generate(out, "--root", str(empty))
    if run.returncode != 0:
        return ["generator failed on an empty data root: %s" % run.stderr.strip()[-300:]]
    html = out.read_text(encoding="utf8")
    missing = [sid for sid in SECTIONS if 'id="%s"' % sid not in html]
    if missing:
        problems.append("empty data root: sections %s are missing" % missing)
    if "未运行" not in html:
        problems.append("empty data root: nothing is marked 未运行")
    if "<img" in html:
        problems.append("empty data root: the page has an image")
    if block(html, "sample-data") is not None:
        problems.append("empty data root: the page has sample data")
    numbers = block(html, "report-numbers")
    if numbers is None:
        problems.append("empty data root: no report-numbers block")
    one = Path(folder) / "one-root"
    (one / "local" / "equations" / "results").mkdir(parents=True)
    shutil.copy(RESULTS / "live_bench2_pad.json", one / "local" / "equations" / "results")
    out = Path(folder) / "one.html"
    run = generate(out, "--root", str(one), "--unit-tests", "7")
    if run.returncode != 0:
        problems.append("generator failed on a data root with one file: %s" % run.stderr.strip()[-300:])
        return problems
    html = out.read_text(encoding="utf8")
    shown = shown_numbers(html)
    numbers = block(html, "report-numbers")
    bench = load(RESULTS / "live_bench2_pad.json")["accuracy"]
    if shown.get("b2_solved") != str(bench["solved"]):
        problems.append("one file: b2_solved is %r, the file says %d" % (shown.get("b2_solved"), bench["solved"]))
    if "没有 probe2 的对照数字" not in html:
        problems.append("one file: the missing probe2 file is not announced")
    if html.count("未运行") < 5:
        problems.append("one file: the sections without data are not marked 未运行")
    if shown.get("unit_tests") != "7 项通过":
        problems.append("one file: --unit-tests 7 is not shown (%r)" % shown.get("unit_tests"))
    if "<img" in html and "data:image/jpeg" in html:
        problems.append("one file: thumbnails were made although the sample images are absent")
    for key, text in shown.items():
        if key not in numbers or numbers[key] != text:
            problems.append("one file: %s is printed as %r but registered as %r" % (key, text, numbers.get(key)))
    return problems


def check_real(numbers, shown):
    """The real handwritten page, the vote rules and the shake simulation against their files."""
    problems, checked = [], [0]

    def expect(key, value):
        checked[0] += 1
        if key not in numbers:
            problems.append("%s is not in the page" % key)
        elif numbers[key] != value:
            problems.append("%s: page says %r, the files say %r" % (key, numbers[key], value))

    def percent(part, whole):
        return "%.1f%%" % (100.0 * part / whole)

    folder = ROOT / "local" / "qa" / "user_page"
    path = folder / "real_results.json"
    if not path.is_file():
        if any(key.startswith(("real_", "stab_", "locate_", "jit_")) for key in numbers):
            problems.append("real_results.json is absent but the page prints real-page numbers")
        return problems, checked[0]
    real = load(path)
    lines, cases, stability = real["photo"]["lines"], real["cases"], real["stability"]
    old = sum(1 for line in lines if line["old_exact"])
    new = sum(1 for line in lines if line["new_exact"])
    expect("real_lines", num(len(lines)))
    expect("real_cases", num(len(cases)))
    expect("real_old_lines", num(old))
    expect("real_new_lines", num(new))
    expect("real_solved", num(sum(1 for case in cases if case["solved"])))
    expect("real_old_pct", percent(old, len(lines)))
    expect("real_new_pct", percent(new, len(lines)))
    expect("real_new_wrong", num(sum(1 for line in lines if not line["new_exact"])))
    for case in cases:
        expect("real_%s_ms" % case["id"], ms(case["ms"]))
    for row in stability:
        cid = row["id"]
        expect("stab_%s_frame_right" % cid, num(row["frame_right"]))
        expect("stab_%s_frame_changes" % cid, num(row["frame_changes"]))
        expect("stab_%s_vote_changes" % cid, num(row["vote_changes"]))
    if "stab_frame_changes" in numbers:  # printed when a reading that is right still changed its look
        expect("stab_frame_changes", num(sum(row["frame_changes"] for row in stability)))
    expect("stab_vote_changes", num(sum(row["vote_changes"] for row in stability)))
    expect("stab_capture_ok", num(sum(1 for row in stability if row["capture_ok"])))
    expect("stab_capture_right", num(sum(1 for row in stability if row["capture_ok"] and row["capture_right"])))
    for quality, item in real["locate"].items():
        expect("locate_%s_frames" % quality, num(item["frames"]))
        expect("locate_raw_%s" % quality, num(item["raw"]))
        expect("locate_flat_%s" % quality, num(item["flatten"]))
        expect("locate_raw_%s_pct" % quality, percent(item["raw"], item["frames"]))
        expect("locate_flat_%s_pct" % quality, percent(item["flatten"], item["frames"]))
    probe = folder / "formula_probe2.json"
    if probe.is_file():
        pages = load(probe)["pages"]
        plain_ok = sum(1 for page in pages if page["variants"]["plain"]["page_ok"])
        plain_lines = sum(page["variants"]["plain"]["lines_ok"] for page in pages)
        total = sum(len(page["truth"]) for page in pages)
        expect("fp_pages", num(len(pages)))
        expect("fp_plain_ok", num(plain_ok))
        expect("fp_plain_pct", percent(plain_ok, len(pages)))
        expect("fp_lines", num(total))
        expect("fp_plain_lines", num(plain_lines))
        expect("fp_plain_line_pct", percent(plain_lines, total))
        expect("fp_enh_ok", num(sum(1 for page in pages if page["variants"]["enh"]["page_ok"])))
        previous = load(RESULTS / "live_probe2.json")["accuracy"]
        expect("fp_old_solved", num(previous["solved"]))
        expect("fp_old_pages", num(previous["pages"]))
        expect("fp_old_pct", "%.1f%%" % (100 * previous["accuracy"]))
        expect("fp_old_lines", num(previous["lines"]))
        expect("fp_old_line_exact", num(previous["line_exact"]))
    source = ROOT / "papermind" / "equations" / "steady.py"
    if source.is_file():
        defaults = {}
        for node in ast.walk(ast.parse(source.read_text(encoding="utf8"))):
            if isinstance(node, ast.ClassDef) and node.name in ("Steady", "Capture"):
                init = next(item for item in node.body if isinstance(item, ast.FunctionDef) and item.name == "__init__")
                names = [arg.arg for arg in init.args.args]
                for name, value in zip(names[len(names) - len(init.args.defaults):], init.args.defaults):
                    try:
                        defaults[(node.name, name)] = ast.literal_eval(value)
                    except ValueError:  # clock=time.monotonic is not a literal
                        pass
        expect("vote_window", "%g" % defaults[("Steady", "window")])
        expect("vote_enter", "%d%%" % round(100 * defaults[("Steady", "enter")]))
        expect("vote_min_votes", "%d" % round(defaults[("Steady", "min_votes")]))
        expect("vote_hold", "%d%%" % round(100 * defaults[("Steady", "hold")]))
        expect("vote_margin", "%d%%" % round(100 * (defaults[("Steady", "margin")] - 1)))
        expect("capture_duration", "%g" % defaults[("Capture", "duration")])
        expect("capture_agree", "%d%%" % round(100 * defaults[("Capture", "agree")]))
    shake = ROOT / "local" / "qa" / "jitter_sim2.json"
    if shake.is_file():
        for key, item in load(shake)["levels"].items():
            summary = item["summary"]
            expect("jit_%s_pages" % key, num(summary["pages"]))
            expect("jit_%s_frames" % key, num(summary["frames_per_page"]))
            expect("jit_%s_raw_changes" % key, "%.2f" % summary["raw_changes_per_page"])
            expect("jit_%s_steady_changes" % key, "%.2f" % summary["steady_changes_per_page"])
            expect("jit_%s_raw_wrong" % key, num(summary["raw_pages_that_showed_a_wrong_answer"]))
            expect("jit_%s_steady_wrong" % key, num(summary["steady_pages_that_showed_a_wrong_answer"]))
            expect("jit_%s_capture_ok" % key, num(summary["capture_agreed"]))
            expect("jit_%s_capture_right" % key, num(summary["capture_agreed_and_right"]))
    return problems, checked[0]


def check_real_more(numbers, shown):
    """Added later: the second read of a line's end, answer changes against display changes, the
    ÷ check in fonts, the self-test rerun on the real board and the camera's statistics."""
    problems, checked = [], [0]

    def expect(key, value):
        checked[0] += 1
        if key not in numbers:
            problems.append("%s is not in the page" % key)
        elif numbers[key] != value:
            problems.append("%s: page says %r, the files say %r" % (key, numbers[key], value))

    def when(key, value):  # printed only when there is something to say
        if key in numbers:
            expect(key, value)

    qa, real = ROOT / "local" / "qa", ROOT / "local" / "qa" / "user_page"
    path = real / "real_results.json"
    if path.is_file():
        doc = load(path)
        if "cold_ms" in doc:
            expect("real_cold_ms", ms(doc["cold_ms"]))
        rows = doc["stability"]
        for row in rows:
            if "frames" in row:
                expect("stab_%s_frames" % row["id"], num(row["frames"]))
            if "answer_changes" in row:
                expect("stab_%s_answer_changes" % row["id"], num(row["answer_changes"]))
        if any("frames" in row for row in rows):
            expect("stab_frames_each", num(next(row["frames"] for row in rows if "frames" in row)))
        right = [row for row in rows if row["frame_right"] == row.get("frames", row["frame_right"])]
        expect("stab_all_right", num(len(right)))
        when("stab_moved", num(sum(row["frame_changes"] for row in right)))
        when("stab_wrong", num(len(rows) - len(right)))
        when("stab_answer_changes", num(sum(row.get("answer_changes", 0) for row in rows)))
    before = real / "real_results_before_tail.json"
    if before.is_file():
        for row in load(before)["stability"]:
            when("tail_%s_changes" % row["id"], num(row["frame_changes"]))
    signs = qa / "div_sign" / "div_sign.json"
    if signs.is_file():
        fonts = collections.OrderedDict()
        for row in load(signs)["rows"]:
            item = fonts.setdefault(row["font"], [0, 0, 0, 0])  # frames, solved, division read right, divisions
            item[0] += row["frames"]
            item[1] += row["right"]
            for read in row["reads"]:
                for a, b in re.findall(r"(\d+)÷(\d+)", row["problem"]):
                    item[3] += 1
                    item[2] += int(("%s/%s" % (a, b)) in "".join(read))
        expect("div_fonts", num(len(fonts)))
        expect("div_frames", num(sum(item[0] for item in fonts.values())))
        expect("div_right", num(sum(item[1] for item in fonts.values())))
        expect("div_division", num(sum(item[2] for item in fonts.values())))
        expect("div_divisions", num(sum(item[3] for item in fonts.values())))
        for font, item in fonts.items():
            key = re.sub(r"[^a-z0-9]+", "", font.lower())
            expect("div_%s_frames" % key, num(item[0]))
            expect("div_%s_division" % key, num(item[2]))
            expect("div_%s_right" % key, num(item[1]))
    board = qa / "board_check_live.json"
    if board.is_file():
        doc = load(board)
        expect("live_angles_passed", num(doc["angles"]["passed"]))
        expect("live_angles_total", num(doc["angles"]["total"]))
        expect("live_problems_passed", num(doc["problems"]["passed"]))
        expect("live_problems_total", num(doc["problems"]["total"]))
    camera = real / "camera_stats.json"
    if camera.is_file():
        stats = [item["stats"] for item in load(camera)["camera"]]
        expect("cam_frames", num(len(stats)))
        expect("cam_mean", "%.1f" % statistics.median([item["mean"] for item in stats]))
        expect("cam_std", "%.1f" % statistics.median([item["std"] for item in stats]))
    rate = qa / "unitv2" / "rate.log"
    if rate.is_file():
        log = rate.read_text(encoding="utf8")
        for key, pattern, form in (
            ("cam_open", r"camera open in ([\d.]+) s", lambda value: "%.1f" % float(value)),
            ("cam_fps", r"frames only[^\n]*?: ([\d.]+) frames/s", lambda value: "%.1f" % float(value)),
            ("cam_kib", r"JPEG bytes per frame: median=(\d+)", lambda value: num(round(int(value) / 1024.0))),
        ):
            found = re.search(pattern, log)
            if found:
                expect(key, form(found.group(1)))
    return problems, checked[0]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if not (RESULTS / "live_bench2_pad.json").is_file() and not (RESULTS / "live_bench2.json").is_file():
        print("equations report smoke: SKIP, %s has no live_bench2 result (the local evaluation data is not here)" % RESULTS)
        return 2
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "equations-report.html"
        run = generate(out, "--unit-tests", "3")
        problems = []
        if run.returncode != 0:
            print(run.stdout[-600:])
            print(run.stderr[-1500:])
            print("equations report smoke: FAIL, the generator exited with %d" % run.returncode)
            return 1
        html = out.read_text(encoding="utf8")
        size = out.stat().st_size
        if size > LIMIT:
            problems.append("the page is %.1f MB, the limit is %.0f MB" % (size / 1e6, LIMIT / 1e6))
        missing = [sid for sid in SECTIONS if 'id="%s"' % sid not in html]
        if missing:
            problems.append("sections %s are missing" % missing)
        problems += check_external(html)
        numbers, shown = block(html, "report-numbers"), shown_numbers(html)
        found, checked = check_numbers(html, numbers, shown)
        problems += found
        found, more = check_real(numbers, shown)
        problems += found
        checked += more
        found, more = check_real_more(numbers, shown)
        problems += found
        checked += more
        problems += check_samples(html)
        problems += check_degraded(tmp)
    print(
        "equations report smoke: %s, %.2f MB, %d numbers printed, %d compared with the result files, %d problems"
        % ("PASS" if not problems else "FAIL", size / 1e6, len(shown), checked, len(problems))
    )
    for problem in problems[:40]:
        print("  " + problem)
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
