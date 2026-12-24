"""End-to-end benchmark of the live reading path on a sample directory, with a real OCR backend.

    OMP_NUM_THREADS=2 .venv-eq-paddle/bin/python tools/eq_live_bench.py --set probe --set bench
    OMP_NUM_THREADS=2 .venv-eq-p2t/bin/python tools/eq_live_bench.py --set probe2 --backend vision \\
        --tag vision

The same code path as ``equations_live.py --headless``: an ImageSource hands every page of the
set to EquationReader.detect (locate_lines, the backend's read_lines one line per inference, the
grammar and the solver), in one model process with at most two threads. Per page it records the
located lines with their decoded text, the kind, the solution and the stage times (locate / ocr /
decode / solve / total ms), and scores the answer against the manifest's: overall, by kind and by
template. Latency is the median and p95 over the pages; the effective fps is pages per second of
the measured loop.

``--oracle`` also reads the manifest's own clean line crops through the same backend and solver
(EquationReader.read_crops: the input of the offline decoding study, in this process). Live minus
oracle is what the locator costs; oracle is what the recogniser and the solver get wrong on
perfect crops.

Writes local/equations/results/live_<set>[_<tag>].json and rebuilds live_table.md from every
live_*.json there.
"""

import argparse
import collections
import difflib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "2")  # before the model libraries are imported

import cv2  # noqa: E402

from papermind.equations import grammar  # noqa: E402
from papermind.equations.ocr import make_ocr  # noqa: E402
from papermind.equations.pipeline import STAGES, EquationReader  # noqa: E402
from papermind.equations.sources import ImageSource  # noqa: E402

LOCAL = ROOT / "local" / "equations"
RESULTS = LOCAL / "results"
SETS = ("probe", "bench", "probe2", "bench2")
OFFLINE = {"probe": "decoding_summary.json", "bench": "decoding_bench_summary.json"}  # tools/eq_eval.py
KIND_CN = {"equation": "方程", "function": "函数", "arithmetic": "算术"}


# ------------------------------------------------------------------ data
def load_pages(name):
    """([sample], {file: sample}, top-level keys) of one manifest."""
    with open(LOCAL / name / "manifest.json", encoding="utf8") as handle:
        manifest = json.load(handle)
    samples = manifest["samples"]
    return samples, {sample["file"]: sample for sample in samples}, manifest


def summary(values):
    """Mean, median and p95 of a list of milliseconds (the percentiles of tools/eq_eval.py)."""
    if not values:
        return None
    ordered = sorted(values)
    return {
        "n": len(values),
        "mean": round(sum(values) / len(values), 2),
        "median": round(ordered[len(values) // 2], 2),
        "p95": round(ordered[min(len(values) - 1, int(len(values) * 0.95))], 2),
    }


def rate(solved, pages):
    return {"solved": solved, "pages": pages, "accuracy": round(solved / pages, 4) if pages else None}


def solved(result, answer):
    """(does the reading give the manifest's answer, what it gave), scored as tools/eq_eval.py."""
    solution = result["solution"]
    if not result["found"] or result["issue"] or not solution:
        return False, result["answer"] or result["issue"] or "无解"
    if solution.get("correct") is False:
        return False, result["answer"] + "（等式不成立）"
    return result["answer"] == answer, result["answer"]


def page_record(sample, result):
    """One page: what was located and read, what was solved, the stage times, the verdicts."""
    truth = sample["lines"]
    lines = result["lines"]
    read = [line["normalized"] for line in lines]
    ok, got = solved(result, sample["answer"])
    return {
        "id": sample["id"],
        "file": sample["file"],
        "template": sample["template"],
        "kind": sample["kind"],
        "photo": sample["photo"],
        "answer": sample["answer"],
        "truth": truth,
        "located": result["located"],
        "lines": [
            {
                "text": line["text"],
                "normalized": line["normalized"],
                "raw": line.get("ocr", {}).get("raw"),
                "score": line["score"],
                "repaired": line["repaired"],
                "repair": line["repair"],
                "ms": line.get("ocr", {}).get("ms"),
                "decode_ms": line.get("ocr", {}).get("decode_ms"),
                "box": line.get("box"),
            }
            for line in lines
        ],
        "kind_read": result["kind"],
        "solution": result["solution"],
        "got": got,
        "issue": result["issue"],
        "ok": ok,
        "kind_ok": result["kind"] == sample["kind"],
        "located_ok": result["located"] == len(sample["crops"]),
        "exact": (
            sum(a == grammar.normalize(b) for a, b in zip(read, truth)) if len(read) == len(truth) else 0
        ),
        "ms": dict(result["timing"]),
    }


def assess(pages):
    """Solution accuracy overall, by kind and by template; how many lines were located and read right."""
    out = {
        "pages": len(pages),
        "solved": sum(page["ok"] for page in pages),
        "kind_right": sum(page["kind_ok"] for page in pages),
        "lines": sum(len(page["truth"]) for page in pages),
        "lines_read": sum(len(page["lines"]) for page in pages),
        "line_exact": sum(page["exact"] for page in pages),
        "pages_located": sum(page["located_ok"] for page in pages),
        "by_kind": {},
        "by_template": {},
    }
    for page in pages:
        for group, name in (("kind", page["kind"]), ("template", page["template"])):
            cell = out["by_" + group].setdefault(name, [0, 0])
            cell[0] += page["ok"]
            cell[1] += 1
    for group in ("kind", "template"):
        out["by_" + group] = {
            name: rate(*cell) for name, cell in sorted(out["by_" + group].items(), key=lambda item: str(item[0]))
        }
    out["accuracy"] = rate(out["solved"], out["pages"])["accuracy"]
    out["line_accuracy"] = round(out["line_exact"] / out["lines"], 4) if out["lines"] else None
    out["located_accuracy"] = round(out["pages_located"] / out["pages"], 4) if out["pages"] else None
    return out


def latency(pages):
    """Stage times of pages with the same number of lines: {1: {stage: stats}, 2: {...}}.
    A page with two lines costs two recognitions, so one p95 over all pages hides both groups."""
    out = {}
    for count in sorted({len(page["truth"]) for page in pages}):
        group = [page for page in pages if len(page["truth"]) == count]
        out[str(count)] = {
            "pages": len(group),
            **{
                stage: summary([page["ms"][stage] for page in group if page["ms"][stage] is not None])
                for stage in STAGES
            },
        }
    return out


def cause(page):
    """Why a page went wrong: nothing located, a wrong number of lines, a line that read as
    nothing, then the edits between the true and the decoded lines (as tools/eq_eval.py groups them)."""
    if not page["located"]:
        return "没定位到任何一行"
    if not page["located_ok"]:
        return "定位行数不对"
    if len(page["lines"]) != len(page["truth"]):
        return "定位到的行读不出"
    ops = []
    for truth, line in zip(page["truth"], page["lines"]):
        truth = grammar.normalize(truth)
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, truth, line["normalized"], autojunk=False).get_opcodes():
            if tag != "equal":
                ops.append("%s→%s" % (truth[i1:i2] or "∅", line["normalized"][j1:j2] or "∅"))
    if not ops:
        return "每行都读对，整页却没解出"
    if any(op.startswith("f") or op.startswith("y") for op in ops):
        return "函数名 f 或 y 读错"
    if "(→∅" in ops and ")→∅" in ops:
        return "括号整个丢失"
    if any(op[:1] in "()" or "→(" in op or "→)" in op for op in ops):
        return "一个括号读错"
    if any(op.startswith("*→x") or op.startswith("*→X") for op in ops):
        return "乘号读成 x"
    if any(op.startswith("∅") for op in ops):
        return "多出一个字符"
    if any(op.startswith("x→") or op.endswith("→x") for op in ops):
        return "x 与数字混淆"
    return "数字或运算符读错"


def offline(name, backend):
    """The offline decoding study's final PaddleOCR stage on this set (clean crops, no locator)."""
    path = RESULTS / OFFLINE.get(name, "")
    if backend != "paddle" or not path.is_file():
        return None
    with open(path, encoding="utf8") as handle:
        stages = json.load(handle)["stages"]
    stage = next(
        (value for key, value in stages.items() if key.startswith("PaddleOCR en") and key.endswith("+ page consistency")),
        None,
    )
    if not stage:
        return None
    keys = ("solved", "pages", "solution_accuracy", "by_kind", "by_template", "line_exact", "crops", "generated")
    return dict({key: stage.get(key) for key in keys}, source=path.name)


# ------------------------------------------------------------------ the run
def run_set(name, args):
    """One set through the live code path with one backend; returns the report dict."""
    samples, by_file, manifest = load_pages(name)
    if args.limit:  # the first N pages only; the loop still streams every image of the folder
        samples = samples[: args.limit]
        by_file = {sample["file"]: sample for sample in samples}
    folder = LOCAL / name
    ocr = make_ocr(args.backend, device=args.device, threads=args.threads)
    reader = EquationReader(ocr, stable_frames=1, margin=args.margin)
    # Warm-up on the first page: the model is loaded and the first inferences allocate memory.
    load = time.perf_counter()
    source = ImageSource(folder, repeat=args.warmup)
    source.open()
    for _ in range(args.warmup):
        ok, frame, _ = source.read()
        if ok:
            reader.detect(frame)
    load_ms = round((time.perf_counter() - load) * 1000)
    # The measured pass: every page once, from the first, like the headless live loop.
    source = ImageSource(folder)
    source.open()
    reader.reset()
    pages, reads, started = [], [], time.perf_counter()
    while True:
        before = time.perf_counter()
        ok, frame, meta = source.read()
        if not ok:
            break
        reads.append((time.perf_counter() - before) * 1000)
        result = reader.detect(frame)
        if meta["name"] in by_file:
            pages.append(page_record(by_file[meta["name"]], result))
            if len(pages) % 100 == 0:  # progress; stdout only carries the report
                print("%s: %d pages" % (name, len(pages)), file=sys.stderr, flush=True)
    elapsed = time.perf_counter() - started
    by_id = {page["id"]: page for page in pages}
    oracle, gap = None, None
    if args.oracle:
        rows = []
        for sample in samples:
            crops = [cv2.imread(str(folder / crop), cv2.IMREAD_GRAYSCALE) for crop in sample["crops"]]
            clean = page_record(sample, reader.read_crops(crops))
            page = by_id.get(sample["id"])
            if page is not None:
                notes = [line["normalized"] for line in clean["lines"]]
                page["oracle"] = {"ok": clean["ok"], "got": clean["got"], "lines": notes}
                rows.append(clean)
        oracle = assess(rows)
        oracle["ms"] = {
            stage: summary([row["ms"][stage] for row in rows if row["ms"][stage] is not None]) for stage in STAGES
        }
        gap = {
            "locator_cost": sum(not p["ok"] and p["oracle"]["ok"] for p in pages),
            "both_wrong": sum(not p["ok"] and not p["oracle"]["ok"] for p in pages),
            "live_right_oracle_wrong": sum(p["ok"] and not p["oracle"]["ok"] for p in pages),
        }
    ocr.close()
    image = cv2.imread(str(folder / samples[0]["file"]), cv2.IMREAD_GRAYSCALE)
    return {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "load_average": [round(value, 2) for value in os.getloadavg()],
        "set": name,
        "tag": args.tag,
        "backend": reader.backend,
        "backend_text": ocr.describe(),
        "margin": reader.margin,
        "threads": args.threads,
        "image_size": list(image.shape[::-1]),
        "parens_style": manifest.get("parens_style", "polyline"),
        "accuracy": assess(pages),
        "wrong_causes": dict(collections.Counter(cause(p) for p in pages if not p["ok"]).most_common()),
        "latency_ms": {
            stage: summary([page["ms"][stage] for page in pages if page["ms"][stage] is not None]) for stage in STAGES
        },
        "latency_by_lines": latency(pages),
        "fps": round(len(pages) / elapsed, 2) if elapsed else 0.0,
        "elapsed_s": round(elapsed, 2),
        "read_ms": summary(reads),
        "load_ms": load_ms,
        "oracle": oracle,
        "gap": gap,
        "offline": offline(name, reader.backend),
        "pages": pages,
    }


# ------------------------------------------------------------------ report
def pct(part, whole):
    return "%d/%d %.1f%%" % (part, whole, 100.0 * part / whole) if whole else "–"


def ms_text(cell):
    return "%.1f / %.1f" % (cell["median"], cell["p95"]) if cell else "–"


def label(report):
    return report["set"] + ("·" + report["tag"] if report.get("tag") else "")


def cell(entry):
    """"solved/pages percent" of one by-kind or by-template entry."""
    return pct(entry["solved"], entry["pages"]) if entry else "–"


def markdown(reports):
    lines = [
        "# 实时链路端到端评测（定位 → 识别 → 解题）",
        "",
        "由 `tools/eq_live_bench.py` 生成；全部数字来自各次运行（生成时间与机器负载见各 `live_*.json`）。"
        "每页由 `ImageSource` 交给 `EquationReader.detect`，与 `equations_live.py --headless` 是同一条代码路径；"
        "单进程、每次识别一行。",
        "",
        "行数定位正确：定位到的行数与清单一致的页。行完全正确：读出的文本与真值经 `grammar.normalize` 后相等。"
        "解答正确：整页结果与清单答案一致（评分方式同 `tools/eq_eval.py`）。"
        "耗时为每页毫秒的中位数 / p95；识别含预处理、推理、解码与整页选择，解码是其中后端报告的解码部分。"
        "单行页 / 双行页是按清单行数分开的总耗时（双行页要识别两次）。"
        "有效 fps：测得循环（读图 + 识别 + 解题）每秒处理的页数。",
        "",
        "## 总表",
        "",
        "| 集合 | 后端 | 页数 | 行数定位正确 | 行完全正确 | 解答正确 | 方程 | 函数 | 算术 | 每页 ms 中位 / p95 | 单行页 | 双行页 | 定位 | 识别 | 解码 | 解题 | 有效 fps |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for report in reports:
        accuracy, latency_ = report["accuracy"], report["latency_ms"]
        by_lines = report.get("latency_by_lines") or {}
        kind = accuracy["by_kind"]
        lines.append(
            "| %s | %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %.1f |"
            % (
                label(report),
                report["backend"],
                accuracy["pages"],
                pct(accuracy["pages_located"], accuracy["pages"]),
                pct(accuracy["line_exact"], accuracy["lines"]),
                pct(accuracy["solved"], accuracy["pages"]),
                cell(kind.get("equation")),
                cell(kind.get("function")),
                cell(kind.get("arithmetic")),
                ms_text(latency_["total"]),
                ms_text(by_lines["1"]["total"]) if "1" in by_lines else "–",
                ms_text(by_lines["2"]["total"]) if "2" in by_lines else "–",
                ms_text(latency_["locate"]),
                ms_text(latency_["ocr"]),
                ms_text(latency_["decode"]),
                ms_text(latency_["solve"]),
                report["fps"],
            )
        )
    compared = [r for r in reports if r.get("offline") or r.get("oracle")]
    if compared:
        lines += [
            "",
            "## 与离线解码研究对比（干净行图，不经定位）",
            "",
            "离线：`tools/eq_eval.py` 的「PaddleOCR en · + page consistency」阶段，输入是清单自带的干净行图。"
            "同进程干净行图：同一后端、同一进程里用 `read_crops` 读这些行图，再求解。"
            "实时链路：上表的总表数字。差 = 实时 − 同进程干净行图；「定位的代价」= 实时错而干净行图对的页数。",
            "",
            "| 集合 | 后端 | 离线 | 同进程干净行图 | 实时链路（定位行图） | 实时 − 干净行图 | 定位的代价（页） | 都错（页） | 干净行图错、实时对（页） |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for report in compared:
            live = report["accuracy"]
            study, oracle, gap = report.get("offline"), report.get("oracle"), report.get("gap") or {}
            live_pct = pct(live["solved"], live["pages"])
            oracle_pct = pct(oracle["solved"], oracle["pages"]) if oracle else "–"
            study_pct = (
                "%d/%d %.1f%%" % (study["solved"], study["pages"], 100 * study["solution_accuracy"])
                if study and study.get("solution_accuracy") is not None
                else "–"
            )
            delta = (
                "%+.1f 个百分点" % (100 * (live["accuracy"] - oracle["accuracy"]))
                if oracle and live["accuracy"] is not None and oracle["accuracy"] is not None
                else "–"
            )
            lines.append(
                "| %s | %s | %s | %s | %s | %s | %s | %s | %s |"
                % (
                    label(report),
                    report["backend"],
                    study_pct,
                    oracle_pct,
                    live_pct,
                    delta,
                    gap.get("locator_cost", "–"),
                    gap.get("both_wrong", "–"),
                    gap.get("live_right_oracle_wrong", "–"),
                )
            )
    templates = sorted({name for report in reports for name in report["accuracy"]["by_template"]})
    if templates:
        lines += [
            "",
            "## 按模板的解答正确率",
            "",
            "| 模板 | %s |" % " | ".join(label(r) for r in reports),
            "|---|%s|" % "---|" * len(reports),
        ]
        for name in templates:
            rows = [r["accuracy"]["by_template"].get(name) for r in reports]
            lines.append("| %s | %s |" % (name, " | ".join(cell(row) for row in rows)))
    lines += ["", "## 错误原因（按页）", "", "| 集合 | 后端 | 原因 | 页数 |", "|---|---|---|---|"]
    for report in reports:
        for why, count in report["wrong_causes"].items():
            lines.append("| %s | %s | %s | %d |" % (label(report), report["backend"], why, count))
    return "\n".join(lines) + "\n"


def load_reports(folder):
    """Every finished run in a results directory, in the order of the sets, paddle first."""
    reports = []
    for path in sorted(Path(folder).glob("live_*.json")):
        with open(path, encoding="utf8") as handle:
            report = json.load(handle)
        if isinstance(report, dict) and "accuracy" in report:
            report["_path"] = path.name
            reports.append(report)
    order = {name: index for index, name in enumerate(SETS)}
    return sorted(reports, key=lambda r: (order.get(r["set"], 99), r["backend"] != "paddle", r["backend"], label(r)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", action="append", required=True, choices=SETS, help="样本集，可重复")
    parser.add_argument("--backend", default="paddle", help="OCR 后端（默认 paddle）")
    parser.add_argument("--device", default=None, choices=("cpu", "mps"))
    parser.add_argument("--threads", type=int, default=2, help="模型线程数（默认 2）")
    parser.add_argument("--tag", default="", help="输出文件名追加的标记，例如 vision")
    parser.add_argument("--out", default=str(RESULTS), help="输出目录（默认 local/equations/results）")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 页")
    parser.add_argument("--warmup", type=int, default=3, help="预热帧数（第一张图重复送入）")
    parser.add_argument("--no-oracle", dest="oracle", action="store_false", help="不读干净行图")
    parser.add_argument(
        "--margin", type=float, default=None,
        help="识别前把行图留白补到多少个字高（默认 0，即定位器的行图原样；paddle 上 0.5 在 probe/bench 上量到提升）",
    )
    args = parser.parse_args()
    args.tag = args.tag.strip("_")
    out = Path(args.out)
    cv2.setNumThreads(args.threads)
    out.mkdir(parents=True, exist_ok=True)
    for name in args.set:
        report = run_set(name, args)
        path = out / ("live_%s%s.json" % (name, "_" + args.tag if args.tag else ""))
        path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf8")
        accuracy, latency = report["accuracy"], report["latency_ms"]
        print(
            "%s: solved %s; lines located %s; line exact %s; total ms %s; fps %.1f; load %s"
            % (
                label(report),
                pct(accuracy["solved"], accuracy["pages"]),
                pct(accuracy["pages_located"], accuracy["pages"]),
                pct(accuracy["line_exact"], accuracy["lines"]),
                ms_text(latency["total"]),
                report["fps"],
                report["load_average"],
            ),
            flush=True,
        )
        if report["oracle"]:
            print(
                "  oracle (clean crops, same process): %s; gap %s"
                % (pct(report["oracle"]["solved"], report["oracle"]["pages"]), report["gap"]),
                flush=True,
            )
    table = markdown(load_reports(out))
    (out / "live_table.md").write_text(table, encoding="utf8")
    print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
