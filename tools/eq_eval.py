"""Offline evaluation of the equation decoders on everything the scouts saved. No model is loaded.

    .venv/bin/python -I tools/eq_eval.py [--repeat 3] [--set probe|bench]
                                      [--dump "LABEL=path.npz"] [--tag _bench]

Stages, per model: raw top-1 -> text repair -> grammar-constrained CTC (CTC models) or n-best
choice (Apple Vision) -> page consistency (decoding.choose_page). For every stage and all crops
with a truth: line exact rate after grammar.normalize of both sides, valid-text rate, solution
accuracy (the decoded lines of a page go to solver.solve_page and the result is compared with the
manifest's answer; overall, by kind, by template), every wrong solution, and the time the decoding
takes per crop. Plus a cross-model agreement table and sensitivity sweeps.

Writes local/equations/results/decoding_summary.json and decoding_table.md.
Run it with -I: the inputs are data files and are only read as data (np.load without pickle).
"""

import argparse
import collections
import difflib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from papermind.equations import decoding  # noqa: E402
from papermind.equations.decoding import (  # noqa: E402
    choose_page,
    latex_to_ascii,
    pick_candidate,
    read_probs,
    repair_text,
)
from papermind.equations.grammar import normalize, valid_text  # noqa: E402
from papermind.equations.solver import solve_page  # noqa: E402

LOCAL = ROOT / "local" / "equations"
BAKEOFF = LOCAL / "bakeoff"
RESULTS = LOCAL / "results"
DUMPS = [  # label, probability dump in the scout schema
    ("PaddleOCR en", "paddle/probs_en_PP-OCRv5_mobile_rec.npz"),
    ("PaddleOCR latin", "paddle/probs_latin_PP-OCRv5_mobile_rec.npz"),
    ("EasyOCR area64_allow", "easyocr/probs_area64_allow.npz"),
]
TEXT_SOURCES = [  # label, jsonl, reader filter, variants that get all their stages elsewhere
    ("PaddleOCR en", "paddle/eval/parts/en_PP-OCRv5_mobile_rec.jsonl", None, {"binarize"}),
    ("EasyOCR", "easyocr/results_fp32.jsonl", None, {"fp32/area64_allow"}),
    ("Pix2Text", "p2t/results.jsonl", "pix2text", {"mfr-1.5/asis"}),
]
VISION_ROWS = "p2t/results.jsonl"
VISION_PASSES = [  # label, first pass (no language correction), second pass (language correction)
    ("Apple Vision pad", "rev3/nolc/pad", "rev3/lc/pad"),  # the scout's best first pass
    ("Apple Vision 2x", "rev3/nolc/x2", "rev3/lc/x2"),
]
PADDLE, PIX2TEXT, VISION_NAME, LATIN = "PaddleOCR en", "Pix2Text", "Apple Vision", "PaddleOCR latin"


# ------------------------------------------------------------------ data
def load_pages(name="probe"):
    """({id: sample}, {(id, crop): truth line}) of one manifest. Probe and bench reuse their ids,
    so they are never merged."""
    with open(LOCAL / name / "manifest.json", encoding="utf8") as handle:
        samples = {sample["id"]: sample for sample in json.load(handle)["samples"]}
    truths = {
        (sample_id, index): truth
        for sample_id, sample in samples.items()
        for index, truth in enumerate(sample["lines"])
    }
    return samples, truths


def jsonl(path):
    with open(path, encoding="utf8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def group(rows, field):
    out = collections.defaultdict(list)
    for row in rows:
        out[row[field]].append(row)
    return out


def load_dump(path):
    """({(id, crop): probs}, alphabet, blank index, {(id, crop): raw text}) of a scout's dump."""
    with np.load(path, allow_pickle=False) as dump:
        alphabet = [str(char) for char in dump["alphabet"]]
        blank = int(np.asarray(dump["blank_index"]).reshape(-1)[0])
        members = [str(key) for key in dump["keys"]]  # "s0000_1"
        keys = [(key[:-2], int(key[-1])) for key in members]
        texts = [str(text) for text in dump["text"]]
        probs = {key: np.array(dump[member]) for key, member in zip(keys, members)}
    return probs, alphabet, blank, dict(zip(keys, texts))


def timed(call, *args):
    """(result, milliseconds) of one call."""
    start = time.perf_counter()
    return call(*args), (time.perf_counter() - start) * 1000


def ms_summary(values):
    if not values:
        return None
    values = sorted(values)
    return {
        "n": len(values),
        "mean": round(sum(values) / len(values), 2),
        "median": round(values[len(values) // 2], 2),
        "p95": round(values[min(len(values) - 1, int(len(values) * 0.95))], 2),
    }


# ------------------------------------------------------------------ scoring
def normalized(raw):
    """{key: normalized text} of {key: raw string}."""
    return {key: normalize(text) for key, text in raw.items()}


def texts_of(results):
    """{key: text} of {key: decoding result}."""
    return {key: value["text"] for key, value in results.items()}


def solved(page, answer):
    """(does the page give the manifest's answer, what it gave)."""
    solution = page.get("solution") or {}
    if page["issue"] or not solution:
        return False, page["issue"] or "无解"
    if answer.startswith("x="):
        got = "x=" + str(solution["x"]) if "x" in solution else json.dumps(solution, sort_keys=True)
    elif answer in ("infinite", "none"):
        got = next(
            (key for key in ("infinite", "none") if solution.get(key)), json.dumps(solution, sort_keys=True)
        )
    elif page["kind"] == "function":
        got = str(solution.get("value", ""))
    else:
        got = str(solution.get("result", ""))
        if solution.get("correct") is False:
            return False, got + "（等式不成立）"
    return got == answer, got


def assess(texts, truths, samples, times=None):
    """Metrics of one stage; texts maps (id, crop) -> decoded line, "" when nothing was read."""
    out = {
        "crops": 0, "exact": 0, "valid": 0, "pages": 0, "solved": 0, "wrong": [],
        "by_kind": {}, "by_template": {},
    }
    for key, truth in truths.items():
        if key in texts:
            out["crops"] += 1
            out["exact"] += texts[key] == normalize(truth)
            out["valid"] += bool(valid_text(texts[key]))
    for sample_id, sample in samples.items():
        keys = [(sample_id, index) for index in range(len(sample["crops"]))]
        if not all(key in texts for key in keys):
            continue
        lines = [texts[key] for key in keys]
        ok, got = solved(solve_page(lines), sample["answer"])
        out["pages"] += 1
        out["solved"] += ok
        for group_name, name in (("kind", sample["kind"]), ("template", sample["template"])):
            cell = out["by_" + group_name].setdefault(name, [0, 0])
            cell[0] += ok
            cell[1] += 1
        if not ok:
            out["wrong"].append(dict(
                id=sample_id, template=sample["template"], truth=sample["lines"], decoded=lines, got=got,
                answer=sample["answer"],
            ))
    if times:
        out["ms"] = ms_summary(times)
    return out


def rate(cell):
    return {"solved": cell[0], "pages": cell[1], "accuracy": round(cell[0] / cell[1], 4) if cell[1] else None}


def finish(stage):
    """Percentages, sorted breakdowns and the causes of the wrong pages."""
    for name, field in (("line_exact", "exact"), ("valid_text", "valid"), ("solution_accuracy", "solved")):
        whole = stage["crops"] if name != "solution_accuracy" else stage["pages"]
        stage[name] = round(stage[field] / whole, 4) if whole else None
    templates = stage["by_template"]
    stage["by_kind"] = {name: rate(cell) for name, cell in sorted(stage["by_kind"].items())}
    stage["by_template"] = {name: rate(cell) for name, cell in sorted(templates.items())}
    stage["weakest_templates"] = sorted(
        (dict(template=name, **rate(cell)) for name, cell in templates.items()),
        key=lambda cell: (cell["accuracy"], -cell["pages"]),
    )[:3]
    stage["wrong_causes"] = dict(collections.Counter(cause(wrong) for wrong in stage["wrong"]).most_common())
    return stage


def cause(wrong):
    """Why a page went wrong, from the edits between its true and decoded lines."""
    ops = []
    for truth, text in zip(wrong["truth"], wrong["decoded"]):
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, truth, text, autojunk=False).get_opcodes():
            if tag != "equal":
                ops.append("%s→%s" % (truth[i1:i2] or "∅", text[j1:j2] or "∅"))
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
    return "数字读错"


def pct(part, whole):
    return "%d/%d %.1f%%" % (part, whole, 100.0 * part / whole) if whole else "–"


def weakest(stage):
    templates = stage["weakest_templates"]
    return "；".join("%s %d/%d" % (cell["template"], cell["solved"], cell["pages"]) for cell in templates)


def ms_text(stage):
    ms = stage.get("ms")
    return "%.1f / %.1f" % (ms["median"], ms["p95"]) if ms else "–"


# ------------------------------------------------------------------ stages
def ctc_stages(label, path, truths, samples, repeat):
    """Raw -> text repair -> constrained CTC -> + page consistency, for one probability dump."""
    probs, alphabet, blank, raw = load_dump(path)
    stages = {}
    stages[label + " · raw top-1"] = finish(assess(normalized(raw), truths, samples))
    fixed, times = {}, []
    for key, text in raw.items():
        fixed[key], ms = timed(repair_text, text)
        times.append(ms)
    stages[label + " · text repair"] = finish(assess(texts_of(fixed), truths, samples, times))
    best = None
    for _ in range(repeat):
        results, times = {}, []
        for key in probs:
            results[key], ms = timed(read_probs, probs[key], alphabet, blank)
            times.append(ms)
        if best is None or sum(times) < sum(best[1]):
            best = (results, times)
    results, times = best
    stages[label + " · constrained CTC"] = finish(assess(texts_of(results), truths, samples, times))
    final, changed = {}, 0
    for sample_id, sample in samples.items():
        keys = [(sample_id, index) for index in range(len(sample["crops"]))]
        if all(key in results for key in keys):
            chosen = choose_page([dict(results[key]) for key in keys])
            changed += any(value.get("page") for value in chosen)
            final.update(zip(keys, (value["text"] for value in chosen)))
    stage = finish(assess(final, truths, samples, times))
    stage["pages_changed"] = changed
    stages[label + " · + page consistency"] = stage
    return stages, {"probs": probs, "alphabet": alphabet, "blank": blank, "final": final}


def text_stages(label, raw, truths, samples, latex=False):
    """Raw -> (+ LaTeX to ASCII) -> text repair for the other preprocessing variants."""
    ascii_text = {key: latex_to_ascii(text) if latex else text for key, text in raw.items()}
    out = {label + " · raw top-1": finish(assess(normalized(ascii_text), truths, samples))}
    times = []
    for key, text in ascii_text.items():
        ascii_text[key], ms = timed(repair_text, text)
        times.append(ms)
    out[label + " · text repair"] = finish(assess(texts_of(ascii_text), truths, samples, times))
    for stage in out.values():
        stage["wrong_pages"] = len(stage.pop("wrong"))
    return out


def vision_stages(rows, truths, samples, label, first_variant, second_variant):
    """The two-pass strategy on saved strings: pass 1 without, pass 2 with language correction."""
    strings = {
        variant: {
            (row["id"], row["crop"]): [text for text, _ in row.get("candidates", [])]
            for row in rows
            if row["variant"] == variant
        }
        for variant in (first_variant, second_variant)
    }
    first, second = strings[first_variant], strings[second_variant]
    top = {key: candidates[0] if candidates else "" for key, candidates in first.items()}
    alternatives = {key: second.get(key, []) for key in top}
    name = label + "（%s）" % first_variant
    out = {name + " · raw top-1 (pass 1)": finish(assess(normalized(top), truths, samples))}
    one, times = {}, []
    for key, text in top.items():
        one[key], ms = timed(repair_text, text)
        times.append(ms)
    out[name + " · text repair (pass 1 only)"] = finish(assess(texts_of(one), truths, samples, times))
    two, times, again = {}, [], 0
    for key, text in top.items():
        start = time.perf_counter()
        fixed = one[key]
        if not text or (fixed["text"] and not fixed["edits"]) or not alternatives[key]:
            two[key] = fixed["text"]
        else:
            again += 1
            two[key] = pick_candidate(alternatives[key] + [text])["text"]
        times.append((time.perf_counter() - start) * 1000)
    stage = finish(assess(two, truths, samples, times))
    stage["second_pass_share"] = round(again / max(1, len(top)), 4)
    stage["recognition_ms"] = ms_summary([row["ms"] for row in rows if row["variant"] == first_variant])
    out[name + " · two passes + n-best choice"] = stage
    # ceiling of the strategy: the first candidate of either pass that repairs to the truth
    def first_hit(key, candidates):
        readings = (repair_text(candidate)["text"] for candidate in alternatives[key] + candidates)
        return next((text for text in readings if text == normalize(truths[key])), "")

    oracle = {key: first_hit(key, candidates) for key, candidates in first.items() if key in truths}
    out[name + " · ceiling: some candidate repairs to the truth"] = finish(assess(oracle, truths, samples))
    return out, two


def pix2text_stages(truths, samples):
    """Raw LaTeX -> LaTeX to ASCII -> + text repair, for the crop fed as-is."""
    saved = jsonl(BAKEOFF / "p2t" / "results.jsonl")
    rows = [row for row in saved if (row.get("reader"), row.get("variant")) == ("pix2text", "mfr-1.5/asis")]
    raw = {(row["id"], row["crop"]): row["text"] for row in rows}
    out = {PIX2TEXT + " · raw LaTeX": finish(assess(normalized(raw), truths, samples))}
    ascii_text = {key: latex_to_ascii(text) for key, text in raw.items()}
    out[PIX2TEXT + " · LaTeX→ASCII"] = finish(assess(normalized(ascii_text), truths, samples))
    final, times = {}, []
    for key, text in ascii_text.items():
        final[key], ms = timed(repair_text, text)
        times.append(ms)
    stage = finish(assess(texts_of(final), truths, samples, times))
    stage["recognition_ms"] = ms_summary([row["ms"] for row in rows])
    out[PIX2TEXT + " · + text repair"] = stage
    return out, texts_of(final)


# ------------------------------------------------------------------ agreement and sensitivity
def agreement(models, truths, samples):
    """Where the models read the same normalized text, and how right each of them is there."""
    names = list(models)
    keys = sorted(set(truths).intersection(*(set(texts) for texts in models.values())))
    by_page = collections.defaultdict(list)
    for key in keys:
        by_page[key[0]].append(key)
    pages = {
        sid: keys_
        for sid, keys_ in by_page.items()
        if sid in samples and len(keys_) == len(samples[sid]["crops"])
    }
    same = lambda key: len({models[name][key] for name in names}) == 1
    agreed = {sid for sid, keys_ in pages.items() if all(same(key) for key in keys_)}
    out = {
        "models": names, "crops": len(keys), "crops_agreeing": sum(same(key) for key in keys),
        "pages": len(pages), "pages_agreeing": len(agreed),
    }
    for name in names:
        for label, ids in (("agreed", agreed), ("disagreed", set(pages) - agreed)):
            texts = {key: models[name][key] for sid in ids for key in pages[sid]}
            stage = assess(texts, truths, {sid: samples[sid] for sid in ids})
            out["%s on %s pages" % (name, label)] = rate([stage["solved"], stage["pages"]])
    majority = {}
    for key in keys:
        votes = collections.Counter(models[name][key] for name in names).most_common()
        majority[key] = votes[0][0] if votes[0][1] >= 2 else models[names[0]][key]
    stage = assess(majority, truths, samples)
    out["majority vote"] = dict(rate([stage["solved"], stage["pages"]]), line_exact=stage["exact"])
    def any_model(key):
        """The first model that read the crop right, else the first model."""
        right = (models[name][key] for name in names if models[name][key] == normalize(truths[key]))
        return next(right, models[names[0]][key])

    oracle = {key: any_model(key) for key in keys}
    stage = assess(oracle, truths, samples)
    out["oracle: any model"] = rate([stage["solved"], stage["pages"]])
    return out


def sensitivity(source, truths, samples):
    """Beam width, length prior and page margin on one CTC model (the source dict of ctc_stages)."""
    probs, alphabet, blank = source["probs"], source["alphabet"], source["blank"]
    keys = sorted(probs)
    wanted = {key: normalize(truths[key]) for key in keys}
    pages = [[(sid, index) for index in range(len(sample["crops"]))] for sid, sample in samples.items()]
    pages = [keys_ for keys_ in pages if all(key in probs for key in keys_)]

    def run(margin=decoding.PAGE_MARGIN, **options):
        results = {key: read_probs(probs[key], alphabet, blank, **options) for key in keys}
        exact = sum(results[key]["text"] == wanted[key] for key in keys)
        good = 0
        for keys_ in pages:
            chosen = choose_page([dict(results[key]) for key in keys_], margin=margin)
            good += solved(solve_page([value["text"] for value in chosen]), samples[keys_[0][0]]["answer"])[0]
        return exact, good

    sweep = {"束宽 beam": [], "长度先验 length penalty": [], "整页一致性余量 page margin": []}
    for beam in (5, 10, 30):
        exact, good = run(beam=beam)
        sweep["束宽 beam"].append(dict(setting=str(beam), exact=exact, solved=good))
    penalties = (
        ("0", 0.0), ("数字 0.05（默认）", decoding.LENGTH_PENALTY), ("全部字符 0.1", 0.1), ("全部字符 0.3", 0.3)
    )
    for label, penalty in penalties:
        exact, good = run(length_penalty=penalty)
        sweep["长度先验 length penalty"].append(dict(setting=label, exact=exact, solved=good))
    for label, margin in (("关闭（只留最优读法）", 0.0), ("2", 2.0), ("4（默认）", 4.0), ("8", 8.0)):
        exact, good = run(margin=margin)
        sweep["整页一致性余量 page margin"].append(dict(setting=label, exact=exact, solved=good))
    return {"crops": len(keys), "pages": len(pages), "rows": sweep}


# ------------------------------------------------------------------ report
HEAD = "| 模型 · 阶段 | 行完全正确 | 有效文本 | 解答正确 | 最弱的三个模板 | 解码耗时 ms（中位 / p95） |\n|---|---|---|---|---|---|"


def row(name, stage):
    return "| %s | %s | %s | %s | %s | %s |" % (
        name,
        pct(stage["exact"], stage["crops"]),
        pct(stage["valid"], stage["crops"]),
        pct(stage["solved"], stage["pages"]),
        weakest(stage),
        ms_text(stage),
    )


def markdown(report):
    stages, lines = report["stages"], []
    lines += [
        "# 方程识别解码评估（%s 集：%d 页，%d 张行图）" % (report["set"], report["pages"], report["crops"]),
        "",
        "由 `tools/eq_eval.py` 于 %s 生成，机器 1 分钟负载 %.1f；全部数字来自这一次运行。"
        % (report["generated"], report["load_average"][0]),
        "",
        "行完全正确：解码结果与真值都经 `grammar.normalize` 后相等。有效文本：`grammar.valid_text` 为真。"
        "解答正确：一页的解码行依次送入 `solver.solve_page`，结果与清单答案一致。",
        "",
        "## 各模型阶段",
        "",
        HEAD,
    ]
    lines += [row(name, stage) for name, stage in stages.items() if name in report["main_stages"]]
    if any(name not in report["main_stages"] for name in stages):
        lines += ["", "## 其他预处理变体（只有文本阶段）", "", HEAD]
        lines += [row(name, stage) for name, stage in stages.items() if name not in report["main_stages"]]
    if report["not_measured"]:
        lines += [
            "",
            "## 这一集没有的材料",
            "",
            "侦察脚本只在 probe 行图上保存了识别文本和概率；这一集只有 `--dump` 指定的模型有数字，"
            "其余模型（%s）在保留集上的表现未知。" % "、".join(report["not_measured"]),
            "",
        ]
    if report["agreement"]:
        lines += [
            "",
            "## 跨模型一致性（比较 normalize 后的文本）",
            "",
            "| 模型 | 行图一致 | 整页一致 | 一致页上的正确率 / 不一致页上的正确率 | 多数票 | 任一模型读对（上限） |",
            "|---|---|---|---|---|---|",
        ]
    for item in report["agreement"]:
        parts = []
        for name in item["models"]:
            parts += ["%s %s / %s" % (
                name,
                pct(item[name + " on agreed pages"]["solved"], item[name + " on agreed pages"]["pages"]),
                pct(item[name + " on disagreed pages"]["solved"], item[name + " on disagreed pages"]["pages"]),
            )]
        lines.append("| %s | %s | %s | %s | %s | %s |" % (
            " × ".join(item["models"]),
            pct(item["crops_agreeing"], item["crops"]),
            pct(item["pages_agreeing"], item["pages"]),
            "；".join(parts),
            pct(item["majority vote"]["solved"], item["majority vote"]["pages"]),
            pct(item["oracle: any model"]["solved"], item["oracle: any model"]["pages"]),
        ))
    if report["sensitivity"]:
        lines += ["", "## 参数敏感性（PaddleOCR en，binarize）", ""]
        for name, rows in report["sensitivity"]["rows"].items():
            lines += ["**%s**" % name, "", "| 设置 | 行完全正确 | 解答正确 |", "|---|---|---|"]
            lines += [
                "| %s | %s | %s |" % (
                    item["setting"],
                    pct(item["exact"], report["sensitivity"]["crops"]),
                    pct(item["solved"], report["sensitivity"]["pages"]),
                )
                for item in rows
            ]
            lines.append("")
    lines += ["## 最终阶段的错误解答（按原因分组）", ""]
    for name in report["final_stages"]:
        stage = stages[name]
        lines += ["### %s" % name, "", "| 原因 | 页数 |", "|---|---|"]
        lines += ["| %s | %d |" % (why, count) for why, count in stage["wrong_causes"].items()]
        lines += ["", "| 页 | 模板 | 真值 | 解码 | 答案 | 得到 | 原因 |", "|---|---|---|---|---|---|---|"]
        lines += [
            "| %s | %s | %s | %s | %s | %s | %s |" % (
                wrong["id"],
                wrong["template"],
                " ⏎ ".join(wrong["truth"]),
                " ⏎ ".join(wrong["decoded"]) or "∅",
                wrong["answer"],
                wrong["got"],
                cause(wrong),
            )
            for wrong in stage["wrong"]
        ]
        lines.append("")
    if report["missing"]:
        lines += ["## 缺少的原始材料", ""] + ["- %s" % path for path in report["missing"]]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeat", type=int, default=3, help="计时重复次数，取最快的一次")
    parser.add_argument("--dump", action="append", default=[], metavar="LABEL=PATH", help="额外的概率文件（侦察脚本的格式）")
    parser.add_argument("--set", default="probe", choices=("probe", "bench"), help="要评估的样本集（默认 probe）")
    parser.add_argument("--tag", default="", help="输出文件名追加的标记，例如 _bench")
    args = parser.parse_args()
    samples, truths = load_pages(args.set)
    stages, final, sources, missing = {}, {}, {}, []
    # the scouts' dumps are of the probe crops; another set only has what --dump names
    dumps = [(label, BAKEOFF / name) for label, name in (DUMPS if args.set == "probe" else ())]
    dumps += [(label, Path(path)) for label, path in (item.split("=", 1) for item in args.dump)]
    for label, path in dumps:
        if not path.exists():
            missing.append(str(path))
            continue
        new, sources[label] = ctc_stages(label, path, truths, samples, args.repeat)
        stages.update(new)
        final[label] = sources[label]["final"]
    if LATIN in sources:
        final[LATIN] = sources[LATIN]["final"]
    p2t = BAKEOFF / VISION_ROWS
    if args.set != "probe":
        pass  # the scouts saved their strings only for the probe crops
    elif not p2t.exists():
        missing.append(str(p2t))
    else:
        vision_rows = [row for row in jsonl(p2t) if row.get("reader") == "vision" and "candidates" in row]
        for index, (label, first_variant, second_variant) in enumerate(VISION_PASSES):
            if not any(row["variant"] == first_variant for row in vision_rows):
                missing.append("%s (%s)" % (p2t, first_variant))
                continue
            new, texts = vision_stages(vision_rows, truths, samples, label, first_variant, second_variant)
            stages.update(new)
            final[VISION_NAME if index == 0 else label] = texts
        new, final[PIX2TEXT] = pix2text_stages(truths, samples)
        stages.update(new)
    main_stages = list(stages)
    for label, name, reader, skip in (TEXT_SOURCES if args.set == "probe" else ()):
        path = BAKEOFF / name
        if not path.exists():
            missing.append(str(path))
            continue
        rows = [item for item in jsonl(path) if reader is None or item.get("reader") == reader]
        for variant, variant_rows in sorted(group(rows, "variant").items()):
            if variant not in skip:
                raw = {(item["id"], item["crop"]): item["text"] for item in variant_rows}
                stage_label = "%s %s" % (label, variant)
                stages.update(text_stages(stage_label, raw, truths, samples, latex=label == PIX2TEXT))
    final_stages = [
        name
        for name in (
            PADDLE + " · + page consistency",
            LATIN + " · + page consistency",
            "EasyOCR area64_allow · + page consistency",
            VISION_PASSES[0][0] + "（%s）" % VISION_PASSES[0][1] + " · two passes + n-best choice",
            PIX2TEXT + " · + text repair",
        )
        if name in stages
    ]
    groups = [
        [PADDLE, PIX2TEXT, VISION_NAME], [PADDLE, PIX2TEXT], [PADDLE, VISION_NAME],
        [PIX2TEXT, VISION_NAME], [PADDLE, LATIN],
    ]
    agreements = [
        agreement({name: final[name] for name in names}, truths, samples)
        for names in groups
        if all(final.get(name) is not None for name in names)
    ]
    report = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "load_average": os.getloadavg(),
        "set": args.set,
        "pages": len(samples),
        "crops": len(truths),
        "stages": stages,
        "main_stages": main_stages,
        "final_stages": final_stages,
        "agreement": agreements,
        "sensitivity": sensitivity(sources[PADDLE], truths, samples) if PADDLE in sources else {},
        "missing": missing,
        # models the scouts never ran on this set: nothing to report for them, not an error
        "not_measured": [
            name for name in (LATIN, "EasyOCR", VISION_NAME, PIX2TEXT)
            if not any(label.startswith(name) for label in stages)
        ] if args.set != "probe" else [],
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, ensure_ascii=False, indent=1)
    (RESULTS / ("decoding%s_summary.json" % args.tag)).write_text(payload, encoding="utf8")
    table = markdown(report)
    (RESULTS / ("decoding%s_table.md" % args.tag)).write_text(table, encoding="utf8")
    print(table)


if __name__ == "__main__":
    main()
