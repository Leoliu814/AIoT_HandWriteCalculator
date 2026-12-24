"""Handwritten formula recognition: PaddleOCR's PP-FormulaNet_plus-S, read as LaTeX.

backend_paddle was chosen on pages built from MNIST and EMNIST glyphs. Real handwriting is a
different matter: a text recogniser flattens what is written above the line (x² comes out as x2,
4³ as 43), drops decimal points and cannot read a cursive f. PaddleOCR's formula model
PP-FormulaNet_plus-S (open source, Apache-2.0, trained on handwritten formulas) reads a line as
LaTeX: x^{2}+3x-5=7, 4^{3}+16\\times5-8=, f(7)=. On the first real test page it read 5 of 6 lines
exactly, against 1 of 6 for backend_paddle. It reports no confidence, so every line scores 1.0
and is flagged ``noscore``. A long line that it reads as "=" and a digit is read again at its
end (tail_crop): shrunk to the model's canvas, the end of such a line is small, and the model
now and then read a digit after a final "=".

Venv: ``.venv-eq-paddle`` (paddlepaddle, paddleocr, tokenizers < 1, ftfy). PaddleOCR downloads the
weights the first time (251 MB, to ~/.paddlex/official_models/PP-FormulaNet_plus-S); the directory
named by ``PAPERMIND_FORMULA_MODEL`` is used instead when it is set.

A camera crop is made paper-like first (enhance): the light falloff and shadows are divided out
and the paper is stretched to near white, which is what the model normalises for.
"""

import importlib.util
import json
import os
import re
import time
from pathlib import Path

import cv2
import numpy as np

from .decoding import latex_to_ascii
from .ocr import LineOCR, OCRResult

DEFAULT_MODEL = "PP-FormulaNet_plus-S"
MODEL_HOME = Path(os.environ.get("PAPERMIND_FORMULA_MODEL") or Path.home() / ".paddlex" / "official_models")
PAPER = 255.0  # where the paper is put, on the 0..255 scale: the model reads white paper best
# What the LaTeX may use; anything else (\\sqrt, \\pm, a subscript, …) is not a line we can solve.
KNOWN = set("0123456789xfy()+-*/=.^,")
TAIL = re.compile(r"=(\d{1,2})$")  # a line as read: "=" at the end, then a digit or two
LONG = 5.0  # width / height from which the end of a line comes out small on the model's canvas
TAIL_NOTE = "行尾 = 后面多读的数字已去掉（放大重读了行的右半边）"


def model_dir(name):
    """Directory holding inference.json, inference.pdiparams and inference.yml of the model."""
    path = Path(name)
    if not path.is_dir():
        path = MODEL_HOME / name
    if not (path / "inference.pdiparams").exists():
        raise ImportError("找不到手写公式模型：%s（第一次使用会自动下载，或设置 PAPERMIND_FORMULA_MODEL）" % path)
    return path


def enhance(gray, flat=True, stretch=True, paper=PAPER):
    """A line crop as the model likes it: even paper, the ink as dark as the camera allows.

    Dividing by a blurred copy takes out light falloff and shadows; the stretch puts the paper
    at `paper` without touching black. Dark or uneven camera frames gain most, a scan is barely
    changed.
    """
    image = gray.astype(np.float32)
    height, width = image.shape
    if flat and min(height, width) >= 32:
        small = cv2.resize(image, (max(1, width // 16), max(1, height // 16)), interpolation=cv2.INTER_AREA)
        background = cv2.GaussianBlur(small, (0, 0), 2.0)
        background = cv2.resize(background, (width, height), interpolation=cv2.INTER_LINEAR)
        image = image / np.maximum(background, 20.0) * paper
    if stretch:
        level = float(np.percentile(image, 90))
        if 40.0 < level < paper:
            image = image * (paper / level)
    return np.clip(image, 0, 255).astype(np.uint8)


def _gray(image):
    image = np.asarray(image)
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.ascontiguousarray(image, dtype=np.uint8)


def tail_crop(gray):
    """The right half of a long line, cut in a blank column when the middle of the line has one.

    A long line is shrunk to the width of the model's canvas (384 pixels): on the test page's
    4^3+16*5-8= the end of the line is three times smaller there than it is in the right half of
    the line, and the model now and then read a digit after the "=" (=7 in 4 frames of 24, =1 in
    2), which turns a right answer into a "wrong" one. Read on its own, the right half is large on
    the canvas. None for a line that is not long.
    """
    height, width = gray.shape
    if width < LONG * height:
        return None
    level = float(np.percentile(gray, 90))
    filled = (gray < level * 0.75).any(axis=0)
    best, start = None, None
    for x, value in enumerate(filled):
        if not value and start is None:
            start = x
        elif value and start is not None:
            if 0.42 * width <= (start + x) / 2.0 <= 0.6 * width and (best is None or x - start > best[1] - best[0]):
                best = (start, x)
            start = None
    cut = (best[0] + best[1]) // 2 if best else width // 2
    return np.ascontiguousarray(gray[:, cut:])


def to_line(latex):
    """The LaTeX of the model as a line of the project's grammar: x^{2} -> x^2, \\times -> *,
    \\frac{a}{b} -> (a)/(b). "" when it uses anything outside equations in one variable."""
    text = latex_to_ascii(latex or "").replace(" ", "")
    if not text or "\\" in text or not set(text) <= KNOWN:
        return ""
    return text


class FormulaOCR(LineOCR):
    """PP-FormulaNet_plus-S: a line crop in, LaTeX out.

    model: a PaddleOCR formula model (the default is the one trained on handwriting); device:
    cpu here; threads: CPU threads (2 by default); pad: white margin around the crop in ink
    heights; flat and stretch: the enhance() steps on the crop. The stretch (paper to white) is
    on: on camera-like frames it read 23 of 32 problem instances against 19 without; flattening
    the crop again is off, it cost 6 (the page was flattened before the lines were located).
    """

    name = "formula"

    def __init__(self, model=DEFAULT_MODEL, device="cpu", threads=2, pad=0.5, flat=False, stretch=True, **_):
        self.model, self.device = model, device
        self.threads, self.pad = max(1, int(threads)), float(pad)
        self.flat, self.stretch = bool(flat), bool(stretch)
        if importlib.util.find_spec("paddleocr") is None:
            raise ImportError("缺少 paddleocr：请用 .venv-eq-paddle/bin/python 并安装 tokenizers<1、ftfy")
        self._loaded = None

    def _load(self):
        if self._loaded is None:
            os.environ.setdefault("OMP_NUM_THREADS", str(self.threads))
            os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
            from paddleocr import FormulaRecognition

            self._loaded = FormulaRecognition(model_name=self.model, device=self.device)
        return self._loaded

    def _prepare(self, gray):
        image = enhance(gray, self.flat, self.stretch) if (self.flat or self.stretch) else gray
        if self.pad > 0:
            margin = int(self.pad * image.shape[0])
            image = cv2.copyMakeBorder(
                image, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=(255, 255, 255)
            )
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def _read(item):
        data = item.json if hasattr(item, "json") else item
        if isinstance(data, dict) and "res" in data:
            data = data["res"]
        if isinstance(data, (bytes, bytearray)):
            data = json.loads(data.decode("utf8"))
        return str(data.get("rec_formula") or "")

    def read_lines(self, lines):
        """Several lines in one call, in order."""
        keep = [(position, line) for position, line in enumerate(lines) if line is not None and getattr(line, "size", 0)]
        crops = [self._prepare(_gray(line)) for _, line in keep]
        results = [OCRResult() for _ in lines]
        kept = {position for position, _ in keep}
        if not crops:
            return results
        model = self._load()
        started = time.perf_counter()
        outputs = list(model.predict(input=crops))
        took = (time.perf_counter() - started) * 1000
        tails = {}  # position in lines: the right half of a line that read as "=" and a digit
        for index, (position, line) in enumerate(keep):
            latex = self._read(outputs[index])
            text = to_line(latex)
            results[position] = OCRResult(text, 1.0 if text else 0.0, 0.0, raw=latex, noscore=True)
            if TAIL.search(text):
                part = tail_crop(_gray(line))
                if part is not None:
                    tails[position] = self._prepare(part)
        if tails:
            # The end of the line, read large. A bare "=" there: the digit was never written.
            started_tail = time.perf_counter()
            for position, item in zip(tails, model.predict(input=list(tails.values()))):
                latex = self._read(item)
                results[position]["tail"] = latex
                if to_line(latex).endswith("="):
                    results[position].update(text=TAIL.sub("=", results[position]["text"]), repaired=True, note=TAIL_NOTE)
            took += (time.perf_counter() - started_tail) * 1000
        for position in kept:
            results[position]["ms"] = took / len(kept)
        return results

    def _recognize(self, line_img):
        result = self.read_lines([line_img])[0]
        extra = {key: result[key] for key in ("raw", "noscore", "tail", "note") if key in result}
        return result["text"], result["score"], extra

    def close(self):
        self._loaded = None

    def describe(self):
        return "formula（%s，%d 线程，手写公式）" % (self.model, self.threads)
