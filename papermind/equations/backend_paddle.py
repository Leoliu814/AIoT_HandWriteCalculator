"""PaddleOCR recognition-only backend with grammar-constrained CTC decoding.

Venv: ``.venv-eq-paddle/bin/python`` (paddlepaddle, pyyaml, opencv, numpy).

One line crop goes through the PP-OCRv5 mobile text recogniser ``en_PP-OCRv5_mobile_rec`` with
raw ``paddle.inference`` (a single ``[1, 3, 48, W]`` tensor, no detector). It was the best model of
the bake-off: 205 of the 360 probe lines exact as raw text, 300 after constrained decoding and
the page step. Preprocessing is the scout's "binarize": Otsu threshold, then the stock PaddleX
resize (height 48, width from the aspect ratio, at least 320). The per-step softmax is decoded
with the line grammar (decoding.decode_ctc) and repaired.

Weights: ``local/equations/bakeoff/paddle/models/<name>/<name>_infer/`` (inference.json,
inference.pdiparams, inference.yml) or the directory named by ``PAPERMIND_PADDLE_MODELS``.
Paddle itself is imported at the first read, so the module can be imported anywhere.
"""

import importlib.util
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np

from .decoding import BEAM, choose_page, read_probs
from .ocr import LineOCR

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "local" / "equations" / "bakeoff" / "paddle" / "models"
DEFAULT_MODEL = "en_PP-OCRv5_mobile_rec"


def model_dir(name):
    """Directory holding inference.json, inference.pdiparams and inference.yml of one model."""
    path = Path(name)
    if not path.is_dir():
        root = Path(os.environ.get("PAPERMIND_PADDLE_MODELS") or MODELS_DIR)
        path = root / name / (name + "_infer")
    if not (path / "inference.pdiparams").exists():
        raise ImportError("找不到 PaddleOCR 识别模型：%s" % path)
    return path


def stock_resize(gray, channels=3, height=48, width=320):
    """PaddleX OCRReisizeNormImg: height -> 48, width from the aspect ratio and at least 320.

    Returns the float32 [1, C, 48, W] network input, scaled to -1..1 and zero-padded on the right.
    """
    h, w = gray.shape
    target = min(int(height * max(width / height, w / h)), 3200)
    resized = target if math.ceil(height * w / h) > target else int(math.ceil(height * w / h))
    planar = (cv2.resize(gray, (resized, height)).astype(np.float32) - 127.5) / 127.5
    out = np.zeros((channels, height, target), dtype=np.float32)
    out[:, :, :resized] = planar
    return out[None]


class Recogniser:
    """One loaded recognition model: alphabet, preprocessing, [T, C] softmax per step."""

    def __init__(self, name, threads):
        import paddle.inference as inference
        import yaml

        folder = model_dir(name)
        with open(folder / "inference.yml", encoding="utf8") as handle:
            config = yaml.safe_load(handle)
        post = config["PostProcess"]
        if post.get("name") != "CTCLabelDecode":
            raise ImportError("%s 不是 CTC 识别模型" % name)
        self.alphabet = [""] + [str(char) for char in post["character_dict"]] + [" "]
        steps = config["PreProcess"]["transform_ops"]
        shape = next(op["RecResizeImg"]["image_shape"] for op in steps if "RecResizeImg" in op)
        self.channels, self.height, self.width = (int(value) for value in shape[:3])
        engine = inference.Config(
            str(folder / "inference.json"), str(folder / "inference.pdiparams")
        )
        engine.disable_gpu()
        engine.disable_glog_info()
        engine.set_cpu_math_library_num_threads(threads)
        if hasattr(engine, "disable_mkldnn"):
            engine.disable_mkldnn()
        engine.enable_new_ir(True)
        engine.enable_new_executor()
        engine.set_optimization_level(3)
        engine.enable_memory_optim()
        self.predictor = inference.create_predictor(engine)
        self.input = self.predictor.get_input_handle(self.predictor.get_input_names()[0])
        self.output = self.predictor.get_output_handle(self.predictor.get_output_names()[0])

    def tensor(self, gray):
        """Otsu binarization, then the stock resize: the variant that scored best."""
        threshold, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)[1]
        return stock_resize(binary, self.channels, self.height, self.width)

    def run(self, tensor):
        tensor = np.ascontiguousarray(tensor, dtype=np.float32)
        self.input.reshape(tensor.shape)
        self.input.copy_from_cpu(tensor)
        self.predictor.run()
        return self.output.copy_to_cpu()[0]


def _gray(image):
    image = np.asarray(image)
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.ascontiguousarray(image, dtype=np.uint8)


class PaddleOCR(LineOCR):
    """PP-OCRv5 mobile recogniser + grammar-constrained decoding.

    model: the recogniser to load; threads: CPU threads (2 by default); page: let solve_page choose
    among the n-best readings of a page that does not solve (decoding.choose_page).
    """

    name = "paddle"

    def __init__(self, model=DEFAULT_MODEL, threads=2, beam=BEAM, page=True):
        self.model, self.folder = model, model_dir(model)
        self.threads, self.beam, self.page = max(1, int(threads)), int(beam), bool(page)
        if importlib.util.find_spec("paddle") is None:
            raise ImportError("缺少 paddlepaddle：请用 .venv-eq-paddle/bin/python")
        self._loaded = None

    def _load(self):
        """Import Paddle and create the predictor (the first read pays this)."""
        if self._loaded is None:
            os.environ.setdefault("OMP_NUM_THREADS", str(self.threads))
            self._loaded = Recogniser(self.model, self.threads)
        return self._loaded

    def probs(self, line_img):
        """Per-step probabilities of one line: (probs [T, C], alphabet); class 0 is the blank."""
        model = self._load()
        return model.run(model.tensor(_gray(line_img))), model.alphabet

    def _recognize(self, line_img):
        probs, alphabet = self.probs(line_img)
        start = time.perf_counter()
        result = read_probs(probs, alphabet, beam=self.beam)
        result["decode_ms"] = round((time.perf_counter() - start) * 1000, 2)
        return result.pop("text"), result.pop("score"), result

    def read_lines(self, lines):
        results = [self.read_line(line) for line in lines]
        return choose_page(results) if self.page else results

    def close(self):
        self._loaded = None

    def describe(self):
        return "paddle（%s，%d 线程，语法约束解码）" % (self.model, self.threads)
