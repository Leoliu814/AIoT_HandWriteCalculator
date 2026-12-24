"""Pix2Text math-formula recogniser backend: crop as-is, LaTeX to ASCII, then text repair.

Venv: ``.venv-eq-p2t/bin/python`` with ``pip install pix2text "rapidocr<3.10"`` (the pin is
needed: rapidocr 3.10 dropped a name that cnocr imports). Weights: mfr-1.5, MIT licence, about
120 MB, downloaded from Hugging Face on first use into ``~/.pix2text``.

``pix2text.latex_ocr.LatexOCR`` is the MFR model behind ``Pix2Text.recognize_formula``: a ViT
encoder and a 6-layer transformer decoder exported to ONNX. It is used directly so that no
layout-detection or text-OCR weights are downloaded. The line crop is handed over untouched:
padding and binarizing lowered its accuracy in the bake-off. Its LaTeX becomes ASCII through
decoding.latex_to_ascii and a valid line through decoding.repair_text. There is no constrained
decoding: the decoder is a transformer over 1868 tokens, not a CTC model.

pix2text is imported at the first read. Without it the constructor raises ImportError, so
ocr.make_ocr("auto") moves on to the next backend.
"""

import contextlib
import importlib.util
import io
import os
import tempfile
import warnings

import cv2
import numpy as np

from .decoding import latex_to_ascii, repair_text
from .ocr import LineOCR


class Pix2Text(LineOCR):
    """Pix2Text MFR line reader; see the module docstring.

    model_name: "mfr-1.5" (default) or "mfr"; device: "cpu" (the public weights are ONNX only);
    threads: CPU threads; max_new_tokens: bound on the generated LaTeX (64 is far more than a
    line needs).
    """

    name = "p2t"

    def __init__(self, model_name="mfr-1.5", device="cpu", threads=2, max_new_tokens=64):
        if importlib.util.find_spec("pix2text") is None:
            raise ImportError("缺少 pix2text：请用 .venv-eq-p2t/bin/python")
        self.model_name, self.device = model_name, device
        self.threads, self.max_new_tokens = max(1, int(threads)), int(max_new_tokens)
        self.ocr = None

    @staticmethod
    def _pil(image):
        from PIL import Image

        image = np.asarray(image)
        if image.ndim == 2:
            return Image.fromarray(image, "L").convert("RGB")
        return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), "RGB")

    def _load(self):
        """Import pix2text, load the model and run one warm-up inference."""
        if self.ocr is None:
            # Keep ultralytics' settings file out of ~/Library and never send a stored Hugging Face token.
            yolo = os.path.join(tempfile.gettempdir(), "pix2text-yolo-config")
            os.environ.setdefault("YOLO_CONFIG_DIR", yolo)
            os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
            os.environ["OMP_NUM_THREADS"] = str(self.threads)  # before onnxruntime / torch are imported
            warnings.filterwarnings("ignore")
            import onnxruntime as ort
            import torch
            from pix2text.latex_ocr import LatexOCR

            torch.set_num_threads(self.threads)
            options = ort.SessionOptions()
            options.intra_op_num_threads = self.threads
            options.inter_op_num_threads = 1
            self.ocr = LatexOCR(
                model_name=self.model_name,
                model_backend="onnx",
                device=self.device,
                more_model_configs={"session_options": options, "use_cache": False},
            )
            self.latex(np.full((48, 160), 255, np.uint8))
        return self.ocr

    def latex(self, line_img):
        """(LaTeX string, score) of one line; score is the geometric mean of the token probabilities."""
        ocr = self._load()
        with contextlib.redirect_stderr(io.StringIO()):  # LatexOCR.recognize prints a progress bar per call
            config = {"max_new_tokens": self.max_new_tokens}
            out = ocr.recognize(self._pil(line_img), use_post_process=True, rec_config=config)
        return str(out["text"]), float(out["score"])

    def _recognize(self, line_img):
        latex, score = self.latex(line_img)
        ascii_text = latex_to_ascii(latex)
        fixed = repair_text(ascii_text)
        extra = {
            "raw": latex,
            "ascii": ascii_text,
            "repaired": fixed["edits"] > 0,
            "edits": fixed["edits"],
            "note": fixed["note"],
        }
        return fixed["text"], round(score * fixed["score"], 4) if fixed["text"] else 0.0, extra

    def close(self):
        self.ocr = None

    def describe(self):
        return "Pix2Text（%s，LaTeX→ASCII 后修正）" % self.model_name
