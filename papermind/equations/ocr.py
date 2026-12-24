"""Line OCR interface for handwritten equations, a lazy backend registry and a mock.

A backend is a module ``papermind.equations.backend_<name>`` exposing a ``LineOCR``
subclass (any class name). Registering one is a single line in ``BACKENDS``.
"""

import importlib
import inspect
import json
import time
from pathlib import Path

import cv2
import numpy as np

# name -> "module" or "module:Class". Dictionary order is the priority of "auto": the real
# default backend comes first.
BACKENDS = {
    "formula": "papermind.equations.backend_formula",
    "paddle": "papermind.equations.backend_paddle",
    "p2t": "papermind.equations.backend_p2t",
    "vision": "papermind.equations.backend_vision",
    # Test-only: nearest ground-truth crop of a manifest. Keeps line location honest.
    "mock": "papermind.equations.ocr:NearestCropOCR",
}
AUTO = ("formula", "paddle", "p2t", "vision")  # the handwritten-formula model first
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "local" / "equations" / "probe" / "manifest.json"
# Paper margin around a line crop, in ink heights, that a recogniser wants on top of what it
# adds itself; EquationReader extends the locator's crops (margin 0.22) to it with flat paper
# colour (pad_crop). PP-OCRv5 mobile is resized to a height of 48 pixels whatever the crop, so a
# wider margin puts smaller glyphs on its canvas. Measured with the real backend, margin 0.22
# -> 0.5: dev sets (probe + bench, 1050 pages) +72 solved, -39, net +33; held-out sets with
# curved brackets, probe2 +12/-9 and bench2 +33/-23, net +13. Enabled by default.
# The formula model adds its own white margin (backend_formula.FormulaOCR.pad).
MARGINS = {"paddle": 0.5, "formula": 0.0}


class OCRResult(dict):
    """One recognised line: text, score (0..1), ms, and optional probs/alphabet."""

    def __init__(self, text="", score=0.0, ms=0.0, **extra):
        super().__init__(text=str(text or ""), score=round(float(score), 4), ms=round(float(ms), 2))
        super().update(extra)

    def __getattr__(self, key):
        if key.startswith("__"):
            raise AttributeError(key)
        return self.get(key)


class LineOCR:
    """A text-line recogniser. Backends implement ``read_line`` or ``_recognize``."""

    name = "base"

    def _recognize(self, line_img):
        """Return (text, score, extra_dict) for one grayscale line crop."""
        raise NotImplementedError

    def read_line(self, line_img):
        """Recognise one line crop. Empty pixels give an empty result, never an error."""
        if line_img is None or getattr(line_img, "size", 0) == 0:
            return OCRResult()
        start = time.perf_counter()
        text, score, extra = self._recognize(line_img)
        return OCRResult(text, score, (time.perf_counter() - start) * 1000, **(extra or {}))

    def read_lines(self, lines):
        """Recognise several lines in order. Backends may override this to batch."""
        return [self.read_line(line) for line in lines]

    def close(self):
        """Release models or devices."""

    def describe(self):
        return self.name


def _backend_class(module):
    named = getattr(module, "LineOCR", None)
    if inspect.isclass(named) and issubclass(named, LineOCR) and named is not LineOCR:
        return named
    for value in vars(module).values():
        if inspect.isclass(value) and issubclass(value, LineOCR) and value is not LineOCR:
            if value.__module__ == module.__name__:
                return value
    raise ImportError("%s 没有定义 LineOCR 子类" % module.__name__)


def _accepted(function):
    params = inspect.signature(function).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return None
    return {name for name, p in params.items() if p.kind != inspect.Parameter.VAR_POSITIONAL}


def make_ocr(name="auto", **kwargs):
    """Build a backend by name. "auto" takes the first real backend that can be loaded, the
    handwritten-formula model first (backend_formula): that is the default wherever its venv is
    used; paddle comes next.

    ``name`` may carry an argument after a colon (the mock takes a manifest path).
    Keyword arguments such as ``device`` go to the backend constructor when it
    accepts them. Raises ImportError with a helpful message when nothing is usable.
    """
    name = (name or "auto").strip()
    if name == "auto":
        failures = []
        for candidate in AUTO:
            try:
                return make_ocr(candidate, **kwargs)
            except (ImportError, OSError) as exc:
                failures.append(str(exc))
        raise ImportError(
            "没有可用的 OCR 后端。%s。请安装其中一个后端的依赖和模型，"
            "或用 --backend mock 仅测试定位" % "；".join(failures)
        )
    spec, _, arg = name.partition(":")
    if spec not in BACKENDS:
        raise ImportError(
            "未知的 OCR 后端 %r，可选：%s" % (spec, "、".join(["auto"] + list(BACKENDS)))
        )
    module_path, _, class_name = BACKENDS[spec].partition(":")
    label = "后端 %s（%s）" % (spec, module_path)
    try:
        module = importlib.import_module(module_path)
        cls = getattr(module, class_name) if class_name else _backend_class(module)
    except ImportError as exc:
        raise ImportError("%s 不可用，缺少依赖或模块：%s" % (label, exc)) from exc
    except AttributeError:
        raise ImportError("%s 里没有类 %s" % (module_path, class_name)) from None
    accepted = _accepted(cls.__init__)

    def wanted(item):
        key, value = item
        return value is not None and (accepted is None or key in accepted)

    options = dict(filter(wanted, kwargs.items()))
    try:
        ocr = cls(*(arg,) if arg else (), **options)
    except (ImportError, OSError) as exc:
        raise ImportError("%s 不可用，模型或依赖（%s）" % (label, exc)) from exc
    ocr.name = spec
    return ocr


def list_backends():
    """Registered backend names; the first ones are tried by "auto" in this order."""
    return list(BACKENDS)


# ------------------------------------------------------------------ mock backend
SHAPE = (32, 256)
SCALES = (0.985, 1.0, 1.015)


def _canonical(img):
    """Tight ink box plus a margin proportional to the ink height, or None when blank."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = gray.astype(np.float32)
    border = np.concatenate((g[0], g[-1], g[:, 0], g[:, -1]))
    background = float(np.median(border))
    ys, xs = np.nonzero(g < background - 60)
    if len(xs) < 8:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    m = round(0.27 * (y1 - y0))
    sub = g[max(0, y0 - m) : y1 + m, max(0, x0 - m) : x1 + m]
    return sub if sub.size and min(sub.shape) >= 4 else None


def _feature(sub, scale=1.0):
    """Normalised correlation feature: blurred 32x256, zero mean, unit length."""
    rows, cols = SHAPE
    width = max(16, round(cols * scale))
    f = cv2.resize(sub, (width, rows), interpolation=cv2.INTER_AREA)
    if width >= cols:
        f = f[:, (width - cols) // 2 : (width - cols) // 2 + cols]
    else:
        pad = cols - width
        f = cv2.copyMakeBorder(f, 0, 0, pad // 2, pad - pad // 2, cv2.BORDER_REPLICATE)
    f = cv2.GaussianBlur(f, (0, 0), 1.5)
    f = f - f.mean()
    norm = float(np.linalg.norm(f))
    return (f / norm).ravel() if norm > 1e-6 else None


def crop_similarity(image, reference):
    """Normalised correlation of two line crops after the tight-ink normalisation.

    0.0 when either crop is blank. Used by the tests to compare a located line with
    its ground-truth crop; the mock reads the nearest reference by the same measure.
    """
    a, b = _canonical(image), _canonical(reference)
    if a is None or b is None:
        return 0.0
    fb = _feature(b)
    if fb is None:
        return 0.0
    return max(float(_feature(a, scale) @ fb) for scale in SCALES)


def pad_crop(image, fraction):
    """A line crop extended with flat paper colour until its ink has a margin of
    fraction * ink height on every side. Crops that have it already, or no ink, come
    back as they are."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    g = gray.astype(np.float32)
    border = np.concatenate((g[0], g[-1], g[:, 0], g[:, -1]))
    paper = float(np.median(border))
    ys, xs = np.nonzero(g < paper - 60)
    if fraction <= 0 or len(xs) < 8:
        return image
    need = int(round(fraction * (ys.max() - ys.min() + 1)))
    add = (
        max(0, need - int(ys.min())),
        max(0, need - int(gray.shape[0] - 1 - ys.max())),
        max(0, need - int(xs.min())),
        max(0, need - int(gray.shape[1] - 1 - xs.max())),
    )
    if not any(add):
        return image
    return cv2.copyMakeBorder(image, *add, cv2.BORDER_CONSTANT, value=int(paper))


def _load_manifest(manifest):
    if isinstance(manifest, dict):
        return manifest, Path(".")
    path = Path(manifest)
    if path.is_dir():
        path = path / "manifest.json"
    with open(path, encoding="utf8") as handle:
        return json.load(handle), path.parent


class NearestCropOCR(LineOCR):
    """Mock recogniser: the ground-truth crop most similar to the line image.

    Similarity is the normalised correlation of blurred 32x256 thumbnails after a
    tight-ink normalisation, tolerating about one percent of scale. A line that
    is cut, merged with another or not text at all reads as empty below the
    threshold, so a wrong crop yields wrong or empty text instead of the truth.
    """

    name = "mock"

    def __init__(self, manifest=None, threshold=0.75):
        data, base = _load_manifest(manifest or DEFAULT_MANIFEST)
        texts, rows = [], []
        for sample in data["samples"]:
            for crop, text in zip(sample["crops"], sample["lines"]):
                image = cv2.imread(str(base / crop), cv2.IMREAD_GRAYSCALE)
                sub = _canonical(image)
                if sub is None:
                    continue
                texts.append(text)
                for scale in SCALES:
                    rows.append(_feature(sub, scale))
        if not texts:
            raise ImportError("manifest 里没有可用的行图：%s" % base)
        self.bank = np.float32(rows)
        self.texts = texts
        self.threshold = float(threshold)
        self.source = str(base)
        self.count = len(texts)

    def _recognize(self, line_img):
        sub = _canonical(line_img)
        if sub is None:
            return "", 0.0, {}
        q = _feature(sub)
        if q is None:
            return "", 0.0, {}
        scores = (self.bank @ q).reshape(-1, len(SCALES)).max(1)
        best = int(scores.argmax())
        if scores[best] < self.threshold:
            return "", float(scores[best]), {}
        return self.texts[best], float(scores[best]), {}

    def describe(self):
        return "mock（%d 张基准行图，%s）" % (self.count, self.source)
