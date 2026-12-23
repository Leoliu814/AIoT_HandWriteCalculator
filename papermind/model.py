"""Small ConvNet inference for the stock UnitV2 (NumPy 1.16 and cv2 3.4, no DNN)."""

from pathlib import Path
import cv2
import numpy as np

SYMBOLS = "0123456789+-*/"
DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "glyphs.npz"


def normalize(mask):
    """Foreground is 255, background 0. Preserve aspect ratio and disconnected dots."""
    dots = cv2.findNonZero((mask >= 48).astype(np.uint8))
    canvas = np.zeros((28, 28), np.uint8)
    if dots is None:
        return canvas
    x, y, w, h = cv2.boundingRect(dots)
    scale = 22.0 / max(w, h)
    tw, th = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(
        mask[y : y + h, x : x + w],
        (tw, th),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )
    ox, oy = (28 - tw) // 2, (28 - th) // 2
    canvas[oy : oy + th, ox : ox + tw] = resized
    return canvas


def _conv(a, weight, bias, pool):
    # NCHW -> small contiguous matrix of patches -> OpenCV NEON GEMM.
    n, c, h, w = a.shape
    k = weight.shape[2]
    oh, ow = h - k + 1, w - k + 1
    sn, sc, sy, sx = a.strides
    patches = np.lib.stride_tricks.as_strided(
        a, shape=(n, oh, ow, c, k, k), strides=(sn, sy, sx, sc, sy, sx)
    )
    mat = np.ascontiguousarray(patches).reshape(n * oh * ow, -1)
    out = cv2.gemm(mat, weight.reshape(len(weight), -1), 1, None, 0, flags=cv2.GEMM_2_T)
    out += bias
    np.maximum(out, 0, out=out)
    out = out.reshape(n, oh, ow, -1)
    if pool:
        out = np.maximum(out[:, ::2], out[:, 1::2])
        out = np.maximum(out[:, :, ::2], out[:, :, 1::2])
    return out.transpose(0, 3, 1, 2)


class GlyphNet:
    def __init__(self, path=DEFAULT_MODEL):
        with np.load(str(path), allow_pickle=False) as bundle:
            self.layers = [
                (bundle["w%d" % i].astype(np.float32), bundle["b%d" % i].astype(np.float32))
                for i in range(5)
            ]
        if self.layers[-1][0].shape[0] != len(SYMBOLS):
            raise ValueError("Unsupported classifier")

    def probabilities(self, images):
        if not len(images):
            return np.empty((0, len(SYMBOLS)), dtype=np.float32)
        a = np.asarray(images, dtype=np.float32).reshape(-1, 1, 28, 28) / 255.0
        for i in range(3):
            a = _conv(a, *self.layers[i], pool=i < 2)
        a = np.ascontiguousarray(a).reshape(len(a), -1)
        for i in range(3, 5):
            w, b = self.layers[i]
            a = cv2.gemm(a, w, 1, None, 0, flags=cv2.GEMM_2_T) + b
            if i == 3:
                np.maximum(a, 0, out=a)
        # Show a score for review, never treat it as a correctness guarantee.
        exp = np.exp((a - a.max(1, keepdims=True)) / 1.3)
        return exp / exp.sum(1, keepdims=True)
