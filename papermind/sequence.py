"""Template-free line recognition on stock UnitV2, in NumPy and OpenCV.
The horizontal axis is time. Convolutions are valid unless explicitly padded.
The CTC blank is token zero, and '=' is an ordinary prediction.
"""

from pathlib import Path
import numpy as np
import cv2

ALPHABET = "_0123456789+-*/="
WEIGHTS = Path(__file__).resolve().parents[1] / "models" / "line.npz"


def convolution(a, weights, bias, pool=(1, 1), pad_x=0):
    if pad_x:
        a = np.concatenate([np.zeros_like(a[:, :1]), a, np.zeros_like(a[:, :1])], axis=1)
    height, width, channels = a.shape
    outc, inc, kh, kw = weights.shape
    oh, ow = height - kh + 1, width - kw + 1
    if inc != channels or oh <= 0 or ow <= 0:
        raise ValueError("Invalid spatial dimensions")
    sy, sx, sc = a.strides
    patch = np.lib.stride_tricks.as_strided(
        a, shape=(oh, ow, kh, kw, inc), strides=(sy, sx, sy, sx, sc)
    )
    mat = np.ascontiguousarray(patch).reshape(oh * ow, -1)
    kernel = np.ascontiguousarray(weights.transpose(0, 2, 3, 1)).reshape(outc, -1)
    result = cv2.gemm(mat, kernel, 1, None, 0, flags=cv2.GEMM_2_T)
    result += bias
    if outc != len(ALPHABET):
        np.maximum(result, 0, out=result)
    result = result.reshape(oh, ow, outc)
    if pool[0] == 2:
        result = np.maximum(result[: oh // 2 * 2 : 2], result[1::2])
    if pool[1] == 2:
        result = np.maximum(result[:, : ow // 2 * 2 : 2], result[:, 1::2])
    return result


class LineNet:
    def __init__(self, path=WEIGHTS):
        with np.load(str(path), allow_pickle=False) as z:
            self.weights = [(z["w%d" % i], z["b%d" % i]) for i in range(6)]

    def logits(self, strip):
        if strip.shape[0] != 32 or not 40 <= strip.shape[1] <= 896:
            raise ValueError("Expected a 32-pixel-high strip")
        a = np.asarray(strip, dtype=np.float32)[:, :, None] / 255.0
        for i, (w, b) in enumerate(self.weights):
            pool = (2, 2) if i < 2 else ((2, 1) if i == 2 else (1, 1))
            a = convolution(a, w, b, pool=pool, pad_x=int(i == 4))
        return a[0]

    def recognize(self, strip):
        logits = self.logits(strip)
        p = np.exp((logits - logits.max(axis=1, keepdims=True)) / 1.15)
        p /= p.sum(axis=1, keepdims=True)
        idx = p.argmax(axis=1)
        preds = []
        last = 0
        for j, k in enumerate(idx):
            if k:
                score = float(p[j, k])
                # (position in strip, class, best emission score in this run)
                item = (4 * j + 14, ALPHABET[k], score)
                if last != k:
                    preds.append(item)
                elif preds[-1][2] < score:
                    preds[-1] = item
            last = k
        return preds
