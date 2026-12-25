"""Page enhancement before line location: even paper, which a camera does not give.

The line locator was tuned on clean scans. A camera frame comes with a light gradient, grey
paper and shadows, and on those a line breaks into pieces or noise passes for one. Dividing the
frame by its own light flattens the page: the light is a morphological closing on a small copy
of the frame, which is the paper without the ink.

Measured on the four test problems of local/qa/user_page/cases, each seen as a camera sees it
(the line spans about 55 % of a 1280x720 frame, then dimmed, blurred, noised and compressed),
48 frames per camera quality: frames with every line located whole went from 38 and 36 to 48
and 46 (local/qa/user_page/real_results.json), and a frame went from 2 to 3 seconds (garbage
fragments to read) to 0.3 to 0.6 s.
"""

import cv2
import numpy as np


GAIN = 2.5  # the most the light is amplified: a shadow is undone, the noise of a dark frame is not
FLAT = 6.0  # a frame whose gray values vary less than this (standard deviation) holds nothing


def flatness(gray):
    """Standard deviation of the gray values of a small copy: how little a frame varies."""
    gray = np.asarray(gray)
    if gray.ndim == 3:
        gray = gray[:, :, 0]
    height, width = gray.shape
    if height > 180 or width > 320:
        gray = cv2.resize(gray, (max(1, width // 4), max(1, height // 4)), interpolation=cv2.INTER_AREA)
    return float(np.asarray(gray, dtype=np.float32).std())


def flatten(gray, kernel=9, factor=4, floor=40.0):
    """A gray frame with its light divided out: the paper becomes white everywhere it was seen.

    kernel: the closing's size on the small copy, wider than a stroke there; factor: how much
    the copy is shrunk; floor: the darkest light allowed. The gain is capped at GAIN: on a dark,
    empty frame the light is as dark as the frame, and dividing it out would only blow up the
    noise (8 times, enough for the locator to find lines in it).
    """
    gray = np.asarray(gray)
    if gray.ndim == 3:  # a colour frame: the light is the same in every channel
        gray = gray[:, :, 0]
    height, width = gray.shape
    small = cv2.resize(gray, (max(1, width // factor), max(1, height // factor)), interpolation=cv2.INTER_AREA)
    light = cv2.morphologyEx(
        small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    )
    light = cv2.resize(light, (width, height), interpolation=cv2.INTER_LINEAR)
    out = gray.astype(np.float32) / np.maximum(light.astype(np.float32), floor) * 255.0
    return np.clip(np.minimum(out, GAIN * 255.0), 0, 255).astype(np.uint8)


CAMERA = (1280, 720)  # the UnitV2 frame: lines are located reliably at this size and up


def camera_view(gray):
    """A frame smaller than the camera's, centred on its own paper colour.

    The locator estimates the paper from the frame; when the ink fills a short strip of a
    picture (a cropped line of a photo), the estimate fails and the line comes out in pieces:
    the four test problems cropped, 6 "lines" for one. Padded to 1280x720 each is one line.
    """
    gray = np.asarray(gray)
    height, width = gray.shape[:2]
    if height >= CAMERA[1] and width >= CAMERA[0]:
        return gray
    paper = int(np.percentile(gray, 90))
    canvas = np.full((max(height, CAMERA[1]), max(width, CAMERA[0])), paper, dtype=np.uint8)
    top, left = (canvas.shape[0] - height) // 2, (canvas.shape[1] - width) // 2
    canvas[top : top + height, left : left + width] = gray
    return canvas
