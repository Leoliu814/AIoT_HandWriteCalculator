"""Picture quality of a camera frame: a few numbers and up to three Chinese hints. No pixels
leave: a frame is measured in memory and nothing here saves, prints or sends it.

The live program said "未发现算式" while the camera saw almost black: mean gray 32, standard
deviation 2.1, no ink. advice() says what is wrong with such a picture from the numbers of
frame_stats(): too dark, overexposed, nothing in view, no ink, strokes too fine.

    describe(frame)   # dict: frame_stats(frame) plus advice, a list of Chinese strings

Everything is measured on a copy at most 640 px wide, so a 1280x720 frame costs about 2 ms.
"""

import cv2
import numpy as np

WORK_WIDTH = 640  # px: the width the copy is reduced to before anything is measured
INK_CONTRAST = 40  # gray levels: a pixel at least this much darker than its surroundings is ink
BACKGROUND = 31  # px: the window of the local background, the paper around the ink
MIN_GLYPH_AREA = 15  # original px²: smaller blobs of ink are specks, not writing
MAX_HINTS = 3  # hints given at most, the most important first

DARK_MEAN = 60.0  # gray: below, no lit paper is in view (the camera that read nothing gave 32)
FLAT_STD = 6.0  # gray: a smaller spread means nearly nothing varies in the frame (it gave 2.1)
BRIGHT_MEAN = 235.0  # gray: above, the picture is overexposed
NO_INK = 0.0005  # share of the pixels: less ink than this is noise, not writing
# A thinner stroke would be too fine to be read. Not calibrated: stroke_px cannot go below 2 px
# of the reduced copy (4 px for a 1280 px frame), so this hint shows once numbers taken from real
# frames of the camera say where "too fine" starts. stroke_px is reported for that.
FINE_STROKE = 1.2  # original px

HINT_DARK = "画面太暗：检查镜头是否被挡、纸面是否有光"
HINT_BRIGHT = "画面过亮：请避开强光直射"
HINT_EMPTY = "画面里没有内容：请把纸放到镜头前 30～60 厘米处"
HINT_NO_INK = "没有看到笔迹：用深色的笔，或把纸移近一些"
HINT_FINE = "笔迹太细：把纸移近一些（30～60 厘米）"

# Blur is not judged. sharpness (the variance of the Laplacian) grows with the contrast and with
# the detail in view: a blank sheet and a blurred sheet of writing score equally low, a crisp
# frame of sensor noise scores high, and it moves with the stroke width and the distance to the
# paper. It would tell a blur from "nothing there" only next to numbers taken from real frames
# of this camera, which do not exist yet. It is reported so that they can be taken.


def frame_stats(frame):
    """The numbers of one BGR or gray frame, plain Python only: width and height of the frame,
    mean and std of its gray values, sharpness (the variance of the Laplacian), ink (the share of
    the pixels that are INK_CONTRAST darker than their surroundings) and, when there is ink,
    stroke_px (the median stroke width) and glyph_px (the median height of the ink blobs; None
    when every blob is smaller than MIN_GLYPH_AREA). Pixel sizes are those of the frame."""
    if frame is None or frame.ndim not in (2, 3) or frame.size == 0:
        raise ValueError("空画面")
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = np.ascontiguousarray(gray, dtype=np.uint8)
    height, width = gray.shape
    shrink = min(1.0, WORK_WIDTH / width)
    if shrink < 1.0:
        small = cv2.resize(gray, (WORK_WIDTH, max(1, round(height * shrink))), interpolation=cv2.INTER_AREA)
    else:
        small = gray.copy()  # never measure in the caller's pixels
    grow = width / small.shape[1]  # reduced px -> px of the frame
    mean, std = cv2.meanStdDev(small)
    stats = {
        "width": int(width),
        "height": int(height),
        "mean": round(float(mean[0, 0]), 1),
        "std": round(float(std[0, 0]), 1),
        "sharpness": round(float(cv2.Laplacian(small, cv2.CV_32F).var()), 1),
    }
    # A box blur stands in for the median: cv2.medianBlur(31) takes 6 ms on 640x360, this 0.2.
    # The mean gives way to the ink, so a strong, wide blob (about 24 px and more) is hollow in
    # the mask: its centre is no longer 40 levels below its surroundings. Strokes are not.
    darker = cv2.subtract(cv2.blur(small, (BACKGROUND, BACKGROUND)), small)
    mask = cv2.compare(darker, INK_CONTRAST, cv2.CMP_GE)
    count = cv2.countNonZero(mask)
    stats["ink"] = round(count / mask.size, 4)
    if count:
        # Twice the median distance of an ink pixel to the paper (mask 5: a neighbour of the paper
        # is exactly 1 away). It reads low and it flattens thin strokes: on a 1280 px frame, long
        # straight strokes of 1..4 px read 4.0, of 5..8 px 5.6, of 10..14 px 8.0..8.8. Nothing reads
        # below 2 px of the reduced copy, 4 px there.
        distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        stats["stroke_px"] = round(2.0 * float(np.median(distance[mask != 0])) * grow, 1)
        _, _, boxes, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        blobs = boxes[1:]
        heights = blobs[:, 3][blobs[:, 4] * grow * grow >= MIN_GLYPH_AREA]
        stats["glyph_px"] = round(float(np.median(heights)) * grow, 1) if len(heights) else None
    return stats


def advice(stats):
    """Up to MAX_HINTS Chinese hints on the numbers of frame_stats(), the most important first:
    the light (too dark, too bright), then what is in view (nothing), then the ink (none seen,
    too fine). [] when the picture gives no reason. A dark or overexposed picture gets its one
    hint and nothing else: the light is what to fix first."""
    mean, std, ink = stats["mean"], stats["std"], stats["ink"]
    hints = []
    if mean < DARK_MEAN:
        hints.append(HINT_DARK)
    if mean > BRIGHT_MEAN:
        hints.append(HINT_BRIGHT)
    if mean >= DARK_MEAN and std < FLAT_STD:
        hints.append(HINT_EMPTY)
    if DARK_MEAN <= mean <= BRIGHT_MEAN and std >= FLAT_STD:
        if ink < NO_INK:
            hints.append(HINT_NO_INK)
        elif stats.get("stroke_px") is not None and stats["stroke_px"] < FINE_STROKE:
            hints.append(HINT_FINE)
    return hints[:MAX_HINTS]


def describe(frame):
    """frame_stats(frame) plus its advice under the key "advice"."""
    stats = frame_stats(frame)
    stats["advice"] = advice(stats)
    return stats
