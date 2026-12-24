"""Apple Vision text recognition backend (macOS only; closed source), two lazy passes.

Venv: ``.venv-eq-p2t/bin/python`` with ``pyobjc-framework-Vision`` and ``pyobjc-framework-Quartz``
(``pip install pyobjc-framework-Vision pyobjc-framework-Quartz``).

First pass: ``VNRecognizeTextRequest`` revision 3, accurate, en-US, no language correction, on
the crop with a paper-coloured margin of a quarter of its height ("pad": the ink no longer touches
the border). That was the scout's best first pass, 185 of the 360 probe lines exact against 178
for a 2x upscale; ``AppleVision(pad=0, scale=2)`` reproduces the 2x variant. When the string is a
valid line as it is, that is the result (one request for the common case). Otherwise a second pass
with language correction on returns up to three alternative readings of the line, and
decoding.pick_candidate takes the one that is valid with the fewest repairs. Vision's confidence is
always 1.0 here, so the result's score is only the repair factor. On the probe crops: 240 lines
exact and 188 of 300 pages solved, with the second pass on 110 of the 360 crops (31%).

pyobjc is imported at the first read. Off macOS, or without the frameworks, the constructor
raises ImportError, so ocr.make_ocr("auto") moves on to the next backend.
"""

import importlib.util
import sys

import cv2
import numpy as np

from .decoding import pick_candidate, repair_text
from .ocr import LineOCR

FRAMEWORKS = ("Vision", "Quartz", "Foundation")


def _cgimage(image):
    """A uint8 grayscale array as a CGImage, without re-encoding it."""
    import Quartz
    from Foundation import NSData

    image = np.ascontiguousarray(image, dtype=np.uint8)
    height, width = image.shape[:2]
    data = NSData.dataWithBytes_length_(image.tobytes(), image.nbytes)
    provider = Quartz.CGDataProviderCreateWithCFData(data)
    return Quartz.CGImageCreate(
        width, height, 8, 8, width, Quartz.CGColorSpaceCreateDeviceGray(), Quartz.kCGImageAlphaNone,
        provider, None, True, Quartz.kCGRenderingIntentDefault,
    )


def _pad(image, fraction):
    """A margin of fraction * height on every side, in the paper colour (median of the border)."""
    margin = int(round(fraction * image.shape[0]))
    border = np.concatenate((image[0], image[-1], image[:, 0], image[:, -1]))
    return cv2.copyMakeBorder(
        image, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=int(np.median(border))
    )


def _observe(request, image):
    """One request: [(text, confidence, (x, y, w, h))], boxes normalized, origin bottom-left."""
    import Foundation
    import Vision

    # A real NSArray, never a Python list: Vision keeps the request, and releasing a list proxy
    # on its own queue kills the process.
    requests = Foundation.NSArray.arrayWithArray_([request])
    handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(_cgimage(image), None)
    pool = Foundation.NSAutoreleasePool.alloc().init()  # released when it goes out of scope
    ok, error = handler.performRequests_error_(requests, None)
    observations = []
    for found in request.results() or ():
        box = found.boundingBox()
        rectangle = (
            float(box.origin.x), float(box.origin.y), float(box.size.width), float(box.size.height)
        )
        for candidate in found.topCandidates_(3):
            observations.append((str(candidate.string()), float(candidate.confidence()), rectangle))
    del pool
    if not ok:
        raise RuntimeError("Apple Vision 识别失败：%s" % error)
    return observations


def _group(observations, candidates):
    """[[text, confidence], ...]: readings of one pass, in reading order.

    Observations on one line that overlap horizontally are alternative readings of one segment:
    with language correction on, Vision returns its n-best readings of a line as several
    observations with the same box. Segments go left to right, then top to bottom (Vision's
    origin is the bottom-left corner); readings keep Vision's order, the best first.
    """
    segments = []
    for index, (text, confidence, box) in enumerate(observations):
        x, y, w, h = box
        for segment in segments:
            sx, sy, sw, sh = segment["box"]
            same_line = min(y + h, sy + sh) - max(y, sy) >= 0.5 * max(1e-9, min(h, sh))
            overlap = min(x + w, sx + sw) - max(x, sx)
            if same_line and overlap >= 0.5 * max(1e-9, min(w, sw)):
                segment["found"].append((index, text, confidence))
                left, bottom = min(x, sx), min(y, sy)
                segment["box"] = (left, bottom, max(x + w, sx + sw) - left, max(y + h, sy + sh) - bottom)
                break
        else:
            segments.append({"box": (x, y, w, h), "found": [(index, text, confidence)]})
    segments.sort(key=lambda segment: (-round(segment["box"][1], 1), segment["box"][0]))
    out = []
    for segment in segments:
        found = [(text, confidence) for _, text, confidence in sorted(segment["found"])]
        out.append(found[:candidates])
    return out


class AppleVision(LineOCR):
    """Apple Vision line reader with text repair; see the module docstring.

    revision: 3 where the OS has it, else the newest it has; pad: margin around the crop as a
    fraction of its height (0 for none); scale: upscale factor applied after the padding (1 for
    none); candidates: readings asked per observation; second_pass: ask for alternative readings
    when the first string is not a valid line as it is.
    """

    name = "vision"

    def __init__(self, revision=3, pad=0.25, scale=1, languages=("en-US",), candidates=3, second_pass=True):
        if sys.platform != "darwin":
            raise ImportError("此平台没有 Apple Vision")
        missing = [name for name in FRAMEWORKS if importlib.util.find_spec(name) is None]
        if missing:
            raise ImportError(
                "缺少 %s：pip install pyobjc-framework-Vision pyobjc-framework-Quartz" % "、".join(missing)
            )
        self.revision, self.pad, self.scale = int(revision), float(pad), int(scale)
        self.languages = tuple(languages)
        self.candidates, self.second_pass = max(1, int(candidates)), bool(second_pass)
        self._requests = {}

    def _request(self, correction):
        """One VNRecognizeTextRequest per setting; Vision loads its model in the first perform."""
        import Foundation
        import Vision

        if correction not in self._requests:
            request = Vision.VNRecognizeTextRequest.alloc().init()
            request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
            request.setUsesLanguageCorrection_(correction)
            request.setRecognitionLanguages_(Foundation.NSArray.arrayWithArray_(list(self.languages)))
            revisions = Vision.VNRecognizeTextRequest.supportedRevisions()
            supported = sorted(int(value) for value in revisions)
            request.setRevision_(self.revision if self.revision in supported else max(supported))
            self._requests[correction] = request
        return self._requests[correction]

    def readings(self, line_img, correction=False):
        """[[text, confidence], ...] of one pass over one line crop, in reading order."""
        image = np.asarray(line_img)
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image = np.ascontiguousarray(image, dtype=np.uint8)
        if self.pad:
            image = _pad(image, self.pad)
        if self.scale != 1:
            image = cv2.resize(image, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_CUBIC)
        return _group(_observe(self._request(correction), image), self.candidates)

    def _recognize(self, line_img):
        segments = self.readings(line_img)
        top = " ".join(readings[0][0] for readings in segments if readings)
        fixed = repair_text(top)
        extra = {"raw": top, "edits": fixed["edits"], "repaired": fixed["edits"] > 0, "passes": 1}
        extra["note"] = fixed["note"]
        if not top or (fixed["text"] and not fixed["edits"]) or not self.second_pass:
            return fixed["text"], fixed["score"], extra
        alternatives = [
            text for readings in self.readings(line_img, correction=True) for text, _ in readings
        ]
        chosen = pick_candidate(alternatives + [top])
        extra.update(passes=2, candidates=alternatives)
        if chosen["text"] and chosen["raw"] != top:  # otherwise the first string stays, with its repair note
            extra["note"] = "第二遍识别后改选：" + chosen["raw"]
        return chosen["text"], chosen["score"], extra

    def close(self):
        self._requests = {}

    def describe(self):
        return "Apple Vision（rev%d，%s%s）" % (
            self.revision,
            ("四边留白，" if self.pad else "") + ("%d 倍放大，" % self.scale if self.scale != 1 else ""),
            "第二遍带语言纠正" if self.second_pass else "单遍",
        )
