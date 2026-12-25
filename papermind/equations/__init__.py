"""Handwritten linear equations and function evaluation (public-model OCR + exact solver)."""

from .ocr import BACKENDS, LineOCR, NearestCropOCR, OCRResult, list_backends, make_ocr
from .pipeline import EquationReader

__all__ = [
    "BACKENDS",
    "EquationReader",
    "LineOCR",
    "NearestCropOCR",
    "OCRResult",
    "list_backends",
    "make_ocr",
]
