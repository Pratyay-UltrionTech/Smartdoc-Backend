"""Document quality analysis for Universal Document Intelligence.

Estimates blur, brightness, contrast, rotation, and OCR readability for
images and scanned pages. Text-native files receive high baseline scores.
"""

from __future__ import annotations

import io
import logging
import math
from typing import Any

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg"})
PDF_EXTENSIONS = frozenset({".pdf"})


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, round(value, 2)))


def _analyze_pil_image(image: Any) -> dict[str, float]:
    """Compute basic quality metrics from a PIL Image."""
    from PIL import ImageEnhance, ImageFilter, ImageOps, ImageStat

    gray = ImageOps.grayscale(image)
    # Downscale large photos for faster Laplacian / stats.
    max_side = max(gray.size)
    if max_side > 1200:
        scale = 1200 / max_side
        gray = gray.resize(
            (max(1, int(gray.size[0] * scale)), max(1, int(gray.size[1] * scale)))
        )

    stats = ImageStat.Stat(gray)
    brightness = float(stats.mean[0]) / 255.0 * 100.0
    # RMS as a contrast proxy.
    contrast = min(100.0, float(stats.stddev[0]) / 64.0 * 100.0)

    # Laplacian variance ≈ sharpness; map into 0–100 blur score (higher = sharper).
    edges = gray.filter(ImageFilter.FIND_EDGES)
    edge_stats = ImageStat.Stat(edges)
    sharpness = min(100.0, float(edge_stats.stddev[0]) / 40.0 * 100.0)
    blur_score = sharpness

    # Rough skew / rotation estimate via horizontal projection variance.
    # Prefer near-zero rotation for upright scans.
    rotation_degrees = 0.0
    try:
        # Compare width/height edge energy after small rotates.
        candidates = [0.0, -3.0, 3.0, -6.0, 6.0]
        best_angle = 0.0
        best_energy = -1.0
        for angle in candidates:
            rotated = gray.rotate(angle, expand=False, fillcolor=255)
            sample = rotated.resize((min(240, rotated.size[0]), min(240, rotated.size[1])))
            energy = float(ImageStat.Stat(sample.filter(ImageFilter.FIND_EDGES)).mean[0])
            if energy > best_energy:
                best_energy = energy
                best_angle = angle
        rotation_degrees = best_angle
    except Exception:  # noqa: BLE001
        rotation_degrees = 0.0

    _ = ImageEnhance  # reserved for future enhancement hooks
    return {
        "blur_score": _clamp(blur_score),
        "brightness": _clamp(brightness),
        "contrast": _clamp(contrast),
        "rotation_degrees": round(rotation_degrees, 2),
    }


def _from_pdf_first_page(data: bytes) -> dict[str, float] | None:
    try:
        import fitz
        from PIL import Image

        with fitz.open(stream=data, filetype="pdf") as pdf:
            if pdf.page_count < 1:
                return None
            page = pdf.load_page(0)
            pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
            image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            return _analyze_pil_image(image)
    except Exception as exc:  # noqa: BLE001
        logger.warning("PDF quality preview failed: %s", exc)
        return None


def _from_image_bytes(data: bytes) -> dict[str, float] | None:
    try:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as image:
            image = image.convert("RGB")
            return _analyze_pil_image(image)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Image quality analysis failed: %s", exc)
        return None


def analyze_document_quality(
    *,
    data: bytes,
    extension: str,
    ocr_confidence: float | None = None,
    raw_text: str | None = None,
) -> dict[str, Any]:
    """Return quality metrics for the Document Quality card.

    Keys:
      quality_score, readability_score, blur_score, brightness, contrast,
      rotation_degrees, rotation_detected, handwriting_detected (heuristic flag)
    """
    extension = (extension or "").lower()
    metrics: dict[str, float] | None = None

    if extension in IMAGE_EXTENSIONS:
        metrics = _from_image_bytes(data)
    elif extension in PDF_EXTENSIONS:
        metrics = _from_pdf_first_page(data)

    if metrics is None:
        # Native digital text / spreadsheets are assumed high quality.
        ocr = float(ocr_confidence or 95.0)
        text_len = len((raw_text or "").strip())
        readability = _clamp(ocr if text_len else 40.0)
        return {
            "quality_score": readability,
            "readability_score": readability,
            "blur_score": 95.0,
            "brightness": 70.0,
            "contrast": 70.0,
            "rotation_degrees": 0.0,
            "rotation_detected": False,
            "handwriting_detected": False,
        }

    blur = metrics["blur_score"]
    brightness = metrics["brightness"]
    contrast = metrics["contrast"]
    rotation = metrics["rotation_degrees"]
    rotation_detected = abs(rotation) >= 2.5

    # Penalize extreme brightness / low contrast / blur / skew.
    brightness_penalty = abs(brightness - 55.0) * 0.35
    contrast_penalty = max(0.0, 45.0 - contrast) * 0.6
    blur_penalty = max(0.0, 55.0 - blur) * 0.7
    rotation_penalty = abs(rotation) * 2.5
    quality = _clamp(
        100.0 - brightness_penalty - contrast_penalty - blur_penalty - rotation_penalty
    )

    ocr = float(ocr_confidence) if ocr_confidence is not None else quality
    text_factor = 100.0 if (raw_text or "").strip() else 35.0
    readability = _clamp(0.55 * ocr + 0.25 * quality + 0.20 * text_factor)

    # Lightweight handwriting heuristic from OCR confidence + blur (refined by AI later).
    handwriting_detected = bool(ocr < 78 and blur < 70) or bool(
        raw_text and any(token in (raw_text or "").lower() for token in ("handwrit", "note to", "todo"))
    )

    return {
        "quality_score": quality,
        "readability_score": readability,
        "blur_score": blur,
        "brightness": brightness,
        "contrast": contrast,
        "rotation_degrees": rotation,
        "rotation_detected": rotation_detected,
        "handwriting_detected": handwriting_detected,
    }
