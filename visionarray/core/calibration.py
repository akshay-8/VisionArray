# Author: Akshay Sunil Bhadage
# Date: 22-Kartik-2083

from __future__ import annotations

import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu


_RAPID_OCR_ENGINE = None


def find_scale_bar_candidates(
    image: np.ndarray,
) -> list[tuple[int, int, int, int]]:
    """Find approximately horizontal scale-bar candidates: (x, y, w, h)."""
    image_float = np.asarray(image, dtype=np.float64)
    if np.ptp(image_float) == 0:
        return []

    threshold = threshold_otsu(image_float)
    height, width = image.shape
    minimum_length = max(8, int(round(width * 0.06)))
    maximum_height = max(4, int(round(height * 0.15)))
    candidates = set()

    for mask in (image_float > threshold, image_float < threshold):
        opened = ndi.binary_opening(
            mask, structure=np.ones((1, minimum_length), dtype=bool)
        )
        labels, count = ndi.label(opened)
        slices = ndi.find_objects(labels)

        for index in range(count):
            component_slice = slices[index]
            if component_slice is None:
                continue
            ys, xs = component_slice
            x, y = int(xs.start), int(ys.start)
            w, h = int(xs.stop - xs.start), int(ys.stop - ys.start)
            if w >= minimum_length and h <= maximum_height and w >= 4 * h:
                candidates.add((x, y, w, h))

    return sorted(candidates, key=lambda item: item[2], reverse=True)[:15]


def parse_length_um(text: str) -> float | None:
    """
    Parse a physical length (nm, um, µm, μm, mm) into micrometers.

    Handles common OCR spacing and character confusions (e.g. '20 u m', '1O um').
    """
    if not text:
        return None

    normalized = (
        text.replace("Âµ", "u")
        .replace("Î¼", "u")
        .replace("µ", "u")
        .replace("μ", "u")
        .replace("ü", "u")
        .replace("ú", "u")
    )

    factors = {"nm": 0.001, "um": 1.0, "mm": 1000.0}

    # Pass 1: exact standard units (nm, um, mm) with optional internal space
    match = re.search(
        r"(?<![A-Za-z])(\d+(?:[.,]\d+)?)\s*(n\s*m|u\s*m|m\s*m)\b",
        normalized,
        flags=re.IGNORECASE,
    )
    if match:
        value = float(match.group(1).replace(",", "."))
        unit = re.sub(r"\s+", "", match.group(2).lower())
        return value * factors[unit]

    # Pass 2: tolerate classic OCR misreads (O->0, l/I->1, ym/pm->um for µm)
    fallback = re.search(
        r"(?<![A-Za-z])([0-9lI][0-9.,oOlI]*)\s*(n\s*m|[uyp]\s*m|m\s*m)\b",
        normalized,
        flags=re.IGNORECASE,
    )
    if fallback:
        raw_num = (
            fallback.group(1)
            .replace(",", ".")
            .replace("O", "0")
            .replace("o", "0")
            .replace("l", "1")
            .replace("I", "1")
        )
        raw_unit = re.sub(r"\s+", "", fallback.group(2).lower())
        if raw_unit in {"ym", "pm"}:
            raw_unit = "um"
        try:
            value = float(raw_num)
            if value > 0 and raw_unit in factors:
                return value * factors[raw_unit]
        except ValueError:
            return None

    return None


def _build_ocr_variants(
    image: np.ndarray,
    bar_boxes: list[tuple[int, int, int, int]] | None = None,
) -> list[np.ndarray]:
    """
    Build contrast-normalized, upscaled, padded 8-bit image variants
    covering both dark-on-light and light-on-dark SEM/microscopy labels.
    """
    arr = np.asarray(image, dtype=np.float64)
    lo, hi = np.percentile(arr, [1, 99])
    if hi <= lo:
        lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi <= lo:
        return []

    norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    gray = (norm * 255.0).astype(np.uint8)

    sources = [gray]

    # Also create a version with the top detected scale bar erased so the bar
    # line doesn't confuse text line segmentation.
    if bar_boxes:
        bx, by, bw, bh = bar_boxes[0]
        h, w = gray.shape
        masked = gray.copy()
        y0, y1 = max(0, by - 1), min(h, by + bh + 1)
        x0, x1 = max(0, bx - 1), min(w, bx + bw + 1)
        masked[y0:y1, x0:x1] = int(np.median(gray))
        sources.append(masked)

    variants: list[np.ndarray] = []

    for src in sources:
        h, w = src.shape
        scale = float(np.clip(160.0 / max(h, 1), 2.0, 5.0))
        up = np.asarray(
            Image.fromarray(src).resize(
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                resample=Image.BICUBIC,
            ),
            dtype=np.uint8,
        )

        # Thresholded dark-text-on-white-background variants (both polarities)
        try:
            t = threshold_otsu(up)
            bin_dark_text = np.where(up > t, 255, 0).astype(np.uint8)
            bin_light_text = np.where(up < t, 255, 0).astype(np.uint8)
        except Exception:
            bin_dark_text = up
            bin_light_text = 255 - up

        # Add generous white quiet border required by OCR engines
        pad = 24
        for candidate in (
            bin_light_text,  # Most SEM labels are white text on dark background
            bin_dark_text,   # Dark text on bright background
            255 - up,        # Inverted grayscale
            up,              # Raw grayscale
        ):
            padded = np.pad(candidate, pad_width=pad, mode="constant", constant_values=255)
            variants.append(padded)

    return variants


def _get_rapidocr():
    global _RAPID_OCR_ENGINE
    if _RAPID_OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _RAPID_OCR_ENGINE = RapidOCR()
    return _RAPID_OCR_ENGINE


def _run_rapidocr(img_8bit: np.ndarray) -> str:
    engine = _get_rapidocr()
    rgb = np.stack([img_8bit, img_8bit, img_8bit], axis=-1)
    result, _ = engine(rgb)
    if not result:
        return ""
    return " ".join(str(item[1]) for item in result if len(item) >= 2).strip()


def _configure_tesseract() -> bool:
    try:
        import pytesseract
    except ImportError:
        return False

    if shutil.which("tesseract"):
        return True

    common_paths = [
        Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
        Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
        Path.home() / "AppData/Local/Programs/Tesseract-OCR/tesseract.exe",
    ]
    for path in common_paths:
        if path.exists():
            pytesseract.pytesseract.tesseract_cmd = str(path)
            return True

    return False


def _run_tesseract(img_8bit: np.ndarray) -> list[str]:
    import pytesseract

    pil_img = Image.fromarray(img_8bit)
    texts = []
    for psm in ("--psm 6", "--psm 7", "--psm 11"):
        txt = pytesseract.image_to_string(pil_img, config=psm).strip()
        if txt:
            texts.append(txt)
    return texts


def detect_scale_length_ocr(
    image: np.ndarray,
    bar_boxes: list[tuple[int, int, int, int]] | None = None,
) -> tuple[float | None, str, str]:
    """
    Attempt OCR on a cropped scale-bar region.

    Returns
    -------
    (parsed_um, raw_text, status_message)
    """
    variants = _build_ocr_variants(image, bar_boxes=bar_boxes)
    if not variants:
        return None, "", "OCR: selected region has no contrast."

    best_raw = ""
    engine_available = False

    # 1. Try RapidOCR first (self-contained, works inside standalone .exe)
    try:
        _get_rapidocr()
        engine_available = True
        for var in variants:
            txt = _run_rapidocr(var)
            if txt and not best_raw:
                best_raw = txt
            parsed = parse_length_um(txt)
            if parsed is not None and parsed > 0:
                return parsed, txt, f"OCR detected: {parsed:g} µm (raw: '{txt}')"
    except ImportError:
        pass
    except Exception:
        pass

    # 2. Fallback to Tesseract (if installed)
    if _configure_tesseract():
        engine_available = True
        try:
            for var in variants:
                for txt in _run_tesseract(var):
                    if txt and not best_raw:
                        best_raw = txt
                    parsed = parse_length_um(txt)
                    if parsed is not None and parsed > 0:
                        return parsed, txt, f"OCR detected: {parsed:g} µm (raw: '{txt}')"
        except Exception:
            pass

    if not engine_available:
        return (
            None,
            "",
            "OCR engine not installed (install 'rapidocr-onnxruntime' or enter length manually).",
        )

    if best_raw:
        return None, best_raw, f"OCR read '{best_raw}' — could not parse unit; enter manually."

    return None, "", "OCR could not read text — please enter physical length manually."


def read_ocr_text(image: np.ndarray) -> str:
    """Compatibility helper returning raw OCR text or empty string."""
    _parsed, raw, _status = detect_scale_length_ocr(image)
    return raw