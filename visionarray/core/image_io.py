# Author: Akshay Sunil Bhadage
# Date: 22-Kartik-2083

from __future__ import annotations

from pathlib import Path
import numpy as np
import tifffile
from PIL import Image


SUPPORTED_FILTER = (
    "All Supported Images (*.tif *.tiff *.png *.jpg *.jpeg *.bmp *.webp *.svg *.pdf);;"
    "TIFF Images (*.tif *.tiff);;"
    "Standard Images (*.png *.jpg *.jpeg *.bmp *.webp);;"
    "Vector / Document (*.svg *.pdf);;"
    "All Files (*.*)"
)


def _to_grayscale(original: np.ndarray) -> tuple[np.ndarray, dict]:
    if not np.issubdtype(original.dtype, np.number):
        raise ValueError(f"Unsupported image dtype: {original.dtype}")

    if not np.isfinite(original).all():
        raise ValueError("Input image contains NaN or infinite values.")

    info = {
        "original_shape": list(original.shape),
        "original_dtype": str(original.dtype),
    }

    if original.ndim == 2:
        image = original
        info["conversion"] = "none"
    elif original.ndim == 3 and original.shape[-1] in (3, 4):
        rgb = original[..., :3]
        channels_match = (
            np.array_equal(rgb[..., 0], rgb[..., 1])
            and np.array_equal(rgb[..., 1], rgb[..., 2])
        )
        if channels_match:
            image = rgb[..., 0]
            info["conversion"] = "identical_rgb_channels_used_red"
        else:
            image = (
                0.2126 * rgb[..., 0].astype(np.float64)
                + 0.7152 * rgb[..., 1].astype(np.float64)
                + 0.0722 * rgb[..., 2].astype(np.float64)
            )
            info["conversion"] = "weighted_rgb_to_grayscale"
    else:
        raise ValueError(
            f"Expected a 2D grayscale or RGB(A) image; received shape {original.shape}."
        )

    info["working_shape"] = list(image.shape)
    info["working_dtype"] = str(image.dtype)
    return image, info


def _load_svg(path: Path, scale: float = 2.0) -> np.ndarray:
    from PySide6.QtSvg import QSvgRenderer
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtCore import Qt

    renderer = QSvgRenderer(str(path))
    if not renderer.isValid():
        raise ValueError(f"Invalid SVG file: {path}")

    size = renderer.defaultSize()
    w = max(1, int(size.width() * scale))
    h = max(1, int(size.height() * scale))

    qimg = QImage(w, h, QImage.Format_RGB888)
    qimg.fill(Qt.white)
    painter = QPainter(qimg)
    renderer.render(painter)
    painter.end()

    ptr = qimg.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape((h, qimg.bytesPerLine()))
    arr = arr[:, : w * 3].reshape((h, w, 3)).copy()
    return arr


def _load_pdf(path: Path, dpi: int = 300) -> np.ndarray:
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise ImportError(
            "Loading PDF files requires PyMuPDF. Install it with: pip install pymupdf"
        ) from exc

    doc = fitz.open(str(path))
    if len(doc) == 0:
        raise ValueError("PDF file has no pages.")
    page = doc[0]
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape((pix.height, pix.width, 3)).copy()
    doc.close()
    return arr


def load_grayscale_image(path: str | Path) -> tuple[np.ndarray, dict]:
    """Load TIFF, PNG, JPEG, BMP, SVG, or PDF as a 2D grayscale array."""
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix in {".tif", ".tiff"}:
        original = tifffile.imread(path)
    elif suffix == ".svg":
        original = _load_svg(path)
    elif suffix == ".pdf":
        original = _load_pdf(path)
    else:
        with Image.open(path) as img:
            original = np.asarray(img)

    return _to_grayscale(original)


def normalize_for_display(image: np.ndarray) -> np.ndarray:
    """Convert any 2D numeric array to uint8 [0..255] for crisp GUI display."""
    arr = np.asarray(image, dtype=np.float64)
    lo, hi = np.percentile(arr, [1, 99])
    if hi <= lo:
        lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi <= lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return (norm * 255).astype(np.uint8)