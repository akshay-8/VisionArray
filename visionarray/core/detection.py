# Author: Akshay Sunil Bhadage
# Date: 22-Kartik-2083

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from .refinement import refine_boundary

def make_grid_bounds(
    image_shape: tuple[int, int],
    extent_xyxy: tuple[float, float, float, float],
    rows: int,
    columns: int,
) -> np.ndarray:
    """
    Generate axis-aligned grid cell boundaries.

    Parameters
    ----------
    image_shape:
        Shape of the array ROI: (height, width).

    extent_xyxy:
        Grid boundary in ROI coordinates: (x0, y0, x1, y1).

    rows, columns:
        Number of grid rows and columns.

    Returns
    -------
    bounds:
        Integer array with shape (rows * columns, 4).

        Each row contains:

            x0, y0, x1, y1

        Upper bounds are exclusive. Cells are ordered in row-major
        order: left to right, then top to bottom.
    """
    height, width = image_shape

    if rows < 1 or columns < 1:
        raise ValueError("Rows and columns must be at least 1.")

    xa, ya, xb, yb = extent_xyxy

    x0 = int(np.clip(round(min(xa, xb)), 0, width))
    x1 = int(np.clip(round(max(xa, xb)), 0, width))
    y0 = int(np.clip(round(min(ya, yb)), 0, height))
    y1 = int(np.clip(round(max(ya, yb)), 0, height))

    if x1 <= x0 or y1 <= y0:
        raise ValueError("The grid rectangle is empty.")

    if x1 - x0 < columns or y1 - y0 < rows:
        raise ValueError(
            "The grid has more rows or columns than available pixels."
        )

    x_edges = np.rint(
        np.linspace(x0, x1, columns + 1)
    ).astype(int)

    y_edges = np.rint(
        np.linspace(y0, y1, rows + 1)
    ).astype(int)

    bounds = []

    for row in range(rows):
        for column in range(columns):
            bounds.append(
                (
                    x_edges[column],
                    y_edges[row],
                    x_edges[column + 1],
                    y_edges[row + 1],
                )
            )

    return np.asarray(bounds, dtype=np.int64)


def _empty_result(shape: tuple[int, int]) -> dict:
    """Create a result for a cell without an accepted candidate."""
    return {
        "detected": False,
        "center_yx": (np.nan, np.nan),
        "mask": np.zeros(shape, dtype=bool),
        "score": np.nan,
        "touches_border": False,
        "area_fraction": np.nan,
    }


def _prepare_cell(
    cell: np.ndarray,
    polarity: str,
    sigma: float,
) -> np.ndarray | None:
    """
    Smooth and normalize a cell for candidate detection.

    For dark polarity, intensities are inverted so that the desired
    center is always represented as a bright region surrounded by a
    darker band in the working image.

    Returns None if the cell has insufficient contrast.
    """
    cell = np.asarray(cell)

    if cell.ndim != 2 or cell.size == 0:
        raise ValueError("Each grid cell must be a nonempty 2D image.")

    image = cell.astype(np.float64)

    if not np.isfinite(image).all():
        return None

    if sigma > 0:
        image = ndi.gaussian_filter(image, sigma=sigma)

    lo, hi = np.percentile(image, [5, 95])

    if hi <= lo:
        return None

    normalized = np.clip(
        (image - lo) / (hi - lo),
        0.0,
        1.0,
    )

    if polarity == "dark":
        normalized = 1.0 - normalized

    return normalized


def _candidate_from_prepared(
    normalized: np.ndarray,
    threshold: float,
) -> dict:
    """
    Find the best compact thresholded component in a prepared cell.

    Candidate quality considers:

    - Distance from the cell center.
    - Candidate size relative to the cell.
    - Bounding-box compactness.
    - Intensity contrast between the candidate and its surrounding band.
    - Whether the candidate touches the cell boundary.

    The resulting score is a heuristic, not a probability.
    """
    height, width = normalized.shape
    empty_result = _empty_result((height, width))

    foreground = normalized >= threshold

    labels, count = ndi.label(
        foreground,
        structure=np.ones((3, 3), dtype=bool),
    )

    if count == 0:
        return empty_result

    # Count pixels per connected component.
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0

    cell_area = height * width

    # These bounds reflect the intended small central structure.
    # They can be tuned later for a different image or magnification.
    min_area = max(4, int(np.ceil(0.003 * cell_area)))
    max_area = int(np.floor(0.45 * cell_area))

    candidate_ids = np.flatnonzero(
        (sizes >= min_area) & (sizes <= max_area)
    )

    if len(candidate_ids) == 0:
        return empty_result

    # Bound runtime when a noisy cell contains many tiny components.
    # Keep the largest candidates; the center and ring checks below
    # determine which one is preferred.
    if len(candidate_ids) > 25:
        order = np.argsort(sizes[candidate_ids])[::-1]
        candidate_ids = candidate_ids[order[:25]]

    cell_center_y = (height - 1) / 2.0
    cell_center_x = (width - 1) / 2.0
    cell_diagonal = max(np.hypot(height, width), 1.0)

    best = None

    for label_id in candidate_ids:
        candidate = labels == label_id
        area = int(sizes[label_id])
        area_fraction = area / cell_area

        ys, xs = np.nonzero(candidate)

        center_y = float(np.mean(ys))
        center_x = float(np.mean(xs))

        distance = np.hypot(
            center_y - cell_center_y,
            center_x - cell_center_x,
        )

        normalized_distance = distance / cell_diagonal

        # An extremely off-center object is unlikely to be the pillar
        # intended for this grid cell.
        if normalized_distance > 0.38:
            continue

        touches_border = bool(
            candidate[0, :].any()
            or candidate[-1, :].any()
            or candidate[:, 0].any()
            or candidate[:, -1].any()
        )

        bbox_height = int(ys.max() - ys.min() + 1)
        bbox_width = int(xs.max() - xs.min() + 1)

        bbox_fill = area / (bbox_height * bbox_width)

        # Inspect the narrow band immediately outside the candidate.
        #
        # For the supplied image, an appropriate central candidate
        # should be brighter than this surrounding band. Unlike taking
        # the darkest single pixel, using a median reduces sensitivity
        # to isolated dark dust pixels.
        band_width = max(
            1,
            min(4, int(round(0.02 * min(height, width)))),
        )

        expanded = ndi.binary_dilation(
            candidate,
            iterations=band_width,
        )

        outer_band = expanded & ~candidate

        if not outer_band.any():
            continue

        candidate_intensity = float(
            np.median(normalized[candidate])
        )

        band_intensity = float(
            np.median(normalized[outer_band])
        )

        valley_contrast = candidate_intensity - band_intensity

        # Reject candidates with little evidence of a surrounding
        # darker band. This is a heuristic, not a physical threshold.
        if valley_contrast < 0.04:
            continue

        # A smooth preference for compact objects near the cell center.
        #
        # There is a mild penalty for very large components because
        # those are often the surrounding halo. We do not impose a
        # fixed expected pillar diameter because sizes can vary.
        score = (
            2.5 * valley_contrast
            + 0.45 * bbox_fill
            - 2.0 * normalized_distance
            - 0.8 * area_fraction
            - (0.7 if touches_border else 0.0)
        )

        if best is None or score > best["score"]:
            best = {
                "detected": True,
                "center_yx": (center_y, center_x),
                "mask": candidate,
                "score": float(score),
                "touches_border": touches_border,
                "area_fraction": float(area_fraction),
            }

    return best if best is not None else empty_result


def detect_structure_in_cell(
    cell: np.ndarray,
    polarity: str,
    threshold: float,
    sigma: float,
) -> dict:
    """
    Propose one central structure inside a grid cell.

    Returns a dictionary compatible with the previous CLI:

        detected
        center_yx
        mask
        score
        touches_border
        area_fraction

    The mask is a threshold-derived proposal. Its edge is not yet a
    validated physical boundary.
    """
    if polarity not in {"bright", "dark"}:
        raise ValueError("polarity must be 'bright' or 'dark'.")

    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be strictly between 0 and 1.")

    if sigma < 0:
        raise ValueError("sigma must be nonnegative.")

    cell = np.asarray(cell)

    if cell.ndim != 2 or cell.size == 0:
        raise ValueError("Each grid cell must be a nonempty 2D image.")

    normalized = _prepare_cell(
        cell=cell,
        polarity=polarity,
        sigma=sigma,
    )

    if normalized is None:
        return _empty_result(cell.shape)

    return _candidate_from_prepared(
        normalized=normalized,
        threshold=threshold,
    )


def detect_grid(
    roi: np.ndarray,
    bounds: np.ndarray,
    polarity: str,
    threshold: float,
    sigma: float,
) -> list[dict]:
    """
    Detect a threshold-derived seed and refine its boundary in each cell.

    The original candidate remains in result["mask"].

    The refinement result is in result["refinement"]. Its mask falls
    back to the seed if refinement fails.
    """
    results = []

    for x0, y0, x1, y1 in bounds:
        cell = roi[y0:y1, x0:x1]

        result = detect_structure_in_cell(
            cell=cell,
            polarity=polarity,
            threshold=threshold,
            sigma=sigma,
        )

        if result["detected"]:
            local_y, local_x = result["center_yx"]

            result["center_roi_yx"] = (
                float(y0 + local_y),
                float(x0 + local_x),
            )

            result["refinement"] = refine_boundary(
                cell=cell,
                seed_mask=result["mask"],
                polarity=polarity,
            )

        else:
            result["center_roi_yx"] = (np.nan, np.nan)

            result["refinement"] = {
                "mask": result["mask"].copy(),
                "success": False,
                "reason": "no_seed",
                "valid_fraction": 0.0,
                "center_yx": (np.nan, np.nan),
                "median_prominence": np.nan,
            }

        results.append(result)

    return results


def find_initial_threshold(
    roi: np.ndarray,
    bounds: np.ndarray,
    polarity: str,
    sigma: float,
    thresholds: np.ndarray | None = None,
) -> tuple[float, list[dict]]:
    """
    Search for a useful shared starting threshold across the grid.

    The objective balances:

    - Fraction of cells with candidates.
    - Median candidate score.
    - Fraction of candidates touching cell edges.

    Returns
    -------
    best_threshold:
        Threshold with the highest heuristic objective.

    summary:
        One dictionary per tested threshold, useful for diagnostics.

    Notes
    -----
    This is not ground-truth optimization. A high score does not
    guarantee correct masks. The user should inspect and fine-tune.
    """
    if polarity not in {"bright", "dark"}:
        raise ValueError("polarity must be 'bright' or 'dark'.")

    if sigma < 0:
        raise ValueError("sigma must be nonnegative.")

    if thresholds is None:
        thresholds = np.linspace(0.15, 0.85, 15)

    thresholds = np.asarray(thresholds, dtype=float)

    if (
        thresholds.ndim != 1
        or len(thresholds) == 0
        or np.any(thresholds <= 0)
        or np.any(thresholds >= 1)
    ):
        raise ValueError(
            "Threshold candidates must be a nonempty 1D array "
            "strictly between 0 and 1."
        )

    # Prepare each cell once instead of repeating smoothing and
    # normalization for every threshold.
    prepared_cells = []

    for x0, y0, x1, y1 in bounds:
        cell = roi[y0:y1, x0:x1]

        prepared_cells.append(
            _prepare_cell(
                cell=cell,
                polarity=polarity,
                sigma=sigma,
            )
        )

    summary = []

    for threshold in thresholds:
        results = []

        for prepared in prepared_cells:
            if prepared is None:
                results.append(None)
            else:
                results.append(
                    _candidate_from_prepared(
                        normalized=prepared,
                        threshold=float(threshold),
                    )
                )

        found = [
            result
            for result in results
            if result is not None and result["detected"]
        ]

        fraction_found = len(found) / max(len(results), 1)

        if found:
            median_score = float(
                np.median([result["score"] for result in found])
            )

            fraction_touching_edge = float(
                np.mean(
                    [result["touches_border"] for result in found]
                )
            )

            objective = (
                1.5 * fraction_found
                + 0.5 * median_score
                - 0.5 * fraction_touching_edge
            )
        else:
            median_score = np.nan
            fraction_touching_edge = 0.0
            objective = -np.inf

        summary.append(
            {
                "threshold": float(threshold),
                "detected": len(found),
                "total": len(results),
                "median_score": median_score,
                "fraction_touching_edge": fraction_touching_edge,
                "objective": float(objective),
            }
        )

    best = max(summary, key=lambda item: item["objective"])

    if not np.isfinite(best["objective"]):
        raise RuntimeError(
            "Auto threshold did not find any candidate structures. "
            "Check the grid placement, polarity, and smoothing."
        )

    return float(best["threshold"]), summary


def pack_grid_cells(
    roi: np.ndarray,
    bounds: np.ndarray,
    results: list[dict],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Store complete grid cells in equally sized arrays.

    Grid rounding can make adjacent cells differ by one pixel.
    Smaller cells are padded on their bottom and/or right.

    Returns
    -------
    patches:
        Original working-image values, shape
        (n_cells, max_height, max_width).

    valid:
        Boolean mask. True means a real image pixel; False is padding.

    structure_masks:
        Preliminary threshold-derived candidate masks.
    """
    if len(bounds) != len(results):
        raise ValueError("Each grid cell must have one detection result.")

    heights = bounds[:, 3] - bounds[:, 1]
    widths = bounds[:, 2] - bounds[:, 0]

    max_height = int(np.max(heights))
    max_width = int(np.max(widths))
    count = len(bounds)

    patches = np.zeros(
        (count, max_height, max_width),
        dtype=roi.dtype,
    )

    valid = np.zeros(
        (count, max_height, max_width),
        dtype=bool,
    )

    structure_masks = np.zeros(
        (count, max_height, max_width),
        dtype=bool,
    )

    for index, ((x0, y0, x1, y1), result) in enumerate(
        zip(bounds, results)
    ):
        cell = roi[y0:y1, x0:x1]
        height, width = cell.shape

        patches[index, :height, :width] = cell
        valid[index, :height, :width] = True

        structure_masks[index, :height, :width] = result["mask"]

    return patches, valid, structure_masks