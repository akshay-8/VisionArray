# Author: Akshay Sunil Bhadage
# Date: 22-Kartik-2083

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .detection import _prepare_cell
from .refinement import refine_boundary


def _mask_min_edge_clearance(mask: np.ndarray) -> int:
    """Minimum pixel distance from any True mask pixel to the cell boundary."""
    if not mask.any():
        return 0
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    return int(min(ys.min(), h - 1 - ys.max(), xs.min(), w - 1 - xs.max()))


def _is_problematic(result: dict, edge_margin: int = 2) -> bool:
    """
    Flag a cell for automatic cell-position adjustment.

    Targets:
    - No detected structure;
    - Seed or refined mask touches or comes within `edge_margin` px of the cell edge;
    - Boundary refinement failed.
    """
    if not result["detected"]:
        return True

    if result["touches_border"]:
        return True

    refinement = result.get("refinement", {})
    if not refinement.get("success", False):
        return True

    seed_mask = np.asarray(result["mask"], dtype=bool)
    refined_mask = np.asarray(refinement.get("mask", seed_mask), dtype=bool)

    if _mask_min_edge_clearance(seed_mask) < edge_margin:
        return True

    if _mask_min_edge_clearance(refined_mask) < edge_margin:
        return True

    return False


def _build_owner_map(
    image_shape: tuple[int, int],
    bounds: np.ndarray,
    results: list[dict],
) -> np.ndarray:
    """
    Assign each cell index ownership of its existing mask pixels so
    other cells cannot steal an already-owned pillar during adjustment.
    """
    owner = np.full(image_shape, -1, dtype=np.int32)

    for index, ((x0, y0, x1, y1), result) in enumerate(zip(bounds, results)):
        if not result["detected"]:
            continue

        mask = result["refinement"]["mask"] if result.get("refinement") else result["mask"]
        local_owner = owner[y0:y1, x0:x1]
        write = np.asarray(mask, dtype=bool) & (local_owner < 0)
        local_owner[write] = index

    return owner


def _candidate_overlap_conflict(
    owner_crop: np.ndarray,
    component: np.ndarray,
    own_index: int,
    maximum_overlap_fraction: float,
) -> bool:
    """Reject a candidate if too much of it belongs to another cell's pillar."""
    occupied_by_other = component & (owner_crop >= 0) & (owner_crop != own_index)
    component_area = int(component.sum())
    if component_area == 0:
        return True
    overlap_fraction = int(occupied_by_other.sum()) / component_area
    return overlap_fraction > maximum_overlap_fraction


def _try_recover_cell(
    roi: np.ndarray,
    original_bounds: np.ndarray,
    original_result: dict,
    index: int,
    owner: np.ndarray,
    polarity: str,
    threshold: float,
    sigma: float,
    *,
    max_shift_px: int,
    max_overlap_fraction: float,
) -> tuple[np.ndarray, dict] | None:
    """
    Search around one cell in the full image for its complete pillar component
    and shift the cell box to center and enclose the pillar cleanly.
    """
    x0, y0, x1, y1 = map(int, original_bounds)
    height, width = roi.shape
    cell_width = x1 - x0
    cell_height = y1 - y0

    max_dx = max(1, int(max_shift_px))
    max_dy = max(1, int(max_shift_px))

    sx0 = max(0, x0 - max_dx)
    sy0 = max(0, y0 - max_dy)
    sx1 = min(width, x1 + max_dx)
    sy1 = min(height, y1 + max_dy)

    search_image = roi[sy0:sy1, sx0:sx1]
    normalized = _prepare_cell(cell=search_image, polarity=polarity, sigma=sigma)
    if normalized is None:
        return None

    foreground = normalized >= threshold
    labels, count = ndi.label(foreground, structure=np.ones((3, 3), dtype=bool))
    if count == 0:
        return None

    sizes = np.bincount(labels.ravel())
    sizes[0] = 0

    original_area = cell_width * cell_height
    min_area = max(4, int(np.ceil(0.003 * original_area)))
    max_area = int(np.floor(0.85 * original_area))

    candidate_ids = np.flatnonzero((sizes >= min_area) & (sizes <= max_area))
    original_center_x = (x0 + x1 - 1) / 2.0
    original_center_y = (y0 + y1 - 1) / 2.0
    owner_crop = owner[sy0:sy1, sx0:sx1]

    orig_clearance = 0
    if original_result["detected"]:
        orig_mask = original_result["refinement"]["mask"]
        orig_clearance = _mask_min_edge_clearance(np.asarray(orig_mask, dtype=bool))

    candidates = []

    for label_id in candidate_ids:
        component = labels == label_id
        area = int(component.sum())

        # Skip components clipped by the expanded search window itself
        if (
            component[0, :].any()
            or component[-1, :].any()
            or component[:, 0].any()
            or component[:, -1].any()
        ):
            continue

        ys_local, xs_local = np.nonzero(component)
        ys = ys_local + sy0
        xs = xs_local + sx0

        center_y = float(np.mean(ys))
        center_x = float(np.mean(xs))

        # Clamp shift to max_dx / max_dy
        dx = int(np.clip(round(center_x - original_center_x), -max_dx, max_dx))
        dy = int(np.clip(round(center_y - original_center_y), -max_dy, max_dy))

        if dx == 0 and dy == 0:
            continue

        # Must substantially overlap the original cell
        inside_original = (xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)
        if np.mean(inside_original) < 0.20:
            continue

        if _candidate_overlap_conflict(
            owner_crop=owner_crop,
            component=component,
            own_index=index,
            maximum_overlap_fraction=max_overlap_fraction,
        ):
            continue

        nx0, ny0, nx1, ny1 = x0 + dx, y0 + dy, x1 + dx, y1 + dy
        if nx0 < 0 or ny0 < 0 or nx1 > width or ny1 > height:
            continue

        # Entire threshold component must sit inside the shifted cell with >=1 px margin
        if xs.min() <= nx0 or xs.max() >= nx1 - 1 or ys.min() <= ny0 or ys.max() >= ny1 - 1:
            continue

        bbox_w = int(xs.max() - xs.min() + 1)
        bbox_h = int(ys.max() - ys.min() + 1)
        bbox_fill = area / max(bbox_w * bbox_h, 1)
        if bbox_fill < 0.28:
            continue

        band = ndi.binary_dilation(
            component,
            iterations=max(1, min(4, int(round(0.02 * min(cell_height, cell_width))))),
        ) & ~component
        if not band.any():
            continue

        contrast = float(np.median(normalized[component]) - np.median(normalized[band]))
        if contrast < 0.04:
            continue

        norm_shift = np.hypot(dx / max(cell_width, 1), dy / max(cell_height, 1))
        score = 2.0 * contrast + 0.4 * bbox_fill - 0.8 * norm_shift

        shifted_bounds = np.asarray([nx0, ny0, nx1, ny1], dtype=np.int64)
        candidates.append((score, shifted_bounds, component, center_y, center_x))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0], reverse=True)

    for recovery_score, shifted_bounds, component, center_y, center_x in candidates:
        nx0, ny0, nx1, ny1 = map(int, shifted_bounds)

        mask = np.zeros((ny1 - ny0, nx1 - nx0), dtype=bool)
        ys_local, xs_local = np.nonzero(component)
        mask[ys_local + sy0 - ny0, xs_local + sx0 - nx0] = True

        shifted_cell = roi[ny0:ny1, nx0:nx1]
        refinement = refine_boundary(cell=shifted_cell, seed_mask=mask, polarity=polarity)

        new_mask = np.asarray(refinement["mask"], dtype=bool)
        new_clearance = _mask_min_edge_clearance(new_mask)

        # Require an actual improvement if the original cell already succeeded
        if (
            original_result["detected"]
            and not original_result["touches_border"]
            and original_result["refinement"]["success"]
        ):
            if not refinement["success"] or new_clearance <= orig_clearance:
                continue

        result = {
            "detected": True,
            "center_yx": (float(center_y - ny0), float(center_x - nx0)),
            "center_roi_yx": (float(center_y), float(center_x)),
            "mask": mask,
            "score": float(recovery_score),
            "touches_border": False,
            "area_fraction": float(mask.mean()),
            "refinement": refinement,
        }
        return shifted_bounds, result

    return None


def recover_problem_cells(
    roi: np.ndarray,
    bounds: np.ndarray,
    results: list[dict],
    polarity: str,
    threshold: float,
    sigma: float,
    *,
    max_shift_fraction: float = 0.50,
    max_overlap_fraction: float = 0.10,
    edge_margin: int = 2,
) -> tuple[np.ndarray, list[dict], np.ndarray]:
    """
    Automatically shift cells whose pillar mask is missing, failed, or
    crossing / too close to the cell boundary.
    """
    if not 0 < max_shift_fraction <= 0.5:
        raise ValueError("max_shift_fraction must be in (0, 0.5].")
    if not 0 <= max_overlap_fraction < 1:
        raise ValueError("max_overlap_fraction must be in [0, 1).")
    if len(bounds) != len(results):
        raise ValueError("Bounds and results must have equal lengths.")

    adjusted_bounds = np.asarray(bounds, dtype=np.int64).copy()
    adjusted_results = list(results)
    recovered = np.zeros(len(results), dtype=bool)

    avg_cell_w = float(np.mean(adjusted_bounds[:, 2] - adjusted_bounds[:, 0]))
    max_shift_px = max(1, int(round(max_shift_fraction * avg_cell_w)))

    owner = _build_owner_map(
        image_shape=roi.shape,
        bounds=adjusted_bounds,
        results=adjusted_results,
    )

    target_indices = [
        idx for idx, res in enumerate(adjusted_results)
        if _is_problematic(res, edge_margin=edge_margin)
    ]

    for index in target_indices:
        proposal = _try_recover_cell(
            roi=roi,
            original_bounds=adjusted_bounds[index],
            original_result=adjusted_results[index],
            index=index,
            owner=owner,
            polarity=polarity,
            threshold=threshold,
            sigma=sigma,
            max_shift_px=max_shift_px,
            max_overlap_fraction=max_overlap_fraction,
        )
        if proposal is None:
            continue

        new_bounds, new_result = proposal
        owner[owner == index] = -1

        adjusted_bounds[index] = new_bounds
        adjusted_results[index] = new_result
        recovered[index] = True

        x0, y0, x1, y1 = map(int, new_bounds)
        local_owner = owner[y0:y1, x0:x1]
        mask = np.asarray(new_result["refinement"]["mask"], dtype=bool)
        local_owner[mask & (local_owner < 0)] = index

    return adjusted_bounds, adjusted_results, recovered