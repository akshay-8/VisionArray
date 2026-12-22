# Author: Akshay Sunil Bhadage
# Date: 22-Kartik-2083

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import differential_evolution, minimize


# Small inward margin in pixels. This reduces sensitivity to floating
# point rounding when the ellipse touches a mask boundary.
SAFETY_MARGIN_PIXELS = 1e-6


def _wrap_angle(theta: float) -> float:
    """
    Normalize an unoriented ellipse angle to [-pi/2, pi/2).

    Ellipse major-axis directions separated by 180 degrees are equivalent.
    """
    return float((theta + np.pi / 2.0) % np.pi - np.pi / 2.0)


def _quadratic_coefficients(
    theta: float,
    ratio: float,
) -> tuple[float, float, float]:
    """
    Coefficients of the normalized ellipse metric:

        Q(dx, dy) = A*dx² + 2*B*dx*dy + C*dy²

    An ellipse with semi-major axis a and semi-minor axis b = ratio*a
    satisfies:

        Q(dx, dy) <= a²
    """
    cosine = np.cos(theta)
    sine = np.sin(theta)

    inverse_ratio_squared = 1.0 / (ratio * ratio)

    a_coef = (
        cosine * cosine
        + sine * sine * inverse_ratio_squared
    )

    b_coef = (
        cosine * sine * (1.0 - inverse_ratio_squared)
    )

    c_coef = (
        sine * sine
        + cosine * cosine * inverse_ratio_squared
    )

    return float(a_coef), float(b_coef), float(c_coef)


def _nearest_invalid_squares(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Return centers of background pixels adjacent to the foreground mask.

    These pixel squares form the internal boundary of the mask. The
    exterior of the crop is handled separately by _maximum_major_axis.
    """
    adjacent = ndi.binary_dilation(
        mask,
        structure=np.ones((3, 3), dtype=bool),
    ) & ~mask

    ys, xs = np.nonzero(adjacent)

    return xs.astype(np.float64), ys.astype(np.float64)


def _minimum_metric_to_squares(
    cx: float,
    cy: float,
    a_coef: float,
    b_coef: float,
    c_coef: float,
    square_x: np.ndarray,
    square_y: np.ndarray,
) -> float:
    """
    Compute the minimum quadratic metric Q from (cx, cy) to a set of
    axis-aligned unit pixel squares.

    Each square is centered at (square_x, square_y) and extends by
    0.5 pixels in both directions.

    For a positive-definite quadratic, the minimum over a rectangle is
    either inside the rectangle or on one of its four edges. The edge
    minima are obtained analytically and clipped to the edge endpoints.
    """
    if len(square_x) == 0:
        return np.inf

    x_left = square_x - 0.5
    x_right = square_x + 0.5
    y_top = square_y - 0.5
    y_bottom = square_y + 0.5

    inside_square = (
        (cx >= x_left)
        & (cx <= x_right)
        & (cy >= y_top)
        & (cy <= y_bottom)
    )

    if np.any(inside_square):
        return 0.0

    def metric(dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
        return (
            a_coef * dx * dx
            + 2.0 * b_coef * dx * dy
            + c_coef * dy * dy
        )

    # On each vertical edge, optimize y and clip it to the edge segment.
    dx_left = x_left - cx
    dy_left = np.clip(
        -(b_coef / c_coef) * dx_left,
        y_top - cy,
        y_bottom - cy,
    )

    dx_right = x_right - cx
    dy_right = np.clip(
        -(b_coef / c_coef) * dx_right,
        y_top - cy,
        y_bottom - cy,
    )

    # On each horizontal edge, optimize x and clip it to the edge segment.
    dy_top = y_top - cy
    dx_top = np.clip(
        -(b_coef / a_coef) * dy_top,
        x_left - cx,
        x_right - cx,
    )

    dy_bottom = y_bottom - cy
    dx_bottom = np.clip(
        -(b_coef / a_coef) * dy_bottom,
        x_left - cx,
        x_right - cx,
    )

    minimum = min(
        float(np.min(metric(dx_left, dy_left))),
        float(np.min(metric(dx_right, dy_right))),
        float(np.min(metric(dx_top, dy_top))),
        float(np.min(metric(dx_bottom, dy_bottom))),
    )

    return max(0.0, minimum)


def _maximum_major_axis(
    mask: np.ndarray,
    background_x: np.ndarray,
    background_y: np.ndarray,
    cx: float,
    cy: float,
    theta: float,
    ratio: float,
) -> float:
    """
    Compute the largest feasible semi-major axis for a fixed center,
    orientation, and minor/major ratio.

    The limiting distance is calculated analytically in the ellipse
    metric to:

    1. Background pixel squares adjacent to the mask.
    2. The four exterior half-planes outside the crop.

    A small safety margin is subtracted from the result.
    """
    height, width = mask.shape

    # A center must be inside a foreground pixel square.
    pixel_x = int(np.floor(cx + 0.5))
    pixel_y = int(np.floor(cy + 0.5))

    if not (0 <= pixel_x < width and 0 <= pixel_y < height):
        return 0.0

    if not mask[pixel_y, pixel_x]:
        return 0.0

    a_coef, b_coef, c_coef = _quadratic_coefficients(
        theta=theta,
        ratio=ratio,
    )

    # Distance to internal background squares.
    min_q = _minimum_metric_to_squares(
        cx=cx,
        cy=cy,
        a_coef=a_coef,
        b_coef=b_coef,
        c_coef=c_coef,
        square_x=background_x,
        square_y=background_y,
    )

    # Distance to the crop exterior. The exterior is the union of four
    # half-planes whose boundaries lie on the outer pixel edges.
    #
    # For a fixed x displacement, minimizing Q over y gives:
    #   Q_min = (A - B²/C) * dx²
    #
    # The analogous expression applies to horizontal boundaries.
    vertical_factor = a_coef - b_coef * b_coef / c_coef
    horizontal_factor = c_coef - b_coef * b_coef / a_coef

    left_distance = cx + 0.5
    right_distance = width - 0.5 - cx
    top_distance = cy + 0.5
    bottom_distance = height - 0.5 - cy

    exterior_q = min(
        vertical_factor * left_distance * left_distance,
        vertical_factor * right_distance * right_distance,
        horizontal_factor * top_distance * top_distance,
        horizontal_factor * bottom_distance * bottom_distance,
    )

    min_q = min(min_q, max(0.0, exterior_q))

    if not np.isfinite(min_q) or min_q <= 0.0:
        return 0.0

    return max(0.0, float(np.sqrt(min_q)) - SAFETY_MARGIN_PIXELS)


def _initial_geometry(mask: np.ndarray) -> tuple[float, float, float, float]:
    """
    Estimate a starting center, orientation, and axis ratio from the
    second moments of the mask pixels.
    """
    ys, xs = np.nonzero(mask)

    cx = float(np.mean(xs))
    cy = float(np.mean(ys))

    points = np.column_stack((xs - cx, ys - cy)).astype(np.float64)

    covariance = points.T @ points / max(len(points), 1)

    eigenvalues, eigenvectors = np.linalg.eigh(covariance)

    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    major_vector = eigenvectors[:, 0]

    theta = _wrap_angle(
        float(np.arctan2(major_vector[1], major_vector[0]))
    )

    if eigenvalues[0] > 0:
        ratio = float(
            np.sqrt(max(eigenvalues[1], 0.0) / eigenvalues[0])
        )
    else:
        ratio = 1.0

    ratio = float(np.clip(ratio, 0.15, 1.0))

    # For concave or irregular masks the centroid may not be foreground.
    # Move the starting point to the nearest foreground pixel if needed.
    px = int(np.floor(cx + 0.5))
    py = int(np.floor(cy + 0.5))

    if (
        py < 0
        or py >= mask.shape[0]
        or px < 0
        or px >= mask.shape[1]
        or not mask[py, px]
    ):
        nearest = np.argmin((xs - cx) ** 2 + (ys - cy) ** 2)
        cx = float(xs[nearest])
        cy = float(ys[nearest])

    return cx, cy, theta, ratio


def fit_inscribed_ellipse(
    mask: np.ndarray,
    *,
    method: str = "fast",
    min_axis_ratio: float = 0.15,
    max_iterations: int = 100,
    random_seed: int = 0,
) -> dict:
    """
    Fit a maximum-area ellipse constrained to remain within a binary mask.

    Parameters
    ----------
    mask:
        2D boolean mask. Each True pixel represents a square pixel area.

    method:
        "fast": bounded Powell optimization from two orientations.
        "thorough": differential evolution followed by Powell refinement.

    min_axis_ratio:
        Minimum permitted b/a. This prevents extremely thin degenerate
        ellipses. Lower it if genuinely very elongated pillars require it.

    max_iterations:
        Maximum optimizer iterations. In "thorough" mode this applies to
        both differential evolution and the final local refinement.

    random_seed:
        Seed used by differential evolution for reproducibility.

    Returns
    -------
    Dictionary containing success, status, center, axes, angle, and area.

    Notes
    -----
    The optimization is numerical and is not guaranteed to find the
    globally largest ellipse. The containment calculation is analytical
    for the pixel-square mask representation, apart from floating-point
    precision and the small safety margin.
    """
    mask = np.asarray(mask, dtype=bool)

    if mask.ndim != 2 or mask.size == 0:
        raise ValueError("mask must be a nonempty 2D array.")

    if method not in {"fast", "thorough"}:
        raise ValueError("method must be 'fast' or 'thorough'.")

    if not 0.0 < min_axis_ratio <= 1.0:
        raise ValueError("min_axis_ratio must be in (0, 1].")

    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1.")

    if np.count_nonzero(mask) < 5:
        return {
            "success": False,
            "status": "mask_too_small",
        }

    height, width = mask.shape

    background_x, background_y = _nearest_invalid_squares(mask)

    cx0, cy0, theta0, ratio0 = _initial_geometry(mask)
    ratio0 = float(np.clip(ratio0, min_axis_ratio, 1.0))

    bounds = [
        (-0.5 + 1e-8, width - 0.5 - 1e-8),   # cx
        (-0.5 + 1e-8, height - 0.5 - 1e-8),  # cy
        (-np.pi / 2.0, np.pi / 2.0),          # theta
        (min_axis_ratio, 1.0),                 # b/a
    ]

    def objective(parameters: np.ndarray) -> float:
        cx, cy, theta, ratio = map(float, parameters)

        semi_major = _maximum_major_axis(
            mask=mask,
            background_x=background_x,
            background_y=background_y,
            cx=cx,
            cy=cy,
            theta=theta,
            ratio=ratio,
        )

        if semi_major <= 0:
            return 1e12

        # Maximizing area is equivalent to minimizing -a²*(b/a).
        # π is omitted because it does not change the optimum.
        return -(semi_major * semi_major * ratio)

    initial = np.asarray(
        [cx0, cy0, theta0, ratio0],
        dtype=np.float64,
    )

    # Preserve the initial candidate even if an optimizer fails to
    # improve it or stops because of its iteration limit.
    candidates = [(objective(initial), initial, "initial")]

    if method == "fast":
        starting_angles = [
            theta0,
            _wrap_angle(theta0 + np.pi / 2.0),
        ]

        for angle in starting_angles:
            start = np.asarray(
                [cx0, cy0, angle, ratio0],
                dtype=np.float64,
            )

            result = minimize(
                objective,
                start,
                method="Powell",
                bounds=bounds,
                options={
                    "maxiter": max_iterations,
                    "xtol": 1e-3,
                    "ftol": 1e-5,
                },
            )

            if np.isfinite(result.fun):
                candidates.append(
                    (float(result.fun), result.x.copy(), "powell")
                )

    else:
        global_result = differential_evolution(
            objective,
            bounds=bounds,
            seed=random_seed,
            maxiter=max_iterations,
            popsize=8,
            polish=False,
            updating="immediate",
        )

        if np.isfinite(global_result.fun):
            candidates.append(
                (
                    float(global_result.fun),
                    global_result.x.copy(),
                    "differential_evolution",
                )
            )

            local_result = minimize(
                objective,
                global_result.x,
                method="Powell",
                bounds=bounds,
                options={
                    "maxiter": max_iterations,
                    "xtol": 1e-3,
                    "ftol": 1e-5,
                },
            )

            if np.isfinite(local_result.fun):
                candidates.append(
                    (
                        float(local_result.fun),
                        local_result.x.copy(),
                        "differential_evolution_plus_powell",
                    )
                )

    best_objective, best_parameters, optimizer_used = min(
        candidates,
        key=lambda item: item[0],
    )

    cx, cy, theta, ratio = map(float, best_parameters)
    theta = _wrap_angle(theta)

    semi_major = _maximum_major_axis(
        mask=mask,
        background_x=background_x,
        background_y=background_y,
        cx=cx,
        cy=cy,
        theta=theta,
        ratio=ratio,
    )

    if (
        best_objective >= 0
        or not np.isfinite(semi_major)
        or semi_major <= 0
    ):
        return {
            "success": False,
            "status": "no_feasible_ellipse",
        }

    semi_minor = semi_major * ratio
    ellipse_area = np.pi * semi_major * semi_minor

    # Each True pixel represents one square pixel of area.
    mask_area = float(np.count_nonzero(mask))

    return {
        "success": True,
        "status": "ok",
        "optimizer_used": optimizer_used,
        "center_x_cell_px": cx,
        "center_y_cell_px": cy,
        "semi_major_px": semi_major,
        "semi_minor_px": semi_minor,
        "major_axis_px": 2.0 * semi_major,
        "minor_axis_px": 2.0 * semi_minor,
        # Image coordinates: x right, y down.
        "angle_image_deg": float(np.degrees(theta)),
        "axis_ratio": ratio,
        "ellipticity_one_minus_ratio": 1.0 - ratio,
        "eccentricity": float(np.sqrt(max(0.0, 1.0 - ratio * ratio))),
        "ellipse_area_px2": float(ellipse_area),
        "mask_area_px2": mask_area,
        "ellipse_to_mask_area_ratio": float(ellipse_area / mask_area),
    }


def _load_inputs(output_dir: Path):
    npz_path = output_dir / "pillars.npz"
    metadata_path = output_dir / "metadata.json"

    if not npz_path.exists():
        raise FileNotFoundError(f"Could not find {npz_path}")

    if not metadata_path.exists():
        raise FileNotFoundError(f"Could not find {metadata_path}")

    with np.load(npz_path, allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}

    required = {
        "refined_masks",
        "refinement_success",
        "valid",
        "bounds_image_xyxy",
        "row_indices",
        "column_indices",
    }

    missing = sorted(required - data.keys())

    if missing:
        raise ValueError(
            "The saved analysis is missing required arrays: "
            + ", ".join(missing)
            + ". Run and save the refinement stage first."
        )

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    try:
        um_per_pixel = float(
            metadata["calibration"]["um_per_pixel"]
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "metadata.json does not contain a valid um_per_pixel value."
        ) from exc

    if not np.isfinite(um_per_pixel) or um_per_pixel <= 0:
        raise ValueError("um_per_pixel must be finite and positive.")

    return data, metadata, um_per_pixel


def fit_saved_analysis(
    output_dir: Path,
    *,
    method: str,
    include_fallbacks: bool,
    min_axis_ratio: float,
    max_iterations: int,
    random_seed: int,
    progress_callback=None,
) -> None:
    """
    Fit saved masks and write ellipse_fits.csv, ellipse_fits.npz,
    and ellipse_fit_metadata.json.
    """
    data, _metadata, um_per_pixel = _load_inputs(output_dir)

    masks = data["refined_masks"]
    valid = data["valid"]
    refinement_success = data["refinement_success"]
    bounds_image = data["bounds_image_xyxy"]
    rows = data["row_indices"]
    columns = data["column_indices"]

    count = len(masks)

    if not all(
        len(array) == count
        for array in (
            valid,
            refinement_success,
            bounds_image,
            rows,
            columns,
        )
    ):
        raise ValueError("Saved arrays have inconsistent cell counts.")

    if masks.shape != valid.shape:
        raise ValueError("refined_masks and valid must have the same shape.")

    field_names = [
        "cell_index",
        "row",
        "column",
        "status",
        "mask_source",
        "optimizer_used",
        "center_x_cell_px",
        "center_y_cell_px",
        "center_x_image_px",
        "center_y_image_px",
        "semi_major_px",
        "semi_minor_px",
        "major_axis_px",
        "minor_axis_px",
        "major_axis_um",
        "minor_axis_um",
        "angle_image_deg",
        "angle_cartesian_deg",
        "axis_ratio",
        "ellipticity_one_minus_ratio",
        "eccentricity",
        "ellipse_area_px2",
        "ellipse_area_um2",
        "mask_area_px2",
        "ellipse_to_mask_area_ratio",
    ]

    records = []
    # Throttle callback slightly only for very large grids so UI stays ultra-smooth
    report_stride = max(1, count // 200)

    for index in range(count):
        record = {name: np.nan for name in field_names}

        record.update(
            {
                "cell_index": index,
                "row": int(rows[index]),
                "column": int(columns[index]),
                "status": "",
                "mask_source": "",
                "optimizer_used": "",
            }
        )

        is_refined = bool(refinement_success[index])

        if not is_refined and not include_fallbacks:
            record["status"] = "skipped_refinement_failed"
            record["mask_source"] = "seed_fallback"
            records.append(record)
        else:
            record["mask_source"] = (
                "refined" if is_refined else "seed_fallback"
            )

            mask = np.asarray(masks[index], dtype=bool)
            mask = mask & np.asarray(valid[index], dtype=bool)

            if not mask.any():
                record["status"] = "empty_mask"
                records.append(record)
            else:
                result = fit_inscribed_ellipse(
                    mask,
                    method=method,
                    min_axis_ratio=min_axis_ratio,
                    max_iterations=max_iterations,
                    random_seed=random_seed + index,
                )

                if not result["success"]:
                    record["status"] = result["status"]
                    records.append(record)
                else:
                    x0, y0, _x1, _y1 = map(int, bounds_image[index])

                    record.update(
                        {
                            "status": "ok",
                            "optimizer_used": result["optimizer_used"],
                            "center_x_cell_px": result["center_x_cell_px"],
                            "center_y_cell_px": result["center_y_cell_px"],
                            "center_x_image_px": (
                                x0 + result["center_x_cell_px"]
                            ),
                            "center_y_image_px": (
                                y0 + result["center_y_cell_px"]
                            ),
                            "semi_major_px": result["semi_major_px"],
                            "semi_minor_px": result["semi_minor_px"],
                            "major_axis_px": result["major_axis_px"],
                            "minor_axis_px": result["minor_axis_px"],
                            "major_axis_um": (
                                result["major_axis_px"] * um_per_pixel
                            ),
                            "minor_axis_um": (
                                result["minor_axis_px"] * um_per_pixel
                            ),
                            "angle_image_deg": result["angle_image_deg"],
                            "angle_cartesian_deg": float(
                                np.degrees(
                                    _wrap_angle(
                                        -np.radians(result["angle_image_deg"])
                                    )
                                )
                            ),
                            "axis_ratio": result["axis_ratio"],
                            "ellipticity_one_minus_ratio": (
                                result["ellipticity_one_minus_ratio"]
                            ),
                            "eccentricity": result["eccentricity"],
                            "ellipse_area_px2": result["ellipse_area_px2"],
                            "ellipse_area_um2": (
                                result["ellipse_area_px2"] * um_per_pixel**2
                            ),
                            "mask_area_px2": result["mask_area_px2"],
                            "ellipse_to_mask_area_ratio": (
                                result["ellipse_to_mask_area_ratio"]
                            ),
                        }
                    )
                    records.append(record)

        done = index + 1
        if progress_callback is not None and (done % report_stride == 0 or done == count):
            progress_callback(done, count, f"Fitting ellipses: {done}/{count} cells...")

        if done % 100 == 0:
            print(f"Processed {done}/{count} cells...")

    csv_path = output_dir / "ellipse_fits.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=field_names)
        writer.writeheader()
        writer.writerows(records)

    arrays = {}
    string_fields = {"status", "mask_source", "optimizer_used"}
    integer_fields = {"cell_index", "row", "column"}

    for name in field_names:
        values = [record[name] for record in records]

        if name in string_fields:
            arrays[name] = np.asarray(values, dtype=str)
        elif name in integer_fields:
            arrays[name] = np.asarray(values, dtype=np.int64)
        else:
            arrays[name] = np.asarray(values, dtype=np.float64)

    np.savez_compressed(
        output_dir / "ellipse_fits.npz",
        **arrays,
    )

    successful = sum(record["status"] == "ok" for record in records)

    fit_metadata = {
        "method": "maximum_area_inscribed_ellipse",
        "optimizer_mode": method,
        "min_axis_ratio": min_axis_ratio,
        "max_iterations": max_iterations,
        "random_seed": random_seed,
        "safety_margin_pixels": SAFETY_MARGIN_PIXELS,
        "include_seed_fallbacks": include_fallbacks,
        "um_per_pixel": um_per_pixel,
        "number_of_cells": count,
        "number_of_successful_fits": successful,
        "pixel_geometry": (
            "Each selected pixel is a unit square centered on its "
            "integer pixel coordinate."
        ),
        "axis_convention": (
            "major_axis and minor_axis are full diameters, not "
            "semi-axis lengths."
        ),
        "angle_convention": (
            "angle_image_deg uses x right and y down. "
            "angle_cartesian_deg uses x right and y up. "
            "Both represent an unoriented major axis modulo 180 degrees."
        ),
        "ellipticity_definition": "1 - minor_axis / major_axis",
        "eccentricity_definition": "sqrt(1 - (minor_axis / major_axis)^2)",
        "limitations": (
            "Numerical optimization is not guaranteed globally optimal. "
            "Containment is relative to the selected mask, not necessarily "
            "the true physical pillar boundary."
        ),
    }

    (output_dir / "ellipse_fit_metadata.json").write_text(
        json.dumps(fit_metadata, indent=2),
        encoding="utf-8",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fit maximum-area inscribed ellipses to saved pillar masks."
        )
    )

    parser.add_argument(
        "output_dir",
        type=Path,
        help="Directory containing pillars.npz and metadata.json",
    )

    parser.add_argument(
        "--method",
        choices=["fast", "thorough"],
        default="fast",
        help="Optimizer mode; default: fast",
    )

    parser.add_argument(
        "--include-fallbacks",
        action="store_true",
        help=(
            "Also fit seed masks where boundary refinement failed. "
            "These results are labeled seed_fallback."
        ),
    )

    parser.add_argument(
        "--min-axis-ratio",
        type=float,
        default=0.15,
        help="Minimum minor/major axis ratio; default: 0.15",
    )

    parser.add_argument(
        "--max-iterations",
        type=int,
        default=100,
        help="Maximum optimizer iterations; default: 100",
    )

    parser.add_argument(
        "--random-seed",
        type=int,
        default=0,
        help="Random seed for thorough optimization; default: 0",
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    fit_saved_analysis(
        output_dir=args.output_dir,
        method=args.method,
        include_fallbacks=args.include_fallbacks,
        min_axis_ratio=args.min_axis_ratio,
        max_iterations=args.max_iterations,
        random_seed=args.random_seed,
    )


if __name__ == "__main__":
    main()