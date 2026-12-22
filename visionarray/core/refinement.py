# Author: Akshay Sunil Bhadage
# Date: 22-Kartik-2083

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks


def _fallback(
    seed_mask: np.ndarray,
    reason: str,
    *,
    valid_fraction: float = 0.0,
    center_yx: tuple[float, float] = (np.nan, np.nan),
) -> dict:
    """
    Return the seed unchanged when refinement is unreliable.
    """
    return {
        "mask": seed_mask.copy(),
        "success": False,
        "reason": reason,
        "valid_fraction": float(valid_fraction),
        "center_yx": center_yx,
        "median_prominence": np.nan,
    }


def refine_boundary(
    cell: np.ndarray,
    seed_mask: np.ndarray,
    polarity: str = "bright",
    *,
    n_rays: int = 120,
    max_search_pixels: float = 7.0,
    sample_step: float = 0.5,
    smoothing_sigma: float = 0.75,
    min_prominence: float = 0.03,
    min_valid_fraction: float = 0.65,
    angular_smoothing_rays: float = 2.0,
) -> dict:
    """
    Refine a seed mask toward a nearby intensity valley.

    For bright polarity, the method looks for dark local minima just
    outside the seed boundary. For dark polarity, intensities are
    inverted first, so the method looks for a bright surrounding ring.

    Parameters
    ----------
    cell:
        Original 2D working-image values for one grid cell.

    seed_mask:
        Boolean threshold-derived mask within the cell.

    polarity:
        "bright" for a bright pillar center surrounded by a dark ring;
        "dark" for the inverse contrast.

    n_rays:
        Number of angular intensity profiles.

    max_search_pixels:
        Maximum distance to search beyond the seed boundary on each ray.

    sample_step:
        Spacing between samples along a ray, in pixels.

    smoothing_sigma:
        Gaussian smoothing applied before measuring intensity profiles.

    min_prominence:
        Minimum normalized prominence of a valley. This is a heuristic,
        not a calibrated confidence level.

    min_valid_fraction:
        Minimum fraction of rays that must contain an acceptable valley.

    angular_smoothing_rays:
        Circular Gaussian smoothing of detected radii, in ray samples.

    Returns
    -------
    dict:
        mask:
            Refined boolean mask, or the seed mask if refinement failed.

        success:
            Whether refinement passed its quality checks.

        reason:
            Short status string.

        valid_fraction:
            Fraction of rays with an accepted valley before interpolation.

        center_yx:
            Local center used for ray sampling.

        median_prominence:
            Median prominence of accepted valleys, or NaN.

    Notes
    -----
    - No ellipse is fitted.
    - Missing ray locations are interpolated only when enough other rays
      contain acceptable valleys.
    - The output includes the seed, so refinement does not remove seed
      pixels.
    - A successful result is still a proposal, not proof of a correct
      physical boundary.
    """
    cell = np.asarray(cell)
    seed_mask = np.asarray(seed_mask, dtype=bool)

    if cell.ndim != 2 or seed_mask.shape != cell.shape:
        raise ValueError("cell and seed_mask must have the same 2D shape.")

    if polarity not in {"bright", "dark"}:
        raise ValueError("polarity must be 'bright' or 'dark'.")

    if n_rays < 8:
        raise ValueError("n_rays must be at least 8.")

    if max_search_pixels <= 0 or sample_step <= 0:
        raise ValueError("Search distance and sample step must be positive.")

    if smoothing_sigma < 0 or angular_smoothing_rays < 0:
        raise ValueError("Smoothing values must be nonnegative.")

    if min_prominence < 0:
        raise ValueError("min_prominence must be nonnegative.")

    if not 0 < min_valid_fraction <= 1:
        raise ValueError("min_valid_fraction must be in (0, 1].")

    if not seed_mask.any():
        return _fallback(seed_mask, "empty_seed")

    if not np.isfinite(cell).all():
        return _fallback(seed_mask, "nonfinite_image")

    # A seed touching the cell edge cannot reliably be expanded.
    if (
        seed_mask[0, :].any()
        or seed_mask[-1, :].any()
        or seed_mask[:, 0].any()
        or seed_mask[:, -1].any()
    ):
        return _fallback(seed_mask, "seed_touches_cell_edge")

    height, width = cell.shape

    image = cell.astype(np.float64)

    if smoothing_sigma > 0:
        image = ndi.gaussian_filter(image, sigma=smoothing_sigma)

    lo, hi = np.percentile(image, [5, 95])

    if hi <= lo:
        return _fallback(seed_mask, "insufficient_contrast")

    normalized = np.clip((image - lo) / (hi - lo), 0.0, 1.0)

    if polarity == "dark":
        normalized = 1.0 - normalized

    # Start near the seed centroid. If the centroid is not itself inside
    # the seed, choose the closest seed pixel.
    seed_y, seed_x = np.nonzero(seed_mask)

    centroid_y = float(np.mean(seed_y))
    centroid_x = float(np.mean(seed_x))

    nearest = np.argmin(
        (seed_y - centroid_y) ** 2
        + (seed_x - centroid_x) ** 2
    )

    center_y = float(seed_y[nearest])
    center_x = float(seed_x[nearest])
    center_yx = (center_y, center_x)

    angles = np.linspace(
        0.0,
        2.0 * np.pi,
        n_rays,
        endpoint=False,
    )

    # Enough samples to reach any point in the cell.
    max_radius = float(np.hypot(height, width))
    all_radii = np.arange(0.0, max_radius + sample_step, sample_step)

    valley_radii = np.full(n_rays, np.nan, dtype=np.float64)
    prominences = np.full(n_rays, np.nan, dtype=np.float64)

    seed_float = seed_mask.astype(np.uint8)

    for index, angle in enumerate(angles):
        ray_y = center_y + all_radii * np.sin(angle)
        ray_x = center_x + all_radii * np.cos(angle)

        inside = (
            (ray_y >= 0)
            & (ray_y <= height - 1)
            & (ray_x >= 0)
            & (ray_x <= width - 1)
        )

        # A ray starting inside a rectangle exits it only once.
        radii = all_radii[inside]
        ys = ray_y[inside]
        xs = ray_x[inside]

        if len(radii) < 5:
            continue

        # Nearest-neighbor sampling for the binary seed.
        seed_profile = ndi.map_coordinates(
            seed_float,
            [ys, xs],
            order=0,
            mode="constant",
            cval=0,
            prefilter=False,
        ).astype(bool)

        outside_indices = np.flatnonzero(~seed_profile)

        if len(outside_indices) == 0:
            continue

        first_outside = int(outside_indices[0])

        if first_outside == 0:
            continue

        # Approximate the first boundary crossing along this ray.
        seed_radius = float(radii[first_outside - 1])

        # Include a little interior context so a valley near the seed
        # boundary can have measurable prominence.
        profile_limit = seed_radius + max_search_pixels

        use = radii <= profile_limit

        radii = radii[use]
        ys = ys[use]
        xs = xs[use]

        if len(radii) < 5:
            continue

        intensity_profile = ndi.map_coordinates(
            normalized,
            [ys, xs],
            order=1,
            mode="nearest",
            prefilter=False,
        )

        # Minima of intensity are peaks of negative intensity.
        peak_indices, properties = find_peaks(
            -intensity_profile,
            prominence=min_prominence,
        )

        if len(peak_indices) == 0:
            continue

        # Prefer the first sufficiently prominent valley near or just
        # outside the seed boundary, rather than the deepest valley
        # anywhere in the cell.
        eligible = (
            radii[peak_indices] >= max(0.0, seed_radius - 0.5)
        ) & (
            radii[peak_indices] <= seed_radius + max_search_pixels
        )

        eligible_positions = np.flatnonzero(eligible)

        if len(eligible_positions) == 0:
            continue

        chosen_position = int(eligible_positions[0])
        chosen_index = int(peak_indices[chosen_position])

        valley_radii[index] = float(radii[chosen_index])
        prominences[index] = float(
            properties["prominences"][chosen_position]
        )

    valid = np.isfinite(valley_radii)
    valid_fraction = float(np.mean(valid))

    if valid_fraction < min_valid_fraction:
        return _fallback(
            seed_mask,
            "insufficient_valleys",
            valid_fraction=valid_fraction,
            center_yx=center_yx,
        )

    valid_indices = np.flatnonzero(valid)

    # Circular interpolation for rays where no acceptable minimum was
    # found. Extend indices by ±n_rays to join the 0/2π seam.
    extended_indices = np.concatenate(
        (
            valid_indices - n_rays,
            valid_indices,
            valid_indices + n_rays,
        )
    )

    extended_values = np.concatenate(
        (
            valley_radii[valid],
            valley_radii[valid],
            valley_radii[valid],
        )
    )

    interpolated_radii = np.interp(
        np.arange(n_rays),
        extended_indices,
        extended_values,
    )

    if angular_smoothing_rays > 0:
        interpolated_radii = ndi.gaussian_filter1d(
            interpolated_radii,
            sigma=angular_smoothing_rays,
            mode="wrap",
        )

    # Convert the radial contour into a pixel mask.
    yy, xx = np.indices(cell.shape)

    dy = yy - center_y
    dx = xx - center_x

    pixel_radius = np.hypot(dy, dx)
    pixel_angle = np.mod(np.arctan2(dy, dx), 2.0 * np.pi)

    angle_positions = pixel_angle * n_rays / (2.0 * np.pi)

    contour_radius = np.interp(
        angle_positions.ravel(),
        np.arange(n_rays + 1),
        np.r_[interpolated_radii, interpolated_radii[0]],
    ).reshape(cell.shape)

    refined_mask = pixel_radius <= contour_radius

    # Preserve the original seed even if smoothing or a local valley
    # places part of the radial contour slightly inside it.
    refined_mask |= seed_mask

    if (
        refined_mask[0, :].any()
        or refined_mask[-1, :].any()
        or refined_mask[:, 0].any()
        or refined_mask[:, -1].any()
    ):
        return _fallback(
            seed_mask,
            "refined_mask_touches_cell_edge",
            valid_fraction=valid_fraction,
            center_yx=center_yx,
        )

    return {
        "mask": refined_mask,
        "success": True,
        "reason": "ok",
        "valid_fraction": valid_fraction,
        "center_yx": center_yx,
        "median_prominence": float(np.median(prominences[valid])),
    }