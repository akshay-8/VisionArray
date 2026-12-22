# Author: Akshay Sunil Bhadage
# Date: 22-Kartik-2083

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks


def estimate_pitch(profile: np.ndarray) -> float:
    """Estimate repeating spacing using FFT autocorrelation."""
    profile = np.asarray(profile, dtype=np.float64)
    profile = profile - ndi.gaussian_filter1d(
        profile, sigma=max(3.0, len(profile) / 16.0)
    )
    profile = profile - np.mean(profile)

    if np.std(profile) <= 1e-12:
        raise ValueError("The projection has insufficient variation.")

    n = len(profile)
    fft_size = 1 << (2 * n - 1).bit_length()
    spectrum = np.fft.rfft(profile, n=fft_size)
    correlation = np.fft.irfft(spectrum * np.conj(spectrum), n=fft_size)[:n]
    correlation /= np.arange(n, 0, -1)

    min_lag = max(4, n // 150)
    max_lag = max(min_lag + 2, n // 2)
    segment = correlation[min_lag:max_lag]
    peaks, _ = find_peaks(segment, prominence=0.05 * np.ptp(segment))

    if len(peaks) == 0:
        peaks, _ = find_peaks(segment)
    if len(peaks) == 0:
        raise ValueError("Could not estimate periodic spacing from the projection.")

    lags = peaks + min_lag
    strengths = correlation[lags]
    strongest = float(np.max(strengths))
    eligible = lags[strengths >= 0.45 * strongest]

    if len(eligible) == 0:
        raise ValueError("No useful autocorrelation peak was found.")

    return float(eligible[0])


def find_projection_peaks(
    profile: np.ndarray, approximate_pitch: float
) -> tuple[np.ndarray, np.ndarray]:
    """Find approximately periodic peaks in a 1D intensity projection."""
    profile = np.asarray(profile, dtype=np.float64)
    if approximate_pitch < 3:
        raise ValueError("Approximate pitch must be at least 3 pixels.")

    smoothed = ndi.gaussian_filter1d(profile, sigma=max(0.75, approximate_pitch / 12.0))
    background = ndi.gaussian_filter1d(smoothed, sigma=max(2.0, approximate_pitch * 1.5))
    filtered = smoothed - background

    low, high = np.percentile(filtered, [5, 95])
    contrast = float(high - low)
    if contrast <= 1e-12:
        raise ValueError("Projection has insufficient contrast.")

    peaks, _ = find_peaks(
        filtered,
        distance=max(1, int(round(0.65 * approximate_pitch))),
        prominence=0.14 * contrast,
    )
    return peaks.astype(int), filtered


def _score_1d_grid_count(profile: np.ndarray, count: int) -> float:
    """
    Evaluate how cleanly `count` contiguous equal cells enclose pillars
    along one axis without slicing pillars across cell borders.
    """
    n = len(profile)
    if count < 1 or count > n // 4:
        return -np.inf

    pitch = n / float(count)
    smoothed = ndi.gaussian_filter1d(profile, sigma=max(0.6, pitch / 14.0))
    bg = ndi.gaussian_filter1d(smoothed, sigma=max(2.0, pitch * 1.2))
    detrended = smoothed - bg

    lo, hi = np.percentile(detrended, [5, 95])
    if hi <= lo:
        return -np.inf
    norm = np.clip((detrended - lo) / (hi - lo), 0.0, 1.0)

    edges = np.rint(np.linspace(0, n, count + 1)).astype(int)
    contrasts = np.empty(count, dtype=np.float64)
    split_flags = np.zeros(count, dtype=np.float64)

    for k in range(count):
        a, b = int(edges[k]), int(edges[k + 1])
        w = b - a
        if w < 4:
            return -np.inf

        seg = norm[a:b]
        ew = max(1, int(round(0.16 * w)))
        c0 = max(ew, int(round(0.28 * w)))
        c1 = min(w - ew, int(round(0.72 * w)))
        if c1 <= c0:
            c0, c1 = w // 3, max(w // 3 + 1, (2 * w) // 3)

        center_val = float(np.mean(seg[c0:c1]))
        left_val = float(np.mean(seg[:ew]))
        right_val = float(np.mean(seg[-ew:]))
        edge_val = 0.5 * (left_val + right_val)

        contrasts[k] = center_val - edge_val

        # Signature of off-by-one phase drift: bright pillar halves on both walls,
        # darker gap in the middle of the cell.
        if left_val > center_val + 0.03 and right_val > center_val + 0.03:
            split_flags[k] = 1.0
        elif max(left_val, right_val) > center_val + 0.08:
            split_flags[k] = 0.5

    mean_contrast = float(np.mean(contrasts))
    p20_contrast = float(np.percentile(contrasts, 20))
    frac_centered = float(np.mean(contrasts > 0.04))
    frac_split = float(np.mean(split_flags))

    return (
        1.2 * mean_contrast
        + 1.0 * p20_contrast
        + 0.8 * frac_centered
        - 1.6 * frac_split
    )


def _candidate_counts(length: int, initial_estimates: list[int]) -> list[int]:
    """Build a bounded candidate count set around the initial guesses."""
    cands: set[int] = set()
    max_allowed = max(1, length // 5)

    for est in initial_estimates:
        if est < 1:
            continue
        span = max(3, int(round(0.20 * est)))
        lo = max(1, est - span)
        hi = min(max_allowed, est + span)
        for c in range(lo, hi + 1):
            cands.add(c)

    if not cands:
        for c in range(2, min(max_allowed, 30) + 1):
            cands.add(c)

    return sorted(cands)


def _score_2d_grid_enclosure(
    norm_image: np.ndarray, rows: int, cols: int
) -> float:
    """
    2D cell-by-cell verification: checks that each (row, col) cell encloses a
    centered circular/elliptical bright structure without bright lobes crossing
    the cell walls.
    """
    h, w = norm_image.shape
    if rows < 1 or cols < 1 or h // rows < 4 or w // cols < 4:
        return -np.inf

    y_edges = np.rint(np.linspace(0, h, rows + 1)).astype(int)
    x_edges = np.rint(np.linspace(0, w, cols + 1)).astype(int)

    # Sample evenly for very large arrays (e.g. 58x59) so verification stays instant
    r_step = max(1, rows // 14)
    c_step = max(1, cols // 14)
    sample_rows = range(0, rows, r_step)
    sample_cols = range(0, cols, c_step)

    contrasts = []
    split_penalties = []

    for r in sample_rows:
        y0, y1 = int(y_edges[r]), int(y_edges[r + 1])
        ch = y1 - y0
        if ch < 4:
            return -np.inf
        for c in sample_cols:
            x0, x1 = int(x_edges[c]), int(x_edges[c + 1])
            cw = x1 - x0
            if cw < 4:
                return -np.inf

            cell = norm_image[y0:y1, x0:x1]

            # Elliptical/circular central region vs 4 cell boundary strips
            yy, xx = np.ogrid[:ch, :cw]
            cy, cx = (ch - 1) / 2.0, (cw - 1) / 2.0
            ry, rx = max(1.0, 0.32 * ch), max(1.0, 0.32 * cw)
            center_mask = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0

            bw_y = max(1, int(round(0.12 * ch)))
            bw_x = max(1, int(round(0.12 * cw)))

            top_val = float(np.mean(cell[:bw_y, :]))
            bot_val = float(np.mean(cell[-bw_y:, :]))
            left_val = float(np.mean(cell[:, :bw_x]))
            right_val = float(np.mean(cell[:, -bw_x:]))

            center_val = float(np.mean(cell[center_mask]))
            border_val = 0.25 * (top_val + bot_val + left_val + right_val)

            contrasts.append(center_val - border_val)

            # Detect split pillar across left/right or top/bottom borders
            split_x = (left_val > center_val + 0.02) and (right_val > center_val + 0.02)
            split_y = (top_val > center_val + 0.02) and (bot_val > center_val + 0.02)
            wall_cross = max(top_val, bot_val, left_val, right_val) > center_val + 0.06
            split_penalties.append(
                1.0 if (split_x or split_y) else (0.45 if wall_cross else 0.0)
            )

    contrasts_arr = np.asarray(contrasts, dtype=np.float64)
    splits_arr = np.asarray(split_penalties, dtype=np.float64)

    return (
        1.2 * float(np.mean(contrasts_arr))
        + 1.0 * float(np.percentile(contrasts_arr, 20))
        + 0.7 * float(np.mean(contrasts_arr > 0.04))
        - 1.8 * float(np.mean(splits_arr))
    )


def auto_count_grid(
    roi: np.ndarray,
    polarity: str = "bright",
    row_pitch: float | None = None,
    col_pitch: float | None = None,
) -> dict:
    """
    Suggest rows and columns using projection autocorrelation followed by
    1D phase consistency and 2D cell-by-cell circular/elliptical enclosure verification.
    """
    image = np.asarray(roi, dtype=np.float64)
    if image.ndim != 2 or image.size == 0:
        raise ValueError("Selected image area must be a nonempty 2D image.")

    if polarity == "dark":
        image = -image

    lo, hi = np.percentile(image, [2, 98])
    if hi <= lo:
        raise ValueError("Selected image area has insufficient contrast.")
    clipped = np.clip(image, lo, hi)

    h, w = clipped.shape
    row_profile = np.mean(clipped, axis=1)
    col_profile = np.mean(clipped, axis=0)

    # 1. Gather initial pitch & peak count guesses
    row_guesses: list[int] = []
    col_guesses: list[int] = []

    try:
        r_pitch_init = row_pitch if row_pitch is not None else estimate_pitch(row_profile)
        row_guesses.append(max(1, int(round(h / r_pitch_init))))
        rp, _ = find_projection_peaks(row_profile, r_pitch_init)
        if len(rp) > 0:
            row_guesses.append(int(len(rp)))
    except ValueError:
        r_pitch_init = None

    try:
        c_pitch_init = col_pitch if col_pitch is not None else estimate_pitch(col_profile)
        col_guesses.append(max(1, int(round(w / c_pitch_init))))
        cp, _ = find_projection_peaks(col_profile, c_pitch_init)
        if len(cp) > 0:
            col_guesses.append(int(len(cp)))
    except ValueError:
        c_pitch_init = None

    # 2. Score 1D cell phase alignment around initial guesses to shortlist top candidates
    r_cands = _candidate_counts(h, row_guesses)
    c_cands = _candidate_counts(w, col_guesses)

    r_scored = sorted(
        ((_score_1d_grid_count(row_profile, r), r) for r in r_cands),
        key=lambda item: item[0],
        reverse=True,
    )
    c_scored = sorted(
        ((_score_1d_grid_count(col_profile, c), c) for c in c_cands),
        key=lambda item: item[0],
        reverse=True,
    )

    top_rows = [r for score, r in r_scored[:5] if np.isfinite(score)]
    top_cols = [c for score, c in c_scored[:5] if np.isfinite(score)]

    if not top_rows or not top_cols:
        raise ValueError("Could not identify a periodic pillar grid in the selected area.")

    # 3. 2D cell-by-cell circular/elliptical enclosure verification
    norm_2d = (clipped - lo) / (hi - lo)
    approx_cell = min(h / max(top_rows[0], 1), w / max(top_cols[0], 1))
    norm_2d = ndi.gaussian_filter(norm_2d, sigma=max(0.6, min(2.0, approx_cell / 12.0)))

    best_score = -np.inf
    best_r, best_c = top_rows[0], top_cols[0]

    for r in top_rows:
        for c in top_cols:
            s2d = _score_2d_grid_enclosure(norm_2d, r, c)
            # Combine 2D enclosure score with 1D scores
            s1d_r = dict((cnt, sc) for sc, cnt in r_scored)[r]
            s1d_c = dict((cnt, sc) for sc, cnt in c_scored)[c]
            total = 2.0 * s2d + 0.5 * (s1d_r + s1d_c)
            if total > best_score:
                best_score = total
                best_r, best_c = r, c

    final_r_pitch = h / float(best_r)
    final_c_pitch = w / float(best_c)

    try:
        row_peaks, row_filtered = find_projection_peaks(row_profile, final_r_pitch)
    except ValueError:
        row_peaks = np.rint(np.linspace(0, h - 1, best_r)).astype(int)
        row_filtered = row_profile

    try:
        col_peaks, col_filtered = find_projection_peaks(col_profile, final_c_pitch)
    except ValueError:
        col_peaks = np.rint(np.linspace(0, w - 1, best_c)).astype(int)
        col_filtered = col_profile

    return {
        "rows": int(best_r),
        "columns": int(best_c),
        "row_pitch": float(final_r_pitch),
        "col_pitch": float(final_c_pitch),
        "row_peaks": row_peaks,
        "col_peaks": col_peaks,
        "row_filtered": row_filtered,
        "col_filtered": col_filtered,
    }