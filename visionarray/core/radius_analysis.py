from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


@dataclass(frozen=True)
class RadiusData:
    """
    Radius matrices in micrometers.

    Matrix indexing:

        matrix[row, column]

    Missing, skipped, or excluded fits are represented by NaN.
    """

    long_um: np.ndarray
    short_um: np.ndarray
    total_cells: int
    included_cells: int
    excluded_cells: int


@dataclass(frozen=True)
class LinearFit:
    """Ordinary least-squares fit to group means."""

    slope: float
    intercept: float
    r_squared: float
    number_of_points: int


def load_radius_data(
    fit_file: str | Path,
    *,
    include_fallbacks: bool = False,
) -> RadiusData:
    """
    Read ellipse_fits.npz and construct row/column radius matrices.

    The saved major_axis_um and minor_axis_um are full axis lengths.
    They are divided by two to obtain the radii.
    """
    fit_file = Path(fit_file)

    if not fit_file.exists():
        raise FileNotFoundError(
            f"Could not find ellipse-fit results: {fit_file}\n"
            "Run the ellipse fitting stage first."
        )

    required = {
        "row",
        "column",
        "status",
        "mask_source",
        "major_axis_um",
        "minor_axis_um",
    }

    with np.load(fit_file, allow_pickle=False) as archive:
        missing = sorted(required - set(archive.files))

        if missing:
            raise ValueError(
                "The ellipse results are missing required arrays: "
                + ", ".join(missing)
            )

        arrays = {
            name: np.asarray(archive[name])
            for name in required
        }

    lengths = {name: len(array) for name, array in arrays.items()}

    if len(set(lengths.values())) != 1:
        raise ValueError(
            f"Ellipse result arrays have inconsistent lengths: {lengths}"
        )

    total = lengths["row"]

    if total == 0:
        raise ValueError("The ellipse results contain no cells.")

    for name, array in arrays.items():
        if array.ndim != 1:
            raise ValueError(f"Expected '{name}' to be a 1D array.")

    row_values = arrays["row"]
    column_values = arrays["column"]

    if not np.issubdtype(row_values.dtype, np.integer):
        raise ValueError("Row indices must be integers.")

    if not np.issubdtype(column_values.dtype, np.integer):
        raise ValueError("Column indices must be integers.")

    rows = row_values.astype(np.int64)
    columns = column_values.astype(np.int64)

    if np.any(rows < 0) or np.any(columns < 0):
        raise ValueError("Row and column indices must be nonnegative.")

    positions = np.column_stack((rows, columns))

    if len(np.unique(positions, axis=0)) != total:
        raise ValueError(
            "More than one ellipse result has the same row and column."
        )

    number_of_rows = int(rows.max()) + 1
    number_of_columns = int(columns.max()) + 1

    if number_of_rows * number_of_columns > 10_000_000:
        raise ValueError(
            "Grid dimensions inferred from the file are unexpectedly large."
        )

    long_matrix = np.full(
        (number_of_rows, number_of_columns),
        np.nan,
        dtype=np.float64,
    )

    short_matrix = np.full_like(long_matrix, np.nan)

    status = arrays["status"].astype(str)
    mask_source = arrays["mask_source"].astype(str)

    major_axis = arrays["major_axis_um"].astype(np.float64)
    minor_axis = arrays["minor_axis_um"].astype(np.float64)

    eligible = status == "ok"

    if include_fallbacks:
        eligible &= np.isin(
            mask_source,
            ["refined", "seed_fallback"],
        )
    else:
        eligible &= mask_source == "refined"

    eligible &= (
        np.isfinite(major_axis)
        & np.isfinite(minor_axis)
        & (major_axis > 0)
        & (minor_axis > 0)
        & (minor_axis <= major_axis)
    )

    long_matrix[rows[eligible], columns[eligible]] = (
        major_axis[eligible] / 2.0
    )

    short_matrix[rows[eligible], columns[eligible]] = (
        minor_axis[eligible] / 2.0
    )

    included = int(np.count_nonzero(eligible))

    return RadiusData(
        long_um=long_matrix,
        short_um=short_matrix,
        total_cells=total,
        included_cells=included,
        excluded_cells=total - included,
    )


def filter_radius_outliers(
    data: RadiusData,
    *,
    threshold: float = 3.5,
    mode: str = "overall",
) -> RadiusData:
    """
    Mask statistical outliers (based on modified Z-score via MAD) as NaN
    in long_um and short_um for Data Analysis plotting.

    mode:
        "overall": global median and MAD across the entire array.
        "row":     per-row median and MAD across columns.
        "column":  per-column median and MAD across rows.
        "both":    union of per-row and per-column outlier flags.
    """
    if threshold <= 0:
        return data

    def _flag_1d(vec: np.ndarray) -> np.ndarray:
        finite = np.isfinite(vec)
        if np.count_nonzero(finite) < 4:
            return np.zeros_like(vec, dtype=bool)
        vals = vec[finite]
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        if mad <= 1e-12:
            std = float(np.std(vals, ddof=1))
            if std <= 1e-12:
                return np.zeros_like(vec, dtype=bool)
            z = np.abs(vec - med) / std
        else:
            z = 0.67448975 * np.abs(vec - med) / mad
        return finite & (z > threshold)

    def _outlier_mask(arr: np.ndarray) -> np.ndarray:
        if mode == "overall":
            return _flag_1d(arr.ravel()).reshape(arr.shape)
        if mode == "row":
            out = np.zeros_like(arr, dtype=bool)
            for r in range(arr.shape[0]):
                out[r, :] = _flag_1d(arr[r, :])
            return out
        if mode == "column":
            out = np.zeros_like(arr, dtype=bool)
            for c in range(arr.shape[1]):
                out[:, c] = _flag_1d(arr[:, c])
            return out
        if mode == "both":
            return _outlier_mask_row_col(arr)
        raise ValueError(f"Unsupported outlier filter mode: {mode}")

    def _outlier_mask_row_col(arr: np.ndarray) -> np.ndarray:
        out = np.zeros_like(arr, dtype=bool)
        for r in range(arr.shape[0]):
            out[r, :] |= _flag_1d(arr[r, :])
        for c in range(arr.shape[1]):
            out[:, c] |= _flag_1d(arr[:, c])
        return out

    bad = _outlier_mask(data.long_um) | _outlier_mask(data.short_um)
    if not np.any(bad):
        return data

    long_clean = data.long_um.copy()
    short_clean = data.short_um.copy()
    long_clean[bad] = np.nan
    short_clean[bad] = np.nan

    included = int(np.count_nonzero(np.isfinite(long_clean) & np.isfinite(short_clean)))
    return RadiusData(
        long_um=long_clean,
        short_um=short_clean,
        total_cells=data.total_cells,
        included_cells=included,
        excluded_cells=data.total_cells - included,
    )


def apply_manual_outlier_mask(
    data: RadiusData,
    manual_mask: np.ndarray | None,
) -> RadiusData:
    """Mask user-selected (row, col) cells as NaN for Data Analysis plotting."""
    if manual_mask is None or manual_mask.shape != data.long_um.shape or not np.any(manual_mask):
        return data

    long_clean = data.long_um.copy()
    short_clean = data.short_um.copy()
    long_clean[manual_mask] = np.nan
    short_clean[manual_mask] = np.nan

    included = int(np.count_nonzero(np.isfinite(long_clean) & np.isfinite(short_clean)))
    return RadiusData(
        long_um=long_clean,
        short_um=short_clean,
        total_cells=data.total_cells,
        included_cells=included,
        excluded_cells=data.total_cells - included,
    )


def group_statistics(
    matrix: np.ndarray,
    *,
    direction: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate mean, sample standard deviation, and count by row or column."""
    if direction == "row":
        groups = matrix
    elif direction == "column":
        groups = matrix.T
    else:
        raise ValueError("direction must be 'row' or 'column'.")

    count = np.sum(np.isfinite(groups), axis=1).astype(np.int64)
    mean = np.full(len(groups), np.nan, dtype=np.float64)
    std = np.full(len(groups), np.nan, dtype=np.float64)

    for index, values in enumerate(groups):
        valid = values[np.isfinite(values)]

        if len(valid) > 0:
            mean[index] = float(np.mean(valid))

        if len(valid) > 1:
            std[index] = float(np.std(valid, ddof=1))

    return mean, std, count


def adjacent_step(
    matrix: np.ndarray,
    *,
    direction: str,
) -> tuple[float, int]:
    """Mean signed difference between adjacent valid cells."""
    if direction == "row":
        first = matrix[:-1, :]
        second = matrix[1:, :]
    elif direction == "column":
        first = matrix[:, :-1]
        second = matrix[:, 1:]
    else:
        raise ValueError("direction must be 'row' or 'column'.")

    valid = np.isfinite(first) & np.isfinite(second)
    number_of_pairs = int(np.count_nonzero(valid))

    if number_of_pairs == 0:
        return np.nan, 0

    differences = second[valid] - first[valid]

    return float(np.mean(differences)), number_of_pairs


def fit_group_means(
    means: np.ndarray,
) -> LinearFit | None:
    """Fit group means against their actual zero-based grid indices."""
    means = np.asarray(means, dtype=np.float64)
    indices = np.arange(len(means), dtype=np.float64)

    valid = np.isfinite(means)
    count = int(np.count_nonzero(valid))

    if count < 2:
        return None

    x = indices[valid]
    y = means[valid]

    slope, intercept = np.polyfit(x, y, 1)
    prediction = slope * x + intercept

    residual_sum_squares = float(np.sum((y - prediction) ** 2))
    total_sum_squares = float(np.sum((y - np.mean(y)) ** 2))

    if total_sum_squares <= np.finfo(float).eps:
        r_squared = np.nan
    else:
        r_squared = 1.0 - residual_sum_squares / total_sum_squares

    return LinearFit(
        slope=float(slope),
        intercept=float(intercept),
        r_squared=float(r_squared),
        number_of_points=count,
    )


def _format_fit(fit: LinearFit | None) -> str:
    if fit is None:
        return "insufficient data"

    r_squared = (
        f"{fit.r_squared:.2f}"
        if np.isfinite(fit.r_squared)
        else "undefined"
    )

    return (
        f"{fit.slope:+.3f} µm/step "
        f"(R²={r_squared}, n={fit.number_of_points})"
    )


def _max_non_overlapping_ticks(
    ax,
    count: int,
    *,
    axis: str,
    prefix: str,
) -> int:
    """Estimate the maximum number of discrete tick labels that fit without colliding."""
    fig = ax.figure
    if fig is None:
        return count

    fig_w_in, fig_h_in = fig.get_size_inches()
    bbox = ax.get_position()
    sample_chars = len(f"{prefix}{max(0, count - 1)}")

    if axis == "x":
        avail_pts = max(72.0, fig_w_in * bbox.width * 72.0)
        # ~6.2 pt per character at default font size + 10 pt minimum gap
        min_slot_pts = max(24.0, sample_chars * 6.2 + 10.0)
    else:
        avail_pts = max(72.0, fig_h_in * bbox.height * 72.0)
        min_slot_pts = 16.0

    return max(2, int(avail_pts // min_slot_pts))


def _set_sparse_ticks(
    ax,
    count: int,
    *,
    axis: str = "x",
    prefix: str = "",
    max_ticks: int = 8,
) -> None:
    """
    Place uniformly spaced discrete ticks anchored at 0 and count - 1
    so the penultimate tick never crowds or overlaps the final tick.
    """
    if count <= 0:
        return

    if count == 1:
        positions = np.array([0], dtype=int)
    else:
        physical_cap = _max_non_overlapping_ticks(
            ax, count, axis=axis, prefix=prefix
        )
        num_ticks = min(count, physical_cap, max(2, int(max_ticks)))
        positions = np.unique(
            np.rint(np.linspace(0, count - 1, num_ticks)).astype(int)
        )

    labels = [f"{prefix}{position}" for position in positions]

    if axis == "x":
        ax.set_xticks(positions)
        ax.set_xticklabels(labels)
    elif axis == "y":
        ax.set_yticks(positions)
        ax.set_yticklabels(labels)
    else:
        raise ValueError("axis must be 'x' or 'y'.")


def _set_continuous_y_ticks(ax, max_y_ticks: int = 6) -> None:
    """Limit continuous Y-axis tick intervals while keeping clean round values."""
    nbins = max(2, int(max_y_ticks) - 1)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=nbins))


def _series_colors(number: int) -> np.ndarray:
    """Choose distinguishable colors for small or large series counts."""
    if number <= 10:
        return plt.get_cmap("tab10")(np.arange(number))

    if number <= 20:
        return plt.get_cmap("tab20")(np.arange(number))

    return plt.get_cmap("turbo")(
        np.linspace(0.03, 0.97, number)
    )


def _grouped_bar_panel(
    ax,
    matrix: np.ndarray,
    *,
    x_direction: str,
    radius_name: str,
    show_legend: bool | None = None,
    legend_ncol: int | None = None,
    legend_fontsize: int = 8,
    max_x_ticks: int = 10,
    max_y_ticks: int = 6,
) -> None:
    """Draw one grouped bar panel."""
    number_of_rows, number_of_columns = matrix.shape

    if x_direction == "row":
        x_count = number_of_rows
        series_count = number_of_columns
        series_values = matrix.T
        x_label = "Row"
        series_label = "Column"
        prefix = "c"
    elif x_direction == "column":
        x_count = number_of_columns
        series_count = number_of_rows
        series_values = matrix
        x_label = "Column"
        series_label = "Row"
        prefix = "r"
    else:
        raise ValueError("x_direction must be 'row' or 'column'.")

    x_positions = np.arange(x_count, dtype=np.float64)
    group_width = 0.82
    bar_width = group_width / max(series_count, 1)

    colors = _series_colors(series_count)

    for series_index in range(series_count):
        offset = (
            -group_width / 2.0
            + (series_index + 0.5) * bar_width
        )

        values = series_values[series_index]

        ax.bar(
            x_positions + offset,
            values,
            width=bar_width,
            color=colors[series_index],
            label=f"{prefix}{series_index}",
            linewidth=0,
        )

    mean_step, pair_count = adjacent_step(
        matrix,
        direction=x_direction,
    )

    if pair_count:
        step_text = (
            f"Mean adjacent step: {mean_step:+.3f} µm\n"
            f"Valid pairs: {pair_count}"
        )
    else:
        step_text = "Mean adjacent step: unavailable\nValid pairs: 0"

    ax.text(
        0.02,
        0.98,
        step_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={
            "facecolor": "white",
            "edgecolor": "#bdc5d1",
            "alpha": 0.92,
            "boxstyle": "round,pad=0.4",
        },
    )

    ax.set_title(f"{radius_name} radius versus {x_label.lower()}")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Radius (µm)")
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)

    _set_sparse_ticks(ax, x_count, axis="x", max_ticks=max_x_ticks)
    _set_continuous_y_ticks(ax, max_y_ticks=max_y_ticks)

    draw_leg = (series_count <= 12) if show_legend is None else bool(show_legend)
    if draw_leg:
        ncol = legend_ncol if legend_ncol is not None else min(4, max(1, series_count))
        ax.legend(
            title=series_label,
            ncol=ncol,
            fontsize=legend_fontsize,
            title_fontsize=max(7, legend_fontsize),
            loc="upper right",
        )


def create_grouped_bar_figure(
    data: RadiusData,
    *,
    show_legend: bool | None = None,
    legend_ncol: int | None = None,
    legend_fontsize: int = 8,
    max_x_ticks: int = 10,
    max_y_ticks: int = 6,
):
    """Create the 2×2 grouped bar figure."""
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(18, 11),
        constrained_layout=True,
    )

    _grouped_bar_panel(
        axes[0, 0],
        data.long_um,
        x_direction="row",
        radius_name="Long",
        show_legend=show_legend,
        legend_ncol=legend_ncol,
        legend_fontsize=legend_fontsize,
        max_x_ticks=max_x_ticks,
        max_y_ticks=max_y_ticks,
    )

    _grouped_bar_panel(
        axes[0, 1],
        data.short_um,
        x_direction="row",
        radius_name="Short",
        show_legend=show_legend,
        legend_ncol=legend_ncol,
        legend_fontsize=legend_fontsize,
        max_x_ticks=max_x_ticks,
        max_y_ticks=max_y_ticks,
    )

    _grouped_bar_panel(
        axes[1, 0],
        data.long_um,
        x_direction="column",
        radius_name="Long",
        show_legend=show_legend,
        legend_ncol=legend_ncol,
        legend_fontsize=legend_fontsize,
        max_x_ticks=max_x_ticks,
        max_y_ticks=max_y_ticks,
    )

    _grouped_bar_panel(
        axes[1, 1],
        data.short_um,
        x_direction="column",
        radius_name="Short",
        show_legend=show_legend,
        legend_ncol=legend_ncol,
        legend_fontsize=legend_fontsize,
        max_x_ticks=max_x_ticks,
        max_y_ticks=max_y_ticks,
    )

    fig.suptitle(
        "Pillar radii by row and column",
        fontsize=17,
        fontweight="semibold",
    )

    return fig


def _mean_radius_panel(
    ax,
    long_matrix: np.ndarray,
    short_matrix: np.ndarray,
    *,
    direction: str,
    show_legend: bool = True,
    max_x_ticks: int = 10,
    max_y_ticks: int = 6,
) -> None:
    """Plot group means and linear fits for one grid direction."""
    long_mean, _long_std, _long_count = group_statistics(
        long_matrix,
        direction=direction,
    )

    short_mean, _short_std, _short_count = group_statistics(
        short_matrix,
        direction=direction,
    )

    long_fit = fit_group_means(long_mean)
    short_fit = fit_group_means(short_mean)

    x = np.arange(len(long_mean))

    ax.plot(
        x,
        long_mean,
        marker="o",
        markersize=4,
        linewidth=1.8,
        color="#111827",
        label="Long radius mean",
    )

    ax.plot(
        x,
        short_mean,
        marker="o",
        markersize=4,
        linewidth=1.8,
        color="#ff7f0e",
        label="Short radius mean",
    )

    if long_fit is not None:
        valid = np.flatnonzero(np.isfinite(long_mean))
        fit_x = np.array([valid.min(), valid.max()], dtype=float)

        ax.plot(
            fit_x,
            long_fit.slope * fit_x + long_fit.intercept,
            linestyle="--",
            linewidth=1.8,
            color="#dc2626",
            label="Long linear fit",
        )

    if short_fit is not None:
        valid = np.flatnonzero(np.isfinite(short_mean))
        fit_x = np.array([valid.min(), valid.max()], dtype=float)

        ax.plot(
            fit_x,
            short_fit.slope * fit_x + short_fit.intercept,
            linestyle="--",
            linewidth=1.8,
            color="#3182bd",
            label="Short linear fit",
        )

    annotation = (
        "Linear fit to group means\n"
        f"Long: {_format_fit(long_fit)}\n"
        f"Short: {_format_fit(short_fit)}"
    )

    ax.text(
        0.02,
        0.98,
        annotation,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        bbox={
            "facecolor": "white",
            "edgecolor": "#bdc5d1",
            "alpha": 0.92,
            "boxstyle": "round,pad=0.4",
        },
    )

    label = "Row" if direction == "row" else "Column"

    ax.set_title(f"Mean radius by {label.lower()}")
    ax.set_xlabel(label)
    ax.set_ylabel("Mean radius (µm)")
    ax.grid(alpha=0.22)
    ax.set_axisbelow(True)

    if show_legend:
        ax.legend(fontsize=8, loc="lower right")

    _set_sparse_ticks(ax, len(x), axis="x", max_ticks=max_x_ticks)
    _set_continuous_y_ticks(ax, max_y_ticks=max_y_ticks)


def _ratio_heatmap(
    ax,
    long_matrix: np.ndarray,
    short_matrix: np.ndarray,
    *,
    max_x_ticks: int = 10,
    max_y_ticks: int = 10,
    selected_mask: np.ndarray | None = None,
) -> None:
    """Show short/long radius ratio, with unavailable cells in gray."""
    ratio = np.full_like(long_matrix, np.nan)

    valid = (
        np.isfinite(long_matrix)
        & np.isfinite(short_matrix)
        & (long_matrix > 0)
    )

    ratio[valid] = short_matrix[valid] / long_matrix[valid]

    cmap = plt.get_cmap("plasma").copy()
    cmap.set_bad("#cbd5e1")

    image = ax.imshow(
        np.ma.masked_invalid(ratio),
        cmap=cmap,
        origin="upper",
        interpolation="nearest",
        aspect="auto",
    )

    colorbar = ax.figure.colorbar(
        image,
        ax=ax,
        fraction=0.046,
        pad=0.04,
    )

    colorbar.set_label("Short / long radius")

    rows, columns = ratio.shape

    _set_sparse_ticks(
        ax,
        columns,
        axis="x",
        prefix="c",
        max_ticks=max_x_ticks,
    )

    _set_sparse_ticks(
        ax,
        rows,
        axis="y",
        prefix="r",
        max_ticks=max_y_ticks,
    )

    ax.set_title("Short / long radius ratio")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")

    if selected_mask is not None and selected_mask.shape == ratio.shape and np.any(selected_mask):
        from matplotlib.patches import Rectangle
        sel_rows, sel_cols = np.where(selected_mask)
        for sr, sc in zip(sel_rows, sel_cols):
            ax.add_patch(
                Rectangle(
                    (sc - 0.5, sr - 0.5),
                    1.0,
                    1.0,
                    fill=False,
                    edgecolor="#ffffff",
                    linewidth=1.8,
                    zorder=5,
                )
            )

    ax.text(
        0.02,
        -0.13,
        "Gray = unavailable or excluded fit",
        transform=ax.transAxes,
        fontsize=8,
        color="#475569",
    )


def create_comparison_figure(
    data: RadiusData,
    *,
    show_legend: bool = True,
    max_x_ticks: int = 10,
    max_y_ticks: int = 6,
    selected_mask: np.ndarray | None = None,
):
    """Create the row-mean, column-mean, and ratio views."""
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(19, 6),
        constrained_layout=True,
    )

    _mean_radius_panel(
        axes[0],
        data.long_um,
        data.short_um,
        direction="row",
        show_legend=show_legend,
        max_x_ticks=max_x_ticks,
        max_y_ticks=max_y_ticks,
    )

    _mean_radius_panel(
        axes[1],
        data.long_um,
        data.short_um,
        direction="column",
        show_legend=show_legend,
        max_x_ticks=max_x_ticks,
        max_y_ticks=max_y_ticks,
    )

    _ratio_heatmap(
        axes[2],
        data.long_um,
        data.short_um,
        max_x_ticks=max_x_ticks,
        max_y_ticks=max_y_ticks,
        selected_mask=selected_mask,
    )

    fig.suptitle(
        "Radius comparison views",
        fontsize=17,
        fontweight="semibold",
    )

    return fig


def save_summary_csv(
    data: RadiusData,
    output_file: str | Path,
    *,
    direction: str,
) -> None:
    """Save mean radius, sample standard deviation, and count per group."""
    long_mean, long_std, long_count = group_statistics(
        data.long_um,
        direction=direction,
    )

    short_mean, short_std, short_count = group_statistics(
        data.short_um,
        direction=direction,
    )

    fields = [
        direction,
        "long_radius_mean_um",
        "long_radius_sample_std_um",
        "long_radius_count",
        "short_radius_mean_um",
        "short_radius_sample_std_um",
        "short_radius_count",
    ]

    def csv_float(value: float):
        return float(value) if np.isfinite(value) else ""

    with Path(output_file).open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for index in range(len(long_mean)):
            writer.writerow(
                {
                    direction: index,
                    "long_radius_mean_um": csv_float(long_mean[index]),
                    "long_radius_sample_std_um": csv_float(long_std[index]),
                    "long_radius_count": int(long_count[index]),
                    "short_radius_mean_um": csv_float(short_mean[index]),
                    "short_radius_sample_std_um": csv_float(short_std[index]),
                    "short_radius_count": int(short_count[index]),
                }
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create radius plots and summaries from ellipse-fit results."
    )

    parser.add_argument("analysis_dir", type=Path, help="Directory containing ellipse_fits.npz")
    parser.add_argument("--output", type=Path, default=None, help="Output directory")
    parser.add_argument("--include-fallbacks", action="store_true")
    parser.add_argument("--no-bars", action="store_true")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--dpi", type=int, default=200)

    return parser


def main() -> None:
    args = build_parser().parse_args()

    if args.dpi < 1:
        raise ValueError("--dpi must be positive.")

    fit_file = args.analysis_dir / "ellipse_fits.npz"
    output_dir = (
        args.output
        if args.output is not None
        else args.analysis_dir / "radius_analysis"
    )

    data = load_radius_data(
        fit_file,
        include_fallbacks=args.include_fallbacks,
    )

    if data.included_cells == 0:
        raise ValueError("No eligible ellipse fits were found.")

    output_dir.mkdir(parents=True, exist_ok=True)
    figures = []

    if not args.no_bars:
        grouped_figure = create_grouped_bar_figure(data)
        grouped_path = output_dir / "radii_grouped_2x2.png"
        grouped_figure.savefig(grouped_path, dpi=args.dpi, facecolor="white")
        figures.append(grouped_figure)

    comparison_figure = create_comparison_figure(data)
    comparison_path = output_dir / "radii_comparison.png"
    comparison_figure.savefig(comparison_path, dpi=args.dpi, facecolor="white")
    figures.append(comparison_figure)

    save_summary_csv(data, output_dir / "radius_summary_by_row.csv", direction="row")
    save_summary_csv(data, output_dir / "radius_summary_by_column.csv", direction="column")

    if args.show:
        plt.show()

    for figure in figures:
        plt.close(figure)


if __name__ == "__main__":
    main()
ELLIPTICITY_DEFINITIONS: dict[str, tuple[str, str]] = {
    "ratio": ("Short / Long (b / a)", "Short / long radius ratio"),
    "flattening": ("Ellipticity (1 - b / a)", "Flattening  1 - (b / a)"),
    "sqrt_ratio": ("Sqrt Ratio (sqrt(a/b) - 1)", "sqrt(a / b) - 1"),
    "eccentricity": ("Eccentricity (sqrt(1 - (b/a)^2))", "Eccentricity  e"),
    "aspect": ("Aspect Ratio (a / b)", "Aspect ratio  a / b"),
}


def compute_ellipticity_matrix(
    long_um: np.ndarray,
    short_um: np.ndarray,
    metric: str = "ratio",
) -> np.ndarray:
    """Compute a 2D ellipticity matrix according to the selected definition.

    a = long_um (semi-major), b = short_um (semi-minor).
    Invalid, non-positive, or NaN entries remain NaN.
    """
    a = np.asarray(long_um, dtype=float)
    b = np.asarray(short_um, dtype=float)
    valid = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    out = np.full(a.shape, np.nan, dtype=float)

    if metric == "ratio":
        out[valid] = b[valid] / a[valid]
    elif metric == "flattening":
        out[valid] = 1.0 - (b[valid] / a[valid])
    elif metric == "sqrt_ratio":
        out[valid] = np.sqrt(a[valid] / b[valid]) - 1.0
    elif metric == "eccentricity":
        r = np.clip(b[valid] / a[valid], 0.0, 1.0)
        out[valid] = np.sqrt(np.maximum(0.0, 1.0 - r * r))
    elif metric == "aspect":
        out[valid] = a[valid] / b[valid]
    else:
        raise ValueError(f"Unsupported ellipticity metric: {metric}")

    return out


def create_ellipticity_figure(
    data: RadiusData,
    *,
    metric: str = "ratio",
    max_x_ticks: int = 10,
    max_y_ticks: int = 10,
    selected_cell: tuple[int, int] | None = None,
):
    """Create a standalone publication-quality ellipticity heatmap figure."""
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    label_short, cbar_label = ELLIPTICITY_DEFINITIONS.get(
        metric, ELLIPTICITY_DEFINITIONS["ratio"]
    )
    mat = compute_ellipticity_matrix(data.long_um, data.short_um, metric=metric)
    rows, cols = mat.shape

    fig = Figure(figsize=(5.6, 5.4), dpi=100, constrained_layout=True)
    fig.patch.set_facecolor("#ffffff")
    ax = fig.add_subplot(111)

    cmap = __import__("matplotlib").cm.get_cmap("viridis").copy()
    cmap.set_bad(color="#cbd5e1")

    finite = mat[np.isfinite(mat)]
    if finite.size > 0:
        vmin, vmax = float(np.min(finite)), float(np.max(finite))
        if abs(vmax - vmin) < 1e-12:
            vmin -= 0.05
            vmax += 0.05
    else:
        vmin, vmax = 0.0, 1.0

    im = ax.imshow(
        mat,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        aspect="equal",
        interpolation="nearest",
        origin="upper",
    )

    # Sparse, non-overlapping tick labels
    x_step = max(1, int(np.ceil(cols / max(1, max_x_ticks))))
    y_step = max(1, int(np.ceil(rows / max(1, max_y_ticks))))
    xticks = list(range(0, cols, x_step))
    yticks = list(range(0, rows, y_step))
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"c{i}" for i in xticks], fontsize=9)
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"r{i}" for i in yticks], fontsize=9)
    ax.set_xlabel("Column", fontsize=10)
    ax.set_ylabel("Row", fontsize=10)
    ax.set_title(label_short, fontsize=12, pad=10)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label, fontsize=9.5)

    if selected_cell is not None:
        sr, sc = selected_cell
        if 0 <= sr < rows and 0 <= sc < cols:
            ax.add_patch(
                Rectangle(
                    (sc - 0.5, sr - 0.5),
                    1.0,
                    1.0,
                    fill=False,
                    edgecolor="#ffffff",
                    linewidth=2.2,
                    zorder=5,
                )
            )

    ax.text(
        0.0,
        -0.15,
        "Gray = unavailable or excluded fit",
        transform=ax.transAxes,
        fontsize=8,
        color="#475569",
    )
    return fig
