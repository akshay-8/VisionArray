from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse, Rectangle
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from visionarray.core.radius_analysis import (
    ELLIPTICITY_DEFINITIONS,
    RadiusData,
    compute_ellipticity_matrix,
    create_ellipticity_figure,
)
from visionarray.gui.widgets.mpl_canvas import MplCanvasWidget


class EllipticityMapTab(QWidget):
    """50/50 split tab mirroring Interactive Array Viewer alongside an Ellipticity heatmap."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.rad_data: RadiusData | None = None
        self.folder: Path | None = None
        self.image: np.ndarray | None = None
        self.pillars: dict[str, np.ndarray] | None = None
        self.fits: dict[str, np.ndarray] | None = None
        self.selected_cell: tuple[int, int] | None = None

        self._rc_to_idx: dict[tuple[int, int], int] = {}
        self._left_cid: int | None = None
        self._right_cid: int | None = None
        self._left_hl_patch = None
        self._right_hl_patch = None

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Compact top info/controls bar
        top_card = QFrame()
        top_card.setObjectName("ellipTopBar")
        top_card.setStyleSheet(
            "QFrame#ellipTopBar {"
            "  background-color: #161e2e;"
            "  border: 1px solid #28354d;"
            "  border-radius: 8px;"
            "}"
        )
        bar = QHBoxLayout(top_card)
        bar.setContentsMargins(12, 8, 12, 8)
        bar.setSpacing(10)

        self.spin_xticks = QSpinBox()
        self.spin_xticks.setRange(2, 40)
        self.spin_xticks.setValue(10)
        self.spin_xticks.valueChanged.connect(self._replot_ellipticity)

        self.spin_yticks = QSpinBox()
        self.spin_yticks.setRange(2, 40)
        self.spin_yticks.setValue(10)
        self.spin_yticks.valueChanged.connect(self._replot_ellipticity)

        self.lbl_selection = QLabel("Click a cell on either plot to inspect")
        self.lbl_selection.setMinimumWidth(340)
        self.lbl_selection.setStyleSheet(
            "color: #93c5fd; font-weight: 600; padding: 3px 10px;"
            "background-color: #1e293b; border-radius: 5px; border: 1px solid #334155;"
        )

        bar.addWidget(QLabel("X-Ticks:"))
        bar.addWidget(self.spin_xticks)
        bar.addWidget(QLabel("Y-Ticks:"))
        bar.addWidget(self.spin_yticks)
        bar.addSpacing(12)
        bar.addWidget(self.lbl_selection, 1)
        root.addWidget(top_card)

        # 50/50 split workspace
        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(6)

        # Left 1/2: Exact mirror of Interactive Array Viewer
        left_card = QFrame()
        left_card.setObjectName("ellipLeftCard")
        left_card.setStyleSheet(
            "QFrame#ellipLeftCard {"
            "  background-color: #0f172a;"
            "  border: 1px solid #28354d;"
            "  border-radius: 8px;"
            "}"
        )
        left_layout = QVBoxLayout(left_card)
        left_layout.setContentsMargins(10, 8, 10, 8)
        left_layout.setSpacing(6)

        left_header = QHBoxLayout()
        left_title = QLabel("Interactive Array Viewer")
        left_title.setStyleSheet("font-size: 13px; font-weight: 700; color: #f8fafc;")
        left_header.addWidget(left_title)
        left_header.addSpacing(12)

        self.chk_grid = QCheckBox("Grid")
        self.chk_grid.setChecked(True)
        self.chk_mask = QCheckBox("Pillar Mask")
        self.chk_mask.setChecked(True)
        self.chk_ellipses = QCheckBox("Ellipses")
        self.chk_ellipses.setChecked(True)

        for chk in (self.chk_grid, self.chk_mask, self.chk_ellipses):
            chk.toggled.connect(self._replot_array)
            left_header.addWidget(chk)
        left_header.addStretch()
        left_layout.addLayout(left_header)

        self.array_mpl = MplCanvasWidget(compact=False)
        left_layout.addWidget(self.array_mpl, 1)

        # Right 1/2: Ellipticity Heatmap
        right_card = QFrame()
        right_card.setObjectName("ellipRightCard")
        right_card.setStyleSheet(
            "QFrame#ellipRightCard {"
            "  background-color: #0f172a;"
            "  border: 1px solid #28354d;"
            "  border-radius: 8px;"
            "}"
        )
        right_layout = QVBoxLayout(right_card)
        right_layout.setContentsMargins(10, 8, 10, 8)
        right_layout.setSpacing(6)

        right_header = QHBoxLayout()
        right_title = QLabel("Ellipticity Map")
        right_title.setStyleSheet("font-size: 13px; font-weight: 700; color: #f8fafc;")
        lbl_def = QLabel("Definition:")
        lbl_def.setStyleSheet("font-weight: 600; color: #e2e8f0;")

        self.cmb_metric = QComboBox()
        self.cmb_metric.setMinimumWidth(200)
        for key, (label, _) in ELLIPTICITY_DEFINITIONS.items():
            self.cmb_metric.addItem(label, key)
        self.cmb_metric.currentIndexChanged.connect(self._replot_ellipticity)

        right_header.addWidget(right_title)
        right_header.addSpacing(12)
        right_header.addWidget(lbl_def)
        right_header.addWidget(self.cmb_metric)
        right_header.addStretch()
        right_layout.addLayout(right_header)

        self.ellip_mpl = MplCanvasWidget(compact=False)
        right_layout.addWidget(self.ellip_mpl, 1)

        splitter.addWidget(left_card)
        splitter.addWidget(right_card)
        splitter.setSizes([540, 460])
        root.addWidget(splitter, 1)

    # ------------------------------------------------------------------
    # Data sync from DataAnalysisTab
    # ------------------------------------------------------------------
    def set_data(
        self,
        rad_data: RadiusData | None,
        folder: Path | None = None,
        *,
        image: np.ndarray | None = None,
        pillars: dict[str, np.ndarray] | None = None,
        fits: dict[str, np.ndarray] | None = None,
    ) -> None:
        self.rad_data = rad_data
        self.folder = folder
        self.image = image
        self.pillars = pillars
        self.fits = fits
        self.selected_cell = None
        self._rc_to_idx.clear()

        if self.pillars is not None and "row_indices" in self.pillars and "column_indices" in self.pillars:
            rows = self.pillars["row_indices"]
            cols = self.pillars["column_indices"]
            for i in range(len(rows)):
                self._rc_to_idx[(int(rows[i]), int(cols[i]))] = i

        self._update_selection_label()
        self._replot_array()
        self._replot_ellipticity()

    # ------------------------------------------------------------------
    # Left 1/2: Exact same rendering as DataAnalysisTab._redraw_overview
    # ------------------------------------------------------------------
    def _replot_array(self) -> None:
        fig = self.array_mpl.figure
        fig.clear()
        ax = fig.add_subplot(111)
        self._left_hl_patch = None

        if self.image is None or self.pillars is None:
            ax.text(0.5, 0.5, "Load a results folder to view array", ha="center", va="center", color="#64748b")
            ax.set_axis_off()
            self.array_mpl.canvas.draw_idle()
            return

        ax.imshow(self.image, cmap="gray", origin="upper", interpolation="nearest")
        bounds = self.pillars["bounds_image_xyxy"]

        if self.chk_grid.isChecked():
            segs = []
            for x0, y0, x1, y1 in bounds:
                segs.extend([
                    [(x0 - 0.5, y0 - 0.5), (x1 - 0.5, y0 - 0.5)],
                    [(x1 - 0.5, y0 - 0.5), (x1 - 0.5, y1 - 0.5)],
                    [(x1 - 0.5, y1 - 0.5), (x0 - 0.5, y1 - 0.5)],
                    [(x0 - 0.5, y1 - 0.5), (x0 - 0.5, y0 - 0.5)],
                ])
            ax.add_collection(LineCollection(segs, colors="#00d7eb", linewidths=0.5, alpha=0.75))

        if self.chk_mask.isChecked():
            h, w = self.image.shape
            overlay = np.zeros((h, w, 4), dtype=np.float32)
            for i, (x0, y0, x1, y1) in enumerate(bounds):
                x0, y0, x1, y1 = map(int, (x0, y0, x1, y1))
                m = self.pillars["refined_masks"][i, : y1 - y0, : x1 - x0].astype(bool)
                overlay[y0:y1, x0:x1][m] = (1.0, 0.15, 0.85, 0.42)
            ax.imshow(overlay, origin="upper", interpolation="nearest")

        if self.chk_ellipses.isChecked() and self.fits is not None:
            patches = []
            for i in range(len(self.fits["cell_index"])):
                if str(self.fits["status"][i]) != "ok":
                    continue
                ci = int(self.fits["cell_index"][i])
                x0, y0, _, _ = bounds[ci]
                patches.append(
                    Ellipse(
                        (
                            float(x0) + float(self.fits["center_x_cell_px"][i]),
                            float(y0) + float(self.fits["center_y_cell_px"][i]),
                        ),
                        width=float(self.fits["major_axis_px"][i]),
                        height=float(self.fits["minor_axis_px"][i]),
                        angle=float(self.fits["angle_image_deg"][i]),
                        fill=False,
                    )
                )
            ax.add_collection(PatchCollection(patches, facecolor="none", edgecolor="#7dff91", linewidths=0.8))

        if self.selected_cell is not None and self.selected_cell in self._rc_to_idx:
            idx = self._rc_to_idx[self.selected_cell]
            x0, y0, x1, y1 = bounds[idx]
            self._left_hl_patch = Rectangle(
                (x0 - 0.5, y0 - 0.5),
                x1 - x0,
                y1 - y0,
                fill=False,
                edgecolor="#facc15",
                linewidth=2.2,
                zorder=10,
            )
            ax.add_patch(self._left_hl_patch)

        ax.set_title("Click any pillar to inspect")
        self.array_mpl.canvas.draw_idle()

        if self._left_cid is not None:
            try:
                self.array_mpl.canvas.mpl_disconnect(self._left_cid)
            except Exception:
                pass
        self._left_cid = self.array_mpl.canvas.mpl_connect("button_press_event", self._on_left_click)

    # ------------------------------------------------------------------
    # Right 1/2: Ellipticity Heatmap
    # ------------------------------------------------------------------
    def _replot_ellipticity(self) -> None:
        self._right_hl_patch = None
        if self.rad_data is None or self.rad_data.included_cells == 0:
            fig = Figure(figsize=(6.2, 5.4), dpi=100, constrained_layout=True)
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "Load a results folder to view ellipticity", ha="center", va="center", color="#64748b")
            ax.set_axis_off()
            self.ellip_mpl.set_figure(fig)
            return

        metric = str(self.cmb_metric.currentData())
        fig = create_ellipticity_figure(
            self.rad_data,
            metric=metric,
            max_x_ticks=self.spin_xticks.value(),
            max_y_ticks=self.spin_yticks.value(),
            selected_cell=self.selected_cell,
        )
        self.ellip_mpl.set_figure(fig)

        if self._right_cid is not None:
            try:
                self.ellip_mpl.canvas.mpl_disconnect(self._right_cid)
            except Exception:
                pass
        self._right_cid = self.ellip_mpl.canvas.mpl_connect("button_press_event", self._on_right_click)
        self._update_selection_label()

    # ------------------------------------------------------------------
    # Bidirectional Selection Sync
    # ------------------------------------------------------------------
    def _on_left_click(self, event) -> None:
        if self.pillars is None or event.button != 1 or event.xdata is None or event.ydata is None:
            return
        if getattr(self.array_mpl.toolbar, "mode", ""):
            return
        x, y = float(event.xdata), float(event.ydata)
        bounds = self.pillars["bounds_image_xyxy"]
        inside = (
            (x >= bounds[:, 0] - 0.5) & (x < bounds[:, 2] - 0.5)
            & (y >= bounds[:, 1] - 0.5) & (y < bounds[:, 3] - 0.5)
        )
        hits = np.flatnonzero(inside)
        if len(hits) == 0:
            return
        idx = int(hits[0])
        r = int(self.pillars["row_indices"][idx])
        c = int(self.pillars["column_indices"][idx])
        self._set_selected_cell((r, c))

    def _on_right_click(self, event) -> None:
        if self.rad_data is None or event.button != 1 or event.xdata is None or event.ydata is None:
            return
        if getattr(self.ellip_mpl.toolbar, "mode", ""):
            return
        if not self.ellip_mpl.figure.axes or event.inaxes is not self.ellip_mpl.figure.axes[0]:
            return
        rows, cols = self.rad_data.long_um.shape
        c = int(round(float(event.xdata)))
        r = int(round(float(event.ydata)))
        if 0 <= r < rows and 0 <= c < cols:
            self._set_selected_cell((r, c))

    def _set_selected_cell(self, cell: tuple[int, int]) -> None:
        self.selected_cell = cell
        self._update_highlight_patches()
        self._update_selection_label()

    def _update_highlight_patches(self) -> None:
        if self.selected_cell is None:
            return
        sr, sc = self.selected_cell

        # Highlight cell on left Interactive Array Viewer
        if self.pillars is not None and self.array_mpl.figure.axes and self.selected_cell in self._rc_to_idx:
            lax = self.array_mpl.figure.axes[0]
            if self._left_hl_patch is not None:
                try:
                    self._left_hl_patch.remove()
                except Exception:
                    pass
            idx = self._rc_to_idx[self.selected_cell]
            x0, y0, x1, y1 = self.pillars["bounds_image_xyxy"][idx]
            self._left_hl_patch = Rectangle(
                (x0 - 0.5, y0 - 0.5),
                x1 - x0,
                y1 - y0,
                fill=False,
                edgecolor="#facc15",
                linewidth=2.2,
                zorder=10,
            )
            lax.add_patch(self._left_hl_patch)
            self.array_mpl.canvas.draw_idle()

        # Highlight cell on right Ellipticity Map
        if self.ellip_mpl.figure.axes:
            rax = self.ellip_mpl.figure.axes[0]
            if self._right_hl_patch is not None:
                try:
                    self._right_hl_patch.remove()
                except Exception:
                    pass
            for p in list(rax.patches):
                if isinstance(p, Rectangle):
                    try:
                        p.remove()
                    except Exception:
                        pass
            self._right_hl_patch = Rectangle(
                (sc - 0.5, sr - 0.5),
                1.0,
                1.0,
                fill=False,
                edgecolor="#ffffff",
                linewidth=2.2,
                zorder=5,
            )
            rax.add_patch(self._right_hl_patch)
            self.ellip_mpl.canvas.draw_idle()

    def _update_selection_label(self) -> None:
        if self.rad_data is None or self.selected_cell is None:
            self.lbl_selection.setText("Click a cell on either plot to inspect")
            return
        sr, sc = self.selected_cell
        long_v = float(self.rad_data.long_um[sr, sc])
        short_v = float(self.rad_data.short_um[sr, sc])
        if not (np.isfinite(long_v) and np.isfinite(short_v)):
            self.lbl_selection.setText(f"Cell (r{sr}, c{sc}) | Excluded / NaN")
            return
        metric = str(self.cmb_metric.currentData())
        mat = compute_ellipticity_matrix(self.rad_data.long_um, self.rad_data.short_um, metric=metric)
        val = float(mat[sr, sc])
        self.lbl_selection.setText(
            f"Cell (r{sr}, c{sc})  |  Long: {long_v:.3f} um  |  Short: {short_v:.3f} um  |  Val: {val:.4f}"
        )

    # ------------------------------------------------------------------
    # Export helpers called by DataAnalysisTab top-right buttons
    # ------------------------------------------------------------------
    def save_array(self, dpi: int = 300, grid_only: bool = False) -> None:
        if self.rad_data is None and self.image is None:
            QMessageBox.information(self, "Nothing to Save", "Load a results folder first.")
            return

        default_name = "array_grid.png" if grid_only else "array_view.png"
        start = str((self.folder or Path.cwd()) / default_name)
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Plot",
            start,
            "PNG Image (*.png);;PDF Document (*.pdf);;SVG Vector (*.svg)",
        )
        if not path:
            return

        fig = self.array_mpl.figure
        ax = fig.axes[0] if fig.axes else None
        prev_title = ax.get_title() if ax is not None else ""
        prev_xlim = ax.get_xlim() if ax is not None else None
        prev_ylim = ax.get_ylim() if ax is not None else None

        try:
            if ax is not None:
                # Hide the interactive prompt title in exported plots
                ax.set_title("")
                if grid_only and self.pillars is not None and "bounds_image_xyxy" in self.pillars:
                    bounds = self.pillars["bounds_image_xyxy"]
                    pad = 8.0
                    x0 = float(np.min(bounds[:, 0])) - 0.5 - pad
                    y0 = float(np.min(bounds[:, 1])) - 0.5 - pad
                    x1 = float(np.max(bounds[:, 2])) - 0.5 + pad
                    y1 = float(np.max(bounds[:, 3])) - 0.5 + pad
                    ax.set_xlim(x0, x1)
                    ax.set_ylim(y1, y0)
            fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
            QMessageBox.information(self, "Saved", f"Plot saved at {dpi} DPI to:\n{path}")
        except Exception as exc:
            QMessageBox.critical(self, "Save Failed", f"Could not save figure:\n{exc}")
        finally:
            if ax is not None:
                ax.set_title(prev_title)
                if prev_xlim is not None and prev_ylim is not None:
                    ax.set_xlim(prev_xlim)
                    ax.set_ylim(prev_ylim)
                self.array_mpl.canvas.draw_idle()

    def save_ellipticity(self, dpi: int = 300) -> None:
        self._save_figure(self.ellip_mpl, "ellipticity_map.png", dpi=dpi)

    def _save_figure(self, canvas_widget: MplCanvasWidget, default_name: str, dpi: int = 300) -> None:
        if self.rad_data is None and self.image is None:
            QMessageBox.information(self, "Nothing to Save", "Load a results folder first.")
            return
        start = str((self.folder or Path.cwd()) / default_name)
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Plot",
            start,
            "PNG Image (*.png);;PDF Document (*.pdf);;SVG Vector (*.svg)",
        )
        if not path:
            return
        try:
            canvas_widget.figure.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
            QMessageBox.information(self, "Saved", f"Plot saved at {dpi} DPI to:\n{path}")
        except Exception as exc:
            QMessageBox.critical(self, "Save Failed", f"Could not save figure:\n{exc}")
