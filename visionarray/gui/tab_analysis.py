# Author: Akshay Sunil Bhadage
# Date: 22-Kartik-2083

from __future__ import annotations
import re

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.patches import Ellipse

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QTabWidget,
    QPushButton,
    QCheckBox,
    QComboBox,
    QSpinBox,
    QDoubleSpinBox,
    QLabel,
    QFileDialog,
    QTextEdit,
    QMessageBox,
)

from visionarray.core.image_io import load_grayscale_image
from visionarray.core.radius_analysis import (
    RadiusData,
    load_radius_data,
    filter_radius_outliers,
    apply_manual_outlier_mask,
    create_grouped_bar_figure,
    create_comparison_figure,
    _grouped_bar_panel,
)
from visionarray.gui.widgets.mpl_canvas import MplCanvasWidget
from visionarray.gui.tab_ellipticity import EllipticityMapTab


class DataAnalysisTab(QWidget):
    busy_changed = Signal(bool, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.folder: Path | None = None
        self.image: np.ndarray | None = None
        self.pillars: dict[str, np.ndarray] | None = None
        self.fits: dict[str, np.ndarray] | None = None
        self.metadata: dict | None = None
        self.rad_data: RadiusData | None = None
        self.selected_index: int | None = None
        self.selected_grouped_panel: int | None = None
        self.manual_outlier_mask: np.ndarray | None = None
        self._ratio_click_cid: int | None = None
        self._manual_patches: dict[tuple[int, int], object] = {}

        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        top = QHBoxLayout()
        btn_open = QPushButton("Load Results Folder...")
        btn_open.setProperty("primary", True)
        btn_open.clicked.connect(self._choose_folder)

        self.lbl_folder = QLabel("No results folder loaded.")

        self.spin_dpi = QSpinBox()
        self.spin_dpi.setRange(72, 1200)
        self.spin_dpi.setValue(300)
        self.spin_dpi.setSuffix(" DPI")

        self.chk_export_grid_only = QCheckBox("Grid Only")
        self.chk_export_grid_only.setChecked(False)
        self.chk_export_grid_only.setToolTip("When checked, Save Array exports only the grid region")
        self.chk_export_grid_only.setVisible(False)

        self.btn_save_secondary = QPushButton("Save Zoomed Cell")
        self.btn_save_secondary.clicked.connect(self._save_active_secondary_plot)

        self.btn_save_legend = QPushButton("Save Legend")
        self.btn_save_legend.clicked.connect(self._save_legend_separately)

        self.btn_save_primary = QPushButton("Save Plot (PDF/PNG/SVG)")
        self.btn_save_primary.setProperty("primary", True)
        self.btn_save_primary.clicked.connect(self._save_active_primary_plot)

        top.addWidget(btn_open)
        top.addWidget(self.lbl_folder, 1)
        top.addWidget(QLabel("Export Resolution:"))
        top.addWidget(self.spin_dpi)
        top.addWidget(self.chk_export_grid_only)
        top.addWidget(self.btn_save_secondary)
        top.addWidget(self.btn_save_legend)
        top.addWidget(self.btn_save_primary)
        layout.addLayout(top)

        self.subtabs = QTabWidget()
        self.subtabs.currentChanged.connect(self._update_top_save_buttons)
        layout.addWidget(self.subtabs, 1)

        self.subtabs.addTab(self._build_viewer_tab(), "Interactive Array Viewer")
        self.subtabs.addTab(self._build_comparison_tab(), "Radius Comparison")
        self.subtabs.addTab(self._build_grouped_tab(), "Grouped Radius Plots (2×2)")
        self.ellipticity_tab = EllipticityMapTab(self)
        self.subtabs.addTab(self.ellipticity_tab, "Ellipticity Map")

        self._update_top_save_buttons(0)
        self._draw_grouped_detail_placeholder()

    def _update_top_save_buttons(self, tab_idx: int) -> None:
        if hasattr(self, "chk_export_grid_only"):
            self.chk_export_grid_only.setVisible(tab_idx == 3)
        if tab_idx == 0:
            self.btn_save_primary.setText("Save Plot (PDF/PNG/SVG)")
            self.btn_save_secondary.setText("Save Zoomed Cell")
            self.btn_save_secondary.setVisible(True)
            self.btn_save_legend.setVisible(False)
        elif tab_idx == 1:
            self.btn_save_primary.setText("Save Plot (PDF/PNG/SVG)")
            self.btn_save_secondary.setVisible(False)
            self.btn_save_legend.setVisible(False)
        elif tab_idx == 3:
            self.btn_save_secondary.setText("Save Array")
            self.btn_save_secondary.setVisible(True)
            self.btn_save_legend.setVisible(False)
            self.btn_save_primary.setText("Save Ellipticity")
        else:
            self.btn_save_primary.setText("Save Plot (PDF/PNG/SVG)")
            self.btn_save_secondary.setText("Save 2\u00d72 Plot")
            self.btn_save_secondary.setVisible(True)
            self.btn_save_legend.setVisible(True)
    def _save_active_primary_plot(self) -> None:
        idx = self.subtabs.currentIndex()
        if idx == 0:
            self._save_figure(self.overview_mpl.figure)
        elif idx == 1:
            self._save_figure(self.comp_mpl.figure)
        elif idx == 3:
            self.ellipticity_tab.save_ellipticity(self.spin_dpi.value())
        else:
            if self.selected_grouped_panel is None:
                QMessageBox.information(
                    self,
                    "No Preview Selected",
                    "Click one of the 4 plots on the left first to preview and save it.",
                )
                return
            self._save_figure(self.grouped_detail_mpl.figure)

    def _save_active_secondary_plot(self) -> None:
        idx = self.subtabs.currentIndex()
        if idx == 0:
            self._save_figure(self.zoom_mpl.figure)
        elif idx == 2:
            self._save_figure(self.grouped_grid_mpl.figure)
        elif idx == 3:
            self.ellipticity_tab.save_array(self.spin_dpi.value(), grid_only=self.chk_export_grid_only.isChecked())

    # ------------------------------------------------------------------
    # Sub-tab 1: Interactive Array Viewer
    # ------------------------------------------------------------------
    def _build_viewer_tab(self) -> QWidget:
        page = QWidget()
        layout = QHBoxLayout(page)

        left = QVBoxLayout()
        self.overview_mpl = MplCanvasWidget()
        self.overview_mpl.canvas.mpl_connect("button_press_event", self._on_overview_click)

        ctrl = QHBoxLayout()
        self.chk_grid = QCheckBox("Grid")
        self.chk_grid.setChecked(True)
        self.chk_mask = QCheckBox("Pillar Mask")
        self.chk_mask.setChecked(True)
        self.chk_ellipses = QCheckBox("Ellipses")
        self.chk_ellipses.setChecked(True)

        for w in (self.chk_grid, self.chk_mask, self.chk_ellipses):
            w.toggled.connect(self._redraw_overview)
            ctrl.addWidget(w)
        ctrl.addStretch()

        left.addWidget(self.overview_mpl, 1)
        left.addLayout(ctrl)

        right = QVBoxLayout()
        self.zoom_mpl = MplCanvasWidget()

        self.info_text = QTextEdit()
        self.info_text.setReadOnly(True)
        self.info_text.setPlaceholderText("Click any pillar in the overview to inspect it.")

        right.addWidget(self.zoom_mpl, 2)
        right.addWidget(self.info_text, 1)

        layout.addLayout(left, 3)
        layout.addLayout(right, 2)
        return page

    # ------------------------------------------------------------------
    # Sub-tab 2: Radius Comparison (with Legend + X/Y Ticks)
    # ------------------------------------------------------------------
    def _build_comparison_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        bar = QHBoxLayout()
        btn_replot = QPushButton("Refresh Plot")
        btn_replot.clicked.connect(self._replot_comparison)

        self.chk_comp_legend = QCheckBox("Show Legend")
        self.chk_comp_legend.setChecked(True)
        self.chk_comp_legend.toggled.connect(self._replot_comparison)

        self.spin_comp_xticks = QSpinBox()
        self.spin_comp_xticks.setRange(2, 100)
        self.spin_comp_xticks.setValue(10)
        self.spin_comp_xticks.valueChanged.connect(self._replot_comparison)

        self.spin_comp_yticks = QSpinBox()
        self.spin_comp_yticks.setRange(2, 50)
        self.spin_comp_yticks.setValue(10)
        self.spin_comp_yticks.valueChanged.connect(self._replot_comparison)

        self._outlier_filter_active: bool = False

        self.cmb_outlier_mode = QComboBox()
        self.cmb_outlier_mode.addItem("Row+Col", "both")
        self.cmb_outlier_mode.addItem("Overall", "overall")
        self.cmb_outlier_mode.addItem("By Row", "row")
        self.cmb_outlier_mode.addItem("By Col", "column")
        self.cmb_outlier_mode.addItem("Manual", "manual")
        self.cmb_outlier_mode.setToolTip("Scope used for outlier detection (select Manual to click squares on the ratio heatmap)")
        self.cmb_outlier_mode.currentIndexChanged.connect(self._on_outlier_mode_changed)

        self.spin_outlier_thresh = QDoubleSpinBox()
        self.spin_outlier_thresh.setRange(0.10, 20.00)
        self.spin_outlier_thresh.setSingleStep(0.05)
        self.spin_outlier_thresh.setDecimals(2)
        self.spin_outlier_thresh.setValue(3.50)
        self.spin_outlier_thresh.setToolTip("Modified Z-score threshold based on Median Absolute Deviation (MAD)")

        self.btn_apply_outlier = QPushButton("Filter")
        self.btn_apply_outlier.setProperty("primary", True)
        self.btn_apply_outlier.setToolTip("Exclude points whose modified Z-score exceeds the threshold")
        self.btn_apply_outlier.clicked.connect(self._apply_outlier_filter)

        self.btn_reset_outlier = QPushButton("Reset")
        self.btn_reset_outlier.setToolTip("Restore all data points")
        self.btn_reset_outlier.clicked.connect(self._reset_outlier_filter)

        self.lbl_outlier_info = QLabel("")
        self.lbl_outlier_info.setStyleSheet("color: #f59e0b; font-weight: 600;")

        bar.addWidget(btn_replot)
        bar.addSpacing(10)
        bar.addWidget(self.chk_comp_legend)
        bar.addSpacing(14)
        bar.addWidget(QLabel("X-Ticks:"))
        bar.addWidget(self.spin_comp_xticks)
        bar.addWidget(QLabel("Y-Ticks:"))
        bar.addWidget(self.spin_comp_yticks)
        bar.addSpacing(14)
        bar.addWidget(QLabel("Outlier Mode:"))
        bar.addWidget(self.cmb_outlier_mode)
        bar.addWidget(QLabel("Threshold:"))
        bar.addWidget(self.spin_outlier_thresh)
        bar.addWidget(self.btn_apply_outlier)
        bar.addWidget(self.btn_reset_outlier)
        bar.addWidget(self.lbl_outlier_info)
        bar.addStretch()

        self.comp_mpl = MplCanvasWidget()
        layout.addLayout(bar)
        layout.addWidget(self.comp_mpl, 1)
        return page

    # ------------------------------------------------------------------
    # Sub-tab 3: Grouped Radius Plots (with Legend + X/Y Ticks next to Font)
    # ------------------------------------------------------------------
    def _build_grouped_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        bar = QHBoxLayout()

        self.chk_grouped_2x2_legend = QCheckBox("Show 2×2 Legend")
        self.chk_grouped_2x2_legend.setChecked(False)
        self.chk_grouped_2x2_legend.toggled.connect(self._replot_grouped_2x2)

        self.cmb_legend_pos = QComboBox()
        self.cmb_legend_pos.addItems([
            "Outside Right",
            "Outside Bottom",
            "Upper Right (Inside)",
            "Upper Left (Inside)",
            "Hidden (Remove Legend)",
        ])
        self.cmb_legend_pos.currentIndexChanged.connect(self._draw_grouped_detail)

        self.spin_leg_font = QSpinBox()
        self.spin_leg_font.setRange(5, 18)
        self.spin_leg_font.setValue(8)
        self.spin_leg_font.valueChanged.connect(self._on_grouped_controls_changed)

        self.spin_grp_xticks = QSpinBox()
        self.spin_grp_xticks.setRange(2, 100)
        self.spin_grp_xticks.setValue(10)
        self.spin_grp_xticks.valueChanged.connect(self._on_grouped_controls_changed)

        self.spin_grp_yticks = QSpinBox()
        self.spin_grp_yticks.setRange(2, 50)
        self.spin_grp_yticks.setValue(6)
        self.spin_grp_yticks.valueChanged.connect(self._on_grouped_controls_changed)

        self.spin_leg_cols = QSpinBox()
        self.spin_leg_cols.setRange(1, 12)
        self.spin_leg_cols.setValue(2)
        self.spin_leg_cols.valueChanged.connect(self._on_grouped_controls_changed)

        bar.addWidget(self.chk_grouped_2x2_legend)
        bar.addSpacing(12)
        bar.addWidget(QLabel("Selected Plot Legend:"))
        bar.addWidget(self.cmb_legend_pos)
        bar.addWidget(QLabel("Font:"))
        bar.addWidget(self.spin_leg_font)
        bar.addWidget(QLabel("X-Ticks:"))
        bar.addWidget(self.spin_grp_xticks)
        bar.addWidget(QLabel("Y-Ticks:"))
        bar.addWidget(self.spin_grp_yticks)
        bar.addWidget(QLabel("Legend Cols:"))
        bar.addWidget(self.spin_leg_cols)
        bar.addStretch()

        split = QHBoxLayout()
        self.grouped_grid_mpl = MplCanvasWidget()
        self.grouped_detail_mpl = MplCanvasWidget()

        split.addWidget(self.grouped_grid_mpl, 1)
        split.addWidget(self.grouped_detail_mpl, 1)

        layout.addLayout(bar)
        layout.addLayout(split, 1)
        return page

    def _on_grouped_controls_changed(self) -> None:
        self._replot_grouped_2x2(keep_selected=True)
        self._draw_grouped_detail()

    # ------------------------------------------------------------------
    # Data Loading
    # ------------------------------------------------------------------
    def _choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select VisionArray Results Folder")
        if folder:
            self.load_folder(Path(folder))

    def load_folder(self, folder: Path) -> None:
        self.busy_changed.emit(True, "Loading results...")
        QApplication.processEvents()
        try:
            self.folder = folder
            self.metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
            with np.load(folder / "pillars.npz", allow_pickle=False) as z:
                self.pillars = {k: np.asarray(z[k]) for k in z.files}

            fit_path = folder / "ellipse_fits.npz"
            if fit_path.exists():
                with np.load(fit_path, allow_pickle=False) as z:
                    self.fits = {k: np.asarray(z[k]) for k in z.files}
                self.rad_data = load_radius_data(fit_path, include_fallbacks=True)
            else:
                self.fits = None
                self.rad_data = None

            img_candidates = [
                p for p in folder.iterdir()
                if p.is_file() and p.suffix.lower() in {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
            ]
            if not img_candidates:
                raise FileNotFoundError("Original image not found in results folder.")
            self.image, _ = load_grayscale_image(img_candidates[0])

            self.lbl_folder.setText(f"Loaded: {folder.name} ({len(self.pillars['patches'])} cells)")
            self.selected_index = None
            self.selected_grouped_panel = None
            self._outlier_filter_active = False
            self.manual_outlier_mask = None
            self._redraw_overview()
            self._replot_comparison()
            self._replot_grouped_2x2(keep_selected=False)
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", str(exc))
        finally:
            self.busy_changed.emit(False, "")

    # ------------------------------------------------------------------
    # Overview & Cell Zoom
    # ------------------------------------------------------------------
    def _redraw_overview(self) -> None:
        if self.image is None or self.pillars is None:
            return
        fig = self.overview_mpl.figure
        fig.clear()
        ax = fig.add_subplot(111)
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
                        (float(x0) + float(self.fits["center_x_cell_px"][i]),
                         float(y0) + float(self.fits["center_y_cell_px"][i])),
                        width=float(self.fits["major_axis_px"][i]),
                        height=float(self.fits["minor_axis_px"][i]),
                        angle=float(self.fits["angle_image_deg"][i]),
                        fill=False,
                    )
                )
            ax.add_collection(PatchCollection(patches, facecolor="none", edgecolor="#7dff91", linewidths=0.8))

        ax.set_title("Click any pillar to inspect")
        self.overview_mpl.canvas.draw_idle()

    def _on_overview_click(self, event) -> None:
        if self.pillars is None or event.xdata is None or event.ydata is None or event.button != 1:
            return
        if getattr(self.overview_mpl.toolbar, "mode", ""):
            return
        x, y = event.xdata, event.ydata
        bounds = self.pillars["bounds_image_xyxy"]
        inside = (
            (x >= bounds[:, 0] - 0.5) & (x < bounds[:, 2] - 0.5)
            & (y >= bounds[:, 1] - 0.5) & (y < bounds[:, 3] - 0.5)
        )
        hits = np.flatnonzero(inside)
        if len(hits) == 0:
            return
        self.selected_index = int(hits[0])
        self._draw_zoomed_cell(self.selected_index)

    def _draw_zoomed_cell(self, idx: int) -> None:
        bounds = self.pillars["bounds_image_xyxy"][idx]
        x0, y0, x1, y1 = map(int, bounds)
        h, w = y1 - y0, x1 - x0
        patch = self.pillars["patches"][idx, :h, :w]
        mask = self.pillars["refined_masks"][idx, :h, :w].astype(bool)

        fig = self.zoom_mpl.figure
        fig.clear()
        ax = fig.add_subplot(111)
        ax.imshow(patch, cmap="gray", origin="upper", interpolation="nearest")

        if self.chk_mask.isChecked() and mask.any():
            ov = np.zeros((h, w, 4), dtype=np.float32)
            ov[mask] = (1.0, 0.15, 0.85, 0.42)
            ax.imshow(ov, origin="upper", interpolation="nearest")

        row = int(self.pillars["row_indices"][idx])
        col = int(self.pillars["column_indices"][idx])
        lines = [f"Cell Index: {idx}  |  Row: {row}, Column: {col}"]

        if self.fits is not None:
            matches = np.flatnonzero(self.fits["cell_index"] == idx)
            if len(matches) and str(self.fits["status"][matches[0]]) == "ok":
                fi = int(matches[0])
                cx = float(self.fits["center_x_cell_px"][fi])
                cy = float(self.fits["center_y_cell_px"][fi])
                maj = float(self.fits["major_axis_px"][fi])
                min_ax = float(self.fits["minor_axis_px"][fi])
                ang = float(self.fits["angle_image_deg"][fi])
                ax.add_patch(Ellipse((cx, cy), maj, min_ax, angle=ang, fill=False, edgecolor="#7dff91", lw=2))
                lines.extend([
                    f"Major Axis: {float(self.fits['major_axis_um'][fi]):.3f} µm",
                    f"Minor Axis: {float(self.fits['minor_axis_um'][fi]):.3f} µm",
                    f"Long Radius: {float(self.fits['major_axis_um'][fi]) / 2:.3f} µm",
                    f"Short Radius: {float(self.fits['minor_axis_um'][fi]) / 2:.3f} µm",
                    f"Axis Ratio (b/a): {float(self.fits['axis_ratio'][fi]):.4f}",
                    f"Eccentricity: {float(self.fits['eccentricity'][fi]):.4f}",
                    f"Angle (image): {ang:.2f}°",
                ])

        ax.set_title(f"Row {row}, Col {col}")
        self.zoom_mpl.canvas.draw_idle()
        self.info_text.setPlainText("\n".join(lines))

    # ------------------------------------------------------------------
    # Radius Plots (Comparison & 2x2 Split Grouped)
    # ------------------------------------------------------------------
    def _on_outlier_mode_changed(self) -> None:
        is_manual = str(self.cmb_outlier_mode.currentData()) == "manual"
        self.spin_outlier_thresh.setEnabled(not is_manual)
        if is_manual and self.rad_data is not None:
            if self.manual_outlier_mask is None or self.manual_outlier_mask.shape != self.rad_data.long_um.shape:
                self.manual_outlier_mask = np.zeros_like(self.rad_data.long_um, dtype=bool)
            n_sel = int(np.count_nonzero(self.manual_outlier_mask))
            self.lbl_outlier_info.setText(f"(Click ratio squares: {n_sel} selected)")
        elif not self._outlier_filter_active:
            self.lbl_outlier_info.setText("")
        self._replot_comparison()

    def _active_rad_data(self) -> RadiusData | None:
        if self.rad_data is None:
            return None
        mode = str(self.cmb_outlier_mode.currentData())
        if not self._outlier_filter_active:
            if mode == "manual":
                n_sel = int(np.count_nonzero(self.manual_outlier_mask)) if self.manual_outlier_mask is not None else 0
                self.lbl_outlier_info.setText(f"(Click ratio squares: {n_sel} selected)")
            else:
                self.lbl_outlier_info.setText("")
            return self.rad_data

        if mode == "manual":
            filtered = apply_manual_outlier_mask(self.rad_data, self.manual_outlier_mask)
            removed = self.rad_data.included_cells - filtered.included_cells
            self.lbl_outlier_info.setText(f"({removed} hidden | Manual)")
            return filtered

        thresh = float(self.spin_outlier_thresh.value())
        mode_lbl = self.cmb_outlier_mode.currentText()
        filtered = filter_radius_outliers(
            self.rad_data,
            threshold=thresh,
            mode=mode,
        )
        removed = self.rad_data.included_cells - filtered.included_cells
        self.lbl_outlier_info.setText(
            f"({removed} hidden | {mode_lbl} @ {thresh:.2f})"
            if removed > 0
            else f"(0 outliers | {mode_lbl} @ {thresh:.2f})"
        )
        return filtered

    def _apply_outlier_filter(self) -> None:
        self._outlier_filter_active = True
        self._replot_comparison()
        self._replot_grouped_2x2(keep_selected=True)
        self._draw_grouped_detail()

    def _reset_outlier_filter(self) -> None:
        self._outlier_filter_active = False
        if self.manual_outlier_mask is not None:
            self.manual_outlier_mask.fill(False)
        self.lbl_outlier_info.setText("")
        self._replot_comparison()
        self._replot_grouped_2x2(keep_selected=True)
        self._draw_grouped_detail()

    def _replot_comparison(self) -> None:
        rdata = self._active_rad_data()
        if rdata is None or rdata.included_cells == 0:
            return
        is_manual = str(self.cmb_outlier_mode.currentData()) == "manual"
        sel_mask = self.manual_outlier_mask if (is_manual and not self._outlier_filter_active) else None
        fig = create_comparison_figure(
            rdata,
            show_legend=self.chk_comp_legend.isChecked(),
            max_x_ticks=self.spin_comp_xticks.value(),
            max_y_ticks=self.spin_comp_yticks.value(),
            selected_mask=None,
        )
        self.comp_mpl.set_figure(fig)
        if hasattr(self, "ellipticity_tab"):
            self.ellipticity_tab.set_data(
                rdata,
                self.folder,
                image=self.image,
                pillars=self.pillars,
                fits=self.fits,
            )
        self._manual_patches.clear()

        if sel_mask is not None and len(fig.axes) >= 3:
            self._sync_manual_patches(fig.axes[2], sel_mask)

        if self._ratio_click_cid is not None:
            try:
                self.comp_mpl.canvas.mpl_disconnect(self._ratio_click_cid)
            except Exception:
                pass
        self._ratio_click_cid = self.comp_mpl.canvas.mpl_connect(
            "button_press_event", self._on_ratio_click
        )

    def _sync_manual_patches(self, ax, mask: np.ndarray) -> None:
        from matplotlib.patches import Rectangle
        for patch in self._manual_patches.values():
            try:
                patch.remove()
            except Exception:
                pass
        self._manual_patches.clear()
        sel_rows, sel_cols = np.where(mask)
        for sr, sc in zip(sel_rows, sel_cols):
            r_int, c_int = int(sr), int(sc)
            rect = Rectangle(
                (c_int - 0.5, r_int - 0.5),
                1.0,
                1.0,
                fill=False,
                edgecolor="#ffffff",
                linewidth=1.8,
                zorder=5,
            )
            ax.add_patch(rect)
            self._manual_patches[(r_int, c_int)] = rect

    def _on_ratio_click(self, event) -> None:
        if self.rad_data is None or str(self.cmb_outlier_mode.currentData()) != "manual":
            return
        if event.button != 1 or event.xdata is None or event.ydata is None:
            return
        if getattr(self.comp_mpl.toolbar, "mode", ""):
            return
        axes = self.comp_mpl.figure.axes
        if len(axes) < 3 or event.inaxes is not axes[2]:
            return

        ax = axes[2]
        rows, cols = self.rad_data.long_um.shape
        if self.manual_outlier_mask is None or self.manual_outlier_mask.shape != (rows, cols):
            self.manual_outlier_mask = np.zeros((rows, cols), dtype=bool)

        c = int(round(float(event.xdata)))
        r = int(round(float(event.ydata)))
        if not (0 <= r < rows and 0 <= c < cols):
            return

        # If filter was already applied, restore unfiltered view so user can continue editing selection
        if self._outlier_filter_active:
            self._outlier_filter_active = False
            self.manual_outlier_mask[r, c] = ~self.manual_outlier_mask[r, c]
            self._replot_comparison()
            return

        new_state = not bool(self.manual_outlier_mask[r, c])
        self.manual_outlier_mask[r, c] = new_state

        if new_state:
            from matplotlib.patches import Rectangle
            rect = Rectangle(
                (c - 0.5, r - 0.5),
                1.0,
                1.0,
                fill=False,
                edgecolor="#ffffff",
                linewidth=1.8,
                zorder=5,
            )
            ax.add_patch(rect)
            self._manual_patches[(r, c)] = rect
        else:
            existing = self._manual_patches.pop((r, c), None)
            if existing is not None:
                try:
                    existing.remove()
                except Exception:
                    pass

        n_sel = int(np.count_nonzero(self.manual_outlier_mask))
        self.lbl_outlier_info.setText(f"(Click ratio squares: {n_sel} selected)")
        self.comp_mpl.canvas.draw_idle()

    def _replot_grouped_2x2(self, keep_selected: bool = True) -> None:
        rdata = self._active_rad_data()
        if rdata is None or rdata.included_cells == 0:
            return
        fig = create_grouped_bar_figure(
            rdata,
            show_legend=self.chk_grouped_2x2_legend.isChecked(),
            legend_ncol=self.spin_leg_cols.value(),
            legend_fontsize=self.spin_leg_font.value(),
            max_x_ticks=self.spin_grp_xticks.value(),
            max_y_ticks=self.spin_grp_yticks.value(),
        )
        fig.suptitle("Click any of the 4 plots to preview on the right →", fontsize=12)
        self.grouped_grid_mpl.set_figure(fig)
        self.grouped_grid_mpl.canvas.mpl_connect("button_press_event", self._on_grouped_2x2_click)
        if not keep_selected or self.selected_grouped_panel is None:
            self._draw_grouped_detail_placeholder()

    def _draw_grouped_detail_placeholder(self) -> None:
        fig = plt.figure(figsize=(8, 6), constrained_layout=True)
        ax = fig.add_subplot(111)
        ax.set_facecolor("#f8fafc")
        ax.text(
            0.5,
            0.5,
            "Preview will appear here.\n\nClick any of the 4 plots on the left to inspect.",
            ha="center",
            va="center",
            fontsize=12,
            color="#64748b",
            transform=ax.transAxes,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#cbd5e1")
        self.grouped_detail_mpl.set_figure(fig)

    def _on_grouped_2x2_click(self, event) -> None:
        if event.inaxes is None or event.button != 1:
            return
        axes = self.grouped_grid_mpl.figure.axes
        if event.inaxes in axes:
            self.selected_grouped_panel = axes.index(event.inaxes)
            self._draw_grouped_detail()

    def _draw_grouped_detail(self) -> None:
        rdata = self._active_rad_data()
        if rdata is None or rdata.included_cells == 0 or self.selected_grouped_panel is None:
            self._draw_grouped_detail_placeholder()
            return

        panels = [
            (rdata.long_um, "row", "Long"),
            (rdata.short_um, "row", "Short"),
            (rdata.long_um, "column", "Long"),
            (rdata.short_um, "column", "Short"),
        ]
        mat, x_dir, name = panels[self.selected_grouped_panel]

        fig = plt.figure(figsize=(8, 6), constrained_layout=True)
        ax = fig.add_subplot(111)
        _grouped_bar_panel(
            ax,
            mat,
            x_direction=x_dir,
            radius_name=name,
            show_legend=False,
            max_x_ticks=self.spin_grp_xticks.value(),
            max_y_ticks=self.spin_grp_yticks.value(),
        )

        mode = self.cmb_legend_pos.currentText()
        font_sz = self.spin_leg_font.value()
        ncols = self.spin_leg_cols.value()
        handles, labels = ax.get_legend_handles_labels()

        if handles and mode != "Hidden (Remove Legend)":
            title = "Column" if x_dir == "row" else "Row"
            if mode == "Outside Right":
                ax.legend(
                    handles, labels, title=title, fontsize=font_sz, ncol=ncols,
                    loc="upper left", bbox_to_anchor=(1.02, 1.0),
                )
            elif mode == "Outside Bottom":
                ax.legend(
                    handles, labels, title=title, fontsize=font_sz, ncol=max(ncols, 4),
                    loc="upper center", bbox_to_anchor=(0.5, -0.14),
                )
            elif mode == "Upper Right (Inside)":
                leg = ax.legend(handles, labels, title=title, fontsize=font_sz, ncol=ncols, loc="upper right")
                leg.set_draggable(True)
            elif mode == "Upper Left (Inside)":
                leg = ax.legend(handles, labels, title=title, fontsize=font_sz, ncol=ncols, loc="upper left")
                leg.set_draggable(True)

        self.grouped_detail_mpl.set_figure(fig)

    def _save_legend_separately(self) -> None:
        if self.selected_grouped_panel is None or not self.grouped_detail_mpl.figure.axes:
            QMessageBox.information(self, "No Legend", "Select one of the 4 plots on the left first.")
            return
        ax = self.grouped_detail_mpl.figure.axes[0]
        handles, labels = ax.get_legend_handles_labels()
        if not handles:
            QMessageBox.information(self, "No Legend", "No legend items available to save.")
            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Legend",
            "legend.pdf",
            "PDF Vector (*.pdf);;PNG Image (*.png);;SVG Vector (*.svg)",
        )
        if not path:
            return

        self.busy_changed.emit(True, "Saving legend...")
        QApplication.processEvents()
        try:
            leg_fig = plt.figure(figsize=(4, 4))
            leg_ax = leg_fig.add_subplot(111)
            leg_ax.axis("off")
            leg_ax.legend(
                handles,
                labels,
                loc="center",
                ncol=self.spin_leg_cols.value(),
                fontsize=self.spin_leg_font.value(),
                frameon=True,
            )
            leg_fig.savefig(path, dpi=self.spin_dpi.value(), bbox_inches="tight", facecolor="white")
            plt.close(leg_fig)
            QMessageBox.information(self, "Saved", f"Legend saved to:\n{path}")
        finally:
            self.busy_changed.emit(False, "")

    def _save_figure(self, fig) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Plot",
            "plot.pdf",
            "PDF Vector (*.pdf);;PNG Image (*.png);;SVG Vector (*.svg)",
        )
        if not path:
            return
        self.busy_changed.emit(True, "Saving plot...")
        QApplication.processEvents()
        try:
            fig.savefig(path, dpi=self.spin_dpi.value(), bbox_inches="tight", facecolor="white")
            QMessageBox.information(self, "Saved", f"Plot saved at {self.spin_dpi.value()} DPI to:\n{path}")
        finally:
            self.busy_changed.emit(False, "")
