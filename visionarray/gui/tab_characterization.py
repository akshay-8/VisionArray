# Author: Akshay Sunil Bhadage
# Date: 22-Kartik-2083

from __future__ import annotations

import json
import shutil
from pathlib import Path
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle, Ellipse

from PySide6.QtCore import Qt, Signal, QPointF
from PySide6.QtGui import QKeySequence, QShortcut, QPainter, QPolygonF, QColor
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QSplitter,
    QScrollArea,
    QFrame,
    QSizePolicy,
    QTabWidget,
    QPushButton,
    QLabel,
    QFileDialog,
    QGroupBox,
    QFormLayout,
    QSpinBox,
    QDoubleSpinBox,
    QComboBox,
    QLineEdit,
    QCheckBox,
    QMessageBox,
    QProgressBar,
    QTextEdit,
)

from visionarray import __version__
from visionarray.core.image_io import load_grayscale_image, SUPPORTED_FILTER
from visionarray.core.calibration import (
    find_scale_bar_candidates,
    detect_scale_length_ocr,
    parse_length_um,
)
from visionarray.core.counting import auto_count_grid
from visionarray.core.detection import (
    make_grid_bounds,
    detect_grid,
    detect_structure_in_cell,
    find_initial_threshold,
    pack_grid_cells,
)
from visionarray.core.refinement import refine_boundary
from visionarray.core.recovery import recover_problem_cells
from visionarray.core.ellipse_fit import fit_saved_analysis
from visionarray.core.radius_analysis import (
    load_radius_data,
    create_grouped_bar_figure,
    create_comparison_figure,
    save_summary_csv,
)
from visionarray.gui.widgets.image_canvas import ImageCanvas
from visionarray.gui.widgets.mpl_canvas import MplCanvasWidget
from visionarray.gui.workers import FunctionWorker
from visionarray.gui.settings import AppSettings


class _NavEdgeButton(QPushButton):
    """Flush edge navigation button with crisp vector triangle arrow."""

    def __init__(self, direction: str, tip: str, parent=None):
        super().__init__("", parent)
        self._dir = direction  # "up", "down", "left", "right"
        self.setProperty("dpad", True)
        self.setToolTip(tip)
        self.setFocusPolicy(Qt.NoFocus)
        if direction in ("up", "down"):
            self.setFixedHeight(18)
            self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        else:
            self.setFixedWidth(18)
            self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#e2e8f0") if self.isEnabled() else QColor("#64748b"))

        cx = self.width() / 2.0
        cy = self.height() / 2.0
        r = 4.5

        if self._dir == "up":
            pts = [QPointF(cx, cy - r), QPointF(cx - r * 1.3, cy + r * 0.8), QPointF(cx + r * 1.3, cy + r * 0.8)]
        elif self._dir == "down":
            pts = [QPointF(cx, cy + r), QPointF(cx - r * 1.3, cy - r * 0.8), QPointF(cx + r * 1.3, cy - r * 0.8)]
        elif self._dir == "left":
            pts = [QPointF(cx - r, cy), QPointF(cx + r * 0.8, cy - r * 1.3), QPointF(cx + r * 0.8, cy + r * 1.3)]
        else:
            pts = [QPointF(cx + r, cy), QPointF(cx - r * 0.8, cy - r * 1.3), QPointF(cx - r * 0.8, cy + r * 1.3)]

        p.drawPolygon(QPolygonF(pts))
        p.end()


class CharacterizationTab(QWidget):
    export_completed = Signal(str)
    busy_changed = Signal(bool, str)

    def __init__(self, settings: AppSettings, parent=None):
        super().__init__(parent)
        self.settings = settings

        self.image_path: Path | None = None
        self.image: np.ndarray | None = None
        self.image_info: dict = {}
        self.array_box: tuple[int, int, int, int] | None = None

        self.scale_box: tuple[int, int, int, int] | None = None
        self.calibration: dict | None = None

        self.grid_bounds: np.ndarray | None = None
        self.original_bounds: np.ndarray | None = None
        self.results: list[dict] | None = None
        self.recovered: np.ndarray | None = None
        self.deleted_masks: np.ndarray | None = None
        self.recovery_applied: bool = False
        self.selected_cell_idx: int | None = None

        # Per-cell manual ellipse specs: idx -> {cx, cy, rx, ry, angle_deg} in cell coords
        self.manual_ellipses: dict[int, dict] = {}
        self._zoom_origin_xy: tuple[int, int] = (0, 0)  # (x0 - px0, y0 - py0)
        self._active_drag_handle: str | None = None     # "center", "right", "left", "top", "bottom"

        self._worker: FunctionWorker | None = None

        self._build_ui()
        self.apply_settings(settings)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)

        self.steps = QTabWidget()
        self.steps.currentChanged.connect(self._on_step_changed)
        layout.addWidget(self.steps)

        self.steps.addTab(self._build_step1_image(), "1. Load Image")
        self.steps.addTab(self._build_step2_scale(), "2. Scale Calibration")
        self.steps.addTab(self._build_step3_grid(), "3. Grid && Detection")
        self.steps.addTab(self._build_step4_export(), "4. Fit && Export")

    def _on_step_changed(self, index: int) -> None:
        if index == 1 and self.image is not None:
            self.scale_canvas.setTransform(self.roi_canvas.transform())
            self.scale_canvas.centerOn(
                self.roi_canvas.mapToScene(self.roi_canvas.viewport().rect().center())
            )
        elif index == 2 and self.image is not None and self.grid_bounds is not None:
            self._redraw_grid_canvas(preserve_limits=False)

    def apply_settings(self, settings: AppSettings) -> None:
        self.settings = settings
        for canvas in (self.roi_canvas, self.scale_canvas):
            canvas.loupe_enabled = settings.loupe_enabled
            canvas.loupe_zoom = settings.loupe_zoom
            canvas.loupe_size = settings.loupe_size

    def _wrap_scroll(self, widget: QWidget, min_width: int = 320) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setMinimumWidth(min_width)
        scroll.setWidget(widget)
        return scroll

    def _fit_combo(self, cmb: QComboBox) -> None:
        cmb.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        cmb.setMinimumContentsLength(14)
        cmb.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    # ------------------------------------------------------------------
    # Coordinate helpers for Step 3 (Upright image, y=0 at bottom of crop)
    # ------------------------------------------------------------------
    def _axis_scale_and_unit(self) -> tuple[float, str]:
        if self.calibration is not None and self.calibration.get("um_per_pixel", 0) > 0:
            return float(self.calibration["um_per_pixel"]), "µm"
        return 1.0, "px"

    def _px_to_plot(self, x_px: float, y_px: float) -> tuple[float, float]:
        ax0, _ay0, _ax1, ay1 = self.array_box
        s, _ = self._axis_scale_and_unit()
        return (x_px - ax0) * s, (ay1 - y_px) * s

    def _plot_to_px(self, x_plot: float, y_plot: float) -> tuple[float, float]:
        ax0, _ay0, _ax1, ay1 = self.array_box
        s, _ = self._axis_scale_and_unit()
        return (x_plot / s) + ax0, ay1 - (y_plot / s)

    def _max_cell_shift_px(self) -> int:
        if self.original_bounds is None or len(self.original_bounds) == 0:
            return 10
        avg_w = float(np.mean(self.original_bounds[:, 2] - self.original_bounds[:, 0]))
        return max(1, int(round(0.5 * avg_w)))

    def _make_empty_cell_result(self, shape: tuple[int, int], reason: str = "deleted_by_user") -> dict:
        empty_mask = np.zeros(shape, dtype=bool)
        return {
            "detected": False,
            "center_yx": (np.nan, np.nan),
            "center_roi_yx": (np.nan, np.nan),
            "mask": empty_mask,
            "score": np.nan,
            "touches_border": False,
            "area_fraction": np.nan,
            "refinement": {
                "mask": empty_mask.copy(),
                "success": False,
                "reason": reason,
                "valid_fraction": 0.0,
                "center_yx": (np.nan, np.nan),
                "median_prominence": np.nan,
            },
        }

    def _rasterize_manual_ellipse(self, idx: int) -> dict:
        """Convert a cell's manual ellipse spec into a full detection/refinement result."""
        x0, y0, x1, y1 = map(int, self.grid_bounds[idx])
        ch, cw = y1 - y0, x1 - x0
        spec = self.manual_ellipses[idx]
        cx = float(spec["cx"])
        cy = float(spec["cy"])
        rx = max(0.75, float(spec["rx"]))
        ry = max(0.75, float(spec["ry"]))
        rad = np.radians(float(spec["angle_deg"]))

        yy, xx = np.indices((ch, cw), dtype=np.float64)
        dx = xx - cx
        dy = yy - cy
        cos_a, sin_a = np.cos(rad), np.sin(rad)
        u = dx * cos_a + dy * sin_a
        v = -dx * sin_a + dy * cos_a
        mask = ((u / rx) ** 2 + (v / ry) ** 2) <= 1.0

        touches = bool(
            mask[0, :].any()
            or mask[-1, :].any()
            or mask[:, 0].any()
            or mask[:, -1].any()
        )
        return {
            "detected": bool(mask.any()),
            "center_yx": (cy, cx),
            "center_roi_yx": (float(y0 + cy), float(x0 + cx)),
            "mask": mask,
            "score": 1.0,
            "touches_border": touches,
            "area_fraction": float(mask.mean()),
            "refinement": {
                "mask": mask.copy(),
                "success": bool(mask.any()),
                "reason": "manual_ellipse",
                "valid_fraction": 1.0,
                "center_yx": (cy, cx),
                "median_prominence": 1.0,
            },
        }

    # ------------------------------------------------------------------
    # STEP 1: Load Image & Select Area
    # ------------------------------------------------------------------
    def _build_step1_image(self) -> QWidget:
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(4, 4, 4, 4)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)

        self.roi_canvas = ImageCanvas()
        self.roi_canvas.mode = "rect"
        self.roi_canvas.rect_selected.connect(self._on_area_selected)

        side_widget = QWidget()
        side = QVBoxLayout(side_widget)
        side.setContentsMargins(6, 4, 6, 4)

        box = QGroupBox("Image & Array Area")
        form = QVBoxLayout(box)
        form.setSpacing(8)

        btn_load = QPushButton("Open VCSEL Image...")
        btn_load.setProperty("primary", True)
        btn_load.clicked.connect(self._load_image)

        self.lbl_file = QLabel("No file loaded.")
        self.lbl_file.setWordWrap(True)

        self.lbl_area = QLabel(
            "No area selected.\n"
            "Drag on the image to select the VCSEL array.\n"
            "Drag corners/edges to resize, or drag inside to move."
        )
        self.lbl_area.setWordWrap(True)

        btn_full = QPushButton("Select Entire Image")
        btn_full.clicked.connect(self._use_full_image)

        btn_clear = QPushButton("Clear Selection")
        btn_clear.clicked.connect(self._clear_area_selection)

        btn_next = QPushButton("Next: Scale Calibration →")
        btn_next.setProperty("success", True)
        btn_next.clicked.connect(lambda: self.steps.setCurrentIndex(1))

        form.addWidget(btn_load)
        form.addWidget(self.lbl_file)
        form.addSpacing(8)
        form.addWidget(self.lbl_area)
        form.addWidget(btn_full)
        form.addWidget(btn_clear)
        form.addStretch()
        form.addWidget(btn_next)

        side.addWidget(box)

        splitter.addWidget(self.roi_canvas)
        splitter.addWidget(self._wrap_scroll(side_widget, min_width=320))
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([860, 430])

        layout.addWidget(splitter)
        return page

    def _load_image(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self, "Select VCSEL Array Image", "", SUPPORTED_FILTER
        )
        if not path_str:
            return
        try:
            self.busy_changed.emit(True, "Loading image...")
            self.image_path = Path(path_str)
            self.image, self.image_info = load_grayscale_image(self.image_path)
            self.roi_canvas.set_image(self.image)
            self.scale_canvas.set_image(self.image)

            self.array_box = None
            self.grid_bounds = None
            self.original_bounds = None
            self.results = None
            self.deleted_masks = None
            self.manual_ellipses.clear()
            self.selected_cell_idx = None

            h, w = self.image.shape
            self.lbl_file.setText(f"Loaded: {self.image_path.name}\nShape: {w} × {h} px")
            self.lbl_area.setText(
                "No area selected.\nDrag on the image to draw a selection box."
            )
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", str(exc))
        finally:
            self.busy_changed.emit(False, "")

    def _use_full_image(self) -> None:
        if self.image is None:
            return
        h, w = self.image.shape
        self.roi_canvas.set_selection_rect(0, 0, w, h)
        self._on_area_selected(0, 0, w, h)

    def _clear_area_selection(self) -> None:
        self.roi_canvas.clear_selection()
        self.array_box = None
        self.grid_bounds = None
        self.original_bounds = None
        self.results = None
        self.deleted_masks = None
        self.manual_ellipses.clear()
        self.selected_cell_idx = None
        self.lbl_area.setText("No area selected.\nDrag on the image to draw a selection box.")

    def _on_area_selected(self, x0: int, y0: int, x1: int, y1: int) -> None:
        if self.image is None:
            return
        self.array_box = (x0, y0, x1, y1)
        self.results = None
        self.manual_ellipses.clear()
        self.selected_cell_idx = None
        self.lbl_area.setText(
            f"Selected Area:\n({x0}, {y0}) → ({x1}, {y1})\nSize: {x1 - x0} × {y1 - y0} px"
        )
        self._rebuild_grid_and_draw()

    # ------------------------------------------------------------------
    # STEP 2: Scale Calibration
    # ------------------------------------------------------------------
    def _build_step2_scale(self) -> QWidget:
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(4, 4, 4, 4)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)

        self.scale_canvas = ImageCanvas()
        self.scale_canvas.mode = "rect"
        self.scale_canvas.rect_selected.connect(self._on_scale_box_selected)
        self.scale_canvas.line_measured.connect(self._on_scale_line_measured)

        side_widget = QWidget()
        side = QVBoxLayout(side_widget)
        side.setContentsMargins(6, 4, 6, 4)

        box = QGroupBox("Scale Calibration")
        form = QVBoxLayout(box)
        form.setSpacing(7)

        self.cmb_scale_mode = QComboBox()
        self.cmb_scale_mode.addItems(["Drag Scale Box (Auto Detect)", "Click 2 Endpoints (Manual Line)"])
        self._fit_combo(self.cmb_scale_mode)
        self.cmb_scale_mode.currentIndexChanged.connect(self._change_scale_mode)

        self.cmb_candidates = QComboBox()
        self._fit_combo(self.cmb_candidates)
        self.cmb_candidates.currentIndexChanged.connect(self._on_candidate_picked)

        self.spin_bar_px = QDoubleSpinBox()
        self.spin_bar_px.setRange(0.1, 100000.0)
        self.spin_bar_px.setDecimals(3)
        self.spin_bar_px.setValue(100.0)

        # self.edit_phys = QLineEdit("10 um")
        self.edit_phys = QLineEdit()
        self.edit_phys.setPlaceholderText("e.g. 10 um or 500 nm")

        self.lbl_ocr_status = QLabel("Drag over the scale bar & text to auto-detect.")
        self.lbl_ocr_status.setWordWrap(True)
        self.lbl_ocr_status.setStyleSheet("font-size: 11.5px; color: #94a3b8;")

        self.lbl_cal_result = QLabel("Not calibrated yet.")
        self.lbl_cal_result.setWordWrap(True)

        btn_apply_cal = QPushButton("Apply Calibration")
        btn_apply_cal.setProperty("primary", True)
        btn_apply_cal.clicked.connect(self._apply_calibration)

        btn_next = QPushButton("Next: Grid && Detection →")
        btn_next.setProperty("success", True)
        btn_next.clicked.connect(lambda: self.steps.setCurrentIndex(2))

        form.addWidget(QLabel("Selection Mode:"))
        form.addWidget(self.cmb_scale_mode)
        form.addWidget(QLabel("Detected Bar Candidates:"))
        form.addWidget(self.cmb_candidates)

        num_form = QFormLayout()
        num_form.setContentsMargins(0, 4, 0, 4)
        num_form.addRow("Bar (px):", self.spin_bar_px)
        num_form.addRow("Length:", self.edit_phys)
        form.addLayout(num_form)
        form.addWidget(self.lbl_ocr_status)

        form.addWidget(btn_apply_cal)
        form.addWidget(self.lbl_cal_result)
        form.addStretch()
        form.addWidget(btn_next)

        side.addWidget(box)

        splitter.addWidget(self.scale_canvas)
        splitter.addWidget(self._wrap_scroll(side_widget, min_width=320))
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([860, 430])

        layout.addWidget(splitter)
        return page

    def _change_scale_mode(self, idx: int) -> None:
        self.scale_canvas.mode = "rect" if idx == 0 else "line"
        self.scale_canvas.clear_selection()

    # def _on_scale_box_selected(self, x0: int, y0: int, x1: int, y1: int) -> None:
    #     if self.image is None:
    #         return
    #     self.scale_box = (x0, y0, x1, y1)
    #     sub = self.image[y0:y1, x0:x1]
    #     cands = find_scale_bar_candidates(sub)

    #     self.cmb_candidates.blockSignals(True)
    #     self.cmb_candidates.clear()
    #     for i, (_, _, w, h) in enumerate(cands):
    #         self.cmb_candidates.addItem(f"[{i}] width={w} px, h={h} px", float(w))
    #     self.cmb_candidates.blockSignals(False)

    #     if cands:
    #         self.spin_bar_px.setValue(float(cands[0][2]))

    #     ocr = read_ocr_text(sub)
    #     parsed = parse_length_um(ocr)
    #     if parsed is not None:
    #         self.edit_phys.setText(f"{parsed:g} um")
    
    def _on_scale_box_selected(self, x0: int, y0: int, x1: int, y1: int) -> None:
        if self.image is None:
            return
        self.scale_box = (x0, y0, x1, y1)
        sub = self.image[y0:y1, x0:x1]
        cands = find_scale_bar_candidates(sub)

        self.cmb_candidates.blockSignals(True)
        self.cmb_candidates.clear()
        for i, (_, _, w, h) in enumerate(cands):
            self.cmb_candidates.addItem(f"[{i}] width={w} px, h={h} px", float(w))
        self.cmb_candidates.blockSignals(False)

        if cands:
            self.spin_bar_px.setValue(float(cands[0][2]))

        self.busy_changed.emit(True, "Reading scale label...")
        try:
            parsed, raw_text, status_msg = detect_scale_length_ocr(sub, bar_boxes=cands)
            self._last_ocr_text = raw_text
            if parsed is not None:
                self.edit_phys.setText(f"{parsed:g} um")
                self.lbl_ocr_status.setStyleSheet("font-size: 11.5px; color: #10b981;")
            else:
                self.lbl_ocr_status.setStyleSheet("font-size: 11.5px; color: #f59e0b;")
            self.lbl_ocr_status.setText(status_msg)
        finally:
            self.busy_changed.emit(False, "")

    def _on_candidate_picked(self, idx: int) -> None:
        val = self.cmb_candidates.itemData(idx)
        if val is not None:
            self.spin_bar_px.setValue(float(val))

    def _on_scale_line_measured(self, length_px: float) -> None:
        self.spin_bar_px.setValue(length_px)

    def _apply_calibration(self) -> None:
        bar_px = float(self.spin_bar_px.value())
        phys_um = parse_length_um(self.edit_phys.text())
        if phys_um is None or phys_um <= 0 or bar_px <= 0:
            QMessageBox.warning(
                self, "Invalid Calibration", "Enter a valid positive length (e.g. '10 um' or '500 nm')."
            )
            return

        self.calibration = {
            "bar_length_pixels": bar_px,
            "bar_length_um": phys_um,
            "um_per_pixel": phys_um / bar_px,
            "bar_selection_method": "gui_calibration",
            "ocr_text": "",
        }
        self.lbl_cal_result.setText(
            f"Calibrated: {self.calibration['um_per_pixel']:.6g} µm/pixel"
        )
        if self.image is not None and self.grid_bounds is not None:
            self._redraw_grid_canvas(preserve_limits=False)

    # ------------------------------------------------------------------
    # STEP 3: Grid & Detection + Cell Adjustment (Auto / Manual)
    # ------------------------------------------------------------------
    def _build_step3_grid(self) -> QWidget:
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(4, 4, 4, 4)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)

        self.grid_mpl = MplCanvasWidget()
        self.grid_mpl.canvas.mpl_connect("button_press_event", self._on_grid_click)

        side_widget = QWidget()
        side = QVBoxLayout(side_widget)
        side.setContentsMargins(4, 2, 6, 4)
        side.setSpacing(8)

        # --- Grid & Detection Controls ---
        box_grid = QGroupBox("Grid & Detection")
        g_lay = QVBoxLayout(box_grid)
        g_lay.setSpacing(6)

        row_rc = QHBoxLayout()
        self.spin_rows = QSpinBox()
        self.spin_rows.setRange(1, 200)
        self.spin_rows.setValue(5)
        self.spin_rows.valueChanged.connect(self._on_grid_dims_changed)

        self.spin_cols = QSpinBox()
        self.spin_cols.setRange(1, 200)
        self.spin_cols.setValue(5)
        self.spin_cols.valueChanged.connect(self._on_grid_dims_changed)

        row_rc.addWidget(QLabel("Rows:"))
        row_rc.addWidget(self.spin_rows)
        row_rc.addWidget(QLabel("Cols:"))
        row_rc.addWidget(self.spin_cols)

        row_pol = QHBoxLayout()
        self.cmb_polarity = QComboBox()
        self.cmb_polarity.addItems(["bright", "dark"])
        self.cmb_polarity.setCurrentText(self.settings.default_polarity)

        btn_autocount = QPushButton("Auto-Count")
        btn_autocount.setProperty("accent", True)
        btn_autocount.clicked.connect(self._run_auto_count)

        row_pol.addWidget(QLabel("Polarity:"))
        row_pol.addWidget(self.cmb_polarity, 1)
        row_pol.addWidget(btn_autocount)

        row_ts = QHBoxLayout()
        self.spin_thresh = QDoubleSpinBox()
        self.spin_thresh.setRange(0.05, 0.95)
        self.spin_thresh.setSingleStep(0.02)
        self.spin_thresh.setValue(0.50)

        self.spin_sigma = QDoubleSpinBox()
        self.spin_sigma.setRange(0.0, 10.0)
        self.spin_sigma.setSingleStep(0.25)
        self.spin_sigma.setValue(self.settings.default_sigma)

        row_ts.addWidget(QLabel("Thresh:"))
        row_ts.addWidget(self.spin_thresh)
        row_ts.addWidget(QLabel("Sigma:"))
        row_ts.addWidget(self.spin_sigma)

        row_btns = QHBoxLayout()
        btn_autothresh = QPushButton("Auto Threshold")
        btn_autothresh.clicked.connect(self._run_auto_threshold)

        btn_detect = QPushButton("Detect Masks")
        btn_detect.setProperty("primary", True)
        btn_detect.clicked.connect(self._run_detection_preview)

        row_btns.addWidget(btn_autothresh)
        row_btns.addWidget(btn_detect)

        self.lbl_grid_status = QLabel("Select an area in Step 1, then detect masks.")
        self.lbl_grid_status.setWordWrap(True)

        g_lay.addLayout(row_rc)
        g_lay.addLayout(row_pol)
        g_lay.addLayout(row_ts)
        g_lay.addLayout(row_btns)
        g_lay.addWidget(self.lbl_grid_status)

        # --- Cell Adjustment (Auto / Manual) ---
        box_adj = QGroupBox("Cell Adjustment (Auto / Manual)")
        adj_lay = QVBoxLayout(box_adj)
        adj_lay.setSpacing(7)

        btn_auto_adj = QPushButton("Auto-Adjust Boundary-Crossing Cells")
        btn_auto_adj.setProperty("autoAdj", True)
        btn_auto_adj.clicked.connect(self._run_auto_cell_adjust)

        self.manual_card = QFrame()
        self.manual_card.setProperty("manualHeader", True)
        self.manual_card.setProperty("manualActive", "false")
        mc_lay = QHBoxLayout(self.manual_card)
        mc_lay.setContentsMargins(10, 6, 10, 6)

        self.chk_manual_adj = QCheckBox("Manual Cell Select (click cell on grid)")
        self.chk_manual_adj.toggled.connect(self._on_manual_mode_toggled)
        mc_lay.addWidget(self.chk_manual_adj)

        self.lbl_sel_cell = QLabel("No cell selected.")
        self.lbl_sel_cell.setWordWrap(True)

        self.manual_panel = QWidget()
        self.manual_panel.setAutoFillBackground(True)
        mp_vbox = QVBoxLayout(self.manual_panel)
        mp_vbox.setContentsMargins(0, 2, 0, 2)
        mp_vbox.setSpacing(6)

        adj_split = QHBoxLayout()
        adj_split.setContentsMargins(0, 0, 0, 0)
        adj_split.setSpacing(8)

        # Left 2/3: Square zoomed cell preview with flush 4-edge vector arrow buttons
        self.nav_wrap = QFrame()
        self.nav_wrap.setFocusPolicy(Qt.StrongFocus)
        self.nav_wrap.setFixedSize(222, 222)
        nav_grid = QGridLayout(self.nav_wrap)
        nav_grid.setContentsMargins(0, 0, 0, 0)
        nav_grid.setSpacing(0)

        def _make_nav_edge_btn(direction: str, tip: str, dr: int, dc: int) -> _NavEdgeButton:
            b = _NavEdgeButton(direction, tip, self.nav_wrap)
            if direction == "up":
                b.setStyleSheet("border-radius: 0px; border-top-left-radius: 5px; border-top-right-radius: 5px;")
            elif direction == "down":
                b.setStyleSheet("border-radius: 0px; border-bottom-left-radius: 5px; border-bottom-right-radius: 5px;")
            else:
                b.setStyleSheet("border-radius: 0px;")
            b.clicked.connect(lambda: self._step_preview_cell_and_focus(dr, dc))
            return b

        self.btn_nav_up = _make_nav_edge_btn("up", "Previous row (wraps to previous column)", -1, 0)
        self.btn_nav_down = _make_nav_edge_btn("down", "Next row (wraps to next column)", 1, 0)
        self.btn_nav_left = _make_nav_edge_btn("left", "Previous cell (wraps to row above)", 0, -1)
        self.btn_nav_right = _make_nav_edge_btn("right", "Next cell (wraps to row below)", 0, 1)

        self.cell_zoom_mpl = MplCanvasWidget(compact=True)
        self.cell_zoom_mpl.setAutoFillBackground(True)
        self.cell_zoom_mpl.setFixedSize(186, 186)

        nav_grid.addWidget(self.btn_nav_up, 0, 0, 1, 3)
        nav_grid.addWidget(self.btn_nav_left, 1, 0)
        nav_grid.addWidget(self.cell_zoom_mpl, 1, 1)
        nav_grid.addWidget(self.btn_nav_right, 1, 2)
        nav_grid.addWidget(self.btn_nav_down, 2, 0, 1, 3)

        for key, dr, dc in (
            (Qt.Key_Left, 0, -1),
            (Qt.Key_Right, 0, 1),
            (Qt.Key_Up, -1, 0),
            (Qt.Key_Down, 1, 0),
        ):
            sc = QShortcut(QKeySequence(key), self.nav_wrap)
            sc.setContext(Qt.WidgetWithChildrenShortcut)
            sc.activated.connect(lambda r=dr, c=dc: self._step_preview_cell(r, c))

        self.cell_zoom_mpl.canvas.mpl_connect("button_press_event", self._on_zoom_press)
        self.cell_zoom_mpl.canvas.mpl_connect("motion_notify_event", self._on_zoom_motion)
        self.cell_zoom_mpl.canvas.mpl_connect("button_release_event", self._on_zoom_release)

        # Right 1/3: Step > Step Input > Compact Console D-Pad
        ctrl_col_widget = QWidget()
        ctrl_col = QVBoxLayout(ctrl_col_widget)
        ctrl_col.setContentsMargins(0, 0, 0, 0)
        ctrl_col.setSpacing(5)
        ctrl_col.setAlignment(Qt.AlignVCenter | Qt.AlignHCenter)

        lbl_step = QLabel("Step")
        lbl_step.setAlignment(Qt.AlignCenter)

        self.spin_nudge = QSpinBox()
        self.spin_nudge.setRange(1, 30)
        self.spin_nudge.setValue(2)
        self.spin_nudge.setSuffix(" px")
        self.spin_nudge.setFixedWidth(84)

        dpad_container = QWidget()
        dpad = QGridLayout(dpad_container)
        dpad.setContentsMargins(0, 3, 0, 3)
        dpad.setSpacing(3)

        def make_dpad_btn(text: str, tooltip: str) -> QPushButton:
            b = QPushButton(text)
            b.setProperty("dpad", True)
            b.setFixedSize(28, 28)
            b.setToolTip(tooltip)
            return b

        btn_up = make_dpad_btn("▲", "Move cell up")
        btn_down = make_dpad_btn("▼", "Move cell down")
        btn_left = make_dpad_btn("◀", "Move cell left")
        btn_right = make_dpad_btn("▶", "Move cell right")
        btn_reset = make_dpad_btn("↺", "Reset cell to original position")

        btn_up.clicked.connect(lambda: self._nudge_selected_cell(0, -self.spin_nudge.value()))
        btn_down.clicked.connect(lambda: self._nudge_selected_cell(0, self.spin_nudge.value()))
        btn_left.clicked.connect(lambda: self._nudge_selected_cell(-self.spin_nudge.value(), 0))
        btn_right.clicked.connect(lambda: self._nudge_selected_cell(self.spin_nudge.value(), 0))
        btn_reset.clicked.connect(self._reset_selected_cell)

        dpad.addWidget(btn_up, 0, 1)
        dpad.addWidget(btn_left, 1, 0)
        dpad.addWidget(btn_reset, 1, 1)
        dpad.addWidget(btn_right, 1, 2)
        dpad.addWidget(btn_down, 2, 1)

        self.lbl_max_shift = QLabel("Max: ±-- px")
        self.lbl_max_shift.setAlignment(Qt.AlignCenter)
        self.lbl_max_shift.setStyleSheet("font-size: 11px; color: #94a3b8;")

        ctrl_col.addWidget(lbl_step)
        ctrl_col.addWidget(self.spin_nudge, 0, Qt.AlignHCenter)
        ctrl_col.addWidget(dpad_container, 0, Qt.AlignHCenter)
        ctrl_col.addWidget(self.lbl_max_shift)

        adj_split.addWidget(self.nav_wrap, 2, Qt.AlignVCenter)
        adj_split.addWidget(ctrl_col_widget, 1, Qt.AlignVCenter)

        # Manual Ellipse Mask creation + Rotation + Delete / Restore controls
        ellipse_row = QHBoxLayout()
        ellipse_row.setSpacing(6)

        self.btn_add_ellipse = QPushButton("Add Ellipse Mask")
        self.btn_add_ellipse.setProperty("primary", True)
        self.btn_add_ellipse.setToolTip(
            "Insert a circle (half cell size) with 4 directional arrows & center handle to shape a manual mask"
        )
        self.btn_add_ellipse.clicked.connect(self._add_manual_ellipse)

        self.lbl_angle = QLabel("Angle:")
        self.spin_ellipse_angle = QSpinBox()
        self.spin_ellipse_angle.setRange(-90, 90)
        self.spin_ellipse_angle.setSingleStep(5)
        self.spin_ellipse_angle.setValue(0)
        self.spin_ellipse_angle.setSuffix("°")
        self.spin_ellipse_angle.setFixedWidth(68)
        self.spin_ellipse_angle.valueChanged.connect(self._on_ellipse_angle_changed)

        ellipse_row.addWidget(self.btn_add_ellipse, 1)
        ellipse_row.addWidget(self.lbl_angle)
        ellipse_row.addWidget(self.spin_ellipse_angle)

        self.lbl_ellipse_hint = QLabel("Drag center ● to move, arrows ▲▼◀▶ to reshape ellipse.")
        self.lbl_ellipse_hint.setStyleSheet("font-size: 11px; color: #38bdf8;")
        self.lbl_ellipse_hint.setWordWrap(True)
        self.lbl_ellipse_hint.setVisible(False)

        mask_btn_row = QHBoxLayout()
        mask_btn_row.setSpacing(6)

        self.btn_delete_mask = QPushButton("Delete Mask")
        self.btn_delete_mask.setProperty("danger", True)
        self.btn_delete_mask.setToolTip("Exclude this cell (e.g. dust/dirt) from fitting and analysis")
        self.btn_delete_mask.clicked.connect(self._delete_selected_mask)

        self.btn_restore_mask = QPushButton("Restore Mask")
        self.btn_restore_mask.setToolTip("Recalculate and restore the automatic mask for the selected cell")
        self.btn_restore_mask.clicked.connect(self._restore_selected_mask)

        mask_btn_row.addWidget(self.btn_delete_mask)
        mask_btn_row.addWidget(self.btn_restore_mask)

        mp_vbox.addLayout(adj_split)
        mp_vbox.addLayout(ellipse_row)
        mp_vbox.addWidget(self.lbl_ellipse_hint)
        mp_vbox.addLayout(mask_btn_row)

        adj_lay.addWidget(btn_auto_adj)
        adj_lay.addWidget(self.manual_card)
        adj_lay.addWidget(self.lbl_sel_cell)
        adj_lay.addWidget(self.manual_panel)

        self._on_manual_mode_toggled(False)

        btn_next = QPushButton("Next: Fit && Export →")
        btn_next.setProperty("success", True)
        btn_next.clicked.connect(lambda: self.steps.setCurrentIndex(3))

        side.addWidget(box_grid)
        side.addWidget(box_adj)
        side.addStretch()
        side.addWidget(btn_next)

        splitter.addWidget(self.grid_mpl)
        splitter.addWidget(self._wrap_scroll(side_widget, min_width=360))
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([820, 440])

        layout.addWidget(splitter)
        return page

    def _sync_manual_ellipse_controls(self) -> None:
        has_manual = (
            self.selected_cell_idx is not None
            and self.selected_cell_idx in self.manual_ellipses
        )
        self.lbl_angle.setVisible(has_manual)
        self.spin_ellipse_angle.setVisible(has_manual)
        self.lbl_ellipse_hint.setVisible(has_manual)
        if has_manual:
            self.spin_ellipse_angle.blockSignals(True)
            self.spin_ellipse_angle.setValue(int(round(self.manual_ellipses[self.selected_cell_idx]["angle_deg"])))
            self.spin_ellipse_angle.blockSignals(False)

    def _on_manual_mode_toggled(self, checked: bool) -> None:
        self.manual_card.setProperty("manualActive", "true" if checked else "false")
        self.manual_card.style().unpolish(self.manual_card)
        self.manual_card.style().polish(self.manual_card)

        for w in (
            self.spin_nudge,
            self.btn_add_ellipse,
            self.spin_ellipse_angle,
            self.btn_delete_mask,
            self.btn_restore_mask,
        ):
            w.setEnabled(checked)
        for btn in self.manual_panel.findChildren(QPushButton):
            if btn not in (self.btn_nav_up, self.btn_nav_down, self.btn_nav_left, self.btn_nav_right):
                btn.setEnabled(checked)

        self._active_drag_handle = None
        self._sync_manual_ellipse_controls()
        self._draw_selected_cell_zoom()

    def _step_preview_cell_and_focus(self, dr: int, dc: int) -> None:
        self.nav_wrap.setFocus(Qt.OtherFocusReason)
        self._step_preview_cell(dr, dc)

    def _step_preview_cell(self, dr: int, dc: int) -> None:
        if self.grid_bounds is None or len(self.grid_bounds) == 0:
            return
        rows = self.spin_rows.value()
        cols = self.spin_cols.value()
        total = rows * cols
        if len(self.grid_bounds) != total:
            return

        if self.selected_cell_idx is None:
            new_idx = 0
        else:
            r, c = divmod(self.selected_cell_idx, cols)
            if dc != 0:
                # Row-major wrap: right past last col -> next row col 0; left past col 0 -> prev row last col
                new_idx = (self.selected_cell_idx + dc) % total
            else:
                # Column-major wrap: down past last row -> col+1 row 0; up past row 0 -> col-1 last row
                col_major = c * rows + r
                new_col_major = (col_major + dr) % total
                nc, nr = divmod(new_col_major, rows)
                new_idx = nr * cols + nc

        self.selected_cell_idx = int(new_idx)
        self._active_drag_handle = None
        self._update_selected_cell_label()
        self._sync_manual_ellipse_controls()
        self._redraw_grid_canvas(preserve_limits=True)
        self._draw_selected_cell_zoom()

    def _draw_cell_zoom_placeholder(self) -> None:
        fig = self.cell_zoom_mpl.figure
        fig.clear()
        bg = "#162032" if not self.chk_manual_adj.isChecked() else "#1e293b"
        fg = "#64748b" if not self.chk_manual_adj.isChecked() else "#94a3b8"
        fig.patch.set_facecolor(bg)
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_facecolor(bg)
        ax.text(
            0.5,
            0.5,
            "Selected cell preview\nwill appear here",
            ha="center",
            va="center",
            color=fg,
            fontsize=8.5,
            transform=ax.transAxes,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#334155")
        self.cell_zoom_mpl.canvas.draw_idle()

    def _on_grid_dims_changed(self) -> None:
        self.results = None
        self.manual_ellipses.clear()
        self.selected_cell_idx = None
        self.lbl_sel_cell.setText("No cell selected.")
        self._sync_manual_ellipse_controls()
        self._draw_cell_zoom_placeholder()
        self._rebuild_grid_and_draw()

    def _rebuild_grid_and_draw(self) -> None:
        if self.image is None or self.array_box is None:
            return
        ax0, ay0, ax1, ay1 = self.array_box
        roi_h, roi_w = ay1 - ay0, ax1 - ax0
        try:
            local_bounds = make_grid_bounds(
                (roi_h, roi_w), (0, 0, roi_w, roi_h), self.spin_rows.value(), self.spin_cols.value()
            )
            full_bounds = local_bounds + np.asarray([ax0, ay0, ax0, ay0], dtype=np.int64)
            self.original_bounds = full_bounds.copy()
            self.grid_bounds = full_bounds.copy()
            self.recovered = np.zeros(len(full_bounds), dtype=bool)
            self.deleted_masks = np.zeros(len(full_bounds), dtype=bool)
            self.manual_ellipses.clear()
            self.recovery_applied = False
            self.lbl_max_shift.setText(f"Max: ±{self._max_cell_shift_px()} px")
            self._redraw_grid_canvas(preserve_limits=False)
        except Exception:
            pass

    def _redraw_grid_canvas(self, preserve_limits: bool = True) -> None:
        if self.image is None or self.array_box is None or self.grid_bounds is None:
            return

        img_h, img_w = self.image.shape
        ax0, ay0, ax1, ay1 = self.array_box
        scale, unit = self._axis_scale_and_unit()

        fig = self.grid_mpl.figure
        xlim, ylim = None, None
        if preserve_limits and fig.axes:
            xlim = fig.axes[0].get_xlim()
            ylim = fig.axes[0].get_ylim()

        fig.clear()
        ax = fig.add_subplot(111)

        extent = (
            -ax0 * scale,
            (img_w - ax0) * scale,
            (ay1 - img_h) * scale,
            ay1 * scale,
        )
        ax.imshow(self.image, cmap="gray", origin="upper", extent=extent, interpolation="nearest")

        if self.results is not None:
            overlay = np.zeros((img_h, img_w, 4), dtype=np.float32)
            for (x0, y0, x1, y1), res in zip(self.grid_bounds, self.results):
                if not res["detected"]:
                    continue
                mask = res["refinement"]["mask"]
                overlay[y0:y1, x0:x1][mask] = (1.0, 0.15, 0.85, 0.45)
            ax.imshow(overlay, origin="upper", extent=extent, interpolation="nearest")

        unshifted_segs = []
        shifted_segs = []
        deleted_segs = []
        for idx, (x0, y0, x1, y1) in enumerate(self.grid_bounds):
            px0, py_top = self._px_to_plot(x0, y0)
            px1, py_bot = self._px_to_plot(x1, y1)
            box_segs = [
                [(px0, py_top), (px1, py_top)],
                [(px1, py_top), (px1, py_bot)],
                [(px1, py_bot), (px0, py_bot)],
                [(px0, py_bot), (px0, py_top)],
            ]
            if self.deleted_masks is not None and self.deleted_masks[idx]:
                deleted_segs.extend(box_segs)
            elif self.recovered is not None and self.recovered[idx]:
                shifted_segs.extend(box_segs)
            else:
                unshifted_segs.extend(box_segs)

        if unshifted_segs:
            ax.add_collection(LineCollection(unshifted_segs, colors="#00e5ff", linewidths=0.7, alpha=0.85))
        if shifted_segs:
            ax.add_collection(LineCollection(shifted_segs, colors="#ff9f1c", linewidths=1.1, alpha=0.95))
        if deleted_segs:
            ax.add_collection(
                LineCollection(deleted_segs, colors="#ef4444", linewidths=1.1, linestyles="dashed", alpha=0.9)
            )

        if self.selected_cell_idx is not None and 0 <= self.selected_cell_idx < len(self.grid_bounds):
            sx0, sy0, sx1, sy1 = self.grid_bounds[self.selected_cell_idx]
            px0, py_top = self._px_to_plot(sx0, sy0)
            px1, py_bot = self._px_to_plot(sx1, sy1)
            sel_segs = [
                [(px0, py_top), (px1, py_top)],
                [(px1, py_top), (px1, py_bot)],
                [(px1, py_bot), (px0, py_bot)],
                [(px0, py_bot), (px0, py_top)],
            ]
            ax.add_collection(LineCollection(sel_segs, colors="#ffe66d", linewidths=2.2, zorder=6))

        if xlim is not None and ylim is not None:
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
        else:
            sel_w = (ax1 - ax0) * scale
            sel_h = (ay1 - ay0) * scale
            pad_x = sel_w * 0.03
            pad_y = sel_h * 0.03
            ax.set_xlim(-pad_x, sel_w + pad_x)
            ax.set_ylim(-pad_y, sel_h + pad_y)

        ax.set_xlabel(f"X ({unit})")
        ax.set_ylabel(f"Y ({unit})")
        ax.set_title("Grid & Pillar Masks")
        self.grid_mpl.canvas.draw_idle()

    def _run_auto_count(self) -> None:
        if self.image is None or self.array_box is None:
            QMessageBox.warning(self, "No Area", "Load an image and select an area in Step 1 first.")
            return
        ax0, ay0, ax1, ay1 = self.array_box
        roi = self.image[ay0:ay1, ax0:ax1]
        self.busy_changed.emit(True, "Auto-counting VCSELs...")
        try:
            res = auto_count_grid(roi, polarity=self.cmb_polarity.currentText())
            self.spin_rows.blockSignals(True)
            self.spin_cols.blockSignals(True)
            self.spin_rows.setValue(max(1, res["rows"]))
            self.spin_cols.setValue(max(1, res["columns"]))
            self.spin_rows.blockSignals(False)
            self.spin_cols.blockSignals(False)
            self._on_grid_dims_changed()
            self.lbl_grid_status.setText(
                f"Auto-counted: {res['rows']} × {res['columns']}. Verify grid alignment."
            )
        except Exception as exc:
            QMessageBox.warning(self, "Auto-Count Failed", str(exc))
        finally:
            self.busy_changed.emit(False, "")

    def _run_auto_threshold(self) -> None:
        if self.image is None or self.grid_bounds is None:
            return
        self.lbl_grid_status.setText("Searching optimal threshold...")
        self.busy_changed.emit(True, "Finding threshold...")
        self._worker = FunctionWorker(
            find_initial_threshold,
            self.image,
            self.grid_bounds,
            self.cmb_polarity.currentText(),
            self.spin_sigma.value(),
        )
        self._worker.finished_ok.connect(self._on_auto_thresh_done)
        self._worker.failed.connect(self._on_worker_error)
        self._worker.start()

    def _on_auto_thresh_done(self, payload) -> None:
        best_thresh, _ = payload
        self.spin_thresh.setValue(best_thresh)
        self._run_detection_preview()

    def _run_detection_preview(self) -> None:
        if self.image is None or self.grid_bounds is None:
            QMessageBox.warning(self, "No Area", "Load an image and select an area in Step 1 first.")
            return
        self.lbl_grid_status.setText("Detecting pillar masks...")
        self.busy_changed.emit(True, "Detecting masks...")
        self._worker = FunctionWorker(
            detect_grid,
            self.image,
            self.grid_bounds,
            self.cmb_polarity.currentText(),
            self.spin_thresh.value(),
            self.spin_sigma.value(),
        )
        self._worker.finished_ok.connect(self._on_detection_done)
        self._worker.failed.connect(self._on_worker_error)
        self._worker.start()

    def _on_detection_done(self, results: list[dict]) -> None:
        self.busy_changed.emit(False, "")
        self.results = results

        # Preserve deleted cells and manually drawn ellipse masks
        if self.deleted_masks is not None:
            for idx in np.flatnonzero(self.deleted_masks):
                x0, y0, x1, y1 = map(int, self.grid_bounds[idx])
                self.results[idx] = self._make_empty_cell_result((y1 - y0, x1 - x0))
        for idx in list(self.manual_ellipses.keys()):
            if idx < len(self.results):
                self.results[idx] = self._rasterize_manual_ellipse(idx)

        self._redraw_grid_canvas(preserve_limits=True)
        if self.selected_cell_idx is not None:
            self._draw_selected_cell_zoom()
        if self.selected_cell_idx is None and len(self.results) > 0:
            self.selected_cell_idx = 0
            self._update_selected_cell_label()
            self._sync_manual_ellipse_controls()
            self._redraw_grid_canvas(preserve_limits=True)
            self._draw_selected_cell_zoom()
        found = sum(r["detected"] for r in self.results)
        self.lbl_grid_status.setText(f"Detected pillars: {found} / {len(self.results)}")

    def _run_auto_cell_adjust(self) -> None:
        if self.image is None or self.grid_bounds is None or self.results is None:
            QMessageBox.warning(self, "Not Ready", "Run 'Detect Masks' first.")
            return
        self.lbl_grid_status.setText("Auto-adjusting boundary-crossing cells...")
        self.busy_changed.emit(True, "Adjusting cells...")
        self._worker = FunctionWorker(
            recover_problem_cells,
            self.image,
            self.grid_bounds,
            self.results,
            self.cmb_polarity.currentText(),
            self.spin_thresh.value(),
            self.spin_sigma.value(),
            max_shift_fraction=0.50,
            edge_margin=2,
        )
        self._worker.finished_ok.connect(self._on_auto_adjust_done)
        self._worker.failed.connect(self._on_worker_error)
        self._worker.start()

    def _on_auto_adjust_done(self, payload) -> None:
        self.busy_changed.emit(False, "")
        adj_bounds, adj_results, rec = payload

        # Protect user-deleted cells and manually created ellipse cells
        protected = set(self.manual_ellipses.keys())
        if self.deleted_masks is not None:
            protected.update(int(i) for i in np.flatnonzero(self.deleted_masks))

        for idx in protected:
            adj_bounds[idx] = self.grid_bounds[idx]
            adj_results[idx] = self.results[idx]
            rec[idx] = False

        count = int(rec.sum())
        if count == 0:
            self.lbl_grid_status.setText("All active pillars are cleanly enclosed inside their cells.")
            return
        self.grid_bounds = adj_bounds
        self.results = adj_results
        self.recovered = self.recovered | rec
        self.recovery_applied = True
        self._redraw_grid_canvas(preserve_limits=True)
        if self.selected_cell_idx is not None:
            self._draw_selected_cell_zoom()
        self.lbl_grid_status.setText(f"Auto-adjusted {count} boundary-crossing cells.")

    def _on_worker_error(self, err: str) -> None:
        self.busy_changed.emit(False, "")
        QMessageBox.warning(self, "Processing Error", err)

    # ------------------------------------------------------------------
    # Manual Cell Selection, Nudging, and Interactive Ellipse Creation
    # ------------------------------------------------------------------
    def _on_grid_click(self, event) -> None:
        if not self.chk_manual_adj.isChecked() or self.grid_bounds is None:
            return
        if event.button != 1 or event.xdata is None or event.ydata is None:
            return
        if getattr(self.grid_mpl.toolbar, "mode", ""):
            return

        x_px, y_px = self._plot_to_px(event.xdata, event.ydata)
        b = self.grid_bounds
        inside = (x_px >= b[:, 0]) & (x_px < b[:, 2]) & (y_px >= b[:, 1]) & (y_px < b[:, 3])
        hits = np.flatnonzero(inside)
        if len(hits) == 0:
            return

        self.selected_cell_idx = int(hits[0])
        self._active_drag_handle = None
        self._update_selected_cell_label()
        self._sync_manual_ellipse_controls()
        self._redraw_grid_canvas(preserve_limits=True)
        self._draw_selected_cell_zoom()

    def _update_selected_cell_label(self) -> None:
        if self.selected_cell_idx is None:
            self.lbl_sel_cell.setText("No cell selected.")
            return
        idx = self.selected_cell_idx
        cols = self.spin_cols.value()
        r, c = divmod(idx, cols)
        dx = int(self.grid_bounds[idx, 0] - self.original_bounds[idx, 0])
        dy = int(self.grid_bounds[idx, 1] - self.original_bounds[idx, 1])
        tag = ""
        if self.deleted_masks is not None and self.deleted_masks[idx]:
            tag = " [Mask Deleted]"
        elif idx in self.manual_ellipses:
            tag = " [Manual Ellipse]"
        self.lbl_sel_cell.setText(f"Cell (Row {r}, Col {c}) | Shift: dx={dx:+d}, dy={-dy:+d} px{tag}")

    def _add_manual_ellipse(self) -> None:
        if not self.chk_manual_adj.isChecked() or self.selected_cell_idx is None:
            QMessageBox.information(self, "Select a Cell", "Enable Manual Cell Select and click a cell first.")
            return
        if self.grid_bounds is None or self.results is None:
            QMessageBox.warning(self, "Run Detection First", "Click 'Detect Masks' before adding a manual ellipse.")
            return

        idx = self.selected_cell_idx
        x0, y0, x1, y1 = map(int, self.grid_bounds[idx])
        cw, ch = x1 - x0, y1 - y0

        # Initial circle of diameter = half the cell size
        radius = max(2.0, 0.25 * min(cw, ch))
        self.manual_ellipses[idx] = {
            "cx": (cw - 1) / 2.0,
            "cy": (ch - 1) / 2.0,
            "rx": radius,
            "ry": radius,
            "angle_deg": 0.0,
        }
        self.deleted_masks[idx] = False
        self.results[idx] = self._rasterize_manual_ellipse(idx)

        self._sync_manual_ellipse_controls()
        self._update_selected_cell_label()
        self._redraw_grid_canvas(preserve_limits=True)
        self._draw_selected_cell_zoom()
        found = sum(r["detected"] for r in self.results)
        self.lbl_grid_status.setText(f"Active pillar masks: {found} / {len(self.results)}")

    def _on_ellipse_angle_changed(self, angle_deg: int) -> None:
        if self.selected_cell_idx is None or self.selected_cell_idx not in self.manual_ellipses:
            return
        idx = self.selected_cell_idx
        self.manual_ellipses[idx]["angle_deg"] = float(angle_deg)
        if self.results is not None:
            self.results[idx] = self._rasterize_manual_ellipse(idx)
            self._redraw_grid_canvas(preserve_limits=True)
        self._draw_selected_cell_zoom()

    def _manual_ellipse_handles_cell_xy(self, spec: dict) -> dict[str, tuple[float, float]]:
        cx, cy = float(spec["cx"]), float(spec["cy"])
        rx, ry = float(spec["rx"]), float(spec["ry"])
        rad = np.radians(float(spec["angle_deg"]))
        cos_a, sin_a = np.cos(rad), np.sin(rad)
        return {
            "center": (cx, cy),
            "right": (cx + rx * cos_a, cy + rx * sin_a),
            "left": (cx - rx * cos_a, cy - rx * sin_a),
            "bottom": (cx - ry * sin_a, cy + ry * cos_a),
            "top": (cx + ry * sin_a, cy - ry * cos_a),
        }

    def _on_zoom_press(self, event) -> None:
        if not self.chk_manual_adj.isChecked() or event.button != 1:
            return
        if self.selected_cell_idx is None or self.selected_cell_idx not in self.manual_ellipses:
            return
        if event.inaxes is None or event.xdata is None or event.ydata is None:
            return

        ax = event.inaxes
        ox, oy = self._zoom_origin_xy
        spec = self.manual_ellipses[self.selected_cell_idx]
        handles = self._manual_ellipse_handles_cell_xy(spec)

        click_disp = np.array([event.x, event.y], dtype=np.float64)
        best_name = None
        best_dist = 16.0  # generous grab radius in screen pixels

        for name, (hx, hy) in handles.items():
            h_disp = ax.transData.transform((hx + ox, hy + oy))
            dist = float(np.hypot(h_disp[0] - click_disp[0], h_disp[1] - click_disp[1]))
            if dist < best_dist:
                best_dist = dist
                best_name = name

        self._active_drag_handle = best_name

    def _on_zoom_motion(self, event) -> None:
        if self._active_drag_handle is None:
            return
        if self.selected_cell_idx is None or self.selected_cell_idx not in self.manual_ellipses:
            return
        if event.xdata is None or event.ydata is None:
            return

        idx = self.selected_cell_idx
        x0, y0, x1, y1 = map(int, self.grid_bounds[idx])
        cw, ch = x1 - x0, y1 - y0
        ox, oy = self._zoom_origin_xy

        mx = float(event.xdata - ox)
        my = float(event.ydata - oy)

        spec = self.manual_ellipses[idx]
        cx, cy = float(spec["cx"]), float(spec["cy"])
        rx, ry = float(spec["rx"]), float(spec["ry"])
        rad = np.radians(float(spec["angle_deg"]))
        u_vec = np.array([np.cos(rad), np.sin(rad)], dtype=np.float64)
        v_vec = np.array([-np.sin(rad), np.cos(rad)], dtype=np.float64)
        center = np.array([cx, cy], dtype=np.float64)
        mouse = np.array([mx, my], dtype=np.float64)

        handle = self._active_drag_handle
        if handle == "center":
            spec["cx"] = float(np.clip(mx, 0.0, cw - 1.0))
            spec["cy"] = float(np.clip(my, 0.0, ch - 1.0))
        elif handle == "right":
            anchor = center - rx * u_vec
            diam = float(np.clip(np.dot(mouse - anchor, u_vec), 2.0, max(cw, ch) * 1.4))
            new_rx = diam / 2.0
            new_c = anchor + new_rx * u_vec
            spec["rx"] = new_rx
            spec["cx"] = float(np.clip(new_c[0], 0.0, cw - 1.0))
            spec["cy"] = float(np.clip(new_c[1], 0.0, ch - 1.0))
        elif handle == "left":
            anchor = center + rx * u_vec
            diam = float(np.clip(np.dot(anchor - mouse, u_vec), 2.0, max(cw, ch) * 1.4))
            new_rx = diam / 2.0
            new_c = anchor - new_rx * u_vec
            spec["rx"] = new_rx
            spec["cx"] = float(np.clip(new_c[0], 0.0, cw - 1.0))
            spec["cy"] = float(np.clip(new_c[1], 0.0, ch - 1.0))
        elif handle == "bottom":
            anchor = center - ry * v_vec
            diam = float(np.clip(np.dot(mouse - anchor, v_vec), 2.0, max(cw, ch) * 1.4))
            new_ry = diam / 2.0
            new_c = anchor + new_ry * v_vec
            spec["ry"] = new_ry
            spec["cx"] = float(np.clip(new_c[0], 0.0, cw - 1.0))
            spec["cy"] = float(np.clip(new_c[1], 0.0, ch - 1.0))
        elif handle == "top":
            anchor = center + ry * v_vec
            diam = float(np.clip(np.dot(anchor - mouse, v_vec), 2.0, max(cw, ch) * 1.4))
            new_ry = diam / 2.0
            new_c = anchor - new_ry * v_vec
            spec["ry"] = new_ry
            spec["cx"] = float(np.clip(new_c[0], 0.0, cw - 1.0))
            spec["cy"] = float(np.clip(new_c[1], 0.0, ch - 1.0))

        if self.results is not None:
            self.results[idx] = self._rasterize_manual_ellipse(idx)
        self._draw_selected_cell_zoom()

    def _on_zoom_release(self, _event) -> None:
        if self._active_drag_handle is None:
            return
        self._active_drag_handle = None
        if self.selected_cell_idx is not None and self.results is not None:
            self._redraw_grid_canvas(preserve_limits=True)
            found = sum(r["detected"] for r in self.results)
            self.lbl_grid_status.setText(f"Active pillar masks: {found} / {len(self.results)}")

    def _delete_selected_mask(self) -> None:
        if not self.chk_manual_adj.isChecked() or self.selected_cell_idx is None:
            return
        if self.grid_bounds is None or self.results is None:
            return
        idx = self.selected_cell_idx
        x0, y0, x1, y1 = map(int, self.grid_bounds[idx])
        self.manual_ellipses.pop(idx, None)
        self.deleted_masks[idx] = True
        self.results[idx] = self._make_empty_cell_result((y1 - y0, x1 - x0))
        self._sync_manual_ellipse_controls()
        self._update_selected_cell_label()
        self._redraw_grid_canvas(preserve_limits=True)
        self._draw_selected_cell_zoom()
        found = sum(r["detected"] for r in self.results)
        self.lbl_grid_status.setText(f"Active pillar masks: {found} / {len(self.results)}")

    def _restore_selected_mask(self) -> None:
        if not self.chk_manual_adj.isChecked() or self.selected_cell_idx is None:
            return
        if self.grid_bounds is None or self.results is None:
            return
        idx = self.selected_cell_idx
        self.manual_ellipses.pop(idx, None)
        self.deleted_masks[idx] = False
        self._sync_manual_ellipse_controls()
        self._redetect_single_cell(idx)
        self._update_selected_cell_label()
        found = sum(r["detected"] for r in self.results)
        self.lbl_grid_status.setText(f"Active pillar masks: {found} / {len(self.results)}")

    def _nudge_selected_cell(self, dx: int, dy: int) -> None:
        if not self.chk_manual_adj.isChecked():
            return
        if self.image is None or self.grid_bounds is None or self.selected_cell_idx is None:
            return
        idx = self.selected_cell_idx
        img_h, img_w = self.image.shape
        x0, y0, x1, y1 = map(int, self.grid_bounds[idx])
        ox0, oy0, _ox1, _oy1 = map(int, self.original_bounds[idx])

        max_shift = self._max_cell_shift_px()
        new_dx = int(np.clip((x0 + dx) - ox0, -max_shift, max_shift))
        new_dy = int(np.clip((y0 + dy) - oy0, -max_shift, max_shift))

        cell_w, cell_h = x1 - x0, y1 - y0
        nx0 = ox0 + new_dx
        ny0 = oy0 + new_dy
        nx1 = nx0 + cell_w
        ny1 = ny0 + cell_h

        if nx0 < 0 or ny0 < 0 or nx1 > img_w or ny1 > img_h:
            return

        self.grid_bounds[idx] = [nx0, ny0, nx1, ny1]
        self.recovered[idx] = (new_dx != 0) or (new_dy != 0)
        self.recovery_applied = bool(np.any(self.recovered))
        self._update_selected_cell_label()
        self._redetect_single_cell(idx)

    def _reset_selected_cell(self) -> None:
        if not self.chk_manual_adj.isChecked():
            return
        if self.original_bounds is None or self.grid_bounds is None or self.selected_cell_idx is None:
            return
        idx = self.selected_cell_idx
        self.grid_bounds[idx] = self.original_bounds[idx].copy()
        self.recovered[idx] = False
        self.recovery_applied = bool(np.any(self.recovered))
        self._update_selected_cell_label()
        self._redetect_single_cell(idx)

    def _redetect_single_cell(self, idx: int) -> None:
        if self.results is not None:
            x0, y0, x1, y1 = map(int, self.grid_bounds[idx])
            if self.deleted_masks is not None and self.deleted_masks[idx]:
                self.results[idx] = self._make_empty_cell_result((y1 - y0, x1 - x0))
            elif idx in self.manual_ellipses:
                self.results[idx] = self._rasterize_manual_ellipse(idx)
            else:
                cell = self.image[y0:y1, x0:x1]
                pol = self.cmb_polarity.currentText()
                res = detect_structure_in_cell(
                    cell=cell,
                    polarity=pol,
                    threshold=self.spin_thresh.value(),
                    sigma=self.spin_sigma.value(),
                )
                if res["detected"]:
                    ly, lx = res["center_yx"]
                    res["center_roi_yx"] = (float(y0 + ly), float(x0 + lx))
                    res["refinement"] = refine_boundary(cell=cell, seed_mask=res["mask"], polarity=pol)
                else:
                    res["center_roi_yx"] = (np.nan, np.nan)
                    res["refinement"] = {
                        "mask": res["mask"].copy(),
                        "success": False,
                        "reason": "no_seed",
                        "valid_fraction": 0.0,
                        "center_yx": (np.nan, np.nan),
                        "median_prominence": np.nan,
                    }
                self.results[idx] = res

        self._redraw_grid_canvas(preserve_limits=True)
        self._draw_selected_cell_zoom()

    def _draw_selected_cell_zoom(self) -> None:
        """Render selected cell opaquely + interactive manual ellipse handles when active."""
        if self.image is None or self.grid_bounds is None or self.selected_cell_idx is None:
            self._draw_cell_zoom_placeholder()
            return

        idx = self.selected_cell_idx
        img_h, img_w = self.image.shape
        x0, y0, x1, y1 = map(int, self.grid_bounds[idx])
        cw, ch = x1 - x0, y1 - y0
        pad = max(6, int(round(0.25 * max(cw, ch))))

        px0 = max(0, x0 - pad)
        py0 = max(0, y0 - pad)
        px1 = min(img_w, x1 + pad)
        py1 = min(img_h, y1 + pad)

        ox, oy = x0 - px0, y0 - py0
        self._zoom_origin_xy = (ox, oy)
        context = self.image[py0:py1, px0:px1]

        active = self.chk_manual_adj.isChecked()
        img_alpha = 1.0

        fig = self.cell_zoom_mpl.figure
        fig.clear()
        fig.patch.set_facecolor("#0f172a")
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_facecolor("#0f172a")
        ax.imshow(context, cmap="gray", origin="upper", interpolation="nearest", alpha=img_alpha)

        if self.results is not None and self.results[idx]["detected"]:
            mask = self.results[idx]["refinement"]["mask"]
            ov = np.zeros((*context.shape, 4), dtype=np.float32)
            ov[oy : oy + ch, ox : ox + cw][mask] = (
                1.0, 0.15, 0.85, 0.45
            )
            ax.imshow(ov, origin="upper", interpolation="nearest")

        is_deleted = self.deleted_masks is not None and self.deleted_masks[idx]
        border_color = "#ef4444" if is_deleted else "#ffe66d"
        ax.add_patch(
            Rectangle(
                (ox - 0.5, oy - 0.5),
                cw,
                ch,
                fill=False,
                edgecolor=border_color,
                linewidth=1.8,
                alpha=1.0,
            )
        )

        # Draw interactive manual ellipse contour, center dot, and 4 directional arrows
        if active and idx in self.manual_ellipses:
            spec = self.manual_ellipses[idx]
            cx, cy = spec["cx"] + ox, spec["cy"] + oy
            ax.add_patch(
                Ellipse(
                    (cx, cy),
                    width=2.0 * spec["rx"],
                    height=2.0 * spec["ry"],
                    angle=spec["angle_deg"],
                    fill=False,
                    edgecolor="#7dff91",
                    linewidth=1.8,
                    zorder=5,
                )
            )
            handles = self._manual_ellipse_handles_cell_xy(spec)
            for name in ("right", "left", "top", "bottom"):
                hx, hy = handles[name][0] + ox, handles[name][1] + oy
                ax.annotate(
                    "",
                    xy=(hx, hy),
                    xytext=(cx, cy),
                    arrowprops=dict(
                        arrowstyle="-|>",
                        color="#38bdf8",
                        lw=1.3,
                        mutation_scale=11,
                    ),
                    zorder=6,
                )
            ax.scatter(
                [cx],
                [cy],
                s=36,
                c="#ffe66d",
                edgecolors="#0f172a",
                linewidths=1.0,
                zorder=7,
            )

        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        self.cell_zoom_mpl.canvas.draw_idle()

    # ------------------------------------------------------------------
    # STEP 4: Ellipse Fitting and Results Exports
    # ------------------------------------------------------------------
    def _build_step4_export(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        exp_box = QGroupBox("Ellipse Fitting and Results Exports")
        form = QFormLayout(exp_box)

        self.cmb_fit_method = QComboBox()
        self.cmb_fit_method.addItems(["fast", "best"])
        default_mode = "best" if self.settings.default_fit_method in {"best", "thorough"} else "fast"
        self.cmb_fit_method.setCurrentText(default_mode)

        self.btn_export = QPushButton("Run Fitting and Export Results")
        self.btn_export.setProperty("success", True)
        self.btn_export.clicked.connect(self._run_full_export)

        self.lbl_export_progress = QLabel("Ready to run ellipse fitting and export results.")
        self.lbl_export_progress.setStyleSheet("font-weight: 600; color: #38bdf8;")

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFormat("%p%")
        self.progress.setVisible(False)

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)

        form.addRow("Optimizer Mode:", self.cmb_fit_method)
        form.addRow(self.btn_export)
        form.addRow(self.lbl_export_progress)
        form.addRow(self.progress)

        layout.addWidget(exp_box)
        layout.addWidget(self.log_box, 1)
        return page

    def _run_full_export(self) -> None:
        if self.image is None or self.array_box is None or self.results is None or self.calibration is None:
            QMessageBox.warning(
                self,
                "Incomplete Steps",
                "Ensure Image Area, Scale Calibration, and Pillar Detection are complete.",
            )
            return

        out_str = QFileDialog.getExistingDirectory(self, "Select Export Folder")
        if not out_str:
            return
        out_dir = Path(out_str)

        self.btn_export.setEnabled(False)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.lbl_export_progress.setText("Preparing data & saving masks...")
        self.log_box.append(f"Starting ellipse fitting & export to: {out_dir}")
        self.busy_changed.emit(True, "Fitting & exporting...")

        self._worker = FunctionWorker(
            self._export_pipeline,
            out_dir,
            pass_progress=True,
        )
        self._worker.progress.connect(self._on_export_progress)
        self._worker.finished_ok.connect(self._on_export_done)
        self._worker.failed.connect(self._on_export_failed)
        self._worker.start()

    def _on_export_progress(self, current: int, total: int, message: str) -> None:
        pct = int(round((current / max(total, 1)) * 100))
        self.progress.setValue(max(0, min(100, pct)))
        self.lbl_export_progress.setText(f"{message} ({pct}%)")

    def _export_pipeline(self, out_dir: Path, progress_callback=None) -> str:
        def report(curr: int, tot: int, msg: str) -> None:
            if progress_callback is not None:
                progress_callback(curr, tot, msg)

        report(2, 100, "Copying original image & packing cell matrices...")
        out_dir.mkdir(parents=True, exist_ok=True)

        if self.image_path and self.image_path.exists():
            dest_img = out_dir / self.image_path.name
            if dest_img.resolve() != self.image_path.resolve():
                shutil.copy2(self.image_path, dest_img)

        ax0, ay0, _ax1, _ay1 = self.array_box
        bounds_image = self.grid_bounds
        orig_bounds_image = self.original_bounds
        results = self.results

        bounds_roi_xyxy = bounds_image - np.asarray([ax0, ay0, ax0, ay0], dtype=np.int64)
        orig_bounds_roi_xyxy = orig_bounds_image - np.asarray([ax0, ay0, ax0, ay0], dtype=np.int64)

        cell_shifts_yx = np.column_stack(
            (bounds_image[:, 1] - orig_bounds_image[:, 1], bounds_image[:, 0] - orig_bounds_image[:, 0])
        ).astype(np.int64)

        patches, valid, structure_masks = pack_grid_cells(self.image, bounds_image, results)
        refined_results = [{**r, "mask": r["refinement"]["mask"]} for r in results]
        _, _, refined_masks = pack_grid_cells(self.image, bounds_image, refined_results)

        rows, cols = self.spin_rows.value(), self.spin_cols.value()
        row_indices = np.repeat(np.arange(rows, dtype=np.int64), cols)
        column_indices = np.tile(np.arange(cols, dtype=np.int64), rows)

        centers_image_yx = np.asarray([r["center_roi_yx"] for r in results], dtype=np.float64)
        centers_roi_yx = centers_image_yx - np.asarray([ay0, ax0], dtype=np.float64)

        ref_success = np.asarray([r["refinement"]["success"] for r in results], dtype=bool)
        ref_valid_frac = np.asarray([r["refinement"]["valid_fraction"] for r in results], dtype=np.float64)
        ref_prom = np.asarray([r["refinement"]["median_prominence"] for r in results], dtype=np.float64)
        ref_centers = np.asarray([r["refinement"]["center_yx"] for r in results], dtype=np.float64)
        ref_reasons = np.asarray([r["refinement"]["reason"] for r in results], dtype=str)

        detected = np.asarray([r["detected"] for r in results], dtype=bool)
        touches_border = np.asarray([r["touches_border"] for r in results], dtype=bool)
        scores = np.asarray([r["score"] for r in results], dtype=np.float64)
        area_fractions = np.asarray([r["area_fraction"] for r in results], dtype=np.float64)

        np.savez_compressed(
            out_dir / "pillars.npz",
            patches=patches,
            valid=valid,
            structure_masks=structure_masks,
            refined_masks=refined_masks,
            refinement_success=ref_success,
            refinement_valid_fraction=ref_valid_frac,
            refinement_median_prominence=ref_prom,
            refinement_centers_cell_yx=ref_centers,
            refinement_reasons=ref_reasons,
            bounds_roi_xyxy=bounds_roi_xyxy,
            original_bounds_roi_xyxy=orig_bounds_roi_xyxy,
            bounds_image_xyxy=bounds_image,
            recovered=self.recovered,
            cell_shifts_yx=cell_shifts_yx,
            centers_roi_yx=centers_roi_yx,
            centers_image_yx=centers_image_yx,
            detected=detected,
            touches_border=touches_border,
            scores=scores,
            area_fractions=area_fractions,
            row_indices=row_indices,
            column_indices=column_indices,
        )

        metadata = {
            "visionarray_version": __version__,
            "input_file": str(self.image_path.resolve()) if self.image_path else "",
            "image": self.image_info,
            "array_roi_xyxy": list(self.array_box),
            "scale_roi_xyxy": list(self.scale_box) if self.scale_box else [],
            "calibration": self.calibration,
            "grid": {"rows": rows, "columns": cols, "number_of_cells": int(len(bounds_image))},
            "detection": {
                "polarity": self.cmb_polarity.currentText(),
                "threshold": float(self.spin_thresh.value()),
                "sigma_pixels": float(self.spin_sigma.value()),
                "number_detected": int(detected.sum()),
            },
            "recovery": {"applied": self.recovery_applied, "number_recovered": int(self.recovered.sum())},
        }
        (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        def fit_cb(done: int, total: int, msg: str) -> None:
            mapped = 5 + int(round((done / max(total, 1)) * 85))
            report(mapped, 100, msg)

        opt_method = "thorough" if self.cmb_fit_method.currentText() == "best" else "fast"
        fit_saved_analysis(
            output_dir=out_dir,
            method=opt_method,
            include_fallbacks=True,
            min_axis_ratio=0.15,
            max_iterations=100,
            random_seed=0,
            progress_callback=fit_cb,
        )

        report(92, 100, "Generating radius analysis plots & CSV summaries...")
        rad_dir = out_dir / "radius_analysis"
        rad_dir.mkdir(exist_ok=True)
        rad_data = load_radius_data(out_dir / "ellipse_fits.npz", include_fallbacks=True)
        if rad_data.included_cells > 0:
            fig_bar = create_grouped_bar_figure(rad_data, show_legend=None)
            fig_bar.savefig(rad_dir / "radii_grouped_2x2.png", dpi=200, facecolor="white")
            fig_cmp = create_comparison_figure(rad_data, show_legend=True)
            fig_cmp.savefig(rad_dir / "radii_comparison.png", dpi=200, facecolor="white")
            save_summary_csv(rad_data, rad_dir / "radius_summary_by_row.csv", direction="row")
            save_summary_csv(rad_data, rad_dir / "radius_summary_by_column.csv", direction="column")

        report(100, 100, "Export complete.")
        return str(out_dir)

    def _on_export_done(self, folder: str) -> None:
        self.btn_export.setEnabled(True)
        self.progress.setValue(100)
        self.lbl_export_progress.setText("✔ Fitting and export complete (100%).")
        self.busy_changed.emit(False, "")
        self.log_box.append(f"✔ Export complete: {folder}")
        self.export_completed.emit(folder)
        QMessageBox.information(self, "Export Complete", f"All results saved to:\n{folder}")

    def _on_export_failed(self, err: str) -> None:
        self.btn_export.setEnabled(True)
        self.progress.setVisible(False)
        self.lbl_export_progress.setText("✘ Export failed.")
        self.busy_changed.emit(False, "")
        self.log_box.append(f"✘ Error: {err}")
        QMessageBox.critical(self, "Export Failed", err)