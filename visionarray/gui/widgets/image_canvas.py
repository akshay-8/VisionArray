# Author: Akshay Sunil Bhadage
# Date: 22-Kartik-2083

from __future__ import annotations

import math
import numpy as np
from PySide6.QtCore import Qt, QRectF, QPointF, Signal
from PySide6.QtGui import QImage, QPixmap, QPen, QColor, QBrush, QPainter
from PySide6.QtWidgets import (
    QGraphicsView,
    QGraphicsScene,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsLineItem,
)

from visionarray.core.image_io import normalize_for_display


class ImageCanvas(QGraphicsView):
    """Interactive image viewer with editable/resizable box, line measure, and opposite-corner loupe."""

    rect_selected = Signal(int, int, int, int)  # x0, y0, x1, y1
    line_measured = Signal(float)               # length in pixels

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHint(QPainter.Antialiasing)
        self.setMouseTracking(True)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)

        self._pixmap_item: QGraphicsPixmapItem | None = None
        self._qpixmap: QPixmap | None = None
        self._img_shape: tuple[int, int] = (0, 0)

        self.mode: str = "rect"  # "rect", "line", or "view"
        self.loupe_enabled: bool = True
        self.loupe_zoom: float = 4.0
        self.loupe_size: int = 180

        self._action: str | None = None  # "new", "move", "tl", "tr", "bl", "br", "l", "r", "t", "b"
        self._start_pt: QPointF | None = None
        self._orig_rect: QRectF | None = None
        self._rect_item: QGraphicsRectItem | None = None

        self._line_points: list[QPointF] = []
        self._line_item: QGraphicsLineItem | None = None
        self._cursor_scene_pt: QPointF | None = None
        self._cursor_view_pt: QPointF | None = None
        self._user_zoomed: bool = False

    def set_image(self, image: np.ndarray) -> None:
        self._scene.clear()
        self._rect_item = None
        self._line_item = None
        self._line_points.clear()

        disp = np.ascontiguousarray(normalize_for_display(image))
        h, w = disp.shape
        self._img_shape = (h, w)
        qimg = QImage(disp.data, w, h, w, QImage.Format_Grayscale8).copy()
        self._qpixmap = QPixmap.fromImage(qimg)
        self._pixmap_item = self._scene.addPixmap(self._qpixmap)
        self._user_zoomed = False
        self._scene.setSceneRect(0, 0, w, h)
        self.fit_image()

    def set_selection_rect(self, x0: int, y0: int, x1: int, y1: int) -> None:
        rect = QRectF(x0, y0, x1 - x0, y1 - y0)
        if self._rect_item is None:
            self._rect_item = self._scene.addRect(
                rect,
                QPen(QColor("#00e5ff"), 2),
                QBrush(QColor(0, 229, 255, 40)),
            )
        else:
            self._rect_item.setRect(rect)

    def clear_selection(self) -> None:
        if self._rect_item:
            self._scene.removeItem(self._rect_item)
            self._rect_item = None
        if self._line_item:
            self._scene.removeItem(self._line_item)
            self._line_item = None
        self._line_points.clear()

    def _hit_test(self, pt: QPointF) -> str | None:
        if self._rect_item is None:
            return None
        r = self._rect_item.rect().normalized()
        # Handle tolerance in scene coordinates (~10 view pixels)
        tol = 10.0 / max(self.transform().m11(), 1e-4)

        near_l = abs(pt.x() - r.left()) <= tol
        near_r = abs(pt.x() - r.right()) <= tol
        near_t = abs(pt.y() - r.top()) <= tol
        near_b = abs(pt.y() - r.bottom()) <= tol
        in_x = r.left() - tol <= pt.x() <= r.right() + tol
        in_y = r.top() - tol <= pt.y() <= r.bottom() + tol

        if near_l and near_t:
            return "tl"
        if near_r and near_t:
            return "tr"
        if near_l and near_b:
            return "bl"
        if near_r and near_b:
            return "br"
        if near_l and in_y:
            return "l"
        if near_r and in_y:
            return "r"
        if near_t and in_x:
            return "t"
        if near_b and in_x:
            return "b"
        if r.contains(pt):
            return "move"
        return None

    def _update_cursor(self, hit: str | None) -> None:
        cursor_map = {
            "tl": Qt.SizeFDiagCursor,
            "br": Qt.SizeFDiagCursor,
            "tr": Qt.SizeBDiagCursor,
            "bl": Qt.SizeBDiagCursor,
            "l": Qt.SizeHorCursor,
            "r": Qt.SizeHorCursor,
            "t": Qt.SizeVerCursor,
            "b": Qt.SizeVerCursor,
            "move": Qt.SizeAllCursor,
        }
        self.setCursor(cursor_map.get(hit, Qt.CrossCursor))

    def fit_image(self) -> None:
        if self._qpixmap is not None and not self._scene.sceneRect().isEmpty():
            self.resetTransform()
            self.fitInView(self._scene.sceneRect(), Qt.KeepAspectRatio)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._user_zoomed:
            self.fit_image()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if not self._user_zoomed:
            self.fit_image()

    def wheelEvent(self, event) -> None:
        self._user_zoomed = True
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self.scale(factor, factor)

    def mousePressEvent(self, event) -> None:
        if self._qpixmap is None or event.button() != Qt.LeftButton:
            super().mousePressEvent(event)
            return

        pt = self.mapToScene(event.position().toPoint())
        h, w = self._img_shape
        pt = QPointF(max(0.0, min(w, pt.x())), max(0.0, min(h, pt.y())))

        if self.mode == "rect":
            hit = self._hit_test(pt)
            self._start_pt = pt
            if hit is not None and self._rect_item is not None:
                self._action = hit
                self._orig_rect = QRectF(self._rect_item.rect().normalized())
            else:
                self._action = "new"
                self.set_selection_rect(int(pt.x()), int(pt.y()), int(pt.x()), int(pt.y()))

        elif self.mode == "line":
            self._line_points.append(pt)
            if len(self._line_points) == 2:
                p1, p2 = self._line_points
                if self._line_item:
                    self._scene.removeItem(self._line_item)
                self._line_item = self._scene.addLine(
                    p1.x(), p1.y(), p2.x(), p2.y(), QPen(QColor("#ff4fd8"), 2)
                )
                length = math.hypot(p2.x() - p1.x(), p2.y() - p1.y())
                self._line_points.clear()
                if length > 0:
                    self.line_measured.emit(length)

    def mouseMoveEvent(self, event) -> None:
        self._cursor_view_pt = event.position()
        self._cursor_scene_pt = self.mapToScene(event.position().toPoint())
        h, w = self._img_shape
        pt = QPointF(
            max(0.0, min(w, self._cursor_scene_pt.x())),
            max(0.0, min(h, self._cursor_scene_pt.y())),
        )

        if self.mode == "rect":
            if self._action is None:
                self._update_cursor(self._hit_test(pt))
            elif self._rect_item is not None and self._start_pt is not None:
                if self._action == "new":
                    self._rect_item.setRect(QRectF(self._start_pt, pt).normalized())
                elif self._orig_rect is not None:
                    r = QRectF(self._orig_rect)
                    dx = pt.x() - self._start_pt.x()
                    dy = pt.y() - self._start_pt.y()
                    if self._action == "move":
                        dx = max(-r.left(), min(w - r.right(), dx))
                        dy = max(-r.top(), min(h - r.bottom(), dy))
                        r.translate(dx, dy)
                    else:
                        if "l" in self._action:
                            r.setLeft(min(pt.x(), r.right() - 4))
                        if "r" in self._action:
                            r.setRight(max(pt.x(), r.left() + 4))
                        if "t" in self._action:
                            r.setTop(min(pt.y(), r.bottom() - 4))
                        if "b" in self._action:
                            r.setBottom(max(pt.y(), r.top() + 4))
                    self._rect_item.setRect(r.normalized())

        self.viewport().update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._action is not None and self.mode == "rect" and self._rect_item:
            self._action = None
            r = self._rect_item.rect().normalized()
            h, w = self._img_shape
            x0 = max(0, int(math.floor(r.left())))
            y0 = max(0, int(math.floor(r.top())))
            x1 = min(w, int(math.ceil(r.right())))
            y1 = min(h, int(math.ceil(r.bottom())))
            if x1 > x0 + 1 and y1 > y0 + 1:
                self.rect_selected.emit(x0, y0, x1, y1)
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:
        self._cursor_view_pt = None
        self._cursor_scene_pt = None
        self.viewport().update()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if not (self.loupe_enabled and self._qpixmap and self._cursor_scene_pt and self._cursor_view_pt):
            return

        h, w = self._img_shape
        cx, cy = self._cursor_scene_pt.x(), self._cursor_scene_pt.y()
        if not (0 <= cx < w and 0 <= cy < h):
            return

        painter = QPainter(self.viewport())
        painter.setRenderHint(QPainter.SmoothPixmapTransform, False)

        size = self.loupe_size
        margin = 14
        vw, vh = self.viewport().width(), self.viewport().height()
        lx = vw - size - margin if self._cursor_view_pt.x() < vw / 2 else margin
        ly = vh - size - margin if self._cursor_view_pt.y() < vh / 2 else margin

        half_src = (size / self.loupe_zoom) / 2.0
        src_rect = QRectF(cx - half_src, cy - half_src, 2 * half_src, 2 * half_src)
        dst_rect = QRectF(lx, ly, size, size)

        painter.fillRect(dst_rect, QColor("#020617"))
        painter.drawPixmap(dst_rect, self._qpixmap, src_rect)

        painter.setPen(QPen(QColor("#00e5ff"), 2))
        painter.drawRect(dst_rect)
        painter.setPen(QPen(QColor("#ff4fd8"), 1))
        painter.drawLine(lx, ly + size / 2, lx + size, ly + size / 2)
        painter.drawLine(lx + size / 2, ly, lx + size / 2, ly + size)
        painter.end()