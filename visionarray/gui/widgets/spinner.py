# Author: Akshay Sunil Bhadage
# Date: 22-Kartik-2083

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, QRectF
from PySide6.QtGui import QPainter, QPen, QColor
from PySide6.QtWidgets import QWidget, QHBoxLayout, QLabel


class _SpinnerIcon(QWidget):
    def __init__(self, size: int = 18, parent=None):
        super().__init__(parent)
        self._angle = 0
        self.setFixedSize(size, size)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._rotate)

    def start(self) -> None:
        if not self._timer.isActive():
            self._timer.start(30)

    def stop(self) -> None:
        self._timer.stop()

    def _rotate(self) -> None:
        self._angle = (self._angle + 12) % 360
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        margin = 2.5
        rect = QRectF(margin, margin, self.width() - 2 * margin, self.height() - 2 * margin)

        # Subtle background track ring
        track_pen = QPen(QColor(148, 163, 184, 70), 2.4)
        painter.setPen(track_pen)
        painter.drawEllipse(rect)

        # Rotating active arc
        arc_pen = QPen(QColor("#0ea5e9"), 2.6, Qt.SolidLine, Qt.RoundCap)
        painter.setPen(arc_pen)
        painter.drawArc(rect, -self._angle * 16, -240 * 16)
        painter.end()


class ProcessingIndicator(QWidget):
    """Top-right ribbon indicator shown while background tasks run."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 0, 10, 0)
        layout.setSpacing(6)

        self._icon = _SpinnerIcon(18, self)
        self._label = QLabel("Processing...")
        self._label.setStyleSheet("color: #38bdf8; font-weight: 600; font-size: 12px;")

        layout.addWidget(self._icon)
        layout.addWidget(self._label)
        self.setVisible(False)

    def set_busy(self, busy: bool, message: str = "Processing...") -> None:
        if busy:
            self._label.setText(message)
            self.setVisible(True)
            self._icon.start()
        else:
            self._icon.stop()
            self.setVisible(False)