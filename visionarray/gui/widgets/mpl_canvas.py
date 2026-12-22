# Author: Akshay Sunil Bhadage
# Date: 22-Kartik-2083

from __future__ import annotations

from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from PySide6.QtCore import QSize
from PySide6.QtWidgets import QWidget, QVBoxLayout, QSizePolicy


class MplCanvasWidget(QWidget):
    """Reusable Matplotlib FigureCanvas with optional compact mode."""

    def __init__(
        self,
        figure: Figure | None = None,
        *,
        compact: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self._compact = compact
        if figure is not None:
            self.figure = figure
        elif compact:
            self.figure = Figure(figsize=(2.4, 2.4), tight_layout=False)
        else:
            self.figure = Figure(figsize=(8, 6), tight_layout=True)

        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        if not compact:
            layout.addWidget(self.toolbar)
        else:
            self.toolbar.setVisible(False)
        layout.addWidget(self.canvas, 1)

    def sizeHint(self) -> QSize:
        if self._compact:
            return QSize(185, 185)
        return super().sizeHint()

    def set_figure(self, figure: Figure) -> None:
        layout = self.layout()
        if not self._compact:
            layout.removeWidget(self.toolbar)
            self.toolbar.deleteLater()
        layout.removeWidget(self.canvas)
        self.canvas.deleteLater()

        self.figure = figure
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        if not self._compact:
            self.toolbar = NavigationToolbar2QT(self.canvas, self)
            layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, 1)
        self.canvas.draw_idle()