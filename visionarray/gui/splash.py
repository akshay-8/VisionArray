# Author: Akshay Sunil Bhadage
# Date: 22-Kartik-2083

from __future__ import annotations

from pathlib import Path
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QWidget,
    QHBoxLayout,
    QVBoxLayout,
    QLabel,
    QProgressBar,
    QFrame,
)

from visionarray import __version__, __author__


class SplashWindow(QWidget):
    finished = Signal()

    def __init__(self, logo_path: Path, duration_sec: float = 5.0):
        super().__init__()
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setFixedSize(680, 400)

        self._duration_ms = max(1500, int(duration_sec * 1000))
        self._elapsed_ms = 0
        self._step_ms = 40

        self._messages = [
            "Initializing VisionArray core...",
            "Loading image & signal processing modules...",
            "Preparing radial boundary refinement engine...",
            "Loading inscribed ellipse optimizer...",
            "Building interactive workspace...",
            "Ready.",
        ]

        self._build_ui(logo_path)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)

    def _build_ui(self, logo_path: Path) -> None:
        container = QFrame(self)
        container.setGeometry(0, 0, 680, 400)
        container.setStyleSheet(
            """
            QFrame {
                background-color: #0f172a;
                border: 1px solid #334155;
                border-radius: 14px;
            }
            """
        )

        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Left: 9:16 Logo panel (225 x 400)
        logo_label = QLabel()
        logo_label.setFixedSize(225, 400)
        logo_label.setAlignment(Qt.AlignCenter)
        logo_label.setStyleSheet(
            "background-color: #020617; border-top-left-radius: 14px; "
            "border-bottom-left-radius: 14px; border: none;"
        )

        if logo_path.exists():
            pixmap = QPixmap(str(logo_path)).scaled(
                225, 400, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation
            )
            logo_label.setPixmap(pixmap)
        else:
            logo_label.setText("VisionArray\n(9:16 Logo)")
            logo_label.setStyleSheet(
                "background-color: #1e293b; color: #38bdf8; font-size: 18px; "
                "font-weight: bold; border-top-left-radius: 14px; "
                "border-bottom-left-radius: 14px; border: none;"
            )

        # Right: Info + Loading bar
        right = QWidget()
        right.setMaximumWidth(455)
        right.setStyleSheet("background: transparent; border: none;")
        r_layout = QVBoxLayout(right)
        r_layout.setContentsMargins(36, 40, 36, 32)
        r_layout.setSpacing(10)

        title = QLabel("VisionArray")
        title.setStyleSheet("font-size: 34px; font-weight: 800; color: #f8fafc;")

        subtitle = QLabel("VCSEL Array Characterization & Data Analysis Suite")
        subtitle.setStyleSheet("font-size: 13px; color: #38bdf8; font-weight: 500;")
        subtitle.setWordWrap(True)

        version_lbl = QLabel(f"Version {__version__}")
        version_lbl.setStyleSheet("font-size: 12px; color: #94a3b8; margin-top: 8px;")

        author_lbl = QLabel(f"Developed by {__author__}")
        author_lbl.setStyleSheet("font-size: 13px; color: #cbd5e1; font-weight: 600;")
        author_lbl.setWordWrap(True)

        self.status_lbl = QLabel(self._messages[0])
        self.status_lbl.setStyleSheet("font-size: 11px; color: #94a3b8;")
        self.status_lbl.setWordWrap(True)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(8)
        self.progress.setStyleSheet(
            """
            QProgressBar {
                background-color: #1e293b;
                border-radius: 4px;
                border: none;
            }
            QProgressBar::chunk {
                background-color: qlineargradient(
                    x1:0, y1:0, x2:1, y2:0,
                    stop:0 #0ea5e9, stop:1 #38bdf8
                );
                border-radius: 4px;
            }
            """
        )

        r_layout.addWidget(title)
        r_layout.addWidget(subtitle)
        r_layout.addWidget(version_lbl)
        r_layout.addWidget(author_lbl)
        r_layout.addStretch()
        r_layout.addWidget(self.status_lbl)
        r_layout.addWidget(self.progress)

        layout.addWidget(logo_label)
        layout.addWidget(right, 1)

    def start(self) -> None:
        self.show()
        self._timer.start(self._step_ms)

    def _tick(self) -> None:
        self._elapsed_ms += self._step_ms
        pct = min(100, int((self._elapsed_ms / self._duration_ms) * 100))
        self.progress.setValue(pct)

        msg_idx = min(len(self._messages) - 1, int(pct / (100 / len(self._messages))))
        self.status_lbl.setText(self._messages[msg_idx])

        if pct >= 100:
            self._timer.stop()
            self.finished.emit()
            self.close()