# Author: Akshay Sunil Bhadage
# Date: 22-Kartik-2083

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QGroupBox,
    QFormLayout,
    QComboBox,
    QCheckBox,
    QDoubleSpinBox,
    QSpinBox,
    QPushButton,
)

from visionarray.gui.settings import AppSettings


class SettingsTab(QWidget):
    settings_changed = Signal(AppSettings)

    def __init__(self, settings: AppSettings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        box = QGroupBox("Appearance & Interaction")
        form = QFormLayout(box)

        self.cmb_theme = QComboBox()
        self.cmb_theme.addItems(["dark", "light"])
        self.cmb_theme.setCurrentText(self.settings.theme)

        self.chk_loupe = QCheckBox("Enable zoomed-in opposite-corner preview while selecting")
        self.chk_loupe.setChecked(self.settings.loupe_enabled)

        self.spin_zoom = QDoubleSpinBox()
        self.spin_zoom.setRange(2.0, 10.0)
        self.spin_zoom.setValue(self.settings.loupe_zoom)

        self.spin_size = QSpinBox()
        self.spin_size.setRange(100, 320)
        self.spin_size.setValue(self.settings.loupe_size)

        btn_save = QPushButton("Apply && Save Settings")
        btn_save.setProperty("primary", True)
        btn_save.clicked.connect(self._save)

        form.addRow("GUI Theme:", self.cmb_theme)
        form.addRow(self.chk_loupe)
        form.addRow("Loupe Zoom Factor:", self.spin_zoom)
        form.addRow("Loupe Window Size (px):", self.spin_size)
        form.addRow(btn_save)

        layout.addWidget(box)
        layout.addStretch()

    def _save(self) -> None:
        self.settings.theme = self.cmb_theme.currentText()
        self.settings.loupe_enabled = self.chk_loupe.isChecked()
        self.settings.loupe_zoom = self.spin_zoom.value()
        self.settings.loupe_size = self.spin_size.value()
        self.settings.save()
        self.settings_changed.emit(self.settings)