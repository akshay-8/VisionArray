# Author: Akshay Sunil Bhadage
# Date: 22-Kartik-2083

from __future__ import annotations

from pathlib import Path
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QMainWindow, QTabWidget, QApplication

from visionarray import __version__
from visionarray.gui.settings import AppSettings
from visionarray.gui.themes import get_stylesheet
from visionarray.gui.widgets.spinner import ProcessingIndicator
from visionarray.gui.tab_characterization import CharacterizationTab
from visionarray.gui.tab_analysis import DataAnalysisTab
from visionarray.gui.tab_settings import SettingsTab


class MainWindow(QMainWindow):
    def __init__(self, settings: AppSettings):
        super().__init__()
        self.settings = settings
        self.setWindowTitle(f"VisionArray v{__version__}")

        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            w = min(1440, int(avail.width() * 0.92))
            h = min(900, int(avail.height() * 0.90))
            self.resize(w, h)
            self.setMinimumSize(min(960, avail.width()), min(620, avail.height()))
            x = avail.x() + (avail.width() - w) // 2
            y = avail.y() + (avail.height() - h) // 2
            self.move(x, y)
        else:
            self.resize(1280, 800)

        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        # Rotating processing spinner in top-right corner of the main tab ribbon
        self.spinner = ProcessingIndicator(self)
        self.tabs.setCornerWidget(self.spinner, Qt.TopRightCorner)

        self.char_tab = CharacterizationTab(settings)
        self.analysis_tab = DataAnalysisTab()
        self.settings_tab = SettingsTab(settings)

        self.tabs.addTab(self.char_tab, "Characterization")
        self.tabs.addTab(self.analysis_tab, "Data Analysis")
        self.tabs.addTab(self.settings_tab, "Settings")

        self.char_tab.busy_changed.connect(self.spinner.set_busy)
        self.analysis_tab.busy_changed.connect(self.spinner.set_busy)

        self.char_tab.export_completed.connect(
            lambda folder: self.analysis_tab.load_folder(Path(folder))
        )
        self.settings_tab.settings_changed.connect(self._on_settings_changed)

    def _on_settings_changed(self, settings: AppSettings) -> None:
        self.settings = settings
        QApplication.instance().setStyleSheet(get_stylesheet(settings.theme))
        self.char_tab.apply_settings(settings)