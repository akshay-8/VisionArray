from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from PySide6.QtCore import QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from visionarray.gui.settings import AppSettings
from visionarray.gui.themes import get_stylesheet
from visionarray.gui.splash import SplashWindow


def resource_path(relative: str) -> Path:
    """Resolve asset paths both in development and inside PyInstaller .exe."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / relative


def main() -> None:
    # Ensures Windows taskbar groups the app under its own icon
    if sys.platform == "win32":
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "UniversityOfBharat.VisionArray.1.0"
        )

    app = QApplication(sys.argv)
    settings = AppSettings.load()
    app.setStyleSheet(get_stylesheet(settings.theme))

    icon_path = resource_path("assets/VisionArray.ico")
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))

    logo = resource_path("assets/VisionArray.jpg")
    splash = SplashWindow(logo_path=logo, duration_sec=5.5)
    splash.start()
    app.processEvents()

    state = {"window": None, "splash_done": False}

    def maybe_show_main() -> None:
        if state["splash_done"] and state["window"] is not None:
            state["window"].show()

    def on_splash_done() -> None:
        state["splash_done"] = True
        maybe_show_main()

    def lazy_load_main() -> None:
        from visionarray.gui.main_window import MainWindow
        state["window"] = MainWindow(settings)
        maybe_show_main()

    splash.finished.connect(on_splash_done)
    QTimer.singleShot(80, lazy_load_main)

    sys.exit(app.exec())


if __name__ == "__main__":
    main()

# .\build_venv\Scripts\pyinstaller.exe --clean --noconfirm VisionArray.spec