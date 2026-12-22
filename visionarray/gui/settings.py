# Author: Akshay Sunil Bhadage
# Date: 22-Kartik-2083

from __future__ import annotations

from dataclasses import dataclass
from PySide6.QtCore import QSettings


@dataclass
class AppSettings:
    theme: str = "dark"               # "dark" or "light"
    loupe_enabled: bool = True
    loupe_zoom: float = 4.0
    loupe_size: int = 180             # pixels
    splash_duration_sec: float = 5.5
    default_polarity: str = "bright"
    default_sigma: float = 2.0
    default_fit_method: str = "fast"

    @classmethod
    def load(cls) -> AppSettings:
        qs = QSettings("UniversityOfBharat", "VisionArray")
        return cls(
            theme=str(qs.value("theme", "dark")),
            loupe_enabled=str(qs.value("loupe_enabled", "true")).lower() == "true",
            loupe_zoom=float(qs.value("loupe_zoom", 4.0)),
            loupe_size=int(qs.value("loupe_size", 180)),
            splash_duration_sec=float(qs.value("splash_duration_sec", 5.5)),
            default_polarity=str(qs.value("default_polarity", "bright")),
            default_sigma=float(qs.value("default_sigma", 2.0)),
            default_fit_method=str(qs.value("default_fit_method", "fast")),
        )

    def save(self) -> None:
        qs = QSettings("UniversityOfBharat", "VisionArray")
        qs.setValue("theme", self.theme)
        qs.setValue("loupe_enabled", self.loupe_enabled)
        qs.setValue("loupe_zoom", self.loupe_zoom)
        qs.setValue("loupe_size", self.loupe_size)
        qs.setValue("splash_duration_sec", self.splash_duration_sec)
        qs.setValue("default_polarity", self.default_polarity)
        qs.setValue("default_sigma", self.default_sigma)
        qs.setValue("default_fit_method", self.default_fit_method)