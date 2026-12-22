# Author: Akshay Sunil Bhadage
# Date: 22-Kartik-2083

from __future__ import annotations

from PySide6.QtCore import QThread, Signal


class FunctionWorker(QThread):
    """Generic QThread runner with optional progress callback injection."""

    finished_ok = Signal(object)
    failed = Signal(str)
    progress = Signal(int, int, str)

    def __init__(self, fn, *args, pass_progress: bool = False, **kwargs):
        super().__init__()
        self._fn = fn
        self._args = args
        self._kwargs = kwargs
        self._pass_progress = pass_progress

    def _emit_progress(self, current: int, total: int, message: str) -> None:
        self.progress.emit(int(current), int(total), str(message))

    def run(self) -> None:
        try:
            kwargs = dict(self._kwargs)
            if self._pass_progress:
                kwargs["progress_callback"] = self._emit_progress
            result = self._fn(*self._args, **kwargs)
            self.finished_ok.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))