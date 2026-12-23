"""Background inference execution in a cancellable subprocess."""

import base64
import json
import pickle
import sys
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, Signal

_REMOTE_SCRIPT = Path(__file__).resolve().parent / "remote_inference.py"
_CODE_DIR = Path(__file__).resolve().parent.parent.parent


class InferenceController(QObject):
    started = Signal(int)
    finished = Signal(int, object)
    failed = Signal(int, str)
    cancelled = Signal(int)
    progress = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._process = None
        self._seq = 0
        self._busy = False
        self._pending = None
        self._cancel_requested = False
        self._current_seq = None

    @property
    def is_busy(self) -> bool:
        return self._busy

    def request(self, config: dict):
        self._seq += 1
        request = (self._seq, dict(config))
        if self._busy:
            self._pending = request
            self._cancel_requested = True
            if self._process is not None:
                self._process.kill()
            return
        self._start(*request)

    def cancel(self):
        self._pending = None
        if self._busy and self._process is not None:
            self._cancel_requested = True
            self._process.kill()
        elif not self._busy:
            self.cancelled.emit(self._seq)

    def shutdown(self):
        self._pending = None
        process = self._process
        self._process = None
        self._busy = False
        if process is not None:
            process.kill()
            process.waitForFinished(1000)

    def _start(self, seq: int, config: dict):
        self._busy = True
        self._cancel_requested = False
        self._current_seq = seq

        process = QProcess(self)
        self._process = process
        process.setWorkingDirectory(str(_CODE_DIR))
        process.readyReadStandardOutput.connect(self._on_stdout)
        process.finished.connect(self._on_process_finished)
        process.start(sys.executable, ["-u", str(_REMOTE_SCRIPT)])
        if not process.waitForStarted(2000):
            self._process = None
            self._busy = False
            self.failed.emit(seq, "Could not start inference subprocess.")
            return

        payload = json.dumps({"config": config})
        process.write(payload.encode("utf-8"))
        process.closeWriteChannel()
        self.started.emit(seq)

    def _on_stdout(self):
        process = self._process
        if process is None:
            return
        data = bytes(process.readAllStandardOutput()).decode("utf-8", errors="replace")
        if data.strip():
            self.progress.emit(data)

    def _on_process_finished(self, exit_code, exit_status):
        process = self._process
        if process is None:
            return
        self._process = None
        self._busy = False
        seq = self._current_seq

        stdout = bytes(process.readAllStandardOutput()).decode("utf-8", errors="replace")
        stderr = bytes(process.readAllStandardError()).decode("utf-8", errors="replace")
        process.deleteLater()

        was_cancelled = self._cancel_requested
        pending = self._pending
        self._pending = None
        self._cancel_requested = False

        if pending is not None:
            self._start(*pending)
            return

        if was_cancelled:
            self.cancelled.emit(seq)
            return

        result = None
        error = None
        try:
            marker = "__RESULT__"
            for line in stdout.splitlines():
                if line.startswith(marker):
                    raw = base64.b64decode(line[len(marker):])
                    result = pickle.loads(raw)
                    break
            if result is None:
                error = stderr.strip() or "Inference subprocess produced no result."
        except Exception as exc:
            error = f"Could not decode inference result: {exc}"

        if result is not None:
            self.finished.emit(seq, result)
        else:
            self.failed.emit(seq, error or "Unknown inference error.")
