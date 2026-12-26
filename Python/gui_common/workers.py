"""Cancellable Qt subprocess controller with a framed stdout protocol.

Remote helpers write newline-delimited frames to stdout:

* ``__PROGRESS__<text>`` — human-readable progress line
* ``__LIVE__<base64-pickle>`` — structured live-update object
* ``__RESULT__<base64-pickle>`` — final Python object
* any other non-empty line is treated as progress text

The controller keeps a per-process byte buffer, handles partial lines and
forwards only progress frames to the GUI; the result frame is decoded once at
process exit and never shown in the log.
"""

from __future__ import annotations

import base64
import json
import pickle
import sys
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, Signal


class FramedSubprocessController(QObject):
    started = Signal(int)
    finished = Signal(int, object)
    failed = Signal(int, str)
    cancelled = Signal(int)
    progress = Signal(str)
    live = Signal(object)

    def __init__(self, remote_script=None, parent=None, *,
                 backend_entry: str | None = None):
        super().__init__(parent)
        self._remote_script = (
            Path(remote_script) if remote_script is not None else None
        )
        self._backend_entry = (
            str(backend_entry).strip() if backend_entry is not None else None
        )
        if self._backend_entry is None and self._remote_script is None:
            raise ValueError(
                "A remote script or a backend_entry is required."
            )
        self._code_dir = Path(__file__).resolve().parent.parent
        self._process = None
        self._seq = 0
        self._busy = False
        self._pending = None
        self._cancel_requested = False
        self._current_seq = None
        self._stdout_buffer = bytearray()
        self._result_payload = None
        self._remote_error = None

    # ------------------------------------------------------------------ API
    @property
    def is_busy(self) -> bool:
        return self._busy

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _enqueue(self, seq: int, payload: dict):
        request = (seq, dict(payload))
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
            try:
                process.kill()
                process.waitForFinished(1000)
            except Exception:
                pass
            process.deleteLater()

    # ------------------------------------------------------------- internals
    def _start(self, seq: int, payload: dict):
        self._busy = True
        self._cancel_requested = False
        self._current_seq = seq
        self._stdout_buffer = bytearray()
        self._result_payload = None
        self._remote_error = None

        process = QProcess(self)
        self._process = process
        process.setWorkingDirectory(str(self._code_dir))
        process.readyReadStandardOutput.connect(
            lambda p=process: self._on_stdout(p)
        )
        process.finished.connect(
            lambda code, status, p=process: self._on_process_finished(
                p, code, status
            )
        )
        if self._backend_entry is not None:
            runner = Path(__file__).resolve().parent / "remote_worker.py"
            args = [
                sys.executable, "-u", str(runner), self._backend_entry,
            ]
        else:
            args = [sys.executable, "-u", str(self._remote_script)]
        process.start(args[0], args[1:])
        if not process.waitForStarted(2000):
            self._process = None
            self._busy = False
            process.deleteLater()
            self.failed.emit(seq, "Could not start helper subprocess.")
            return

        encoded = json.dumps(payload).encode("utf-8")
        process.write(encoded)
        process.closeWriteChannel()
        self.started.emit(seq)

    def _on_stdout(self, process):
        if process is not self._process:
            return
        data = bytes(process.readAllStandardOutput())
        if not data:
            return
        self._stdout_buffer.extend(data)
        self._consume_lines(final=False)

    def _consume_lines(self, final: bool):
        while True:
            idx = self._stdout_buffer.find(b"\n")
            if idx < 0:
                break
            line = bytes(self._stdout_buffer[:idx]).rstrip(b"\r")
            del self._stdout_buffer[: idx + 1]
            self._handle_line(line)
        if final and self._stdout_buffer:
            line = bytes(self._stdout_buffer).rstrip(b"\r")
            self._stdout_buffer.clear()
            self._handle_line(line)

    def _handle_line(self, raw_line: bytes):
        line = raw_line.decode("utf-8", errors="replace")
        if line.startswith("__RESULT__"):
            self._result_payload = line[len("__RESULT__"):].strip()
            return
        if line.startswith("__ERROR__"):
            self._remote_error = line[len("__ERROR__"):].strip()
            return
        if line.startswith("__PROGRESS__"):
            text = line[len("__PROGRESS__"):].rstrip()
            if text:
                self.progress.emit(text)
            return
        if line.startswith("__LIVE__"):
            encoded = line[len("__LIVE__"):].strip()
            if not encoded:
                return
            try:
                payload = pickle.loads(base64.b64decode(encoded))
            except Exception:
                return
            self.live.emit(payload)
            return
        if line.strip():
            # Stray stdout from libraries/helpers — surface it as progress.
            self.progress.emit(line)

    def _on_process_finished(self, process, exit_code, exit_status):
        if process is not self._process:
            return
        # Drain any bytes still buffered by QProcess before detaching.
        self._on_stdout(process)
        self._consume_lines(final=True)
        stderr = bytes(process.readAllStandardError()).decode(
            "utf-8", errors="replace"
        )
        self._process = None
        self._busy = False
        process.deleteLater()

        seq = self._current_seq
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
        if self._result_payload:
            try:
                raw = base64.b64decode(self._result_payload)
                result = pickle.loads(raw)
            except Exception as exc:
                error = f"Could not decode subprocess result: {exc}"
        elif self._remote_error:
            error = self._remote_error
        elif stderr.strip():
            error = stderr.strip()
        elif exit_code != 0:
            error = f"Subprocess exited with code {exit_code}."
        else:
            error = "Subprocess produced no result."

        if result is not None:
            self.finished.emit(seq, result)
        else:
            self.failed.emit(seq, error or "Unknown subprocess error.")


class BackendJobController(FramedSubprocessController):
    """Small generic controller for a model backend ``module:callable`` entry."""

    def __init__(self, backend_entry: str, parent=None):
        super().__init__(parent=parent, backend_entry=backend_entry)

    def request_payload(self, payload: dict):
        seq = self._next_seq()
        self._enqueue(seq, dict(payload))
        return seq
