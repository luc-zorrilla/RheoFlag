"""Background inference execution in a cancellable subprocess."""

from pathlib import Path

from gui_common.workers import FramedSubprocessController

_REMOTE_SCRIPT = Path(__file__).resolve().parent / "remote_inference.py"


class InferenceController(FramedSubprocessController):
    """Runs the latest inference request in an isolated subprocess."""

    def __init__(self, parent=None):
        super().__init__(_REMOTE_SCRIPT, parent)

    def request(self, config: dict):
        seq = self._next_seq()
        self._enqueue(seq, {"config": dict(config)})
