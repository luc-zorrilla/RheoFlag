"""Background inference execution in a cancellable subprocess."""

from gui_common.workers import BackendJobController
from model_plugins.filament import FILAMENT_INFERENCE_BACKEND_ENTRY


class InferenceController(BackendJobController):
    """Runs the latest inference request in an isolated subprocess."""

    def __init__(self, parent=None, backend_entry: str | None = None):
        super().__init__(backend_entry or FILAMENT_INFERENCE_BACKEND_ENTRY, parent)

    def request(self, config: dict):
        return self.request_payload({"config": dict(config)})
