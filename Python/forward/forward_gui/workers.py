"""Background simulation execution in a cancellable subprocess."""

import numpy as np

from gui_common.workers import BackendJobController
from model_api.trace import SimulationRequest
from model_plugins.filament import FILAMENT_BACKEND_ENTRY


class SimulationController(BackendJobController):
    """Runs the latest simulation in a subprocess so it can be cancelled."""

    def __init__(self, parent=None, backend_entry: str | None = None):
        super().__init__(backend_entry or FILAMENT_BACKEND_ENTRY, parent)

    def request_job(self, request: SimulationRequest):
        payload = {
            "params": dict(request.params),
            "initial_kind": request.initial_kind,
            "initial_position": None,
            "metadata": dict(request.metadata),
        }
        initial = request.initial_state
        if initial is not None:
            try:
                payload["initial_position"] = (
                    np.asarray(initial, dtype=float).ravel().tolist()
                )
            except (TypeError, ValueError):
                payload["initial_position"] = list(initial)
        self.request_payload(payload)

    def request(self, params: dict, initial_kind: str, initial_position=None):
        request = SimulationRequest(
            params=dict(params),
            initial_kind=initial_kind,
            initial_state=initial_position,
        )
        self.request_job(request)
