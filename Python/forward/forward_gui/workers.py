"""Background simulation execution in a cancellable subprocess."""

from pathlib import Path

import numpy as np

from gui_common.workers import FramedSubprocessController

_REMOTE_SCRIPT = Path(__file__).resolve().parent / "remote_sim.py"


class SimulationController(FramedSubprocessController):
    """Runs the latest simulation in a subprocess so it can be cancelled."""

    def __init__(self, parent=None):
        super().__init__(_REMOTE_SCRIPT, parent)

    def request(self, params: dict, initial_kind: str, initial_position=None):
        seq = self._next_seq()
        payload = {
            "params": dict(params),
            "initial_kind": initial_kind,
            "initial_position": None,
        }
        if initial_position is not None:
            try:
                payload["initial_position"] = (
                    np.asarray(initial_position, dtype=float).ravel().tolist()
                )
            except (TypeError, ValueError):
                payload["initial_position"] = list(initial_position)
        self._enqueue(seq, payload)
