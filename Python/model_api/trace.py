"""Qt-free simulation and trace contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, runtime_checkable

import numpy as np


@dataclass
class SimulationRequest:
    """A model run request submitted to a forward simulation backend."""

    params: dict[str, Any] = field(default_factory=dict)
    initial_kind: str = "Default"
    initial_state: Any = None
    run_mode: str = "Default"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TraceFrame:
    """One displayed frame of a simulation trace."""

    index: int
    time: float
    data: Mapping[str, Any] = field(default_factory=dict)

    def channel(self, key: str, default=None):
        if key in self.data:
            return self.data[key]
        if self.index is not None:
            values = self.data.get(key)
            if values is not None:
                try:
                    return values[self.index]
                except Exception:
                    pass
        return default


@runtime_checkable
class SimulationTrace(Protocol):
    """Structural interface every model trace exposed to the GUI implements."""

    time: np.ndarray
    params: Mapping[str, Any]
    static: bool
    elapsed_s: float
    warning: str | None
    verbose: str

    def frame_count(self) -> int: ...

    def frame(self, index: int) -> TraceFrame: ...

    def channel(self, name: str) -> Any: ...


@dataclass(frozen=True)
class PlotTargetSpec:
    """A named plot target offered by one view."""

    key: str
    label: str
    role: str = "main"
    secondary: bool = False
