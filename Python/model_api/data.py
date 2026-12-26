"""Plain data records shared with model backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass
class ForwardJob:
    """Serializable forward simulation request."""

    params: dict = field(default_factory=dict)
    initial_kind: str = "Default"
    initial_state: Any = None
    metadata: dict = field(default_factory=dict)


@dataclass
class InferenceJob:
    """Serializable inference workflow request."""

    config: dict = field(default_factory=dict)


@dataclass
class JobResult:
    """Generic result envelope returned by a model backend."""

    result: Any
    passed: int | None = None
    failed: int | None = None
    log: str = ""
    metadata: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        out = {"result": self.result, "log": self.log, **self.metadata}
        if self.passed is not None:
            out["passed"] = self.passed
        if self.failed is not None:
            out["failed"] = self.failed
        return out
