"""Qt-free contracts shared by GUI applications and mathematical models."""

from .schema import (
    ChoiceParamSpec,
    ParamSpec,
    ParameterGroup,
    ParameterLink,
    ParameterSchema,
    TimeGridLink,
)

from .trace import PlotTargetSpec, SimulationRequest, SimulationTrace, TraceFrame
from .plugin import ForwardModelPlugin, InverseModelPlugin, ModelAdapter
from .data import ForwardJob, InferenceJob, JobResult

__all__ = [
    "ChoiceParamSpec",
    "ParamSpec",
    "ParameterGroup",
    "ParameterLink",
    "ParameterSchema",
    "TimeGridLink",
    "PlotTargetSpec",
    "SimulationRequest",
    "SimulationTrace",
    "TraceFrame",
    "ForwardModelPlugin",
    "InverseModelPlugin",
    "ModelAdapter",
    "ForwardJob",
    "InferenceJob",
    "JobResult",
]
