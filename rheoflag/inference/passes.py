"""Pass specifications for multi-pass inference."""
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class PassSpec:
    """Definition of a single inference pass.

    Attributes:
        name: Human-readable pass identifier.
        params: List of parameter names to infer in this pass.
        data_filter: Optional callable(ext_params, sim_params) -> bool to select
            which ground truths are used in this pass (e.g. w0==0 for elastic).
        fixed_params: Dict of {param_name: value} for parameters fixed in this pass
            (e.g. tau_b=0, tau_s=0 in an elastic pass).
    """
    name: str
    params: List[str]
    data_filter: Optional[Callable[[Any, Any], bool]] = None
    fixed_params: Dict[str, Any] = field(default_factory=dict)


def elastic_viscous_passes(elastic_params, viscous_params):
    """Default two-pass spec: elastic (w0=0) then viscous (w0>0)."""
    return [
        PassSpec(
            name="Elastic",
            params=list(elastic_params),
            data_filter=lambda ep, sp: (ep.get("w0", 0) == 0.0),
            fixed_params={p: 0.0 for p in viscous_params},
        ),
        PassSpec(
            name="Viscous",
            params=list(viscous_params),
            data_filter=lambda ep, sp: (ep.get("w0", 0) != 0.0),
            fixed_params={},
        ),
    ]


def single_pass(all_params):
    """Single pass over all params using all data."""
    return [PassSpec(name="Single", params=list(all_params), data_filter=None, fixed_params={})]
