"""Pass specifications and multi-pass orchestration for inference.

A ``PassSpec`` defines one inference pass: which parameters to infer, which ground
truths to use (via a ``data_filter`` on the external parameters), and which
parameters to hold fixed.

``run_passes`` executes a list of passes sequentially against an
:class:`InferenceEngine`, merging per-pass results into a single set of inferred
parameters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from inference.engine import InferenceEngine, InferenceResult


@dataclass
class PassSpec:
    """Definition of a single inference pass.

    Attributes:
        name: Human-readable pass identifier (e.g. ``"Elastic"``, ``"Viscous"``).
        params: List of parameter names to infer in this pass.
        data_filter: Optional callable ``(w0) -> bool`` selecting which ground
            truths are used in this pass (e.g. ``w0 == 0`` for elastic,
            ``w0 != 0`` for viscous). ``None`` means use all data.
        fixed_params: Dict of ``{param_name: value}`` for parameters fixed in this
            pass (e.g. ``tau_b=0, tau_s=0`` in an elastic pass).
    """

    name: str
    params: List[str]
    data_filter: Optional[Callable[[float], bool]] = None
    fixed_params: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Pass factories
# ---------------------------------------------------------------------------
def elastic_viscous_passes(elastic_params: List[str], viscous_params: List[str]) -> List[PassSpec]:
    """Default two-pass spec: elastic (w0 == 0) then viscous (w0 != 0).

    Viscous parameters are fixed to zero in the elastic pass so that, e.g.,
    ``Sp4`` is inferred without contamination from viscosity.
    """
    return [
        PassSpec(
            name="Elastic",
            params=list(elastic_params),
            data_filter=lambda w0: w0 == 0.0,
            fixed_params={p: 0.0 for p in viscous_params},
        ),
        PassSpec(
            name="Viscous",
            params=list(viscous_params),
            data_filter=lambda w0: w0 != 0.0,
            fixed_params={},
        ),
    ]


def single_pass(all_params: List[str]) -> List[PassSpec]:
    """Single pass over all parameters using all data."""
    return [PassSpec(name="Single", params=list(all_params), data_filter=None, fixed_params={})]


# ---------------------------------------------------------------------------
# Multi-pass execution
# ---------------------------------------------------------------------------
def _filter_entries(entries, data_filter: Optional[Callable[[float], bool]]):
    if data_filter is None:
        return list(entries)
    w0_key = "w0"
    return [e for e in entries if data_filter(e.ext_params.get(w0_key, 0.0))]


def run_passes(
    engine: InferenceEngine,
    entries,
    pass_specs: List[PassSpec],
    initial_guess: Dict[str, float],
    ground_truth_int_params: Dict[str, Any],
) -> List[InferenceResult]:
    """Run a list of passes sequentially and return one :class:`InferenceResult` per
    pass.

    Each pass subsets the ground-truth entries via its ``data_filter`` and infers
    only its own ``params``. Parameters fixed via ``fixed_params`` are not inferred
    in that pass (they remain at their ground-truth/fixed values).

    Args:
        engine: Configured :class:`InferenceEngine`.
        entries: Ground-truth entries (from :class:`GroundTruthDataset`).
        pass_specs: List of :class:`PassSpec` to run in order.
        initial_guess: Starting values for all parameters to be inferred across
            passes. Only keys matching a pass's ``params`` are used for that pass.
        ground_truth_int_params: Full ground-truth internal-parameter dict.

    Returns:
        List of :class:`InferenceResult`, one per pass.
    """
    results: List[InferenceResult] = []

    for spec in pass_specs:
        # A pass with nothing to infer (e.g. an elastic pass when only viscous
        # params are being inferred) is a no-op; skip it.
        if not spec.params:
            continue
        # Subset ground truths for this pass
        pass_entries = _filter_entries(entries, spec.data_filter)
        if not pass_entries:
            # In single-(int,ext) inference a pass simply doesn't apply to this
            # condition (e.g. the viscous pass for a w0 == 0 model); skip it
            # rather than treating it as an error.
            continue

        # Build per-pass ground truth lists
        gt_list = [e.ground_truth for e in pass_entries]
        ext_list = [e.ext_params for e in pass_entries]
        sim_list = [e.sim_params for e in pass_entries]

        # Only infer this pass's params; use fixed values for the rest
        pass_initial = {
            k: v for k, v in initial_guess.items() if k in spec.params
        }
        pass_keys = list(spec.params)

        # Temporarily configure the engine for this pass's data
        engine.ground_truths = gt_list
        engine.ext_params_list = ext_list
        engine.sim_params_list = sim_list

        # Apply this pass's fixed parameters on top of the ground truth so that
        # e.g. the elastic pass forces viscous params to zero.
        gt_for_pass = dict(ground_truth_int_params)
        gt_for_pass.update(spec.fixed_params)

        result = engine.run(
            initial_guess=pass_initial,
            ground_truth_int_params=gt_for_pass,
            param_keys_to_infer=pass_keys,
        )
        results.append(result)

    return results
