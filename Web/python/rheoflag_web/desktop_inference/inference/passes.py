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
import math
from typing import Any, Callable, Dict, List, Optional

from inference.engine import InferenceEngine, InferenceResult


W0_ZERO_TOL = 1e-12
W0_MIN_TOL = 1e-9


@dataclass
class PassSpec:
    """Definition of a single inference pass.

    Attributes:
        name: Human-readable pass identifier (e.g. ``"Elastic"``, ``"Viscous"``).
        params: List of parameter names to infer in this pass.
        data_filter: Filter selecting which ground truths are used in this
            pass. May be a callable ``(w0) -> bool`` or one of the string
            kinds ``"w0_eq_0"``, ``"w0_gt_0"``, ``"w0_min"`` or ``"all"``.
            ``"w0_min"`` selects conditions whose ``w0`` equals the minimum
            selected ``w0`` (so elastic inference works even without a
            ``w0 == 0`` trace). ``None`` means use all data.
        fixed_params: Dict of ``{param_name: value}`` for parameters fixed in this
            pass (e.g. ``tau_b=0, tau_s=0`` in an elastic pass).
        initial_guess: Optional per-pass starting values. Missing parameters
            fall back to the run-wide ``initial_guess`` (and then adapter
            defaults).
        pass_index: Optional 1-based pass number; ``run_passes`` always stamps
            the configured pass order onto each result.
    """

    name: str
    params: List[str]
    data_filter: Any = None
    fixed_params: Dict[str, Any] = field(default_factory=dict)
    initial_guess: Dict[str, float] = field(default_factory=dict)
    pass_index: int = 0


# ---------------------------------------------------------------------------
# Pass factories
# ---------------------------------------------------------------------------
def elastic_viscous_passes(elastic_params: List[str], viscous_params: List[str]) -> List[PassSpec]:
    """Default two-pass spec: elastic (minimum w0) then viscous (w0 > 0).

    The elastic pass uses ``"w0_min"`` rather than requiring a ``w0 == 0``
    trace, so static elastic inference also works when the batch starts at a
    nonzero ``w0``. Viscous parameters are fixed to zero in the elastic pass
    so that, e.g., ``Sp4`` is inferred without contamination from viscosity.
    """
    return [
        PassSpec(
            name="Elastic",
            params=list(elastic_params),
            data_filter="w0_min",
            fixed_params={p: 0.0 for p in viscous_params},
            pass_index=1,
        ),
        PassSpec(
            name="Viscous",
            params=list(viscous_params),
            data_filter="w0_gt_0",
            fixed_params={},
            pass_index=2,
        ),
    ]


def single_pass(all_params: List[str]) -> List[PassSpec]:
    """Single pass over all parameters using all data."""
    return [PassSpec(
        name="Single",
        params=list(all_params),
        data_filter=None,
        fixed_params={},
        pass_index=1,
    )]


# ---------------------------------------------------------------------------
# Multi-pass execution
# ---------------------------------------------------------------------------
def _entry_w0(entry) -> float:
    try:
        return float(entry.ext_params.get("w0", 0.0))
    except (TypeError, ValueError, AttributeError):
        return 0.0


def _filter_entries(entries, data_filter):
    """Apply a callable or named data-subset filter to dataset entries."""
    entries = list(entries)
    if data_filter is None:
        return entries

    if callable(data_filter):
        return [e for e in entries if data_filter(_entry_w0(e))]

    kind = str(data_filter).strip().lower()
    if kind in ("", "all", "none"):
        return entries
    if kind == "w0_eq_0":
        return [
            e for e in entries if abs(_entry_w0(e)) <= W0_ZERO_TOL
        ]
    if kind == "w0_gt_0":
        return [e for e in entries if _entry_w0(e) > W0_ZERO_TOL]
    if kind == "w0_min":
        if not entries:
            return []
        min_w0 = min(_entry_w0(e) for e in entries)
        return [
            e for e in entries
            if math.isclose(
                _entry_w0(e), min_w0, rel_tol=W0_MIN_TOL, abs_tol=W0_MIN_TOL
            )
        ]
    raise ValueError(f"Unknown data_filter kind: {data_filter!r}")


def run_passes(
    engine: InferenceEngine,
    entries,
    pass_specs: List[PassSpec],
    initial_guess: Dict[str, float],
    ground_truth_int_params: Dict[str, Any],
    live_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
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
        live_callback: Optional callback receiving structured live updates
            (pass start and optimizer evaluations) for GUI progress plots.

    Returns:
        List of :class:`InferenceResult`, one per pass.
    """
    results: List[InferenceResult] = []
    # Carry inferred parameters from earlier passes into later passes as part
    # of the working internal-parameter state.  Fixed overrides remain local
    # to the pass in which they are declared.
    working_int_params = dict(ground_truth_int_params)

    for configured_index, spec in enumerate(pass_specs, start=1):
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

        # Only infer this pass's params; use fixed values for the rest.
        # Per-pass overrides take precedence over the run-wide initial guess.
        pass_keys = list(spec.params)
        pass_initial = {
            k: initial_guess[k] for k in pass_keys if k in initial_guess
        }
        for key, value in (spec.initial_guess or {}).items():
            if key in spec.params:
                pass_initial[str(key)] = float(value)
        pass_initial = {
            k: float(pass_initial[k]) for k in pass_keys if k in pass_initial
        }

        pass_index = (
            int(spec.pass_index)
            if getattr(spec, "pass_index", 0) else configured_index
        )
        if live_callback is not None:
            try:
                live_callback({
                    "type": "pass_start",
                    "pass_index": pass_index,
                    "pass_name": spec.name,
                    "param_keys": list(pass_keys),
                    "initial_guess": dict(pass_initial),
                    "n_conditions": len(pass_entries),
                })
            except Exception:
                pass

        # Temporarily configure the engine for this pass's data
        engine.ground_truths = gt_list
        engine.ext_params_list = ext_list
        engine.sim_params_list = sim_list

        # Apply this pass's fixed parameters on top of the working state so
        # that e.g. the elastic pass forces viscous params to zero while a
        # later viscous pass sees the elastic parameters inferred earlier.
        gt_for_pass = dict(working_int_params)
        gt_for_pass.update(spec.fixed_params)

        pass_live_callback = None
        if live_callback is not None:
            def pass_live_callback(event, *, _spec=spec, _index=pass_index,
                                   _keys=list(pass_keys)):
                payload = dict(event or {})
                payload.setdefault("pass_index", _index)
                payload.setdefault("pass_name", _spec.name)
                payload.setdefault("param_keys", list(_keys))
                live_callback(payload)

        result = engine.run(
            initial_guess=pass_initial,
            ground_truth_int_params=gt_for_pass,
            param_keys_to_infer=pass_keys,
            live_callback=pass_live_callback,
        )
        # Attach pass metadata so workflow callers can emit per-(int, pass)
        # result rows without having to re-match skipped passes. The ext/sim
        # lists are the pass-filtered subset actually used for joint inference.
        result.pass_name = spec.name
        result.pass_params = list(pass_keys)
        result.pass_index = pass_index
        result.initial_guess = dict(pass_initial)
        result.fixed_params = dict(spec.fixed_params or {})
        result.n_conditions = len(pass_entries)
        result.ext_params_list = [dict(e.ext_params) for e in pass_entries]
        result.sim_params_list = [dict(e.sim_params) for e in pass_entries]
        # Infer parameters for subsequent passes.  Only keys actually inferred
        # in this pass are carried forward; fixed overrides stay per-pass.
        for key in pass_keys:
            if key in result.params:
                working_int_params[key] = result.params[key]
        results.append(result)

    return results
