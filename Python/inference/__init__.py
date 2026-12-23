"""Inference subpackage.

Clean, layered interface:

* ``engine`` — :class:`InferenceEngine`, :class:`InferenceResult` (single
  optimization run)
* ``passes`` — :class:`PassSpec`, :func:`elastic_viscous_passes`,
  :func:`single_pass`, :func:`run_passes` (multi-pass orchestration)
* ``workflow`` — :class:`ResultsTable`, :func:`infer_grid`,
  :func:`run_workflow` (grid inference + simulation)
"""

from .engine import InferenceEngine, InferenceResult
from .passes import PassSpec, elastic_viscous_passes, single_pass, run_passes
from .workflow import ResultsTable, ResultsTableRow, infer_grid, run_workflow
from .transforms import (  # noqa: F401
    log10_or_inf,
    to_log10_scale,
    from_log10_scale,
    to_bounded_scale,
    from_bounded_scale,
    to_log10_bounded_scale,
    from_log10_bounded_scale,
)
from .optimizers import (  # noqa: F401
    identity_optimizer,
    RandomDisplacementBounds,
    basinhopping_optimizer,
    TimeoutException,
    timeout,
    dual_annealing_wrapper,
    dual_annealing_optimizer,
    dual_annealing_optimizer_multistart,
    _generate_diverse_starts,
    dual_annealing_optimizer_three_pass,
    _generate_pass2_bounds,
    _refine_with_lbfgsb_tight,
    rel_mse,
    rel_mse_loss_fn,
    format_value,
    format_array,
    basinhopping,
)

__all__ = [
    "InferenceEngine",
    "InferenceResult",
    "PassSpec",
    "elastic_viscous_passes",
    "single_pass",
    "run_passes",
    "ResultsTable",
    "ResultsTableRow",
    "infer_grid",
    "run_workflow",
]
