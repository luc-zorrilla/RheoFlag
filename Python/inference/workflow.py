"""Slim inference workflow: grid-based inference over cached ground truths.

This module provides two
clean functions:

* :func:`infer_grid` — run inference over a :class:`GroundTruthDataset`, producing
  a flat :class:`ResultsTable`.
* :func:`run_workflow` — simulate + infer in one call.

The :class:`ResultsTable` is a flat, serializable table — one row per
``(int_idx, ext_idx, param)`` — that figure scripts can load directly from disk
(CSV/JSON) without importing the inference package.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from inference.engine import InferenceEngine, InferenceResult
from inference.optimizers import basinhopping_optimizer
from inference.passes import (
    PassSpec,
    run_passes,
    single_pass,
)
from forward.simulation import (
    GroundTruthDataset,
    model_params_only_flow,
    simulate_grid,
)


@dataclass
class ResultsTableRow:
    """One row in the results table: one inferred parameter for one (int, ext)
    condition."""

    int_idx: int
    ext_idx: int
    int_params: Dict[str, Any]
    ext_params: Dict[str, Any]
    pass_name: str
    param: str
    true: Optional[float]
    inferred: Optional[float]
    sigma: Optional[float]
    rel_error: Optional[float]
    converged: bool
    loss: float
    # Per-task optimizer/Hessian bookkeeping (not serialized in to_dicts/to_csv
    # by default; available via to_full_dicts for the wrapper's results_summary).
    hessian: Optional[np.ndarray] = None
    covariance: Optional[np.ndarray] = None
    hess_inv: Optional[np.ndarray] = None
    trajectory: Optional[Any] = None
    optimizer_result: Optional[Any] = None
    param_keys: Optional[List[str]] = None
    # Batch metadata: joint inference over all selected ground-truth traces.
    n_conditions: int = 1
    ext_params_list: List[Dict[str, Any]] = field(default_factory=list)
    sim_params_list: List[Dict[str, Any]] = field(default_factory=list)
    pass_index: int = 1
    initial_guess: Optional[float] = None
    fixed_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ResultsTable:
    """Flat results table: one row per inferred parameter per condition.

    Exportable to CSV/JSON so figure scripts in ``/Results`` can load it directly
    without running inference.
    """

    rows: List[ResultsTableRow] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)

    # ------------------------------------------------------------------ export
    def to_dicts(self) -> List[Dict[str, Any]]:
        return [
            {
                "int_idx": r.int_idx,
                "ext_idx": r.ext_idx,
                "int_params": r.int_params,
                "ext_params": r.ext_params,
                "pass_name": r.pass_name,
                "param": r.param,
                "true": r.true,
                "inferred": r.inferred,
                "sigma": r.sigma,
                "rel_error": r.rel_error,
                "converged": r.converged,
                "loss": r.loss,
                "n_conditions": r.n_conditions,
                "ext_params_list": r.ext_params_list,
                "sim_params_list": r.sim_params_list,
                "pass_index": r.pass_index,
                "initial_guess": r.initial_guess,
                "fixed_params": dict(r.fixed_params or {}),
            }
            for r in self.rows
        ]

    def to_full_dicts(self) -> List[Dict[str, Any]]:
        """Like :meth:`to_dicts` but includes per-task Hessian/trajectory data."""
        base = self.to_dicts()
        for d, r in zip(base, self.rows):
            d["hessian"] = r.hessian
            d["covariance"] = r.covariance
            d["hess_inv"] = _dense_hess_inv(r.hess_inv)
            d["trajectory"] = r.trajectory
            d["optimizer_result"] = r.optimizer_result
            d["param_keys"] = r.param_keys
        return base

    def to_csv(self, path: str) -> None:
        import csv

        path = path if path.endswith(".csv") else path + ".csv"
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.to_dicts()[0].keys() if self.rows else [])
            writer.writeheader()
            for d in self.to_dicts():
                writer.writerow(d)

    @staticmethod
    def load_csv(path: str) -> "ResultsTable":
        import csv

        rows = []
        with open(path) as f:
            reader = csv.DictReader(f)
            for d in reader:
                rows.append(
                    ResultsTableRow(
                        int_idx=int(d["int_idx"]),
                        ext_idx=int(d["ext_idx"]),
                        int_params=eval(d["int_params"]) if d.get("int_params") else {},
                        ext_params=eval(d["ext_params"]) if d.get("ext_params") else {},
                        pass_name=d["pass_name"],
                        param=d["param"],
                        true=float(d["true"]) if d.get("true") not in (None, "", "None") else None,
                        inferred=float(d["inferred"]) if d.get("inferred") not in (None, "", "None") else None,
                        sigma=float(d["sigma"]) if d.get("sigma") not in (None, "", "None") else None,
                        rel_error=float(d["rel_error"]) if d.get("rel_error") not in (None, "", "None") else None,
                        converged=d["converged"].lower() == "true",
                        loss=float(d["loss"]),
                    )
                )
        return ResultsTable(rows=rows)

    # ------------------------------------------------------------------ query
    def passed(self) -> List[ResultsTableRow]:
        return [r for r in self.rows if r.converged and r.rel_error is not None and r.rel_error < 0.1]

    def failed(self) -> List[ResultsTableRow]:
        return [r for r in self.rows if not r.converged or (r.rel_error is not None and r.rel_error >= 0.1)]

    def params_inferred(self) -> List[str]:
        return sorted({r.param for r in self.rows if r.inferred is not None})


# ---------------------------------------------------------------------------
# Grid inference
# ---------------------------------------------------------------------------
def _rel_error(true_value: float, inferred_value: float) -> Optional[float]:
    if true_value is None or inferred_value is None:
        return None
    if true_value == 0:
        return 0.0
    return abs(inferred_value - true_value) / abs(true_value)


def _resolve_model_adapter(model_adapter=None):
    if model_adapter is not None:
        return model_adapter
    from model_plugins import get_model_adapter

    return get_model_adapter()


def infer_grid(
    dataset: GroundTruthDataset,
    pass_specs: List[PassSpec],
    engine_kwargs: Optional[Dict[str, Any]] = None,
    initial_guess: Optional[Dict[str, float]] = None,
    rel_error_threshold: float = 0.1,
    progress_callback: Optional[Callable[[str], None]] = None,
    model_adapter: Any = None,
    live_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> ResultsTable:
    """Run joint inference over every selected batch trace per internal model.

    For each ``int_idx``, all matching ground-truth entries (the full batch of
    external/simulation conditions) are inferred together in one call per
    inference pass. Flat rows are emitted per ``(int_idx, pass, param)`` and
    carry that pass's :class:`InferenceResult` details plus batch metadata
    (``n_conditions``, ``ext_params_list``, ``sim_params_list``); combined
    batch rows use ``ext_idx = -1``.

    Args:
        dataset: Cached :class:`GroundTruthDataset`.
        pass_specs: List of :class:`PassSpec` (default: adapter default).
        engine_kwargs: Extra kwargs for :class:`InferenceEngine`
            (optimizer, optimizer_kwargs, compute_hessian, n_jobs).
        initial_guess: Starting values for parameters to infer.
        rel_error_threshold: Threshold below which a result counts as "passed".

    Returns:
        A :class:`ResultsTable` with one row per ``(int_idx, pass, param)``.
    """
    adapter = _resolve_model_adapter(model_adapter)

    engine_kwargs = dict(engine_kwargs or {})
    optimizer = engine_kwargs.pop("optimizer", basinhopping_optimizer)
    compute_hessian = engine_kwargs.pop("compute_hessian", False)
    n_jobs = engine_kwargs.pop("n_jobs", 1)
    optimizer_kwargs = engine_kwargs.pop("optimizer_kwargs", None)
    loss_fn = engine_kwargs.pop("loss_fn", _default_loss_fn)

    # Normalize pass_specs to a flat list of PassSpec (accept nested lists)
    if pass_specs is None:
        pass_specs = adapter.default_pass_specs()
    pass_specs = [
        ps
        for spec in pass_specs
        for ps in (spec if isinstance(spec, (list, tuple)) else [spec])
    ]

    rows: List[ResultsTableRow] = []

    all_param_keys: List[str] = []
    for spec in pass_specs:
        for p in spec.params:
            if p not in all_param_keys:
                all_param_keys.append(p)

    defaults = dict(adapter.default_initial_guess(all_param_keys))
    if initial_guess is None:
        initial_guess = defaults
    else:
        # Blank / omitted per-parameter guesses fall back to plugin defaults.
        merged_guess = dict(defaults)
        for key, value in dict(initial_guess).items():
            if str(key) in all_param_keys:
                merged_guess[str(key)] = float(value)
        initial_guess = merged_guess

    def _build_engine(entries):
        gt_list = [e.ground_truth for e in entries]
        ext_list = [e.ext_params for e in entries]
        sim_list = [e.sim_params for e in entries]
        return InferenceEngine(
            model_class=adapter.model_class(),
            ground_truths=gt_list,
            ext_params_list=ext_list,
            sim_params_list=sim_list,
            loss_fn=loss_fn,
            optimizer=optimizer,
            optimizer_kwargs=optimizer_kwargs,
            compute_hessian=compute_hessian,
            n_jobs=n_jobs,
            bounds_fn=getattr(adapter, "bounds", None),
        )

    batch_ext_all = list(getattr(dataset, "ext_params_list", []) or [])
    batch_sim_all = list(getattr(dataset, "sim_params_list", []) or [])

    int_indices = sorted({e.int_idx for e in dataset.entries})
    n_tasks = len(int_indices)
    for task_no, int_idx in enumerate(int_indices, start=1):
        entries = dataset.by_int(int_idx)
        if not entries:
            continue
        if progress_callback is not None:
            progress_callback(
                f"Inference task {task_no}/{n_tasks}: int_idx={int_idx} "
                f"over {len(entries)} condition(s)"
            )
        int_params = entries[0].int_params
        engine = _build_engine(entries)

        task_live_callback = None
        if live_callback is not None:
            def task_live_callback(event, *, _int_idx=int_idx):
                payload = dict(event or {})
                payload.setdefault("int_idx", _int_idx)
                live_callback(payload)

        pass_results = run_passes(
            engine=engine,
            entries=entries,
            pass_specs=pass_specs,
            initial_guess=initial_guess,
            ground_truth_int_params=int_params,
            live_callback=task_live_callback,
        )

        meta = (
            dataset.int_params_metadata[int_idx]
            if int_idx < len(dataset.int_params_metadata)
            else {}
        )
        for result in pass_results:
            pass_name = str(getattr(result, "pass_name", "") or "")
            param_keys = list(result.params.keys())
            pass_index = int(getattr(result, "pass_index", 1) or 1)
            initial_guess_map = dict(
                getattr(result, "initial_guess", {}) or {}
            )
            pass_ext = getattr(result, "ext_params_list", None)
            pass_sim = getattr(result, "sim_params_list", None)
            batch_ext = (
                list(pass_ext) if pass_ext is not None else list(batch_ext_all)
            )
            batch_sim = (
                list(pass_sim) if pass_sim is not None else list(batch_sim_all)
            )
            n_conditions = int(
                getattr(result, "n_conditions", len(batch_ext) or len(entries))
            )
            hess_inv = (
                getattr(result.optimizer_result, "hess_inv", None)
                if result.optimizer_result is not None else None
            )
            std_errors = result.std_errors
            for i, param in enumerate(param_keys):
                true_value = meta.get(param, int_params.get(param))
                inferred_value = result.params.get(param)
                sigma = None
                if std_errors is not None and i < len(std_errors):
                    try:
                        sigma = float(std_errors[i])
                    except (TypeError, ValueError):
                        sigma = None
                re = _rel_error(true_value, inferred_value)
                row_converged = bool(
                    result.converged and
                    (re is None or re < rel_error_threshold)
                )
                rows.append(
                    ResultsTableRow(
                        int_idx=int_idx,
                        ext_idx=-1,
                        int_params=int_params,
                        ext_params=dict(batch_ext[0]) if batch_ext else {},
                        pass_name=pass_name,
                        param=param,
                        true=true_value,
                        inferred=inferred_value,
                        sigma=sigma,
                        rel_error=re,
                        converged=row_converged,
                        loss=float(result.loss),
                        hessian=result.hessian,
                        covariance=result.covariance,
                        hess_inv=hess_inv,
                        trajectory=result.trajectory,
                        optimizer_result=result.optimizer_result,
                        param_keys=param_keys,
                        n_conditions=n_conditions,
                        ext_params_list=[dict(x) for x in batch_ext],
                        sim_params_list=[dict(x) for x in batch_sim],
                        pass_index=pass_index,
                        initial_guess=(
                            float(initial_guess_map[param])
                            if param in initial_guess_map else None
                        ),
                        fixed_params=dict(
                            getattr(result, "fixed_params", {}) or {}
                        ),
                    )
                )

    return ResultsTable(rows=rows)

def _dense_hess_inv(hess_inv):
    """Dense-convert an optimizer ``hess_inv`` (LinearOperator or array)."""
    if hess_inv is None:
        return None
    try:
        return np.asarray(hess_inv.todense(), dtype=float)
    except Exception:
        try:
            return np.asarray(hess_inv, dtype=float)
        except Exception:
            return None


def _default_loss_fn(predicted, ground_truth) -> float:
    """Energy-normalized MSE so conditions with tiny trace amplitudes keep
    useful loss curvature for gradient-based optimizers."""
    predicted = np.asarray(predicted, dtype=float).ravel()
    ground_truth = np.asarray(ground_truth, dtype=float).ravel()
    mse = float(np.mean((predicted - ground_truth) ** 2))
    energy = float(np.mean(ground_truth ** 2))
    if not np.isfinite(energy) or energy <= 0.0:
        return mse
    return float(mse / energy)


# ---------------------------------------------------------------------------
# Combined simulate + infer
# ---------------------------------------------------------------------------
def run_workflow(
    model_class=None,
    int_param_ranges: Dict[str, List] = None,
    ext_param_ranges: Dict[str, List] = None,
    pass_specs: List[PassSpec] = None,
    optimizer=None,
    optimizer_kwargs: Optional[Dict[str, Any]] = None,
    compute_hessian: bool = False,
    n_jobs_simulation: int = 1,
    n_jobs_inference: int = 1,
    n_jobs_per_pass: int = -1,
    initial_guess: Optional[Dict[str, float]] = None,
    checkpoint_str: str = "./test_checkpoints_vef_elastic_viscous_general",
    rel_error_threshold: float = 0.1,
    base_int_params: Optional[Dict[str, Any]] = None,
    base_ext_params: Optional[Dict[str, Any]] = None,
    initial_kind: str = "Straight",
    force_dynamic: bool = False,
    sim_time_params: Optional[Dict[str, Any]] = None,
    t_sim_max: float = 300.0,
    progress_callback: Optional[Callable[[str], None]] = None,
    model_adapter: Any = None,
    ext_batch_mode: Optional[str] = None,
    ext_param_rows: Optional[List[Dict[str, Any]]] = None,
    sim_batch_mode: Optional[str] = None,
    sim_param_ranges: Optional[Dict[str, List]] = None,
    sim_param_rows: Optional[List[Dict[str, Any]]] = None,
    combine_mode: Optional[str] = None,
    live_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Run simulation + inference and return results plus a flat ResultsTable.

    This is the simplified replacement for ``workflow_elastic_viscous_general``.
    Simulation is done once via :func:`simulate_grid`, then inference runs against
    the cached ground truths via :func:`infer_grid`.

    Returns a dict with:
        - dataset: GroundTruthDataset
        - results_table: ResultsTable
        - results_table_rows: list of row dicts (for GUI compatibility)
        - passed / failed counts
    """
    adapter = _resolve_model_adapter(model_adapter)

    if model_class is None:
        model_class = adapter.model_class()

    if pass_specs is None:
        pass_specs = adapter.default_pass_specs()

    # --- Phase 1: simulate once ---
    if progress_callback is not None:
        progress_callback("Phase 1/2: generating forward simulation dataset...")
    dataset = simulate_grid(
        model_class=model_class,
        int_param_ranges=int_param_ranges,
        ext_param_ranges=ext_param_ranges,
        n_jobs=n_jobs_simulation,
        checkpoint_str=checkpoint_str,
        base_int_params=base_int_params,
        base_ext_params=base_ext_params,
        initial_kind=initial_kind,
        force_dynamic=force_dynamic,
        sim_time_params=sim_time_params,
        t_sim_max=t_sim_max,
        progress_callback=progress_callback,
        model_adapter=adapter,
        ext_batch_mode=ext_batch_mode,
        ext_param_rows=ext_param_rows,
        sim_batch_mode=sim_batch_mode,
        sim_param_ranges=sim_param_ranges,
        sim_param_rows=sim_param_rows,
        combine_mode=combine_mode,
    )
    if progress_callback is not None:
        progress_callback(
            f"Forward dataset ready: {len(dataset.entries)} ground-truth trace(s)."
        )

    # --- Phase 2: infer ---
    if progress_callback is not None:
        progress_callback("Phase 2/2: running inference passes...")
    results_table = infer_grid(
        dataset=dataset,
        pass_specs=pass_specs,
        engine_kwargs={
            "optimizer": optimizer or basinhopping_optimizer,
            "optimizer_kwargs": optimizer_kwargs,
            "compute_hessian": compute_hessian,
            "n_jobs": n_jobs_inference,
            "loss_fn": _default_loss_fn,
        },
        initial_guess=initial_guess,
        rel_error_threshold=rel_error_threshold,
        progress_callback=progress_callback,
        model_adapter=adapter,
        live_callback=live_callback,
    )
    if progress_callback is not None:
        progress_callback("Inference complete.")

    rows = results_table.to_dicts()
    passed = sum(1 for r in results_table.rows if r.converged)
    failed = len(results_table.rows) - passed

    return {
        "dataset": dataset,
        "results_table": results_table,
        "results_table_rows": rows,
        "int_param_ranges": dataset.int_param_ranges,
        "ext_param_ranges": dataset.ext_param_ranges,
        "passed": passed,
        "failed": failed,
        "total_models": dataset.n_int * dataset.n_ext,
        "n_conditions": len(dataset.ext_params_list),
        "ext_params_list": dataset.ext_params_list,
        "sim_params_list": dataset.sim_params_list,
    }


# ---------------------------------------------------------------------------
# Backward-compatible wrappers (old names, now delegating to the new API)
# ---------------------------------------------------------------------------
def workflow_elastic_viscous_general(
    int_param_ranges: Dict[str, list] = None,
    ext_param_ranges: Dict[str, list] = None,
    elastic_params_list: list = None,
    viscous_params_list: list = None,
    passes = None,
    optimizer = None,
    optimizer_kwargs: Dict = None,
    compute_hessian: bool = True,
    n_jobs_per_pass: int = -1,
    n_jobs_simulation: int = 1,
    n_jobs_inference: int = 1,
    checkpoint_str = "./test_checkpoints_vef_elastic_viscous_general",
    initial_guess: Optional[Dict[str, float]] = None,
    base_int_params: Optional[Dict[str, Any]] = None,
    base_ext_params: Optional[Dict[str, Any]] = None,
    initial_kind: str = "Straight",
    force_dynamic: bool = False,
    sim_time_params: Optional[Dict[str, Any]] = None,
    t_sim_max: float = 300.0,
    progress_callback: Optional[Callable[[str], None]] = None,
    model_adapter: Any = None,
    ext_batch_mode: Optional[str] = None,
    ext_param_rows: Optional[List[Dict[str, Any]]] = None,
    sim_batch_mode: Optional[str] = None,
    sim_param_ranges: Optional[Dict[str, List]] = None,
    sim_param_rows: Optional[List[Dict[str, Any]]] = None,
    combine_mode: Optional[str] = None,
    live_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
):
    """Backward-compatible wrapper around :func:`run_workflow`.

    Returns the old dict shape with a ``results_summary`` list of per-(int_idx,
    ext_idx) records (each carrying true/inferred/sigma/rel_error/hessian/
    covariance/hess_inv/trajectory/optimizer_result/param_keys) so existing
    figure and GUI code keeps working.
    """
    adapter = _resolve_model_adapter(model_adapter)
    if passes is None:
        default_passes = list(adapter.default_pass_specs())
        if elastic_params_list is None and viscous_params_list is None:
            passes = default_passes
        else:
            if elastic_params_list is None:
                elastic_params_list = (
                    list(default_passes[0].params) if default_passes
                    else list(viscous_params_list or [])
                )
            if viscous_params_list is None:
                viscous_params_list = (
                    list(default_passes[1].params)
                    if len(default_passes) > 1
                    else list(elastic_params_list or [])
                )
            from inference.passes import elastic_viscous_passes

            passes = elastic_viscous_passes(
                elastic_params_list, viscous_params_list
            )
    if elastic_params_list is None:
        elastic_params_list = (
            list(passes[0].params) if passes else []
        )
    if viscous_params_list is None:
        viscous_params_list = (
            list(passes[-1].params) if len(passes) > 1 else []
        )

    out = run_workflow(
        int_param_ranges=int_param_ranges,
        ext_param_ranges=ext_param_ranges,
        pass_specs=passes,
        optimizer=optimizer,
        optimizer_kwargs=optimizer_kwargs,
        compute_hessian=compute_hessian,
        n_jobs_simulation=n_jobs_simulation,
        n_jobs_inference=n_jobs_inference,
        initial_guess=initial_guess,
        checkpoint_str=checkpoint_str,
        base_int_params=base_int_params,
        base_ext_params=base_ext_params,
        initial_kind=initial_kind,
        force_dynamic=force_dynamic,
        sim_time_params=sim_time_params,
        t_sim_max=t_sim_max,
        progress_callback=progress_callback,
        model_adapter=adapter,
        ext_batch_mode=ext_batch_mode,
        ext_param_rows=ext_param_rows,
        sim_batch_mode=sim_batch_mode,
        sim_param_ranges=sim_param_ranges,
        sim_param_rows=sim_param_rows,
        combine_mode=combine_mode,
        live_callback=live_callback,
    )

    # Rebuild results_summary grouped per (int_idx, pass_name): each entry is
    # one joint batch fit over all selected external/simulation conditions.
    rt = out["results_table"]
    groups: Dict[tuple, List[ResultsTableRow]] = {}
    order: List[tuple] = []
    for r in rt.rows:
        key = (r.int_idx, r.pass_index, r.pass_name)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(r)

    results_summary = []
    for key in order:
        rows = groups[key]
        first = rows[0]
        entry = {
            "int_idx": first.int_idx,
            "pass_index": first.pass_index,
            "pass_name": first.pass_name,
            "int_params": dict(first.int_params or {}),
            "n_conditions": first.n_conditions,
            "ext_params_list": [dict(x) for x in first.ext_params_list],
            "sim_params_list": [dict(x) for x in first.sim_params_list],
            "converged": all(r.converged for r in rows),
            "loss": first.loss,
            "final_loss": first.loss,
            "param_keys": list(first.param_keys or []),
            "initial_guess": {},
            "fixed_params": dict(first.fixed_params or {}),
        }
        for r in rows:
            entry[f"{r.param}_true"] = r.true
            entry[f"{r.param}_inferred"] = r.inferred
            entry[f"{r.param}_sigma"] = r.sigma
            entry[f"{r.param}_rel_error"] = r.rel_error
            entry[f"{r.param}_initial_guess"] = r.initial_guess
            if r.initial_guess is not None:
                entry["initial_guess"][r.param] = r.initial_guess
        # Per-pass optimizer/Hessian data (shared across the pass's param rows)
        entry["trajectory"] = first.trajectory
        entry["optimizer_result"] = first.optimizer_result
        entry["hessian"] = first.hessian
        entry["covariance"] = first.covariance
        entry["hess_inv"] = _dense_hess_inv(first.hess_inv)
        ok = all(
            r.converged and
            (r.rel_error is None or r.rel_error < 0.1)
            for r in rows
        )
        entry["status"] = "✓ PASS" if ok else "✗ FAIL"
        results_summary.append(entry)

    out["results_summary"] = results_summary
    out["elastic_params_list"] = elastic_params_list
    out["viscous_params_list"] = viscous_params_list
    out["num_int_params"] = len({r.int_idx for r in rt.rows})
    out["num_ext_params"] = len(out["dataset"].ext_params_list)
    out["num_conditions"] = len(out["dataset"].ext_params_list)
    return out


def workflow_elastic_viscous_simulation(
    int_param_ranges: Dict[str, list] = None,
    ext_param_ranges: Dict[str, list] = None,
    sim_param_ranges: Dict[str, list] = None,
    param_keys_to_infer: list = None,
    n_jobs_simulation: int = 1,
    checkpoint_str: str = "./test_checkpoints_simulations_only",
    model_adapter: Any = None,
) -> Dict[str, Any]:
    """Backward-compatible wrapper around :func:`simulate_grid`."""
    dataset = simulate_grid(
        model_class=None,
        model_adapter=_resolve_model_adapter(model_adapter),
        int_param_ranges=int_param_ranges,
        ext_param_ranges=ext_param_ranges,
        param_keys_to_infer=param_keys_to_infer,
        sim_param_ranges=sim_param_ranges,
        n_jobs=n_jobs_simulation,
        checkpoint_str=checkpoint_str,
    )
    return {
        "dataset": dataset,
        "int_param_ranges": dataset.int_param_ranges,
        "ext_param_ranges": dataset.ext_param_ranges,
        "int_params_metadata": dataset.int_params_metadata,
        "ext_params_list": dataset.ext_params_list,
        "sim_params_list": dataset.sim_params_list,
        "param_keys_to_infer": dataset.param_keys_to_infer,
        "num_int_params": dataset.n_int,
        "num_ext_params": dataset.n_ext,
        "total_models": dataset.n_int * dataset.n_ext,
        "model_lists": [dataset.by_int(i) for i in range(dataset.n_int)],
    }
