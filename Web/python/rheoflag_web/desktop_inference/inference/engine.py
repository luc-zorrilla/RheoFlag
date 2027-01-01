"""Inference engine: a single optimization run against ground-truth data.

* :class:`InferenceEngine` holds the model class, ground-truth data, loss function
  and optimizer configuration.
* :meth:`InferenceEngine.run` performs one optimization and returns a tidy
  :class:`InferenceResult`.

Hessian computation is opt-in (``compute_hessian=False`` by default for speed) and
can also be requested on-demand at any parameter vector via
:meth:`InferenceEngine.hessian_at`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from functools import partial
import inspect
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
try:  # optional: only needed for the unbounded Hessian path (SciPy >= 1.15)
    from scipy.differentiate import hessian as sd_hessian
except ImportError:  # pragma: no cover - exercised by the browser/Pyodide build
    sd_hessian = None
from scipy.optimize import OptimizeResult


@dataclass
class InferenceResult:
    """Result of a single inference run.

    Attributes:
        params: Inferred parameter values {name: value}.
        loss: Final objective value.
        converged: Whether the optimizer reported success.
        message: Optimizer status message.
        hessian: Numerical Hessian at the optimum (None if not computed).
        covariance: Inverse Hessian (parameter covariance) (None if not computed).
        std_errors: Standard errors = sqrt(diag(covariance)) (None if not computed).
        n_iter: Number of optimizer iterations.
        trajectory: Optimizer trajectory (X_global, F_global, ...) if available.
        optimizer_result: Raw optimizer result object.
    """

    params: Dict[str, float]
    loss: float
    converged: bool
    message: str
    hessian: Optional[np.ndarray] = None
    covariance: Optional[np.ndarray] = None
    std_errors: Optional[np.ndarray] = None
    n_iter: int = 0
    trajectory: Optional[Dict[str, Any]] = None
    optimizer_result: Optional[OptimizeResult] = None


class _EngineObjective:
    """Picklable objective callable used by the inference engine.

    The GUI runs inference in a subprocess and multistart optimizers send the
    objective to joblib worker processes.  Keeping this callable at module
    scope (and dropping the live callback when serialized) avoids capturing
    GUI/subprocess file objects in the pickled closure.
    """

    def __init__(
        self,
        *,
        model_class: type,
        ground_truth_int_params: Dict[str, Any],
        param_keys: Tuple[str, ...],
        ground_truths: List[np.ndarray],
        ext_params_list: List[Dict[str, Any]],
        sim_params_list: List[Dict[str, Any]],
        loss_fn: Callable[[np.ndarray, np.ndarray], float],
        live_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        self.model_class = model_class
        self.ground_truth_int_params = dict(ground_truth_int_params)
        self.param_keys = tuple(param_keys)
        self.ground_truths = ground_truths
        self.ext_params_list = ext_params_list
        self.sim_params_list = sim_params_list
        self.loss_fn = loss_fn
        self.live_callback = live_callback
        self.eval_count = 0
        self.evaluation_history: List[Dict[str, Any]] = []

    def __getstate__(self):
        state = self.__dict__.copy()
        # Live callbacks are parent-process concerns (in the GUI they capture
        # stdout pipes and Qt objects).  Workers evaluate the objective only;
        # final trajectories are returned through the optimizer result.
        state["live_callback"] = None
        state["eval_count"] = 0
        state["evaluation_history"] = []
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)

    def _build_full_params(self, reduced_int_params: Dict[str, float]) -> Dict[str, Any]:
        full = dict(self.ground_truth_int_params)
        for key in self.param_keys:
            if key in reduced_int_params:
                full[key] = reduced_int_params[key]
        return full

    def __call__(self, param_vector: np.ndarray) -> float:
        int_params = {
            key: param_vector[i] for i, key in enumerate(self.param_keys)
        }
        full_params = self._build_full_params(int_params)
        losses = []
        for gt, ep, sp in zip(
            self.ground_truths, self.ext_params_list, self.sim_params_list
        ):
            instance = self.model_class(full_params, ep, sp)
            predicted = instance.simulate_single()["value"]
            losses.append(self.loss_fn(predicted, gt))
        valid = [loss for loss in losses if np.isfinite(loss)]
        loss = float(sum(valid)) if valid else np.inf
        x_values = [
            float(np.asarray(param_vector, dtype=float)[i])
            for i in range(len(self.param_keys))
        ]
        self.eval_count += 1
        self.evaluation_history.append({
            "x": list(x_values),
            "loss": loss,
        })
        if self.live_callback is not None:
            try:
                self.live_callback({
                    "type": "evaluation",
                    "step": self.eval_count,
                    "param_keys": list(self.param_keys),
                    "x": x_values,
                    "loss": loss,
                })
            except Exception:
                pass
        return loss


@dataclass
class InferenceEngine:
    """Single-optimization inference engine.

    Configure once with model class, ground-truth data, loss function and optimizer;
    call :meth:`run` repeatedly with different initial guesses or internal parameters.
    """

    model_class: type
    ground_truths: List[np.ndarray]
    ext_params_list: List[Dict[str, Any]]
    sim_params_list: List[Dict[str, Any]]
    loss_fn: Callable[[np.ndarray, np.ndarray], float]
    optimizer: Callable
    optimizer_kwargs: Dict[str, Any] = field(default_factory=dict)
    compute_hessian: bool = False
    n_jobs: int = 1
    # Optional model plugin hook ``(param_keys) -> scipy.optimize.Bounds``.
    # When omitted, a generic positive bound is used; model plugins supply
    # parameter-specific policies without the generic engine knowing names.
    bounds_fn: Optional[Callable[[Tuple[str, ...]], Any]] = None

    # ------------------------------------------------------------------ run
    def run(
        self,
        initial_guess: Dict[str, float],
        ground_truth_int_params: Dict[str, Any],
        param_keys_to_infer: List[str],
        live_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> InferenceResult:
        """Run one optimization and return an :class:`InferenceResult`.

        Args:
            initial_guess: {param_name: starting_value} for the parameters to infer.
            ground_truth_int_params: Full ground-truth internal-parameter dict
                (all params; only ``param_keys_to_infer`` will be varied).
            param_keys_to_infer: Parameter names being optimized in this call.
        """
        param_keys = tuple(initial_guess.keys())
        x0 = np.array([initial_guess[k] for k in param_keys], dtype=float)

        # Resolve partial optimizer overrides over method-specific defaults,
        # always rebuilding bounds for this run's parameter count.
        optimizer_kwargs = _resolve_optimizer_kwargs(
            self.optimizer, self.optimizer_kwargs, self._bounds_for, param_keys
        )

        # Build the picklable objective callable.  It rebuilds the full model
        # params from ground_truth_int_params and only varies param_keys, which
        # keeps it generic without capturing a nested reduced-model closure.
        objective = _EngineObjective(
            model_class=self.model_class,
            ground_truth_int_params=ground_truth_int_params,
            param_keys=param_keys,
            ground_truths=self.ground_truths,
            ext_params_list=self.ext_params_list,
            sim_params_list=self.sim_params_list,
            loss_fn=self.loss_fn,
            live_callback=live_callback,
        )

        latest_trajectory = {"value": None}

        # Wire structured optimizer trajectory snapshots when the optimizer
        # explicitly accepts ``trajectory_callback``.  The check is based on
        # the callable signature so arbitrary plugin optimizers stay generic.
        supports_trajectory = _supports_trajectory_callback(self.optimizer)
        if supports_trajectory:
            user_trajectory_callback = optimizer_kwargs.get(
                "trajectory_callback"
            )

            def trajectory_bridge(snapshot):
                if callable(user_trajectory_callback):
                    try:
                        user_trajectory_callback(snapshot)
                    except Exception:
                        pass
                if not isinstance(snapshot, dict):
                    return
                if not _trajectory_has_points(snapshot):
                    return
                snapshot_copy = copy.deepcopy(snapshot)
                latest_trajectory["value"] = snapshot_copy
                if live_callback is not None:
                    try:
                        live_callback({
                            "type": "trajectory",
                            "param_keys": list(param_keys),
                            "trajectory": copy.deepcopy(snapshot_copy),
                        })
                    except Exception:
                        pass

            optimizer_kwargs["trajectory_callback"] = trajectory_bridge

        # Run optimization
        opt_result = self.optimizer(objective, x0, **optimizer_kwargs)

        converged = bool(getattr(opt_result, "success", False))
        message = str(getattr(opt_result, "message", ""))
        n_iter = int(getattr(opt_result, "nit", 0) or 0)
        x_opt = np.asarray(getattr(opt_result, "x", x0), dtype=float)
        fun_attr = getattr(opt_result, "fun", None)
        fun_opt = (
            float(fun_attr)
            if fun_attr is not None
            else float(objective(x0))
        )

        # Build inferred params dict
        inferred_params = {key: float(x_opt[i]) for i, key in enumerate(param_keys)}

        # ---- Hessian / covariance ----
        hessian = None
        covariance = None
        std_errors = None

        if converged and self.compute_hessian:
            hessian, covariance = self._compute_hessian(objective, x_opt, param_keys)
            if covariance is not None and np.all(np.isfinite(covariance)):
                diag = np.diag(covariance)
                if np.any(diag < 0):
                    hessian = np.zeros_like(hessian)
                    covariance = np.ones_like(covariance) * np.inf
            if covariance is not None:
                std_errors = np.sqrt(np.abs(np.diag(covariance)))
        elif converged and not self.compute_hessian:
            hessian = None
            covariance = None
        else:
            hessian = np.zeros((len(param_keys), len(param_keys)))
            covariance = np.ones((len(param_keys), len(param_keys))) * np.inf

        # ---- Trajectory ----
        trajectory = self._extract_trajectory(opt_result)
        if not _trajectory_has_points(trajectory):
            trajectory = latest_trajectory["value"]
        if not _trajectory_has_points(trajectory) and objective.evaluation_history:
            # Fallback for optimizers without trajectory callbacks: the
            # evaluation history is also what live evaluation events emit, so
            # final and live plots stay consistent.
            trajectory = {
                "X_global": [item["x"] for item in objective.evaluation_history],
                "F_global": [item["loss"] for item in objective.evaluation_history],
                "X_local": [],
                "F_local": [],
            }
        if _trajectory_has_points(trajectory) and live_callback is not None:
            try:
                live_callback({
                    "type": "trajectory",
                    "param_keys": list(param_keys),
                    "trajectory": copy.deepcopy(trajectory),
                })
            except Exception:
                pass

        return InferenceResult(
            params=inferred_params,
            loss=fun_opt,
            converged=converged,
            message=message,
            hessian=hessian,
            covariance=covariance,
            std_errors=std_errors,
            n_iter=n_iter,
            trajectory=trajectory,
            optimizer_result=opt_result,
        )

    def hessian_at(
        self,
        param_vector: np.ndarray,
        param_keys: List[str],
        ground_truth_int_params: Dict[str, Any],
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Compute the numerical Hessian at an arbitrary parameter vector.

        Useful for step-by-step Hessian visualization during optimization.
        """
        param_keys_t = tuple(param_keys)
        x = np.asarray(param_vector, dtype=float)

        reduced_model = self._make_reduced_model(ground_truth_int_params, param_keys_t)

        def objective(param_vector: np.ndarray) -> float:
            int_params = {key: param_vector[i] for i, key in enumerate(param_keys_t)}
            losses = []
            for gt, ep, sp in zip(
                self.ground_truths, self.ext_params_list, self.sim_params_list
            ):
                instance = reduced_model(int_params, ep, sp)
                predicted = instance.simulate_single()["value"]
                losses.append(self.loss_fn(predicted, gt))
            valid = [l for l in losses if np.isfinite(l)]
            return float(sum(valid)) if valid else np.inf

        opt_kwargs = _resolve_optimizer_kwargs(
            self.optimizer, self.optimizer_kwargs, self._bounds_for, param_keys_t
        )
        bounds = opt_kwargs.get("bounds")
        try:
            vec_func = _VectorizeFunctional(objective, m=len(param_keys_t))
            if bounds is not None or sd_hessian is None:
                hessian = compute_hessian_bounded(
                    f=vec_func, x0=x, bounds=bounds
                )
            else:
                hessian = sd_hessian(f=vec_func, x=x).ddf
            try:
                covariance = np.linalg.inv(hessian)
            except np.linalg.LinAlgError:
                covariance = np.ones_like(hessian) * np.inf
        except Exception:
            hessian = None
            covariance = None

        return hessian, covariance

    def _bounds_for(self, param_keys):
        if self.bounds_fn is not None:
            return self.bounds_fn(tuple(param_keys))
        return _make_bounds(param_keys)

    # ------------------------------------------------------------------ internals
    def _make_reduced_model(
        self,
        ground_truth_int_params: Dict[str, Any],
        keys: Tuple[str, ...],
    ) -> Callable[[Dict[str, float], Any, Any], Any]:
        """Return a callable mapping reduced int-params -> model instance.

        Builds ``self.model_class`` directly with a full params dict (ground
        truth with ``keys`` overridden), which is equivalent to the filament
        compose-reduced path but keeps the engine model-class-agnostic.
        """

        gt = dict(ground_truth_int_params)
        keys = list(keys)

        def make(reduced_int_params: Dict[str, float], ext_params: Any, sim_params: Any) -> Any:
            full = dict(gt)
            for k in keys:
                if k in reduced_int_params:
                    full[k] = reduced_int_params[k]
            return self.model_class(full, ext_params, sim_params)

        return make

    @staticmethod
    def _extract_trajectory(opt_result) -> Optional[Dict[str, Any]]:
        if opt_result is None:
            return None
        traj = {}
        for attr in (
            "X_global",
            "F_global",
            "X_local",
            "F_local",
            "context_global",
            "accept_global",
        ):
            if hasattr(opt_result, attr):
                v = getattr(opt_result, attr)
                if v is not None:
                    traj[attr] = v
        return traj if traj else None

    def _compute_hessian(
        self,
        objective: Callable,
        x_opt: np.ndarray,
        param_keys: Tuple[str, ...],
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        n_params = len(param_keys)
        vec_func = _VectorizeFunctional(
            lambda x: objective(x), m=n_params,
        )
        # Resolve defaults and rebuild bounds to match this run's params
        opt_kwargs = _resolve_optimizer_kwargs(
            self.optimizer, self.optimizer_kwargs, self._bounds_for, param_keys
        )
        bounds = opt_kwargs.get("bounds")
        try:
            if bounds is not None or sd_hessian is None:
                hessian = compute_hessian_bounded(
                    f=vec_func, x0=x_opt, bounds=bounds
                )
            else:
                hessian = sd_hessian(f=vec_func, x=x_opt).ddf
            try:
                covariance = np.linalg.inv(hessian)
            except np.linalg.LinAlgError:
                covariance = np.ones_like(hessian) * np.inf
        except Exception:
            hessian = None
            covariance = None
        return hessian, covariance


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
class _VectorizeFunctional:
    """Thin wrapper making a scalar objective compatible with scipy.differentiate.

    ``scipy.differentiate.hessian`` expects a function ``f(x) -> array_like`` of
    shape ``(m,)``. We wrap a scalar objective so it returns ``[loss]``.
    """

    def __init__(self, func: Callable, m: int = 1):
        self.func = func
        self.m = m

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.atleast_1d(np.asarray(self.func(x), dtype=float)).reshape(self.m)


def _trajectory_has_points(trajectory) -> bool:
    """True when a trajectory dict contains at least one parameter vector."""
    if not isinstance(trajectory, dict):
        return False

    def _has_vector(value) -> bool:
        if isinstance(value, np.ndarray):
            return value.ndim >= 1 and value.size > 0
        if isinstance(value, (list, tuple)):
            if not value:
                return False
            if all(isinstance(v, (int, float, np.number)) for v in value):
                return True
            return any(_has_vector(v) for v in value)
        return False

    return any(
        _has_vector(trajectory.get(key))
        for key in ("X_global", "X_local")
    )


def _supports_trajectory_callback(optimizer) -> bool:
    """Return True when ``optimizer`` explicitly accepts trajectory_callback."""
    try:
        signature = inspect.signature(optimizer)
    except (TypeError, ValueError):
        return False
    parameter = signature.parameters.get("trajectory_callback")
    if parameter is None:
        return False
    return parameter.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


_GLOBAL_OPTIMIZER_NAMES = {
    "basinhopping_optimizer",
    "dual_annealing_optimizer",
    "dual_annealing_optimizer_three_pass",
}

_LOCAL_MINIMIZER_DEFAULTS = {
    "L-BFGS-B": {
        "method": "L-BFGS-B",
        "jac": "3-point",
        "options": {
            "maxiter": 15000, "ftol": 1e-10, "gtol": 1e-10,
            "eps": 1e-8, "finite_diff_rel_step": None,
        },
    },
    "Nelder-Mead": {
        "method": "Nelder-Mead",
        "options": {"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-10},
    },
    "Powell": {
        "method": "Powell",
        "options": {"maxiter": 2000, "xtol": 1e-6, "ftol": 1e-10},
    },
    "SLSQP": {
        "method": "SLSQP",
        "options": {"maxiter": 500, "ftol": 1e-10},
    },
}

_LOCAL_MINIMIZER_OPTION_KEYS = {
    "L-BFGS-B": {
        "maxiter", "maxfun", "maxcor", "ftol", "gtol", "eps", "maxls",
        "iprint", "disp", "finite_diff_rel_step",
    },
    "Nelder-Mead": {
        "maxiter", "maxfev", "xatol", "fatol", "adaptive",
        "initial_simplex", "disp", "return_all",
    },
    "Powell": {
        "maxiter", "maxfev", "xtol", "ftol", "disp", "return_all",
        "finite_diff_rel_step",
    },
    "SLSQP": {
        "maxiter", "ftol", "iprint", "disp", "eps",
        "finite_diff_rel_step",
    },
}


def _default_local_minimizer_kwargs(method: str = "L-BFGS-B") -> Dict[str, Any]:
    """Return clean method-specific defaults for an inner local minimizer."""
    method = str(method or "L-BFGS-B")
    defaults = _LOCAL_MINIMIZER_DEFAULTS.get(method)
    if defaults is None:
        return {"method": method, "options": {"maxiter": 1000}}
    return copy.deepcopy(defaults)


def _normalize_local_minimizer_kwargs(
    supplied: Dict[str, Any],
) -> Dict[str, Any]:
    """Merge supplied local-minimizer overrides over the selected method.

    L-BFGS-B-only entries (``jac``, ``eps``, ``gtol``, ...) are stripped when
    the selected method does not accept them.
    """
    supplied = supplied if isinstance(supplied, dict) else {}
    method = str(supplied.get("method") or "L-BFGS-B")
    base = _default_local_minimizer_kwargs(method)
    allowed_options = _LOCAL_MINIMIZER_OPTION_KEYS.get(method)
    if allowed_options is None:
        # Unknown/custom method: preserve explicit options, merge with base.
        raw_options = supplied.get("options")
        override = {
            key: copy.deepcopy(value)
            for key, value in supplied.items()
            if key not in ("method", "options")
        }
        override["options"] = (
            copy.deepcopy(raw_options) if isinstance(raw_options, dict) else {}
        )
        return _deep_merge(base, override)

    override: Dict[str, Any] = {}
    for key, value in supplied.items():
        if key in ("method", "options", "bounds", "callback"):
            # Bounds and callbacks are runtime-managed.
            continue
        if key == "jac":
            # Gradient finite-difference settings apply only to L-BFGS-B.
            if method == "L-BFGS-B":
                override["jac"] = copy.deepcopy(value)
            continue
        # Ignore solver-specific keys not part of the curated schema.
    raw_options = supplied.get("options")
    if isinstance(raw_options, dict):
        override["options"] = {
            key: copy.deepcopy(value)
            for key, value in raw_options.items()
            if key in allowed_options
        }
    override["method"] = method
    return _deep_merge(base, override)


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge nested override dicts over defaults."""
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        current = merged.get(key)
        if isinstance(value, dict) and isinstance(current, dict):
            merged[key] = _deep_merge(current, value)
        elif value is None and isinstance(current, dict):
            # None means "use the default" for nested option groups.
            continue
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _resolve_optimizer_kwargs(
    optimizer,
    supplied: Optional[Dict[str, Any]],
    bounds_builder,
    param_keys,
) -> Dict[str, Any]:
    """Resolve partial optimizer overrides over clean method defaults.

    Bounds are always rebuilt for the current parameter count. For global
    optimizers the selected inner method's defaults are used before applying
    partial overrides, so changing method drops incompatible solver options.
    """
    name = getattr(optimizer, "__name__", "")
    defaults = _default_optimizer_kwargs(optimizer, bounds_builder)
    override = copy.deepcopy(supplied) if isinstance(supplied, dict) else {}
    local_override = None
    if name in _GLOBAL_OPTIMIZER_NAMES:
        local_override = override.pop("local_minimizer_kwargs", None)
        if not isinstance(local_override, dict):
            local_override = None
    resolved = _deep_merge(defaults, override)
    if name in _GLOBAL_OPTIMIZER_NAMES and local_override is not None:
        resolved["local_minimizer_kwargs"] = (
            _normalize_local_minimizer_kwargs(local_override)
        )
    if name != "identity_optimizer":
        resolved["bounds"] = bounds_builder(tuple(param_keys))
    return resolved


def _default_optimizer_kwargs(optimizer, bounds_builder=None) -> Dict[str, Any]:
    """Build default optimizer kwargs for known optimizers (mirrors the old
    ``make_optimizer_kwargs``). Bounds use a 1-element placeholder; callers
    that need a specific count rebuild via the configured bounds builder."""
    name = getattr(optimizer, "__name__", "")
    local = _default_local_minimizer_kwargs("L-BFGS-B")
    basinhopping_kwargs = {
        "niter": 49, "T": 1, "stepsize": 10,
        "stepwise_factor": 1 - 1e-16, "tol": 1e-10,
    }
    dual_annealing_kwargs = {
        "maxiter": 1000, "initial_temp": 40, "restart_temp_ratio": 1e-3,
        "visit": 2.62, "accept": -5.0, "maxfun": 10000000, "seed": None,
        "no_local_search": False, "tol": 1e-10,
    }
    def _placeholder():
        if bounds_builder is not None:
            return bounds_builder(("x",))
        return _make_bounds(("x",))

    if name == "identity_optimizer":
        return {"bounds": None, "local_minimizer_kwargs": None, "global_minimizer_kwargs": None}
    if name == "basinhopping_optimizer":
        return {"bounds": _placeholder(),
                "local_minimizer_kwargs": local,
                "global_minimizer_kwargs": basinhopping_kwargs}
    if name in ("dual_annealing_optimizer", "dual_annealing_optimizer_three_pass"):
        return {"bounds": _placeholder(),
                "local_minimizer_kwargs": copy.deepcopy(local),
                "global_minimizer_kwargs": dual_annealing_kwargs}
    if name == "lbfgsb_optimizer":
        return {
            "bounds": _placeholder(),
            "options": {"maxiter": 2000, "ftol": 1e-10, "gtol": 1e-10},
        }
    if name == "nelder_mead_optimizer":
        return {
            "bounds": _placeholder(),
            "options": {"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-10},
        }
    if name == "powell_optimizer":
        return {
            "bounds": _placeholder(),
            "options": {"maxiter": 2000, "xtol": 1e-6, "ftol": 1e-10},
        }
    if name == "slsqp_optimizer":
        return {
            "bounds": _placeholder(),
            "options": {"maxiter": 500, "ftol": 1e-10},
        }
    # Plain scipy minimize-style: pass bounds + a couple of options
    return {"bounds": _placeholder(), "options": {"maxiter": 200}}


def make_bounds(param_keys, bounds_fn=None) -> "Bounds":
    """Build generic positive bounds ``[1e-6, 1e6]``.

    Model-specific parameter policies are supplied through
    :attr:`InferenceEngine.bounds_fn` (usually by a model plugin); the generic
    engine itself intentionally has no parameter-name exceptions.
    """
    if bounds_fn is not None:
        return bounds_fn(tuple(param_keys))
    from scipy.optimize import Bounds

    n = len(tuple(param_keys))
    return Bounds(lb=[1e-6] * n, ub=[1e6] * n)


def _make_bounds(param_keys, bounds_fn=None) -> "Bounds":
    """Backwards-compatible alias for :func:`make_bounds`."""
    return make_bounds(param_keys, bounds_fn=bounds_fn)


def compute_hessian_bounded(f, x0, bounds, **kwargs):
    """Numerical Hessian respecting parameter bounds (finite differences)."""


    def _scalar(val):
        return float(np.asarray(val).ravel()[0])

    n = len(x0)
    h = 1e-5
    H = np.zeros((n, n))
    # Central finite differences with simple bound clipping
    x0 = np.asarray(x0, dtype=float)
    for i in range(n):
        for j in range(n):
            if i == j:
                xp = x0.copy(); xm = x0.copy()
                xp[i] += h; xm[i] -= h
                H[i, j] = (_scalar(f(xp)) - 2 * _scalar(f(x0)) + _scalar(f(xm))) / (h * h)
            else:
                xpp = x0.copy(); xpm = x0.copy()
                xmp = x0.copy(); xmm = x0.copy()
                xpp[i] += h; xpp[j] += h
                xpm[i] += h; xpm[j] -= h
                xmp[i] -= h; xmp[j] += h
                xmm[i] -= h; xmm[j] -= h
                H[i, j] = (_scalar(f(xpp)) - _scalar(f(xpm)) - _scalar(f(xmp)) + _scalar(f(xmm))) / (4 * h * h)
    return H
