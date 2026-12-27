"""Tests for the new inference pass / hessian features."""
import numpy as np
import pytest
from scipy.optimize import Bounds, OptimizeResult, minimize

from models.core import Model, SimpleModel
from inference.engine import InferenceEngine, InferenceResult
from inference.passes import (
    PassSpec,
    elastic_viscous_passes,
    run_passes,
    single_pass,
)
from inference.optimizers import (
    basinhopping_optimizer,
    dual_annealing_optimizer,
    identity_optimizer,
    lbfgsb_optimizer,
    nelder_mead_optimizer,
    powell_optimizer,
    slsqp_optimizer,
)


def _mse(predicted, ground_truth):
    return float(np.mean((np.asarray(predicted).ravel() - np.asarray(ground_truth).ravel()) ** 2))


def test_single_pass_basic():
    gt = np.array([15.0])
    engine = InferenceEngine(
        model_class=SimpleModel,
        ground_truths=[gt],
        loss_fn=_mse,
        ext_params_list=[3],
        sim_params_list=[None],
        optimizer=minimize,
        optimizer_kwargs=None,
        compute_hessian=True,
    )
    res = engine.run(
        initial_guess={"int_params": 1.0},
        ground_truth_int_params={"int_params": 15.0},
        param_keys_to_infer=["int_params"],
    )
    assert res.converged
    assert abs(res.params["int_params"] - 5.0) < 0.01
    assert res.hessian is not None
    assert res.trajectory is None or isinstance(res.trajectory, dict)
    print("OK single_pass_basic")


def test_compute_hessian_false():
    gt = np.array([15.0])
    engine = InferenceEngine(
        model_class=SimpleModel,
        ground_truths=[gt],
        loss_fn=_mse,
        ext_params_list=[3],
        sim_params_list=[None],
        optimizer=minimize,
        optimizer_kwargs=None,
        compute_hessian=False,
    )
    res = engine.run(
        initial_guess={"int_params": 1.0},
        ground_truth_int_params={"int_params": 15.0},
        param_keys_to_infer=["int_params"],
    )
    assert res.converged
    assert res.hessian is None
    assert res.covariance is None
    print("OK compute_hessian_false")


def test_hessian_at():
    gt = np.array([15.0])
    engine = InferenceEngine(
        model_class=SimpleModel,
        ground_truths=[gt],
        loss_fn=_mse,
        ext_params_list=[3],
        sim_params_list=[None],
        optimizer=minimize,
        optimizer_kwargs=None,
        compute_hessian=True,
    )
    h, c = engine.hessian_at(np.array([3.0]), ["int_params"], {"int_params": 15.0})
    assert h is not None
    assert h.shape == (1, 1)
    print("OK hessian_at")


def test_passspec_fixed_params():
    ps = PassSpec(name="Elastic", params=["Sp4"], data_filter=None, fixed_params={"tau_b": 0.0})
    assert ps.fixed_params == {"tau_b": 0.0}
    passes = elastic_viscous_passes(["Sp4"], ["tau_b"])
    assert len(passes) == 2
    assert passes[0].fixed_params == {"tau_b": 0.0}
    sp = single_pass(["Sp4", "tau_b"])
    assert len(sp) == 1
    assert sp[0].params == ["Sp4", "tau_b"]
    print("OK passspec_fixed_params")



class _RecordingEngine:
    """Minimal engine double that records each pass's fixed context."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []
        self.ground_truths = []
        self.ext_params_list = []
        self.sim_params_list = []

    def run(self, initial_guess, ground_truth_int_params,
            param_keys_to_infer, live_callback=None):
        call_index = len(self.calls)
        self.calls.append({
            "initial_guess": dict(initial_guess),
            "ground_truth_int_params": dict(ground_truth_int_params),
            "param_keys_to_infer": list(param_keys_to_infer),
            "ground_truths": list(self.ground_truths),
            "ext_params_list": list(self.ext_params_list),
            "sim_params_list": list(self.sim_params_list),
        })
        return InferenceResult(
            params=dict(self.outputs[call_index]),
            loss=0.0,
            converged=True,
            message="",
        )


def test_run_passes_chains_inferred_params_as_fixed_context():
    from types import SimpleNamespace

    entries = [SimpleNamespace(
        ground_truth=np.array([1.0]),
        ext_params={"w0": 0.0},
        sim_params={},
    )]
    engine = _RecordingEngine([
        {"a": 2.0},
        {"c": 3.0},
        {"a": 4.0},
    ])
    specs = [
        PassSpec(
            name="Elastic",
            params=["a"],
            fixed_params={"b": 0.0},
        ),
        PassSpec(
            name="Coupled",
            params=["c"],
            fixed_params={"a": 9.0},
        ),
        PassSpec(name="Followup", params=["a"]),
    ]
    results = run_passes(
        engine,
        entries,
        specs,
        initial_guess={"a": 1.0, "c": 2.0},
        ground_truth_int_params={"a": 0.0, "b": 5.0, "c": 7.0},
    )

    assert [r.params for r in results] == [
        {"a": 2.0}, {"c": 3.0}, {"a": 4.0},
    ]
    # Pass 1 sees its own fixed override.
    assert engine.calls[0]["ground_truth_int_params"] == {
        "a": 0.0, "b": 0.0, "c": 7.0,
    }
    # Pass 2 inherits pass 1's inferred a, keeps original b (pass-1 fixed
    # value did not leak), and applies its own explicit fixed override for a.
    assert engine.calls[1]["ground_truth_int_params"] == {
        "a": 9.0, "b": 5.0, "c": 7.0,
    }
    # Pass 3 sees pass 2's inferred c and pass 1's inferred a again; pass 2's
    # explicit fixed a override stayed local to pass 2.
    assert engine.calls[2]["ground_truth_int_params"] == {
        "a": 2.0, "b": 5.0, "c": 3.0,
    }

def test_trajectory_basinhopping():
    gt = np.array([15.0])
    engine = InferenceEngine(
        model_class=SimpleModel,
        ground_truths=[gt],
        loss_fn=_mse,
        ext_params_list=[3],
        sim_params_list=[None],
        optimizer=basinhopping_optimizer,
        optimizer_kwargs={
            "bounds": Bounds(lb=[0], ub=[10]),
            "local_minimizer_kwargs": None,
            "global_minimizer_kwargs": {"niter": 2, "stepsize": 1, "T": 1, "tol": 1e-8, "stepwise_factor": 1 - 1e-16},
        },
        compute_hessian=False,
    )
    res = engine.run(
        initial_guess={"int_params": 1.0},
        ground_truth_int_params={"int_params": 15.0},
        param_keys_to_infer=["int_params"],
    )
    assert res.trajectory is not None
    assert "X_global" in res.trajectory
    print("OK trajectory_basinhopping")


def _plain_trajectory(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {k: _plain_trajectory(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_trajectory(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


@pytest.mark.parametrize(
    "optimizer",
    [
        lbfgsb_optimizer,
        nelder_mead_optimizer,
        powell_optimizer,
        slsqp_optimizer,
    ],
)
def test_local_optimizers_emit_cumulative_trajectory_matching_final(optimizer):
    live = []
    engine = InferenceEngine(
        model_class=SimpleModel,
        ground_truths=[np.array([15.0])],
        loss_fn=_mse,
        ext_params_list=[3],
        sim_params_list=[None],
        optimizer=optimizer,
        optimizer_kwargs=None,
        compute_hessian=False,
    )
    res = engine.run(
        initial_guess={"int_params": 1.0},
        ground_truth_int_params={"int_params": 15.0},
        param_keys_to_infer=["int_params"],
        live_callback=live.append,
    )

    assert res.converged
    assert res.params["int_params"] == pytest.approx(5.0, abs=1e-3)
    trajectory_events = [e for e in live if e["type"] == "trajectory"]
    assert trajectory_events
    assert all(e["param_keys"] == ["int_params"] for e in trajectory_events)
    lengths = [
        len(e["trajectory"]["X_local"]) for e in trajectory_events
    ]
    assert lengths == sorted(lengths)
    assert res.trajectory is not None
    assert res.trajectory["X_local"]
    assert res.trajectory["F_local"]
    np.testing.assert_allclose(
        res.trajectory["X_local"][0], [1.0]
    )
    assert len(res.trajectory["X_local"]) == lengths[-1]
    # The final trajectory event is the authoritative engine result.
    assert _plain_trajectory(
        trajectory_events[-1]["trajectory"]
    ) == _plain_trajectory(res.trajectory)


def test_engine_fallback_trajectory_matches_live_evaluations():
    live = []
    engine = InferenceEngine(
        model_class=SimpleModel,
        ground_truths=[np.array([15.0])],
        loss_fn=_mse,
        ext_params_list=[3],
        sim_params_list=[None],
        optimizer=minimize,
        optimizer_kwargs=None,
        compute_hessian=False,
    )
    res = engine.run(
        initial_guess={"int_params": 1.0},
        ground_truth_int_params={"int_params": 15.0},
        param_keys_to_infer=["int_params"],
        live_callback=live.append,
    )

    assert res.converged
    evaluations = [e for e in live if e["type"] == "evaluation"]
    assert evaluations
    # Plain scipy minimize does not accept trajectory_callback, so the final
    # trajectory is built from the same evaluations streamed live.
    assert res.trajectory == {
        "X_global": [e["x"] for e in evaluations],
        "F_global": [e["loss"] for e in evaluations],
        "X_local": [],
        "F_local": [],
    }
    trajectory_events = [e for e in live if e["type"] == "trajectory"]
    assert len(trajectory_events) == 1
    assert trajectory_events[0]["trajectory"] == res.trajectory


def test_engine_does_not_inject_trajectory_callback_into_kwargs_only_optimizer():
    received_kwargs = []

    def kwargs_only_optimizer(objective, x0, **kwargs):
        received_kwargs.append(dict(kwargs))
        loss = objective(x0)
        return OptimizeResult(
            x=np.asarray(x0, dtype=float),
            fun=float(loss),
            success=True,
            message="ok",
            nit=1,
        )

    live = []
    engine = InferenceEngine(
        model_class=SimpleModel,
        ground_truths=[np.array([15.0])],
        loss_fn=_mse,
        ext_params_list=[3],
        sim_params_list=[None],
        optimizer=kwargs_only_optimizer,
        optimizer_kwargs=None,
        compute_hessian=False,
    )
    res = engine.run(
        initial_guess={"int_params": 1.0},
        ground_truth_int_params={"int_params": 15.0},
        param_keys_to_infer=["int_params"],
        live_callback=live.append,
    )

    assert received_kwargs
    assert "trajectory_callback" not in received_kwargs[0]
    trajectory_events = [e for e in live if e["type"] == "trajectory"]
    assert len(trajectory_events) == 1
    assert trajectory_events[0]["trajectory"] == res.trajectory
    assert res.trajectory["X_global"] == [[1.0]]


def test_engine_ignores_empty_trajectory_snapshots():
    def sparse_optimizer(
        objective, x0, bounds=None, options=None, trajectory_callback=None
    ):
        loss = objective(x0)
        if trajectory_callback is not None:
            trajectory_callback({
                "X_local": [],
                "F_local": [],
                "X_global": [],
                "F_global": [],
            })
        return OptimizeResult(
            x=np.asarray(x0, dtype=float),
            fun=float(loss),
            success=True,
            message="ok",
            nit=1,
        )

    live = []
    engine = InferenceEngine(
        model_class=SimpleModel,
        ground_truths=[np.array([15.0])],
        loss_fn=_mse,
        ext_params_list=[3],
        sim_params_list=[None],
        optimizer=sparse_optimizer,
        optimizer_kwargs=None,
        compute_hessian=False,
    )
    res = engine.run(
        initial_guess={"int_params": 1.0},
        ground_truth_int_params={"int_params": 15.0},
        param_keys_to_infer=["int_params"],
        live_callback=live.append,
    )

    trajectory_events = [e for e in live if e["type"] == "trajectory"]
    # The empty live snapshot is suppressed; only the fallback final trajectory
    # event is forwarded.
    assert len(trajectory_events) == 1
    assert trajectory_events[0]["trajectory"] == res.trajectory
    assert res.trajectory["X_global"] == [[1.0]]


def test_default_loss_fn_is_energy_normalized():
    from inference.workflow import _default_loss_fn

    gt = np.array([2.0, -1.0])
    assert _default_loss_fn(gt, gt) == 0.0
    assert _default_loss_fn(gt * 0.5, gt) == pytest.approx(0.25)
    assert _default_loss_fn(gt * 3.0, gt) == pytest.approx(4.0)
    # A tiny trace amplitude keeps the same normalized mismatch curvature.
    tiny = gt * 1e-4
    assert _default_loss_fn(tiny * 0.5, tiny) == pytest.approx(0.25)
    assert _default_loss_fn(np.ones_like(gt), np.zeros_like(gt)) == (
        pytest.approx(1.0)
    )


def test_default_optimizer_kwargs_tighten_tolerances():
    from inference.engine import _default_optimizer_kwargs

    for optimizer in (basinhopping_optimizer, dual_annealing_optimizer):
        kwargs = _default_optimizer_kwargs(optimizer)
        local_options = kwargs["local_minimizer_kwargs"]["options"]
        assert local_options["ftol"] == 1e-10
        assert local_options["gtol"] == 1e-10
        assert kwargs["global_minimizer_kwargs"]["tol"] == 1e-10
    local_keys = {
        lbfgsb_optimizer: ("ftol", "gtol"),
        nelder_mead_optimizer: ("fatol",),
        powell_optimizer: ("ftol",),
        slsqp_optimizer: ("ftol",),
    }
    for optimizer, keys in local_keys.items():
        options = _default_optimizer_kwargs(optimizer)["options"]
        for key in keys:
            assert options[key] == 1e-10


def test_optimizer_wrappers_tighten_tolerances_by_default(monkeypatch):
    import inference.optimizers as optimizers

    captured = {}

    def fake_minimize(**kwargs):
        captured.clear()
        captured.update(kwargs)
        return OptimizeResult(
            x=np.asarray(kwargs["x0"], dtype=float),
            fun=0.0,
            success=True,
            message="ok",
            nit=0,
        )

    def fake_basinhopping(**kwargs):
        captured.clear()
        captured.update(kwargs)
        return OptimizeResult(
            x=np.asarray(kwargs["x0"], dtype=float),
            fun=0.0,
            success=True,
            message="ok",
            nit=0,
        )

    monkeypatch.setattr(optimizers, "minimize", fake_minimize)
    monkeypatch.setattr(optimizers, "basinhopping", fake_basinhopping)
    bounds = Bounds([0.0], [2.0])
    objective = lambda x: 0.0
    local_keys = {
        optimizers.lbfgsb_optimizer: ("ftol", "gtol"),
        optimizers.nelder_mead_optimizer: ("fatol",),
        optimizers.powell_optimizer: ("ftol",),
        optimizers.slsqp_optimizer: ("ftol",),
    }
    for wrapper, keys in local_keys.items():
        wrapper(objective, [1.0], bounds=bounds)
        for key in keys:
            assert captured["options"][key] == 1e-10

    optimizers.basinhopping_optimizer(
        objective, [1.0], bounds=bounds
    )
    local_options = captured["minimizer_kwargs"]["options"]
    assert local_options["ftol"] == 1e-10
    assert local_options["gtol"] == 1e-10
    global_callback = captured["callback"]
    assert not global_callback([1.0], 5e-9, True)
    assert global_callback([1.0], 1e-11, True) is True


@pytest.mark.parametrize(
    "optimizer", [lbfgsb_optimizer, basinhopping_optimizer]
)
def test_tau_b_inference_from_zero_converges_for_tiny_traces(optimizer):
    from inference.workflow import _default_loss_fn

    class _TinyTauModel(Model):
        def simulate_single(self):
            return {
                "value": np.array([
                    self.int_params["tau_b"] * self.ext_params
                ])
            }

    amplitude = 1e-4
    engine = InferenceEngine(
        model_class=_TinyTauModel,
        ground_truths=[np.array([amplitude])],
        loss_fn=_default_loss_fn,
        ext_params_list=[amplitude],
        sim_params_list=[None],
        optimizer=optimizer,
        optimizer_kwargs=None,
        compute_hessian=False,
        bounds_fn=lambda keys: Bounds(
            lb=[1e-6] * len(keys), ub=[1e6] * len(keys)
        ),
    )
    res = engine.run(
        initial_guess={"tau_b": 0.0},
        ground_truth_int_params={"tau_b": 1.0},
        param_keys_to_infer=["tau_b"],
    )
    assert res.converged
    assert res.params["tau_b"] == pytest.approx(1.0, abs=1e-3)


def test_resolve_optimizer_kwargs_deep_merges_and_sanitizes_local_methods():
    import copy

    from inference.engine import _resolve_optimizer_kwargs

    def bounds_for(keys):
        n = len(keys)
        return Bounds(lb=[0.0] * n, ub=[10.0] * n)

    supplied = {"global_minimizer_kwargs": {"niter": 123}}
    resolved = _resolve_optimizer_kwargs(
        basinhopping_optimizer, supplied, bounds_for, ("a", "b")
    )
    assert resolved["global_minimizer_kwargs"]["niter"] == 123
    assert resolved["global_minimizer_kwargs"]["T"] == 1
    assert resolved["global_minimizer_kwargs"]["tol"] == 1e-10
    assert resolved["local_minimizer_kwargs"]["method"] == "L-BFGS-B"
    assert resolved["local_minimizer_kwargs"]["jac"] == "3-point"
    np.testing.assert_allclose(resolved["bounds"].lb, [0.0, 0.0])
    np.testing.assert_allclose(resolved["bounds"].ub, [10.0, 10.0])
    assert supplied == {"global_minimizer_kwargs": {"niter": 123}}

    local_supplied = {
        "local_minimizer_kwargs": {
            "method": "Nelder-Mead",
            "jac": "3-point",
            "options": {
                "maxiter": 222,
                "xatol": 1e-5,
                "ftol": 1e-7,
                "gtol": 1e-9,
                "eps": 1e-8,
                "finite_diff_rel_step": None,
            },
        }
    }
    local_copy = copy.deepcopy(local_supplied)
    resolved = _resolve_optimizer_kwargs(
        basinhopping_optimizer, local_supplied, bounds_for, ("a",)
    )
    local = resolved["local_minimizer_kwargs"]
    assert local["method"] == "Nelder-Mead"
    assert "jac" not in local
    assert local["options"] == {
        "maxiter": 222,
        "xatol": 1e-5,
        "fatol": 1e-10,
    }
    assert local_supplied == local_copy

    resolved = _resolve_optimizer_kwargs(
        dual_annealing_optimizer,
        {
            "local_minimizer_kwargs": {
                "method": "Powell",
                "jac": "3-point",
                "options": {
                    "maxiter": 55,
                    "ftol": 1e-7,
                    "gtol": 1e-9,
                    "eps": 1e-8,
                },
            }
        },
        bounds_for,
        ("a",),
    )
    local = resolved["local_minimizer_kwargs"]
    assert local["method"] == "Powell"
    assert "jac" not in local
    assert local["options"] == {
        "maxiter": 55,
        "xtol": 1e-6,
        "ftol": 1e-7,
    }

    resolved = _resolve_optimizer_kwargs(
        lbfgsb_optimizer,
        {"options": {"maxiter": 333}},
        bounds_for,
        ("a",),
    )
    assert resolved["options"] == {
        "maxiter": 333,
        "ftol": 1e-10,
        "gtol": 1e-10,
    }


def test_engine_applies_partial_local_method_override():
    engine = InferenceEngine(
        model_class=SimpleModel,
        ground_truths=[np.array([15.0])],
        loss_fn=_mse,
        ext_params_list=[3],
        sim_params_list=[None],
        optimizer=basinhopping_optimizer,
        optimizer_kwargs={
            "global_minimizer_kwargs": {"niter": 2},
            "local_minimizer_kwargs": {
                "method": "Nelder-Mead",
                "jac": "3-point",
                "options": {"ftol": 1e-7},
            },
        },
        compute_hessian=False,
    )
    res = engine.run(
        initial_guess={"int_params": 1.0},
        ground_truth_int_params={"int_params": 15.0},
        param_keys_to_infer=["int_params"],
    )
    assert res.converged
    assert res.params["int_params"] == pytest.approx(5.0, abs=1e-3)


if __name__ == "__main__":
    test_single_pass_basic()
    test_compute_hessian_false()
    test_hessian_at()
    test_passspec_fixed_params()
    test_run_passes_chains_inferred_params_as_fixed_context()
    test_trajectory_basinhopping()
    print("ALL INFERENCE PASS TESTS PASSED")