"""Tests for the new inference pass / hessian features."""
import numpy as np
from scipy.optimize import Bounds, minimize

from models.core import SimpleModel
from inference.engine import InferenceEngine
from inference.passes import PassSpec, elastic_viscous_passes, single_pass
from inference.optimizers import identity_optimizer, basinhopping_optimizer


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


if __name__ == "__main__":
    test_single_pass_basic()
    test_compute_hessian_false()
    test_hessian_at()
    test_passspec_fixed_params()
    test_trajectory_basinhopping()
    print("ALL INFERENCE PASS TESTS PASSED")
