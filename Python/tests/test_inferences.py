"""Tests ported from Inferences.py __main__ block."""
import numpy as np
from scipy.optimize import minimize

from models.core import SimpleModel
from inference.engine import InferenceEngine


def simple_loss_fn(predicted, ground_truth):
    return np.mean((predicted - ground_truth) ** 2)


def test_simple_inference():
    ground_truth = np.array([15.0])
    engine = InferenceEngine(
        model_class=SimpleModel,
        ground_truths=[ground_truth],
        loss_fn=simple_loss_fn,
        ext_params_list=[3],
        sim_params_list=[None],
        optimizer=minimize,
        optimizer_kwargs=None,
    )
    result = engine.run(
        initial_guess={"int_params": 1.0},
        ground_truth_int_params={"int_params": 15.0},
        param_keys_to_infer=["int_params"],
    )
    assert result.converged
    assert abs(result.params["int_params"] - 5.0) < 0.01
    print("OK simple_inference")


if __name__ == "__main__":
    test_simple_inference()
    print("ALL INFERENCE TESTS PASSED")
