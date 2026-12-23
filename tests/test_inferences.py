"""Tests ported from Inferences.py __main__ block."""
import numpy as np
from rheoflag.models import SimpleModel
from rheoflag.inference.core import Inference, InferencePipeline, PipelinePass


def simple_loss_fn(predicted, ground_truth):
    return np.mean((predicted - ground_truth) ** 2)


def test_simple_inference():
    ground_truth = np.array([15.0])
    inference = Inference(
        model_class=SimpleModel,
        ground_truths=[ground_truth],
        loss_fn=simple_loss_fn,
        ext_params_list=[3],
        sim_params_list=[None],
        optimizer=__import__("scipy.optimize", fromlist=["minimize"]).minimize,
        optimizer_kwargs=None,
    )
    result = inference.infer({'int_params': 1.0})
    assert result.success
    assert abs(result.params['int_params'] - 5.0) < 0.01
    print("OK simple_inference")


if __name__ == "__main__":
    test_simple_inference()
    print("ALL INFERENCE TESTS PASSED")
