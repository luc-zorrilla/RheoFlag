"""Tests ported from Models.py __main__ block."""
from rheoflag.models import SquareModel


def double_x(int_params, ext_params, sim_params):
    new_params = int_params.copy()
    new_params['x'] *= 2
    return new_params


def test_nested_compositions():
    SquareModel_Double = SquareModel.compose(compose_int_params=double_x)
    SquareModel_Double_Double = SquareModel_Double.compose(compose_int_params=double_x)
    model = SquareModel_Double_Double(int_params={'x': 1}, ext_params=None, sim_params=None)
    result = model.simulate_single()
    assert result['value'] == 16
    assert model.int_params['x'] == 1
    print("OK")


if __name__ == "__main__":
    test_nested_compositions()
    print("ALL MODEL TESTS PASSED")
