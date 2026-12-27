"""Qt-free checks for batch conditions, static/dynamic routing and joint inference."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import minimize

from forward.simulation import (
    GroundTruthDataset,
    GroundTruthEntry,
    resolve_simulation_conditions,
    simulate_grid,
)
from inference.passes import (
    PassSpec,
    _filter_entries,
    elastic_viscous_passes,
    single_pass,
)
from inference.workflow import infer_grid
from model_plugins.filament.adapter import default_adapter
from models.core import SimpleModel


def test_adapter_sim_params_for_condition_static_dynamic_and_validation():
    adapter = default_adapter()
    spec = {
        "T_min": 10.0,
        "T_max": 20.0,
        "N_T": 11,
        "T_sim_max": 25.0,
    }
    static = adapter.sim_params_for_condition(0.0, spec)
    assert static["method"] == "hybr"
    assert static["T_sim_max"] == pytest.approx(25.0)

    dynamic = adapter.sim_params_for_condition(2.0, spec)
    assert dynamic["method"] == "BDF"
    assert dynamic["T_span"] == (10.0, 20.0)
    assert dynamic["T_sim_max"] == pytest.approx(25.0)
    np.testing.assert_allclose(
        dynamic["T_eval"], np.linspace(10.0, 20.0, 11)
    )

    with pytest.raises(ValueError):
        adapter.sim_params_for_condition(-1.0, spec)
    with pytest.raises(ValueError):
        adapter.sim_params_for_condition(
            1.0, {"T_min": 5.0, "T_max": 5.0, "N_T": 11, "T_sim_max": 20.0}
        )
    with pytest.raises(ValueError):
        adapter.sim_params_for_condition(
            1.0, {"T_min": 0.0, "T_max": 5.0, "N_T": 1, "T_sim_max": 20.0}
        )


def test_adapter_build_int_params_synthesizes_and_validates_x0():
    adapter = default_adapter()
    base = {
        "N": 2,
        "Sp4": 1.0,
        "k0": 1e13,
        "Beta": 0.0,
        "tau_b": 0.0,
        "tau_s": 0.0,
        "gamma": 2.0,
    }
    straight = adapter.build_int_params(base, initial_kind="Straight")
    assert straight["X_0"].shape == (4,)
    np.testing.assert_allclose(straight["X_0"], np.zeros(4))

    bent = adapter.build_int_params(base, initial_kind="Proximal bend")
    assert bent["X_0"].shape == (4,)
    assert np.any(bent["X_0"] != 0.0)

    explicit_x0 = np.arange(4, dtype=float)
    explicit = adapter.build_int_params(
        {**base, "X_0": explicit_x0}, initial_kind="Straight"
    )
    np.testing.assert_allclose(explicit["X_0"], explicit_x0)


def _base_ext():
    return {"Lambdas": None, "Zetas": None}


def test_resolve_simulation_conditions_modes_combination_and_validation():
    adapter = default_adapter()
    psi = 0.5 * math.pi
    ext_ranges = {"A": [1e-3], "w0": [0.0, 1.0], "psi": [psi]}
    sim_ranges = {
        "T_min": [0.0],
        "T_max": [10.0],
        "N_T": [200],
        "T_sim_max": [20.0],
    }
    ext, sim = resolve_simulation_conditions(
        adapter,
        ext_batch_mode="product",
        ext_param_ranges=ext_ranges,
        base_ext_params=_base_ext(),
        sim_batch_mode="product",
        sim_param_ranges=sim_ranges,
        combine_mode="cross_product",
        t_sim_max=20.0,
    )
    assert len(ext) == len(sim) == 2
    assert [row["w0"] for row in ext] == [0.0, 1.0]
    assert sim[0]["method"] == "hybr"
    assert sim[1]["method"] == "BDF"
    assert sim[1]["T_span"] == (0.0, 10.0)
    assert len(sim[1]["T_eval"]) == 200
    assert sim[1]["T_sim_max"] == pytest.approx(20.0)

    # Cross-product order is external-major and static/dynamic is per paired w0.
    sim_cross_ranges = {
        "T_min": [0.0],
        "T_max": [10.0, 20.0],
        "N_T": [5],
        "T_sim_max": [20.0],
    }
    ext2, sim2 = resolve_simulation_conditions(
        adapter,
        ext_batch_mode="product",
        ext_param_ranges={"A": [1e-3], "w0": [0.0, 1.0], "psi": [psi]},
        base_ext_params=_base_ext(),
        sim_batch_mode="product",
        sim_param_ranges=sim_cross_ranges,
        combine_mode="cross_product",
        t_sim_max=20.0,
    )
    assert len(ext2) == len(sim2) == 4
    assert [row["w0"] for row in ext2] == [0.0, 0.0, 1.0, 1.0]
    assert [row["method"] for row in sim2] == [
        "hybr", "hybr", "BDF", "BDF"
    ]
    assert sim2[2]["T_span"] == (0.0, 10.0)
    assert sim2[3]["T_span"] == (0.0, 20.0)

    ext_rows = [
        {"A": 1e-3, "w0": 0.0, "psi": psi},
        {"A": 2e-3, "w0": 2.0, "psi": psi},
    ]
    sim_rows = [
        {"T_min": 0.0, "T_max": 10.0, "N_T": 200, "T_sim_max": 20.0},
        {"T_min": 10.0, "T_max": 20.0, "N_T": 101, "T_sim_max": 30.0},
    ]
    ext3, sim3 = resolve_simulation_conditions(
        adapter,
        ext_batch_mode="rows",
        ext_param_rows=ext_rows,
        base_ext_params=_base_ext(),
        sim_batch_mode="rows",
        sim_param_rows=sim_rows,
        combine_mode="one_to_one",
        t_sim_max=20.0,
    )
    assert len(ext3) == len(sim3) == 2
    assert ext3[1]["A"] == pytest.approx(2e-3)
    assert sim3[0]["T_sim_max"] == pytest.approx(20.0)
    assert sim3[1]["method"] == "BDF"
    assert sim3[1]["T_span"] == (10.0, 20.0)
    assert len(sim3[1]["T_eval"]) == 101
    assert sim3[1]["T_sim_max"] == pytest.approx(30.0)

    with pytest.raises(ValueError, match="One-to-one"):
        resolve_simulation_conditions(
            adapter,
            ext_batch_mode="rows",
            ext_param_rows=ext_rows,
            base_ext_params=_base_ext(),
            sim_batch_mode="rows",
            sim_param_rows=sim_rows[:1],
            combine_mode="one_to_one",
            t_sim_max=20.0,
        )

    # All simulation rows are validated even when every condition is static.
    with pytest.raises(ValueError, match="T_max"):
        resolve_simulation_conditions(
            adapter,
            ext_batch_mode="rows",
            ext_param_rows=[{"A": 1e-3, "w0": 0.0, "psi": psi}],
            base_ext_params=_base_ext(),
            sim_batch_mode="rows",
            sim_param_rows=[{
                "T_min": 10.0, "T_max": 5.0, "N_T": 200,
                "T_sim_max": 20.0,
            }],
            combine_mode="one_to_one",
            t_sim_max=20.0,
        )

    # Legacy callers without new batch metadata derive sim settings per w0.
    ext4, sim4 = resolve_simulation_conditions(
        adapter,
        ext_param_ranges={"w0": [0.0, 1.0]},
        base_ext_params=_base_ext(),
        t_sim_max=20.0,
    )
    assert len(ext4) == len(sim4) == 2
    assert sim4[0]["method"] == "hybr"
    assert sim4[1]["method"] == "BDF"
    assert sim4[1]["T_span"] == pytest.approx((10.0, 20.0))
    assert len(sim4[1]["T_eval"]) == 101
    assert sim4[1]["T_eval"][1] - sim4[1]["T_eval"][0] == pytest.approx(0.1)
    sim2 = adapter.sim_params_for_w0(2.0)
    assert sim2["method"] == "BDF"
    assert sim2["T_span"] == pytest.approx((5.0, 10.0))
    assert len(sim2["T_eval"]) == 101
    assert sim2["T_eval"][1] - sim2["T_eval"][0] == pytest.approx(0.05)


def test_pass_filters_include_w0_min_without_zero_trace():
    entries = [
        SimpleNamespace(ext_params={"w0": w})
        for w in (1.0, 2.0, 1.0, 0.0)
    ]

    def w0s(selected):
        return [e.ext_params["w0"] for e in selected]

    assert w0s(_filter_entries(entries, None)) == [1.0, 2.0, 1.0, 0.0]
    assert w0s(_filter_entries(entries, "all")) == [1.0, 2.0, 1.0, 0.0]
    assert w0s(_filter_entries(entries, "w0_eq_0")) == [0.0]
    assert w0s(_filter_entries(entries, "w0_gt_0")) == [1.0, 2.0, 1.0]
    assert w0s(_filter_entries(entries, "w0_min")) == [0.0]
    assert w0s(_filter_entries(entries[:3], "w0_min")) == [1.0, 1.0]
    assert w0s(
        _filter_entries(entries, lambda w0: float(w0) >= 2.0)
    ) == [2.0]

    near_min = [
        SimpleNamespace(ext_params={"w0": w})
        for w in (1.0, 1.0 + 1e-10, 2.0)
    ]
    assert len(_filter_entries(near_min, "w0_min")) == 2
    with pytest.raises(ValueError):
        _filter_entries(entries, "bogus")

    passes = elastic_viscous_passes(["Sp4"], ["tau_b"])
    assert [p.params for p in passes] == [["Sp4"], ["tau_b"]]
    assert [p.data_filter for p in passes] == ["w0_min", "w0_gt_0"]
    assert passes[0].fixed_params == {"tau_b": 0.0}
    single = single_pass(["Sp4", "tau_b"])
    assert single[0].data_filter is None


class _ToyInferAdapter:
    def model_class(self):
        return SimpleModel

    def default_initial_guess(self, param_keys):
        return {key: 5.0 for key in param_keys}


def _toy_dataset():
    ext_list = [
        {"value": 1.0, "w0": 1.0},
        {"value": 2.0, "w0": 2.0},
    ]
    sim_list = [
        {"method": "BDF", "T_span": (0.0, 10.0)},
        {"method": "BDF", "T_span": (0.0, 20.0)},
    ]
    entries = [
        GroundTruthEntry(
            int_idx=0,
            ext_idx=0,
            int_params={"int_params": 2.0},
            ext_params=ext_list[0],
            sim_params=sim_list[0],
            ground_truth=np.array([2.0]),
        ),
        GroundTruthEntry(
            int_idx=0,
            ext_idx=1,
            int_params={"int_params": 2.0},
            ext_params=ext_list[1],
            sim_params=sim_list[1],
            ground_truth=np.array([4.0]),
        ),
    ]
    return GroundTruthDataset(
        entries=entries,
        int_param_ranges={"int_params": [2.0]},
        ext_param_ranges={},
        int_params_metadata=[{"int_params": 2.0}],
        ext_params_list=ext_list,
        sim_params_list=sim_list,
    )


def test_infer_grid_runs_jointly_over_all_batch_conditions():
    dataset = _toy_dataset()
    table = infer_grid(
        dataset,
        pass_specs=[
            PassSpec("All", ["int_params"], data_filter="all"),
            PassSpec("Elastic", ["int_params"], data_filter="w0_min"),
        ],
        engine_kwargs={
            "optimizer": minimize,
            "compute_hessian": False,
        },
        initial_guess={"int_params": 5.0},
        model_adapter=_ToyInferAdapter(),
    )
    assert len(table.rows) == 2
    by_pass = {row.pass_name: row for row in table.rows}

    all_row = by_pass["All"]
    assert all_row.int_idx == 0
    assert all_row.ext_idx == -1
    assert all_row.param == "int_params"
    assert all_row.true == pytest.approx(2.0)
    assert all_row.inferred == pytest.approx(2.0, abs=1e-4)
    assert all_row.converged is True
    assert all_row.n_conditions == 2
    assert [row["w0"] for row in all_row.ext_params_list] == [1.0, 2.0]
    assert len(all_row.sim_params_list) == 2
    assert len(dataset.entries) == 2

    # w0_min selects the lowest w0 trace even without any w0 == 0 trace.
    elastic = by_pass["Elastic"]
    assert elastic.n_conditions == 1
    assert [row["w0"] for row in elastic.ext_params_list] == [1.0]
    assert elastic.inferred == pytest.approx(2.0, abs=1e-4)


class _ToySimAdapter:
    model_id = "toy_sim"

    def build_int_params(self, values, *, initial_kind="Straight"):
        return dict(values)

    @staticmethod
    def int_params_metadata(int_params):
        return {"int_params": int_params["int_params"]}

    def build_ext_params(self, values):
        out = {
            "value": 1.0,
            "A": 1e-3,
            "w0": 0.0,
            "psi": 0.5 * math.pi,
        }
        out.update(values)
        return out

    def compose_model(self, int_params, param_keys_to_infer, model_class=None):
        return SimpleModel

    def sim_params_for_condition(
        self, w0, sim_params=None, *, t_sim_max=None
    ):
        spec = dict(sim_params or {})
        wall = float(spec.get("T_sim_max", t_sim_max or 20.0))
        if float(w0) == 0.0:
            return {
                "method": "hybr",
                "T_span": (0.0, 0.0),
                "T_eval": np.array([0.0]),
                "T_sim_max": wall,
            }
        t_min = float(spec.get("T_min", 0.0))
        t_max = float(spec.get("T_max", 10.0))
        n_t = int(spec.get("N_T", 200))
        return {
            "method": "BDF",
            "T_span": (t_min, t_max),
            "T_eval": np.linspace(t_min, t_max, n_t),
            "T_sim_max": wall,
        }


def test_simulate_grid_routes_static_dynamic_and_records_batch_metadata():
    adapter = _ToySimAdapter()
    ext_rows = [
        {"value": 1.0, "w0": 0.0},
        {"value": 2.0, "w0": 1.0},
    ]
    sim_rows = [
        {"T_min": 0.0, "T_max": 10.0, "N_T": 5, "T_sim_max": 20.0},
        {"T_min": 1.0, "T_max": 11.0, "N_T": 7, "T_sim_max": 30.0},
    ]
    dataset = simulate_grid(
        model_class=SimpleModel,
        int_param_ranges={"int_params": [2.0]},
        base_int_params={},
        base_ext_params={},
        ext_batch_mode="rows",
        ext_param_rows=ext_rows,
        sim_batch_mode="rows",
        sim_param_rows=sim_rows,
        combine_mode="one_to_one",
        model_adapter=adapter,
        n_jobs=1,
    )
    assert len(dataset.entries) == 2
    assert [row["w0"] for row in dataset.ext_params_list] == [0.0, 1.0]
    assert [row["method"] for row in dataset.sim_params_list] == [
        "hybr", "BDF"
    ]
    assert dataset.sim_params_list[0]["T_sim_max"] == pytest.approx(20.0)
    assert dataset.sim_params_list[1]["T_sim_max"] == pytest.approx(30.0)
    assert dataset.sim_params_list[1]["T_span"] == (1.0, 11.0)
    assert dataset.sim_params_list[1]["T_eval"].shape == (7,)
    assert dataset.entries[0].ground_truth == pytest.approx([2.0])
    assert dataset.entries[1].ground_truth == pytest.approx([4.0])
    assert dataset.ext_batch_mode == "rows"
    assert dataset.sim_batch_mode == "rows"
    assert dataset.combine_mode == "one_to_one"
    assert dataset.ext_param_rows == ext_rows
    assert dataset.sim_param_rows == sim_rows
    assert dataset.ext_param_ranges == {}
    assert dataset.sim_param_ranges == {}

    cross = simulate_grid(
        model_class=SimpleModel,
        int_param_ranges={"int_params": [2.0]},
        base_int_params={},
        base_ext_params={},
        ext_batch_mode="rows",
        ext_param_rows=ext_rows,
        sim_batch_mode="rows",
        sim_param_rows=sim_rows,
        combine_mode="cross_product",
        model_adapter=adapter,
        n_jobs=1,
    )
    assert len(cross.entries) == 4
    assert [row["w0"] for row in cross.ext_params_list] == [
        0.0, 0.0, 1.0, 1.0
    ]
    assert [row["method"] for row in cross.sim_params_list] == [
        "hybr", "hybr", "BDF", "BDF"
    ]
    assert [
        row["T_sim_max"] for row in cross.sim_params_list
    ] == pytest.approx([20.0, 30.0, 20.0, 30.0])
    assert [e.ground_truth[0] for e in cross.entries] == pytest.approx(
        [2.0, 2.0, 4.0, 4.0]
    )
    assert cross.combine_mode == "cross_product"
    assert not hasattr(cross, "n_conditions")

    with pytest.raises(ValueError, match="One-to-one"):
        simulate_grid(
            model_class=SimpleModel,
            int_param_ranges={"int_params": [2.0]},
            base_int_params={},
            base_ext_params={},
            ext_batch_mode="rows",
            ext_param_rows=ext_rows,
            sim_batch_mode="rows",
            sim_param_rows=sim_rows[:1],
            combine_mode="one_to_one",
            model_adapter=adapter,
            n_jobs=1,
        )


def test_backend_and_remote_batch_filters_and_timeout_estimate():
    from inference.inverse_gui.remote_inference import (
        _approx_batch_conditions as remote_approx,
        _make_data_filter as remote_filter,
    )
    from model_plugins.filament.backend import (
        _approx_batch_conditions as backend_approx,
        _make_data_filter as backend_filter,
    )

    for make_filter in (backend_filter, remote_filter):
        assert make_filter(None) is None
        predicate = lambda w0: float(w0) > 0.5
        assert make_filter(predicate) is predicate
        assert make_filter("w0_min") == "w0_min"
        assert make_filter("all") is None
        eq_zero = make_filter("w0_eq_0")
        assert eq_zero(0.0) is True
        assert eq_zero(1e-13) is True
        assert eq_zero(1e-6) is False
        gt_zero = make_filter("w0_gt_0")
        assert gt_zero(1e-6) is True
        assert gt_zero(0.0) is False
        assert gt_zero(1e-13) is False
        with pytest.raises(ValueError):
            make_filter("bogus")

    rows = [{"w0": 0.0}, {"w0": 1.0}]
    one_to_one = {
        "ext_batch_mode": "rows",
        "ext_param_rows": rows,
        "sim_batch_mode": "product",
        "sim_param_ranges": {"T_min": [0.0], "T_max": [10.0, 20.0]},
        "combine_mode": "one_to_one",
    }
    cross = dict(one_to_one, combine_mode="cross_product")
    legacy_rows = {
        "ext_batch_mode": None,
        "ext_param_ranges": None,
        "ext_param_rows": rows,
        "sim_batch_mode": None,
        "sim_param_ranges": None,
        "sim_param_rows": [{
            "T_min": 0.0, "T_max": 10.0, "N_T": 2, "T_sim_max": 20.0,
        }],
        "combine_mode": "one_to_one",
    }
    for approx in (backend_approx, remote_approx):
        assert approx(one_to_one) == 2
        assert approx(cross) == 4
        assert approx(legacy_rows) == 2


def test_backend_and_remote_build_passes_preserve_guesses_and_indices():
    from inference.inverse_gui import remote_inference
    from model_plugins.filament import backend

    raw = [
        {
            "name": "Elastic",
            "params": ["Sp4"],
            "data_filter": "w0_min",
            "fixed_params": {"tau_b": 0.0},
            "initial_guess": {"Sp4": 0.25},
        },
        {
            "name": "Viscous",
            "params": ["tau_b"],
            "data_filter": "w0_gt_0",
        },
    ]
    for build in (backend._build_passes, remote_inference._build_passes):
        assert build(None) is None
        passes = build(raw)
        assert [p.name for p in passes] == ["Elastic", "Viscous"]
        assert [p.pass_index for p in passes] == [1, 2]
        assert passes[0].initial_guess == {"Sp4": 0.25}
        assert passes[1].initial_guess == {}
        assert passes[0].fixed_params == {"tau_b": 0.0}
        assert passes[0].data_filter == "w0_min"
        assert passes[1].params == ["tau_b"]

        for bad in (
            [],
            "not-a-list",
            [{"name": "Empty", "params": []}],
            [{"name": "P", "params": ["x"], "initial_guess": []}],
            [{"name": "P", "params": ["x"], "initial_guess": {"x": "no"}}],
            [{"name": "P", "params": ["x"], "fixed_params": {"y": "no"}}],
        ):
            with pytest.raises(ValueError):
                build(bad)


def test_infer_grid_per_pass_initial_guesses_metadata_and_live_events():
    dataset = _toy_dataset()
    live_events = []
    table = infer_grid(
        dataset,
        pass_specs=[
            PassSpec(
                "All", ["int_params"], data_filter="all",
                initial_guess={"int_params": 9.0}, pass_index=3,
            ),
            PassSpec(
                "Elastic", ["int_params"], data_filter="w0_min",
                pass_index=5,
            ),
        ],
        engine_kwargs={
            "optimizer": minimize,
            "compute_hessian": False,
        },
        initial_guess={"int_params": 5.0},
        model_adapter=_ToyInferAdapter(),
        live_callback=live_events.append,
    )
    by_pass = {row.pass_name: row for row in table.rows}
    assert set(by_pass) == {"All", "Elastic"}
    # Per-pass initial guess overrides the run-wide guess; missing pass guess
    # falls back to the run-wide guess.
    assert by_pass["All"].initial_guess == pytest.approx(9.0)
    assert by_pass["All"].pass_index == 3
    assert by_pass["Elastic"].initial_guess == pytest.approx(5.0)
    assert by_pass["Elastic"].pass_index == 5

    starts = [e for e in live_events if e["type"] == "pass_start"]
    assert starts == [
        {
            "type": "pass_start",
            "int_idx": 0,
            "pass_index": 3,
            "pass_name": "All",
            "param_keys": ["int_params"],
            "initial_guess": {"int_params": 9.0},
            "n_conditions": 2,
        },
        {
            "type": "pass_start",
            "int_idx": 0,
            "pass_index": 5,
            "pass_name": "Elastic",
            "param_keys": ["int_params"],
            "initial_guess": {"int_params": 5.0},
            "n_conditions": 1,
        },
    ]
    evaluations = [e for e in live_events if e["type"] == "evaluation"]
    assert evaluations
    assert {e["pass_index"] for e in evaluations} == {3, 5}
    for event in evaluations:
        assert event["int_idx"] == 0
        assert event["pass_name"] in {"All", "Elastic"}
        assert event["param_keys"] == ["int_params"]
        assert len(event["x"]) == 1
        assert np.isfinite(event["loss"])
        assert event["step"] >= 1
    for pass_index in (3, 5):
        steps = [
            e["step"] for e in evaluations
            if e["pass_index"] == pass_index
        ]
        assert steps[0] == 1
        assert steps == sorted(steps)

    # Missing run-wide initial guesses fall back to adapter defaults.
    class _PartialGuessAdapter(_ToyInferAdapter):
        def default_initial_guess(self, param_keys):
            return {"int_params": 7.0}

    fallback = infer_grid(
        dataset,
        pass_specs=[PassSpec("All", ["int_params"], data_filter="all")],
        engine_kwargs={
            "optimizer": minimize,
            "compute_hessian": False,
        },
        initial_guess={},
        model_adapter=_PartialGuessAdapter(),
    )
    assert fallback.rows[0].initial_guess == pytest.approx(7.0)
    assert fallback.rows[0].pass_index == 1


def test_backend_run_inference_forwards_live_and_throttles_evaluations():
    from unittest.mock import patch

    from model_plugins.filament import backend

    live_events = []
    progress_lines = []
    captured = {}

    def fake_workflow(**kwargs):
        captured.update(kwargs)
        callback = kwargs["live_callback"]
        callback({
            "type": "pass_start",
            "pass_index": 1,
            "pass_name": "Elastic",
            "param_keys": ["Sp4"],
            "initial_guess": {"Sp4": 0.25},
            "n_conditions": 1,
        })
        callback({
            "type": "evaluation",
            "pass_index": 1,
            "param_keys": ["Sp4"],
            "x": [0.1],
            "loss": 4.0,
            "step": 1,
        })
        callback({
            "type": "evaluation",
            "pass_index": 1,
            "param_keys": ["Sp4"],
            "x": [0.2],
            "loss": 3.0,
            "step": 2,
        })
        callback({
            "type": "evaluation",
            "pass_index": 1,
            "param_keys": ["Sp4"],
            "x": [0.3],
            "loss": 2.0,
            "step": 3,
        })
        return {
            "results_summary": [{"pass_index": 1, "Sp4_true": 1.0}],
            "int_param_ranges": {"Sp4": [1.0]},
            "ext_param_ranges": {"A": [1e-3]},
            "n_conditions": 1,
            "passed": 1,
            "failed": 0,
        }

    config = {
        "passes": [{
            "name": "Elastic",
            "params": ["Sp4"],
            "data_filter": "all",
            "fixed_params": {},
            "initial_guess": {"Sp4": 0.25},
        }],
        "int_param_ranges": {"Sp4": [1.0]},
        "ext_batch_mode": "rows",
        "ext_param_rows": [{"A": 1e-3, "w0": 0.0, "psi": 1.5}],
        "sim_batch_mode": "product",
        "sim_param_ranges": {
            "T_min": [0.0],
            "T_max": [10.0],
            "N_T": [5],
            "T_sim_max": [20.0],
        },
        "combine_mode": "one_to_one",
        "optimizer": "basinhopping_optimizer",
        "t_sim_max": 1.0,
    }
    with (
        patch(
            "model_plugins.filament.backend."
            "workflow_elastic_viscous_general",
            side_effect=fake_workflow,
        ),
        patch(
            "model_plugins.filament.backend.time.monotonic",
            side_effect=[10.0, 10.01, 10.06],
        ) as monotonic,
    ):
        result = backend.run_inference(
            config,
            progress=progress_lines.append,
            live=live_events.append,
        )

    assert monotonic.call_count == 3
    assert captured["passes"][0].initial_guess == {"Sp4": 0.25}
    assert captured["passes"][0].pass_index == 1
    assert callable(captured["live_callback"])
    # pass_start is immediate; evaluation #2 inside the 0.05s window is dropped.
    assert [e["type"] for e in live_events] == [
        "pass_start", "evaluation", "evaluation",
    ]
    assert live_events[0]["initial_guess"] == {"Sp4": 0.25}
    assert [e["step"] for e in live_events[1:]] == [1, 3]
    assert progress_lines[0] == "Starting inference request..."
    assert progress_lines[-1] == (
        "Inference finished: passed 1, failed 0."
    )
    assert result["results_summary"] == [
        {"pass_index": 1, "Sp4_true": 1.0}
    ]
    assert result["int_param_ranges"] == {"Sp4": [1.0]}
    assert result["ext_param_ranges"] == {"A": [1e-3]}
    assert result["n_conditions"] == 1
    assert result["passed"] == 1
    assert result["failed"] == 0
    assert result["inference_mode"] == "single_inference"


def test_workflow_summary_records_pass_metadata_and_initial_guesses():
    from inference.workflow import workflow_elastic_viscous_general

    class _ToyCombinedAdapter(_ToyInferAdapter, _ToySimAdapter):
        pass

    live = []
    out = workflow_elastic_viscous_general(
        model_adapter=_ToyCombinedAdapter(),
        int_param_ranges={"int_params": [2.0]},
        ext_param_rows=[
            {"value": 1.0, "w0": 0.0},
            {"value": 2.0, "w0": 1.0},
        ],
        sim_param_rows=[
            {"T_min": 0.0, "T_max": 10.0, "N_T": 5, "T_sim_max": 20.0},
            {"T_min": 1.0, "T_max": 11.0, "N_T": 7, "T_sim_max": 30.0},
        ],
        ext_batch_mode="rows",
        sim_batch_mode="rows",
        combine_mode="one_to_one",
        passes=[
            PassSpec(
                "First", ["int_params"], data_filter="all",
                initial_guess={"int_params": 4.0}, pass_index=2,
                fixed_params={"other": 3.0},
            ),
            PassSpec(
                "Second", ["int_params"], data_filter="w0_min",
                pass_index=7,
            ),
        ],
        optimizer=minimize,
        compute_hessian=False,
        initial_guess={"int_params": 5.0},
        live_callback=live.append,
    )
    summary = out["results_summary"]
    assert [entry["pass_index"] for entry in summary] == [2, 7]
    assert [entry["pass_name"] for entry in summary] == [
        "First", "Second"
    ]
    assert [entry["initial_guess"] for entry in summary] == [
        {"int_params": 4.0}, {"int_params": 5.0}
    ]
    for entry in summary:
        assert entry["int_params_initial_guess"] == (
            entry["initial_guess"]["int_params"]
        )
        for suffix in ("_true", "_inferred", "_rel_error", "_sigma"):
            assert f"int_params{suffix}" in entry
        assert isinstance(entry["converged"], bool)
        assert entry["converged"] is True
    assert [entry["n_conditions"] for entry in summary] == [2, 1]
    assert [entry["fixed_params"] for entry in summary] == [
        {"other": 3.0}, {},
    ]

    starts = [e for e in live if e["type"] == "pass_start"]
    assert [(e["int_idx"], e["pass_index"]) for e in starts] == [
        (0, 2), (0, 7)
    ]
    assert [e["initial_guess"] for e in starts] == [
        {"int_params": 4.0}, {"int_params": 5.0}
    ]


def test_backend_and_remote_optimizer_maps_include_local_optimizers():
    from inference import optimizers
    from inference.inverse_gui import remote_inference
    from model_plugins.filament import backend
    from model_plugins.filament.plugin import FilamentInversePlugin

    expected = {
        "identity_optimizer",
        "basinhopping_optimizer",
        "dual_annealing_optimizer",
        "dual_annealing_optimizer_three_pass",
        "lbfgsb_optimizer",
        "nelder_mead_optimizer",
        "powell_optimizer",
        "slsqp_optimizer",
    }
    for mapping in (backend._OPTIMIZERS, remote_inference._OPTIMIZERS):
        assert expected <= set(mapping)
        for name in expected:
            assert mapping[name] is getattr(optimizers, name)
    plugin_options = set(FilamentInversePlugin().optimizer_options())
    assert {
        "lbfgsb_optimizer",
        "nelder_mead_optimizer",
        "powell_optimizer",
        "slsqp_optimizer",
    } <= plugin_options
    assert plugin_options <= set(backend._OPTIMIZERS)
    assert plugin_options <= set(remote_inference._OPTIMIZERS)


def test_backend_run_inference_throttles_trajectory_independently():
    from unittest.mock import patch

    from model_plugins.filament import backend

    live_events = []
    captured = {}

    def fake_workflow(**kwargs):
        captured.update(kwargs)
        callback = kwargs["live_callback"]
        callback({
            "type": "pass_start",
            "pass_index": 1,
            "pass_name": "Sp4",
            "param_keys": ["Sp4"],
            "initial_guess": {"Sp4": 0.25},
            "n_conditions": 1,
        })
        callback({
            "type": "evaluation",
            "pass_index": 1,
            "param_keys": ["Sp4"],
            "x": [0.1],
            "loss": 4.0,
            "step": 1,
        })
        callback({
            "type": "evaluation",
            "pass_index": 1,
            "param_keys": ["Sp4"],
            "x": [0.2],
            "loss": 3.0,
            "step": 2,
        })
        callback({
            "type": "trajectory",
            "pass_index": 1,
            "param_keys": ["Sp4"],
            "trajectory": {"X_local": [[0.1]]},
        })
        callback({
            "type": "evaluation",
            "pass_index": 1,
            "param_keys": ["Sp4"],
            "x": [0.3],
            "loss": 2.0,
            "step": 3,
        })
        callback({
            "type": "trajectory",
            "pass_index": 1,
            "param_keys": ["Sp4"],
            "trajectory": {"X_local": [[0.1], [0.2]]},
        })
        callback({
            "type": "trajectory",
            "pass_index": 1,
            "param_keys": ["Sp4"],
            "trajectory": {"X_local": [[0.1], [0.2], [0.3]]},
        })
        return {
            "results_summary": [{"pass_index": 1, "Sp4_true": 1.0}],
            "int_param_ranges": {"Sp4": [1.0]},
            "ext_param_ranges": {"A": [1e-3]},
            "n_conditions": 1,
            "passed": 1,
            "failed": 0,
        }

    config = {
        "passes": [{
            "name": "Sp4",
            "params": ["Sp4"],
            "data_filter": "all",
            "fixed_params": {},
            "initial_guess": {"Sp4": 0.25},
        }],
        "int_param_ranges": {"Sp4": [1.0]},
        "ext_batch_mode": "rows",
        "ext_param_rows": [{"A": 1e-3, "w0": 0.0, "psi": 1.5}],
        "sim_batch_mode": "product",
        "sim_param_ranges": {
            "T_min": [0.0],
            "T_max": [10.0],
            "N_T": [5],
            "T_sim_max": [20.0],
        },
        "combine_mode": "one_to_one",
        "optimizer": "lbfgsb_optimizer",
        "t_sim_max": 1.0,
    }
    with (
        patch(
            "model_plugins.filament.backend."
            "workflow_elastic_viscous_general",
            side_effect=fake_workflow,
        ),
        patch(
            "model_plugins.filament.backend.time.monotonic",
            side_effect=[10.0, 10.01, 10.02, 10.06, 10.03, 10.08],
        ) as monotonic,
    ):
        result = backend.run_inference(
            config,
            live=live_events.append,
        )

    assert monotonic.call_count == 6
    assert captured["optimizer"].__name__ == "lbfgsb_optimizer"
    assert [e["type"] for e in live_events] == [
        "pass_start",
        "evaluation",
        "trajectory",
        "evaluation",
        "trajectory",
    ]
    assert [
        e["x"] for e in live_events if e["type"] == "evaluation"
    ] == [[0.1], [0.3]]
    assert [
        e["trajectory"]["X_local"]
        for e in live_events if e["type"] == "trajectory"
    ] == [
        [[0.1]],
        [[0.1], [0.2], [0.3]],
    ]
    assert result["passed"] == 1


def test_remote_inference_main_throttles_live_trajectory_and_evaluation():
    import base64
    import io
    import json
    import pickle
    from unittest.mock import patch

    from inference.inverse_gui import remote_inference

    fake_stdout = io.StringIO()
    fake_stderr = io.StringIO()
    captured = {}

    def fake_workflow(**kwargs):
        captured.update(kwargs)
        callback = kwargs["live_callback"]
        callback({
            "type": "pass_start",
            "pass_index": 1,
            "pass_name": "Sp4",
            "param_keys": ["Sp4"],
            "initial_guess": {"Sp4": 0.25},
            "n_conditions": 1,
        })
        callback({
            "type": "evaluation",
            "x": [0.1],
            "loss": 4.0,
            "step": 1,
        })
        callback({
            "type": "evaluation",
            "x": [0.2],
            "loss": 3.0,
            "step": 2,
        })
        callback({
            "type": "trajectory",
            "trajectory": {"X_local": [[0.1]]},
        })
        callback({
            "type": "evaluation",
            "x": [0.3],
            "loss": 2.0,
            "step": 3,
        })
        callback({
            "type": "trajectory",
            "trajectory": {"X_local": [[0.1], [0.2]]},
        })
        callback({
            "type": "trajectory",
            "trajectory": {"X_local": [[0.1], [0.2], [0.3]]},
        })
        return {
            "results_summary": [{"pass_index": 1}],
            "int_param_ranges": {"Sp4": [1.0]},
            "ext_param_ranges": {"A": [1e-3]},
            "n_conditions": 1,
            "passed": 1,
            "failed": 0,
        }

    payload = {
        "config": {
            "passes": [{
                "name": "Sp4",
                "params": ["Sp4"],
                "data_filter": "all",
                "fixed_params": {},
                "initial_guess": {"Sp4": 0.25},
            }],
            "int_param_ranges": {"Sp4": [1.0]},
            "ext_batch_mode": "rows",
            "ext_param_rows": [{"A": 1e-3, "w0": 0.0, "psi": 1.5}],
            "sim_batch_mode": "product",
            "sim_param_ranges": {
                "T_min": [0.0],
                "T_max": [10.0],
                "N_T": [5],
                "T_sim_max": [20.0],
            },
            "combine_mode": "one_to_one",
            "optimizer": "slsqp_optimizer",
            "t_sim_max": 1.0,
        }
    }
    with (
        patch(
            "inference.inverse_gui.remote_inference."
            "workflow_elastic_viscous_general",
            side_effect=fake_workflow,
        ),
        patch.object(remote_inference, "_REAL_STDOUT", fake_stdout),
        patch.object(remote_inference, "_REAL_STDERR", fake_stderr),
        patch(
            "inference.inverse_gui.remote_inference.time.monotonic",
            side_effect=[10.0, 10.01, 10.02, 10.06, 10.03, 10.08],
        ) as monotonic,
        patch(
            "inference.inverse_gui.remote_inference.sys.stdin",
            io.StringIO(json.dumps(payload)),
        ),
    ):
        rc = remote_inference.main()

    assert rc == 0
    assert fake_stderr.getvalue() == ""
    assert monotonic.call_count == 6
    assert captured["optimizer"].__name__ == "slsqp_optimizer"

    stdout_lines = fake_stdout.getvalue().splitlines()
    live = [
        pickle.loads(base64.b64decode(line[len("__LIVE__"):]))
        for line in stdout_lines
        if line.startswith("__LIVE__")
    ]
    assert [e["type"] for e in live] == [
        "pass_start",
        "evaluation",
        "trajectory",
        "evaluation",
        "trajectory",
    ]
    assert [
        e["x"] for e in live if e["type"] == "evaluation"
    ] == [[0.1], [0.3]]
    assert [
        e["trajectory"]["X_local"]
        for e in live if e["type"] == "trajectory"
    ] == [
        [[0.1]],
        [[0.1], [0.2], [0.3]],
    ]

    result_lines = [
        line for line in stdout_lines if line.startswith("__RESULT__")
    ]
    assert len(result_lines) == 1
    result = pickle.loads(
        base64.b64decode(result_lines[0][len("__RESULT__"):])
    )
    assert result["passed"] == 1
    assert result["inference_mode"] == "single_inference"
