"""Offscreen checks that the generic shells are driven by model plugins."""

import os
import warnings
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from gui_common.forward_window import ForwardWindow
from gui_common.inverse_window import InverseWindow
from gui_common.plot_settings import padded_range, series_bounds
from inference.inverse_gui.schema import InferenceConfig
from model_api import (
    ForwardModelPlugin,
    InverseModelPlugin,
    ParamSpec,
    ParameterSchema,
    PlotTargetSpec,
    SimulationRequest,
    TraceFrame,
)
from model_plugins.filament.plugin import (
    FilamentForwardPlugin,
    FilamentInversePlugin,
)

APP = QApplication.instance() or QApplication([])


class FakeTrace:
    def __init__(self):
        self.time = np.linspace(0.0, 1.0, 3)
        self.params = {"x": 2.0}
        self.static = False
        self.elapsed_s = 0.01
        self.warning = None
        self.verbose = ""

    def frame_count(self):
        return len(self.time)

    def frame(self, index):
        return TraceFrame(index, float(self.time[index]), {"x": index})

    def channel(self, name):
        return self.params.get(name)


class FakeForwardPlugin:
    model_id = "fake_forward"
    display_title = "Fake Forward Title"
    display_subtitle = "Fake forward subtitle"
    schema = ParameterSchema(
        specs=(ParamSpec("x", "Main", "X", 0.0, 10.0, 2.0),)
    )
    backend_entry = "fake.backend:run_forward"
    default_view = "Main view"
    trace_export_name = "fake_trace.json"
    plot_export_name = "fake_plot.png"

    def __init__(self):
        self.calls = []

    def widget_factories(self):
        return {}

    def initial_solver_methods(self):
        return {"static": "s", "dynamic": "d"}

    def default_script_path(self):
        return ""

    def configure_panel(self, host, panel):
        self.calls.append("configure_panel")

    def create_view_controls(self, host, control_bar):
        self.calls.append("create_view_controls")

    def initialize_plots(self, host, ax_main, ax_secondary):
        self.calls.append("initialize_plots")
        return ()

    def connect_panel_controls(self, host, panel):
        self.calls.append("connect_panel_controls")

    def after_ui_ready(self, host):
        self.calls.append("after_ui_ready")

    def apply_solver_choices(self, host, emit=False):
        pass

    def update_static_controls(self, host):
        pass

    def on_mode_changed(self, host, dynamic):
        pass

    def on_parameters_changed(self, host):
        pass

    def reset_before_panel(self, host):
        self.calls.append("reset_before_panel")

    def reset_after_panel(self, host):
        self.calls.append("reset_after_panel")

    def preset_state(self, host):
        self.calls.append("preset_state")
        return {"dynamic": False, "solver_methods": {}, "initial_position": None}

    def restore_preset_state(self, host, payload, params):
        self.calls.append("restore_preset_state")

    def available_views(self, host):
        return [("Main view", "Main view"), ("Other", "Other view")]

    def active_targets(self, host, mode):
        return [PlotTargetSpec(f"{mode}::main", mode)]

    def prepare_trace(self, host, trace):
        self.calls.append(("prepare_trace", trace.static))

    def ensure_view_data(self, host, mode):
        pass

    def apply_view_layout(self, host, mode, force=False):
        self.calls.append(("apply_view_layout", mode))

    def render_view(self, host, mode, trace, frame, time_value):
        self.calls.append(("render_view", mode, frame))

    def view_bounds(self, host, mode, *, log_x=False, log_y=False):
        return None, None

    def target_geometry(self, host, key, state):
        return False

    def target_fixed_y(self, host, key, state):
        return None

    def target_fallback_unit(self, host, key):
        return True

    def cursor_enabled(self, host, mode):
        return False

    def update_custom_controls(self, host):
        pass

    def build_request(self, host):
        return SimulationRequest(
            params=host.panel.values(), initial_kind="Default"
        )

    def update_trace_actions(self, host):
        pass

    def encode_trace(self, trace, path):
        self.calls.append(("encode_trace", str(path)))

    def decode_trace(self, path):
        return FakeTrace()

    def use_current_frame_as_initial(self, host):
        pass

    def refresh_initial_curve(self, host):
        pass

    def sync_view_controls(self, host):
        pass


class FakeInversePlugin:
    model_id = "fake_inverse"
    display_title = "Fake Inverse Title"
    backend_entry = "fake.backend:run_inference"
    true_panel_schema = ParameterSchema(
        specs=(ParamSpec("x", "Main", "X", 0.0, 10.0, 2.0),)
    )

    def __init__(self):
        self.calls = []

    def default_config(self):
        return InferenceConfig(
            true_params={"x": 2.0},
            optimizer="fake_optimizer",
            passes=[{
                "name": "Main",
                "params": ["x"],
                "data_filter": "all",
                "fixed_params": {},
            }],
        )

    def widget_factories(self):
        return {}

    def initial_conditions(self):
        return ["Default"]

    def configure_true_panel(self, host, panel):
        self.calls.append("configure_true_panel")

    def optimizer_options(self):
        return ["fake_optimizer"]

    def pass_filter_options(self):
        return [("all", "all data")]

    def pass_presets(self):
        return {
            "default": [{
                "name": "Main",
                "params": ["x"],
                "data_filter": "all",
                "fixed_params": {},
            }],
        }

    def pass_preset_buttons(self):
        return [("Default pass", "default"), ("Clear", None)]

    def populate_result_views(self, host, result, rows, param_keys):
        self.calls.append(("populate_result_views", len(rows), list(param_keys)))
        host.ax.clear()
        host.ax.setTitle("Fake results")

    def render_selected_result(self, host, row):
        self.calls.append(("render_selected_result", row.get("x_inferred")))
        host.traj_ax.clear()
        host.traj_ax.setTitle("Fake trajectory")

    def build_workflow_payload(self, **kwargs):
        return {
            "true_params": dict(kwargs["true_params"]),
            "passes": list(kwargs["passes"]),
            "initial_kind": kwargs["initial_kind"],
            "dynamic": kwargs["dynamic"],
            "compute_hessian": kwargs["compute_hessian"],
            "optimizer": kwargs["optimizer"],
            "checkpoint_str": kwargs["checkpoint_str"],
            "ground_truth_mode": kwargs["ground_truth_mode"],
            "ground_truth_file": kwargs["ground_truth_file"],
            "t_sim_max": 10.0,
        }

    def config_to_panel_values(self, config):
        return dict(config.true_params)

    def initial_kind_from_config(self, config):
        return config.initial_kind or "Default"

    def passes_from_config(self, config):
        return list(config.passes)

    def result_param_keys(self, rows):
        keys = []
        for row in rows:
            for key in row:
                if key.endswith("_true"):
                    param = key[:-5]
                    if param not in keys:
                        keys.append(param)
        return keys

    def result_view_specs(self):
        return [
            {
                "key": "err",
                "label": "Error",
                "plot": "main",
                "title": "Error",
            },
            {
                "key": "loss",
                "label": "Loss",
                "plot": "trajectory",
                "title": "Loss",
            },
        ]


def test_filament_plugins_satisfy_protocols():
    assert isinstance(FilamentForwardPlugin(), ForwardModelPlugin)
    assert isinstance(FilamentInversePlugin(), InverseModelPlugin)


def test_generic_forward_shell_uses_fake_plugin():
    plugin = FakeForwardPlugin()
    window = ForwardWindow(plugin)
    try:
        window.show()
        APP.processEvents()
        assert window.windowTitle() == "Fake Forward Title"
        assert window._available_view_modes() == ["Main view", "Other"]
        assert "after_ui_ready" in plugin.calls
        assert ("apply_view_layout", "Main view") in plugin.calls

        window._set_trace(FakeTrace())
        APP.processEvents()
        assert ("prepare_trace", False) in plugin.calls
        assert ("render_view", "Main view", 0) in plugin.calls
        with patch.object(
            window.controller, "request_payload", autospec=True
        ) as request:
            window._request_simulation()
        request.assert_called_once()
        payload = request.call_args.args[0]
        assert payload["params"] == {"x": 2.0}
        assert payload["initial_kind"] == "Default"
    finally:
        window.close()


def test_generic_inverse_shell_uses_fake_plugin():
    plugin = FakeInversePlugin()
    window = InverseWindow(plugin)
    try:
        window.show()
        APP.processEvents()
        assert window.windowTitle() == "Fake Inverse Title"
        assert window.plot_settings.target_keys() == ["err", "loss"]
        assert window.tabs.cornerWidget() is window.plot_settings_button
        assert window._table_to_passes() == [{
            "name": "Main",
            "params": ["x"],
            "data_filter": "all",
            "fixed_params": {},
        }]
        assert window.opt_combo.currentText() == "fake_optimizer"
        assert (
            "configure_true_panel" in plugin.calls
        )
        window.tabs.setCurrentIndex(2)
        APP.processEvents()
        assert window._active_plot_target == "loss"
        window.tabs.setCurrentIndex(1)
        APP.processEvents()
        assert window._active_plot_target == "err"

        result = {
            "results_summary": [
                {
                    "int_idx": 0,
                    "ext_idx": 0,
                    "status": "ok",
                    "converged": True,
                    "x_true": 2.0,
                    "x_inferred": 1.5,
                    "x_rel_error": 0.25,
                    "x_sigma": 0.1,
                    "trajectory": {"F_global": [2.5, 1.0]},
                }
            ]
        }
        window.result = result
        window._populate_results(result)
        APP.processEvents()
        assert ("populate_result_views", 1, ["x"]) in plugin.calls
        assert ("render_selected_result", 1.5) in plugin.calls
        assert window.results_table.rowCount() == 1
        assert "Fake results" in window.ax.titleLabel.text
        window._set_active_result(0)
        APP.processEvents()
        assert "Fake trajectory" in window.traj_ax.titleLabel.text
    finally:
        window.close()


def test_log_series_bounds_include_small_positive_values():
    series = [
        (
            np.array([0.0, 1.0e-13, 0.25, 4.0]),
            np.array([-1.0, 0.004, 0.04, 8.0]),
        ),
        (
            np.array([0.5, 1.0, 4.0]),
            np.array([5.0, 2.0e-13, 0.08]),
        ),
    ]
    # Linear bounds include every finite point, including tiny values.
    assert series_bounds(series) == pytest.approx((0.0, 4.0, -1.0, 8.0))
    assert series_bounds([(
        np.array([1.0e-13, 1.0]),
        np.array([3.0e-15, 2.0]),
    )]) == pytest.approx((1.0e-13, 1.0, 3.0e-15, 2.0))

    # Log bounds use the exact minimum positive finite value on each axis
    # while continuing to exclude non-positive values.
    assert series_bounds(
        series, log_x=True, log_y=True
    ) == pytest.approx((1.0e-13, 4.0, 2.0e-13, 8.0))
    assert series_bounds(
        [([0.0, -1.0], [1.0, 2.0])], log_x=True
    ) is None


def test_forward_log_autoscale_default_static_and_aspect_lock():
    from model_plugins.filament.adapter import default_adapter

    plugin = FilamentForwardPlugin()
    window = ForwardWindow(plugin)
    try:
        window.show()
        APP.processEvents()
        request = plugin.build_request(window)
        assert request is not None
        trace = default_adapter().simulate(
            request.params,
            request.initial_kind,
            request.initial_state,
        )
        assert trace.static is True
        window._set_trace(trace)
        APP.processEvents()
        assert set(window._available_view_modes()) == {
            "Full filament", "Filament Tip", "Spatial Fourier",
        }

        raw_nodes = np.asarray(trace.nodes[0], dtype=float)
        positive_y = raw_nodes[:, 1][raw_nodes[:, 1] > 0.0]
        expected_y_lo = float(positive_y.min())
        expected_y_hi = float(positive_y.max())

        for mode in window._available_view_modes():
            window._set_view_key(mode)
            window._on_view_changed()
            APP.processEvents()
            keys = window._mode_target_keys(mode)
            main_key = f"{mode}::main"

            for log_x, log_y in ((True, True), (True, False),
                                 (False, True)):
                for key in keys:
                    window.plot_settings.reset_state(key)
                APP.processEvents()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    window.plot_settings.update_state(
                        main_key, x_log=log_x, y_log=log_y
                    )
                    APP.processEvents()
                nan_warnings = [
                    str(item.message) for item in caught
                    if "All-NaN" in str(item.message)
                    or "Mean of empty" in str(item.message)
                ]
                assert not nan_warnings, (mode, nan_warnings)

                plot = window.plot_settings.target(main_key).plot
                xr, yr = plot.vb.viewRange()
                bounds = window._full_view_bounds(
                    mode, log_x=log_x, log_y=log_y
                )[0]
                assert bounds is not None
                assert tuple(xr) == pytest.approx(
                    padded_range(bounds[0], bounds[1], log_x)
                )
                assert tuple(yr) == pytest.approx(
                    padded_range(bounds[2], bounds[3], log_y)
                )
                assert not bool(plot.vb.state.get("aspectLocked"))
                if mode == "Full filament" and log_y:
                    assert bounds[2] == pytest.approx(expected_y_lo)
                    assert bounds[3] == pytest.approx(expected_y_hi)
                    assert bounds[2] == pytest.approx(
                        float(positive_y.min())
                    )
                    assert bounds[2] < 1.0e-12

            for key in keys:
                window.plot_settings.reset_state(key)
            APP.processEvents()
            if mode in ("Full filament", "Filament Tip"):
                plot = window.plot_settings.target(main_key).plot
                assert bool(plot.vb.state.get("aspectLocked"))

            secondary_key = f"{mode}::secondary"
            if secondary_key in keys:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    window.plot_settings.update_state(
                        secondary_key, x_log=True, y_log=True
                    )
                    APP.processEvents()
                nan_warnings = [
                    str(item.message) for item in caught
                    if "All-NaN" in str(item.message)
                    or "Mean of empty" in str(item.message)
                ]
                assert not nan_warnings, (mode, nan_warnings)
                plot = window.plot_settings.target(secondary_key).plot
                xr, yr = plot.vb.viewRange()
                bounds = window._full_view_bounds(
                    mode, log_x=True, log_y=True
                )[1]
                if bounds is None:
                    assert tuple(xr) == pytest.approx((-1.0, 1.0))
                    assert tuple(yr) == pytest.approx((-1.0, 1.0))
                else:
                    assert tuple(xr) == pytest.approx(
                        padded_range(bounds[0], bounds[1], True)
                    )
                    assert tuple(yr) == pytest.approx(
                        padded_range(bounds[2], bounds[3], True)
                    )
    finally:
        window.close()


def test_forward_output_transformation_dropdown_sizes_to_widest_item():
    window = ForwardWindow(FakeForwardPlugin())
    try:
        window.show()
        APP.processEvents()
        window._sync_view_modes()
        APP.processEvents()
        combo = window.view_mode
        baseline = combo.width()
        assert baseline == max(70, combo.sizeHint().width())
        assert baseline >= max(
            combo.fontMetrics().horizontalAdvance(combo.itemText(idx))
            for idx in range(combo.count())
        )

        key = "session:long-label"
        label = (
            "A very long saved transformation script label from project"
        )
        window._transform_entries[key] = {
            "key": key,
            "label": label,
            "path": "script.py",
            "persistent": False,
            "warning": None,
        }
        window._sync_view_modes()
        APP.processEvents()
        assert combo.findData(key) >= 0
        assert combo.width() == max(70, combo.sizeHint().width())
        assert combo.width() > baseline
        assert combo.width() >= combo.fontMetrics().horizontalAdvance(label)

        del window._transform_entries[key]
        window._sync_view_modes()
        APP.processEvents()
        assert combo.width() == max(70, combo.sizeHint().width())
        assert combo.width() == baseline
    finally:
        window.close()
