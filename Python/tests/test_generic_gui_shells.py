"""Offscreen checks that the generic shells are driven by model plugins."""

import os
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication

from gui_common.forward_window import ForwardWindow
from gui_common.inverse_window import InverseWindow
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
