"""Offscreen checks that the generic shells are driven by model plugins."""

import base64
import json
import os
import pickle
import warnings
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QLabel, QScrollArea

from gui_common.forward_window import ForwardWindow
from gui_common.inverse_window import InverseWindow
from gui_common.plot_settings import padded_range, series_bounds
from gui_common.theme import PRIMARY_ACTION_STYLE, STOP_ACTION_STYLE
from gui_common.workers import FramedSubprocessController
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

    def pass_preset_options(self):
        return [("Default pass", "default")]

    def external_batch_specs(self):
        return []

    def simulation_batch_specs(self):
        return []

    def ground_truth_presets(self):
        return {}

    def batch_config_from_config(self, config):
        return {
            "ext_batch_mode": getattr(config, "ext_batch_mode", "product"),
            "ext_param_ranges": getattr(config, "ext_param_ranges", {}) or {},
            "ext_param_rows": getattr(config, "ext_param_rows", []) or [],
            "sim_batch_mode": getattr(config, "sim_batch_mode", "product"),
            "sim_param_ranges": getattr(config, "sim_param_ranges", {}) or {},
            "sim_param_rows": getattr(config, "sim_param_rows", []) or [],
            "combine_mode": getattr(config, "combine_mode", "one_to_one"),
        }

    def populate_result_views(self, host, result, rows, param_keys):
        self.calls.append(("populate_result_views", len(rows), list(param_keys)))
        host.ax.clear()
        host.ax.setTitle("Fake results")

    def render_selected_result(self, host, row):
        self.calls.append(("render_selected_result", row.get("x_inferred")))
        host.traj_ax.clear()
        host.traj_ax.setTitle("Fake trajectory")

    def build_workflow_payload(
        self,
        *,
        true_params,
        passes,
        initial_kind,
        compute_hessian,
        optimizer,
        checkpoint_str,
        ground_truth_mode,
        ground_truth_file,
        ext_batch_mode="product",
        ext_param_ranges=None,
        ext_param_rows=None,
        sim_batch_mode="product",
        sim_param_ranges=None,
        sim_param_rows=None,
        combine_mode="one_to_one",
        **legacy,
    ):
        return {
            "true_params": dict(true_params),
            "passes": list(passes),
            "initial_kind": initial_kind,
            "compute_hessian": compute_hessian,
            "optimizer": optimizer,
            "checkpoint_str": checkpoint_str,
            "ground_truth_mode": ground_truth_mode,
            "ground_truth_file": ground_truth_file,
            "ext_batch_mode": ext_batch_mode,
            "ext_param_ranges": dict(ext_param_ranges or {}),
            "ext_param_rows": list(ext_param_rows or []),
            "sim_batch_mode": sim_batch_mode,
            "sim_param_ranges": dict(sim_param_ranges or {}),
            "sim_param_rows": list(sim_param_rows or []),
            "combine_mode": combine_mode,
            "base_int_params": dict(true_params),
            "sim_time_params": {"T_sim_max": 10.0},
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
        assert window.plot_settings.target_keys() == [
            "param::x::value", "param::x::error", "param::x::loss"
        ]
        assert window.tabs.cornerWidget() is window.plot_settings_button
        assert window.plot_tabs.count() == 1
        assert window.plot_tabs.tabText(0) == "x"
        assert window._table_to_passes() == [{
            "name": "Main",
            "params": ["x"],
            "data_filter": "all",
            "initial_guess": {},
            "fixed_params": {},
        }]
        assert window.opt_combo.currentText() == "fake_optimizer"
        assert (
            "configure_true_panel" in plugin.calls
        )
        window.plot_tabs.setCurrentIndex(0)
        APP.processEvents()
        assert window._active_plot_target == "param::x::error"

        result = {
            "results_summary": [
                {
                    "int_idx": 0,
                    "pass_index": 1,
                    "pass_name": "Main",
                    "n_conditions": 2,
                    "ext_params_list": [
                        {"A": 1e-3, "w0": 0.0, "psi": 1.5},
                        {"A": 1e-3, "w0": 1.0, "psi": 1.5},
                    ],
                    "sim_params_list": [{}, {}],
                    "status": "ok",
                    "converged": True,
                    "param_keys": ["x"],
                    "initial_guess": {"x": 1.0},
                    "x_true": 2.0,
                    "x_inferred": 1.5,
                    "x_rel_error": 0.25,
                    "x_sigma": 0.1,
                    "trajectory": {
                        "X_global": [[1.0], [1.5]],
                        "F_global": [2.5, 1.0],
                    },
                }
            ]
        }
        window.result = result
        window._populate_results(result)
        APP.processEvents()
        assert ("populate_result_views", 1, ["x"]) in plugin.calls
        assert ("render_selected_result", 1.5) in plugin.calls
        assert window.results_table.rowCount() == 1
        assert window.results_table.columnCount() == 7
        assert [
            window.results_table.horizontalHeaderItem(c).text()
            for c in range(7)
        ] == [
            "Parameter", "True", "Inferred", "Err%", "σ", "Pass",
            "Converged",
        ]
        assert [
            window.results_table.item(0, c).text() for c in range(7)
        ] == [
            "x", "2", "1.5", "25.00%", "1.000e-01",
            "Pass 1 · Main", "True",
        ]
        assert "Fake results" in window.ax.titleLabel.text
        window._set_active_result(0)
        APP.processEvents()
        assert "Fake trajectory" in window.traj_ax.titleLabel.text
    finally:
        window.close()


def test_filament_inverse_gui_layout_and_single_run_button():
    window = InverseWindow(FilamentInversePlugin())
    try:
        window.show()
        APP.processEvents()

        # Left panel: top Run/Stop action, outer scroll and footer actions.
        assert window.run_button.text() == "Run inference"
        assert window.run_button.styleSheet() == PRIMARY_ACTION_STYLE
        assert not hasattr(window, "cancel_button")
        assert window.run_button.y() < window.left_scroll.y()
        assert window.left_content.findChildren(QScrollArea) == []
        assert window.true_panel.isVisible()
        assert not window.gt_file_row_widget.isVisible()
        assert window.reset_button.text() == "Reset"
        assert window.btn_save_preset.text() == "Save preset"
        assert window.btn_load_preset.text() == "Load preset"
        assert not window.left_content.isAncestorOf(window.run_button)
        assert not window.left_content.isAncestorOf(window.reset_button)
        assert not window.left_content.isAncestorOf(window.btn_save_preset)
        assert not window.left_content.isAncestorOf(window.btn_load_preset)

        window.gt_mode_combo.setCurrentIndex(1)
        APP.processEvents()
        assert window.gt_file_row_widget.isVisible()
        window.gt_mode_combo.setCurrentIndex(0)
        APP.processEvents()
        assert not window.gt_file_row_widget.isVisible()

        # Experimental and Inference grouping boxes.
        assert window.experimental_box.title() == "Experimental Parameters"
        assert window.inference_box.title() == "Inference Parameters"
        assert window.experimental_box.isAncestorOf(window.ext_batch_box)
        assert window.experimental_box.isAncestorOf(window.sim_batch_box)
        assert window.experimental_box.isAncestorOf(window.combine_box)
        assert window.inference_box.isAncestorOf(window.pass_box)
        assert window.inference_box.isAncestorOf(window.opt_box)
        assert window.pass_box.title() == "Passes"
        assert window.combine_box.title() == "External-Simulation combination"
        assert window.ext_batch_toggle.left_button.text() == "Product"
        assert window.ext_batch_toggle.right_button.text() == "Rows"
        assert window.sim_batch_toggle.left_button.text() == "Product"
        assert window.sim_batch_toggle.right_button.text() == "Rows"
        assert window.combine_toggle.left_button.text() == "Product"
        assert window.combine_toggle.right_button.text() == "1-to-1"
        assert not hasattr(window, "ckpt_edit")
        assert not hasattr(window, "hess_text")

        # Passes table has an editable, default-prefilled initial-guess column.
        assert [
            window.passes_table.horizontalHeaderItem(c).text()
            for c in range(window.passes_table.columnCount())
        ] == [
            "Pass name", "Params to infer", "Data subset",
            "Initial guess", "Fixed params",
        ]
        assert [
            window.passes_table.cellWidget(r, 3).text()
            for r in range(window.passes_table.rowCount())
        ] == ["Sp4=0.1", "tau_b=0"]

        # Optimizer group title appears once; no duplicate inner caption.
        opt_box = window.opt_combo.parentWidget()
        assert opt_box.title() == "Optimizer"
        assert not any(
            "Optimizer" in label.text()
            for label in opt_box.findChildren(QLabel)
        )
        assert window.opt_combo.findText("identity_optimizer") < 0
        assert [
            window.opt_combo.itemText(i)
            for i in range(window.opt_combo.count())
        ] == [
            "basinhopping_optimizer",
            "dual_annealing_optimizer",
            "dual_annealing_optimizer_three_pass",
        ]
        assert window.compute_hess_cb.isVisible()

        # Right panel: one tab per parameter, each with three stacked plots.
        assert window.plot_tabs.count() == 2
        assert [
            window.plot_tabs.tabText(i)
            for i in range(window.plot_tabs.count())
        ] == ["Sp4", "tau_b"]
        assert window.plot_settings.target_keys() == [
            "param::Sp4::value", "param::Sp4::error", "param::Sp4::loss",
            "param::tau_b::value", "param::tau_b::error",
            "param::tau_b::loss",
        ]
        for param in ("Sp4", "tau_b"):
            view = window._param_views[param]
            glw = view["plot_widget"]
            assert glw.ci.layout.rowCount() == 3
            assert view["value"] is glw.ci.layout.itemAt(0, 0)
            assert view["error"] is glw.ci.layout.itemAt(1, 0)
            assert view["loss"] is glw.ci.layout.itemAt(2, 0)
        assert window.details_tabs.count() == 2
        assert window.details_tabs.tabText(0) == "Results"
        assert window.details_tabs.tabText(1) == "Log"
        assert window.details_tabs.isAncestorOf(window.results_table)
        assert window.details_tabs.isAncestorOf(window.log_edit)
        assert window.right_splitter.orientation().name == "Vertical"

        # Single button toggles Run inference / Stop inference styling.
        with patch.object(window.controller, "request_payload") as request:
            window._on_run_clicked()
            request.assert_called_once()
        window._on_started(7)
        assert window.run_button.text() == "Stop inference"
        assert window.run_button.styleSheet() == STOP_ACTION_STYLE
        assert window.run_button.isEnabled()
        window._on_cancelled(7)
        assert window.run_button.text() == "Run inference"
        assert window.run_button.styleSheet() == PRIMARY_ACTION_STYLE
        with patch.object(window.controller, "cancel") as cancel:
            window.controller._busy = True
            window._on_run_clicked()
            cancel.assert_called_once()
        window.controller._busy = False
    finally:
        window.close()


def test_filament_inverse_batch_editors_and_validation():
    window = InverseWindow(FilamentInversePlugin())
    try:
        window.show()
        APP.processEvents()
        assert [spec.key for spec in window._ext_grid_specs] == [
            "A", "w0", "psi"
        ]
        assert [spec.key for spec in window._sim_grid_specs] == [
            "T_min", "T_max", "N_T", "T_sim_max"
        ]
        assert window.ext_grid_box.title() == "Batch external parameters"
        assert window.sim_batch_box.title() == "Batch simulation parameters"
        assert window.ext_batch_toggle.value() == "product"
        assert window.sim_batch_toggle.value() == "product"
        assert window.combine_toggle.value() == "one_to_one"
        assert window.ext_product_widget.isVisible()
        assert not window.ext_rows_widget.isVisible()
        assert window.sim_product_widget.isVisible()
        assert not window.sim_rows_widget.isVisible()

        assert {
            key: edit.text()
            for key, edit in window.ext_product_edits.items()
        } == {"A": "0.001", "w0": "0", "psi": "0.5"}
        assert {
            key: edit.text()
            for key, edit in window.sim_product_edits.items()
        } == {
            "T_min": "0", "T_max": "10", "N_T": "200",
            "T_sim_max": "20",
        }
        assert "1 condition(s)" in window.ext_batch_summary.text()
        assert "1 condition(s)" in window.sim_batch_summary.text()
        assert "1 condition(s)" in window.combine_summary.text()

        default_cfg = window._build_config()
        assert default_cfg["ext_batch_mode"] == "product"
        assert default_cfg["ext_param_ranges"]["A"] == [1e-3]
        assert default_cfg["ext_param_ranges"]["w0"] == [0.0]
        assert default_cfg["ext_param_ranges"]["psi"] == pytest.approx([
            0.5 * np.pi
        ])
        assert default_cfg["sim_batch_mode"] == "product"
        assert default_cfg["sim_param_ranges"]["T_min"] == [0.0]
        assert default_cfg["sim_param_ranges"]["T_max"] == [10.0]
        assert default_cfg["sim_param_ranges"]["N_T"] == [200.0]
        assert default_cfg["sim_param_ranges"]["T_sim_max"] == [20.0]
        assert default_cfg["combine_mode"] == "one_to_one"

        # Product mode supports multi-valued per-parameter lists.
        window.ext_product_edits["A"].setText("1e-4, 5e-3")
        window.ext_product_edits["w0"].setText("0, 0.2, 1")
        window.ext_product_edits["psi"].setText("0, 0.25, -0.5")
        window.combine_toggle.left_button.click()  # cross-product
        APP.processEvents()
        assert window.combine_toggle.value() == "cross_product"
        assert "18 condition(s)" in window.ext_batch_summary.text()
        assert "18 condition(s)" in window.combine_summary.text()
        multi_cfg = window._build_config()
        assert multi_cfg["ext_batch_mode"] == "product"
        assert multi_cfg["ext_param_ranges"]["A"] == [1e-4, 5e-3]
        assert multi_cfg["ext_param_ranges"]["w0"] == [0.0, 0.2, 1.0]
        assert multi_cfg["ext_param_ranges"]["psi"] == pytest.approx([
            0.0, 0.25 * np.pi, -0.5 * np.pi
        ])
        assert multi_cfg["combine_mode"] == "cross_product"
        assert window._validated_batch_config()[0] is None

        # Empty product list is rejected in the summary and on run.
        window.ext_product_edits["A"].setText("")
        APP.processEvents()
        assert "Invalid batch" in window.ext_batch_summary.text()
        problem, _ = window._validated_batch_config()
        assert problem and "A" in problem
        with (
            patch("gui_common.inverse_window.QMessageBox.warning") as warn,
            patch.object(window.controller, "request_payload") as request,
        ):
            window._request_run()
            assert warn.call_count == 1
            request.assert_not_called()
        window.ext_product_edits["A"].setText("1e-4, 5e-3")

        # Switch external batch to explicit rows; one default row is seeded.
        window.ext_batch_toggle.right_button.click()
        APP.processEvents()
        assert window.ext_batch_toggle.value() == "rows"
        assert window.ext_rows_widget.isVisible()
        assert not window.ext_product_widget.isVisible()
        assert window.ext_rows_table.rowCount() == 1
        window.ext_add_row_btn.click()
        APP.processEvents()
        assert window.ext_rows_table.rowCount() == 2
        window.ext_remove_row_btn.click()
        APP.processEvents()
        assert window.ext_rows_table.rowCount() == 1

        # Simulation rows validate time grid, integer N_T and positive wall time.
        window.sim_batch_toggle.right_button.click()
        APP.processEvents()
        assert window.sim_rows_table.rowCount() == 1

        def _cell(table, row, col):
            item = table.item(row, col)
            assert item is not None
            return item

        sim_table = window.sim_rows_table
        _cell(sim_table, 0, 0).setText("10")
        _cell(sim_table, 0, 1).setText("5")
        APP.processEvents()
        problem, _ = window._validated_batch_config()
        assert problem and "T_max" in problem
        assert "Invalid batch" in window.sim_batch_summary.text()

        _cell(sim_table, 0, 0).setText("0")
        _cell(sim_table, 0, 1).setText("10")
        _cell(sim_table, 0, 2).setText("2.5")
        APP.processEvents()
        problem, _ = window._validated_batch_config()
        assert problem and "N_T" in problem

        _cell(sim_table, 0, 2).setText("200")
        _cell(sim_table, 0, 3).setText("0")
        APP.processEvents()
        problem, _ = window._validated_batch_config()
        assert problem and "T_sim_max" in problem

        _cell(sim_table, 0, 3).setText("20")
        APP.processEvents()
        assert window._validated_batch_config()[0] is None

        # 1-to-1 requires equal batch counts; cross-product does not.
        window.combine_toggle.right_button.click()
        APP.processEvents()
        window.ext_add_row_btn.click()
        APP.processEvents()
        problem, _ = window._validated_batch_config()
        assert problem and "1-to-1" in problem
        assert "Invalid combination" in window.combine_summary.text()
        window.combine_toggle.left_button.click()
        APP.processEvents()
        cfg = window._build_config()
        assert cfg["ext_batch_mode"] == "rows"
        assert cfg["sim_batch_mode"] == "rows"
        assert len(cfg["ext_param_rows"]) == 2
        assert len(cfg["sim_param_rows"]) == 1
        assert cfg["combine_mode"] == "cross_product"
    finally:
        window.close()


def test_filament_inverse_ground_truth_presets():
    window = InverseWindow(FilamentInversePlugin())
    try:
        window.show()
        APP.processEvents()
        assert set(window.gt_preset_actions) == {"simple", "batch"}
        assert window.gt_preset_button.isEnabled()
        assert window.gt_preset_actions["simple"].text().startswith("Simple")
        assert window.gt_preset_actions["batch"].text().startswith("Batch")

        window._apply_ground_truth_preset("batch")
        APP.processEvents()
        assert window.ext_batch_toggle.value() == "rows"
        assert window.sim_batch_toggle.value() == "rows"
        assert window.combine_toggle.value() == "one_to_one"
        assert window.ext_rows_table.rowCount() == 3
        assert window.sim_rows_table.rowCount() == 3
        assert "3 condition(s)" in window.ext_batch_summary.text()
        assert "3 condition(s)" in window.sim_batch_summary.text()
        assert "3 condition(s)" in window.combine_summary.text()

        ext_rows = window._parse_batch_rows("ext")
        assert [row["w0"] for row in ext_rows] == pytest.approx([0, 1, 2])
        for row in ext_rows:
            assert row["A"] == pytest.approx(1e-3)
            assert row["psi"] == pytest.approx(0.5 * np.pi)
        sim_rows = window._parse_batch_rows("sim")
        expected_sim = [
            (0.0, 10.0, 200, 20.0),
            (20.0 * np.pi, 40.0 * np.pi, 101, 20.0),
            (10.0 * np.pi, 20.0 * np.pi, 101, 20.0),
        ]
        for row, (t_min, t_max, n_t, wall) in zip(sim_rows, expected_sim):
            assert row["T_min"] == pytest.approx(t_min)
            assert row["T_max"] == pytest.approx(t_max)
            assert row["N_T"] == n_t
            assert row["T_sim_max"] == pytest.approx(wall)

        batch_cfg = window._build_config()
        assert batch_cfg["ext_batch_mode"] == "rows"
        assert batch_cfg["sim_batch_mode"] == "rows"
        assert batch_cfg["combine_mode"] == "one_to_one"
        assert batch_cfg["ext_param_ranges"] == {}
        assert batch_cfg["sim_param_ranges"] == {}
        assert len(batch_cfg["ext_param_rows"]) == 3
        assert len(batch_cfg["sim_param_rows"]) == 3
        for row, (t_min, t_max, n_t, wall) in zip(
            batch_cfg["sim_param_rows"], expected_sim
        ):
            assert row["T_min"] == pytest.approx(t_min)
            assert row["T_max"] == pytest.approx(t_max)
            assert row["N_T"] == n_t
            assert row["T_sim_max"] == pytest.approx(wall)

        window._apply_ground_truth_preset("simple")
        APP.processEvents()
        assert window.ext_batch_toggle.value() == "product"
        assert window.sim_batch_toggle.value() == "product"
        assert window.combine_toggle.value() == "one_to_one"
        assert {
            key: edit.text()
            for key, edit in window.ext_product_edits.items()
        } == {"A": "0.001", "w0": "0", "psi": "0.5"}
        assert {
            key: edit.text()
            for key, edit in window.sim_product_edits.items()
        } == {
            "T_min": "0", "T_max": "10", "N_T": "200",
            "T_sim_max": "20",
        }
        simple_cfg = window._build_config()
        assert simple_cfg["ext_batch_mode"] == "product"
        assert simple_cfg["ext_param_ranges"]["A"] == [1e-3]
        assert simple_cfg["ext_param_ranges"]["w0"] == [0.0]
        assert simple_cfg["ext_param_ranges"]["psi"] == pytest.approx([
            0.5 * np.pi
        ])
        assert simple_cfg["sim_param_ranges"]["T_min"] == [0.0]
        assert simple_cfg["sim_param_ranges"]["T_max"] == [10.0]
        assert simple_cfg["sim_param_ranges"]["N_T"] == [200.0]
        assert simple_cfg["sim_param_ranges"]["T_sim_max"] == [20.0]
    finally:
        window.close()


def test_filament_inverse_reset_and_preset_roundtrip(tmp_path):
    window = InverseWindow(FilamentInversePlugin())
    try:
        window.show()
        APP.processEvents()
        window.true_panel.set_values(
            {
                "Sp4": 0.5,
                "gamma": 3.0,
                "initial_kind": "Proximal bend",
            },
            emit=False,
        )
        window._on_panel_values_changed()
        window.opt_combo.setCurrentText("dual_annealing_optimizer")
        window.compute_hess_cb.setChecked(False)
        assert not hasattr(window, "ckpt_edit")
        # Legacy hidden checkpoint config still round-trips even though the
        # GUI no longer exposes a checkpoint-directory field.
        window._checkpoint_str = str(tmp_path / "ckpt")
        window.gt_mode_combo.setCurrentIndex(1)
        window.gt_file_edit.setText(str(tmp_path / "truth.json"))

        # Load a pass preset through the Load preset dropdown.
        single_idx = window.pass_preset_combo.findData("single_pass")
        assert single_idx > 0
        window.pass_preset_combo.setCurrentIndex(single_idx)
        APP.processEvents()
        assert window.pass_preset_combo.currentIndex() == 0
        assert window._table_to_passes() == [{
            "name": "Single",
            "params": ["Sp4", "tau_b"],
            "data_filter": "all",
            "initial_guess": {"Sp4": 0.1, "tau_b": 0.0},
            "fixed_params": {},
        }]

        # Author explicit external and simulation rows via the UI.
        window.ext_batch_toggle.right_button.click()
        APP.processEvents()
        ext_table = window.ext_rows_table
        ext_table.item(0, 0).setText("0.0001")
        ext_table.item(0, 1).setText("0")
        ext_table.item(0, 2).setText("0")
        window.ext_add_row_btn.click()
        APP.processEvents()
        ext_table.item(1, 0).setText("0.001")
        ext_table.item(1, 1).setText("0.3")
        ext_table.item(1, 2).setText("0.5")

        window.sim_batch_toggle.right_button.click()
        APP.processEvents()
        sim_table = window.sim_rows_table
        sim_table.item(0, 0).setText("1")
        sim_table.item(0, 1).setText("5")
        sim_table.item(0, 2).setText("50")
        sim_table.item(0, 3).setText("15")
        window.sim_add_row_btn.click()
        APP.processEvents()
        sim_table.item(1, 0).setText("2")
        sim_table.item(1, 1).setText("8")
        sim_table.item(1, 2).setText("80")
        sim_table.item(1, 3).setText("18")
        window.combine_toggle.left_button.click()
        APP.processEvents()

        preset_path = tmp_path / "inverse_preset.json"
        with patch(
            "gui_common.inverse_window.QFileDialog.getSaveFileName",
            return_value=(str(preset_path), ""),
        ):
            window._save_preset()
        assert preset_path.exists()
        saved = json.loads(preset_path.read_text())
        assert saved["ext_batch_mode"] == "rows"
        assert saved["sim_batch_mode"] == "rows"
        assert saved["combine_mode"] == "cross_product"
        assert saved["ext_param_ranges"] == {}
        assert saved["sim_param_ranges"] == {}
        assert saved["ext_param_rows"][0]["A"] == pytest.approx(1e-4)
        assert saved["ext_param_rows"][0]["psi"] == pytest.approx(0.0)
        assert saved["ext_param_rows"][1]["w0"] == pytest.approx(0.3)
        assert saved["ext_param_rows"][1]["psi"] == pytest.approx(
            0.5 * np.pi
        )
        assert saved["sim_param_rows"][0]["T_min"] == pytest.approx(1.0)
        assert saved["sim_param_rows"][0]["T_max"] == pytest.approx(5.0)
        assert saved["sim_param_rows"][0]["N_T"] == 50
        assert saved["sim_param_rows"][0]["T_sim_max"] == pytest.approx(15.0)
        assert saved["sim_param_rows"][1]["N_T"] == 80
        assert saved["true_params"]["Sp4"] == pytest.approx(0.5)
        assert saved["true_params"]["gamma"] == pytest.approx(3.0)
        assert saved["true_params"]["initial_kind"] == "Proximal bend"
        assert saved["initial_kind"] == "Proximal bend"
        assert saved["passes"] == [{
            "name": "Single",
            "params": ["Sp4", "tau_b"],
            "data_filter": "all",
            "initial_guess": {"Sp4": 0.1, "tau_b": 0.0},
            "fixed_params": {},
        }]
        assert saved["compute_hessian"] is False
        assert saved["optimizer"] == "dual_annealing_optimizer"
        assert saved["checkpoint_str"] == str(tmp_path / "ckpt")
        assert saved["ground_truth_mode"] == "file"
        assert saved["ground_truth_file"] == str(tmp_path / "truth.json")

        window._reset_all()
        APP.processEvents()
        assert window.true_panel.value("Sp4") == pytest.approx(1.0)
        assert window.true_panel.value("gamma") == pytest.approx(2.0)
        assert window.true_panel.value("initial_kind") == "Straight"
        assert window.opt_combo.currentText() == "basinhopping_optimizer"
        assert window.compute_hess_cb.isChecked() is True
        assert not hasattr(window, "ckpt_edit")
        assert window._build_config()["checkpoint_str"] == "./checkpoints_inverse"
        reset_passes = window._table_to_passes()
        assert reset_passes[0] == {
            "name": "Elastic",
            "params": ["Sp4"],
            "data_filter": "w0_min",
            "initial_guess": {"Sp4": 0.1},
            "fixed_params": {"tau_b": 0.0, "tau_s": 0.0},
        }
        assert reset_passes[1] == {
            "name": "Viscous",
            "params": ["tau_b"],
            "data_filter": "w0_gt_0",
            "initial_guess": {"tau_b": 0.0},
            "fixed_params": {},
        }
        assert len(window._table_to_passes()) == 2
        assert window.gt_mode_combo.currentIndex() == 0
        assert window.gt_file_edit.text() == ""
        assert window.ext_batch_toggle.value() == "product"
        assert window.sim_batch_toggle.value() == "product"
        assert window.combine_toggle.value() == "one_to_one"
        assert {
            key: edit.text()
            for key, edit in window.ext_product_edits.items()
        } == {"A": "0.001", "w0": "0", "psi": "0.5"}
        assert {
            key: edit.text()
            for key, edit in window.sim_product_edits.items()
        } == {
            "T_min": "0", "T_max": "10", "N_T": "200",
            "T_sim_max": "20",
        }

        with patch(
            "gui_common.inverse_window.QFileDialog.getOpenFileName",
            return_value=(str(preset_path), ""),
        ):
            window._load_preset()
        APP.processEvents()
        assert window.true_panel.value("Sp4") == pytest.approx(0.5)
        assert window.true_panel.value("gamma") == pytest.approx(3.0)
        assert window.true_panel.value("initial_kind") == "Proximal bend"
        assert window.opt_combo.currentText() == "dual_annealing_optimizer"
        assert window.compute_hess_cb.isChecked() is False
        assert not hasattr(window, "ckpt_edit")
        assert window._build_config()["checkpoint_str"] == str(tmp_path / "ckpt")
        assert window._table_to_passes()[0] == {
            "name": "Single",
            "params": ["Sp4", "tau_b"],
            "data_filter": "all",
            "initial_guess": {"Sp4": 0.1, "tau_b": 0.0},
            "fixed_params": {},
        }
        assert window.gt_mode_combo.currentIndex() == 1
        assert window.gt_file_edit.text() == str(tmp_path / "truth.json")
        assert window.ext_batch_toggle.value() == "rows"
        assert window.sim_batch_toggle.value() == "rows"
        assert window.combine_toggle.value() == "cross_product"
        loaded_ext = window._parse_batch_rows("ext")
        assert loaded_ext[0]["A"] == pytest.approx(1e-4)
        assert loaded_ext[0]["psi"] == pytest.approx(0.0)
        assert loaded_ext[1]["A"] == pytest.approx(1e-3)
        assert loaded_ext[1]["w0"] == pytest.approx(0.3)
        assert loaded_ext[1]["psi"] == pytest.approx(0.5 * np.pi)
        loaded_sim = window._parse_batch_rows("sim")
        assert loaded_sim[0]["T_min"] == pytest.approx(1.0)
        assert loaded_sim[0]["T_max"] == pytest.approx(5.0)
        assert loaded_sim[0]["N_T"] == 50
        assert loaded_sim[0]["T_sim_max"] == pytest.approx(15.0)
        assert loaded_sim[1]["T_min"] == pytest.approx(2.0)
        assert loaded_sim[1]["T_max"] == pytest.approx(8.0)
        assert loaded_sim[1]["N_T"] == 80
        assert loaded_sim[1]["T_sim_max"] == pytest.approx(18.0)
        loaded_cfg = window._build_config()
        assert loaded_cfg["ext_batch_mode"] == "rows"
        assert loaded_cfg["sim_batch_mode"] == "rows"
        assert loaded_cfg["combine_mode"] == "cross_product"
        assert len(loaded_cfg["ext_param_rows"]) == 2
        assert len(loaded_cfg["sim_param_rows"]) == 2

        # Legacy config JSON without batch fields migrates to product batches
        # sourced from the old true/panel/simulation fields.
        legacy = dict(saved)
        for key in (
            "ext_batch_mode", "ext_param_ranges", "ext_param_rows",
            "sim_batch_mode", "sim_param_ranges", "sim_param_rows",
            "combine_mode",
        ):
            legacy.pop(key, None)
        legacy["true_params"] = {
            **dict(saved["true_params"]),
            "A": 0.02,
            "w0": 0.0,
            "psi": -0.25 * np.pi,
        }
        legacy["base_ext_params"] = {
            **dict(saved.get("base_ext_params") or {}),
            "A": 0.02,
            "w0": 0.0,
            "psi": -0.25 * np.pi,
        }
        legacy["sim_time_params"] = {
            "T_min": 0.0,
            "T_max": 12.0,
            "N_T": 120,
            "T_sim_max": 21.0,
        }
        legacy_path = tmp_path / "legacy.json"
        legacy_path.write_text(json.dumps(legacy))
        with patch(
            "gui_common.inverse_window.QFileDialog.getOpenFileName",
            return_value=(str(legacy_path), ""),
        ):
            window._load_preset()
        APP.processEvents()
        assert window.ext_batch_toggle.value() == "product"
        assert window.sim_batch_toggle.value() == "product"
        assert window.combine_toggle.value() == "one_to_one"
        assert window.ext_product_edits["A"].text() == "0.02"
        assert window.ext_product_edits["psi"].text() == "-0.25"
        assert window.sim_product_edits["T_max"].text() == "12"
        assert window.sim_product_edits["N_T"].text() == "120"
        assert window.sim_product_edits["T_sim_max"].text() == "21"
    finally:
        window.close()


def _legend_labels(plot):
    legend = getattr(plot, "legend", None)
    if legend is None:
        return []
    return [
        str(getattr(label, "text", ""))
        for _sample, label in legend.items
    ]


def _named_curves(plot, name):
    return [
        item for item in plot.listDataItems()
        if callable(getattr(item, "name", None)) and item.name() == name
    ]


def test_filament_inverse_pass_initial_guess_editing_and_validation():
    window = InverseWindow(FilamentInversePlugin())
    try:
        window.show()
        APP.processEvents()
        assert window._table_to_passes()[0]["initial_guess"] == {
            "Sp4": pytest.approx(0.1)
        }
        assert window._table_to_passes()[1]["initial_guess"] == {
            "tau_b": pytest.approx(0.0)
        }

        window.passes_table.cellWidget(0, 3).setText("Sp4=2.5")
        window.passes_table.cellWidget(1, 3).setText("tau_b=0.25")
        passes = window._table_to_passes()
        assert passes[0]["initial_guess"] == {"Sp4": 2.5}
        assert passes[1]["initial_guess"] == {"tau_b": 0.25}
        cfg = window._build_config()
        assert cfg["passes"][0]["initial_guess"] == {"Sp4": 2.5}
        assert cfg["passes"][1]["initial_guess"] == {"tau_b": 0.25}

        # Invalid syntax, unknown parameters, and non-finite values are rejected.
        for bad_guess in ("Sp4=abc", "tau_b=1", "not-a-pair", "Sp4=nan"):
            window.passes_table.cellWidget(0, 3).setText(bad_guess)
            with pytest.raises(ValueError):
                window._table_to_passes()
            with (
                patch("gui_common.inverse_window.QMessageBox.warning") as warn,
                patch.object(window.controller, "request_payload") as request,
            ):
                window._request_run()
                assert warn.call_count == 1
                request.assert_not_called()

        # Blank cells fall back to plugin defaults when initial guesses are
        # rendered/prepared, and produce an empty per-pass override map.
        window.passes_table.cellWidget(0, 3).setText("")
        window.passes_table.cellWidget(1, 3).setText("")
        passes = window._table_to_passes()
        assert passes[0]["initial_guess"] == {}
        assert passes[1]["initial_guess"] == {}
        window._show_initial_guesses(window._build_config())
        APP.processEvents()
        assert window._live_buffers[(0, 1)]["initial_guess"] == {
            "Sp4": pytest.approx(0.1)
        }
        assert window._live_buffers[(0, 2)]["initial_guess"] == {
            "tau_b": pytest.approx(0.0)
        }
    finally:
        window.close()


def test_filament_inverse_results_table_plots_and_dynamic_targets():
    window = InverseWindow(FilamentInversePlugin())
    try:
        window.show()
        APP.processEvents()
        summary = [
            {
                "int_idx": 0,
                "pass_index": 1,
                "pass_name": "Elastic",
                "n_conditions": 2,
                "ext_params_list": [{}, {}],
                "sim_params_list": [{}, {}],
                "param_keys": ["Sp4"],
                "converged": True,
                "Sp4_true": 1.0,
                "Sp4_inferred": 0.4,
                "Sp4_rel_error": -0.6,
                "Sp4_sigma": 0.05,
                "initial_guess": {"Sp4": 0.1},
                "trajectory": {
                    "X_global": [[0.1], [0.2], [0.4]],
                    "F_global": [4.0, 2.0, 1.0],
                },
            },
            {
                "int_idx": 0,
                "pass_index": 2,
                "pass_name": "Coupled",
                "n_conditions": 2,
                "ext_params_list": [{}, {}],
                "sim_params_list": [{}, {}],
                "param_keys": ["Sp4", "tau_b"],
                "converged": False,
                "Sp4_true": 1.0,
                "Sp4_inferred": 0.9,
                "Sp4_rel_error": -0.1,
                "Sp4_sigma": 0.02,
                "tau_b_true": 0.5,
                "tau_b_inferred": 0.75,
                "tau_b_rel_error": 0.5,
                "tau_b_sigma": 0.1,
                "initial_guess": {"Sp4": 0.8, "tau_b": 0.25},
                "trajectory": {
                    "X_global": [[0.8, 0.25], [0.9, 0.75]],
                    "F_global": [1.5, 0.5],
                },
            },
        ]
        window._populate_results({"results_summary": summary})
        APP.processEvents()

        assert window.results_table.columnCount() == 7
        assert [
            window.results_table.horizontalHeaderItem(c).text()
            for c in range(7)
        ] == [
            "Parameter", "True", "Inferred", "Err%", "σ", "Pass",
            "Converged",
        ]
        rows = [
            [
                window.results_table.item(r, c).text()
                for c in range(7)
            ]
            for r in range(window.results_table.rowCount())
        ]
        assert rows == [
            ["Sp4", "1", "0.4", "-60.00%", "5.000e-02",
             "Pass 1 · Elastic", "True"],
            ["Sp4", "1", "0.9", "-10.00%", "2.000e-02",
             "Pass 2 · Coupled", "False"],
            ["tau_b", "0.5", "0.75", "50.00%", "1.000e-01",
             "Pass 2 · Coupled", "False"],
        ]

        assert [
            window.plot_tabs.tabText(i)
            for i in range(window.plot_tabs.count())
        ] == ["Sp4", "tau_b"]
        for param in ("Sp4", "tau_b"):
            view = window._param_views[param]
            assert view["plot_widget"].ci.layout.rowCount() == 3
            assert view["value"].titleLabel.text.startswith(param)
            assert view["error"].titleLabel.text.startswith(param)
        sp4_value = window._param_views["Sp4"]["value"]
        sp4_error = window._param_views["Sp4"]["error"]
        tau_value = window._param_views["tau_b"]["value"]
        tau_error = window._param_views["tau_b"]["error"]
        sp4_labels = _legend_labels(sp4_value)
        assert "Pass 1 (Elastic): initial guess" in sp4_labels
        assert "Pass 1 (Elastic): evolution" in sp4_labels
        assert "Pass 1 (Elastic): final inferred" in sp4_labels
        assert "Pass 2 (Coupled): initial guess" in sp4_labels
        assert "Pass 2 (Coupled): evolution" in sp4_labels
        assert "Pass 2 (Coupled): final inferred" in sp4_labels
        assert "True reference" in sp4_labels
        assert all(
            label == "True reference" or label.startswith("Pass ")
            for label in sp4_labels
        )
        assert set(_legend_labels(sp4_error)) == {
            "Pass 1 (Elastic)", "Pass 2 (Coupled)"
        }
        tau_labels = _legend_labels(tau_value)
        assert all(
            label == "True reference" or label.startswith("Pass 2 ")
            for label in tau_labels
        )
        assert _legend_labels(tau_error) == ["Pass 2 (Coupled)"]
        assert len(_named_curves(sp4_value, "Pass 1 (Elastic): evolution")) == 1
        assert _named_curves(sp4_value, "True reference")
        # Initial guess, two evolution points + current, final and true.
        sp4_value_steps = _named_curves(
            sp4_value, "Pass 1 (Elastic): evolution"
        )[0].getData()[0]
        np.testing.assert_allclose(sp4_value_steps, [0.0, 1.0, 2.0])
        assert len(sp4_error.listDataItems()) == 2

        sp4_loss = window._param_views["Sp4"]["loss"]
        assert sp4_loss.titleLabel.text == "Loss trajectory — Pass 1 (Elastic)"
        assert _legend_labels(sp4_loss) == ["Pass 1 (Elastic): loss"]
        assert window.step_slider.maximum() == 2

        # Selecting the tau_b row follows its parameter tab and loss pass.
        window.results_table.selectRow(2)
        APP.processEvents()
        assert window.plot_tabs.currentIndex() == 1
        tau_loss = window._param_views["tau_b"]["loss"]
        assert tau_loss.titleLabel.text == "Loss trajectory — Pass 2 (Coupled)"
        assert _legend_labels(tau_loss) == ["Pass 2 (Coupled): loss"]
        assert window.step_slider.maximum() == 1

        # Re-populating with fewer parameters unregisters stale plot targets.
        window._populate_results({"results_summary": [summary[0]]})
        APP.processEvents()
        assert [
            window.plot_tabs.tabText(i)
            for i in range(window.plot_tabs.count())
        ] == ["Sp4"]
        assert window.plot_settings.target_keys() == [
            "param::Sp4::value", "param::Sp4::error", "param::Sp4::loss"
        ]
    finally:
        window.close()


def test_filament_inverse_live_initial_and_evaluation_rendering():
    window = InverseWindow(FilamentInversePlugin())
    try:
        window.show()
        APP.processEvents()
        window._show_initial_guesses(window._build_config())
        APP.processEvents()

        assert [
            window.plot_tabs.tabText(i)
            for i in range(window.plot_tabs.count())
        ] == ["Sp4", "tau_b"]
        sp4_value = window._param_views["Sp4"]["value"]
        tau_value = window._param_views["tau_b"]["value"]
        assert _legend_labels(sp4_value) == [
            "Pass 1 (Elastic): initial guess", "True reference"
        ]
        assert _legend_labels(tau_value) == [
            "Pass 2 (Viscous): initial guess", "True reference"
        ]
        assert len(_named_curves(
            sp4_value, "Pass 1 (Elastic): initial guess"
        )) == 1
        assert window._param_views["Sp4"]["loss"].listDataItems() == []

        window._on_live({
            "type": "pass_start",
            "int_idx": 0,
            "pass_index": 1,
            "pass_name": "Elastic",
            "param_keys": ["Sp4"],
            "initial_guess": {"Sp4": 0.1},
            "n_conditions": 2,
        })
        window._on_live({
            "type": "evaluation",
            "int_idx": 0,
            "pass_index": 1,
            "param_keys": ["Sp4"],
            "x": [0.2],
            "loss": 4.0,
            "step": 1,
        })
        window._on_live({
            "type": "evaluation",
            "int_idx": 0,
            "pass_index": 1,
            "param_keys": ["Sp4"],
            "x": [0.35],
            "loss": 2.5,
            "step": 2,
        })
        APP.processEvents()

        labels = _legend_labels(sp4_value)
        assert "Pass 1 (Elastic): initial guess" in labels
        assert "Pass 1 (Elastic): evolution" in labels
        assert "Pass 1 (Elastic): current" in labels
        assert "True reference" in labels
        assert len(_named_curves(
            sp4_value, "Pass 1 (Elastic): evolution"
        )) == 1
        evolution = _named_curves(
            sp4_value, "Pass 1 (Elastic): evolution"
        )[0]
        np.testing.assert_allclose(evolution.getData()[0], [0.0, 1.0])
        np.testing.assert_allclose(
            evolution.getData()[1], [0.2, 0.35]
        )
        sp4_loss = window._param_views["Sp4"]["loss"]
        assert _legend_labels(sp4_loss) == ["Pass 1 (Elastic): loss"]
        np.testing.assert_allclose(
            _named_curves(sp4_loss, "Pass 1 (Elastic): loss")[0].getData()[0],
            [0.0, 1.0],
        )
        assert sp4_loss.titleLabel.text == "Loss trajectory (live)"

        # Final results replace the live preview with authoritative data.
        window._populate_results({"results_summary": [{
            "int_idx": 0,
            "pass_index": 1,
            "pass_name": "Elastic",
            "n_conditions": 2,
            "ext_params_list": [{}, {}],
            "sim_params_list": [{}, {}],
            "param_keys": ["Sp4"],
            "converged": True,
            "Sp4_true": 1.0,
            "Sp4_inferred": 0.35,
            "Sp4_rel_error": -0.65,
            "Sp4_sigma": 0.02,
            "initial_guess": {"Sp4": 0.1},
            "trajectory": {
                "X_global": [[0.1], [0.2], [0.35]],
                "F_global": [4.0, 2.5, 0.2],
            },
        }]})
        APP.processEvents()
        assert window.plot_tabs.count() == 1
        assert _named_curves(
            window._param_views["Sp4"]["value"],
            "Pass 1 (Elastic): final inferred",
        )
        assert window._param_views["Sp4"]["loss"].titleLabel.text == (
            "Loss trajectory — Pass 1 (Elastic)"
        )
    finally:
        window.close()


def test_framed_controller_decodes_live_and_result_frames():
    controller = FramedSubprocessController(
        backend_entry="fake.backend:run_inference"
    )
    try:
        live = []
        progress = []
        controller.live.connect(live.append)
        controller.progress.connect(progress.append)
        payload = {
            "type": "evaluation",
            "int_idx": 0,
            "pass_index": 1,
            "param_keys": ["Sp4"],
            "x": [0.25],
            "loss": 1.5,
            "step": 3,
        }
        encoded = base64.b64encode(
            pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
        ).decode("ascii")
        controller._handle_line(("__LIVE__" + encoded).encode("utf-8"))
        controller._handle_line(b"__PROGRESS__hello")
        assert live == [payload]
        assert progress == ["hello"]

        result = {"passed": 1}
        encoded_result = base64.b64encode(
            pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL)
        ).decode("ascii")
        controller._handle_line(
            ("__RESULT__" + encoded_result).encode("utf-8")
        )
        assert controller._result_payload == encoded_result
        assert live == [payload]
        assert progress == ["hello"]
    finally:
        controller.shutdown()


def test_filament_inverse_payload_batch_fields_and_legacy_kwargs():
    plugin = FilamentInversePlugin()
    cfg = plugin.default_config()
    passes = [dict(p) for p in cfg.passes]
    kwargs = dict(
        true_params=dict(cfg.true_params),
        passes=passes,
        initial_kind="Straight",
        compute_hessian=True,
        optimizer="basinhopping_optimizer",
        checkpoint_str="./checkpoints_inverse",
        ground_truth_mode="synthetic",
        ground_truth_file="",
        ext_batch_mode=cfg.ext_batch_mode,
        ext_param_ranges=cfg.ext_param_ranges,
        ext_param_rows=cfg.ext_param_rows,
        sim_batch_mode=cfg.sim_batch_mode,
        sim_param_ranges=cfg.sim_param_ranges,
        sim_param_rows=cfg.sim_param_rows,
        combine_mode=cfg.combine_mode,
    )
    simple = plugin.build_workflow_payload(**kwargs)
    assert simple["ext_batch_mode"] == "product"
    assert simple["ext_param_ranges"]["A"] == [1e-3]
    assert simple["ext_param_ranges"]["w0"] == [0.0]
    assert simple["ext_param_ranges"]["psi"] == pytest.approx([
        0.5 * np.pi
    ])
    assert simple["sim_batch_mode"] == "product"
    assert simple["sim_param_ranges"]["T_min"] == [0.0]
    assert simple["sim_param_ranges"]["T_max"] == [10.0]
    assert simple["sim_param_ranges"]["N_T"] == [200.0]
    assert simple["sim_param_ranges"]["T_sim_max"] == [20.0]
    assert simple["combine_mode"] == "one_to_one"
    assert simple["t_sim_max"] == 20.0
    assert simple["base_int_params"]["Sp4"] == pytest.approx(1.0)
    assert simple["base_ext_params"]["A"] == pytest.approx(1e-3)

    ext_rows = [
        {"A": 1e-3, "w0": 0.0, "psi": 0.5 * np.pi},
        {"A": 1e-3, "w0": 1.0, "psi": 0.5 * np.pi},
    ]
    sim_rows = [
        {"T_min": 0.0, "T_max": 10.0, "N_T": 200, "T_sim_max": 20.0},
        {
            "T_min": 20.0 * np.pi, "T_max": 40.0 * np.pi,
            "N_T": 101, "T_sim_max": 25.0,
        },
    ]
    custom_kwargs = dict(kwargs)
    custom_kwargs.update(
        ext_batch_mode="rows",
        ext_param_ranges={},
        ext_param_rows=ext_rows,
        sim_batch_mode="rows",
        sim_param_ranges={},
        sim_param_rows=sim_rows,
        combine_mode="cross_product",
        int_param_ranges={"Sp4": [1.0]},
    )
    custom = plugin.build_workflow_payload(**custom_kwargs)
    assert custom["ext_batch_mode"] == "rows"
    assert custom["ext_param_ranges"] == {}
    assert custom["ext_param_rows"] == ext_rows
    assert custom["sim_batch_mode"] == "rows"
    assert custom["sim_param_ranges"] == {}
    assert custom["sim_param_rows"] == sim_rows
    assert custom["combine_mode"] == "cross_product"
    assert custom["t_sim_max"] == pytest.approx(20.0)
    assert custom["int_param_ranges"] == {"Sp4": [1.0]}

    # Legacy dynamic/ext_grid_mode kwargs are accepted harmlessly.
    legacy = dict(kwargs)
    for key in (
        "ext_batch_mode", "ext_param_ranges", "ext_param_rows",
        "sim_batch_mode", "sim_param_ranges", "sim_param_rows",
        "combine_mode",
    ):
        legacy.pop(key)
    legacy_payload = plugin.build_workflow_payload(
        **legacy, dynamic=False, ext_grid_mode="custom"
    )
    assert legacy_payload["ext_batch_mode"] == "product"
    assert legacy_payload["sim_batch_mode"] == "product"
    assert legacy_payload["combine_mode"] == "one_to_one"
    assert legacy_payload["ext_param_ranges"]["w0"] == [0.0]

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
