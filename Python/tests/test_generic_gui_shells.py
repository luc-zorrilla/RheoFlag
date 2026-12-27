"""Offscreen checks that the generic shells are driven by model plugins."""

import base64
import json
import math
import os
import pickle
import warnings
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pyqtgraph as pg
import pytest
from PySide6.QtCore import (
    QAbstractAnimation,
    QEasingCurve,
    QPoint,
    QPointF,
    QPropertyAnimation,
    QRect,
    Qt,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QPainter,
    QWheelEvent,
)
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QGroupBox,
    QLabel,
    QScrollArea,
    QSlider,
    QWidget,
)

from gui_common.collapsible import (
    PANEL_SCROLL_DURATION_MS,
    CollapsibleGroupBox,
)
from gui_common.forward_window import ForwardWindow
from gui_common.inverse_display import format_inverse_number
from gui_common.inverse_window import InverseWindow
from gui_common.plot_settings import (
    format_number,
    padded_range,
)
from gui_common.theme import (
    BLUE,
    LOSS_COLOR,
    LOSS_PALETTE,
    ORANGE,
    PARAMETER_PALETTE,
    PRIMARY_ACTION_STYLE,
    PURPLE,
    SKY,
    STOP_ACTION_STYLE,
    YELLOW,
)
from gui_common.ui import (
    NoWheelComboBox,
    RichTextComboBox,
    RichTextHeaderView,
    RichTextItemDelegate,
    RichTextLineEdit,
    parameter_html,
    rich_text_width,
)
from gui_common.workers import FramedSubprocessController
from inference.inverse_gui.schema import InferenceConfig
from model_api.parameter_latex import parameter_latex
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
        host._populate_parameter_views(rows, param_keys)

    def render_selected_result(self, host, row):
        self.calls.append(("render_selected_result", row.get("x_inferred")))
        host._render_selected_result(row)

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
            "trajectory::parameters", "trajectory::loss",
        ]
        assert not hasattr(window, "plot_tabs")
        assert window._table_to_passes() == [{
            "name": "Main",
            "params": ["x"],
            "data_filter": "all",
            "initial_guess": {},
            "fixed_params": {},
        }]
        assert not hasattr(window, "step_slider")
        assert not hasattr(window, "step_label")
        assert window.opt_combo.currentText() == "fake_optimizer"
        assert "configure_true_panel" in plugin.calls
        assert window._active_plot_target == "trajectory::parameters"
        assert window.plot_mode_toggle.left_button.text() == "Value"
        assert window.plot_mode_toggle.right_button.text() == "Error"
        for button in (
            window.plot_mode_toggle.left_button,
            window.plot_mode_toggle.right_button,
        ):
            checked_font = QFont(button.font())
            checked_font.setBold(True)
            text_width = QFontMetrics(checked_font).horizontalAdvance(
                button.text()
            )
            assert button.width() >= text_width + 26
            assert button.width() >= button.sizeHint().width()
            assert button.height() >= button.sizeHint().height()
        assert window.value_plot.titleLabel.text == ""
        assert window.loss_plot.titleLabel.text == ""
        assert window.value_plot.getAxis("left").labelText == "inferred value"
        window.plot_mode_toggle.right_button.click()
        APP.processEvents()
        assert window._plot_mode == "error"
        assert window.value_plot.getAxis("left").labelText == "relative error"
        window.plot_mode_toggle.left_button.click()
        APP.processEvents()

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
        assert window.results_table.item(0, 0).text() == "x"
        assert [
            window.results_table.item(0, c).text() for c in range(7)
        ] == [
            "x", "2", "1.5", "25%", "0.1", "Main", "True",
        ]
        parameter_delegate = window.results_table.itemDelegateForColumn(0)
        assert isinstance(parameter_delegate, RichTextItemDelegate)
        assert (
            window.results_table.itemDelegateForColumn(1)
            is not parameter_delegate
        )
        fake_symbols = window._parameter_symbols
        assert parameter_delegate.rendered_html("x") == parameter_html(
            parameter_latex("x", fake_symbols),
            fake_symbols,
            font_px=13,
            include_single_letter=True,
        )
        assert "<img" in parameter_delegate.rendered_html("x")
        assert window._live_mode is False
        assert window.value_plot.titleLabel.text == ""
        assert window.loss_plot.titleLabel.text == ""
        assert _parameter_legend_labels(window) == ["x"]
        assert _loss_legend_labels(window) == ["Main"]
        fake_symbols = window._parameter_symbols
        x_display = parameter_latex("x", fake_symbols)
        assert window._plot_parameter_legend_entries[0]["display_label"] == (
            x_display
        )
        assert window._plot_loss_legend_entries[0]["display_label"] == "Main"
        assert parameter_html(
            x_display, fake_symbols, font_px=13
        ) in window.parameter_legend_label.text()
        assert parameter_html(
            "Main", fake_symbols, font_px=13
        ) in window.loss_legend_label.text()
        assert "(loss)" not in window.parameter_legend_label.text()
        assert "(loss)" not in window.loss_legend_label.text()
        assert _named_curves(window.value_plot, "x · Main")
        assert _named_curves(window.loss_plot, "Main · loss")
        window._set_active_result(0)
        APP.processEvents()
    finally:
        window.close()
    assert isinstance(FilamentForwardPlugin(), ForwardModelPlugin)
    assert isinstance(FilamentInversePlugin(), InverseModelPlugin)


def test_inverse_display_and_panel_formatting():
    assert format_inverse_number(None) == "—"
    assert format_inverse_number(float("nan")) == "nan"
    assert format_inverse_number(float("inf")) == "∞"
    assert format_inverse_number(float("-inf")) == "-∞"
    assert format_inverse_number("not-a-number") == "not-a-number"
    assert format_inverse_number(0) == "0"
    assert format_inverse_number(-0.0) == "0"
    assert format_inverse_number(1.0) == "1"
    assert format_inverse_number(1.23456) == "1.235"
    assert format_inverse_number(1.2300) == "1.23"
    assert format_inverse_number(-1.23456) == "-1.235"
    # Thresholds use the raw magnitude, not the already-rounded value.
    assert format_inverse_number(0.001) == "0.001"
    assert format_inverse_number(0.000999) == "9.99e-4"
    assert format_inverse_number(999999.9) == "999999.9"
    assert format_inverse_number(1e6) == "1e6"
    assert format_inverse_number(-1.23456e7) == "-1.235e7"

    from gui_common.parameter_panel import ParameterPanel

    schema = ParameterSchema(specs=(
        ParamSpec("n", "Main", "N", 1, 10_000_000, 1_234_567, integer=True),
        ParamSpec("x", "Main", "X", 0.0, 10.0, 1.23456789),
    ))
    forward_panel = ParameterPanel(schema)
    inverse_panel = ParameterPanel(
        schema, value_formatter=format_inverse_number
    )
    try:
        assert forward_panel._custom_formatter is False
        assert forward_panel._rows["x"]["editor"].text() == "1.2346"
        assert inverse_panel._custom_formatter is True
        assert inverse_panel._rows["n"]["editor"].text() == "1234567"
        assert inverse_panel._rows["x"]["editor"].text() == "1.235"
        assert inverse_panel.value("x") == 1.23456789
        inverse_panel._rows["x"]["editor"].editingFinished.emit()
        assert inverse_panel.value("x") == 1.23456789
    finally:
        forward_panel.deleteLater()
        inverse_panel.deleteLater()

    forward = ForwardWindow(FakeForwardPlugin())
    try:
        forward.show()
        APP.processEvents()
        assert forward.panel._custom_formatter is False
        assert forward.plot_settings.number_formatter is format_number
        forward.panel.set_values({"x": 1.23456789}, emit=False)
        assert forward.panel._rows["x"]["editor"].text() == "1.2346"
        assert forward.panel.value("x") == 1.23456789
    finally:
        forward.close()


def test_inverse_gui_rounding_preserves_full_precision():
    window = InverseWindow(FilamentInversePlugin())
    try:
        window.show()
        APP.processEvents()
        assert window.true_panel._custom_formatter is True
        assert window.plot_settings.number_formatter is format_inverse_number

        # True parameters: rounded display, exact stored value, and focus loss
        # without edits must not overwrite the exact value or emit changes.
        exact_true = 0.123456789
        window.true_panel.set_values({"Sp4": exact_true}, emit=False)
        true_editor = window.true_panel._rows["Sp4"]["editor"]
        assert true_editor.text() == "0.123"
        assert window.true_panel.value("Sp4") == exact_true
        assert window._build_config()["true_params"]["Sp4"] == exact_true
        emitted = []
        window.true_panel.valueChanged.connect(emitted.append)
        true_editor.editingFinished.emit()
        APP.processEvents()
        assert window.true_panel.value("Sp4") == exact_true
        assert emitted == []

        # An actual edit commits the exact typed value and normalizes display.
        true_editor.setText("0.23456")
        true_editor.editingFinished.emit()
        APP.processEvents()
        assert window.true_panel.value("Sp4") == 0.23456
        assert true_editor.text() == "0.235"
        assert emitted and emitted[-1]["Sp4"] == 0.23456
        true_editor.setText("bad")
        true_editor.editingFinished.emit()
        assert true_editor.text() == "0.235"
        assert window.true_panel.value("Sp4") == 0.23456

        # Batch product lists keep exact values behind rounded display text.
        window.ext_batch_toggle.left_button.click()
        window.sim_batch_toggle.left_button.click()
        APP.processEvents()
        ext_edit = window.ext_product_edits["A"]
        ext_edit.setText("0.123456789")
        ext_edit.editingFinished.emit()
        APP.processEvents()
        assert ext_edit.text() == "0.123"
        assert window._parse_batch_product("ext")["A"] == [0.123456789]
        assert window._build_config()["ext_param_ranges"]["A"] == [
            0.123456789
        ]
        ext_edit.editingFinished.emit()
        APP.processEvents()
        assert window._parse_batch_product("ext")["A"] == [0.123456789]

        # Loss-scan fields normalize on commit while config/payloads stay exact.
        window.loss_scan_min_edit.setText("0.123456789")
        window.loss_scan_min_edit.editingFinished.emit()
        APP.processEvents()
        assert window.loss_scan_min_edit.text() == "0.123"
        assert window._build_config()["loss_scan_min"] == 0.123456789
        step_exact = window._scan_edit_source(window.loss_scan_step_edit)
        step_text = window.loss_scan_step_edit.text()
        window.loss_scan_step_edit.editingFinished.emit()
        APP.processEvents()
        assert window.loss_scan_step_edit.text() == step_text
        assert window._scan_edit_source(window.loss_scan_step_edit) == (
            step_exact
        )

        # Pass guess/fixed mappings preserve exact values on load and focus loss.
        window._add_pass_spec({
            "name": "Precise",
            "params": ["Sp4"],
            "data_filter": "all",
            "initial_guess": {"Sp4": 0.123456789},
            "fixed_params": {"tau_b": 0.987654321},
        })
        APP.processEvents()
        col = window.passes_table.columnCount() - 1
        guess_widget = window.passes_table.cellWidget(3, col)
        fixed_widget = window.passes_table.cellWidget(4, col)
        assert guess_widget.text() == "Sp4=0.123"
        assert fixed_widget.text() == "tau_b=0.988"
        precise = window._table_to_passes()[-1]
        assert precise["initial_guess"]["Sp4"] == 0.123456789
        assert precise["fixed_params"]["tau_b"] == 0.987654321
        guess_widget.editingFinished.emit()
        fixed_widget.editingFinished.emit()
        precise = window._table_to_passes()[-1]
        assert precise["initial_guess"]["Sp4"] == 0.123456789
        assert precise["fixed_params"]["tau_b"] == 0.987654321

        guess_widget.setText("Sp4=0.23456")
        guess_widget.editingFinished.emit()
        fixed_widget.setText("tau_b=0.45678")
        fixed_widget.editingFinished.emit()
        assert guess_widget.text() == "Sp4=0.235"
        assert fixed_widget.text() == "tau_b=0.457"
        precise = window._table_to_passes()[-1]
        assert precise["initial_guess"]["Sp4"] == 0.23456
        assert precise["fixed_params"]["tau_b"] == 0.45678
        guess_widget.setText("Sp4=bad")
        guess_widget.editingFinished.emit()
        fixed_widget.setText("tau_b=bad")
        fixed_widget.editingFinished.emit()
        assert guess_widget.text() == "Sp4=0.235"
        assert fixed_widget.text() == "tau_b=0.457"

        # Plot settings show rounded values without changing exact state.
        key = "trajectory::parameters"
        window.plot_settings.update_state(
            key,
            x_auto=False,
            y_auto=False,
            x_min=0.123456789,
            x_max=1.987654321,
            y_min=-0.000123456789,
            y_max=1234567.89,
        )
        dialog = window.plot_settings.open_dialog(
            window, target_keys=[key], initial_key=key
        )
        try:
            APP.processEvents()
            assert dialog.x_min.text() == "0.123"
            assert dialog.x_max.text() == "1.988"
            assert dialog.y_min.text() == "-1.235e-4"
            assert dialog.y_max.text() == "1.235e6"

            state = window.plot_settings.state(key)
            original = (
                state.x_min, state.x_max, state.y_min, state.y_max
            )
            dialog.x_min.editingFinished.emit()
            dialog.x_max.editingFinished.emit()
            APP.processEvents()
            state = window.plot_settings.state(key)
            assert (
                state.x_min, state.x_max, state.y_min, state.y_max
            ) == original

            dialog.x_min.setText("0.2")
            dialog.x_min.editingFinished.emit()
            APP.processEvents()
            state = window.plot_settings.state(key)
            assert state.x_min == 0.2
            assert state.x_max == 1.987654321
            assert dialog.x_max.text() == "1.988"
        finally:
            dialog.close()
    finally:
        window.close()


def test_filament_inverse_gui_layout_and_single_run_button():
    window = InverseWindow(FilamentInversePlugin())
    try:
        window.show()
        APP.processEvents()

        # Left panel: top Run/Stop action, outer scroll and footer actions.
        assert window.windowTitle() == (
            "RheoFlag - live viscoelastic filament parameter inference"
        )
        title_label = window.findChild(QLabel, "appTitle")
        assert title_label is not None
        assert title_label.text() == window.windowTitle()
        assert window.status_label.objectName() == "statusLabel"
        assert window.status_label.parentWidget() is window.banner_widget
        assert title_label.parentWidget().objectName() == "appHeader"
        assert not window.statusBar().isVisible()
        assert not window.banner_widget.isVisible()
        height_before = window.height()
        window._show_status("**Summary** running")
        for _ in range(3):
            APP.processEvents()
        assert window.status_label.isVisible()
        assert window.banner_widget.isVisible()
        assert window.height() == height_before
        window._clear_status()
        APP.processEvents()
        assert not window.status_label.isVisible()
        assert not window.banner_widget.isVisible()
        assert window.run_button.text() == "Run inference"
        assert window.run_button.styleSheet() == PRIMARY_ACTION_STYLE
        assert not hasattr(window, "cancel_button")
        assert window.run_button.y() < window.left_scroll.y()
        assert window.left_content.findChildren(QScrollArea) == []
        assert window.true_panel.isVisible()
        assert window.gt_preset_button.text() == "Load preset"
        assert window.gt_preset_button.width() <= (
            window.gt_preset_button.fontMetrics().horizontalAdvance(
                "Load preset"
            ) + 30
        )
        gt_header = window.gt_box.header_button
        gt_preset = window.gt_preset_button
        assert gt_preset.parentWidget() is window.gt_box
        assert not window.gt_box.content_widget().isAncestorOf(gt_preset)
        assert gt_preset.geometry().left() >= gt_header.geometry().right()
        assert gt_preset.geometry().left() > (
            gt_header.geometry().left()
            + gt_header.fontMetrics().horizontalAdvance("Ground truth")
        )
        assert (
            abs(
                gt_preset.geometry().center().y()
                - gt_header.geometry().center().y()
            )
            <= 2
        )
        assert window.btn_load_preset is not gt_preset
        assert not hasattr(window, "gt_mode_combo")
        assert not hasattr(window, "gt_file_edit")
        assert not hasattr(window, "gt_file_row_widget")
        assert not hasattr(window, "gt_hint")
        gt_labels = [
            label.text() for label in window.true_panel.parentWidget()
            .findChildren(QLabel)
        ]
        assert not any("Ground-truth preset" in text for text in gt_labels)
        assert not any(
            "True Internal Parameters" in text for text in gt_labels
        )
        assert not any("Ground-truth source" in text for text in gt_labels)
        group_titles = [
            box.title() for box in window.findChildren(QGroupBox)
        ]
        assert group_titles.count("Internal parameters") == 1
        assert "Internal" not in group_titles
        assert window.reset_button.text() == "Reset"
        assert window.btn_save_preset.text() == "Save preset"
        assert window.btn_load_preset.text() == "Load preset"
        assert not window.left_content.isAncestorOf(window.run_button)
        assert not window.left_content.isAncestorOf(window.reset_button)
        assert not window.left_content.isAncestorOf(window.btn_save_preset)
        assert not window.left_content.isAncestorOf(window.btn_load_preset)

        # Experimental and Inference grouping boxes.
        assert window.experimental_box.title() == "Experimental Parameters"
        assert window.inference_box.title() == "Inference Parameters"
        assert window.experimental_box.isAncestorOf(window.ext_batch_box)
        assert window.experimental_box.isAncestorOf(window.sim_batch_box)
        assert window.experimental_box.isAncestorOf(window.combine_box)
        assert window.inference_box.isAncestorOf(window.pass_box)
        assert window.inference_box.isAncestorOf(window.opt_box)
        assert isinstance(window.pass_box, CollapsibleGroupBox)
        assert window.pass_box.title() == "Passes"
        assert window.pass_box.header_widget() is window.pass_preset_combo
        assert not window.pass_box.content_widget().isAncestorOf(
            window.pass_preset_combo
        )
        assert window.pass_preset_combo.parentWidget() is window.pass_box
        assert window.pass_preset_combo.isVisible()
        assert window.combine_box.title() == "External-Simulation combination"
        assert window.ext_batch_toggle.left_button.text() == "Product"
        assert window.ext_batch_toggle.right_button.text() == "Rows"
        assert window.sim_batch_toggle.left_button.text() == "Product"
        assert window.sim_batch_toggle.right_button.text() == "Rows"
        assert window.combine_toggle.left_button.text() == "Product"
        assert window.combine_toggle.right_button.text() == "1-to-1"
        assert window.ext_add_row_btn.text() == "Add"
        assert window.ext_remove_row_btn.text() == "Remove"
        assert window.sim_add_row_btn.text() == "Add"
        assert window.sim_remove_row_btn.text() == "Remove"
        window.ext_batch_toggle.right_button.click()
        window.sim_batch_toggle.right_button.click()
        APP.processEvents()
        assert window.ext_add_row_btn.x() < window.ext_remove_row_btn.x()
        assert window.sim_add_row_btn.x() < window.sim_remove_row_btn.x()
        window.ext_batch_toggle.left_button.click()
        window.sim_batch_toggle.left_button.click()
        APP.processEvents()
        assert "1 external - 1 simulation" in window.combine_summary.text()
        assert "(product)" not in window.combine_summary.text()
        inverse_labels = [
            label.text() for label in window.findChildren(QLabel)
        ]
        for removed in (
            "Ground-truth source:", "Ground-truth presets:",
            "Batch mode:", "Combination mode:", "Load preset:",
        ):
            assert not any(removed in text for text in inverse_labels)
        assert any(
            label.text() == "Parameter lists (comma-separated)"
            for label in window.findChildren(QLabel)
        )
        assert any(
            label.text() == "Rows (one condition per row)"
            for label in window.findChildren(QLabel)
        )
        plugin_symbols = FilamentInversePlugin().parameter_symbols()
        ext_product_labels = [
            label.text()
            for label in window.ext_product_widget.findChildren(QLabel)
            if label.textFormat() == Qt.TextFormat.RichText
        ]
        assert parameter_html(
            r"$A$", plugin_symbols, font_px=13
        ) in ext_product_labels
        assert parameter_html(
            r"$\omega_0$", plugin_symbols, font_px=13
        ) in ext_product_labels
        assert parameter_html(
            r"$\psi$ ($\times\pi$)", plugin_symbols, font_px=13
        ) in ext_product_labels
        sim_product_labels = [
            label.text()
            for label in window.sim_product_widget.findChildren(QLabel)
            if label.textFormat() == Qt.TextFormat.RichText
        ]
        for key in ("T_min", "T_max", "N_T", "T_sim_max"):
            assert parameter_html(
                parameter_latex(key, plugin_symbols),
                plugin_symbols,
                font_px=13,
            ) in sim_product_labels
        for table, keys in (
            (window.ext_rows_table, ("A", "w0", "psi")),
            (
                window.sim_rows_table,
                ("T_min", "T_max", "N_T", "T_sim_max"),
            ),
        ):
            header = table.horizontalHeader()
            assert isinstance(header, RichTextHeaderView)
            assert [
                table.horizontalHeaderItem(c).text()
                for c in range(len(keys))
            ] == list(keys)
            for key in keys:
                assert header._rich_delegate.rendered_html(key) == (
                    parameter_html(
                        parameter_latex(key, plugin_symbols),
                        plugin_symbols,
                        font_px=13,
                    )
                )
        assert not hasattr(window, "ckpt_edit")
        assert not hasattr(window, "hess_text")

        # Passes table is transposed: attributes are rows, passes are columns.
        pass_labels = [
            window.passes_table.verticalHeaderItem(r).text()
            for r in range(window.passes_table.rowCount())
        ]
        assert pass_labels == [
            r"$\mathrm{Name}$",
            r"$\mathrm{Infer}$",
            r"$\mathrm{Filter}$",
            r"$\mathrm{Guess}$",
            r"$\mathrm{Fixed}$",
        ]
        pass_header = window.passes_table.verticalHeader()
        assert isinstance(pass_header, RichTextHeaderView)
        for label in pass_labels:
            assert pass_header._rich_delegate.rendered_html(label) == (
                parameter_html(label, plugin_symbols, font_px=13)
            )
        expected_header_width = max(
            math.ceil(
                rich_text_width(
                    label, plugin_symbols, font=pass_header.font()
                )
            )
            for label in pass_labels
        ) + 18
        assert pass_header.width() == expected_header_width
        assert pass_header.width() < 80
        assert window._subset_to_filter("min(w0) (elastic)") == "w0_min"
        assert window._subset_to_filter("w0 = min(w0s) (elastic)") == (
            "w0_min"
        )
        assert not window.passes_table.horizontalHeader().isVisible()
        assert window.passes_table.columnCount() == 2
        assert [
            window.passes_table.cellWidget(3, c).text()
            for c in range(window.passes_table.columnCount())
        ] == ["Sp4=0.1", "tau_b=0"]
        rich_cells = [
            (1, 0, "Sp4"),
            (1, 1, "tau_b"),
            (3, 0, "Sp4=0.1"),
            (3, 1, "tau_b=0"),
            (4, 0, "tau_b=0, tau_s=0"),
        ]
        for row, col, raw in rich_cells:
            widget = window.passes_table.cellWidget(row, col)
            assert isinstance(widget, RichTextLineEdit)
            assert widget.text() == raw
            assert widget.rendered_html() == parameter_html(
                raw,
                plugin_symbols,
                font_px=widget._effective_font_px(),
            )
            assert "<img" in widget.rendered_html()
            assert not widget.grab().isNull()
        rich_edit = window.passes_table.cellWidget(1, 0)
        rich_edit.setFocus()
        APP.processEvents()
        rich_edit.grab()
        rich_edit.clearFocus()
        APP.processEvents()
        rich_edit.grab()
        filter_combo = window.passes_table.cellWidget(2, 0)
        assert isinstance(filter_combo, RichTextComboBox)
        filter_labels = [
            filter_combo.itemText(i) for i in range(filter_combo.count())
        ]
        assert filter_labels == [
            r"$\min(\omega_0)$ (elastic)",
            r"$\omega_0 = 0$ (elastic)",
            r"$\omega_0 > 0$ (viscous)",
            "all data",
        ]
        for label in filter_labels:
            assert filter_combo._rich_delegate.rendered_html(label) == (
                parameter_html(label, plugin_symbols, font_px=13)
            )
        # The default inference is a two-pass elastic + viscous fit.
        assert window._table_to_passes() == [{
            "name": "Elastic",
            "params": ["Sp4"],
            "data_filter": "w0_min",
            "initial_guess": {"Sp4": pytest.approx(0.1)},
            "fixed_params": {"tau_b": 0.0, "tau_s": 0.0},
        }, {
            "name": "Viscous",
            "params": ["tau_b"],
            "data_filter": "w0_gt_0",
            "initial_guess": {"tau_b": pytest.approx(0.0)},
            "fixed_params": {},
        }]
        assert window.passes_table.height() == (
            sum(
                window.passes_table.rowHeight(r)
                for r in range(window.passes_table.rowCount())
            ) + 2 * window.passes_table.frameWidth()
        )
        assert window.pass_box.height() == window.pass_box.sizeHint().height()
        sp4_spec = window.true_panel._rows["Sp4"]["spec"]
        sp4_frame = window.true_panel._rows["Sp4"]["frame"]
        sp4_label = sp4_frame.layout().itemAt(0).widget()
        sp4_slider = window.true_panel._rows["Sp4"]["slider"]
        sp4_editor = window.true_panel._rows["Sp4"]["editor"]
        assert sp4_spec.label == (
            r"Elasto-hydrodynamic timescale $\mathrm{Sp}^4$"
        )
        assert sp4_label.wordWrap()
        assert sp4_label.height() > window.true_panel._row_height
        assert window.true_panel._label_width > 158
        assert sp4_slider.width() == window.true_panel._slider_width
        assert sp4_slider.width() == 112
        assert sp4_editor.width() == window.true_panel._editor_width
        assert sp4_editor.width() == 68
        # Inverse-only compact layout keeps the narrow left panel scroll-free.
        assert window.true_panel._compact is True
        assert window.left_scroll.horizontalScrollBar().maximum() == 0
        assert (
            window.left_scroll.viewport().width()
            >= window.left_content.minimumSizeHint().width()
        )
        assert window.centralWidget().sizes()[0] <= 440

        # Optimizer group title appears once; no duplicate inner caption.
        opt_box = window.opt_combo.parentWidget()
        assert isinstance(opt_box, CollapsibleGroupBox)
        assert opt_box.title() == "Optimizer"
        assert opt_box.header_widget() is window.opt_combo
        assert not opt_box.content_widget().isAncestorOf(window.opt_combo)
        assert opt_box.content_widget().isAncestorOf(
            window.compute_hess_cb
        )
        assert not any(
            "Optimizer" in label.text()
            for label in opt_box.findChildren(QLabel)
        )
        assert window.opt_combo.findText("identity_optimizer") < 0
        assert [
            window.opt_combo.itemText(i)
            for i in range(window.opt_combo.count())
        ] == [
            "Basin-hopping",
            "Dual annealing",
            "Dual annealing (three-pass)",
            "L-BFGS-B",
            "Nelder-Mead",
            "Powell",
            "SLSQP",
        ]
        assert [
            window.opt_combo.itemData(i)
            for i in range(window.opt_combo.count())
        ] == [
            "basinhopping_optimizer",
            "dual_annealing_optimizer",
            "dual_annealing_optimizer_three_pass",
            "lbfgsb_optimizer",
            "nelder_mead_optimizer",
            "powell_optimizer",
            "slsqp_optimizer",
        ]
        assert window.opt_combo.currentText() == "Basin-hopping"
        assert window._current_optimizer() == "basinhopping_optimizer"
        assert window._build_config()["optimizer"] == (
            "basinhopping_optimizer"
        )
        assert window.compute_hess_cb.isVisible()
        assert window.compute_hess_cb.text() == "Compute final hessian"
        assert isinstance(window.opt_combo, NoWheelComboBox)
        assert isinstance(window.pass_preset_combo, NoWheelComboBox)
        assert isinstance(
            window.true_panel._rows["initial_kind"]["combo"],
            NoWheelComboBox,
        )
        original_optimizer_index = window.opt_combo.currentIndex()
        window.opt_combo.setFocus()
        APP.processEvents()
        wheel_event = _wheel_event()
        QApplication.sendEvent(window.opt_combo, wheel_event)
        assert window.opt_combo.currentIndex() == original_optimizer_index
        assert not wheel_event.isAccepted()
        opt_header = opt_box.header_button
        combo_center = window.opt_combo.geometry().center().y()
        header_center = opt_header.geometry().center().y()
        assert window.opt_layout.itemAt(0).widget() is window._optimizer_panel
        assert window.opt_layout.itemAt(
            window.opt_layout.count() - 1
        ).widget() is window.compute_hess_cb
        assert window.compute_hess_cb.y() >= window._optimizer_panel.y() + (
            window._optimizer_panel.height()
        )
        check_center = window.compute_hess_cb.mapTo(
            opt_box, window.compute_hess_cb.rect().center()
        ).y()
        assert window.opt_combo.geometry().left() >= opt_header.geometry().right()
        assert abs(combo_center - header_center) <= 4
        assert check_center > combo_center
        assert window.opt_combo.width() >= max(
            window.opt_combo.fontMetrics().horizontalAdvance(
                window.opt_combo.itemText(i)
            )
            for i in range(window.opt_combo.count())
        )

        # Right panel: one linked two-subplot pane, no tabs or titles.
        assert not hasattr(window, "plot_tabs")
        assert not hasattr(window, "tabs")
        assert window.plot_settings.target_keys() == [
            "trajectory::parameters", "trajectory::loss",
        ]
        assert window.plot_widget.ci.layout.rowCount() == 2
        assert window.value_plot is window.plot_widget.ci.layout.itemAt(0, 0)
        assert window.loss_plot is window.plot_widget.ci.layout.itemAt(1, 0)
        assert window.value_plot.titleLabel.text == ""
        assert window.loss_plot.titleLabel.text == ""
        assert window.value_plot.getAxis("bottom").style["showValues"] is False
        assert window.loss_plot.getAxis("bottom").labelText == "optimizer step"
        assert window.loss_plot.getAxis("left").labelText == "loss"
        assert window.plot_settings_button.parentWidget() is not None
        assert window.details_tabs.count() == 2
        assert window.details_tabs.tabText(0) == "Results"
        assert window.details_tabs.tabText(1) == "Log"
        assert window.details_tabs.isAncestorOf(window.results_table)
        assert window.details_tabs.isAncestorOf(window.log_edit)
        assert window.right_splitter.orientation().name == "Vertical"
        assert not window.details_tabs.isVisible()
        assert window.details_tabs.height() == 0
        assert window.right_splitter.sizes()[1] == 0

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

        # Passes and Optimizer collapse to their headers and restore cleanly.
        pass_expanded = window.pass_box.height()
        window.pass_box.set_collapsed(True)
        for _ in range(5):
            APP.processEvents()
        assert window.pass_box.height() < pass_expanded
        assert window.pass_box.height() == window.pass_box.sizeHint().height()
        assert not window.pass_preset_combo.isVisible()
        window.pass_box.set_collapsed(False)
        for _ in range(5):
            APP.processEvents()
        assert window.pass_box.height() == pass_expanded
        assert window.pass_preset_combo.isVisible()

        opt_expanded = window.opt_box.height()
        window.opt_box.set_collapsed(True)
        for _ in range(5):
            APP.processEvents()
        assert window.opt_box.height() < opt_expanded
        assert window.opt_box.height() == window.opt_box.sizeHint().height()
        assert not window.opt_combo.isVisible()
        assert not window.compute_hess_cb.isVisible()
        window.opt_box.set_collapsed(False)
        for _ in range(5):
            APP.processEvents()
        assert window.opt_box.height() == opt_expanded
        assert window.opt_combo.isVisible()
        assert window.compute_hess_cb.isVisible()

        # Expanding a panel smoothly scrolls its title to the viewport top,
        # clamped to the available scroll range.
        previous = getattr(window.left_scroll, "_panel_scroll_animation", None)
        if previous is not None:
            previous.stop()
        scroll_bar = window.left_scroll.verticalScrollBar()
        scroll_bar.setValue(0)
        window.inference_box.set_collapsed(True)
        for _ in range(5):
            APP.processEvents()
        window.inference_box.set_collapsed(False)
        for _ in range(5):
            APP.processEvents()
        animation = getattr(
            window.left_scroll, "_panel_scroll_animation", None
        )
        assert isinstance(animation, QPropertyAnimation)
        header_y = window.inference_box.header_button.mapTo(
            window.left_content, QPoint(0, 0)
        ).y()
        expected_target = min(scroll_bar.maximum(), header_y)
        assert animation.startValue() == 0
        assert animation.endValue() == expected_target
        assert animation.state() == QAbstractAnimation.State.Running
        assert animation.easingCurve().type() == QEasingCurve.Type.OutCubic
        QTest.qWait(PANEL_SCROLL_DURATION_MS + 120)
        APP.processEvents()
        assert animation.state() == QAbstractAnimation.State.Stopped
        assert scroll_bar.value() == expected_target
    finally:
        window.close()


def test_inverse_results_log_zero_height_growth_and_clear():
    window = InverseWindow(FilamentInversePlugin())
    try:
        window.show()
        APP.processEvents()
        assert not window.details_tabs.isVisible()
        assert window.details_tabs.height() == 0
        assert window.right_splitter.sizes()[1] == 0

        def assert_bottom_anchored():
            assert window.details_tabs.geometry().bottom() == (
                window.right_splitter.contentsRect().bottom()
            )

        # A log line reveals the panel sized for one Results row.
        window._append_log("processing")
        APP.processEvents()
        assert window.details_tabs.isVisible()
        assert window.details_tabs.height() == (
            window._details_section_height(1)
        )
        assert_bottom_anchored()

        summary = [
            {
                "int_idx": 0,
                "pass_index": 1,
                "pass_name": "Elastic",
                "n_conditions": 1,
                "ext_params_list": [{}],
                "sim_params_list": [{}],
                "param_keys": ["Sp4"],
                "converged": True,
                "Sp4_true": 1.0,
                "Sp4_inferred": 0.4,
                "Sp4_rel_error": 0.6,
                "Sp4_sigma": 0.05,
                "initial_guess": {"Sp4": 0.1},
                "trajectory": {
                    "X_global": [[0.1], [0.4]],
                    "F_global": [2.0, 1.0],
                },
            },
            {
                "int_idx": 0,
                "pass_index": 2,
                "pass_name": "Coupled",
                "n_conditions": 1,
                "ext_params_list": [{}],
                "sim_params_list": [{}],
                "param_keys": ["Sp4", "tau_b"],
                "converged": False,
                "Sp4_true": 1.0,
                "Sp4_inferred": 0.9,
                "Sp4_rel_error": 0.1,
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
        assert window.results_table.rowCount() == 3
        assert window.details_tabs.isVisible()
        assert window.details_tabs.height() == (
            window._details_section_height(3)
        )
        assert window.details_tabs.height() > (
            window._details_section_height(1)
        )
        assert window.results_table.viewport().height() >= (
            window.results_table.verticalHeader().length()
        )
        assert_bottom_anchored()

        # Resizing keeps the panel fitted and bottom-anchored.
        window.resize(1200, 780)
        APP.processEvents()
        assert window.details_tabs.height() == (
            window._details_section_height(3)
        )
        assert_bottom_anchored()

        # Additional log lines do not shrink the space needed by results.
        window._append_log("more log text")
        APP.processEvents()
        assert window.details_tabs.height() == (
            window._details_section_height(3)
        )
        assert_bottom_anchored()

        # Clearing the log keeps the panel while result rows remain.
        window._clear_log()
        APP.processEvents()
        assert window.details_tabs.isVisible()
        assert window.details_tabs.height() == (
            window._details_section_height(3)
        )
        assert_bottom_anchored()

        # Empty results with no log return to zero height.
        window._populate_results({"results_summary": []})
        APP.processEvents()
        assert window.results_table.rowCount() == 0
        assert not window.details_tabs.isVisible()
        assert window.details_tabs.height() == 0
        assert window.right_splitter.sizes()[1] == 0

        # A new log line reveals it again, and clearing hides it again.
        window._append_log("new run")
        APP.processEvents()
        assert window.details_tabs.isVisible()
        assert window.details_tabs.height() == (
            window._details_section_height(1)
        )
        assert_bottom_anchored()
        window._clear_log()
        APP.processEvents()
        assert not window.details_tabs.isVisible()
        assert window.details_tabs.height() == 0
        assert window.right_splitter.sizes()[1] == 0
    finally:
        window.close()


def test_parameter_panel_wrapping_and_width_fitting():
    from gui_common.parameter_panel import (
        COMPACT_LABEL_WRAP_WIDTH,
        COMPACT_SLIDER_WIDTH,
        LABEL_WRAP_WIDTH,
        SLIDER_WIDTH,
    )

    forward = ForwardWindow(FilamentForwardPlugin())
    try:
        forward.show()
        APP.processEvents()
        panel = forward.panel
        assert panel._compact is False
        assert panel._label_width == LABEL_WRAP_WIDTH
        assert panel._slider_width == SLIDER_WIDTH
        assert panel.preferred_width() <= panel.width()
        assert forward.panel_scroll.horizontalScrollBar().maximum() == 0
        assert {spec.group for spec in panel.specs} == {
            "Internal", "External", "Simulation",
        }
        assert {
            box.title() for box in panel._group_boxes.values()
        } == {"Internal", "External", "Simulation"}
        sp4_spec = panel._rows["Sp4"]["spec"]
        sp4_label = panel._rows["Sp4"]["frame"].layout().itemAt(0).widget()
        assert sp4_spec.label == (
            r"Elasto-hydrodynamic timescale $\mathrm{Sp}^4$"
        )
        assert sp4_label.wordWrap()
        assert sp4_label.sizeHint().height() > panel._row_height
        for key, row in panel._rows.items():
            label = row["frame"].layout().itemAt(0).widget()
            assert label.wordWrap(), key
            slider = row.get("slider")
            if isinstance(slider, QSlider) and not row["spec"].dial:
                assert slider.width() == SLIDER_WIDTH, key
    finally:
        forward.close()

    inverse = InverseWindow(FilamentInversePlugin())
    try:
        inverse.show()
        APP.processEvents()
        panel = inverse.true_panel
        assert panel._compact is True
        assert panel._label_width == COMPACT_LABEL_WRAP_WIDTH
        assert panel._slider_width == COMPACT_SLIDER_WIDTH
        assert panel.preferred_width() <= panel.width()
        assert inverse.left_scroll.horizontalScrollBar().maximum() == 0
        assert inverse.left_scroll.viewport().width() >= (
            inverse.left_content.minimumSizeHint().width()
        )
        sp4_spec = panel._rows["Sp4"]["spec"]
        sp4_label = panel._rows["Sp4"]["frame"].layout().itemAt(0).widget()
        assert sp4_spec.label == (
            r"Elasto-hydrodynamic timescale $\mathrm{Sp}^4$"
        )
        assert sp4_label.wordWrap()
        assert sp4_label.height() > panel._row_height
        for key, row in panel._rows.items():
            label = row["frame"].layout().itemAt(0).widget()
            assert label.wordWrap(), key
            slider = row.get("slider")
            if isinstance(slider, QSlider) and not row["spec"].dial:
                assert slider.width() == COMPACT_SLIDER_WIDTH, key
    finally:
        inverse.close()


def test_collapsible_panels_smooth_scroll_to_title():
    forward = ForwardWindow(FilamentForwardPlugin())
    try:
        forward.resize(900, 520)
        forward.show()
        APP.processEvents()
        groups = {
            panel.title(): panel
            for panel in forward.panel.findChildren(CollapsibleGroupBox)
        }
        assert {"Internal", "External", "Simulation"} <= set(groups)
        bar = forward.panel_scroll.verticalScrollBar()
        internal = groups["Internal"]

        # Collapsing scrolls upward to place the title at the viewport top.
        bar.setValue(bar.maximum())
        APP.processEvents()
        internal.set_collapsed(True)
        APP.processEvents()
        collapse = getattr(
            forward.panel_scroll, "_panel_scroll_animation", None
        )
        assert isinstance(collapse, QPropertyAnimation)
        header_y = internal.header_button.mapTo(
            forward.panel, QPoint(0, 0)
        ).y()
        assert collapse.endValue() == header_y
        assert collapse.endValue() < collapse.startValue()
        assert collapse.state() == QAbstractAnimation.State.Running
        assert collapse.easingCurve().type() == QEasingCurve.Type.OutCubic
        QTest.qWait(PANEL_SCROLL_DURATION_MS + 120)
        APP.processEvents()
        assert collapse.state() == QAbstractAnimation.State.Stopped
        assert bar.value() == header_y
        assert internal.header_button.mapTo(
            forward.panel_scroll.viewport(), QPoint(0, 0)
        ).y() == 0

        # Expanding scrolls to place the title at the viewport top.
        bar.setValue(0)
        APP.processEvents()
        internal.set_collapsed(False)
        APP.processEvents()
        animation = getattr(
            forward.panel_scroll, "_panel_scroll_animation", None
        )
        assert isinstance(animation, QPropertyAnimation)
        assert animation.endValue() == header_y
        assert animation.startValue() == 0
        assert animation.state() == QAbstractAnimation.State.Running
        assert animation.easingCurve().type() == QEasingCurve.Type.OutCubic
        QTest.qWait(PANEL_SCROLL_DURATION_MS + 120)
        APP.processEvents()
        assert animation.state() == QAbstractAnimation.State.Stopped
        assert bar.value() == header_y
        assert internal.header_button.mapTo(
            forward.panel_scroll.viewport(), QPoint(0, 0)
        ).y() == 0
    finally:
        forward.close()

    inverse = InverseWindow(FilamentInversePlugin())
    try:
        inverse.show()
        APP.processEvents()
        bar = inverse.left_scroll.verticalScrollBar()

        # Collapsing a top-level panel scrolls up to its title.
        gt_box = inverse.gt_box
        gt_header_y = gt_box.header_button.mapTo(
            inverse.left_content, QPoint(0, 0)
        ).y()
        bar.setValue(bar.maximum())
        APP.processEvents()
        gt_box.set_collapsed(True)
        APP.processEvents()
        collapse = getattr(
            inverse.left_scroll, "_panel_scroll_animation", None
        )
        assert isinstance(collapse, QPropertyAnimation)
        assert collapse.endValue() == gt_header_y
        assert collapse.endValue() < collapse.startValue()
        assert collapse.state() == QAbstractAnimation.State.Running
        QTest.qWait(PANEL_SCROLL_DURATION_MS + 120)
        APP.processEvents()
        assert collapse.state() == QAbstractAnimation.State.Stopped
        assert bar.value() == gt_header_y
        assert gt_box.header_button.mapTo(
            inverse.left_scroll.viewport(), QPoint(0, 0)
        ).y() == 0

        # Expanding a top-level panel aligns its title at the top.
        bar.setValue(0)
        APP.processEvents()
        gt_box.set_collapsed(False)
        APP.processEvents()
        gt_expand = getattr(
            inverse.left_scroll, "_panel_scroll_animation", None
        )
        assert isinstance(gt_expand, QPropertyAnimation)
        assert gt_expand.startValue() == 0
        assert gt_expand.endValue() == gt_header_y
        QTest.qWait(PANEL_SCROLL_DURATION_MS + 120)
        APP.processEvents()
        assert bar.value() == gt_header_y
        assert gt_box.header_button.mapTo(
            inverse.left_scroll.viewport(), QPoint(0, 0)
        ).y() == 0

        # A top-level collapsible panel aligns its title at the top.
        experimental = inverse.experimental_box
        experimental.set_collapsed(True)
        APP.processEvents()
        bar.setValue(0)
        APP.processEvents()
        experimental.set_collapsed(False)
        APP.processEvents()
        animation = getattr(
            inverse.left_scroll, "_panel_scroll_animation", None
        )
        assert isinstance(animation, QPropertyAnimation)
        header_y = experimental.header_button.mapTo(
            inverse.left_content, QPoint(0, 0)
        ).y()
        assert animation.startValue() == 0
        assert animation.endValue() == header_y
        assert animation.endValue() <= bar.maximum()
        assert animation.state() == QAbstractAnimation.State.Running
        assert animation.easingCurve().type() == QEasingCurve.Type.OutCubic
        QTest.qWait(PANEL_SCROLL_DURATION_MS + 120)
        APP.processEvents()
        assert animation.state() == QAbstractAnimation.State.Stopped
        assert bar.value() == header_y
        assert experimental.header_button.mapTo(
            inverse.left_scroll.viewport(), QPoint(0, 0)
        ).y() == 0

        # The nested Passes subpanel is wired to smooth scrolling too; its
        # target clamps to the available scrollbar range near the bottom.
        bar.setValue(0)
        APP.processEvents()
        inverse.pass_box.set_collapsed(True)
        APP.processEvents()
        bar.setValue(0)
        APP.processEvents()
        inverse.pass_box.set_collapsed(False)
        APP.processEvents()
        nested = getattr(
            inverse.left_scroll, "_panel_scroll_animation", None
        )
        assert isinstance(nested, QPropertyAnimation)
        pass_header_y = inverse.pass_box.header_button.mapTo(
            inverse.left_content, QPoint(0, 0)
        ).y()
        expected = min(bar.maximum(), pass_header_y)
        assert nested.startValue() == 0
        assert nested.endValue() == expected
        assert nested.state() == QAbstractAnimation.State.Running
        QTest.qWait(PANEL_SCROLL_DURATION_MS + 120)
        APP.processEvents()
        assert nested.state() == QAbstractAnimation.State.Stopped
        assert bar.value() == expected
        assert inverse.pass_box.header_button.mapTo(
            inverse.left_scroll.viewport(), QPoint(0, 0)
        ).y() == pass_header_y - expected

        # With a viewport short enough to scroll past Passes, collapsing the
        # nested subpanel also animates upward to its title.
        inverse.left_scroll.setFixedHeight(200)
        APP.processEvents()
        pass_header_y = inverse.pass_box.header_button.mapTo(
            inverse.left_content, QPoint(0, 0)
        ).y()
        bar.setValue(bar.maximum())
        APP.processEvents()
        inverse.pass_box.set_collapsed(True)
        APP.processEvents()
        nested_collapse = getattr(
            inverse.left_scroll, "_panel_scroll_animation", None
        )
        assert isinstance(nested_collapse, QPropertyAnimation)
        assert nested_collapse.endValue() == pass_header_y
        assert nested_collapse.endValue() < nested_collapse.startValue()
        assert nested_collapse.state() == QAbstractAnimation.State.Running
        QTest.qWait(PANEL_SCROLL_DURATION_MS + 120)
        APP.processEvents()
        assert nested_collapse.state() == QAbstractAnimation.State.Stopped
        assert bar.value() == pass_header_y
        assert inverse.pass_box.header_button.mapTo(
            inverse.left_scroll.viewport(), QPoint(0, 0)
        ).y() == 0
    finally:
        inverse.close()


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

        # The default config activates the two-pass batch preset.
        assert window.ext_batch_toggle.value() == "rows"
        assert window.sim_batch_toggle.value() == "rows"
        assert window.combine_toggle.value() == "one_to_one"
        assert not window.ext_product_widget.isVisible()
        assert window.ext_rows_widget.isVisible()
        assert not window.sim_product_widget.isVisible()
        assert window.sim_rows_widget.isVisible()
        assert window.ext_rows_table.rowCount() == 2
        assert window.sim_rows_table.rowCount() == 2
        for table in (window.ext_rows_table, window.sim_rows_table):
            assert table.height() < 120
            assert table.minimumHeight() == table.maximumHeight()
        two_row_height = window.ext_rows_table.height()
        assert "2 condition(s)" in window.ext_batch_summary.text()
        assert "2 condition(s)" in window.sim_batch_summary.text()
        assert "2 condition(s)" in window.combine_summary.text()

        ext_rows = window._parse_batch_rows("ext")
        assert [row["w0"] for row in ext_rows] == pytest.approx(
            [0.0, 1.0]
        )
        for row in ext_rows:
            assert row["A"] == pytest.approx(1e-3)
            assert row["psi"] == pytest.approx(0.5 * np.pi)
        expected_sim = [
            (0.0, 10.0, 200, 20.0),
            (10.0, 20.0, 101, 20.0),
        ]
        sim_rows = window._parse_batch_rows("sim")
        for row, (t_min, t_max, n_t, wall) in zip(
            sim_rows, expected_sim
        ):
            assert row["T_min"] == pytest.approx(t_min)
            assert row["T_max"] == pytest.approx(t_max)
            assert row["N_T"] == n_t
            assert row["T_sim_max"] == pytest.approx(wall)

        default_cfg = window._build_config()
        assert default_cfg["ext_batch_mode"] == "rows"
        assert default_cfg["sim_batch_mode"] == "rows"
        assert default_cfg["ext_param_ranges"] == {}
        assert default_cfg["sim_param_ranges"] == {}
        assert len(default_cfg["ext_param_rows"]) == 2
        assert len(default_cfg["sim_param_rows"]) == 2
        assert default_cfg["true_params"]["tau_b"] == pytest.approx(1.0)
        assert [p["name"] for p in default_cfg["passes"]] == [
            "Elastic", "Viscous",
        ]
        assert default_cfg["combine_mode"] == "one_to_one"

        # Switch to product mode and support multi-valued per-parameter lists.
        window.ext_batch_toggle.left_button.click()
        window.sim_batch_toggle.left_button.click()
        APP.processEvents()
        assert window.ext_batch_toggle.value() == "product"
        assert window.sim_batch_toggle.value() == "product"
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

        # Explicit rows retain the preset rows and can add/remove entries.
        window.ext_batch_toggle.right_button.click()
        APP.processEvents()
        assert window.ext_batch_toggle.value() == "rows"
        assert window.ext_rows_widget.isVisible()
        assert not window.ext_product_widget.isVisible()
        assert window.ext_rows_table.rowCount() == 2
        assert window.ext_rows_table.height() == two_row_height
        window.ext_add_row_btn.click()
        APP.processEvents()
        assert window.ext_rows_table.rowCount() == 3
        three_row_height = window.ext_rows_table.height()
        assert three_row_height > two_row_height
        window.ext_remove_row_btn.click()
        APP.processEvents()
        assert window.ext_rows_table.rowCount() == 2
        assert window.ext_rows_table.height() == two_row_height

        # Simulation rows validate time grid, integer N_T and positive wall time.
        window.sim_batch_toggle.right_button.click()
        APP.processEvents()
        assert window.sim_rows_table.rowCount() == 2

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
        assert len(cfg["ext_param_rows"]) == 3
        assert len(cfg["sim_param_rows"]) == 2
        assert cfg["combine_mode"] == "cross_product"

        # Optimal simulation rows derive time grids from external w0 values.
        window._reset_all()
        APP.processEvents()
        assert window.sim_optimal_btn.text() == "Optimal"
        assert not hasattr(window, "ext_optimal_btn")
        assert window.sim_optimal_btn.x() > window.sim_remove_row_btn.x()
        assert window.sim_optimal_btn.x() > window.sim_add_row_btn.x()
        window.ext_batch_toggle.right_button.click()
        APP.processEvents()
        ext_table = window.ext_rows_table
        assert ext_table.rowCount() == 2
        ext_table.item(0, 1).setText("0")
        ext_table.item(1, 1).setText("2.5")
        window.combine_toggle.left_button.click()
        APP.processEvents()
        assert window.combine_toggle.value() == "cross_product"
        window.sim_optimal_btn.click()
        APP.processEvents()
        assert window.sim_batch_toggle.value() == "rows"
        assert window.sim_rows_widget.isVisible()
        assert window.combine_toggle.value() == "one_to_one"
        assert window.sim_rows_table.rowCount() == 2
        rows = window._parse_batch_rows("sim")
        assert [
            (row["T_min"], row["T_max"], row["N_T"], row["T_sim_max"])
            for row in rows
        ] == pytest.approx([
            (0.0, 10.0, 200, 20.0),
            (4.0, 8.0, 101, 20.0),
        ])
        t0 = 1.0 / 2.5
        assert (rows[1]["T_max"] - rows[1]["T_min"]) / (
            rows[1]["N_T"] - 1
        ) == pytest.approx(t0 / 10.0)

        # Product external mode expands every w0 and preserves custom
        # T_sim_max from the current simulation defaults.
        window.ext_batch_toggle.left_button.click()
        window.sim_batch_toggle.left_button.click()
        APP.processEvents()
        window.ext_product_edits["w0"].setText("0, 4")
        window.sim_product_edits["T_sim_max"].setText("17")
        APP.processEvents()
        window.sim_optimal_btn.click()
        APP.processEvents()
        assert window.ext_batch_toggle.value() == "product"
        assert window.sim_batch_toggle.value() == "rows"
        assert window.combine_toggle.value() == "one_to_one"
        rows = window._parse_batch_rows("sim")
        assert window.sim_rows_table.rowCount() == 2
        assert [
            (row["T_min"], row["T_max"], row["N_T"], row["T_sim_max"])
            for row in rows
        ] == pytest.approx([
            (0.0, 10.0, 200, 17.0),
            (2.5, 5.0, 101, 17.0),
        ])
    finally:
        window.close()


def test_filament_inverse_reset_and_preset_roundtrip(tmp_path):
    window = InverseWindow(FilamentInversePlugin())
    try:
        window.show()
        APP.processEvents()
        # Ground-truth presets restore the built-in batch or simple defaults.
        assert set(window.gt_preset_actions) == {"simple", "batch"}
        assert window.gt_preset_button.isEnabled()
        assert window.gt_preset_actions["simple"].text().startswith("Simple")
        assert window.gt_preset_actions["batch"].text().startswith("Batch")
        window.true_panel.set_values({"tau_b": 0.25}, emit=False)
        window._apply_ground_truth_preset("batch")
        APP.processEvents()
        assert window.true_panel.value("tau_b") == pytest.approx(1.0)
        assert window.ext_batch_toggle.value() == "rows"
        assert window.sim_batch_toggle.value() == "rows"
        assert window.combine_toggle.value() == "one_to_one"
        assert window.ext_rows_table.rowCount() == 2
        assert window.sim_rows_table.rowCount() == 2
        assert "2 condition(s)" in window.ext_batch_summary.text()
        batch_cfg = window._build_config()
        assert batch_cfg["ext_batch_mode"] == "rows"
        assert batch_cfg["sim_batch_mode"] == "rows"
        assert len(batch_cfg["ext_param_rows"]) == 2
        assert len(batch_cfg["sim_param_rows"]) == 2
        window.gt_preset_actions["simple"].trigger()
        APP.processEvents()
        assert window.ext_batch_toggle.value() == "product"
        assert window.sim_batch_toggle.value() == "product"
        assert window.combine_toggle.value() == "one_to_one"
        simple_cfg = window._build_config()
        assert simple_cfg["ext_param_ranges"]["A"] == [1e-3]
        assert simple_cfg["sim_param_ranges"]["T_max"] == [10.0]

        window.true_panel.set_values(
            {
                "Sp4": 0.5,
                "gamma": 3.0,
                "initial_kind": "Proximal bend",
            },
            emit=False,
        )
        window._on_panel_values_changed()
        window._select_optimizer("dual_annealing_optimizer")
        assert window.opt_combo.currentText() == "Dual annealing"
        window.compute_hess_cb.setChecked(False)
        assert not hasattr(window, "ckpt_edit")
        # Legacy hidden checkpoint config still round-trips even though the
        # GUI no longer exposes a checkpoint-directory field.
        window._checkpoint_str = str(tmp_path / "ckpt")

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
        while ext_table.rowCount() > 1:
            ext_table.selectRow(ext_table.rowCount() - 1)
            window.ext_remove_row_btn.click()
            APP.processEvents()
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
        while sim_table.rowCount() > 1:
            sim_table.selectRow(sim_table.rowCount() - 1)
            window.sim_remove_row_btn.click()
            APP.processEvents()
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
        assert saved["ground_truth_mode"] == "synthetic"
        assert saved["ground_truth_file"] == ""

        window._reset_all()
        APP.processEvents()
        assert window.true_panel.value("Sp4") == pytest.approx(1.0)
        assert window.true_panel.value("tau_b") == pytest.approx(1.0)
        assert window.true_panel.value("gamma") == pytest.approx(2.0)
        assert window.true_panel.value("initial_kind") == "Straight"
        assert window.opt_combo.currentText() == "Basin-hopping"
        assert window._current_optimizer() == "basinhopping_optimizer"
        assert window.compute_hess_cb.isChecked() is True
        assert not hasattr(window, "ckpt_edit")
        assert window._build_config()["checkpoint_str"] == "./checkpoints_inverse"
        reset_passes = window._table_to_passes()
        assert reset_passes == [{
            "name": "Elastic",
            "params": ["Sp4"],
            "data_filter": "w0_min",
            "initial_guess": {"Sp4": 0.1},
            "fixed_params": {"tau_b": 0.0, "tau_s": 0.0},
        }, {
            "name": "Viscous",
            "params": ["tau_b"],
            "data_filter": "w0_gt_0",
            "initial_guess": {"tau_b": 0.0},
            "fixed_params": {},
        }]
        assert window.pass_preset_combo.findData("single_sp4") > 0
        assert window.pass_preset_combo.findData("two_pass") > 0
        assert window.pass_preset_combo.findData("single_pass") > 0
        assert window._build_config()["ground_truth_mode"] == "synthetic"
        assert window._build_config()["ground_truth_file"] == ""
        assert window.ext_batch_toggle.value() == "rows"
        assert window.sim_batch_toggle.value() == "rows"
        assert window.combine_toggle.value() == "one_to_one"
        assert window.ext_rows_table.rowCount() == 2
        assert window.sim_rows_table.rowCount() == 2
        reset_ext = window._parse_batch_rows("ext")
        assert [row["w0"] for row in reset_ext] == pytest.approx(
            [0.0, 1.0]
        )
        reset_sim = window._parse_batch_rows("sim")
        assert [
            (row["T_min"], row["T_max"], row["N_T"], row["T_sim_max"])
            for row in reset_sim
        ] == pytest.approx([
            (0.0, 10.0, 200, 20.0),
            (10.0, 20.0, 101, 20.0),
        ])

        with patch(
            "gui_common.inverse_window.QFileDialog.getOpenFileName",
            return_value=(str(preset_path), ""),
        ):
            window._load_preset()
        APP.processEvents()
        assert window.true_panel.value("Sp4") == pytest.approx(0.5)
        assert window.true_panel.value("gamma") == pytest.approx(3.0)
        assert window.true_panel.value("initial_kind") == "Proximal bend"
        assert window.opt_combo.currentText() == "Dual annealing"
        assert window._current_optimizer() == "dual_annealing_optimizer"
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
        assert window._build_config()["ground_truth_mode"] == "synthetic"
        assert window._build_config()["ground_truth_file"] == ""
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


def _legend_labels(window):
    return [
        str(entry.get("label", ""))
        for entry in getattr(window, "_plot_legend_entries", [])
    ]


def _parameter_legend_labels(window):
    return [
        str(entry.get("label", ""))
        for entry in getattr(window, "_plot_parameter_legend_entries", [])
    ]


def _loss_legend_labels(window):
    return [
        str(entry.get("label", ""))
        for entry in getattr(window, "_plot_loss_legend_entries", [])
    ]


def _named_curves(plot, name):
    return [
        item for item in plot.listDataItems()
        if callable(getattr(item, "name", None)) and item.name() == name
    ]


def _axis_draw_ticks(plot, orientation="bottom"):
    axis = plot.getAxis(orientation)
    image = QImage(8, 8, QImage.Format.Format_ARGB32)
    painter = QPainter(image)
    try:
        specs = axis.generateDrawSpecs(painter)
    finally:
        painter.end()
    assert specs is not None
    tick_specs, text_specs = specs[1], specs[2]
    return tick_specs, [text for _rect, _flags, text in text_specs]


def _loss_reference_lines(window):
    return [
        item for item in window.loss_plot.items
        if isinstance(item, pg.InfiniteLine)
    ]


def _plot_viewport_rect(graphics_widget, plot):
    vb_rect = plot.vb.sceneBoundingRect()
    top_left = graphics_widget.mapFromScene(vb_rect.topLeft())
    bottom_right = graphics_widget.mapFromScene(vb_rect.bottomRight())
    return QRect(top_left, bottom_right).normalized()


def test_filament_inverse_pass_initial_guess_editing_and_validation():
    window = InverseWindow(FilamentInversePlugin())
    try:
        window.show()
        APP.processEvents()
        two_pass_idx = window.pass_preset_combo.findData("two_pass")
        assert two_pass_idx > 0
        assert window.plugin.pass_presets()["two_pass"][1][
            "initial_guess"
        ] == {"tau_b": 0.0}
        assert window.config.passes == window.plugin.pass_presets()[
            "two_pass"
        ]
        window.pass_preset_combo.setCurrentIndex(two_pass_idx)
        APP.processEvents()
        assert window._table_to_passes()[0]["initial_guess"] == {
            "Sp4": pytest.approx(0.1)
        }
        assert window._table_to_passes()[1]["initial_guess"] == {
            "tau_b": pytest.approx(0.0)
        }

        window.passes_table.cellWidget(3, 0).setText("Sp4=2.5")
        window.passes_table.cellWidget(3, 1).setText("tau_b=0.25")
        passes = window._table_to_passes()
        assert passes[0]["initial_guess"] == {"Sp4": 2.5}
        assert passes[1]["initial_guess"] == {"tau_b": 0.25}
        cfg = window._build_config()
        assert cfg["passes"][0]["initial_guess"] == {"Sp4": 2.5}
        assert cfg["passes"][1]["initial_guess"] == {"tau_b": 0.25}

        # Invalid syntax, unknown parameters, and non-finite values are rejected.
        for bad_guess in ("Sp4=abc", "tau_b=1", "not-a-pair", "Sp4=nan"):
            window.passes_table.cellWidget(3, 0).setText(bad_guess)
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
        window.passes_table.cellWidget(3, 0).setText("")
        window.passes_table.cellWidget(3, 1).setText("")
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
        for render in (
            lambda: None,
            window._render_result_plots,
            window._reset_trajectory_empty,
        ):
            render()
            lines = _loss_reference_lines(window)
            assert len(lines) == 1
            line = lines[0]
            assert float(line.value()) == pytest.approx(0.0)
            assert line.angle == 0
            assert not line.movable
            assert line.pen.color().name().upper() == "#FFFFFF"
            assert line.pen.color().alpha() < 255
            assert line.pen.style() == Qt.PenStyle.DashLine
            assert line._trace_role == "reference"
        assert not any(
            isinstance(item, pg.InfiniteLine)
            for plot in (window.value_plot, window.loss_scan_plot)
            for item in plot.items
        )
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
                "Sp4_rel_error": 0.6,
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
                "Sp4_rel_error": 0.1,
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
        plugin_symbols = FilamentInversePlugin().parameter_symbols()

        assert window.results_table.columnCount() == 7
        cols = [
            "Parameter", "True", "Inferred", "Err%", "σ", "Pass",
            "Converged",
        ]
        assert [
            window.results_table.horizontalHeaderItem(c).text()
            for c in range(7)
        ] == cols
        rows = [
            [
                window.results_table.item(r, c).text()
                for c in range(7)
            ]
            for r in range(window.results_table.rowCount())
        ]
        assert rows == [
            ["Sp4", "1", "0.4", "60%", "0.05",
             "Elastic", "True"],
            ["Sp4", "1", "0.9", "10%", "0.02",
             "Coupled", "False"],
            ["tau_b", "0.5", "0.75", "50%", "0.1",
             "Coupled", "False"],
        ]
        assert window.details_tabs.height() == (
            window._details_section_height(3)
        )
        assert window.results_table.viewport().height() >= (
            window.results_table.verticalHeader().length()
        )
        # Every column is sized to the widest header/cell content; the
        # Parameter column is measured using its rendered math width.
        parameter_delegate = window.results_table.itemDelegateForColumn(0)
        assert isinstance(parameter_delegate, RichTextItemDelegate)
        assert (
            window.results_table.itemDelegateForColumn(1)
            is not parameter_delegate
        )
        for row in range(window.results_table.rowCount()):
            raw = window.results_table.item(row, 0).text()
            assert parameter_delegate.rendered_html(raw) == parameter_html(
                parameter_latex(raw, plugin_symbols),
                plugin_symbols,
                font_px=13,
                include_single_letter=True,
            )
        single_letter_html = parameter_delegate.rendered_html("A")
        assert single_letter_html == parameter_html(
            parameter_latex("A", plugin_symbols),
            plugin_symbols,
            font_px=13,
            include_single_letter=True,
        )
        assert "<img" in single_letter_html
        for col in range(window.results_table.columnCount()):
            texts = [rows[row][col] for row in range(len(rows))]
            if col == 0:
                needed = max(
                    parameter_delegate.rendered_width(
                        text, font=window.results_table.font()
                    )
                    for text in texts
                )
                needed = max(
                    needed,
                    window.results_table.horizontalHeader()
                    .fontMetrics()
                    .horizontalAdvance(cols[col]),
                )
            else:
                needed = max(
                    window.results_table.fontMetrics().horizontalAdvance(
                        text
                    )
                    for text in texts
                )
            assert window.results_table.columnWidth(col) >= needed

        assert not hasattr(window, "plot_tabs")
        assert window.plot_settings.target_keys() == [
            "trajectory::parameters", "trajectory::loss",
        ]
        assert window.value_plot.titleLabel.text == ""
        assert window.loss_plot.titleLabel.text == ""
        assert window.value_plot.getAxis("left").labelText == "inferred value"
        assert window.loss_plot.getAxis("left").labelText == "loss"
        assert window.loss_plot.getAxis("bottom").labelText == "optimizer step"
        assert np.allclose(
            window.loss_plot.vb.viewRange()[0],
            window.value_plot.vb.viewRange()[0],
        )
        window.value_plot.vb.setXRange(0.1, 0.4, padding=0)
        assert np.allclose(
            window.loss_plot.vb.viewRange()[0], (0.1, 0.4)
        )
        window.loss_plot.vb.setXRange(0.2, 0.8, padding=0)
        assert np.allclose(
            window.value_plot.vb.viewRange()[0], (0.2, 0.8)
        )
        window.plot_settings.update_state(
            window._PLOT_LOSS_KEY, x_auto=False, x_min=0.0, x_max=5.0
        )
        assert np.allclose(
            window.value_plot.vb.viewRange()[0], (0.0, 5.0)
        )
        assert np.allclose(
            window.loss_plot.vb.viewRange()[0], (0.0, 5.0)
        )
        assert window.plot_settings.state(
            window._PLOT_PARAM_KEY
        ).x_min == pytest.approx(0.0)
        assert window.plot_settings.state(
            window._PLOT_PARAM_KEY
        ).x_max == pytest.approx(5.0)
        window.plot_settings.reset_state(window._PLOT_PARAM_KEY)
        assert _parameter_legend_labels(window) == ["Sp4", "tau_b"]
        assert _loss_legend_labels(window) == ["Elastic", "Coupled"]
        assert [
            entry["display_label"]
            for entry in window._plot_parameter_legend_entries
        ] == [
            parameter_latex("Sp4", plugin_symbols),
            parameter_latex("tau_b", plugin_symbols),
        ]
        assert [
            entry["display_label"]
            for entry in window._plot_loss_legend_entries
        ] == ["Elastic", "Coupled"]
        for label in ("Sp4", "tau_b"):
            rendered = parameter_html(
                parameter_latex(label, plugin_symbols),
                plugin_symbols,
                font_px=13,
            )
            assert rendered in window.parameter_legend_label.text()
            assert rendered not in window.loss_legend_label.text()
        for label in ("Elastic", "Coupled"):
            rendered = parameter_html(
                label, plugin_symbols, font_px=13
            )
            assert rendered in window.loss_legend_label.text()
            assert rendered not in window.parameter_legend_label.text()
            assert f"{label} (loss)" not in window.loss_legend_label.text()
        assert "(loss)" not in window.parameter_legend_label.text()
        assert "(loss)" not in window.loss_legend_label.text()
        assert not _named_curves(
            window.value_plot, "Sp4 · Elastic · initial guess"
        )
        assert not _named_curves(
            window.value_plot, "tau_b · Coupled · initial guess"
        )

        # All passes/parameters are aggregated on the same two plots.
        elastic_sp4 = _named_curves(window.value_plot, "Sp4 · Elastic")
        assert len(elastic_sp4) == 1
        np.testing.assert_allclose(
            elastic_sp4[0].getData()[0], [0.0, 1.0, 2.0]
        )
        np.testing.assert_allclose(
            elastic_sp4[0].getData()[1], [0.1, 0.2, 0.4]
        )
        coupled_sp4 = _named_curves(
            window.value_plot, "Sp4 · Coupled"
        )
        assert len(coupled_sp4) == 1
        np.testing.assert_allclose(
            coupled_sp4[0].getData()[0], [0.0, 1.0]
        )
        np.testing.assert_allclose(
            coupled_sp4[0].getData()[1], [0.8, 0.9]
        )
        coupled_tau = _named_curves(
            window.value_plot, "tau_b · Coupled"
        )
        assert len(coupled_tau) == 1
        np.testing.assert_allclose(
            coupled_tau[0].getData()[1], [0.25, 0.75]
        )
        elastic_loss = _named_curves(
            window.loss_plot, "Elastic · loss"
        )
        assert len(elastic_loss) == 1
        np.testing.assert_allclose(
            elastic_loss[0].getData()[0], [0.0, 1.0, 2.0]
        )
        np.testing.assert_allclose(
            elastic_loss[0].getData()[1], [4.0, 2.0, 1.0]
        )
        coupled_loss = _named_curves(
            window.loss_plot, "Coupled · loss"
        )
        assert len(coupled_loss) == 1
        np.testing.assert_allclose(
            coupled_loss[0].getData()[1], [1.5, 0.5]
        )
        # Loss curves start purple and change colour for each new pass; all
        # data traces are solid, while truth references are dashed and 3 px.
        assert elastic_sp4[0].opts["pen"].color().name().upper() == (
            ORANGE.upper()
        )
        assert coupled_sp4[0].opts["pen"].color().name().upper() == (
            ORANGE.upper()
        )
        assert coupled_tau[0].opts["pen"].color().name().upper() != (
            PURPLE.upper()
        )
        assert elastic_loss[0].opts["pen"].color().name().upper() == (
            LOSS_PALETTE[0].upper()
        )
        assert coupled_loss[0].opts["pen"].color().name().upper() == (
            LOSS_PALETTE[1].upper()
        )
        assert LOSS_PALETTE[1].upper() != LOSS_PALETTE[0].upper()
        for curve in (
            elastic_sp4 + coupled_sp4 + coupled_tau
            + elastic_loss + coupled_loss
        ):
            assert curve.opts["pen"].style() == Qt.PenStyle.SolidLine
        truth_lines = [
            item for item in window.value_plot.items
            if isinstance(item, pg.InfiniteLine)
        ]
        assert len(truth_lines) == 2
        truth_by_pos = {
            round(float(line.value()), 6): line for line in truth_lines
        }
        sp4_truth = truth_by_pos[1.0]
        tau_truth = truth_by_pos[0.5]
        assert sp4_truth.pen.color().name().upper() == ORANGE.upper()
        assert tau_truth.pen.color().name().upper() == (
            window._param_color("tau_b").upper()
        )
        for line in (sp4_truth, tau_truth):
            assert line.pen.style() == Qt.PenStyle.DashLine
            assert line.pen.widthF() == pytest.approx(3.0)
            assert line.pen.color().alpha() < 255

        # Relative-error mode plots stepwise error per optimizer step.
        window.plot_mode_toggle.right_button.click()
        APP.processEvents()
        assert window._plot_mode == "error"
        assert window.value_plot.getAxis("left").labelText == (
            "relative error"
        )
        error_lines = [
            item for item in window.value_plot.items
            if isinstance(item, pg.InfiniteLine)
        ]
        assert len(error_lines) == 1
        assert error_lines[0].pen.color().alpha() < 255
        err_sp4 = _named_curves(window.value_plot, "Sp4 · Elastic")[0]
        np.testing.assert_allclose(
            err_sp4.getData()[1], [0.9, 0.8, 0.6]
        )
        err_tau = _named_curves(window.value_plot, "tau_b · Coupled")[0]
        np.testing.assert_allclose(err_tau.getData()[1], [0.5, 0.5])
        np.testing.assert_allclose(
            _named_curves(window.loss_plot, "Elastic · loss")[0]
            .getData()[1],
            [4.0, 2.0, 1.0],
        )
        window.plot_mode_toggle.left_button.click()
        APP.processEvents()

        # Table selection updates the active result but never filters plots.
        window.results_table.selectRow(2)
        APP.processEvents()
        assert _named_curves(window.value_plot, "Sp4 · Elastic")
        assert _named_curves(window.value_plot, "tau_b · Coupled")
        assert _named_curves(window.loss_plot, "Elastic · loss")

        # Re-populating with fewer parameters clears stale aggregate curves.
        window._populate_results({"results_summary": [summary[0]]})
        APP.processEvents()
        assert window.details_tabs.height() == (
            window._details_section_height(1)
        )
        assert window.results_table.viewport().height() >= (
            window.results_table.verticalHeader().length()
        )
        assert window.plot_settings.target_keys() == [
            "trajectory::parameters", "trajectory::loss",
        ]
        assert _parameter_legend_labels(window) == ["Sp4"]
        assert _loss_legend_labels(window) == ["Elastic"]
        assert _named_curves(window.value_plot, "Sp4 · Elastic")
        assert not _named_curves(window.value_plot, "Sp4 · Coupled")
        assert not _named_curves(window.value_plot, "tau_b · Coupled")
        assert window.value_plot.titleLabel.text == ""
        assert window.loss_plot.titleLabel.text == ""
    finally:
        window.close()


def test_filament_inverse_trajectory_rendering_and_initial_markers():
    window = InverseWindow(FilamentInversePlugin())
    try:
        window.show()
        APP.processEvents()
        trajectory = {
            "X_local": [
                np.array([[0.1]]),
                np.array([[0.2], [0.3]]),
            ],
            "F_local": [
                np.array([10.0]),
                np.array([8.0, 7.0]),
            ],
            "X_global": [
                np.array([0.1]),
                np.array([0.4]),
            ],
            "F_global": [9.0, 6.0],
        }
        window._populate_results({"results_summary": [{
            "int_idx": 0,
            "pass_index": 1,
            "pass_name": "Elastic",
            "n_conditions": 1,
            "param_keys": ["Sp4"],
            "converged": True,
            "Sp4_true": 1.0,
            "Sp4_inferred": 0.4,
            "Sp4_rel_error": 0.6,
            "Sp4_sigma": 0.05,
            "trajectory": trajectory,
        }]})
        APP.processEvents()

        curves = _named_curves(window.value_plot, "Sp4 · Elastic")
        assert len(curves) == 1
        # Unsuccessful local optimizations are omitted entirely. The best
        # local segment (lowest endpoint loss) resets step numbering and is
        # paired with its global endpoint by index.
        np.testing.assert_allclose(
            curves[0].getData()[0], [0.0, 1.0, 2.0]
        )
        np.testing.assert_allclose(
            curves[0].getData()[1], [0.2, 0.3, 0.4]
        )
        loss_curves = _named_curves(window.loss_plot, "Elastic · loss")
        assert len(loss_curves) == 1
        np.testing.assert_allclose(
            loss_curves[0].getData()[0], [0.0, 1.0, 2.0]
        )
        np.testing.assert_allclose(
            loss_curves[0].getData()[1], [8.0, 7.0, 6.0]
        )
        assert curves[0]._trace_role == "standard"
        assert curves[0].opts["symbol"] == "o"
        assert curves[0].opts["pen"].color().alpha() == 255
        assert loss_curves[0]._trace_role == "standard"
        assert loss_curves[0].opts["symbol"] == "o"
        assert loss_curves[0].opts["pen"].color().name().upper() == (
            LOSS_COLOR.upper()
        )
        markers = _named_curves(
            window.value_plot, "Sp4 · Elastic · global endpoint"
        )
        assert len(markers) == 1
        np.testing.assert_allclose(markers[0].getData()[0], [2.0])
        np.testing.assert_allclose(markers[0].getData()[1], [0.4])
        assert window.results_table.item(0, 5).text() == "Elastic"

        # Final rendering omits non-best local segments while trailing
        # global-only segments stay visible.
        dims_entry = {
            "int_idx": 0,
            "pass_index": 1,
            "pass_name": "Elastic",
            "param_keys": ["Sp4"],
            "Sp4_true": 1.0,
            "Sp4_inferred": 0.4,
            "Sp4_rel_error": 0.6,
            "trajectory": {
                "X_local": [
                    np.array([[0.1]]),
                    np.array([[0.2], [0.3]]),
                    np.array([[0.4]]),
                ],
                "F_local": [
                    np.array([9.0]),
                    np.array([8.0, 1.0]),
                    np.array([5.0]),
                ],
                "X_global": [
                    np.array([0.1]), np.array([0.5]), np.array([0.4]),
                    np.array([0.6]), np.array([0.7]),
                ],
                "F_global": [4.0, 0.5, 5.5, 3.0, 2.0],
            },
        }
        window._render_trajectory_entries([dims_entry], ["Sp4"])
        APP.processEvents()
        live_curves = _named_curves(window.value_plot, "Sp4 · Elastic")
        assert len(live_curves) == 4
        assert all(c._trace_role == "standard" for c in live_curves)

        window._populate_results({"results_summary": [dims_entry]})
        APP.processEvents()
        curves = _named_curves(window.value_plot, "Sp4 · Elastic")
        assert len(curves) == 2
        assert [c._trace_role for c in curves] == ["standard", "standard"]
        assert [c.opts["symbol"] for c in curves] == ["o", "o"]
        assert [len(c.getData()[0]) for c in curves] == [3, 2]
        assert curves[0].opts["pen"].color().name().upper() == ORANGE.upper()
        markers = _named_curves(
            window.value_plot, "Sp4 · Elastic · global endpoint"
        )
        assert len(markers) == 1
        np.testing.assert_allclose(markers[0].getData()[0], [2.0])
        np.testing.assert_allclose(markers[0].getData()[1], [0.5])
        loss_curves = _named_curves(window.loss_plot, "Elastic · loss")
        assert len(loss_curves) == 2
        assert all(c.opts["symbol"] == "o" for c in loss_curves)
        assert all(
            c.opts["pen"].color().name().upper() == LOSS_COLOR.upper()
            and c.opts["pen"].color().alpha() == 255
            for c in loss_curves
        )

        # Initial guess markers require the first local segment to begin at
        # the guess itself.
        marker_trajectory = {
            "X_local": [
                np.array([[0.2], [0.4]]),
                np.array([[0.1], [0.3]]),
            ],
            "F_local": [
                np.array([8.0, 5.0]),
                np.array([4.0, 1.0]),
            ],
            "X_global": [np.array([0.4]), np.array([0.3])],
            "F_global": [5.0, 1.0],
        }
        for guess, expect_marker in ((0.1, True), (0.2, False)):
            window._populate_results({"results_summary": [{
                "int_idx": 0,
                "pass_index": 1,
                "pass_name": "Elastic",
                "param_keys": ["Sp4"],
                "converged": True,
                "Sp4_true": 1.0,
                "Sp4_inferred": 0.3,
                "Sp4_rel_error": 0.7,
                "Sp4_sigma": 0.05,
                "initial_guess": {"Sp4": guess},
                "trajectory": marker_trajectory,
            }]})
            APP.processEvents()
            guess_markers = _named_curves(
                window.value_plot, "Sp4 · Elastic · initial guess"
            )
            assert bool(guess_markers) is expect_marker
            if expect_marker:
                np.testing.assert_allclose(
                    guess_markers[0].getData()[0], [0.0]
                )
                np.testing.assert_allclose(
                    guess_markers[0].getData()[1], [guess]
                )

        flat_entry = {
            "pass_name": "Elastic",
            "param_keys": ["Sp4"],
            "Sp4_true": 1.0,
            "initial_guess": {"Sp4": 0.1},
            "trajectory": {
                "X_global": [[0.1], [0.35]],
                "F_global": [4.0, 1.0],
            },
        }
        window._render_trajectory_entries([flat_entry], ["Sp4"])
        APP.processEvents()
        flat_markers = _named_curves(
            window.value_plot, "Sp4 · Elastic · initial guess"
        )
        assert len(flat_markers) == 1
        np.testing.assert_allclose(flat_markers[0].getData()[0], [0.0])
        np.testing.assert_allclose(flat_markers[0].getData()[1], [0.1])

        base = {
            "int_idx": 0,
            "pass_index": 1,
            "pass_name": "Elastic",
            "param_keys": ["Sp4"],
            "Sp4_true": 1.0,
            "Sp4_inferred": 0.3,
            "Sp4_rel_error": 0.7,
            "Sp4_sigma": 0.05,
            "initial_guess": {"Sp4": 0.1},
        }
        global_only = dict(base)
        global_only["trajectory"] = {
            "X_global": [[0.1], [0.2], [0.3]],
            "F_global": [4.0, 2.0, 1.0],
        }
        window._populate_results({"results_summary": [global_only]})
        APP.processEvents()
        assert not _named_curves(
            window.value_plot, "Sp4 · Elastic · initial guess"
        )

        local_elsewhere = dict(base)
        local_elsewhere["trajectory"] = {
            "X_local": [[0.2], [0.3]],
            "F_local": [3.0, 1.0],
            "X_global": [[0.1], [0.2]],
            "F_global": [4.0, 2.5],
        }
        window._populate_results({"results_summary": [local_elsewhere]})
        APP.processEvents()
        assert not _named_curves(
            window.value_plot, "Sp4 · Elastic · initial guess"
        )

        local_from_guess = dict(base)
        local_from_guess["trajectory"] = {
            "X_local": [[0.1], [0.2], [0.3]],
            "F_local": [4.0, 2.0, 1.0],
        }
        window._populate_results({"results_summary": [local_from_guess]})
        APP.processEvents()
        guess_markers = _named_curves(
            window.value_plot, "Sp4 · Elastic · initial guess"
        )
        assert len(guess_markers) == 1
        np.testing.assert_allclose(guess_markers[0].getData()[1], [0.1])
    finally:
        window.close()


def _plot_snapshot(window):
    def _items(plot):
        out = []
        for item in plot.listDataItems():
            name = item.name() if callable(getattr(item, "name", None)) else ""
            xs, ys = item.getData()
            out.append((
                name,
                None if xs is None else np.asarray(xs, dtype=float).tolist(),
                None if ys is None else np.asarray(ys, dtype=float).tolist(),
            ))
        return sorted(out)
    return {
        "value": _items(window.value_plot),
        "loss": _items(window.loss_plot),
        "parameter_legend": _parameter_legend_labels(window),
        "loss_legend": _loss_legend_labels(window),
    }


def test_filament_inverse_live_initial_and_evaluation_rendering():
    window = InverseWindow(FilamentInversePlugin())
    try:
        window.show()
        APP.processEvents()
        config = window._build_config()
        config["passes"] = [{
            "name": "Sp4",
            "params": ["Sp4"],
            "data_filter": "all",
            "initial_guess": {"Sp4": 0.1},
            "fixed_params": {},
        }]
        window._show_initial_guesses(config)
        APP.processEvents()

        assert not hasattr(window, "plot_tabs")
        assert window.plot_settings.target_keys() == [
            "trajectory::parameters", "trajectory::loss",
        ]
        assert window.value_plot.titleLabel.text == ""
        assert window.loss_plot.titleLabel.text == ""
        assert window._live_mode is True
        assert _parameter_legend_labels(window) == ["Sp4"]
        assert _loss_legend_labels(window) == ["Sp4"]
        sp4_init = _named_curves(
            window.value_plot, "Sp4 · Sp4 · initial guess"
        )
        assert len(sp4_init) == 1
        np.testing.assert_allclose(sp4_init[0].getData()[0], [0.0])
        np.testing.assert_allclose(sp4_init[0].getData()[1], [0.1])
        assert window.loss_plot.listDataItems() == []

        window._on_live({
            "type": "pass_start",
            "int_idx": 0,
            "pass_index": 1,
            "pass_name": "Sp4",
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

        assert _parameter_legend_labels(window) == ["Sp4"]
        assert _loss_legend_labels(window) == ["Sp4"]
        curves = _named_curves(window.value_plot, "Sp4 · Sp4")
        assert len(curves) == 1
        np.testing.assert_allclose(curves[0].getData()[0], [0.0, 1.0])
        np.testing.assert_allclose(curves[0].getData()[1], [0.2, 0.35])
        # The initial guess did not start the recorded local trajectory.
        assert not _named_curves(
            window.value_plot, "Sp4 · Sp4 · initial guess"
        )
        assert not _named_curves(
            window.value_plot, "Sp4 · Sp4 · current"
        )
        loss_curves = _named_curves(window.loss_plot, "Sp4 · loss")
        assert len(loss_curves) == 1
        np.testing.assert_allclose(
            loss_curves[0].getData()[0], [0.0, 1.0]
        )
        np.testing.assert_allclose(
            loss_curves[0].getData()[1], [4.0, 2.5]
        )
        assert loss_curves[0].opts["pen"].color().name().upper() == (
            LOSS_COLOR.upper()
        )
        assert window.value_plot.titleLabel.text == ""
        assert window.loss_plot.titleLabel.text == ""

        # Live relative-error mode uses stepwise error against panel truth.
        window.plot_mode_toggle.right_button.click()
        APP.processEvents()
        assert window.value_plot.getAxis("left").labelText == (
            "relative error"
        )
        err_curve = _named_curves(
            window.value_plot, "Sp4 · Sp4"
        )[0]
        np.testing.assert_allclose(
            err_curve.getData()[1], [0.8, 0.65]
        )
        assert not _named_curves(
            window.value_plot, "Sp4 · Sp4 · initial guess"
        )
        window.plot_mode_toggle.left_button.click()
        APP.processEvents()

        # Authoritative trajectory snapshots replace evaluation fallbacks and
        # render exactly like the final result once inference finishes.
        trajectory = {
            "X_global": [[0.2], [0.35]],
            "F_global": [4.0, 2.5],
        }
        window._on_live({
            "type": "trajectory",
            "int_idx": 0,
            "pass_index": 1,
            "pass_name": "Sp4",
            "param_keys": ["Sp4"],
            "trajectory": trajectory,
        })
        APP.processEvents()
        live_snapshot = _plot_snapshot(window)

        window._populate_results({"results_summary": [{
            "int_idx": 0,
            "pass_index": 1,
            "pass_name": "Sp4",
            "n_conditions": 2,
            "ext_params_list": [{}, {}],
            "sim_params_list": [{}, {}],
            "param_keys": ["Sp4"],
            "converged": True,
            "Sp4_true": 1.0,
            "Sp4_inferred": 0.35,
            "Sp4_rel_error": 0.65,
            "Sp4_sigma": 0.02,
            "initial_guess": {"Sp4": 0.1},
            "trajectory": trajectory,
        }]})
        APP.processEvents()
        assert window._live_mode is False
        assert window.plot_settings.target_keys() == [
            "trajectory::parameters", "trajectory::loss",
        ]
        assert _parameter_legend_labels(window) == ["Sp4"]
        assert _loss_legend_labels(window) == ["Sp4"]
        final_curve = _named_curves(window.value_plot, "Sp4 · Sp4")
        assert len(final_curve) == 1
        np.testing.assert_allclose(
            final_curve[0].getData()[1], [0.2, 0.35]
        )
        assert not _named_curves(
            window.value_plot, "Sp4 · Sp4 · initial guess"
        )
        assert not _named_curves(
            window.value_plot, "Sp4 · Sp4 · current"
        )
        assert window.value_plot.titleLabel.text == ""
        assert window.loss_plot.titleLabel.text == ""
        assert _plot_snapshot(window) == live_snapshot

        # Framed worker lines decode into live/progress/result payloads.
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
            controller._handle_line(
                ("__LIVE__" + encoded).encode("utf-8")
            )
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
    finally:
        window.close()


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
    assert simple["optimizer_kwargs"] is None
    assert simple["ext_batch_mode"] == "rows"
    assert simple["ext_param_ranges"] == {}
    assert len(simple["ext_param_rows"]) == 2
    assert [
        row["w0"] for row in simple["ext_param_rows"]
    ] == pytest.approx([0.0, 1.0])
    for row in simple["ext_param_rows"]:
        assert row["A"] == pytest.approx(1e-3)
        assert row["psi"] == pytest.approx(0.5 * np.pi)
    assert simple["sim_batch_mode"] == "rows"
    assert simple["sim_param_ranges"] == {}
    assert len(simple["sim_param_rows"]) == 2
    expected_sim_rows = [
        (0.0, 10.0, 200, 20.0),
        (10.0, 20.0, 101, 20.0),
    ]
    for row, (t_min, t_max, n_t, wall) in zip(
        simple["sim_param_rows"], expected_sim_rows
    ):
        assert row["T_min"] == pytest.approx(t_min)
        assert row["T_max"] == pytest.approx(t_max)
        assert row["N_T"] == n_t
        assert row["T_sim_max"] == pytest.approx(wall)
    assert simple["combine_mode"] == "one_to_one"
    assert simple["t_sim_max"] == 20.0
    assert simple["base_int_params"]["Sp4"] == pytest.approx(1.0)
    assert simple["base_int_params"]["tau_b"] == pytest.approx(1.0)
    assert simple["base_ext_params"]["A"] == pytest.approx(1e-3)
    assert [p["name"] for p in simple["passes"]] == [
        "Elastic", "Viscous",
    ]

    ext_rows = [
        {"A": 1e-3, "w0": 0.0, "psi": 0.5 * np.pi},
        {"A": 1e-3, "w0": 1.0, "psi": 0.5 * np.pi},
    ]
    sim_rows = [
        {"T_min": 0.0, "T_max": 10.0, "N_T": 200, "T_sim_max": 20.0},
        {"T_min": 10.0, "T_max": 20.0, "N_T": 101, "T_sim_max": 25.0},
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
        optimizer_kwargs={"options": {"maxiter": 333}},
    )
    custom = plugin.build_workflow_payload(**custom_kwargs)
    assert custom["optimizer_kwargs"] == {"options": {"maxiter": 333}}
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


def test_inverse_plot_palettes():
    def _key(color):
        return QColor(str(color)).name().upper()

    assert _key(LOSS_COLOR) == _key(PURPLE)
    assert PARAMETER_PALETTE[0] == ORANGE
    assert PURPLE not in PARAMETER_PALETTE
    assert len(PARAMETER_PALETTE) >= 12
    assert len(set(PARAMETER_PALETTE)) == len(PARAMETER_PALETTE)
    loss_palette = {_key(color) for color in LOSS_PALETTE}
    param_palette = {_key(color) for color in PARAMETER_PALETTE}
    assert len(loss_palette) == len(LOSS_PALETTE)
    assert len(param_palette) == len(PARAMETER_PALETTE)
    assert not (loss_palette & param_palette)
    assert _key(LOSS_PALETTE[0]) == _key(LOSS_COLOR) == _key(PURPLE)

    window = InverseWindow(FilamentInversePlugin())
    try:
        window._param_order = ["Sp4"] + [f"p{i}" for i in range(24)]
        assert window._param_color("Sp4") == ORANGE
        cycle = PARAMETER_PALETTE[1:]
        for idx, param in enumerate(window._param_order[1:]):
            color = window._param_color(param)
            assert color == cycle[idx % len(cycle)]
            assert color != PURPLE
        window._param_order = [f"p{i}" for i in range(24)]
        for param in window._param_order:
            assert window._param_color(param) != PURPLE

        # Even if every theme loss colour were reserved, deterministic
        # fallbacks never collide with parameter or truth-reference colours.
        forbidden = {
            window._color_key(color)
            for color in list(LOSS_PALETTE) + list(PARAMETER_PALETTE)
        }
        assigned = {}
        colours = [
            window._loss_color_for(
                {"pass_index": idx}, idx, assigned, forbidden
            )
            for idx in range(5)
        ]
        keys = [window._color_key(color) for color in colours]
        assert not (set(keys) & forbidden)
        assert len(set(keys)) == len(keys)

        # A custom loss palette that overlaps active parameter colours is
        # filtered per rendered trajectory pass.
        with patch(
            "gui_common.inverse_window.LOSS_PALETTE", [ORANGE, BLUE]
        ):
            entries = [
                {
                    "int_idx": 0,
                    "pass_index": idx + 1,
                    "pass_name": name,
                    "param_keys": ["Sp4", "tau_b"],
                    "Sp4_true": 1.0,
                    "tau_b_true": 0.5,
                    "trajectory": {
                        "X_local": [[0.4, 0.1], [0.2, 0.4]],
                        "F_local": [2.0, 1.0],
                    },
                }
                for idx, name in enumerate(("Elastic", "Coupled"))
            ]
            window._render_trajectory_entries(
                entries, ["Sp4", "tau_b"]
            )
            APP.processEvents()
            reserved = {
                window._color_key(window._param_color(param))
                for param in ("Sp4", "tau_b")
            }
            loss_curves = [
                _named_curves(window.loss_plot, "Elastic · loss")[0],
                _named_curves(window.loss_plot, "Coupled · loss")[0],
            ]
            loss_colours = [
                curve.opts["pen"].color().name().upper()
                for curve in loss_curves
            ]
            assert not (set(loss_colours) & reserved)
            assert len(set(loss_colours)) == 2
    finally:
        window.close()


def test_inverse_optimizer_panel_is_curated_and_conditional():
    window = InverseWindow(FilamentInversePlugin())
    try:
        window.show()
        APP.processEvents()

        def _keys():
            return [
                spec.key for spec in window._optimizer_panel.schema.specs
            ]

        def _select_method(method):
            combo = window._optimizer_panel._rows["local_minimizer"]["combo"]
            combo.setCurrentText(method)
            APP.processEvents()

        assert window._current_optimizer() == "basinhopping_optimizer"
        assert _keys() == [
            "niter", "ftol", "local_minimizer",
            "local_niter", "local_ftol", "local_gtol",
        ]
        all_keys = set(_keys())
        assert not (all_keys & {"seed", "T", "stepsize", "maxfun", "eps"})

        window._optimizer_panel.set_values(
            {
                "niter": 123,
                "ftol": 1e-8,
                "local_niter": 456,
                "local_ftol": 1e-7,
                "local_gtol": 1e-9,
            },
            emit=True,
        )
        APP.processEvents()
        assert window._current_optimizer_kwargs() == {
            "global_minimizer_kwargs": {"niter": 123, "tol": 1e-8},
            "local_minimizer_kwargs": {
                "method": "L-BFGS-B",
                "options": {
                    "maxiter": 456,
                    "ftol": 1e-7,
                    "gtol": 1e-9,
                },
            },
        }

        expected_fields = {
            "Nelder-Mead": ["local_xatol", "local_fatol"],
            "Powell": ["local_xtol", "local_ftol"],
            "SLSQP": ["local_ftol"],
        }
        for method, local_fields in expected_fields.items():
            _select_method(method)
            assert _keys() == [
                "niter", "ftol", "local_minimizer",
                "local_niter", *local_fields,
            ]
            kwargs = window._current_optimizer_kwargs()
            local = kwargs["local_minimizer_kwargs"]
            assert local["method"] == method
            assert "jac" not in local
            assert "eps" not in local["options"]
            if method == "Nelder-Mead":
                assert set(local["options"]) == {
                    "maxiter", "xatol", "fatol"
                }
            elif method == "Powell":
                assert set(local["options"]) == {
                    "maxiter", "xtol", "ftol"
                }
            else:
                assert set(local["options"]) == {"maxiter", "ftol"}

        # Local-only optimizers expose only their own supported controls.
        for optimizer, expected in {
            "lbfgsb_optimizer": ["niter", "ftol", "gtol"],
            "nelder_mead_optimizer": ["niter", "xatol", "fatol"],
            "powell_optimizer": ["niter", "xtol", "ftol"],
            "slsqp_optimizer": ["niter", "ftol"],
        }.items():
            window._select_optimizer(optimizer)
            APP.processEvents()
            assert _keys() == expected
            assert "local_minimizer" not in _keys()

        window._select_optimizer("nelder_mead_optimizer")
        APP.processEvents()
        window._optimizer_panel.set_values(
            {"niter": 321, "xatol": 1e-4}, emit=True
        )
        APP.processEvents()
        window._select_optimizer("slsqp_optimizer")
        APP.processEvents()
        assert _keys() == ["niter", "ftol"]
        window._select_optimizer("nelder_mead_optimizer")
        APP.processEvents()
        assert window._optimizer_panel.value("niter") == pytest.approx(
            321.0
        )
        assert window._optimizer_panel.value("xatol") == pytest.approx(
            1e-4
        )

        plugin = FilamentInversePlugin()
        schema = plugin.optimizer_parameter_schema(
            "basinhopping_optimizer", "Powell"
        )
        assert [spec.key for spec in schema.specs] == [
            "niter", "ftol", "local_minimizer",
            "local_niter", "local_xtol", "local_ftol",
        ]
        values = plugin.optimizer_parameter_values(
            "dual_annealing_optimizer",
            {
                "global_minimizer_kwargs": {"maxiter": 432, "tol": 1e-7},
                "local_minimizer_kwargs": {
                    "method": "Nelder-Mead",
                    "options": {"maxiter": 654, "xatol": 1e-5},
                },
            },
        )
        assert values["niter"] == pytest.approx(432)
        assert values["ftol"] == pytest.approx(1e-7)
        assert values["local_minimizer"] == "Nelder-Mead"
        assert values["local_niter"] == pytest.approx(654)
        assert values["local_xatol"] == pytest.approx(1e-5)
        assert plugin.optimizer_parameter_kwargs(
            "dual_annealing_optimizer", values
        ) == {
            "global_minimizer_kwargs": {"maxiter": 432, "tol": 1e-7},
            "local_minimizer_kwargs": {
                "method": "Nelder-Mead",
                "options": {
                    "maxiter": 654,
                    "xatol": 1e-5,
                    "fatol": 1e-10,
                },
            },
        }
        assert [
            spec.key
            for spec in plugin.optimizer_parameter_schema(
                "slsqp_optimizer"
            ).specs
        ] == ["niter", "ftol"]
    finally:
        window.close()


def test_filament_inverse_optimizer_controls_preset_roundtrip(tmp_path):
    window = InverseWindow(FilamentInversePlugin())
    try:
        window.show()
        APP.processEvents()
        window._select_optimizer("dual_annealing_optimizer")
        APP.processEvents()
        assert [
            spec.key for spec in window._optimizer_panel.schema.specs
        ] == [
            "niter", "ftol", "local_minimizer",
            "local_niter", "local_ftol", "local_gtol",
        ]
        window._optimizer_panel.set_values(
            {"niter": 321, "ftol": 1e-8}, emit=True
        )
        combo = window._optimizer_panel._rows["local_minimizer"]["combo"]
        combo.setCurrentText("Powell")
        APP.processEvents()
        window._optimizer_panel.set_values(
            {
                "local_niter": 777,
                "local_xtol": 1e-4,
                "local_ftol": 1e-9,
            },
            emit=True,
        )
        APP.processEvents()
        expected = {
            "global_minimizer_kwargs": {"maxiter": 321, "tol": 1e-8},
            "local_minimizer_kwargs": {
                "method": "Powell",
                "options": {
                    "maxiter": 777,
                    "xtol": 1e-4,
                    "ftol": 1e-9,
                },
            },
        }
        assert window._current_optimizer_kwargs() == expected

        preset_path = tmp_path / "optimizer_preset.json"
        with patch(
            "gui_common.inverse_window.QFileDialog.getSaveFileName",
            return_value=(str(preset_path), ""),
        ):
            window._save_preset()
        saved = json.loads(preset_path.read_text())
        assert saved["optimizer"] == "dual_annealing_optimizer"
        assert saved["optimizer_kwargs"] == expected

        window._reset_all()
        APP.processEvents()
        assert window._current_optimizer() == "basinhopping_optimizer"
        assert window._optimizer_panel_method == "L-BFGS-B"
        assert window._optimizer_panel.value("niter") == pytest.approx(49)

        with patch(
            "gui_common.inverse_window.QFileDialog.getOpenFileName",
            return_value=(str(preset_path), ""),
        ):
            window._load_preset()
        APP.processEvents()
        assert window._current_optimizer() == "dual_annealing_optimizer"
        assert window._optimizer_panel_method == "Powell"
        assert [
            spec.key for spec in window._optimizer_panel.schema.specs
        ] == [
            "niter", "ftol", "local_minimizer",
            "local_niter", "local_xtol", "local_ftol",
        ]
        assert window._optimizer_panel.value("niter") == pytest.approx(
            321
        )
        assert window._optimizer_panel.value("local_niter") == pytest.approx(
            777
        )
        assert window._optimizer_panel.value("local_xtol") == pytest.approx(
            1e-4
        )
        assert window._current_optimizer_kwargs() == expected
    finally:
        window.close()


def _wheel_event(delta_y=-120):
    return QWheelEvent(
        QPointF(5.0, 5.0),
        QPointF(5.0, 5.0),
        QPoint(0, 0),
        QPoint(0, delta_y),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )


def test_filament_inverse_loss_scan_panel_defaults_and_dependencies(tmp_path):
    window = InverseWindow(FilamentInversePlugin())
    try:
        window.show()
        APP.processEvents()
        assert window.loss_scan_box.title() == "Loss scan"
        assert window.loss_scan_button.text() == "Compute loss function"
        param_combo = window.loss_scan_param_combo
        assert isinstance(param_combo, RichTextComboBox)
        plugin_symbols = FilamentInversePlugin().parameter_symbols()
        assert param_combo._rich_delegate.rendered_html("Sp4") == (
            parameter_html(
                parameter_latex("Sp4", plugin_symbols),
                plugin_symbols,
                font_px=13,
            )
        )
        params = [
            param_combo.itemData(i) for i in range(param_combo.count())
        ]
        assert params == ["Sp4", "k0", "Beta", "tau_b", "tau_s", "gamma"]
        assert "N" not in params and "X0" not in params
        assert window._current_loss_scan_param() == "Sp4"
        assert window.loss_scan_center_edit.text() == "1"
        assert float(window.loss_scan_min_edit.text()) == pytest.approx(0.5)
        assert float(window.loss_scan_max_edit.text()) == pytest.approx(2.0)
        assert window.loss_scan_points_edit.text() == "21"
        assert float(window.loss_scan_step_edit.text()) == pytest.approx(
            0.075
        )
        assert window.loss_scan_spacing_combo.currentData() == "linear"
        quantity_combo = window.loss_scan_quantity_combo
        assert [
            quantity_combo.itemData(i)
            for i in range(quantity_combo.count())
        ] == ["loss", "gradient", "hessian"]
        assert [
            quantity_combo.itemText(i)
            for i in range(quantity_combo.count())
        ] == ["Loss", "Gradient (dL/dp)", "Hessian (d²L/dp²)"]
        assert window._current_loss_scan_quantity() == "loss"

        # Editing points updates the linear step size.
        window.loss_scan_points_edit.setText("11")
        APP.processEvents()
        assert float(window.loss_scan_step_edit.text()) == pytest.approx(
            0.15
        )
        # Editing the step size updates the number of points.
        window.loss_scan_step_edit.setText("0.25")
        APP.processEvents()
        assert window.loss_scan_points_edit.text() == "7"

        # Log spacing uses the multiplicative ratio between points.
        window.loss_scan_spacing_combo.setCurrentIndex(
            window.loss_scan_spacing_combo.findData("log")
        )
        APP.processEvents()
        assert window._current_loss_scan_spacing() == "log"
        log_step = 4.0 ** (1.0 / 6.0)
        assert window.loss_scan_step_edit.text() == "1.26"
        assert window._build_config()["loss_scan_step"] == pytest.approx(
            log_step
        )
        window.loss_scan_step_edit.setText("2")
        APP.processEvents()
        assert window.loss_scan_points_edit.text() == "3"
        # Range edits recompute the derived log step from the points.
        window.loss_scan_max_edit.setText("8")
        APP.processEvents()
        assert float(window.loss_scan_step_edit.text()) == pytest.approx(4.0)

        # Switching to a zero-centred parameter resets its truth defaults and
        # falls back to linear spacing because log requires a positive min.
        window.loss_scan_param_combo.setCurrentIndex(
            param_combo.findData("Beta")
        )
        APP.processEvents()
        assert window._current_loss_scan_param() == "Beta"
        assert window.loss_scan_center_edit.text() == "0"
        assert window.loss_scan_min_edit.text() == "0"
        assert window.loss_scan_max_edit.text() == "1"
        assert window._current_loss_scan_spacing() == "linear"
        assert window.loss_scan_points_edit.text() == "3"

        # Build a non-default loss-scan configuration, save it and reload it.
        window.loss_scan_param_combo.setCurrentIndex(
            param_combo.findData("Sp4")
        )
        APP.processEvents()
        window.loss_scan_center_edit.setText("1.5")
        window.loss_scan_min_edit.setText("0.5")
        window.loss_scan_max_edit.setText("4.5")
        window.loss_scan_points_edit.setText("5")
        window.loss_scan_spacing_combo.setCurrentIndex(
            window.loss_scan_spacing_combo.findData("log")
        )
        APP.processEvents()
        expected_step = 9.0 ** 0.25
        assert window.loss_scan_step_edit.text() == "1.732"
        cfg = window._build_config()
        assert cfg["loss_scan_param"] == "Sp4"
        assert cfg["loss_scan_center"] == pytest.approx(1.5)
        assert cfg["loss_scan_min"] == pytest.approx(0.5)
        assert cfg["loss_scan_max"] == pytest.approx(4.5)
        assert cfg["loss_scan_points"] == 5
        assert cfg["loss_scan_step"] == pytest.approx(expected_step)
        assert cfg["loss_scan_spacing"] == "log"
        assert cfg["loss_scan_quantity"] == "loss"

        quantity_combo.setCurrentIndex(
            quantity_combo.findData("gradient")
        )
        APP.processEvents()
        assert window._current_loss_scan_quantity() == "gradient"
        assert window._build_config()["loss_scan_quantity"] == "gradient"

        preset_path = tmp_path / "loss_scan_preset.json"
        with patch(
            "gui_common.inverse_window.QFileDialog.getSaveFileName",
            return_value=(str(preset_path), ""),
        ):
            window._save_preset()
        saved = json.loads(preset_path.read_text())
        assert saved["loss_scan_param"] == "Sp4"
        assert saved["loss_scan_center"] == pytest.approx(1.5)
        assert saved["loss_scan_min"] == pytest.approx(0.5)
        assert saved["loss_scan_max"] == pytest.approx(4.5)
        assert saved["loss_scan_points"] == 5
        assert saved["loss_scan_step"] == pytest.approx(expected_step)
        assert saved["loss_scan_spacing"] == "log"
        assert saved["loss_scan_quantity"] == "gradient"

        window._reset_all()
        APP.processEvents()
        assert window._current_loss_scan_param() == "Sp4"
        assert window.loss_scan_center_edit.text() == "1"
        assert float(window.loss_scan_min_edit.text()) == pytest.approx(0.5)
        assert float(window.loss_scan_max_edit.text()) == pytest.approx(2.0)
        assert window.loss_scan_points_edit.text() == "21"
        assert window.loss_scan_spacing_combo.currentData() == "linear"
        assert window.loss_scan_quantity_combo.currentData() == "loss"

        with patch(
            "gui_common.inverse_window.QFileDialog.getOpenFileName",
            return_value=(str(preset_path), ""),
        ):
            window._load_preset()
        APP.processEvents()
        assert window._current_loss_scan_param() == "Sp4"
        assert window.loss_scan_center_edit.text() == "1.5"
        assert float(window.loss_scan_min_edit.text()) == pytest.approx(0.5)
        assert float(window.loss_scan_max_edit.text()) == pytest.approx(4.5)
        assert window.loss_scan_points_edit.text() == "5"
        assert window.loss_scan_step_edit.text() == "1.732"
        assert window._build_config()["loss_scan_step"] == pytest.approx(
            expected_step
        )
        assert window.loss_scan_spacing_combo.currentData() == "log"
        assert window.loss_scan_quantity_combo.currentData() == "gradient"

        # Clicking Compute sends the validated scan config to the backend
        # controller without touching the plot until results arrive.
        with patch.object(
            window.scan_controller,
            "request_payload",
            return_value=3,
        ) as request:
            window.loss_scan_button.click()
            APP.processEvents()
            request.assert_called_once()
        payload = request.call_args.args[0]
        assert payload["loss_scan_param"] == "Sp4"
        assert payload["loss_scan_center"] == pytest.approx(1.5)
        assert payload["loss_scan_min"] == pytest.approx(0.5)
        assert payload["loss_scan_max"] == pytest.approx(4.5)
        assert payload["loss_scan_points"] == 5
        assert payload["loss_scan_spacing"] == "log"
        assert payload["loss_scan_step"] == pytest.approx(expected_step)
        assert payload["loss_scan_quantity"] == "gradient"

        # Ground-truth changes keep an untouched centre/range in sync.
        window._reset_all()
        APP.processEvents()
        window.true_panel.set_values({"Sp4": 2.0}, emit=True)
        APP.processEvents()
        assert window.loss_scan_center_edit.text() == "2"
        assert float(window.loss_scan_min_edit.text()) == pytest.approx(1.0)
        assert float(window.loss_scan_max_edit.text()) == pytest.approx(4.0)
    finally:
        window.close()


def test_filament_inverse_loss_function_plot_view_and_scan_rendering():
    window = InverseWindow(FilamentInversePlugin())
    try:
        window.show()
        APP.processEvents()
        assert [
            window.view_combo.itemText(i)
            for i in range(window.view_combo.count())
        ] == ["Inference steps", "Loss landscape", "Filament"]
        assert window.view_combo.currentData() == "steps"
        assert window.plot_stack.currentWidget() is window.steps_page
        assert window.steps_page.isAncestorOf(window.plot_mode_toggle)
        assert window.steps_page.isAncestorOf(window.plot_widget)
        assert window.landscape_page.isAncestorOf(window.loss_scan_box)
        assert window.landscape_page.isAncestorOf(window.loss_scan_widget)
        assert not window.left_content.isAncestorOf(window.loss_scan_box)
        assert window.plot_mode_toggle.third_button is None
        assert not window.loss_scan_legend_label.isVisible()
        assert window.parameter_legend_label.isVisible()
        assert window.loss_legend_label.isVisible()
        assert window.plot_settings.target_keys() == [
            "trajectory::parameters", "trajectory::loss",
        ]
        assert not hasattr(window, "plot_tabs")

        config = window._build_config()
        config["passes"] = [{
            "name": "Sp4",
            "params": ["Sp4", "tau_b"],
            "data_filter": "all",
            "initial_guess": {"Sp4": 0.1, "tau_b": 0.2},
            "fixed_params": {},
        }]
        window._show_initial_guesses(config)
        for _ in range(5):
            APP.processEvents()
        for label, plot in (
            (window.parameter_legend_label, window.value_plot),
            (window.loss_legend_label, window.loss_plot),
        ):
            rect = _plot_viewport_rect(window.plot_widget, plot)
            geo = label.geometry()
            assert rect.contains(geo)
            assert label._legend_anchor == "top-right"
            assert abs((rect.right() - geo.right()) - 8) <= 1
            assert abs((geo.top() - rect.top()) - 8) <= 1

        # Loss-scan legends automatically avoid a high-loss peak at right.
        placement_result = {
            "param": "Sp4",
            "values": [0.5, 1.0, 1.5],
            "losses": [0.0, 0.1, 20.0],
            "center": 1.0,
            "true_value": 1.0,
            "min": 0.5,
            "max": 1.5,
            "points": 3,
            "step": 0.5,
            "spacing": "linear",
            "n_conditions": 2,
        }
        window._on_loss_scan_finished(9, placement_result)
        for _ in range(5):
            APP.processEvents()
        assert window.view_combo.currentData() == "landscape"
        assert window.plot_stack.currentWidget() is window.landscape_page
        scan_label = window.loss_scan_legend_label
        scan_rect = _plot_viewport_rect(
            window.loss_scan_widget, window.loss_scan_plot
        )
        assert scan_label.isVisible()
        assert scan_rect.contains(scan_label.geometry())
        assert scan_label._legend_anchor != "top-right"
        assert scan_label._legend_anchor in {
            "top-left", "bottom-right", "bottom-left",
        }

        result = {
            "param": "Sp4",
            "values": [0.5, 1.0, 1.5],
            "losses": [0.4, 0.0, 0.3],
            "center": 1.0,
            "true_value": 1.0,
            "min": 0.5,
            "max": 1.5,
            "points": 3,
            "step": 0.5,
            "spacing": "linear",
            "n_conditions": 2,
        }
        window._on_loss_scan_finished(7, result)
        APP.processEvents()
        assert window._loss_scan_result == result
        assert window._plot_mode == "value"
        assert window.view_combo.currentData() == "landscape"
        assert window.plot_stack.currentWidget() is window.landscape_page
        assert window.loss_scan_legend_label.isVisible()
        assert not window.parameter_legend_label.isVisible()
        assert not window.loss_legend_label.isVisible()
        assert window.loss_scan_button.isEnabled()

        plot = window.loss_scan_plot
        plugin_symbols = FilamentInversePlugin().parameter_symbols()
        sp4_latex = parameter_latex("Sp4", plugin_symbols)
        assert plot.getAxis("bottom").labelText == parameter_html(
            sp4_latex, plugin_symbols, font_px=14
        )
        assert plot.getAxis("left").labelText == "loss"
        assert plot.getAxis("left").autoSIPrefix is False
        assert plot.getAxis("bottom").autoSIPrefix is False
        assert list(plot.getViewBox().state["logMode"]) == [False, False]
        curves = _named_curves(plot, "Sp4 · loss")
        assert len(curves) == 1
        np.testing.assert_allclose(
            curves[0].getData()[0], [0.5, 1.0, 1.5]
        )
        np.testing.assert_allclose(
            curves[0].getData()[1], [0.4, 0.0, 0.3]
        )
        assert not _named_curves(plot, "Sp4 · minimum")
        reference_lines = [
            item for item in plot.items
            if getattr(item, "_trace_role", "") == "reference"
        ]
        # Central and truth reference lines; guesses have no vertical line.
        assert len(reference_lines) == 2
        positions = sorted(float(line.value()) for line in reference_lines)
        assert positions == pytest.approx([1.0, 1.0])
        central_lines = [
            line for line in reference_lines
            if line.pen.color().alpha() == 255
        ]
        assert len(central_lines) == 1
        assert central_lines[0].value() == pytest.approx(1.0)
        scan_entries = window._loss_scan_legend_entries
        assert [entry["label"] for entry in scan_entries] == ["Iterations"]
        scan_legend = window.loss_scan_legend_label.text()
        for entry in scan_entries:
            assert parameter_html(
                entry["display_label"], plugin_symbols, font_px=13
            ) in scan_legend

        # Log-spaced positive scans enable x-log plotting.
        log_result = {
            "param": "Sp4",
            "values": [0.5, 1.0, 2.0],
            "losses": [1.0, 0.0, 2.0],
            "center": 2.0,
            "spacing": "log",
        }
        window._render_loss_scan_result(log_result)
        APP.processEvents()
        assert list(plot.getViewBox().state["logMode"]) == [True, False]
        log_curves = _named_curves(plot, "Sp4 · loss")
        assert len(log_curves) == 1
        np.testing.assert_allclose(
            log_curves[0].getData()[0], np.log10([0.5, 1.0, 2.0])
        )
        log_reference_lines = [
            item for item in plot.items
            if getattr(item, "_trace_role", "") == "reference"
        ]
        log_positions = sorted(
            float(line.value()) for line in log_reference_lines
        )
        assert log_positions == pytest.approx([np.log10(2.0)])

        # Returning to Inference steps keeps both trajectory subplots intact.
        window.view_combo.setCurrentIndex(
            window.view_combo.findData("steps")
        )
        APP.processEvents()
        assert window._view_key == "steps"
        assert window.plot_stack.currentWidget() is window.steps_page
        assert window.parameter_legend_label.isVisible()
        assert window.loss_legend_label.isVisible()
        assert not window.loss_scan_legend_label.isVisible()
        assert window.value_plot.getAxis("left").labelText == (
            "inferred value"
        )
        window.view_combo.setCurrentIndex(
            window.view_combo.findData("landscape")
        )
        APP.processEvents()
        assert window._view_key == "landscape"
        assert window.plot_stack.currentWidget() is window.landscape_page
        assert len(_named_curves(plot, "Sp4 · loss")) == 1
    finally:
        window.close()


def test_inverse_loss_scan_minimum_status_and_log_deduplicated():
    window = InverseWindow(FilamentInversePlugin())
    try:
        window.show()
        APP.processEvents()
        result = {
            "param": "Sp4",
            "values": [1.0, 2.0, 3.0],
            "losses": [2.0, 0.5, 3.0],
            "gradients": [-2.5, 4.0, -1.0],
            "hessians": [1.0, 5.0, 2.0],
            "center": 2.0,
            "true_value": 2.0,
            "spacing": "linear",
        }
        window._on_loss_scan_finished(1, result)
        APP.processEvents()
        log_text = window.log_edit.toPlainText()
        assert log_text.count("min loss 0.5 at Sp4=2") == 1
        status_text = window.status_label.text()
        assert "Loss scan #1 finished" in status_text
        assert "min loss 0.5 at" in status_text

        for view_key in ("steps", "landscape"):
            window.view_combo.setCurrentIndex(
                window.view_combo.findData(view_key)
            )
            APP.processEvents()
        assert window.log_edit.toPlainText().count(
            "min loss 0.5 at Sp4=2"
        ) == 1

        quantity_combo = window.loss_scan_quantity_combo
        quantity_combo.setCurrentIndex(quantity_combo.findData("gradient"))
        APP.processEvents()
        log_text = window.log_edit.toPlainText()
        assert log_text.count("min gradient -2.5 at Sp4=1") == 1
        assert "min gradient -2.5 at" in window.status_label.text()

        for quantity in ("loss", "gradient", "loss"):
            quantity_combo.setCurrentIndex(
                quantity_combo.findData(quantity)
            )
            APP.processEvents()
        assert window.log_edit.toPlainText().count(
            "min loss 0.5 at Sp4=2"
        ) == 1
        assert window.log_edit.toPlainText().count(
            "min gradient -2.5 at Sp4=1"
        ) == 1

        second_result = {
            "param": "Sp4",
            "values": [1.0, 2.0, 3.0],
            "losses": [4.0, 1.0, 0.25],
            "center": 2.0,
            "true_value": 2.0,
            "spacing": "linear",
        }
        window._on_loss_scan_finished(2, second_result)
        APP.processEvents()
        log_text = window.log_edit.toPlainText()
        assert log_text.count("min loss 0.25 at Sp4=3") == 1
        assert "min loss 0.25 at" in window.status_label.text()
    finally:
        window.close()
        APP.processEvents()


def test_inverse_plot_axes_restore_automatic_ticks():
    window = InverseWindow(FilamentInversePlugin())
    try:
        window.show()
        APP.processEvents()

        top_ticks, top_texts = _axis_draw_ticks(window.value_plot)
        assert top_ticks
        assert top_texts == []
        assert window.value_plot.getAxis("bottom").style["showValues"] is False

        loss_ticks, loss_texts = _axis_draw_ticks(window.loss_plot)
        assert loss_ticks
        assert loss_texts
        assert window.loss_plot.getAxis("bottom").style["showValues"] is True

        result = {
            "param": "Sp4",
            "values": [0.5, 1.0, 1.5],
            "losses": [0.4, 0.0, 0.3],
            "center": 1.0,
            "true_value": 1.0,
            "min": 0.5,
            "max": 1.5,
            "points": 3,
            "step": 0.5,
            "spacing": "linear",
        }
        window._on_loss_scan_finished(1, result)
        for _ in range(3):
            APP.processEvents()
        assert window.view_combo.currentData() == "landscape"
        scan_ticks, scan_texts = _axis_draw_ticks(window.loss_scan_plot)
        assert scan_ticks
        assert scan_texts
        assert window.loss_scan_plot.getAxis("bottom").style["showValues"] is True
    finally:
        window.close()
        APP.processEvents()


def test_inverse_loss_landscape_trajectories_and_quantities():
    window = InverseWindow(FilamentInversePlugin())
    try:
        window.show()
        APP.processEvents()
        summary = [
            {
                "int_idx": 0,
                "pass_index": 1,
                "pass_name": "Elastic",
                "param_keys": ["Sp4", "tau_b"],
                "Sp4_true": 1.0,
                "Sp4_inferred": 1.05,
                "Sp4_rel_error": 0.05,
                "tau_b_true": 0.5,
                "tau_b_inferred": 0.52,
                "tau_b_rel_error": 0.04,
                "Sp4_initial_guess": 0.2,
                "initial_guess": {"Sp4": 0.2, "tau_b": 0.1},
                "trajectory": {
                    "X_global": [
                        [0.2, 0.1],
                        [0.6, 0.3],
                        [1.05, 0.52],
                    ],
                    "F_global": [4.0, 1.0, 0.05],
                },
                "ext_params_list": [{}, {}],
                "sim_params_list": [{}, {}],
            },
            {
                "int_idx": 0,
                "pass_index": 2,
                "pass_name": "Viscous",
                "param_keys": ["tau_b"],
                "tau_b_true": 0.5,
                "tau_b_inferred": 0.5,
                "tau_b_rel_error": 0.0,
                "trajectory": {
                    "X_global": [[0.1], [0.5]],
                    "F_global": [2.0, 0.0],
                },
                "ext_params_list": [{}],
                "sim_params_list": [{}],
            },
        ]
        window._populate_results({"results_summary": summary})
        APP.processEvents()
        scan_result = {
            "param": "Sp4",
            "values": [0.5, 1.0, 1.5],
            "losses": [1.0, 0.0, 1.0],
            "gradients": [-2.0, 0.0, 2.0],
            "hessians": [4.0, 4.0, 4.0],
            "center": 1.0,
            "true_value": 1.0,
            "spacing": "linear",
            "bounds": [0.0, 2.0],
        }
        window._loss_scan_result = scan_result
        window.view_combo.setCurrentIndex(
            window.view_combo.findData("landscape")
        )
        APP.processEvents()
        plot = window.loss_scan_plot
        assert window.plot_stack.currentWidget() is window.landscape_page

        elastic_curves = _named_curves(plot, "Elastic · pass")
        assert len(elastic_curves) == 1
        np.testing.assert_allclose(
            elastic_curves[0].getData()[0], [0.2, 0.6, 1.05]
        )
        np.testing.assert_allclose(
            elastic_curves[0].getData()[1], [4.0, 1.0, 0.05]
        )
        scan_curve = _named_curves(plot, "Sp4 · loss")[0]
        iteration_color = elastic_curves[0].opts["pen"].color().name()
        scan_color = scan_curve.opts["pen"].color().name()
        assert iteration_color != scan_color
        assert not _named_curves(plot, "Sp4 · minimum")
        assert not _named_curves(plot, "Viscous · pass")
        guess = _named_curves(plot, "Elastic · guess")
        inferred = _named_curves(plot, "Elastic · inferred")
        assert len(guess) == 1 and len(inferred) == 1
        np.testing.assert_allclose(guess[0].getData()[0], [0.2])
        np.testing.assert_allclose(guess[0].getData()[1], [4.0])
        np.testing.assert_allclose(inferred[0].getData()[0], [1.05])
        np.testing.assert_allclose(inferred[0].getData()[1], [0.05])
        reference_positions = sorted(
            float(line.value()) for line in plot.items
            if getattr(line, "_trace_role", "") == "reference"
        )
        assert reference_positions == pytest.approx([1.0, 1.0, 1.05])
        legend_labels = [
            entry["label"] for entry in window._loss_scan_legend_entries
        ]
        assert "Elastic · pass" in legend_labels
        pass_entries = [
            entry for entry in window._loss_scan_legend_entries
            if entry["label"] == "Elastic · pass"
        ]
        assert len(pass_entries) == 1
        assert pass_entries[0]["display_label"].endswith("· pass")
        assert "Elastic · pass" in window.loss_scan_legend_label.text()
        assert "Inferred" in legend_labels
        inferred_entries = [
            entry for entry in window._loss_scan_legend_entries
            if entry["label"] == "Inferred"
        ]
        assert len(inferred_entries) == 1
        assert inferred_entries[0]["display_label"] == "Inferred"
        assert inferred_entries[0]["marker"] == "■"
        assert inferred_entries[0]["marker_size"] == pytest.approx(16.0)
        inferred_color = QColor(inferred_entries[0]["color"]).name()
        marker_brush = inferred[0].opts["symbolBrush"]
        marker_brush_color = (
            marker_brush.color()
            if hasattr(marker_brush, "color")
            else QColor(str(marker_brush))
        )
        assert marker_brush_color.name().upper() == inferred_color.upper()
        assert inferred[0].opts["symbolSize"] >= 12.0
        marker_pen = inferred[0].opts["symbolPen"]
        assert marker_pen.color().name().upper() == "#FFFFFF"
        def assert_one_column_legend():
            legend_entries = window._loss_scan_legend_entries
            legend_text = window.loss_scan_legend_label.text()
            lines = legend_text.split("<br>")
            assert len(lines) == len(legend_entries)
            assert all(
                entry["marker"] in line
                for entry, line in zip(legend_entries, lines)
            )

        scan_legend = window.loss_scan_legend_label.text()
        assert "Inferred" in scan_legend
        assert "inferred Sp4" not in scan_legend
        assert_one_column_legend()
        assert not any("guess" in label for label in legend_labels)
        assert not any("min " in label for label in legend_labels)
        assert not any("central " in label for label in legend_labels)
        assert not any("true " in label for label in legend_labels)
        assert not any("Viscous" in label for label in legend_labels)

        # Gradient/Hessian change the scan curve and left axis only; the
        # parameter reference lines stay visible while trajectories/markers
        # are hidden outside Loss mode.
        quantity_combo = window.loss_scan_quantity_combo
        quantity_combo.setCurrentIndex(quantity_combo.findData("gradient"))
        APP.processEvents()
        assert plot.getAxis("left").labelText == "dL/dp"
        assert_one_column_legend()
        gradient_curve = _named_curves(plot, "Sp4 · gradient")
        assert len(gradient_curve) == 1
        np.testing.assert_allclose(
            gradient_curve[0].getData()[1], [-2.0, 0.0, 2.0]
        )
        zero_lines = [
            item for item in plot.items
            if getattr(item, "_zero_gradient_line", False)
        ]
        assert len(zero_lines) == 1
        assert zero_lines[0].value() == pytest.approx(0.0)
        assert zero_lines[0].angle == pytest.approx(0.0)
        assert zero_lines[0].pen.style() == Qt.PenStyle.DashLine
        assert zero_lines[0].pen.color().name() == "#ffffff"
        assert 0 < zero_lines[0].pen.color().alpha() <= 100
        assert not _named_curves(plot, "Elastic · pass")
        assert not _named_curves(plot, "Elastic · guess")
        assert not _named_curves(plot, "Elastic · inferred")
        assert sorted(
            float(line.value()) for line in plot.items
            if getattr(line, "_trace_role", "") == "reference"
            and not getattr(line, "_zero_gradient_line", False)
        ) == pytest.approx([1.0, 1.0, 1.05])

        quantity_combo.setCurrentIndex(quantity_combo.findData("hessian"))
        APP.processEvents()
        assert plot.getAxis("left").labelText == "d²L/dp²"
        assert_one_column_legend()
        hessian_curve = _named_curves(plot, "Sp4 · hessian")
        assert len(hessian_curve) == 1
        np.testing.assert_allclose(
            hessian_curve[0].getData()[1], [4.0, 4.0, 4.0]
        )
        assert not any(
            getattr(item, "_zero_gradient_line", False)
            for item in plot.items
        )
        assert not _named_curves(plot, "Elastic · pass")

        quantity_combo.setCurrentIndex(quantity_combo.findData("loss"))
        APP.processEvents()
        assert plot.getAxis("left").labelText == "loss"
        assert not any(
            getattr(item, "_zero_gradient_line", False)
            for item in plot.items
        )
        assert _named_curves(plot, "Elastic · pass")
        assert _named_curves(plot, "Elastic · guess")
        assert _named_curves(plot, "Elastic · inferred")
    finally:
        window.close()


def test_inverse_hessian_landscape_marks_computed_final_hessian():
    window = InverseWindow(FilamentInversePlugin())
    try:
        window.show()
        APP.processEvents()
        summary = [
            {
                "int_idx": 0,
                "pass_index": 1,
                "pass_name": "Elastic",
                "param_keys": ["tau_b", "Sp4"],
                "Sp4_true": 1.0,
                "Sp4_inferred": 1.05,
                "Sp4_rel_error": 0.05,
                "Sp4_initial_guess": 0.2,
                "tau_b_true": 0.5,
                "tau_b_inferred": 0.52,
                "tau_b_rel_error": 0.04,
                "tau_b_initial_guess": 0.1,
                "converged": True,
                # Sp4 is index 1 in this entry's param_keys.
                "hessian": [[10.0, 1.0], [1.0, 6.5]],
                "trajectory": {
                    "X_global": [[0.1, 0.2], [0.52, 1.05]],
                    "F_global": [4.0, 0.05],
                },
                "ext_params_list": [{}],
                "sim_params_list": [{}],
            },
            {
                "int_idx": 0,
                "pass_index": 2,
                "pass_name": "Coupled",
                "param_keys": ["Sp4"],
                "Sp4_true": 1.0,
                "Sp4_inferred": 0.9,
                "converged": True,
                "hessian": None,
                "trajectory": {
                    "X_global": [[0.2], [0.9]],
                    "F_global": [3.0, 0.1],
                },
                "ext_params_list": [{}],
                "sim_params_list": [{}],
            },
            {
                "int_idx": 0,
                "pass_index": 3,
                "pass_name": "Viscous",
                "param_keys": ["Sp4"],
                "Sp4_true": 1.0,
                "Sp4_inferred": 0.8,
                "converged": False,
                "hessian": [[3.0]],
                "trajectory": {
                    "X_global": [[0.2], [0.8]],
                    "F_global": [2.0, 0.2],
                },
                "ext_params_list": [{}],
                "sim_params_list": [{}],
            },
            {
                "int_idx": 0,
                "pass_index": 4,
                "pass_name": "Broken",
                "param_keys": ["Sp4"],
                "Sp4_true": 1.0,
                "Sp4_inferred": 0.7,
                "converged": True,
                "hessian": [[float("nan")]],
                "trajectory": {
                    "X_global": [[0.2], [0.7]],
                    "F_global": [2.0, 0.3],
                },
                "ext_params_list": [{}],
                "sim_params_list": [{}],
            },
        ]
        window._populate_results({"results_summary": summary})
        APP.processEvents()
        scan_result = {
            "param": "Sp4",
            "values": [0.5, 1.0, 1.5],
            "losses": [1.0, 0.0, 1.0],
            "gradients": [-2.0, 0.0, 2.0],
            "hessians": [4.0, 4.0, 4.0],
            "center": 1.0,
            "true_value": 1.0,
            "spacing": "linear",
            "bounds": [0.0, 2.0],
        }
        window._loss_scan_result = scan_result
        window.view_combo.setCurrentIndex(
            window.view_combo.findData("landscape")
        )
        quantity_combo = window.loss_scan_quantity_combo
        quantity_combo.setCurrentIndex(quantity_combo.findData("hessian"))
        APP.processEvents()
        plot = window.loss_scan_plot
        markers = [
            item for item in plot.items
            if getattr(item, "_hessian_marker", False)
        ]
        assert len(markers) == 1
        marker = markers[0]
        assert _named_curves(plot, "Elastic · final Hessian") == [marker]
        assert not _named_curves(plot, "Coupled · final Hessian")
        assert not _named_curves(plot, "Viscous · final Hessian")
        assert not _named_curves(plot, "Broken · final Hessian")
        x, y = marker.getData()
        np.testing.assert_allclose(x, [1.05])
        np.testing.assert_allclose(y, [6.5])
        assert marker.opts["symbol"] == "s"
        assert marker.opts["symbolSize"] >= 16.0
        inferred_entries = [
            entry for entry in window._loss_scan_legend_entries
            if entry["label"] == "Inferred"
        ]
        assert inferred_entries
        brush = marker.opts["symbolBrush"]
        brush_color = (
            brush.color() if hasattr(brush, "color") else QColor(str(brush))
        )
        assert brush_color.name().upper() == QColor(
            inferred_entries[0]["color"]
        ).name().upper()
        assert marker.opts["symbolPen"].color().name().upper() == "#FFFFFF"

        for quantity in ("loss", "gradient"):
            quantity_combo.setCurrentIndex(
                quantity_combo.findData(quantity)
            )
            APP.processEvents()
            assert not any(
                getattr(item, "_hessian_marker", False)
                for item in plot.items
            )
    finally:
        window.close()
        APP.processEvents()


def test_inverse_plugin_view_hooks_are_generic_and_lazy():
    created = []

    class FakeViewController:
        def __init__(self, host, key):
            self.host = host
            self.key = key
            self.widget = QWidget()
            self.events = []
            created.append(self)

        def render(self, host, result):
            self.events.append(("render", result))

        def invalidate(self, host):
            self.events.append("invalidate")

        def shutdown(self):
            self.events.append("shutdown")

    class HookPlugin(FakeInversePlugin):
        def __init__(self):
            super().__init__()
            self.available = False

        def inverse_view_specs(self):
            return [{"key": "extra", "label": "Extra view"}]

        def inverse_view_available(self, host, key):
            return bool(self.available)

        def create_inverse_view(self, host, key):
            return FakeViewController(host, key)

    plugin = HookPlugin()
    window = InverseWindow(plugin)
    try:
        window.show()
        APP.processEvents()
        keys = [
            window.view_combo.itemData(i)
            for i in range(window.view_combo.count())
        ]
        assert keys == ["steps", "landscape", "extra"]
        extra_index = window.view_combo.findData("extra")
        model = window.view_combo.model()
        assert not model.item(extra_index).isEnabled()
        assert window._plugin_views == {}
        window.view_combo.setCurrentIndex(extra_index)
        APP.processEvents()
        assert window._view_key == "steps"
        assert window._plugin_views == {}

        plugin.available = True
        window._refresh_view_availability()
        APP.processEvents()
        assert model.item(extra_index).isEnabled()
        window.view_combo.setCurrentIndex(extra_index)
        APP.processEvents()
        assert window._view_key == "extra"
        assert len(created) == 1
        view = created[0]
        assert window.plot_stack.currentWidget() is view.widget
        assert view.events and view.events[-1] == ("render", None)

        result = {"results_summary": []}
        window._populate_results(result)
        APP.processEvents()
        assert ("render", result) in view.events

        window._invalidate_plugin_views()
        assert "invalidate" in view.events
        plugin.available = False
        window._refresh_view_availability()
        APP.processEvents()
        assert window._view_key == "steps"
    finally:
        window.close()
    assert "shutdown" in created[0].events


def _filament_fake_trace(frames=3, *, static=False, offset=0.0):
    frames = 1 if static else max(1, int(frames))
    times = np.linspace(0.0, 1.0, frames)
    nodes = np.zeros((frames, 4, 2), dtype=float)
    x = np.linspace(0.0, 1.0, 4)
    for frame in range(frames):
        nodes[frame, :, 0] = x + offset
        nodes[frame, :, 1] = offset + 0.25 * frame + x
    return {
        "time": times.tolist(),
        "nodes": nodes.tolist(),
        "static": bool(static),
    }


def _filament_result_entries():
    truth = {
        "Sp4": 1.0,
        "tau_b": 1.0,
        "Beta": 0.0,
        "tau_s": 0.0,
        "k0": 1e12,
        "gamma": 2.0,
        "N": 10,
    }
    psi = 0.5 * math.pi
    return [
        {
            "int_idx": 0,
            "pass_index": 1,
            "pass_name": "Elastic",
            "int_params": dict(truth),
            "param_keys": ["Sp4"],
            "initial_guess": {"Sp4": 0.1},
            "Sp4_true": 1.0,
            "Sp4_inferred": 0.9,
            "fixed_params": {"tau_b": 0.0},
            "ext_params_list": [{"A": 1e-3, "w0": 0.0, "psi": psi}],
            "sim_params_list": [{
                "T_span": (0.0, 0.0),
                "T_eval": [0.0],
                "method": "hybr",
                "T_sim_max": 20.0,
            }],
            "trajectory": {
                "X_global": [[0.1], [0.5], [0.9]],
                "F_global": [3.0, 1.0, 0.2],
            },
        },
        {
            "int_idx": 0,
            "pass_index": 2,
            "pass_name": "Viscous",
            "int_params": dict(truth),
            "param_keys": ["tau_b"],
            "initial_guess": {"tau_b": 0.2},
            "tau_b_true": 1.0,
            "tau_b_inferred": 0.8,
            "fixed_params": {},
            "ext_params_list": [{"A": 1e-3, "w0": 1.0, "psi": psi}],
            "sim_params_list": [{
                "T_span": (0.0, 5.0),
                "T_eval": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                "method": "BDF",
                "T_sim_max": 20.0,
            }],
            "trajectory": {
                "X_global": [[0.2], [0.6], [0.8], [0.85]],
                "F_global": [4.0, 1.5, 0.3, 0.1],
            },
        },
    ]


class _FilamentJobRunnerPlugin(FilamentInversePlugin):
    def __init__(self, handler):
        super().__init__()
        self.handler = handler
        self.job_calls = []

    def inverse_view_job_runner(self, payload):
        copied = json.loads(json.dumps(payload))
        self.job_calls.append(copied)
        return self.handler(payload)


def _base_traces_for_payload(payload):
    role_offsets = {"truth": 0.0, "guess": 1.0, "inferred": 2.0}
    traces = []
    for job in payload["jobs"]:
        row = int(job.get("row_index", 0) or 0)
        role = str(job.get("role") or "")
        w0 = float((job.get("ext_params") or {}).get("w0", 0.0))
        static = w0 == 0.0
        traces.append(_filament_fake_trace(
            1 if static else 4,
            static=static,
            offset=10.0 * row + role_offsets.get(role, 3.0),
        ))
    return traces


def test_filament_inverse_view_eligibility_and_lifecycle():
    returned = []

    def handler(payload):
        traces = _base_traces_for_payload(payload)
        returned.append(traces)
        return traces

    plugin = _FilamentJobRunnerPlugin(handler)
    window = InverseWindow(plugin)
    closed = False
    try:
        window.show()
        APP.processEvents()
        index = window.view_combo.findData("filament")
        assert index >= 0
        model = window.view_combo.model()
        assert not model.item(index).isEnabled()
        assert not window._view_item_available("filament")
        window.view_combo.setCurrentIndex(index)
        APP.processEvents()
        assert window._view_key == "steps"
        assert window._plugin_views == {}

        entries = _filament_result_entries()
        multi = [dict(entries[0])]
        multi[0]["ext_params_list"] = [
            dict(item) for item in entries[0]["ext_params_list"]
        ] * 2
        window._populate_results({"results_summary": multi})
        APP.processEvents()
        assert not model.item(index).isEnabled()
        assert not window._view_item_available("filament")
        assert window._plugin_views == {}

        missing = [dict(entries[0])]
        missing[0]["sim_params_list"] = []
        window._populate_results({"results_summary": missing})
        APP.processEvents()
        assert not model.item(index).isEnabled()
        assert window._plugin_views == {}

        window._populate_results({"results_summary": entries})
        APP.processEvents()
        assert model.item(index).isEnabled()
        assert window._view_item_available("filament")
        window.view_combo.setCurrentIndex(index)
        APP.processEvents()
        assert window._view_key == "filament"
        view = window._plugin_views["filament"]
        assert len(view.rows) == 2
        assert returned and len(returned[0]) == 6
        assert len(plugin.job_calls) == 1
        assert plugin.job_calls[0]["jobs"][0]["job_id"] == "base:0:truth"

        # Entering live mode invalidates and disables the plugin view.
        window._show_initial_guesses(window._build_config())
        APP.processEvents()
        window._refresh_view_availability()
        APP.processEvents()
        assert window._live_mode is True
        assert not window._view_item_available("filament")
        assert not model.item(index).isEnabled()
        assert window._view_key == "steps"
        assert view.rows == []
        assert view.entries == []
        assert not view.snapshot_add_button.isEnabled()

        # Completed results make the view available again and render it.
        window._populate_results({"results_summary": entries})
        APP.processEvents()
        assert window._live_mode is False
        assert model.item(index).isEnabled()
        assert len(view.rows) == 2
        rows_before_close = list(view.rows)
        assert all(not row.playing for row in rows_before_close)
        assert all(
            not row.anim_timer.isActive() for row in rows_before_close
        )
        window.close()
        closed = True
        assert all(
            not row.anim_timer.isActive() for row in rows_before_close
        )
        assert view.rows == []
    finally:
        if not closed:
            window.close()
    APP.processEvents()


def test_filament_inverse_view_rows_playback_and_base_jobs():
    returned = []

    def handler(payload):
        traces = _base_traces_for_payload(payload)
        returned.append(traces)
        return traces

    plugin = _FilamentJobRunnerPlugin(handler)
    window = InverseWindow(plugin)
    try:
        window.show()
        APP.processEvents()
        window._populate_results({
            "results_summary": _filament_result_entries()
        })
        APP.processEvents()
        # Plugin views are lazy: no filament trace jobs before selection.
        assert plugin.job_calls == []
        index = window.view_combo.findData("filament")
        assert window._view_item_available("filament")
        window.view_combo.setCurrentIndex(index)
        APP.processEvents()
        view = window._plugin_views["filament"]
        rows = view.rows
        assert len(rows) == 2
        assert [row.label_text for row in rows] == ["Elastic", "Viscous"]
        for row in rows:
            assert row.plot.getAxis("left").autoSIPrefix is False
            assert row.plot.getAxis("bottom").autoSIPrefix is False
        assert view.snapshot_pass_combo.count() == 2
        assert [
            view.snapshot_pass_combo.itemText(i)
            for i in range(view.snapshot_pass_combo.count())
        ] == ["Elastic", "Viscous"]
        assert view.snapshot_iteration_spin.minimum() == 0
        assert view.snapshot_iteration_spin.maximum() == 2
        view.snapshot_pass_combo.setCurrentIndex(1)
        APP.processEvents()
        assert view.snapshot_iteration_spin.maximum() == 3

        # One batched base job per row and role, preserving reconstructed
        # cumulative state and serializable payloads.
        assert len(plugin.job_calls) == 1
        batch_jobs = plugin.job_calls[0]["jobs"]
        assert len(batch_jobs) == 6
        jobs_by_id = {job["job_id"]: job for job in batch_jobs}
        assert jobs_by_id["base:0:truth"]["int_params"]["Sp4"] == (
            pytest.approx(1.0)
        )
        assert jobs_by_id["base:0:truth"]["int_params"]["tau_b"] == (
            pytest.approx(1.0)
        )
        assert jobs_by_id["base:0:guess"]["int_params"]["Sp4"] == (
            pytest.approx(0.1)
        )
        assert jobs_by_id["base:0:guess"]["int_params"]["tau_b"] == (
            pytest.approx(0.0)
        )
        assert jobs_by_id["base:0:inferred"]["int_params"]["Sp4"] == (
            pytest.approx(0.9)
        )
        assert jobs_by_id["base:0:inferred"]["int_params"]["tau_b"] == (
            pytest.approx(0.0)
        )
        assert jobs_by_id["base:1:truth"]["int_params"]["Sp4"] == (
            pytest.approx(1.0)
        )
        assert jobs_by_id["base:1:truth"]["int_params"]["tau_b"] == (
            pytest.approx(1.0)
        )
        assert jobs_by_id["base:1:guess"]["int_params"]["Sp4"] == (
            pytest.approx(0.9)
        )
        assert jobs_by_id["base:1:guess"]["int_params"]["tau_b"] == (
            pytest.approx(0.2)
        )
        assert jobs_by_id["base:1:inferred"]["int_params"]["Sp4"] == (
            pytest.approx(0.9)
        )
        assert jobs_by_id["base:1:inferred"]["int_params"]["tau_b"] == (
            pytest.approx(0.8)
        )
        assert jobs_by_id["base:1:inferred"]["ext_params"]["w0"] == (
            pytest.approx(1.0)
        )
        assert jobs_by_id["base:1:inferred"]["sim_params"]["T_eval"] == [
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0,
        ]
        json.dumps(plugin.job_calls[0])

        base_traces = returned[0]
        for row in rows:
            assert sorted(row.traces) == ["guess", "inferred", "truth"]
        assert (
            rows[0].curves["truth"].opts["pen"].color().name().upper()
            == YELLOW.upper()
        )
        assert (
            rows[0].curves["guess"].opts["pen"].color().name().upper()
            == SKY.upper()
        )
        for role_index, role in enumerate(("truth", "guess", "inferred")):
            assert rows[0].traces[role] is base_traces[role_index]
            assert rows[1].traces[role] is base_traces[3 + role_index]
        for row, base_index in ((rows[0], 0), (rows[1], 3)):
            frame = int(row.frame)
            for offset, role in enumerate(("truth", "guess", "inferred")):
                curve = _named_curves(row.plot, role)
                assert len(curve) == 1
                nodes = np.asarray(
                    base_traces[base_index + offset]["nodes"], dtype=float
                )
                x, y = curve[0].getData()
                np.testing.assert_allclose(x, nodes[frame, :, 0])
                np.testing.assert_allclose(y, nodes[frame, :, 1])

        # Static row: single frame, disabled controls, no timer.
        static_row, dynamic_row = rows
        assert static_row.static is True
        assert static_row.frame_max == 0
        assert static_row.frame == 0
        assert not static_row.playback_widget.isVisible()
        assert not static_row.play_button.isEnabled()
        assert not static_row.frame_slider.isEnabled()
        assert static_row.frame_slider.maximum() == 0
        assert not static_row.anim_timer.isActive()
        assert static_row.time_label.text() == "t = 0"

        # Dynamic row starts paused; scrub/toggle work independently.
        assert dynamic_row.static is False
        assert dynamic_row.playback_widget.isVisible()
        assert (
            dynamic_row.playback_widget.geometry().top()
            > dynamic_row.plot_widget.geometry().bottom()
        )
        assert dynamic_row.frame_max == 3
        assert dynamic_row.frame_slider.maximum() == 3
        assert dynamic_row.frame_slider.isEnabled()
        assert dynamic_row.play_button.isEnabled()
        assert dynamic_row.playing is False
        assert not dynamic_row.anim_timer.isActive()
        dynamic_row.toggle_play()
        assert dynamic_row.playing is True
        assert dynamic_row.anim_timer.isActive()
        dynamic_row.toggle_play()
        assert dynamic_row.playing is False
        assert not dynamic_row.anim_timer.isActive()
        dynamic_row.set_frame(2)
        assert dynamic_row.frame == 2
        assert dynamic_row.frame_slider.value() == 2
        assert dynamic_row.time_label.text() == "t = 0.6667"
        nodes2 = np.asarray(base_traces[5]["nodes"], dtype=float)
        x, y = dynamic_row.curves["inferred"].getData()
        np.testing.assert_allclose(x, nodes2[2, :, 0])
        np.testing.assert_allclose(y, nodes2[2, :, 1])
        dynamic_row.frame_slider.setValue(1)
        APP.processEvents()
        assert dynamic_row.frame == 1
        # Scrubbing row 2 leaves row 1 untouched.
        assert static_row.frame == 0
        dynamic_row.toggle_play()
        assert dynamic_row.playing is True
        assert dynamic_row.anim_timer.isActive()

        # Re-entering the Filament view pauses active playback.
        window.view_combo.setCurrentIndex(
            window.view_combo.findData("steps")
        )
        APP.processEvents()
        window.view_combo.setCurrentIndex(index)
        APP.processEvents()
        assert dynamic_row.playing is False
        assert not dynamic_row.anim_timer.isActive()
    finally:
        window.close()
        APP.processEvents()


def test_filament_inverse_view_reports_partial_base_trace_errors():
    def handler(payload):
        if "jobs" in payload:
            return [
                {"error": "simulation failed"}
                if job["job_id"] == "base:0:inferred"
                else _filament_fake_trace(1, static=True, offset=index)
                for index, job in enumerate(payload["jobs"])
            ]
        return _filament_fake_trace(1, static=True, offset=5.0)

    plugin = _FilamentJobRunnerPlugin(handler)
    window = InverseWindow(plugin)
    try:
        window.show()
        APP.processEvents()
        window._populate_results({
            "results_summary": _filament_result_entries()
        })
        APP.processEvents()
        window.view_combo.setCurrentIndex(
            window.view_combo.findData("filament")
        )
        APP.processEvents()
        view = window._plugin_views["filament"]
        assert len(view.rows) == 2
        assert sorted(view.rows[0].traces) == ["guess", "truth"]
        assert sorted(view.rows[1].traces) == [
            "guess", "inferred", "truth",
        ]
        assert "simulation failed" in view.snapshot_status_label.text()
        x, _y = view.rows[0].curves["inferred"].getData()
        assert x is None or len(x) == 0
    finally:
        window.close()
        APP.processEvents()


def test_filament_inverse_view_snapshot_overlays_cache_and_clear():
    snapshot_calls = []

    def handler(payload):
        if "jobs" in payload:
            return _base_traces_for_payload(payload)
        snapshot_calls.append(json.loads(json.dumps(payload)))
        state = payload["int_params"]
        return _filament_fake_trace(
            2,
            static=False,
            offset=float(state.get("Sp4", 0.0))
            + float(state.get("tau_b", 0.0)),
        )

    plugin = _FilamentJobRunnerPlugin(handler)
    window = InverseWindow(plugin)
    try:
        window.show()
        APP.processEvents()
        window._populate_results({
            "results_summary": _filament_result_entries()
        })
        APP.processEvents()
        window.view_combo.setCurrentIndex(
            window.view_combo.findData("filament")
        )
        APP.processEvents()
        view = window._plugin_views["filament"]
        rows = view.rows

        # Snapshot selected pass at iteration k=1.
        view.snapshot_pass_combo.setCurrentIndex(0)
        APP.processEvents()
        view.snapshot_iteration_spin.setValue(1)
        view.snapshot_add_button.click()
        APP.processEvents()
        assert len(snapshot_calls) == 1
        snap0 = snapshot_calls[0]
        assert snap0["job_id"] == "snapshot:0:1:1"
        assert snap0["k"] == 1
        assert snap0["row_index"] == 0
        assert snap0["role"] == "snapshot"
        assert snap0["int_params"]["Sp4"] == pytest.approx(0.5)
        assert snap0["int_params"]["tau_b"] == pytest.approx(0.0)
        assert snap0["ext_params"]["w0"] == pytest.approx(0.0)
        assert isinstance(snap0["sim_params"]["T_eval"], list)
        json.dumps(snap0)

        assert len(view.snapshot_cache) == 1
        key0 = next(iter(view.snapshot_cache))
        assert key0[0] == 0
        assert key0[1] == 1
        assert key0[2] == "Elastic"
        assert key0[4] == 1
        assert len(rows[0].snapshot_curves) == 1
        assert len(rows[1].snapshot_curves) == 0
        overlay0 = _named_curves(rows[0].plot, "snapshot")
        assert len(overlay0) == 1
        assert rows[0].snapshot_curves[0] is overlay0[0]
        x, y = overlay0[0].getData()
        np.testing.assert_allclose(x, np.linspace(0.0, 1.0, 4) + 0.5)
        np.testing.assert_allclose(y, np.linspace(0.0, 1.0, 4) + 0.5)
        assert "Added snapshot" in view.snapshot_status_label.text()

        # Re-adding the same pass/k/condition uses the cache.
        calls_before = len(snapshot_calls)
        view.snapshot_add_button.click()
        APP.processEvents()
        assert len(snapshot_calls) == calls_before
        assert len(rows[0].snapshot_curves) == 1
        assert "cached" in view.snapshot_status_label.text()

        # Second pass k=2 includes pass-1 inferred Sp4 and current fixed state.
        view.snapshot_pass_combo.setCurrentIndex(1)
        APP.processEvents()
        assert view.snapshot_iteration_spin.maximum() == 3
        view.snapshot_iteration_spin.setValue(2)
        view.snapshot_add_button.click()
        APP.processEvents()
        assert len(snapshot_calls) == 2
        snap1 = snapshot_calls[1]
        assert snap1["job_id"] == "snapshot:0:2:2"
        assert snap1["int_params"]["Sp4"] == pytest.approx(0.9)
        assert snap1["int_params"]["tau_b"] == pytest.approx(0.8)
        assert len(view.snapshot_cache) == 2
        assert len(rows[0].snapshot_curves) == 1
        assert len(rows[1].snapshot_curves) == 1

        # Overlays stay on their row and follow that row's playback frame,
        # clamping when the row runs past the snapshot frame count.
        assert rows[1].playing is False
        assert not rows[1].anim_timer.isActive()
        key1 = next(key for key in view.snapshot_cache if key[1] == 2)
        snapshot_nodes = np.asarray(
            view.snapshot_cache[key1]["nodes"], dtype=float
        )
        overlay1 = rows[1].snapshot_curves[0]
        rows[1].set_frame(0)
        x, y = overlay1.getData()
        np.testing.assert_allclose(x, snapshot_nodes[0, :, 0])
        np.testing.assert_allclose(y, snapshot_nodes[0, :, 1])
        rows[1].set_frame(1)
        x, y = overlay1.getData()
        np.testing.assert_allclose(x, snapshot_nodes[1, :, 0])
        np.testing.assert_allclose(y, snapshot_nodes[1, :, 1])
        rows[1].set_frame(3)
        x, y = overlay1.getData()
        np.testing.assert_allclose(x, snapshot_nodes[1, :, 0])
        np.testing.assert_allclose(y, snapshot_nodes[1, :, 1])
        assert len(rows[0].snapshot_curves) == 1

        # Clear removes overlays and cache; re-adding requests a fresh trace.
        view.snapshot_clear_button.click()
        APP.processEvents()
        assert view.snapshot_cache == {}
        assert view._snapshot_overlays == {}
        assert all(row.snapshot_curves == [] for row in rows)
        assert all(
            _named_curves(row.plot, "snapshot") == [] for row in rows
        )
        assert view.snapshot_status_label.text() == "Cleared snapshots."
        calls_before = len(snapshot_calls)
        view.snapshot_iteration_spin.setValue(2)
        view.snapshot_add_button.click()
        APP.processEvents()
        assert len(snapshot_calls) == calls_before + 1
        assert len(rows[1].snapshot_curves) == 1

        # Multiple iteration overlays on one row use an ordered gradient,
        # independent of the order in which snapshots were added.
        from model_plugins.filament.inverse_view import (
            snapshot_gradient_color,
        )

        view.snapshot_pass_combo.setCurrentIndex(0)
        APP.processEvents()
        for iteration in (2, 0, 1):
            view.snapshot_iteration_spin.setValue(iteration)
            view.snapshot_add_button.click()
            APP.processEvents()
        assert len(rows[0].snapshot_curves) == 3
        colors_by_iteration = {
            int(curve._snapshot_key[4]): (
                curve.opts["pen"].color().name().upper()
            )
            for curve in rows[0].snapshot_curves
        }
        assert colors_by_iteration == {
            iteration: snapshot_gradient_color(iteration, 3).upper()
            for iteration in (0, 1, 2)
        }
        assert len(set(colors_by_iteration.values())) == 3
        truth_color = (
            rows[0].curves["truth"].opts["pen"].color().name().upper()
        )
        assert truth_color not in set(colors_by_iteration.values())

        middle_curve = next(
            curve for curve in rows[0].snapshot_curves
            if int(curve._snapshot_key[4]) == 1
        )
        rows[0].remove_snapshot_overlay(middle_curve._snapshot_key)
        assert len(rows[0].snapshot_curves) == 2
        remaining_colors = {
            int(curve._snapshot_key[4]): (
                curve.opts["pen"].color().name().upper()
            )
            for curve in rows[0].snapshot_curves
        }
        assert remaining_colors == {
            0: snapshot_gradient_color(0, 2).upper(),
            2: snapshot_gradient_color(1, 2).upper(),
        }
    finally:
        window.close()
        APP.processEvents()


def test_filament_inverse_view_clear_invalidates_pending_snapshots():
    def handler(payload):
        if "jobs" in payload:
            return _base_traces_for_payload(payload)
        raise AssertionError("unexpected synchronous snapshot call")

    plugin = _FilamentJobRunnerPlugin(handler)
    window = InverseWindow(plugin)
    try:
        window.show()
        APP.processEvents()
        window._populate_results({
            "results_summary": _filament_result_entries()
        })
        APP.processEvents()
        window.view_combo.setCurrentIndex(
            window.view_combo.findData("filament")
        )
        APP.processEvents()
        view = window._plugin_views["filament"]
        rows = view.rows
        plugin.inverse_view_job_runner = None
        requests = []

        def fake_request(payload):
            requests.append(payload)
            return len(requests)

        with patch.object(
            view.snapshot_controller,
            "request_payload",
            side_effect=fake_request,
        ):
            view.snapshot_pass_combo.setCurrentIndex(0)
            APP.processEvents()
            view.snapshot_iteration_spin.setValue(0)
            view.snapshot_add_button.click()
            assert len(requests) == 1
            assert view._snapshot_inflight is not None
            assert len(view._snapshot_pending) == 1
            # Second request queues because the backend has one pending slot.
            view.snapshot_iteration_spin.setValue(1)
            view.snapshot_add_button.click()
            assert len(requests) == 1
            assert len(view._snapshot_queue) == 1
            assert len(view._snapshot_pending) == 2

            view.clear_snapshots()
            assert view.snapshot_cache == {}
            assert len(view._snapshot_queue) == 0
            assert len(view._snapshot_pending) == 0

            # A stale in-flight completion is ignored.
            view._on_snapshot_finished(
                1, _filament_fake_trace(2, static=False, offset=99.0)
            )
            assert view._snapshot_inflight is None
            assert view.snapshot_cache == {}
            assert all(row.snapshot_curves == [] for row in rows)
            assert len(requests) == 1
            assert view.snapshot_status_label.text() == "Cleared snapshots."
    finally:
        window.close()
        APP.processEvents()


def test_inverse_plot_axes_align_for_shared_x_steps_view():
    from gui_common.plot_alignment import axis_natural_width

    window = InverseWindow(FilamentInversePlugin())
    try:
        window.show()
        APP.processEvents()
        config = window._build_config()
        config["passes"] = [{
            "name": "Sp4",
            "params": ["Sp4", "tau_b"],
            "data_filter": "all",
            "initial_guess": {"Sp4": 0.1, "tau_b": 0.2},
            "fixed_params": {},
        }]
        window._show_initial_guesses(config)
        for _ in range(5):
            APP.processEvents()
        assert window._view_key == "steps"
        value_axis = window.value_plot.getAxis("left")
        loss_axis = window.loss_plot.getAxis("left")

        def assert_aligned(label):
            value_rect = _plot_viewport_rect(
                window.plot_widget, window.value_plot
            )
            loss_rect = _plot_viewport_rect(
                window.plot_widget, window.loss_plot
            )
            assert value_rect.width() > 0, label
            assert loss_rect.width() > 0, label
            assert abs(value_rect.left() - loss_rect.left()) <= 1, label
            assert abs(value_rect.right() - loss_rect.right()) <= 1, label
            assert abs(
                value_axis.geometry().width()
                - loss_axis.geometry().width()
            ) <= 1, label
            return value_rect

        initial_rect = assert_aligned("initial render")
        initial_width = loss_axis.fixedWidth
        assert initial_width is not None

        # A wider y-range tick label must widen both shared-x plot areas.
        window.plot_settings.update_state(
            window._PLOT_LOSS_KEY,
            y_auto=False,
            y_min=-1e6,
            y_max=1e6,
        )
        for _ in range(5):
            APP.processEvents()
        assert_aligned("after y-range change")
        assert loss_axis.fixedWidth == value_axis.fixedWidth
        assert loss_axis.fixedWidth > initial_width

        # Axis style/font changes recompute and re-apply the common width.
        width_before_font = loss_axis.fixedWidth
        window.plot_settings.update_state(
            window._PLOT_LOSS_KEY, tick_font_size=20.0
        )
        for _ in range(5):
            APP.processEvents()
        assert_aligned("after style change")
        assert loss_axis.fixedWidth > width_before_font

        # Shared-x range synchronisation stays immediate and intact.
        window.value_plot.vb.setXRange(0.1, 0.4, padding=0)
        assert np.allclose(
            window.loss_plot.vb.viewRange()[0], (0.1, 0.4)
        )
        window.loss_plot.vb.setXRange(0.2, 0.8, padding=0)
        assert np.allclose(
            window.value_plot.vb.viewRange()[0], (0.2, 0.8)
        )
        for _ in range(5):
            APP.processEvents()
        assert np.allclose(
            window.value_plot.vb.viewRange()[0], (0.2, 0.8)
        )
        assert np.allclose(
            window.loss_plot.vb.viewRange()[0], (0.2, 0.8)
        )
        assert_aligned("after x-range sync")

        # Window/plot resize keeps the aligned edges.
        rect_before_resize = assert_aligned("before resize")
        window.resize(960, 680)
        for _ in range(5):
            APP.processEvents()
        resized_rect = assert_aligned("after resize")
        assert resized_rect.width() != rect_before_resize.width()

        # Landscape is a single plot; natural and fixed widths stay coherent
        # across quantity/label changes.
        result = {
            "param": "Sp4",
            "values": [0.5, 1.0, 1.5],
            "losses": [1.0, 0.0, 1.0],
            "gradients": [-2.0, 0.0, 2.0],
            "hessians": [4.0, 4.0, 4.0],
            "center": 1.0,
            "true_value": 1.0,
            "min": 0.5,
            "max": 1.5,
            "points": 3,
            "step": 0.5,
            "spacing": "linear",
        }
        window._on_loss_scan_finished(7, result)
        for _ in range(5):
            APP.processEvents()
        assert window._view_key == "landscape"
        scan_rect = _plot_viewport_rect(
            window.loss_scan_widget, window.loss_scan_plot
        )
        assert scan_rect.width() > 0
        scan_axis = window.loss_scan_plot.getAxis("left")
        if scan_axis.fixedWidth is not None:
            assert abs(
                scan_axis.fixedWidth - axis_natural_width(scan_axis)
            ) <= 1

        window.loss_scan_quantity_combo.setCurrentIndex(
            window.loss_scan_quantity_combo.findData("hessian")
        )
        for _ in range(5):
            APP.processEvents()
        assert "d²L/dp²" in scan_axis.labelText
        if scan_axis.fixedWidth is not None:
            assert abs(
                scan_axis.fixedWidth - axis_natural_width(scan_axis)
            ) <= 1
        assert _plot_viewport_rect(
            window.loss_scan_widget, window.loss_scan_plot
        ).width() > 0
    finally:
        window.close()
        APP.processEvents()


def test_filament_inverse_rows_align_plot_areas():
    base_offsets = {0: 0.0, 1: 1e6}
    role_offsets = {"truth": 0.0, "guess": 0.1, "inferred": 0.2}

    def handler(payload):
        if "jobs" in payload:
            traces = []
            for job in payload["jobs"]:
                row = int(job.get("row_index", 0) or 0)
                role = str(job.get("role") or "")
                w0 = float((job.get("ext_params") or {}).get("w0", 0.0))
                static = w0 == 0.0
                traces.append(_filament_fake_trace(
                    1 if static else 4,
                    static=static,
                    offset=base_offsets.get(row, 0.0)
                    + role_offsets.get(role, 0.3),
                ))
            return traces
        return _filament_fake_trace(2, static=False, offset=123456.0)

    plugin = _FilamentJobRunnerPlugin(handler)
    window = InverseWindow(plugin)
    try:
        window.show()
        APP.processEvents()
        window._populate_results({
            "results_summary": _filament_result_entries()
        })
        APP.processEvents()
        window.view_combo.setCurrentIndex(
            window.view_combo.findData("filament")
        )
        for _ in range(5):
            APP.processEvents()
        view = window._plugin_views["filament"]
        rows = view.rows
        assert len(rows) == 2
        if rows[1].playing:
            rows[1].toggle_play()

        def assert_rows_aligned(label):
            rects = [
                _plot_viewport_rect(row.plot_widget, row.plot)
                for row in rows
            ]
            for rect in rects:
                assert rect.width() > 0, label
            for rect in rects[1:]:
                assert abs(rect.left() - rects[0].left()) <= 1, label
                assert abs(rect.right() - rects[0].right()) <= 1, label
            widths = [
                row.plot.getAxis("left").fixedWidth for row in rows
            ]
            assert all(width is not None for width in widths), label
            assert max(widths) - min(widths) <= 1, label
            return rects

        initial_rects = assert_rows_aligned("initial render")
        initial_width = rows[0].plot.getAxis("left").fixedWidth

        # Snapshot overlay changes the scale/ticks of its row only, while the
        # shared row alignment grows both plot areas together.
        view.snapshot_pass_combo.setCurrentIndex(0)
        APP.processEvents()
        view.snapshot_iteration_spin.setValue(1)
        view.snapshot_add_button.click()
        for _ in range(5):
            APP.processEvents()
        assert len(rows[0].snapshot_curves) == 1
        assert len(rows[1].snapshot_curves) == 0
        assert_rows_aligned("after snapshot")
        snapshot_width = rows[0].plot.getAxis("left").fixedWidth
        assert snapshot_width > initial_width

        view.snapshot_clear_button.click()
        for _ in range(5):
            APP.processEvents()
        assert all(row.snapshot_curves == [] for row in rows)
        assert_rows_aligned("after clear snapshots")

        # Direct range changes recompute the common axis width.
        width_before_range = rows[0].plot.getAxis("left").fixedWidth
        rows[0].plot.vb.setRange(
            xRange=(-1e5, 1e5),
            yRange=(-1e5, 1e5),
            padding=0,
        )
        for _ in range(5):
            APP.processEvents()
        assert_rows_aligned("after range change")
        range_width = rows[0].plot.getAxis("left").fixedWidth
        assert range_width > width_before_range

        # Window/row resize keeps all row plot areas aligned.
        rect_before_resize = assert_rows_aligned("before resize")
        window.resize(960, 680)
        for _ in range(5):
            APP.processEvents()
        resized_rects = assert_rows_aligned("after resize")
        assert resized_rects[0].width() != rect_before_resize[0].width()
    finally:
        window.close()
        APP.processEvents()


def test_filament_inverse_view_state_and_segment_helpers():
    from types import SimpleNamespace

    from model_plugins.filament.inverse_view import (
        entries_eligible,
        max_visible_iteration,
        reconstruct_state,
        resolve_iteration_vector,
        snapshot_cache_key,
        visible_trajectory_segments,
    )

    entries = _filament_result_entries()
    assert entries_eligible({"results_summary": entries}) is True
    assert entries_eligible({"results_summary": []}) is False
    assert entries_eligible({"results_summary": entries}, live=True) is False

    truth0 = reconstruct_state(None, entries, 0, mode="truth")
    assert truth0["Sp4"] == pytest.approx(1.0)
    assert truth0["tau_b"] == pytest.approx(1.0)
    guess0 = reconstruct_state(None, entries, 0, mode="guess")
    assert guess0["Sp4"] == pytest.approx(0.1)
    assert guess0["tau_b"] == pytest.approx(0.0)
    inferred0 = reconstruct_state(None, entries, 0, mode="inferred")
    assert inferred0["Sp4"] == pytest.approx(0.9)
    assert inferred0["tau_b"] == pytest.approx(0.0)
    inferred1 = reconstruct_state(None, entries, 1, mode="inferred")
    # Earlier pass inferred Sp4 carries forward; truth tau_b is replaced by
    # this pass's inferred tau_b (no fixed override).
    assert inferred1["Sp4"] == pytest.approx(0.9)
    assert inferred1["tau_b"] == pytest.approx(0.8)
    step1 = reconstruct_state(None, entries, 1, mode="snapshot", k=1)
    assert step1["Sp4"] == pytest.approx(0.9)
    assert step1["tau_b"] == pytest.approx(0.6)
    assert reconstruct_state(
        None, entries, 1, mode="snapshot", k=9
    ) is None

    # Fallback fixed_params lookup from host.config.passes.
    host = SimpleNamespace(
        true_params={"Sp4": 1.0, "tau_b": 1.0},
        config=SimpleNamespace(passes=[{
            "name": "Elastic",
            "fixed_params": {"tau_b": 0.0},
        }]),
    )
    entry_no_fixed = {
        "int_idx": 0,
        "pass_index": 1,
        "pass_name": "Elastic",
        "param_keys": ["Sp4"],
        "initial_guess": {"Sp4": 0.2},
        "Sp4_inferred": 0.8,
    }
    fallback = reconstruct_state(
        host, [entry_no_fixed], 0, mode="inferred"
    )
    assert fallback["Sp4"] == pytest.approx(0.8)
    assert fallback["tau_b"] == pytest.approx(0.0)

    # Local restarts: only the best local segment is visible; when multiple
    # visible segments have step k, the lowest-loss candidate wins (ties keep
    # the first segment).
    mixed_low = {
        "X_local": [[[1.0], [2.0]]],
        "F_local": [[3.0, 2.0]],
        "X_global": [[2.0], [9.0], [10.0]],
        "F_global": [2.0, 2.5, 1.0],
    }
    segments = visible_trajectory_segments(mixed_low)
    assert len(segments) == 2
    assert segments[0]["local_optimization"] is True
    assert segments[1]["local_optimization"] is False
    assert max_visible_iteration({"trajectory": mixed_low}) == 1
    assert resolve_iteration_vector(mixed_low, 0)["vector"].tolist() == [
        9.0
    ]
    assert resolve_iteration_vector(mixed_low, 1)["vector"].tolist() == [
        10.0
    ]
    mixed_tie = {
        "X_local": [[[1.0], [2.0]]],
        "F_local": [[3.0, 2.0]],
        "X_global": [[2.0], [9.0], [10.0]],
        "F_global": [2.0, 3.0, 4.0],
    }
    tie = resolve_iteration_vector(mixed_tie, 0)
    assert tie["segment_index"] == 0
    assert tie["vector"].tolist() == [1.0]
    assert resolve_iteration_vector(mixed_tie, 1)["vector"].tolist() == [
        2.0
    ]
    hidden_restart = {
        "X_local": [
            [[10.0], [20.0]],
            [[1.0], [2.0]],
        ],
        "F_local": [[3.0, 2.0], [5.0, 4.0]],
        "X_global": [[20.0], [2.0]],
        "F_global": [2.0, 4.0],
    }
    visible = visible_trajectory_segments(hidden_restart)
    assert len(visible) == 1
    assert visible[0]["endpoint_index"] == 1
    assert resolve_iteration_vector(hidden_restart, 0)[
        "vector"
    ].tolist() == [10.0]

    key_a = snapshot_cache_key(entries[0], 1)
    assert key_a == snapshot_cache_key(entries[0], 1)
    assert key_a != snapshot_cache_key(entries[0], 2)
    assert key_a != snapshot_cache_key(entries[1], 1)
    alt_condition = dict(entries[0])
    alt_condition["ext_params_list"] = [{
        "A": 2e-3, "w0": 0.0, "psi": 0.5 * math.pi,
    }]
    assert snapshot_cache_key(alt_condition, 1) != key_a
    numpy_entry = dict(entries[0])
    numpy_entry["sim_params_list"] = [{
        "T_span": (np.float64(0.0), np.float64(0.0)),
        "T_eval": np.asarray([0.0]),
        "method": "hybr",
        "T_sim_max": np.float64(20.0),
    }]
    assert snapshot_cache_key(numpy_entry, 1) == key_a


def test_collapsible_panels_and_header_widgets():
    box = CollapsibleGroupBox("Foldable section")
    try:
        visible_child = QLabel("Visible")
        hidden_child = QLabel("Explicitly hidden")
        box.content_layout().addWidget(visible_child)
        box.content_layout().addWidget(hidden_child)
        hidden_child.setVisible(False)
        box.show()
        APP.processEvents()

        assert box.title() == "Foldable section"
        assert isinstance(box, QGroupBox)
        assert not box.is_collapsed()
        assert box.content_widget().isVisible()
        assert visible_child.isVisible()
        assert not hidden_child.isVisible()
        expanded_height = box.sizeHint().height()

        box.header_button.click()
        APP.processEvents()
        assert box.is_collapsed()
        assert not box.content_widget().isVisible()
        assert box.sizeHint().height() < expanded_height

        # Outer visibility changes must not override the folded state.
        box.setVisible(False)
        box.setVisible(True)
        APP.processEvents()
        assert not box.content_widget().isVisible()

        box.set_collapsed(False)
        APP.processEvents()
        assert not box.is_collapsed()
        assert box.content_widget().isVisible()
        assert visible_child.isVisible()
        assert not hidden_child.isVisible()
        assert hidden_child.isHidden()

        box.setTitle("Renamed section")
        assert box.title() == "Renamed section"
        assert box.header_button.text() == "Renamed section"
    finally:
        box.close()


    from PySide6.QtWidgets import QToolButton

    button = QToolButton()
    button.setText("Header action")
    box = CollapsibleGroupBox("Header widget section", header_widget=button)
    explicit_hidden = QToolButton()
    explicit_hidden.setText("Hidden action")
    explicit_hidden.hide()
    box2 = CollapsibleGroupBox(
        "Initially hidden header widget", header_widget=explicit_hidden
    )
    try:
        box.show()
        box2.show()
        APP.processEvents()
        assert box.header_widget() is button
        assert button.parentWidget() is box
        assert button.isVisible()
        assert button.geometry().left() >= box.header_button.geometry().right()
        assert not box.content_widget().isAncestorOf(button)
        assert box2.header_widget() is explicit_hidden
        assert not explicit_hidden.isVisible()
        assert explicit_hidden.isHidden()

        box.header_button.click()
        box2.header_button.click()
        APP.processEvents()
        assert box.is_collapsed()
        assert not button.isVisible()
        assert button.isHidden()
        assert not explicit_hidden.isVisible()
        box.header_button.click()
        box2.header_button.click()
        APP.processEvents()
        assert box.isVisible()
        assert button.isVisible()
        assert not explicit_hidden.isVisible()
        assert explicit_hidden.isHidden()

        # An explicit hide while expanded survives collapse/expand cycles.
        button.setVisible(False)
        box.set_collapsed(True)
        box.set_collapsed(False)
        APP.processEvents()
        assert not button.isVisible()
        assert button.isHidden()
    finally:
        box.close()
        box2.close()


    window = InverseWindow(FilamentInversePlugin())
    try:
        window.show()
        APP.processEvents()
        panels = [
            (window.gt_box, "Ground truth"),
            (window.experimental_box, "Experimental Parameters"),
            (window.inference_box, "Inference Parameters"),
        ]
        assert window.landscape_page.isAncestorOf(window.loss_scan_box)
        assert not window.left_content.isAncestorOf(window.loss_scan_box)
        for panel, title in panels:
            assert isinstance(panel, CollapsibleGroupBox)
            assert panel.title() == title
            assert not panel.is_collapsed()
            assert panel.content_widget().isVisible()
            if panel is window.gt_box:
                assert panel.header_widget() is window.gt_preset_button
            else:
                assert panel.header_widget() is None
        assert window.gt_preset_button.isVisible()
        assert window.btn_load_preset.isVisible()
        # The inverse true panel is content of Ground truth, not a second
        # nested folding layer.
        assert not isinstance(
            window.true_panel.group_box("Internal parameters"),
            CollapsibleGroupBox,
        )
        window.pass_box.set_collapsed(True)
        APP.processEvents()
        assert window.pass_box.is_collapsed()
        assert not window.pass_preset_combo.isVisible()
        window.pass_box.set_collapsed(False)
        APP.processEvents()
        assert not window.pass_box.is_collapsed()
        assert window.pass_preset_combo.isVisible()

        changed = []
        window.true_panel.valueChanged.connect(changed.append)
        expanded_height = window.left_content.sizeHint().height()
        for panel, _title in panels:
            panel.header_button.click()
        APP.processEvents()
        assert all(panel.is_collapsed() for panel, _title in panels)
        assert all(
            not panel.content_widget().isVisible()
            for panel, _title in panels
        )
        assert window.left_content.sizeHint().height() < expanded_height
        assert not window.true_panel.isVisible()
        assert not window.gt_preset_button.isVisible()
        assert window.btn_load_preset.isVisible()
        assert not window.experimental_box.content_widget().isVisible()
        assert changed == []

        # Batch editor state hidden by its own mode switch remains preserved.
        assert not window.ext_product_widget.isVisible()
        for panel, _title in panels:
            panel.set_collapsed(False)
        APP.processEvents()
        assert all(not panel.is_collapsed() for panel, _title in panels)
        assert window.true_panel.isVisible()
        assert window.gt_preset_button.isVisible()
        assert window.experimental_box.isVisible()
        assert window.ext_rows_widget.isVisible()
        assert not window.ext_product_widget.isVisible()
        assert changed == []
    finally:
        window.close()


    window = ForwardWindow(FilamentForwardPlugin())
    try:
        window.show()
        APP.processEvents()
        groups = {
            key: window.panel.group_box(key)
            for key in ("Simulation", "Internal", "External")
        }
        for key, box in groups.items():
            assert isinstance(box, CollapsibleGroupBox)
            assert box.title() == key
            assert not box.is_collapsed()
            assert box.content_widget().isVisible()

        expanded_height = window.panel.sizeHint().height()
        groups["Simulation"].header_button.click()
        APP.processEvents()
        assert groups["Simulation"].is_collapsed()
        assert not window.mode_control.isVisible()
        assert window.initial_control.isVisible()
        assert window.panel.sizeHint().height() < expanded_height

        groups["Internal"].header_button.click()
        APP.processEvents()
        assert groups["Internal"].is_collapsed()
        assert not window.initial_control.isVisible()
        assert window.panel.value("N") is not None

        groups["Simulation"].set_collapsed(False)
        groups["Internal"].set_collapsed(False)
        APP.processEvents()
        assert window.mode_control.isVisible()
        assert window.initial_control.isVisible()
        assert window.panel.group_box("Simulation") is groups["Simulation"]
        assert window.panel.group_box("Internal") is groups["Internal"]
    finally:
        window.close()
