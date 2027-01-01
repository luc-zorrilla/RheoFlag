"""GUI contribution for the viscoelastic-filament model plugin.

The generic forward/inverse shells in :mod:`gui_common` provide layout,
playback, plot settings, job management and persistence.  This module supplies
only the filament parameter controls, view/render hooks and workflow mappings.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QSizePolicy, QSpinBox, QWidget

from forward.forward_gui.analysis import fit_pca, pca_mode_shape, spatial_fourier, tip_data
from forward.forward_gui.initial_position import nodes_to_x0, validate_x0, x0_to_nodes
from forward.forward_gui.markdown_math import md_latex
from forward.forward_gui.schema import (
    DEFAULT_DYNAMIC_SOLVER,
    DEFAULT_STATIC_SOLVER,
    DYNAMIC_SOLVER_METHODS,
    DYNAMIC_SOLVER_OPTION_KEYS,
    FORWARD_SCHEMA,
    STATIC_SOLVER_METHODS,
    STATIC_SOLVER_OPTION_KEYS,
    INVERSE_TRUE_SCHEMA,
    PARAM_SPECS,
)
from forward.forward_gui.simulator import MAX_SIMULATION_SAMPLES
from forward.forward_gui.trace_io import load_trace, save_trace
from forward.forward_gui.theme import (
    AXIS_COLOR,
    BORDER,
    INITIAL_TRACE,
    MUTED,
    ORANGE,
    PALETTE,
    PURPLE,
    SURFACE,
    TEXT,
)
from forward.forward_gui.widgets.direction_dial import FlowDirectionDial
from forward.forward_gui.widgets.initial_position import InitialPositionControl
from forward.forward_gui.widgets.mode_switch import SimulationModeControl
from model_api.plugin import BatchActionSpec
from model_api.trace import PlotTargetSpec, SimulationRequest
from model_plugins.filament import (
    FILAMENT_BACKEND_ENTRY,
    FILAMENT_INFERENCE_BACKEND_ENTRY,
    FILAMENT_LOSS_SCAN_BACKEND_ENTRY,
    FILAMENT_SNAPSHOT_BACKEND_ENTRY,
)
from model_plugins.filament.adapter import default_adapter

from gui_common.plot_settings import (
    add_log_infinite_line,
    apply_plot_trace_style,
    prune_all_nan_scatters,
    trace_line_width,
    trace_marker_size,
)
from gui_common.ui import rich_label as _rich_label
from model_api.schema import (
    ChoiceParamSpec,
    ParamSpec,
    ParameterGroup,
    ParameterSchema,
)


# Model-plugin parameter key -> compact LaTeX math expression (no ``$``).
PARAMETER_SYMBOLS: dict[str, str] = {
    "N": r"N",
    "Sp4": r"\mathrm{Sp}^4",
    "k0": r"k_0",
    "Beta": r"\beta",
    "tau_b": r"\tau_b",
    "tau_s": r"\tau_s",
    "gamma": r"\gamma",
    "A": r"A",
    "w0": r"\omega_0",
    "psi": r"\psi",
    "T_min": r"T_{\mathrm{min}}",
    "T_max": r"T_{\mathrm{max}}",
    "N_T": r"N_T",
    "dT": r"\Delta T",
    "T_sim_max": r"T_{\mathrm{sim,max}}",
    "X0": r"X_0",
    "X_0": r"X_0",
}


class FilamentForwardPlugin:
    """Forward-GUI plugin for the viscoelastic filament model."""

    model_id = "filament"
    display_title = "RheoFlag"
    display_subtitle = "Live viscoelastic filament simulator"
    default_view = "Full filament"
    trace_export_name = "filament_trace.json"
    plot_export_name = "filament_plot.png"
    schema = FORWARD_SCHEMA
    backend_entry = FILAMENT_BACKEND_ENTRY
    view_selector_tooltip = (
        "Choose what is drawn in the plot area. **Full filament** is the "
        "default; **Filament Tip** combines the 2D tip trajectory with "
        "$x(t)$ and $y(t)$; **Spatial Fourier** shows modulus and phase; "
        "**PCA** is available only for a loaded non-static trace. Loaded "
        "transformation scripts also appear here."
    )

    def parameter_symbols(self):
        return dict(PARAMETER_SYMBOLS)

    def widget_factories(self):
        return {"dial": FlowDirectionDial}

    def initial_solver_methods(self):
        return {
            "static": DEFAULT_STATIC_SOLVER,
            "dynamic": DEFAULT_DYNAMIC_SOLVER,
        }

    def default_script_path(self) -> str:
        return str(
            Path(__file__).resolve().parents[2]
            / "forward"
            / "forward_gui"
            / "examples"
            / "tip_compression.py"
        )

    def forward_presets(self):
        params = FORWARD_SCHEMA.default_values()
        methods = self.initial_solver_methods()
        return {
            "default_static": {
                "label": "Default (static)",
                "params": dict(params),
                "dynamic": False,
                "solver_methods": dict(methods),
            },
            "default_dynamic": {
                "label": "Default (dynamic)",
                "params": dict(params),
                "dynamic": True,
                "solver_methods": dict(methods),
            },
        }

    # ------------------------------------------------------------- controls
    def configure_panel(self, host, panel):
        host.mode_control = SimulationModeControl()
        panel.insert_group_widget("Simulation", host.mode_control, index=0)

        host.initial_control = InitialPositionControl()
        host.initial_combo = host.initial_control.combo
        panel.insert_group_widget(
            "Internal", host.initial_control, after_key="N"
        )

    def create_view_controls(self, host, control_bar):
        host.pca_controls = QWidget()
        pca_layout = QHBoxLayout(host.pca_controls)
        pca_layout.setContentsMargins(0, 0, 0, 0)
        pca_layout.setSpacing(6)
        pca_layout.addWidget(_rich_label("**PCA modes:**", font_px=13))
        host.pca_modes = QSpinBox()
        host.pca_modes.setRange(0, 0)
        host.pca_modes.setValue(0)
        host.pca_modes.setEnabled(False)
        host.pca_modes.setToolTip(md_latex(
            "Mode 0 shows the mean shape. Mode 1 shows pure **PC1**, mode "
            "2 pure **PC2**, and so on (mean excluded).",
            font_px=13,
        ))
        pca_layout.addWidget(host.pca_modes)
        host.pca_controls.setVisible(False)
        control_bar.addWidget(host.pca_controls)

    def initialize_plots(self, host, ax_main, ax_secondary):
        host.tip = None
        host.pca = None
        host._pca_error = None
        host.fourier = None
        host._displayed_initial_x0 = None
        host._plot_text.set_axis_label(ax_main, "bottom", r"$x$")
        host._plot_text.set_axis_label(ax_main, "left", r"$y$")
        host._plot_text.set_title(ax_main, "**Filament shape**")

        host.initial_curve = ax_main.plot(
            pen=pg.mkPen(
                INITIAL_TRACE, width=1.5, style=Qt.PenStyle.DashLine
            )
        )
        host.tip_trail = ax_main.plot(
            pen=pg.mkPen(PURPLE, width=2.5)
        )
        host.filament_curve = ax_main.plot(
            pen=pg.mkPen(ORANGE, width=4.5),
            symbol="o",
            symbolSize=6,
            symbolBrush=ORANGE,
            symbolPen=ORANGE,
        )
        host.tip_marker = pg.ScatterPlotItem(
            size=15,
            brush=pg.mkBrush(ORANGE),
            pen=pg.mkPen(ORANGE, width=1.5),
        )
        ax_main.addItem(host.tip_marker)

        host.fourier_curve = ax_main.plot(
            pen=pg.mkPen(ORANGE, width=2.5),
            symbol="o",
            symbolSize=5,
            symbolBrush=ORANGE,
            symbolPen=ORANGE,
        )
        host.initial_curve._trace_role = "reference"
        host.filament_curve._trace_role = "primary"
        host.tip_trail._trace_role = "standard"
        host.fourier_curve._trace_role = "standard"

        host.tip_x_curve = ax_secondary.plot(
            pen=pg.mkPen(PURPLE, width=3),
            symbol="o",
            symbolSize=4,
            symbolBrush=PURPLE,
            symbolPen=PURPLE,
        )
        host.tip_y_curve = ax_secondary.plot(
            pen=pg.mkPen(ORANGE, width=3),
            symbol="o",
            symbolSize=4,
            symbolBrush=ORANGE,
            symbolPen=ORANGE,
        )
        host.fourier_phase_curve = ax_secondary.plot(
            pen=pg.mkPen(PURPLE, width=2.5),
            symbol="o",
            symbolSize=5,
            symbolBrush=PURPLE,
            symbolPen=PURPLE,
        )
        host.tip_x_curve._trace_role = "standard"
        host.tip_y_curve._trace_role = "standard"
        host.fourier_phase_curve._trace_role = "standard"
        host.cursor_line = add_log_infinite_line(
            ax_secondary,
            pos=0.0,
            angle=90,
            movable=False,
            pen=pg.mkPen(MUTED, style=Qt.PenStyle.DashLine),
        )
        host.cursor_line.setVisible(False)
        return (
            host.initial_curve,
            host.filament_curve,
            host.tip_trail,
            host.tip_x_curve,
            host.tip_y_curve,
            host.fourier_curve,
            host.fourier_phase_curve,
        )

    def connect_panel_controls(self, host, panel):
        host.mode_control.changed.connect(host._on_simulation_mode_changed)
        host.initial_control.changed.connect(
            lambda *_args: self._on_initial_control_changed(host)
        )
        host.initial_control.current_frame_requested.connect(
            lambda *_args: self.use_current_frame_as_initial(host)
        )
        host.pca_modes.valueChanged.connect(host._on_view_controls_changed)

    def _on_initial_control_changed(self, host):
        host._clear_verbose_idle()
        error, notice = self.initial_feedback(host)
        if error:
            error_text = str(error).replace("`", "'")
            host._show_status(
                f"Initial-position script error: {error_text[:300]}", 8000
            )
        elif notice:
            host._show_status(str(notice), 6000)
        else:
            host._show_status("Initial position updated.", 4000)

    def initial_feedback(self, host):
        return host.initial_control.error, host.initial_control.notice

    def after_ui_ready(self, host):
        host._last_N = int(round(float(host.panel.value("N"))))
        host.initial_control.set_N(host._last_N, emit=False)
        self.apply_solver_choices(host)
        self.refresh_initial_curve(host)
        self.update_static_controls(host)
        self.sync_pca_controls(host)

    # -------------------------------------------------------- solver / mode
    def _solver_mode_key(self, host):
        return "dynamic" if host.mode_control.is_dynamic() else "static"

    def apply_solver_choices(self, host, emit=False):
        mode_key = self._solver_mode_key(host)
        if mode_key == "dynamic":
            choices = DYNAMIC_SOLVER_METHODS
            default = DEFAULT_DYNAMIC_SOLVER
            method_name = r"$\mathrm{solve\_ivp}$"
            mode_label = "dynamic ODE"
        else:
            choices = STATIC_SOLVER_METHODS
            default = DEFAULT_STATIC_SOLVER
            method_name = r"$\mathrm{optimize.root}$"
            mode_label = "static equilibrium"
        value = host._solver_methods.get(mode_key, default)
        if value not in choices:
            value = default
        host._solver_methods[mode_key] = value
        try:
            host.panel.set_choices(
                "solver_method", choices, value=value, emit=emit
            )
            options = ", ".join(f"`{choice}`" for choice in choices)
            host.panel.set_choice_tooltip(
                "solver_method",
                f"Numerical method passed to SciPy's {method_name} for "
                f"{mode_label}. Options: {options}.",
            )
        except KeyError:
            pass

    def update_static_controls(self, host):
        dynamic = host.mode_control.is_dynamic()
        time_keys = ("T_min", "T_max", "N_T", "dT")
        host.panel.set_keys_visible(time_keys, dynamic)
        host.panel.set_keys_enabled(time_keys, dynamic)
        host.panel.set_row_enabled("w0", dynamic)
        host.panel.set_keys_visible(
            STATIC_SOLVER_OPTION_KEYS, not dynamic
        )
        host.panel.set_keys_enabled(
            STATIC_SOLVER_OPTION_KEYS, not dynamic
        )
        host.panel.set_keys_visible(
            DYNAMIC_SOLVER_OPTION_KEYS, dynamic
        )
        host.panel.set_keys_enabled(
            DYNAMIC_SOLVER_OPTION_KEYS, dynamic
        )

    def on_mode_changed(self, host, dynamic):
        mode_key = "dynamic" if dynamic else "static"
        previous_key = "static" if dynamic else "dynamic"
        previous = host.panel.value("solver_method")
        previous_choices = (
            STATIC_SOLVER_METHODS
            if previous_key == "static"
            else DYNAMIC_SOLVER_METHODS
        )
        if previous in previous_choices:
            host._solver_methods[previous_key] = previous
        self.apply_solver_choices(host)

    def on_parameters_changed(self, host):
        mode_key = self._solver_mode_key(host)
        method = host.panel.value("solver_method")
        choices = (
            DYNAMIC_SOLVER_METHODS
            if mode_key == "dynamic"
            else STATIC_SOLVER_METHODS
        )
        if method in choices:
            host._solver_methods[mode_key] = method
        self.update_static_controls(host)
        try:
            current_N = int(round(float(host.panel.value("N"))))
        except (TypeError, ValueError):
            current_N = host._last_N
        if current_N != host._last_N:
            host._last_N = current_N
            host.initial_control.set_N(current_N, emit=False)

    def reset_before_panel(self, host):
        host.mode_control.set_dynamic(False, emit=False)
        host._solver_methods = self.initial_solver_methods()
        self.apply_solver_choices(host)

    def reset_after_panel(self, host):
        self.apply_solver_choices(host)
        host._last_N = int(round(float(host.panel.value("N"))))
        host.initial_control.set_N(host._last_N, emit=False)
        host.initial_control.reset(emit=False)
        self.update_static_controls(host)

    def preset_state(self, host):
        x0 = host.initial_control.vector()
        mode_key = self._solver_mode_key(host)
        current_method = host.panel.value("solver_method")
        solver_methods = dict(host._solver_methods)
        if current_method:
            solver_methods[mode_key] = current_method
        state = {
            "dynamic": bool(host.mode_control.is_dynamic()),
            "solver_methods": solver_methods,
            "initial_position": (
                [float(v) for v in np.asarray(x0).ravel()]
                if x0 is not None else None
            ),
        }
        initial_ref = host.initial_control.selected_persistent_script_reference()
        if initial_ref:
            state["initial_script"] = initial_ref
        return state

    def restore_preset_state(self, host, payload, params):
        dynamic = bool(payload.get("dynamic", False))
        host.mode_control.set_dynamic(dynamic, emit=False)
        solver_methods = {
            "static": DEFAULT_STATIC_SOLVER,
            "dynamic": DEFAULT_DYNAMIC_SOLVER,
        }
        saved_methods = payload.get("solver_methods")
        if isinstance(saved_methods, dict):
            for key, choices in (
                ("static", STATIC_SOLVER_METHODS),
                ("dynamic", DYNAMIC_SOLVER_METHODS),
            ):
                value = saved_methods.get(key)
                if value in choices:
                    solver_methods[key] = value
        saved_current = params.pop("solver_method", None)
        mode_key = "dynamic" if dynamic else "static"
        choices = (
            DYNAMIC_SOLVER_METHODS
            if dynamic
            else STATIC_SOLVER_METHODS
        )
        if saved_current in choices:
            solver_methods[mode_key] = saved_current
        host._solver_methods = solver_methods
        host.panel.set_values(params, emit=False)
        self.apply_solver_choices(host)
        N = int(round(float(host.panel.value("N"))))
        host._last_N = N
        x0 = payload.get("initial_position")
        if x0 is None:
            x0 = payload.get("X_0")
        if x0 is not None:
            host.initial_control.load_preset_vector(x0, N=N)
        else:
            host.initial_control.load_preset_vector(
                None, N=N,
                initial_kind=str(payload.get("initial_kind", "Straight")),
            )
        initial_ref = payload.get("initial_script")
        if initial_ref:
            host.initial_control.load_saved_script(initial_ref)
        self.update_static_controls(host)

    # --------------------------------------------------------------- views
    def available_views(self, host):
        specs = [
            ("Full filament", "Full filament"),
            ("Filament Tip", "Filament Tip"),
        ]
        if host.trace is not None and not host.trace.static:
            specs.append(("PCA", "PCA"))
        specs.append(("Spatial Fourier", "Spatial Fourier"))
        return specs

    def active_targets(self, host, mode):
        mode = str(mode or "Full filament")
        if mode == "Full filament":
            return [PlotTargetSpec(f"{mode}::main", "Filament shape")]
        if mode == "Filament Tip":
            return [
                PlotTargetSpec(f"{mode}::main", "Tip trajectory"),
                PlotTargetSpec(
                    f"{mode}::secondary", "Tip coordinates",
                    role="secondary", secondary=True,
                ),
            ]
        if mode == "PCA":
            return [PlotTargetSpec(f"{mode}::main", "PCA shape")]
        if mode == "Spatial Fourier":
            return [
                PlotTargetSpec(f"{mode}::main", "Magnitude"),
                PlotTargetSpec(
                    f"{mode}::secondary", "Phase",
                    role="secondary", secondary=True,
                ),
            ]
        return []

    def prepare_trace(self, host, trace):
        host.tip = tip_data(trace)
        host.pca = None
        host._pca_error = None
        host.fourier = spatial_fourier(trace.nodes)
        host._displayed_initial_x0 = self.initial_x0_from_trace(host, trace)
        self.refresh_initial_curve(host)
        self.refresh_trace_curves(host)

    def ensure_view_data(self, host, mode):
        if mode == "PCA":
            self.ensure_pca(host)
        else:
            host.pca_modes.blockSignals(True)
            host.pca_modes.setRange(0, 0)
            host.pca_modes.setValue(0)
            host.pca_modes.blockSignals(False)
            self.sync_pca_controls(host)

    def _initial_x0_from_trace(self, host, trace):
        N = int(trace.nodes.shape[1] - 1)
        raw = dict(getattr(trace, "params", {}) or {}).get("X_0")
        if raw is not None:
            try:
                return validate_x0(raw, N)
            except Exception:
                pass
        try:
            return nodes_to_x0(trace.nodes[0], N)
        except Exception:
            return None

    initial_x0_from_trace = _initial_x0_from_trace

    def refresh_initial_curve(self, host):
        if host.trace is not None and host._displayed_initial_x0 is not None:
            N = int(host.trace.nodes.shape[1] - 1)
            try:
                nodes = x0_to_nodes(host._displayed_initial_x0, N)
            except Exception:
                host.initial_curve.setData([], [])
                return
            host.initial_curve.setData(nodes[:, 0], nodes[:, 1])
        else:
            host.initial_curve.setData([], [])

    def refresh_trace_curves(self, host):
        if host.trace is None or host.tip is None:
            host._clear_curve(host.tip_x_curve)
            host._clear_curve(host.tip_y_curve)
            return
        symbol = None if host._trace_dense else "o"
        host._set_curve_data(
            host.tip_x_curve, host.trace.time, host.tip["tip_xy"][:, 0],
            color=PURPLE, symbol=symbol,
        )
        host._set_curve_data(
            host.tip_y_curve, host.trace.time, host.tip["tip_xy"][:, 1],
            color=ORANGE, symbol=symbol,
        )

    def ensure_pca(self, host):
        if host.trace is None or host.trace.static:
            host.pca = None
            host._pca_error = None
            host.pca_modes.blockSignals(True)
            host.pca_modes.setRange(0, 0)
            host.pca_modes.setValue(0)
            host.pca_modes.blockSignals(False)
            self.sync_pca_controls(host)
            return None
        if host.pca is None:
            try:
                host.pca = fit_pca(host.trace.nodes)
                host._pca_error = None
            except Exception as exc:
                host.pca = None
                host._pca_error = f"{type(exc).__name__}: {exc}"
        if host.pca is not None:
            available = int(host.pca["n_modes_available"])
            host.pca_modes.blockSignals(True)
            host.pca_modes.setRange(0, max(0, available))
            if (
                host.pca_modes.value() < 0
                or host.pca_modes.value() > available
            ):
                host.pca_modes.setValue(0)
            host.pca_modes.blockSignals(False)
        else:
            host.pca_modes.blockSignals(True)
            host.pca_modes.setRange(0, 0)
            host.pca_modes.setValue(0)
            host.pca_modes.blockSignals(False)
        self.sync_pca_controls(host)
        return host.pca

    def sync_pca_controls(self, host):
        is_pca = (
            host._current_view_key() == "PCA"
            and host.trace is not None
            and not host.trace.static
        )
        host.pca_controls.setVisible(is_pca)
        host.pca_modes.setEnabled(is_pca and host.pca is not None)

    def sync_view_controls(self, host):
        self.sync_pca_controls(host)

    def _set_secondary_plot_visible(self, host, visible):
        host.ax_secondary.setVisible(bool(visible))
        layout = host.graphics.ci.layout
        try:
            if visible:
                layout.setRowMaximumHeight(1, 16777215)
                layout.setRowStretchFactor(0, 1)
                layout.setRowStretchFactor(1, 1)
            else:
                layout.setRowMaximumHeight(1, 0)
                layout.setRowStretchFactor(0, 1)
                layout.setRowStretchFactor(1, 0)
        except Exception:
            pass

    def _set_phase_ticks(self, host, active):
        axis = host.ax_secondary.getAxis("left")
        if not active:
            axis.setTicks(None)
            return
        pi = math.pi
        axis.setTicks([
            [
                (-pi, "-π"),
                (-pi / 2.0, "-π/2"),
                (0.0, "0"),
                (pi / 2.0, "π/2"),
                (pi, "π"),
            ]
        ])

    def _set_visible(self, host, mode):
        show_filament = mode in ("Full filament", "PCA")
        show_initial = mode == "Full filament"
        show_tip = mode == "Filament Tip"
        show_fourier = mode == "Spatial Fourier"
        show_secondary = show_tip or show_fourier

        self._set_secondary_plot_visible(host, show_secondary)
        self._set_phase_ticks(host, show_fourier)

        host.initial_curve.setVisible(show_initial)
        host.filament_curve.setVisible(show_filament)
        host.tip_trail.setVisible(show_tip)
        host.tip_marker.setVisible(mode in ("Filament Tip", "PCA"))
        host.tip_x_curve.setVisible(show_tip)
        host.tip_y_curve.setVisible(show_tip)
        host.fourier_curve.setVisible(show_fourier)
        host.fourier_phase_curve.setVisible(show_fourier)

        n_custom = 0
        is_script = mode in host._transform_entries
        if host.custom_result is not None:
            n_custom = min(
                len(host.custom_result.get("series", [])),
                len(host.custom_curves),
            )
        for idx, curve in enumerate(host.custom_curves):
            curve.setVisible(is_script and idx < n_custom)

        host.cursor_line.setVisible(False)

    def _apply_labels(self, host, mode):
        geometry = mode in ("Full filament", "Filament Tip", "PCA")
        is_script = mode in host._transform_entries
        host.ax_main.setAspectLocked(geometry, ratio=1)
        host.ax_secondary.setAspectLocked(False)

        host._set_plot_title(host.ax_secondary, "")
        host._set_axis_label(host.ax_secondary, "bottom", "")
        host._set_axis_label(host.ax_secondary, "left", "")

        if mode == "Full filament":
            host._set_axis_label(host.ax_main, "bottom", r"$x$")
            host._set_axis_label(host.ax_main, "left", r"$y$")
        elif mode == "Filament Tip":
            host._set_axis_label(host.ax_main, "bottom", r"$x$")
            host._set_axis_label(host.ax_main, "left", r"$y$")
            host._set_axis_label(host.ax_secondary, "bottom", r"$t$")
            host._set_axis_label(host.ax_secondary, "left", "tip $x$, $y$")
            host._set_plot_title(host.ax_secondary, "**Tip coordinates**", 14)
        elif mode == "PCA":
            host._set_axis_label(host.ax_main, "bottom", r"$x$")
            host._set_axis_label(host.ax_main, "left", r"$y$")
        elif mode == "Spatial Fourier":
            host._set_axis_label(host.ax_main, "bottom", "mode $k$")
            host._set_axis_label(host.ax_main, "left", r"$|\hat{z}_k|$")
            host._set_axis_label(host.ax_secondary, "bottom", "mode $k$")
            host._set_axis_label(
                host.ax_secondary, "left", r"$\arg(\hat{z}_k)$"
            )
            host._set_plot_title(
                host.ax_secondary, r"**Phase** $\arg(\hat{z}_k)$", 14
            )
        elif is_script:
            host._set_axis_label(host.ax_main, "bottom", "")
            host._set_axis_label(host.ax_main, "left", "")
        else:
            host._set_axis_label(host.ax_main, "bottom", "")
            host._set_axis_label(host.ax_main, "left", "")

    def _apply_legends(self, host, mode):
        host.main_legend.clear()
        host.secondary_legend.clear()
        main_entries = []
        secondary_entries = []
        is_script = mode in host._transform_entries
        if mode == "Full filament":
            main_entries = [
                (host.initial_curve, host._legend_label("Initial shape")),
                (host.filament_curve, host._legend_label("Filament")),
            ]
        elif mode == "Filament Tip":
            main_entries = [
                (host.tip_trail, host._legend_label("Tip path")),
                (host.tip_marker, host._legend_label("Current tip")),
            ]
            secondary_entries = [
                (host.tip_x_curve, host._legend_label(r"tip $x(t)$")),
                (host.tip_y_curve, host._legend_label(r"tip $y(t)$")),
            ]
        elif mode == "PCA":
            label = "Equilibrium shape"
            if (
                host.trace is not None
                and not host.trace.static
                and host.pca is not None
            ):
                mode_number = int(host.pca_modes.value())
                if mode_number <= 0:
                    label = "Mean shape"
                else:
                    label = f"Pure PC{mode_number}"
            main_entries = [
                (host.filament_curve, host._legend_label(label)),
            ]
        elif mode == "Spatial Fourier":
            main_entries = [
                (host.fourier_curve, host._legend_label(r"$|\hat{z}_k|$")),
            ]
            secondary_entries = [
                (
                    host.fourier_phase_curve,
                    host._legend_label(r"$\arg(\hat{z}_k)$"),
                ),
            ]
        elif is_script and host.custom_result is not None:
            for idx, series in enumerate(
                host.custom_result.get("series", [])[: len(host.custom_curves)]
            ):
                main_entries.append((
                    host.custom_curves[idx],
                    host._legend_label(str(series.get("label", ""))),
                ))
        for item, name in main_entries:
            try:
                host.main_legend.addItem(
                    host._legend_sample_class(item), name
                )
            except Exception:
                pass
        for item, name in secondary_entries:
            try:
                host.secondary_legend.addItem(
                    host._legend_sample_class(item), name
                )
            except Exception:
                pass
        host.main_legend.setVisible(bool(main_entries))
        host.secondary_legend.setVisible(bool(secondary_entries))
        host._refresh_legend_samples()

    def apply_view_layout(self, host, mode, force=False):
        self._set_visible(host, mode)
        self._apply_labels(host, mode)
        self._apply_legends(host, mode)
        self.sync_pca_controls(host)

    def render_view(self, host, mode, trace, frame, time_value):
        if mode == "Full filament":
            nodes = trace.nodes[frame]
            host._set_curve_data(
                host.filament_curve, nodes[:, 0], nodes[:, 1],
                color=ORANGE, symbol="o",
            )
            host.tip_marker.setData([], [])
            host._set_plot_title(
                host.ax_main,
                "**Equilibrium shape**" if trace.static else "**Filament shape**",
            )
        elif mode == "Filament Tip":
            path = host.tip["tip_xy"]
            if trace.static:
                host.tip_trail.setData([], [])
            else:
                host._set_curve_data(
                    host.tip_trail, path[:, 0], path[:, 1],
                    color=PURPLE,
                    symbol="o" if not host._trace_dense else None,
                )
            host.tip_marker.setData(
                [path[frame, 0]],
                [path[frame, 1]],
            )
            suffix = " (static run)" if trace.static else ""
            host._set_plot_title(
                host.ax_main,
                "**Filament Tip**" + suffix,
            )
        elif mode == "PCA":
            if host.pca is not None and not trace.static:
                available = int(host.pca["n_modes_available"])
                mode_number = int(host.pca_modes.value())
                mode_number = min(max(0, mode_number), available)
                try:
                    nodes = pca_mode_shape(host.pca, frame, mode_number)
                    host._set_curve_data(
                        host.filament_curve, nodes[:, 0], nodes[:, 1],
                        color=ORANGE, symbol="o",
                    )
                    host.tip_marker.setData(
                        [nodes[-1, 0]], [nodes[-1, 1]]
                    )
                    if mode_number == 0:
                        title = "**PCA mode 0: mean shape**"
                    else:
                        variance = 100.0 * float(
                            host.pca["ratios"][mode_number - 1]
                        )
                        title = (
                            f"**PCA mode {mode_number}: pure "
                            f"PC{mode_number}** (mean excluded, "
                            f"{variance:.1f}% variance)"
                        )
                except Exception as exc:
                    nodes = trace.nodes[frame]
                    host._set_curve_data(
                        host.filament_curve, nodes[:, 0], nodes[:, 1],
                        color=ORANGE, symbol="o",
                    )
                    host.tip_marker.setData(
                        [nodes[-1, 0]], [nodes[-1, 1]]
                    )
                    error_text = str(exc).replace("`", "'")
                    title = f"**PCA error:** {error_text}"
                host._set_plot_title(host.ax_main, title, 15)
            else:
                nodes = trace.nodes[frame]
                host._set_curve_data(
                    host.filament_curve, nodes[:, 0], nodes[:, 1],
                    color=ORANGE, symbol="o",
                )
                host.tip_marker.setData(
                    [nodes[-1, 0]], [nodes[-1, 1]]
                )
                if host._pca_error and not trace.static:
                    error_text = str(host._pca_error).replace("`", "'")
                    title = f"**PCA unavailable:** {error_text}"
                elif trace.static:
                    title = "**PCA unavailable** — static trace"
                else:
                    title = "**PCA unavailable**"
                host._set_plot_title(host.ax_main, title, 15)
        elif mode == "Spatial Fourier":
            if host.fourier is not None:
                n_frames = host.fourier["amplitudes"].shape[0]
                f_idx = min(max(frame, 0), n_frames - 1)
                modes = host.fourier["modes"]
                host._set_curve_data(
                    host.fourier_curve,
                    modes,
                    host.fourier["amplitudes"][f_idx],
                    color=ORANGE,
                    symbol="o",
                )
                host._set_curve_data(
                    host.fourier_phase_curve,
                    modes,
                    host.fourier["phases"][f_idx],
                    color=PURPLE,
                    symbol="o",
                )
            else:
                host.fourier_curve.setData([], [])
                host.fourier_phase_curve.setData([], [])
            if trace.static:
                title = (
                    "**Spatial Fourier** — $|\\hat{z}_k|$ "
                    "of $z(s) = x(s) + i y(s)$ (static snapshot)"
                )
            else:
                title = (
                    "**Spatial Fourier** — $|\\hat{z}_k|$ "
                    "of $z(s) = x(s) + i y(s)$"
                    f" at $t$ = {time_value:.3g}"
                )
            host._set_plot_title(host.ax_main, title, 15)

    def legend_series(self, host, mode):
        """Full-animation series used to pick a stable legend corner."""
        trace = host.trace
        if trace is None:
            return (), ()
        try:
            nodes = np.asarray(trace.nodes, dtype=float)
        except Exception:
            nodes = np.asarray([], dtype=float)
        if mode == "Full filament":
            if nodes.ndim == 3 and nodes.shape[-1] >= 2:
                return (
                    (
                        (
                            nodes[..., 0].ravel(),
                            nodes[..., 1].ravel(),
                        ),
                    ),
                    (),
                )
            if nodes.ndim == 2 and nodes.shape[-1] >= 2:
                return ((nodes[:, 0], nodes[:, 1]),), ()
            return (), ()
        if mode == "Spatial Fourier" and host.fourier is not None:
            try:
                modes = np.asarray(host.fourier["modes"], dtype=float).ravel()
                amplitudes = np.asarray(
                    host.fourier["amplitudes"], dtype=float
                )
                phases = np.asarray(host.fourier["phases"], dtype=float)
            except Exception:
                return (), ()
            if modes.size == 0 or amplitudes.size == 0 or phases.size == 0:
                return (), ()
            amp_frames = (
                max(1, int(amplitudes.shape[0]))
                if amplitudes.ndim >= 2 else 1
            )
            phase_frames = (
                max(1, int(phases.shape[0]))
                if phases.ndim >= 2 else 1
            )
            main = (
                (
                    np.tile(modes, amp_frames),
                    amplitudes.ravel(),
                ),
            )
            secondary = (
                (
                    np.tile(modes, phase_frames),
                    phases.ravel(),
                ),
            )
            return main, secondary
        if mode == "PCA" and host.pca is not None:
            if bool(getattr(trace, "static", False)):
                return (), ()
            pca = host.pca
            try:
                available = int(pca.get("n_modes_available", 0))
                mode_number = int(host.pca_modes.value())
                mode_number = min(max(0, mode_number), available)
                frame_count = int(np.asarray(pca["scores"]).shape[0])
            except Exception:
                return (), ()
            if mode_number <= 0 or frame_count <= 0:
                return (), ()
            if frame_count > 32:
                indices = np.unique(
                    np.linspace(0, frame_count - 1, 32, dtype=int)
                )
            else:
                indices = range(frame_count)
            xs = []
            ys = []
            for idx in indices:
                try:
                    shape = pca_mode_shape(pca, int(idx), mode_number)
                    arr = np.asarray(shape, dtype=float)
                except Exception:
                    continue
                if arr.ndim != 2 or arr.shape[1] < 2 or arr.shape[0] == 0:
                    continue
                xs.append(arr[:, 0].ravel())
                ys.append(arr[:, 1].ravel())
            if not xs:
                return (), ()
            return (
                (
                    (
                        np.concatenate(xs),
                        np.concatenate(ys),
                    ),
                ),
                (),
            )
        return (), ()

    def view_bounds(self, host, mode, log_x=False, log_y=False):
        trace = host.trace
        if trace is None:
            return None, None
        nodes = np.asarray(trace.nodes, dtype=float)
        b = lambda series: host._bounds_from_series(
            series, log_x=log_x, log_y=log_y
        )
        if mode == "Full filament":
            points = nodes.reshape(-1, 2)
            series = [(points[:, 0], points[:, 1])]
            if host._displayed_initial_x0 is not None:
                try:
                    n_nodes = int(nodes.shape[1] - 1)
                    init_nodes = x0_to_nodes(
                        host._displayed_initial_x0, n_nodes
                    )
                    series.append((init_nodes[:, 0], init_nodes[:, 1]))
                except Exception:
                    pass
            return b(series), None

        if mode == "Filament Tip":
            if host.tip is None:
                return None, None
            tip_xy = np.asarray(host.tip["tip_xy"], dtype=float)
            if tip_xy.ndim != 2 or tip_xy.shape[0] == 0:
                return None, None
            main = b([(tip_xy[:, 0], tip_xy[:, 1])])
            time_arr = np.asarray(trace.time, dtype=float).ravel()
            secondary = b([
                (time_arr, tip_xy[:, 0]),
                (time_arr, tip_xy[:, 1]),
            ])
            return main, secondary

        if mode == "PCA":
            main = None
            if host.pca is not None and not trace.static:
                available = int(host.pca.get("n_modes_available", 0))
                mode_number = int(host.pca_modes.value())
                mode_number = min(max(0, mode_number), available)
                if mode_number == 0:
                    shape = np.asarray(host.pca["mean"], dtype=float)
                    if shape.ndim == 2 and shape.shape[0] > 0:
                        main = b([(shape[:, 0], shape[:, 1])])
                else:
                    j = mode_number - 1
                    modes = np.asarray(host.pca["modes"], dtype=float)
                    scores = np.asarray(host.pca["scores"], dtype=float)
                    if (
                        modes.ndim == 3
                        and 0 <= j < modes.shape[0]
                        and scores.ndim == 2
                        and j < scores.shape[1]
                    ):
                        score_col = scores[:, j]
                        finite = score_col[np.isfinite(score_col)]
                        if finite.size:
                            s_lo = float(finite.min())
                            s_hi = float(finite.max())
                            shape = modes[j]
                            endpoints = np.stack(
                                [s_lo * shape, s_hi * shape], axis=0
                            )
                            points = endpoints.reshape(-1, 2)
                            main = b([(points[:, 0], points[:, 1])])
            if main is None:
                points = nodes.reshape(-1, 2)
                main = b([(points[:, 0], points[:, 1])])
            return main, None

        if mode == "Spatial Fourier":
            if host.fourier is None:
                return None, None
            modes = np.asarray(host.fourier["modes"], dtype=float).ravel()
            amplitudes = np.asarray(
                host.fourier["amplitudes"], dtype=float
            )
            phases = np.asarray(host.fourier["phases"], dtype=float)
            if modes.size == 0:
                return None, None
            frames = max(1, int(amplitudes.shape[0])) if amplitudes.ndim >= 2 else 1
            mode_grid = np.tile(modes, frames)
            amp_flat = amplitudes.ravel()
            main = b([(mode_grid, amp_flat)])
            phase_frames = max(1, int(phases.shape[0])) if phases.ndim >= 2 else 1
            phase_grid = np.tile(modes, phase_frames)
            secondary = b([(phase_grid, phases.ravel())])
            return main, secondary
        return None, None

    def target_geometry(self, host, key, state):
        mode, _role = host._split_target_key(key)
        return mode in ("Full filament", "Filament Tip", "PCA")

    def target_fixed_y(self, host, key, state):
        mode, role = host._split_target_key(key)
        if mode == "Spatial Fourier" and role == "secondary" and not state.y_log:
            return (-math.pi, math.pi)
        return None

    def target_fallback_unit(self, host, key):
        mode, role = host._split_target_key(key)
        return role == "main" or mode == "Spatial Fourier"

    def cursor_enabled(self, host, mode):
        return mode == "Filament Tip"

    # -------------------------------------------------------- interactions
    def update_custom_controls(self, host):
        try:
            dial = host.panel.slider("psi")
        except Exception:
            dial = None
        if not isinstance(dial, FlowDirectionDial):
            return
        if host.trace is None:
            dial.set_live_flow(None, False)
            return

        trace = host.trace
        trace_params = dict(getattr(trace, "params", {}) or {})

        def _param(key, default=0.0):
            raw = trace_params.get(key)
            try:
                val = float(raw)
            except (TypeError, ValueError):
                return float(default)
            return val if math.isfinite(val) else float(default)

        frame = min(max(host.frame, 0), max(0, trace.nodes.shape[0] - 1))
        time_value = float(trace.time[frame]) if trace.time.size else 0.0
        amplitude = _param("A", 0.0)
        psi = _param("psi", 0.0)
        w0 = _param("w0", 0.0)

        if trace.static or w0 <= 0.0:
            flow_component = amplitude
        else:
            flow_component = amplitude * math.sin(w0 * time_value)

        live_angle = None
        live_scale = 0.0
        if math.isfinite(flow_component) and abs(flow_component) > 1e-15:
            live_angle = psi if flow_component > 0.0 else psi + math.pi
            live_angle = (
                (live_angle + math.pi) % (2.0 * math.pi)
            ) - math.pi
            if math.isfinite(amplitude) and abs(amplitude) > 0.0:
                live_scale = min(
                    1.0, abs(flow_component) / abs(amplitude)
                )

        t_min = _param("T_min", 0.0)
        dimmed = bool(host.playing) or (time_value > t_min + 1e-12)
        dial.set_live_flow(live_angle, dimmed, scale=live_scale)

    def validate_request(self, host, request):
        return default_adapter().validate_forward_params(dict(request.params))

    def build_request(self, host):
        params = host.panel.values()
        dynamic = bool(host.mode_control.is_dynamic())
        params["dynamic"] = dynamic
        mode_key = "dynamic" if dynamic else "static"
        method = params.get("solver_method") or host._solver_methods.get(mode_key)
        params["solver_method"] = method
        N = int(round(float(params.get("N", 10))))
        if dynamic:
            try:
                n_t = int(round(float(params.get("N_T", 0))))
            except (TypeError, ValueError):
                n_t = 0
            if n_t > MAX_SIMULATION_SAMPLES:
                host._show_status(
                    f"**Simulation not started:** N_T = {n_t:,} exceeds the "
                    f"safe limit of {MAX_SIMULATION_SAMPLES:,} samples for the "
                    "dynamic solver. Reduce N_T or run a static simulation.",
                    0,
                )
                return None
        request = SimulationRequest(
            params=params,
            initial_kind=host.initial_control.mode,
            initial_state=host.initial_control.vector(),
            run_mode=mode_key,
        )
        problem = self.validate_request(host, request)
        if problem:
            host._show_status(problem, 0)
            return None
        x0 = request.initial_state
        if (
            x0 is None
            or not host.initial_control.is_valid()
            or x0.shape != (N + 2,)
            or not np.isfinite(x0).all()
        ):
            error_text = str(
                host.initial_control.error
                or "The initial position vector is unavailable or does not match N."
            ).replace("`", "'")
            host._show_status(
                f"**Simulation not started:** initial-position error: "
                f"{error_text[:300]}",
                8000,
            )
            return None
        return request

    def update_trace_actions(self, host):
        try:
            host.initial_control.set_current_frame_enabled(host.trace is not None)
        except Exception:
            pass

    def encode_trace(self, trace, path):
        save_trace(trace, path)

    def decode_trace(self, path):
        return load_trace(path)

    # -- current frame as initial position ---------------------------------
    def can_use_frame_as_initial(self, host):
        return host.trace is not None

    def frame_as_initial_state(self, host, frame):
        trace = host.trace
        if trace is None:
            raise ValueError("No trace is loaded to take a frame from.")
        N_trace = int(trace.nodes.shape[1] - 1)
        frame = min(max(int(frame), 0), max(0, trace.nodes.shape[0] - 1))
        states = np.asarray(trace.states, dtype=float)
        if states.ndim != 2 or states.shape[0] != N_trace + 2:
            raise ValueError(
                f"trace states have shape {states.shape}, expected "
                f"({N_trace + 2}, n_t)"
            )
        if states.shape[1] <= 0:
            raise ValueError("trace has no state vectors")
        state_idx = min(frame, states.shape[1] - 1)
        return validate_x0(states[:, state_idx], N_trace)

    def set_initial_state(self, host, state, *, notice=""):
        N_trace = int(np.asarray(state).shape[0] - 2)
        return bool(host.initial_control.load_preset_vector(
            state, N=N_trace, notice=notice
        ))

    def use_current_frame_as_initial(self, host):
        if not self.can_use_frame_as_initial(host):
            host._show_status(
                "No trace is loaded to take a frame from.", 5000
            )
            return
        trace = host.trace
        N_trace = int(trace.nodes.shape[1] - 1)
        frame = min(
            max(int(host.frame), 0),
            max(0, trace.nodes.shape[0] - 1),
        )
        try:
            x0 = self.frame_as_initial_state(host, frame)
        except Exception as exc:
            error_text = str(exc).replace("`", "'")
            host._show_status(
                f"Could not use frame {frame} as initial position: "
                f"{error_text[:300]}",
                8000,
            )
            return
        try:
            old_N = int(round(float(host.panel.value("N"))))
        except (TypeError, ValueError):
            old_N = host._last_N
        if old_N != N_trace:
            host.panel.set_values({"N": N_trace}, emit=False)
            host._last_N = N_trace
            host.initial_control.set_N(N_trace, emit=False)
            notice = (
                f"Panel N changed from {old_N} to {N_trace} to match the "
                f"trace. Pending initial position now uses frame {frame}; "
                "the plotted initial shape updates after the next simulation "
                "or trace import."
            )
        else:
            notice = (
                f"Pending initial position now uses frame {frame}; the "
                "plotted initial shape updates after the next simulation or "
                "trace import."
            )
        if not self.set_initial_state(host, x0, notice=notice):
            error_text = str(
                host.initial_control.error
                or "invalid initial-position vector"
            ).replace("`", "'")
            host._show_status(
                f"Could not use frame {frame} as initial position: "
                f"{error_text[:300]}",
                8000,
            )
            return
        host._clear_verbose_idle()
        host._show_status(notice, 7000)


class FilamentInversePlugin:
    """Inverse-GUI plugin for the viscoelastic filament model."""

    model_id = "filament"
    display_title = "RheoFlag - live viscoelastic filament parameter inference"
    backend_entry = FILAMENT_INFERENCE_BACKEND_ENTRY
    loss_scan_backend_entry = FILAMENT_LOSS_SCAN_BACKEND_ENTRY
    snapshot_backend_entry = FILAMENT_SNAPSHOT_BACKEND_ENTRY
    inverse_view_backend_entry = FILAMENT_SNAPSHOT_BACKEND_ENTRY
    true_panel_schema = INVERSE_TRUE_SCHEMA

    def parameter_symbols(self):
        return dict(PARAMETER_SYMBOLS)

    # ------------------------------------------------------------------ specs
    def external_batch_specs(self):
        """External parameters edited by the batch external-parameters UI."""
        keys = ("A", "w0", "psi")
        by_key = {spec.key: spec for spec in PARAM_SPECS}
        return [by_key[key] for key in keys if key in by_key]

    def simulation_batch_specs(self):
        """Simulation parameters edited by the batch simulation-parameters UI."""
        keys = ("T_min", "T_max", "N_T", "T_sim_max")
        by_key = {spec.key: spec for spec in PARAM_SPECS}
        return [by_key[key] for key in keys if key in by_key]

    def batch_actions(self, kind):
        if str(kind or "") != "sim":
            return ()
        return (
            BatchActionSpec(
                key="optimal",
                label="Optimal",
                tooltip=(
                    "Rebuild one simulation row per external condition using "
                    "an optimal frequency-adapted time grid (T_min=10/w0, "
                    "T_max=20/w0, N_T=101) and pair the batches 1-to-1."
                ),
            ),
        )

    def _external_w0_values(self, host):
        problem, ext = host._batch_state("ext")
        if problem:
            raise ValueError(problem)
        if ext.get("mode") == "rows":
            rows = ext.get("rows") or []
            return [float(row.get("w0", 0.0)) for row in rows]
        ranges = ext.get("ranges") or {}
        specs = host._batch_specs("ext")
        if not specs:
            return []
        value_lists = []
        w0_index = None
        for idx, spec in enumerate(specs):
            values = ranges.get(spec.key)
            if not isinstance(values, (list, tuple)) or not values:
                values = [getattr(spec, "default", 0.0)]
            value_lists.append(list(values))
            if spec.key == "w0":
                w0_index = idx
        w0_values = []
        for combo in itertools.product(*value_lists):
            w0_values.append(
                float(combo[w0_index]) if w0_index is not None else 0.0
            )
        return w0_values

    def run_batch_action(self, host, kind, action):
        if str(kind or "") != "sim" or str(action or "") != "optimal":
            raise ValueError(f"Unknown batch action {action!r} for {kind!r}.")
        w0_values = self._external_w0_values(host)
        if not w0_values:
            raise ValueError("the external batch is empty.")
        base_row = host._default_batch_row("sim")
        rows = [
            dict(row) for row in (
                self.optimal_simulation_rows(w0_values, base_row=base_row)
                or []
            )
            if isinstance(row, dict)
        ]
        if not rows:
            raise ValueError("no simulation rows were produced.")
        return {
            "rows": rows,
            "combine_mode": "one_to_one",
            "message": (
                f"Built {len(rows)} optimal simulation row(s) for external "
                "w0 = "
                f"{', '.join(host._format_scan_value(v) for v in w0_values)}"
                "; combination set to 1-to-1."
            ),
        }

    def validate_batch(self, host, kind, mode, ranges=None, rows=None,
                       label=""):
        label = str(label or (
            "External batch" if kind == "ext" else "Simulation batch"
        ))
        if kind == "ext":
            if mode == "rows":
                return self._validate_external_rows(rows or [], label)
            values = []
            for key in ("A", "w0"):
                if key in (ranges or {}):
                    for value in ranges[key]:
                        values.append((key, value))
            for key, value in values:
                val = float(value)
                if val < 0.0:
                    return f"{label}: {key} must be non-negative."
            return None

        if mode == "rows":
            for idx, row in enumerate(rows or [], start=1):
                problem = self._validate_simulation_row(
                    row, label=label, row_no=idx
                )
                if problem:
                    return problem
            return None
        rng = dict(ranges or {})
        if "N_T" in rng:
            for value in rng["N_T"]:
                try:
                    n_val = float(value)
                except (TypeError, ValueError):
                    return f"{label}.N_T must be numeric."
                if abs(n_val - round(n_val)) > 1e-9:
                    return f"{label}.N_T must be an integer."
                if int(round(n_val)) < 2:
                    return f"{label}.N_T must be at least 2."
        if "T_sim_max" in rng:
            for value in rng["T_sim_max"]:
                wall = float(value)
                if not np.isfinite(wall) or wall <= 0.0:
                    return (
                        f"{label}.T_sim_max must be a positive finite number."
                    )
        if "T_min" in rng and "T_max" in rng:
            # All Cartesian-product combinations are valid iff the smallest
            # T_max is greater than the largest T_min.
            if min(float(v) for v in rng["T_max"]) <= max(
                float(v) for v in rng["T_min"]
            ):
                return f"{label}: T_max must be greater than T_min."
        return None

    @staticmethod
    def _validate_external_rows(rows, label="External batch"):
        for r, row in enumerate(rows, start=1):
            if "w0" in row:
                try:
                    w0 = float(row["w0"])
                except (TypeError, ValueError):
                    raise ValueError(
                        f"{label}: row {r} w0 must be a number."
                    ) from None
                if not np.isfinite(w0):
                    raise ValueError(
                        f"{label}: row {r} w0 must be finite."
                    )
                if w0 < 0.0:
                    raise ValueError(
                        f"{label}: row {r} w0 must be non-negative."
                    )
            if "A" in row:
                try:
                    amp = float(row["A"])
                except (TypeError, ValueError):
                    raise ValueError(
                        f"{label}: row {r} A must be a number."
                    ) from None
                if not np.isfinite(amp):
                    raise ValueError(
                        f"{label}: row {r} A must be finite."
                    )
                if amp < 0.0:
                    raise ValueError(
                        f"{label}: row {r} A must be non-negative."
                    )
        return None

    @staticmethod
    def _validate_simulation_row(row, label="Simulation batch", row_no=None):
        prefix = (
            f"{label}: row {row_no}" if row_no is not None else label
        )
        if "T_min" in row and "T_max" in row:
            try:
                t_min = float(row["T_min"])
                t_max = float(row["T_max"])
            except (TypeError, ValueError):
                return f"{prefix}: T_min and T_max must be numbers."
            if not (np.isfinite(t_min) and np.isfinite(t_max)):
                return f"{prefix}: T_min and T_max must be finite."
            if t_max <= t_min:
                return f"{prefix}: T_max must be greater than T_min."
        if "N_T" in row:
            try:
                n_val = float(row["N_T"])
            except (TypeError, ValueError):
                return f"{prefix}: N_T must be a number."
            if not np.isfinite(n_val) or abs(n_val - round(n_val)) > 1e-9:
                return f"{prefix}: N_T must be an integer."
            if int(round(n_val)) < 2:
                return f"{prefix}: N_T must be at least 2."
        if "T_sim_max" in row:
            try:
                wall = float(row["T_sim_max"])
            except (TypeError, ValueError):
                return f"{prefix}: T_sim_max must be a number."
            if not np.isfinite(wall) or wall <= 0.0:
                return (
                    f"{prefix}: T_sim_max must be a positive finite number."
                )
        return None

    def optimal_simulation_rows(self, w0_values, base_row=None):
        """Build one optimal simulation-batch row per external ``w0``.

        Dynamic conditions use ``T0 = 1 / w0`` with a window of
        ``10*T0``..``20*T0`` sampled as ``N_T = 101`` points (step
        ``T0 / 10``).  Static ``w0 = 0`` conditions keep the default simulation
        row values.  ``T_sim_max`` is preserved from the base row.
        """
        base = {
            "T_min": 0.0,
            "T_max": 10.0,
            "N_T": 200,
            "T_sim_max": 20.0,
        }
        for key, value in dict(base_row or {}).items():
            if key in ("T_min", "T_max", "N_T", "T_sim_max"):
                try:
                    base[key] = float(value)
                except (TypeError, ValueError):
                    pass
        base["N_T"] = int(round(float(base["N_T"])))
        wall = float(base["T_sim_max"])
        rows = []
        for raw_w0 in w0_values or []:
            try:
                w0 = float(raw_w0)
            except (TypeError, ValueError):
                raise ValueError("External batch w0 must be a number.") from None
            if not math.isfinite(w0) or w0 < 0.0:
                raise ValueError(
                    "External batch w0 must be a non-negative finite number."
                )
            if w0 == 0.0:
                rows.append({
                    "T_min": float(base["T_min"]),
                    "T_max": float(base["T_max"]),
                    "N_T": int(base["N_T"]),
                    "T_sim_max": wall,
                })
                continue
            t0 = 1.0 / w0
            rows.append({
                "T_min": float(10.0 * t0),
                "T_max": float(20.0 * t0),
                "N_T": 101,
                "T_sim_max": wall,
            })
        return rows

    def loss_scan_parameters(self):
        """Internal numeric parameters available for the loss-function scan."""
        excluded = {"N", "X0", "X_0", "initial_kind"}
        keys = []
        for spec in getattr(self.true_panel_schema, "specs", ()) or ():
            key = str(getattr(spec, "key", "") or "")
            if not key or key in excluded:
                continue
            if getattr(spec, "choices", None):
                continue
            group = str(getattr(spec, "group", "") or "").strip().lower()
            if group not in ("internal", "internal parameters"):
                continue
            keys.append(key)
        return keys

    # ------------------------------------------------------- inverse views
    def inverse_view_specs(self, host=None):
        return [{
            "key": "filament",
            "label": "Filament",
            "context": (
                "One pass at a time with truth and inferred traces."
            ),
            "tooltip": (
                "Inspect one pass at a time: compare truth and inferred "
                "filament traces, play iterations, and step through time "
                "for dynamic passes."
            ),
        }]

    def inverse_view_available(self, host=None, key="filament"):
        if str(key or "") != "filament":
            return False
        if host is None or getattr(host, "_live_mode", False):
            return False
        result = getattr(host, "_last_view_result", None)
        if result is None:
            result = getattr(host, "result", None)
        from model_plugins.filament.inverse_view import entries_eligible

        return entries_eligible(
            result, live=bool(getattr(host, "_live_mode", False))
        )

    def create_inverse_view(self, host, key="filament"):
        if str(key or "") != "filament":
            return None
        from model_plugins.filament.inverse_view import (
            FilamentInverseViewController,
        )

        return FilamentInverseViewController(host, self, "filament")

    @staticmethod
    def _existing_inverse_view(host):
        views = getattr(host, "_plugin_views", None)
        if isinstance(views, dict):
            return views.get("filament")
        return None

    def render_inverse_view(self, host, key="filament", result=None):
        if str(key or "") != "filament":
            return
        view = self._existing_inverse_view(host)
        if view is not None:
            view.render(host, result)

    def invalidate_inverse_view(self, host=None, key="filament"):
        if str(key or "") != "filament":
            return
        view = self._existing_inverse_view(host)
        if view is not None:
            view.invalidate(host)

    def shutdown_inverse_view(self, host=None, key="filament"):
        if str(key or "") != "filament":
            return
        view = self._existing_inverse_view(host)
        if view is not None:
            view.shutdown()

    # ------------------------------------------------------------------ presets
    def ground_truth_presets(self):
        defaults = dict(self.true_panel_schema.default_values())
        batch_truth = dict(defaults)
        batch_truth["tau_b"] = 1.0
        return {
            "default": {
                "label": "Default true parameters",
                "true_params": defaults,
            },
            "batch": {
                "label": "tau_b = 1",
                "true_params": batch_truth,
            },
        }

    def experimental_presets(self):
        psi = 0.5 * math.pi
        return {
            "simple": {
                "label": "Simple static condition",
                "ext_batch_mode": "product",
                "ext_param_ranges": {
                    "A": [1e-3],
                    "w0": [0.0],
                    "psi": [psi],
                },
                "ext_param_rows": [],
                "sim_batch_mode": "product",
                "sim_param_ranges": {
                    "T_min": [0.0],
                    "T_max": [10.0],
                    "N_T": [200],
                    "T_sim_max": [20.0],
                },
                "sim_param_rows": [],
                "combine_mode": "one_to_one",
            },
            "batch": {
                "label": "Batch (two conditions)",
                "ext_batch_mode": "rows",
                "ext_param_ranges": {},
                "ext_param_rows": [
                    {"A": 1e-3, "w0": 0.0, "psi": psi},
                    {"A": 1e-3, "w0": 1.0, "psi": psi},
                ],
                "sim_batch_mode": "rows",
                "sim_param_ranges": {},
                "sim_param_rows": [
                    {
                        "T_min": 0.0,
                        "T_max": 10.0,
                        "N_T": 200,
                        "T_sim_max": 20.0,
                    },
                    {
                        "T_min": 10.0,
                        "T_max": 20.0,
                        "N_T": 101,
                        "T_sim_max": 20.0,
                    },
                ],
                "combine_mode": "one_to_one",
            },
        }

    def _inference_parameter_preset(self, passes):
        return {
            "passes": [dict(p) for p in passes],
            "optimizer": "basinhopping_optimizer",
            "optimizer_kwargs": None,
            "compute_hessian": True,
        }

    def inference_parameter_presets(self):
        pass_presets = self.pass_presets()
        presets = {
            "two_pass": ("Default (two-pass)", "two_pass"),
            "single_sp4": ("Single pass (Sp4)", "single_sp4"),
            "single_pass": (
                "Single pass (all parameters)", "single_pass"
            ),
        }
        out = {}
        for key, (label, pass_key) in presets.items():
            payload = self._inference_parameter_preset(
                pass_presets[pass_key]
            )
            payload["label"] = label
            out[key] = payload
        return out

    def inverse_presets(self):
        default_cfg = self.default_config().to_dict()
        default_cfg["label"] = "Default (batch, two-pass)"

        simple_cfg = self.default_config().to_dict()
        simple_cfg["label"] = "Simple static (one-pass, Sp4)"
        truth = self.ground_truth_presets()["default"]["true_params"]
        simple_cfg["true_params"] = dict(truth)
        simple_cfg["initial_kind"] = str(
            truth.get("initial_kind", "Straight")
        )
        experimental = self.experimental_presets()["simple"]
        for kind in ("ext", "sim"):
            simple_cfg[f"{kind}_batch_mode"] = experimental[
                f"{kind}_batch_mode"
            ]
            simple_cfg[f"{kind}_param_ranges"] = {
                key: list(values)
                for key, values in experimental[
                    f"{kind}_param_ranges"
                ].items()
            }
            simple_cfg[f"{kind}_param_rows"] = [
                dict(row) for row in experimental[f"{kind}_param_rows"]
            ]
        simple_cfg["combine_mode"] = experimental["combine_mode"]
        simple_cfg["passes"] = [
            dict(p) for p in self.pass_presets()["single_sp4"]
        ]
        return {
            "default": default_cfg,
            "simple_static": simple_cfg,
        }

    def default_config(self):
        from inference.inverse_gui.schema import InferenceConfig

        preset = self.experimental_presets()["batch"]
        truth = self.ground_truth_presets()["batch"]["true_params"]
        true_vals = self.true_panel_schema.default_values()
        true_vals.update(truth)
        return InferenceConfig(
            true_params=true_vals,
            initial_kind=str(true_vals.get("initial_kind", "Straight")),
            passes=[dict(p) for p in self.pass_presets()["two_pass"]],
            ext_batch_mode=preset["ext_batch_mode"],
            ext_param_ranges={
                key: list(values)
                for key, values in preset["ext_param_ranges"].items()
            },
            ext_param_rows=[
                dict(row) for row in preset["ext_param_rows"]
            ],
            sim_batch_mode=preset["sim_batch_mode"],
            sim_param_ranges={
                key: list(values)
                for key, values in preset["sim_param_ranges"].items()
            },
            sim_param_rows=[
                dict(row) for row in preset["sim_param_rows"]
            ],
            combine_mode=preset["combine_mode"],
            t_sim_max=20.0,
        )

    def batch_config_from_config(self, config):
        """Extract batch editor state from a config, with legacy fallback."""
        def _get(name, default=None):
            if isinstance(config, dict):
                return config.get(name, default)
            return getattr(config, name, default)

        from inference.inverse_gui.schema import (
            normalize_batch_mode,
            normalize_combine_mode,
        )

        true_vals = dict(_get("true_params", {}) or {})
        base_int = dict(_get("base_int_params", {}) or {})
        base_ext = dict(_get("base_ext_params", {}) or {})
        sim_time = dict(_get("sim_time_params", {}) or {})

        raw_ext_mode = _get("ext_batch_mode", None)
        if raw_ext_mode is None:
            legacy_grid = str(_get("ext_grid_mode", "") or "").lower()
            raw_ext_mode = "rows" if legacy_grid == "rows" else "product"
        ext_mode = normalize_batch_mode(raw_ext_mode, default="product")
        ext_ranges = dict(_get("ext_param_ranges", {}) or {})
        ext_rows = [
            dict(row) for row in (_get("ext_param_rows", []) or [])
            if isinstance(row, dict)
        ]

        raw_sim_mode = _get("sim_batch_mode", None)
        if raw_sim_mode is None:
            legacy_grid = str(_get("ext_grid_mode", "") or "").lower()
            raw_sim_mode = "rows" if legacy_grid == "rows_sim" else "product"
        sim_mode = normalize_batch_mode(raw_sim_mode, default="product")
        sim_ranges = dict(_get("sim_param_ranges", {}) or {})
        sim_rows = [
            dict(row) for row in (_get("sim_param_rows", []) or [])
            if isinstance(row, dict)
        ]
        combine = normalize_combine_mode(
            _get("combine_mode", None), default="one_to_one"
        )

        # Legacy configs only carried values in true/base/sim-time dicts.
        if not ext_ranges and not ext_rows:
            merged_ext = {**true_vals, **base_ext}
            ext_ranges = {
                "A": [float(merged_ext.get("A", 1e-3))],
                "w0": [float(merged_ext.get("w0", 0.0))],
                "psi": [float(merged_ext.get("psi", math.pi / 2.0))],
            }
        if not sim_ranges and not sim_rows:
            merged_sim = {**base_int, **true_vals, **sim_time}
            wall = merged_sim.get(
                "T_sim_max", _get("t_sim_max", 20.0)
            )
            sim_ranges = {
                "T_min": [float(merged_sim.get("T_min", 0.0))],
                "T_max": [float(merged_sim.get("T_max", 10.0))],
                "N_T": [int(round(float(merged_sim.get("N_T", 200))))],
                "T_sim_max": [float(wall)],
            }

        return {
            "ext_batch_mode": ext_mode,
            "ext_param_ranges": ext_ranges,
            "ext_param_rows": ext_rows,
            "sim_batch_mode": sim_mode,
            "sim_param_ranges": sim_ranges,
            "sim_param_rows": sim_rows,
            "combine_mode": combine,
        }

    def _legacy_true_schema(self):
        return self.true_panel_schema

    def widget_factories(self):
        return {"dial": FlowDirectionDial}

    def initial_conditions(self):
        for spec in self.true_panel_schema.specs:
            if getattr(spec, "key", "") == "initial_kind":
                return list(getattr(spec, "choices", ()) or ())
        return ["Straight", "Proximal bend"]

    def configure_true_panel(self, host, panel):
        pass

    def optimizer_options(self):
        return [
            "basinhopping_optimizer",
            "dual_annealing_optimizer",
            "dual_annealing_optimizer_three_pass",
            "lbfgsb_optimizer",
            "nelder_mead_optimizer",
            "powell_optimizer",
            "slsqp_optimizer",
        ]

    def optimizer_labels(self):
        return {
            "basinhopping_optimizer": "Basin-hopping",
            "dual_annealing_optimizer": "Dual annealing",
            "dual_annealing_optimizer_three_pass":
                "Dual annealing (three-pass)",
            "lbfgsb_optimizer": "L-BFGS-B",
            "nelder_mead_optimizer": "Nelder-Mead",
            "powell_optimizer": "Powell",
            "slsqp_optimizer": "SLSQP",
        }

    # ------------------------------------------------------ optimizer controls
    _OPTIMIZER_GLOBAL_FIELDS = {
        "basinhopping_optimizer": (
            # (UI key, backend key, label, default, lo, hi, integer, log)
            ("niter", "niter", "niter", 49.0, 1.0, 1_000_000.0, True, False),
            ("ftol", "tol", "ftol", 1e-10, 1e-16, 1.0, False, True),
        ),
        "dual_annealing_optimizer": (
            ("niter", "maxiter", "niter", 1000.0, 1.0, 1_000_000.0, True, False),
            ("ftol", "tol", "ftol", 1e-10, 1e-16, 1.0, False, True),
        ),
        "dual_annealing_optimizer_three_pass": (
            ("niter", "maxiter", "niter", 1000.0, 1.0, 1_000_000.0, True, False),
            ("ftol", "tol", "ftol", 1e-10, 1e-16, 1.0, False, True),
        ),
    }
    _LOCAL_MINIMIZER_METHODS = ("L-BFGS-B", "Nelder-Mead", "Powell", "SLSQP")
    _LOCAL_MINIMIZER_FIELDS = {
        "L-BFGS-B": (
            ("niter", "maxiter", "niter", 15000.0, 1.0, 1_000_000.0, True, False),
            ("ftol", "ftol", "ftol", 1e-10, 1e-16, 1.0, False, True),
            ("gtol", "gtol", "gtol", 1e-10, 1e-16, 1.0, False, True),
        ),
        "Nelder-Mead": (
            ("niter", "maxiter", "niter", 4000.0, 1.0, 1_000_000.0, True, False),
            ("xatol", "xatol", "xatol", 1e-6, 1e-16, 1.0, False, True),
            ("fatol", "fatol", "fatol", 1e-10, 1e-16, 1.0, False, True),
        ),
        "Powell": (
            ("niter", "maxiter", "niter", 2000.0, 1.0, 1_000_000.0, True, False),
            ("xtol", "xtol", "xtol", 1e-6, 1e-16, 1.0, False, True),
            ("ftol", "ftol", "ftol", 1e-10, 1e-16, 1.0, False, True),
        ),
        "SLSQP": (
            ("niter", "maxiter", "niter", 500.0, 1.0, 1_000_000.0, True, False),
            ("ftol", "ftol", "ftol", 1e-10, 1e-16, 1.0, False, True),
        ),
    }
    _OPTIMIZER_LOCAL_FIELDS = {
        "lbfgsb_optimizer": (
            ("niter", "maxiter", "niter", 2000.0, 1.0, 1_000_000.0, True, False),
            ("ftol", "ftol", "ftol", 1e-10, 1e-16, 1.0, False, True),
            ("gtol", "gtol", "gtol", 1e-10, 1e-16, 1.0, False, True),
        ),
        "nelder_mead_optimizer": (
            ("niter", "maxiter", "niter", 4000.0, 1.0, 1_000_000.0, True, False),
            ("xatol", "xatol", "xatol", 1e-6, 1e-16, 1.0, False, True),
            ("fatol", "fatol", "fatol", 1e-10, 1e-16, 1.0, False, True),
        ),
        "powell_optimizer": (
            ("niter", "maxiter", "niter", 2000.0, 1.0, 1_000_000.0, True, False),
            ("xtol", "xtol", "xtol", 1e-6, 1e-16, 1.0, False, True),
            ("ftol", "ftol", "ftol", 1e-10, 1e-16, 1.0, False, True),
        ),
        "slsqp_optimizer": (
            ("niter", "maxiter", "niter", 500.0, 1.0, 1_000_000.0, True, False),
            ("ftol", "ftol", "ftol", 1e-10, 1e-16, 1.0, False, True),
        ),
    }

    @staticmethod
    def _optimizer_numeric_spec(
        key, group, label, default, lo, hi, integer=False, log=False
    ):
        return ParamSpec(
            key=key,
            group=group,
            label=label,
            lo=float(lo),
            hi=float(hi),
            default=float(default),
            integer=bool(integer),
            log=bool(log),
        )

    def _local_minimizer_methods_for(self, optimizer):
        return self._LOCAL_MINIMIZER_FIELDS

    def optimizer_parameter_schema(self, optimizer, local_minimizer=None):
        """Declarative controls for one selected optimizer.

        Global optimizers expose their global controls and a local-minimizer
        selector whose visible controls depend on the selected method. Local
        optimizers expose only their own supported controls.
        """
        optimizer = str(optimizer or "")
        labels = self.optimizer_labels()
        if optimizer in self._OPTIMIZER_GLOBAL_FIELDS:
            specs = [
                self._optimizer_numeric_spec(
                    key, "main", label, default, lo, hi, integer, log
                )
                for key, _native, label, default, lo, hi, integer, log
                in self._OPTIMIZER_GLOBAL_FIELDS[optimizer]
            ]
            method = str(local_minimizer or "L-BFGS-B")
            if method not in self._LOCAL_MINIMIZER_FIELDS:
                method = "L-BFGS-B"
            specs.append(ChoiceParamSpec(
                key="local_minimizer",
                group="local",
                label="method",
                choices=tuple(self._LOCAL_MINIMIZER_METHODS),
                default=method,
                tooltip=(
                    "Local minimizer used for refinement. Its controls "
                    "below update to match the selected method."
                ),
            ))
            for key, _native, label, default, lo, hi, integer, log in (
                self._LOCAL_MINIMIZER_FIELDS[method]
            ):
                specs.append(self._optimizer_numeric_spec(
                    f"local_{key}", "local", label, default, lo, hi,
                    integer, log,
                ))
            return ParameterSchema(
                specs=tuple(specs),
                groups=(
                    ParameterGroup("main", labels.get(optimizer, optimizer)),
                    ParameterGroup("local", "Local minimizer"),
                ),
            )
        if optimizer in self._OPTIMIZER_LOCAL_FIELDS:
            specs = [
                self._optimizer_numeric_spec(
                    key, "main", label, default, lo, hi, integer, log
                )
                for key, _native, label, default, lo, hi, integer, log
                in self._OPTIMIZER_LOCAL_FIELDS[optimizer]
            ]
            return ParameterSchema(
                specs=tuple(specs),
                groups=(
                    ParameterGroup("main", labels.get(optimizer, optimizer)),
                ),
            )
        return ParameterSchema()

    def optimizer_parameter_values(self, optimizer, optimizer_kwargs=None):
        """Map saved optimizer kwargs into the flat UI values."""
        optimizer = str(optimizer or "")
        kwargs = dict(optimizer_kwargs or {})
        if optimizer in self._OPTIMIZER_GLOBAL_FIELDS:
            local_kwargs = kwargs.get("local_minimizer_kwargs")
            method = "L-BFGS-B"
            if isinstance(local_kwargs, dict):
                candidate = str(local_kwargs.get("method") or "")
                if candidate in self._LOCAL_MINIMIZER_FIELDS:
                    method = candidate
            schema = self.optimizer_parameter_schema(optimizer, method)
            values = schema.default_values()
            global_kwargs = kwargs.get("global_minimizer_kwargs")
            if not isinstance(global_kwargs, dict):
                global_kwargs = {}
            for key, native, *_ in self._OPTIMIZER_GLOBAL_FIELDS[optimizer]:
                if native in global_kwargs:
                    values[key] = global_kwargs[native]
            local_options = (
                local_kwargs.get("options")
                if isinstance(local_kwargs, dict) else {}
            )
            if not isinstance(local_options, dict):
                local_options = {}
            for key, native, *_ in self._LOCAL_MINIMIZER_FIELDS[method]:
                if native in local_options:
                    values[f"local_{key}"] = local_options[native]
            values["local_minimizer"] = method
            return values
        if optimizer in self._OPTIMIZER_LOCAL_FIELDS:
            schema = self.optimizer_parameter_schema(optimizer)
            values = schema.default_values()
            options = kwargs.get("options")
            if isinstance(options, dict):
                for key, native, *_ in self._OPTIMIZER_LOCAL_FIELDS[optimizer]:
                    if native in options:
                        values[key] = options[native]
            return values
        return {}

    def optimizer_parameter_kwargs(self, optimizer, values):
        """Map flat UI values to partial backend optimizer kwargs."""
        optimizer = str(optimizer or "")
        values = dict(values or {})

        def _number(key, default, integer=False):
            try:
                raw = float(values.get(key, default))
            except (TypeError, ValueError):
                raw = float(default)
            if not math.isfinite(raw):
                raw = float(default)
            return int(round(raw)) if integer else float(raw)

        if optimizer in self._OPTIMIZER_GLOBAL_FIELDS:
            method = str(values.get("local_minimizer") or "L-BFGS-B")
            if method not in self._LOCAL_MINIMIZER_FIELDS:
                method = "L-BFGS-B"
            local_options = {
                native: _number(f"local_{key}", default, integer)
                for key, native, _label, default, _lo, _hi, integer, _log
                in self._LOCAL_MINIMIZER_FIELDS[method]
            }
            global_kwargs = {
                native: _number(key, default, integer)
                for key, native, _label, default, _lo, _hi, integer, _log
                in self._OPTIMIZER_GLOBAL_FIELDS[optimizer]
            }
            return {
                "global_minimizer_kwargs": global_kwargs,
                "local_minimizer_kwargs": {
                    "method": method,
                    "options": local_options,
                },
            }
        if optimizer in self._OPTIMIZER_LOCAL_FIELDS:
            options = {
                native: _number(key, default, integer)
                for key, native, _label, default, _lo, _hi, integer, _log
                in self._OPTIMIZER_LOCAL_FIELDS[optimizer]
            }
            return {"options": options}
        return {}

    def default_initial_guess(self, param_keys):
        from model_plugins.filament.adapter import (
            filament_default_initial_guess,
        )

        return filament_default_initial_guess(param_keys)

    # ------------------------------------------------------------------ passes
    def pass_filter_options(self):
        return [
            (
                "w0_min",
                r"$\min(\omega_0)$ (elastic)",
            ),
            ("w0_eq_0", r"$\omega_0 = 0$ (elastic)"),
            ("w0_gt_0", r"$\omega_0 > 0$ (viscous)"),
            ("all", "all data"),
        ]

    def normalize_pass_filter(self, text):
        text = str(text or "").strip()
        if text.startswith("min(w0)") or text.startswith("min(ω0)"):
            return "w0_min"
        if text.startswith("w0 = min"):
            return "w0_min"
        if text.startswith("w0 = 0"):
            return "w0_eq_0"
        if text.startswith("w0 > 0"):
            return "w0_gt_0"
        return None

    def pass_filter_label(self, key):
        return {
            "w0_min": "min(w0) (elastic)",
            "w0_eq_0": "w0 = 0 (elastic)",
            "w0_gt_0": "w0 > 0 (viscous)",
        }.get(str(key or ""))

    def parameter_color(self, param, order, palette):
        param = str(param)
        colors = list(palette)
        if param == "Sp4":
            return ORANGE
        order = [str(p) for p in (order or ())]
        if "Sp4" not in order:
            return None
        others = [p for p in order if p != "Sp4"]
        if param not in others:
            others.append(param)
        idx = others.index(param)
        cycle = colors[1:] or colors
        return cycle[idx % len(cycle)]

    def pass_presets(self):
        return {
            "single_sp4": [
                {
                    "name": "Sp4",
                    "params": ["Sp4"],
                    "data_filter": "all",
                    "fixed_params": {},
                },
            ],
            "two_pass": [
                {
                    "name": "Elastic",
                    "params": ["Sp4"],
                    "data_filter": "w0_min",
                    "fixed_params": {"tau_b": 0.0, "tau_s": 0.0},
                },
                {
                    "name": "Viscous",
                    "params": ["tau_b"],
                    "data_filter": "w0_gt_0",
                    "initial_guess": {"tau_b": 0.0},
                    "fixed_params": {},
                },
            ],
            "single_pass": [
                {
                    "name": "Single",
                    "params": ["Sp4", "tau_b"],
                    "data_filter": "all",
                    "fixed_params": {},
                },
            ],
        }

    def pass_preset_options(self):
        return [
            ("Single pass (Sp4)", "single_sp4"),
            ("Two-pass (elastic + viscous)", "two_pass"),
            ("Single pass (all parameters)", "single_pass"),
        ]

    # ------------------------------------------------------------------ payload
    def build_workflow_payload(
        self,
        *,
        true_params,
        passes,
        initial_kind=None,
        compute_hessian=True,
        optimizer="basinhopping_optimizer",
        optimizer_kwargs=None,
        checkpoint_str="./checkpoints_inverse",
        ground_truth_mode="synthetic",
        ground_truth_file="",
        ext_batch_mode=None,
        ext_param_ranges=None,
        ext_param_rows=None,
        sim_batch_mode=None,
        sim_param_ranges=None,
        sim_param_rows=None,
        combine_mode=None,
        int_param_ranges=None,
        initial_guess=None,
        dynamic=None,
        ext_grid_mode=None,
        **legacy,
    ):
        from inference.inverse_gui.schema import (
            normalize_batch_mode,
            normalize_combine_mode,
        )

        true_vals = dict(true_params or {})
        initial_kind = (
            str(initial_kind)
            if initial_kind is not None
            else str(true_vals.get("initial_kind", "Straight") or "Straight")
        )
        if initial_kind not in ("Straight", "Proximal bend"):
            initial_kind = (
                "Proximal bend" if initial_kind == "Curved" else "Straight"
            )

        base_int_params = {
            "N": int(round(float(true_vals.get("N", 10)))),
            "Sp4": float(true_vals.get("Sp4", 1.0)),
            "k0": float(true_vals.get("k0", 1e12)),
            "bool_EI": True,
            "Beta": float(true_vals.get("Beta", 0.0)),
            "tau_b": float(true_vals.get("tau_b", 0.0)),
            "tau_s": float(true_vals.get("tau_s", 0.0)),
            "gamma": float(true_vals.get("gamma", 2.0)),
            "n_L": [0.0, 0.0],
            "m_L": 0.0,
        }
        base_ext_params = {
            "Lambdas": None,
            "Zetas": None,
            "A": float(true_vals.get("A", 1e-3)),
            "w0": float(true_vals.get("w0", 0.0)),
            "psi": float(true_vals.get("psi", math.pi / 2.0)),
        }

        if ext_batch_mode is None:
            ext_mode = (
                "rows"
                if ext_param_rows is not None and not ext_param_ranges
                else "product"
            )
        else:
            ext_mode = normalize_batch_mode(
                ext_batch_mode, default="product"
            )
        if ext_param_ranges is None:
            if ext_mode == "product":
                ext_ranges = {
                    "A": [base_ext_params["A"]],
                    "w0": [base_ext_params["w0"]],
                    "psi": [base_ext_params["psi"]],
                }
            else:
                ext_ranges = {}
        else:
            ext_ranges = {
                str(key): [float(v) for v in values]
                for key, values in dict(ext_param_ranges).items()
                if isinstance(values, (list, tuple))
            }
        ext_rows = [
            dict(row) for row in (ext_param_rows or [])
            if isinstance(row, dict)
        ]

        if sim_batch_mode is None:
            sim_mode = (
                "rows"
                if sim_param_rows is not None and not sim_param_ranges
                else "product"
            )
        else:
            sim_mode = normalize_batch_mode(sim_batch_mode, default="product")
        t_sim_max = float(true_vals.get("T_sim_max", 20.0))
        t_min_default = float(true_vals.get("T_min", 0.0))
        t_max_default = float(true_vals.get("T_max", 10.0))
        nt_default = int(round(float(true_vals.get("N_T", 200))))
        if sim_param_ranges is None:
            if sim_mode == "product":
                sim_ranges = {
                    "T_min": [t_min_default],
                    "T_max": [t_max_default],
                    "N_T": [nt_default],
                    "T_sim_max": [t_sim_max],
                }
            else:
                sim_ranges = {}
        else:
            sim_ranges = {
                str(key): [float(v) for v in values]
                for key, values in dict(sim_param_ranges).items()
                if isinstance(values, (list, tuple))
            }
        sim_rows = [
            dict(row) for row in (sim_param_rows or [])
            if isinstance(row, dict)
        ]
        if "T_sim_max" in sim_ranges and sim_ranges["T_sim_max"]:
            try:
                t_sim_max = float(sim_ranges["T_sim_max"][0])
            except (TypeError, ValueError):
                pass
        combine = normalize_combine_mode(combine_mode, default="one_to_one")

        int_ranges = {}
        if isinstance(int_param_ranges, dict):
            for key, values in int_param_ranges.items():
                if isinstance(values, (list, tuple)) and values:
                    int_ranges[str(key)] = [float(v) for v in values]

        sim_time_params = {
            "T_min": t_min_default,
            "T_max": t_max_default,
            "N_T": nt_default,
            "T_sim_max": t_sim_max,
        }
        return {
            "ground_truth_mode": ground_truth_mode,
            "ground_truth_file": ground_truth_file,
            "true_params": true_vals,
            "initial_kind": initial_kind,
            "passes": [dict(p) for p in (passes or [])],
            "compute_hessian": bool(compute_hessian),
            "base_int_params": base_int_params,
            "base_ext_params": base_ext_params,
            "int_param_ranges": int_ranges,
            "ext_batch_mode": ext_mode,
            "ext_param_ranges": ext_ranges,
            "ext_param_rows": ext_rows,
            "sim_batch_mode": sim_mode,
            "sim_param_ranges": sim_ranges,
            "sim_param_rows": sim_rows,
            "combine_mode": combine,
            "sim_time_params": sim_time_params,
            "initial_guess": initial_guess,
            "optimizer": optimizer,
            "optimizer_kwargs": optimizer_kwargs,
            "n_jobs_simulation": 1,
            "n_jobs_inference": 1,
            "n_jobs_per_pass": -1,
            "checkpoint_str": checkpoint_str,
            "t_sim_max": t_sim_max,
        }

    def config_to_panel_values(self, config):
        """Return only internal true values plus the initial condition."""
        schema = self.true_panel_schema
        allowed = {spec.key for spec in schema.specs}
        defaults = schema.default_values()
        out = {key: defaults[key] for key in allowed}
        base_int = getattr(config, "base_int_params", None)
        if isinstance(base_int, dict):
            for key, value in base_int.items():
                if key in allowed and key != "initial_kind":
                    out[key] = value
        true_params = getattr(config, "true_params", None)
        if isinstance(true_params, dict):
            for key, value in true_params.items():
                if key in allowed:
                    out[key] = value
        initial_kind = self.initial_kind_from_config(config)
        if "initial_kind" in allowed:
            out["initial_kind"] = initial_kind
        return out

    def initial_kind_from_config(self, config):
        true_params = getattr(config, "true_params", None)
        if not isinstance(true_params, dict):
            true_params = {}
        initial_kind = (
            true_params.get("initial_kind")
            or getattr(config, "initial_kind", None)
            or "Straight"
        )
        initial_kind = str(initial_kind)
        if initial_kind not in ("Straight", "Proximal bend"):
            initial_kind = (
                "Proximal bend" if initial_kind == "Curved" else "Straight"
            )
        return initial_kind

    def passes_from_config(self, config):
        return [dict(p) for p in (config.passes or [])]

    def result_param_keys(self, rows):
        keys = []
        suffixes = ("_true", "_inferred", "_rel_error", "_sigma")
        for r in rows:
            for key in r.keys():
                for suffix in suffixes:
                    if key.endswith(suffix) and len(key) > len(suffix):
                        param = key[: -len(suffix)]
                        if param not in keys:
                            keys.append(param)
                        break
        return keys

    def result_view_specs(self):
        return [
            {
                "key": "inference_results",
                "label": "Relative error",
                "plot_label": "relative error",
                "title": "Relative error per parameter",
                "empty_title": "Inference results",
                "plot": "main",
            },
            {
                "key": "trajectory",
                "label": "Loss trajectory",
                "plot_label": "loss",
                "title": "Loss vs global step",
                "empty_title": "Loss vs global step",
                "plot": "trajectory",
            },
        ]

    # ------------------------------------------------------------------ plots
    @staticmethod
    def _row_condition_label(row):
        int_idx = row.get("int_idx", "?")
        pass_name = str(row.get("pass_name") or row.get("pass") or "")
        n_cond = row.get("n_conditions")
        if n_cond is None:
            ext_list = row.get("ext_params_list")
            if isinstance(ext_list, (list, tuple)):
                n_cond = len(ext_list)
        if pass_name and n_cond is not None:
            return f"int {int_idx} · {pass_name} ({n_cond} cond.)"
        if pass_name:
            return f"int {int_idx} · {pass_name}"
        return f"int {int_idx}"

    def populate_result_views(self, host, result, rows, param_keys):
        """Draw the three per-parameter plots for the populated batch rows."""
        host._populate_parameter_views(rows, param_keys)

    def render_selected_result(self, host, row):
        """Draw the loss trajectory and selected-row details."""
        host._render_selected_result(row)


__all__ = ["FilamentForwardPlugin", "FilamentInversePlugin"]
