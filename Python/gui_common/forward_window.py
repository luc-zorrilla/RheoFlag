"""Generic forward-simulation window driven by a model GUI plugin."""

import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from model_api.trace import SimulationRequest
from model_plugins import get_forward_plugin

from .collapsible import install_collapsible_scroll
from .custom_script import (
    run_compression_isolated,
    run_compression_isolated_with_metadata,
)
from .load_menu import LoadMenuButton
from .markdown_math import math_html, md_latex
from .parameter_panel import ParameterPanel
from .plot_legend import (
    anchor_pyqtgraph_legend,
    auto_legend_corner,
    plot_viewport_rect,
    pyqtgraph_legend_size,
)
from .plot_settings import (
    PlotSettingsController,
    add_log_infinite_line,
    data_bounds as shared_data_bounds,
    make_plot_settings_button,
    padded_range as shared_padded_range,
    series_bounds as shared_series_bounds,
    trace_line_width,
    visible_range,
)
from .plot_workspace import PlotWorkspace
from .script_registry import (
    copy_script_to_project,
    destination_for_script,
    discover_saved_scripts,
    read_static_metadata,
    resolve_saved_script,
)
from .theme import (
    AXIS_COLOR,
    BORDER,
    DARK_QSS,
    INITIAL_TRACE,
    MUTED,
    ORANGE,
    PALETTE,
    PLOT_BG,
    PRIMARY_ACTION_STYLE,
    PURPLE,
    RED,
    STOP_ACTION_STYLE,
    SURFACE,
    TEXT,
)
from .ui import (
    PlotTextCache,
    TraceLegendSample as _TraceLegendSample,
    clear_curve as _shared_clear_curve,
    downsample_xy as _shared_downsample_xy,
    pause_icon as _pause_icon,
    play_icon as _play_icon,
    refresh_legend_samples as _shared_refresh_legend_samples,
    rich_label as _rich_label,
    set_curve_data as _shared_set_curve_data,
)
from .workers import BackendJobController


_SIM_IDLE_STYLE = PRIMARY_ACTION_STYLE
_SIM_RUNNING_STYLE = STOP_ACTION_STYLE


class ForwardWindow(QMainWindow):
    """Reusable forward GUI shell for any :class:`ForwardModelPlugin`."""

    def __init__(self, plugin=None):
        super().__init__()
        self.plugin = plugin if plugin is not None else get_forward_plugin()
        self._legend_sample_class = _TraceLegendSample
        self.setWindowTitle(str(getattr(self.plugin, "display_title", "Model")))
        self.resize(1440, 900)
        self.setMinimumSize(720, 520)
        self.setStyleSheet(DARK_QSS)

        self.trace = None
        self.custom_result = None
        self.custom_error = None
        self._custom_curves_key = None
        self._transform_entries = {}
        self._transform_results = {}
        self._transform_session_counter = 0
        self._current_view = str(
            getattr(self.plugin, "default_view", "") or ""
        )
        self._output_menu_items = []
        self._output_menu_actions = {}
        initial_methods = getattr(self.plugin, "initial_solver_methods", None)
        self._solver_methods = (
            dict(initial_methods()) if callable(initial_methods) else {}
        )
        self.frame = 0
        self.frame_max = 0
        self.playing = True
        self._need_autorange = False
        self._auto_fit_active = False
        self._layout_mode = None
        self._legend_corners = {}
        self._play_speed = 1.0
        self._play_accumulator = 0.0
        self._last_play_time = None
        self._paused_by_hide = False
        self._trace_dense = False
        self._simulate_verbose_text = ""
        self._plot_text = PlotTextCache()
        self._t_html = math_html("t", color=TEXT, font_px=14)

        self.anim_timer = QTimer(self)
        self.anim_timer.setInterval(33)
        self.anim_timer.timeout.connect(self._advance)

        self.controller = BackendJobController(
            str(self.plugin.backend_entry), self
        )
        self.controller.started.connect(self._on_started)
        self.controller.finished.connect(self._on_finished)
        self.controller.failed.connect(self._on_failed)
        self.controller.cancelled.connect(self._on_cancelled)

        self._discover_transform_scripts()
        self._build_ui()
        self._connect_controls()
        self._setup_shortcuts()
        after_ready = getattr(self.plugin, "after_ui_ready", None)
        if callable(after_ready):
            after_ready(self)
        else:
            self._apply_solver_choices()
            self._sync_view_modes()
            self._refresh_initial_curve()
            self._update_static_controls()
            self._update_export_actions()
            self._sync_play_button()
            self._set_simulate_idle()
        self._sync_view_modes()
        default_view = str(getattr(self.plugin, "default_view", "") or "")
        self._apply_view_layout(default_view, force=True)
        self._prepare_plot_settings_for_view(default_view)
        self._show_status(
            "Set parameters and press **Simulate** to run a simulation.", 8000
        )

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        pg.setConfigOptions(antialias=True, background=PLOT_BG, foreground=TEXT)

        # Left control panel
        left = QWidget()
        left.setMinimumWidth(280)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(4, 4, 4, 4)
        left_layout.setSpacing(5)

        # Full-width central Simulate / Stop Simulation button.
        self.simulate_button = QPushButton("Simulate")
        self.simulate_button.setMinimumHeight(42)
        self.simulate_button.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.simulate_button.setStyleSheet(_SIM_IDLE_STYLE)
        self.simulate_button.setToolTip(md_latex(
            "Run the simulation with the **current parameters**", font_px=13
        ))
        left_layout.addWidget(self.simulate_button)

        factories_hook = getattr(self.plugin, "widget_factories", None)
        widget_factories = factories_hook() if callable(factories_hook) else {}
        self.panel = ParameterPanel(
            self.plugin.schema,
            widget_factories=widget_factories,
            collapsible_groups=True,
        )
        configure_panel = getattr(self.plugin, "configure_panel", None)
        if callable(configure_panel):
            configure_panel(self, self.panel)

        self.panel_scroll = QScrollArea()
        self.panel_scroll.setWidgetResizable(True)
        self.panel_scroll.setWidget(self.panel)
        self.panel_scroll.setMinimumWidth(280)
        install_collapsible_scroll(
            self.panel_scroll, self.panel, self.panel
        )
        left_layout.addWidget(self.panel_scroll, 1)

        # Bottom-left actions: Reset, Save and Load on one row.
        bottom_actions = QHBoxLayout()
        bottom_actions.setSpacing(4)
        self.reset_button = QPushButton("Reset")
        self.save_preset_button = QPushButton("Save")
        self.load_preset_button = LoadMenuButton(
            self,
            tooltip=md_latex(
                "Load a built-in forward preset or a saved forward JSON "
                "preset (parameter values, simulation mode, solver "
                "selections, the initial position vector and persistent "
                "script references).",
                font_px=13,
            ),
        )
        self.reset_button.setMinimumHeight(24)
        self.save_preset_button.setMinimumHeight(24)
        self.load_preset_button.setMinimumWidth(0)
        self.load_preset_button.setMaximumWidth(16777215)
        self.load_preset_button.setMinimumHeight(24)
        self.load_preset_button.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.reset_button.setToolTip(md_latex(
            "Reset parameter values, **Static | Dynamic** mode, both solver "
            "method defaults and initial-position controls without changing "
            "the current trace, view or zoom",
            font_px=13,
        ))
        self.save_preset_button.setToolTip(md_latex(
            "Save parameter values, simulation mode, solver selections and "
            "the full initial position vector to JSON",
            font_px=13,
        ))
        presets_hook = getattr(self.plugin, "forward_presets", None)
        presets = {}
        if callable(presets_hook):
            try:
                presets = dict(presets_hook() or {})
            except Exception:
                presets = {}
        for preset_key, preset in presets.items():
            preset = dict(preset or {})
            label = str(preset.get("label", preset_key))
            self.load_preset_button.add_item(
                label,
                lambda k=str(preset_key): self._apply_forward_preset(k),
            )
        self.load_preset_button.add_browse(self._load_preset)
        self.load_preset_menu = self.load_preset_button.menu()
        bottom_actions.addWidget(self.reset_button, 1)
        bottom_actions.addWidget(self.save_preset_button, 1)
        bottom_actions.addWidget(self.load_preset_button, 1)
        left_layout.addLayout(bottom_actions)

        # Right plot area
        right = QWidget()
        right.setMinimumWidth(280)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(6, 6, 6, 6)
        right_layout.setSpacing(4)

        control_bar = QHBoxLayout()
        control_bar.setSpacing(4)
        control_bar.addWidget(_rich_label(
            "**Output Transformation:**", font_px=13
        ))
        tooltip = getattr(
            self.plugin,
            "view_selector_tooltip",
            "Choose what is drawn in the plot area. Loaded transformation "
            "scripts also appear here.",
        )
        self.output_load_button = LoadMenuButton(
            self,
            tooltip=md_latex(
                f"{tooltip} Use **Browse files…** to load and immediately "
                "apply a transformation/compression script. Scripts with "
                "`SCRIPT_NAME` and `SCRIPT_SAVE = True` are copied into "
                "the project for future sessions.",
                font_px=13,
            ),
        )
        self._update_view_mode_width()
        control_bar.addWidget(self.output_load_button)
        create_controls = getattr(self.plugin, "create_view_controls", None)
        if callable(create_controls):
            create_controls(self, control_bar)

        control_bar.addStretch(1)
        self.plot_settings_button = make_plot_settings_button(
            self, color=TEXT
        )
        self.plot_settings_button.clicked.connect(
            self._open_plot_settings
        )
        control_bar.addWidget(self.plot_settings_button)
        right_layout.addLayout(control_bar)

        # Playback row: icon-only play/pause on the left, time slider, time
        # label, then speed label/input on the right.
        playback_bar = QHBoxLayout()
        playback_bar.setSpacing(4)
        self.play_button = QPushButton("")
        self.play_button.setFixedSize(32, 26)
        self.play_button.setIconSize(QSize(18, 18))
        self.play_button.setIcon(_play_icon())
        self.play_button.setToolTip(md_latex("Play/pause playback", font_px=13))
        playback_bar.addWidget(self.play_button)

        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setRange(0, 0)
        playback_bar.addWidget(self.frame_slider, 1)

        self.time_label = QLabel()
        self.time_label.setTextFormat(Qt.TextFormat.RichText)
        self.time_label.setText(f"{self._t_html} = -")
        self.time_label.setMinimumWidth(125)
        playback_bar.addWidget(self.time_label)

        playback_bar.addWidget(_rich_label("**Speed:**", font_px=13))
        self.speed_edit = QLineEdit("1x")
        self.speed_edit.setFixedWidth(56)
        self.speed_edit.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.speed_edit.setToolTip(md_latex(
            "Playback speed multiplier (any positive number, e.g. 0.5x, 7x, "
            "250x)",
            font_px=13,
        ))
        self.speed_edit.setPlaceholderText("1x")
        playback_bar.addWidget(self.speed_edit)
        right_layout.addLayout(playback_bar)

        self.graphics = pg.GraphicsLayoutWidget()
        self.graphics.setMinimumHeight(180)

        self.ax_main = self.graphics.addPlot(row=0, col=0, title="")
        self.ax_secondary = self.graphics.addPlot(row=1, col=0, title="")
        self.ax_secondary.setVisible(False)

        self.main_legend = self.ax_main.addLegend(
            offset=(8, 8),
            brush=pg.mkBrush(SURFACE),
            pen=pg.mkPen(BORDER),
            labelTextColor=TEXT,
        )
        self.detail_legend = self.main_legend
        self.secondary_legend = self.ax_secondary.addLegend(
            offset=(8, 8),
            brush=pg.mkBrush(SURFACE),
            pen=pg.mkPen(BORDER),
            labelTextColor=TEXT,
        )

        initialize_plots = getattr(self.plugin, "initialize_plots", None)
        plot_curves = (
            initialize_plots(self, self.ax_main, self.ax_secondary)
            if callable(initialize_plots) else ()
        )
        plot_curves = tuple(plot_curves or ())
        if not hasattr(self, "cursor_line"):
            self.cursor_line = add_log_infinite_line(
                self.ax_secondary,
                pos=0.0,
                angle=90,
                movable=False,
                pen=pg.mkPen(MUTED, style=Qt.PenStyle.DashLine),
            )
        self.cursor_line.setVisible(False)

        self.custom_curves = [
            self.ax_main.plot(pen=pg.mkPen(color, width=2))
            for color in PALETTE
        ]
        for curve in self.custom_curves:
            curve._trace_role = "standard"

        # Our own _downsample_xy keeps data sizes bounded.  PyQtGraph's
        # clipToView/autoDownsample assume monotonically increasing x values,
        # which is false for parametric 2D curves (and can overflow for
        # nearly zero-amplitude data).
        for curve in (*plot_curves, *self.custom_curves):
            curve.setClipToView(False)
            curve.setDownsampling(auto=False)
        self.plot_settings = PlotSettingsController(
            self,
            axis_color=AXIS_COLOR,
            range_handler=self._apply_forward_plot_settings,
            dialog_title="Plot settings",
        )
        self.plot_settings.changed.connect(
            self._on_plot_settings_changed
        )
        self.plot_workspace = PlotWorkspace(self.plot_settings)
        right_layout.addWidget(self.graphics, 1)

        # Trace I/O actions sit directly below the plot.
        plot_actions = QHBoxLayout()
        plot_actions.setSpacing(4)
        self.import_trace_button = QPushButton("Import")
        self.export_trace_button = QPushButton("Export")
        self.export_plot_button = QPushButton("Save PNG")
        self.import_trace_button.setToolTip(md_latex(
            "Load a previously exported trace (JSON or NPZ) for playback and "
            "analysis",
            font_px=13,
        ))
        self.export_trace_button.setToolTip(md_latex(
            "Export the current trace as JSON or compressed NPZ", font_px=13
        ))
        self.export_plot_button.setToolTip(md_latex(
            "Save the current plot area as a PNG image", font_px=13
        ))
        for button in (
            self.import_trace_button,
            self.export_trace_button,
            self.export_plot_button,
        ):
            button.setMinimumHeight(24)
            plot_actions.addWidget(button, 1)
        right_layout.addLayout(plot_actions)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setObjectName("mainSplitter")
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(8)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([400, 1200])
        self.splitter = splitter

        # Compact banner for persistent warnings and transient status text.
        # It lives inline in the fixed-height header row so showing/hiding
        # status text never resizes the plot viewport.
        self.banner_widget = QWidget()
        self.banner_widget.setObjectName("noticeBanner")
        banner_layout = QHBoxLayout(self.banner_widget)
        banner_layout.setContentsMargins(8, 2, 8, 2)
        banner_layout.setSpacing(8)
        self.warning_label = QLabel()
        self.warning_label.setObjectName("warningLabel")
        self.warning_label.setTextFormat(Qt.TextFormat.RichText)
        self.warning_label.setWordWrap(False)
        self.warning_label.setMinimumWidth(0)
        self.warning_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.warning_label.setVisible(False)
        self.status_label = QLabel()
        self.status_label.setObjectName("statusLabel")
        self.status_label.setTextFormat(Qt.TextFormat.RichText)
        self.status_label.setWordWrap(False)
        self.status_label.setMinimumWidth(0)
        self.status_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.status_label.setVisible(False)
        banner_layout.addWidget(self.warning_label, 1)
        banner_layout.addWidget(self.status_label, 1)
        self.banner_widget.setVisible(False)
        self._status_timer = QTimer(self)
        self._status_timer.setSingleShot(True)
        self._status_timer.timeout.connect(self._clear_status)

        # Compact in-app header row (native OS title bar stays).
        header = QWidget()
        header.setObjectName("appHeader")
        header.setFixedHeight(32)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(10, 0, 10, 0)
        header_layout.setSpacing(6)
        title_label = QLabel(str(getattr(self.plugin, "display_title", "Model")))
        title_label.setObjectName("appTitle")
        subtitle_label = QLabel(
            str(getattr(self.plugin, "display_subtitle", ""))
        )
        subtitle_label.setObjectName("appSubtitle")
        header_layout.addWidget(title_label)
        header_layout.addWidget(subtitle_label)
        header_layout.addWidget(self.banner_widget, 1)

        central = QWidget()
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        root_layout.addWidget(header)
        root_layout.addWidget(splitter, 1)
        self.setCentralWidget(central)

        self.panel_scroll.verticalScrollBar().ensurePolished()
        left_margins = left_layout.contentsMargins()
        scroll_chrome = (
            self.panel_scroll.frameWidth() * 2
            + self.panel_scroll.verticalScrollBar().sizeHint().width()
            + left_margins.left() + left_margins.right()
        )
        required_left_width = self.panel.preferred_width() + scroll_chrome
        left_panel_width = max(400, int(required_left_width))
        left.setMinimumWidth(left_panel_width)
        self.panel_scroll.setMinimumWidth(
            max(280, left_panel_width - left_margins.left()
                - left_margins.right())
        )
        splitter.setSizes([left_panel_width, max(280, 1600 - left_panel_width)])

        # Auto-fit tracking: manual pan/zoom disables auto-fit; resizing the
        # viewport re-centers only while auto-fit remains active.
        try:
            for plot in (self.ax_main, self.ax_secondary):
                plot.vb.sigRangeChangedManually.connect(
                    lambda *args, p=plot: self._on_user_range_changed(
                        p, *args
                    )
                )
                plot.vb.sigResized.connect(self._on_viewbox_resized)
                plot.vb.sigResized.connect(self._position_legends)
                # The plot's "A" button performs the application's full-trace
                # (log-aware) autofit instead of PyQtGraph's generic autoRange
                # which also emits sigRangeChangedManually and locks the view.
                plot.autoBtn.clicked.disconnect(plot.autoBtnClicked)
                plot.autoBtn.clicked.connect(
                    lambda *args, p=plot: self._autofit_plot_from_button(p)
                )
        except Exception:
            pass

    def _connect_controls(self):
        self.panel.valueChanged.connect(self._on_params_changed)
        connect_panel = getattr(self.plugin, "connect_panel_controls", None)
        if callable(connect_panel):
            connect_panel(self, self.panel)
        self.simulate_button.clicked.connect(self._on_simulate_clicked)
        self.reset_button.clicked.connect(self._reset_all)
        self.play_button.clicked.connect(self._toggle_play)
        self.frame_slider.valueChanged.connect(self._on_scrub)
        self.speed_edit.editingFinished.connect(self._apply_speed_input)
        self.speed_edit.returnPressed.connect(self._apply_speed_input)
        self.save_preset_button.clicked.connect(self._save_preset)
        self.import_trace_button.clicked.connect(self._import_trace)
        self.export_trace_button.clicked.connect(self._export_trace)
        self.export_plot_button.clicked.connect(self._export_plot)

    def _setup_shortcuts(self):
        self._shortcut_simulate = QShortcut(QKeySequence("Ctrl+Return"), self)
        self._shortcut_simulate.activated.connect(self._on_simulate_clicked)
        self._shortcut_play = QShortcut(QKeySequence("Ctrl+P"), self)
        self._shortcut_play.activated.connect(self._toggle_play)
        self._shortcut_cancel = QShortcut(QKeySequence("Esc"), self)
        self._shortcut_cancel.activated.connect(self._cancel_simulation)

    def _update_static_controls(self, *_args):
        hook = getattr(self.plugin, "update_static_controls", None)
        if callable(hook):
            hook(self)

    def _apply_solver_choices(self, emit: bool = False):
        hook = getattr(self.plugin, "apply_solver_choices", None)
        if callable(hook):
            hook(self, emit=emit)

    def _on_simulation_mode_changed(self, dynamic: bool):
        hook = getattr(self.plugin, "on_mode_changed", None)
        if callable(hook):
            hook(self, dynamic)
        self._on_params_changed()

    def _available_view_specs(self):
        hook = getattr(self.plugin, "available_views", None)
        specs = list(hook(self)) if callable(hook) else []
        for key, entry in self._transform_entries.items():
            specs.append((key, entry["label"]))
        return specs

    def _available_view_modes(self):
        return [key for key, _label in self._available_view_specs()]

    def _default_view_key(self) -> str:
        default = str(getattr(self.plugin, "default_view", "") or "")
        available = self._available_view_modes()
        if available and default not in available:
            return available[0]
        return default

    def _current_view_key(self) -> str:
        if self._current_view:
            return self._current_view
        return self._default_view_key()

    def _set_view_key(self, key: str) -> bool:
        key = str(key)
        if key not in self._available_view_modes():
            return False
        self._current_view = key
        self._update_output_menu_checks()
        return True

    def _update_view_mode_width(self):
        """Size the output Load menu button to fit its label."""
        self.output_load_button._fit_text()

    def _rebuild_output_menu(self, items):
        self._output_menu_items = list(items)
        self._output_menu_actions = {}
        self.output_load_button.clear_items()
        current = self._current_view_key()
        for key, label in self._output_menu_items:
            action = self.output_load_button.add_item(
                label,
                lambda k=str(key): self._select_output_view(k),
                checkable=True,
                checked=(key == current),
            )
            self._output_menu_actions[key] = action
        self.output_load_button.add_browse(
            self._load_transformation_script
        )

    def _update_output_menu_checks(self):
        current = self._current_view_key()
        for key, action in self._output_menu_actions.items():
            try:
                action.setChecked(key == current)
            except RuntimeError:
                pass

    def _select_output_view(self, key: str) -> bool:
        if not self._set_view_key(key):
            return False
        self._on_view_changed()
        return True

    def _sync_view_modes(self):
        """Keep the output-view menu in sync with trace and scripts.

        Returns the fallback mode if the current selection had to be removed.
        """
        specs = self._available_view_specs()
        desired_keys = [key for key, _label in specs]
        desired_items = [(key, label) for key, label in specs]
        if desired_items == self._output_menu_items:
            self._update_output_menu_checks()
            self._update_view_mode_width()
            return None
        current = self._current_view_key()
        fallback = None
        default_view = self._default_view_key()
        if current in desired_keys:
            new_key = current
        else:
            if default_view in desired_keys:
                new_key = default_view
            elif desired_keys:
                new_key = desired_keys[0]
            else:
                new_key = ""
            if current:
                fallback = default_view or new_key
        self._current_view = new_key
        self._rebuild_output_menu(desired_items)
        self._update_view_mode_width()
        return fallback

    def _update_export_actions(self):
        has_trace = self.trace is not None
        for button in (
            self.export_trace_button,
            self.export_plot_button,
        ):
            button.setEnabled(has_trace)
        hook = getattr(self.plugin, "update_trace_actions", None)
        if callable(hook):
            hook(self)

    # ------------------------------------------------------------ helpers
    def _update_banner_visibility(self):
        show_banner = bool(self.warning_label.text()) or bool(
            self.status_label.text()
        )
        self.banner_widget.setVisible(show_banner)

    def _show_status(self, markdown_text: str, timeout_ms: int = 0):
        self._status_timer.stop()
        if markdown_text:
            self.status_label.setText(
                md_latex(markdown_text, color=MUTED, font_px=13)
            )
            self.status_label.setVisible(True)
            if timeout_ms > 0:
                self._status_timer.start(int(timeout_ms))
        else:
            self._clear_status()
            return
        self._update_banner_visibility()

    def _clear_status(self):
        self.status_label.setText("")
        self.status_label.setVisible(False)
        self._update_banner_visibility()

    def _set_warning(self, warning):
        if warning:
            self.warning_label.setText(md_latex(
                "**Warning:** " + str(warning).replace("`", "'"),
                color=RED,
                font_px=12,
            ))
            self.warning_label.setVisible(True)
        else:
            self.warning_label.setText("")
            self.warning_label.setVisible(False)
        self._update_banner_visibility()

    def _set_plot_title(self, plot, markdown_text: str, font_px: int = 15):
        self._plot_text.set_title(plot, markdown_text, font_px=font_px,
                                  color=TEXT)

    def _set_axis_label(self, plot, axis: str, markdown_text: str,
                        font_px: int = 14):
        self._plot_text.set_axis_label(
            plot, axis, markdown_text, font_px=font_px, color=TEXT
        )

    def _legend_label(self, text: str) -> str:
        return md_latex(text, color=TEXT, font_px=13)

    @staticmethod
    def _downsample_xy(x, y, max_points: int = 20000):
        return _shared_downsample_xy(x, y, max_points)

    @staticmethod
    def _clear_curve(curve):
        _shared_clear_curve(curve)

    def _set_curve_data(self, curve, x, y, *, color=None, symbol=None):
        _shared_set_curve_data(curve, x, y, color=color, symbol=symbol)

    # --------------------------------------------------- plot settings
    def _active_plot_target_specs(self, mode: str):
        """Return ``(target_key, label)`` pairs for plots in *mode*."""
        mode = str(mode or self._default_view_key())
        hook = getattr(self.plugin, "active_targets", None)
        raw_specs = list(hook(self, mode)) if callable(hook) else []
        specs = []
        for spec in raw_specs:
            if isinstance(spec, (tuple, list)):
                if len(spec) >= 2:
                    specs.append((str(spec[0]), str(spec[1])))
                continue
            key = getattr(spec, "key", None)
            label = getattr(spec, "label", None)
            if key:
                specs.append((str(key), str(label or key)))
        if not specs:
            if mode in self._transform_entries:
                specs = [(f"{mode}::main", "Script output")]
            else:
                specs = [(f"{mode}::main", mode)]
        return specs

    @staticmethod
    def _split_target_key(key: str):
        mode, sep, role = str(key).rpartition("::")
        if not sep:
            return str(key), "main"
        return mode, role or "main"

    def _mode_target_keys(self, mode: str):
        return [key for key, _label in self._active_plot_target_specs(mode)]

    def _prepare_plot_settings_for_view(self, mode: str) -> bool:
        """Register plot targets for *mode* and restore customised state."""
        specs = self._active_plot_target_specs(mode)
        for key, label in specs:
            _mode, role = self._split_target_key(key)
            plot = self.ax_main if role == "main" else self.ax_secondary
            self.plot_settings.register_target(
                key, label, plot, group=mode
            )
        for key, _label in specs:
            self.plot_settings.prepare(key)
        return self._view_is_customized(mode)

    def _view_is_customized(self, mode: str) -> bool:
        for key in self._mode_target_keys(mode):
            if self.plot_settings.state(key).customized:
                return True
        return False

    def _capture_target_range(self, key: str):
        self.plot_workspace.capture_target_range(key)

    def _capture_view_ranges(self, mode: str):
        if not mode:
            return
        self.plot_workspace.capture_view_ranges(self._mode_target_keys(mode))

    @staticmethod
    def _valid_plot_range(rng, is_log: bool):
        return PlotWorkspace.valid_plot_range(rng, is_log)

    def _restore_forward_ranges(self, plot, state):
        """Restore saved/manual ranges without invoking a fit or autozoom."""
        self.plot_workspace.restore_ranges(plot, state)

    def _sync_geometry_aspect(self, key: str, state):
        """Keep geometric aspect locking active only on linear shape views."""
        target = self.plot_settings.target(key)
        if target is None:
            return
        _mode, role = self._split_target_key(key)
        try:
            if state.equal_aspect is not None:
                lock = bool(state.equal_aspect)
            elif role != "main":
                lock = False
            else:
                hook = getattr(self.plugin, "target_geometry", None)
                geometry = (
                    bool(hook(self, key, state)) if callable(hook) else False
                )
                lock = geometry and not state.x_log and not state.y_log
            target.plot.setAspectLocked(lock, ratio=1)
        except Exception:
            pass

    def _refresh_log_sensitive_curves(self):
        """Re-apply current data after log axes drop/restore invalid points."""
        if self.trace is None:
            return
        self._refresh_trace_curves()
        self._render()

    def _apply_forward_plot_settings(
        self, key, old_state, new_state, changed_fields, reason
    ):
        target = self.plot_settings.target(key)
        if target is None:
            return
        self._sync_geometry_aspect(key, new_state)
        if reason == "prepare":
            # Model-supplied static curves are not re-rendered by _render().
            self._refresh_trace_curves()
            if new_state.customized:
                self._restore_forward_ranges(target.plot, new_state)
            return
        if reason == "restore":
            self._restore_forward_ranges(target.plot, new_state)
            return
        if reason == "reset":
            self._fit_plot_target(key, new_state)
            if old_state.x_log != new_state.x_log or old_state.y_log != new_state.y_log:
                self._refresh_log_sensitive_curves()
            return
        x_fields = {"x_log", "x_auto", "x_min", "x_max", "y_log"}
        y_fields = {"y_log", "y_auto", "y_min", "y_max", "x_log"}
        update_x = bool(set(changed_fields) & x_fields)
        update_y = bool(set(changed_fields) & y_fields)
        aspect_changed = "equal_aspect" in changed_fields
        if not update_x and not update_y and not aspect_changed:
            # Style-only change: keep the current trace range intact.
            return
        # Refit both axes together so log toggles and equal-aspect geometry
        # views never mix a new log range with a stale linear partner.
        self._fit_plot_target(
            key, new_state, update_x=True, update_y=True
        )
        if old_state.x_log != new_state.x_log or old_state.y_log != new_state.y_log:
            self._refresh_log_sensitive_curves()

    def _on_plot_settings_changed(
        self, key, old_state, new_state, changed_fields
    ):
        mode, _role = self._split_target_key(key)
        if mode != self._layout_mode:
            return
        customized = self._view_is_customized(mode)
        self._auto_fit_active = not customized
        self._need_autorange = False
        if customized:
            self._capture_view_ranges(mode)
        else:
            for target_key in self._mode_target_keys(mode):
                state = self.plot_settings.state(target_key)
                state.saved_x_range = None
                state.saved_y_range = None
        self._refresh_legend_samples()

    def _open_plot_settings(self, *_args):
        mode = self._current_view_key()
        keys = self._mode_target_keys(mode)
        dialog = self.plot_settings.open_dialog(self, keys)
        if dialog is not None:
            dialog.refresh()
        return dialog

    def _autofit_plot_from_button(self, plot):
        """A-button handler: full-trace log-aware fit without manual locking."""
        mode = self._layout_mode or self._current_view_key()
        role = "secondary" if plot is self.ax_secondary else "main"
        key = f"{mode}::{role}"
        target = self.plot_settings.target(key)
        if target is None or target.plot is not plot:
            return False

        def _after(key):
            self._auto_fit_active = not self._view_is_customized(mode)
            self._need_autorange = False

        return self.plot_workspace.autofit_from_button(
            key, self._fit_plot_target, on_changed=_after
        )

    # ------------------------------------------------------- button helpers
    def _set_simulate_idle(self):
        self.simulate_button.setStyleSheet(_SIM_IDLE_STYLE)
        self.simulate_button.setText("Simulate")
        self.simulate_button.setEnabled(True)
        if self._simulate_verbose_text:
            self.simulate_button.setToolTip(md_latex(
                self._simulate_verbose_text, color=TEXT, font_px=13
            ))
        else:
            self.simulate_button.setToolTip(md_latex(
                "Run the simulation with the **current parameters**",
                font_px=13,
            ))

    def _set_simulate_running(self):
        self.simulate_button.setStyleSheet(_SIM_RUNNING_STYLE)
        self.simulate_button.setText("Stop Simulation")
        self.simulate_button.setEnabled(True)
        self.simulate_button.setToolTip(md_latex(
            "Cancel the running simulation", font_px=13
        ))

    def _clear_verbose_idle(self):
        self._simulate_verbose_text = ""
        if not self.controller.is_busy:
            self._set_simulate_idle()

    def _sync_play_button(self):
        static = self.trace is not None and self.trace.static
        if self.trace is None:
            self.play_button.setEnabled(False)
            self.play_button.setIcon(_play_icon())
            self.play_button.setToolTip(md_latex(
                "Play/pause playback (no trace loaded)", font_px=13
            ))
            return
        if static:
            self.play_button.setEnabled(False)
            self.play_button.setIcon(_play_icon())
            self.play_button.setToolTip(md_latex(
                "Static trace has a single frame", font_px=13
            ))
            return
        self.play_button.setEnabled(True)
        if self.playing:
            self.play_button.setIcon(_pause_icon())
            self.play_button.setToolTip(md_latex(
                "Pause playback", font_px=13
            ))
        else:
            self.play_button.setIcon(_play_icon())
            self.play_button.setToolTip(md_latex(
                "Play playback", font_px=13
            ))

    # -------------------------------------------------------------- actions
    def _reset_all(self):
        """Reset parameters and plugin controls (keep trace/view/zoom)."""
        before = getattr(self.plugin, "reset_before_panel", None)
        if callable(before):
            before(self)
        else:
            methods_hook = getattr(
                self.plugin, "initial_solver_methods", None
            )
            self._solver_methods = (
                dict(methods_hook()) if callable(methods_hook) else {}
            )
            self._apply_solver_choices()
        self.panel.blockSignals(True)
        try:
            self.panel.reset()
        finally:
            self.panel.blockSignals(False)
        after = getattr(self.plugin, "reset_after_panel", None)
        if callable(after):
            after(self)
        else:
            self._apply_solver_choices()
            self._update_static_controls()
        self._clear_verbose_idle()
        fallback = self._sync_view_modes()
        if fallback:
            self._set_view_key(fallback)
            self._on_view_changed()
        else:
            sync = getattr(self.plugin, "sync_view_controls", None)
            if callable(sync):
                sync(self)
        self._show_status("Parameters reset to defaults.", 4000)

    def _on_params_changed(self, *_args):
        hook = getattr(self.plugin, "on_parameters_changed", None)
        if callable(hook):
            hook(self)
        else:
            self._update_static_controls()
        self._clear_verbose_idle()
        fallback = self._sync_view_modes()
        if fallback:
            self._set_view_key(fallback)
            self._on_view_changed()
        if self.controller.is_busy:
            self._show_status(
                "Parameters changed — simulation still running "
                "(press **Stop Simulation** to cancel, then **Simulate** "
                "to run the new setup)."
            )
        else:
            self._show_status(
                "Parameters changed — press **Simulate** to run.", 5000
            )

    def _refresh_initial_curve(self):
        hook = getattr(self.plugin, "refresh_initial_curve", None)
        if callable(hook):
            hook(self)

    def _initial_feedback(self):
        hook = getattr(self.plugin, "initial_feedback", None)
        if not callable(hook):
            return None, None
        error, notice = hook(self)
        return error, notice

    # ---------------------------------------------------- presets & I/O
    def _active_transform_entry(self):
        key = self._current_view_key()
        if key in self._transform_entries:
            return self._transform_entries[key]
        return None

    def _save_preset(self):
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Save preset",
            "rheoflag_preset.json",
            "JSON preset (*.json);;All files (*)",
        )
        if not filename:
            return
        path = Path(filename)
        if path.suffix.lower() != ".json":
            path = path.with_suffix(".json")
        state_hook = getattr(self.plugin, "preset_state", None)
        state = dict(state_hook(self)) if callable(state_hook) else {}
        payload = {
            "format": "rheoflag.preset.v2",
            "params": self.panel.values(),
        }
        for key, value in state.items():
            if value is not None:
                payload[key] = value
        transform_entry = self._active_transform_entry()
        if transform_entry is not None and transform_entry.get("persistent"):
            payload["transformation_script"] = transform_entry["label"]
        try:
            with open(path, "w") as f:
                json.dump(payload, f, indent=2)
        except Exception as exc:
            QMessageBox.critical(self, "Save preset error", str(exc))
            return
        self._show_status(f"Preset saved to `{path.name}`.", 5000)

    def _load_preset(self):
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Load preset",
            "",
            "JSON preset (*.json);;All files (*)",
        )
        if not filename:
            return
        try:
            with open(filename) as f:
                payload = json.load(f)
            if not isinstance(payload, dict):
                raise ValueError("Preset JSON must contain an object.")
            fmt = payload.get("format")
            if isinstance(fmt, str) and fmt.startswith("rheoflag.inverse."):
                raise ValueError(
                    "This is a panel-specific inverse JSON file, not a "
                    "forward preset."
                )
            if not isinstance(payload.get("params"), dict):
                raise ValueError("Preset JSON must contain a 'params' object.")
        except Exception as exc:
            QMessageBox.critical(self, "Load preset error", str(exc))
            return
        self._apply_preset_payload(
            payload,
            f"Preset loaded from `{Path(filename).name}`.",
        )

    def _apply_forward_preset(self, key):
        presets_hook = getattr(self.plugin, "forward_presets", None)
        presets = {}
        if callable(presets_hook):
            try:
                presets = dict(presets_hook() or {})
            except Exception:
                presets = {}
        preset = presets.get(str(key))
        if not isinstance(preset, dict):
            self._show_status(
                f"Unknown forward preset `{key}`.", 5000
            )
            return False
        payload = dict(preset)
        label = str(payload.pop("label", key))
        return self._apply_preset_payload(
            payload,
            f"Loaded forward preset: **{label}**",
        )

    def _apply_preset_payload(self, payload, success_message):
        params = payload.get("params") if isinstance(payload, dict) else None
        if not isinstance(params, dict):
            self._show_status(
                "Preset JSON must contain a 'params' object.", 6000
            )
            return False
        params = dict(params)
        restore_hook = getattr(self.plugin, "restore_preset_state", None)
        try:
            if callable(restore_hook):
                restore_hook(self, payload, params)
            else:
                self.panel.set_values(params, emit=False)
                self._apply_solver_choices()
                self._update_static_controls()
            transform_key = None
            transform_ref = payload.get("transformation_script")
            if transform_ref:
                transform_key = self._ensure_transform_entry_for_reference(
                    transform_ref
                )
            if not callable(restore_hook):
                self._update_static_controls()
            self._on_params_changed()
            if transform_key is not None:
                self._sync_view_modes()
                self._set_view_key(transform_key)
                self._on_view_changed()
        except Exception as exc:
            error_text = str(exc).replace("`", "'")
            self._show_status(
                f"Could not apply preset: {error_text[:300]}", 8000
            )
            return False
        msg = str(success_message)
        error, notice = self._initial_feedback()
        if error:
            error_text = str(error).replace("`", "'")
            msg += f" **Initial-position error:** {error_text[:250]}"
            timeout = 8000
        elif notice:
            msg += " " + str(notice)
            timeout = 6000
        else:
            timeout = 5000
        self._show_status(msg, timeout)
        return True

    def _import_trace(self):
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Import trace",
            "",
            "Trace files (*.json *.npz);;JSON trace (*.json);;NPZ trace (*.npz);;All files (*)",
        )
        if not filename:
            return
        try:
            trace = self.plugin.decode_trace(filename)
        except Exception as exc:
            QMessageBox.critical(self, "Import trace error", str(exc))
            self._show_status(f"Trace import failed: {type(exc).__name__}", 5000)
            return
        self._set_trace(trace)
        msg = (
            f"Imported trace from `{Path(filename).name}` "
            f"({trace.time.shape[0]} point(s))."
        )
        if trace.warning:
            msg += " **Warning:** " + str(trace.warning)
            self._show_status(msg, 6000)
        else:
            self._show_status(msg, 5000)

    def _export_trace(self):
        if self.trace is None:
            return
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Export trace",
            str(getattr(self.plugin, "trace_export_name", "trace.json")),
            "JSON trace (*.json);;Compressed NPZ (*.npz);;All files (*)",
        )
        if not filename:
            return
        path = Path(filename)
        if path.suffix.lower() not in (".json", ".npz"):
            path = path.with_suffix(".json")
        try:
            self.plugin.encode_trace(self.trace, path)
        except Exception as exc:
            QMessageBox.critical(self, "Export trace error", str(exc))
            return
        self._show_status(f"Trace exported to `{path.name}`.", 5000)

    def _export_plot(self):
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Export plot PNG",
            str(getattr(self.plugin, "plot_export_name", "plot.png")),
            "PNG image (*.png);;All files (*)",
        )
        if not filename:
            return
        path = Path(filename)
        if path.suffix.lower() != ".png":
            path = path.with_suffix(".png")
        try:
            pixmap = self.graphics.grab()
            ok = pixmap.save(str(path))
            if not ok:
                raise RuntimeError("Could not write PNG image.")
        except Exception as exc:
            QMessageBox.critical(self, "Export plot error", str(exc))
            return
        self._show_status(f"Plot exported to `{path.name}`.", 5000)

    def _request_simulation(self, *_args):
        build = getattr(self.plugin, "build_request", None)
        if callable(build):
            request = build(self)
            if request is None:
                return
        else:
            return
        payload = {
            "params": dict(request.params),
            "initial_kind": request.initial_kind,
            "initial_position": None,
            "metadata": dict(request.metadata),
        }
        initial = request.initial_state
        if initial is not None:
            try:
                payload["initial_position"] = (
                    np.asarray(initial, dtype=float).ravel().tolist()
                )
            except (TypeError, ValueError):
                payload["initial_position"] = list(initial)
        self.controller.request_payload(payload)

    def _on_simulate_clicked(self, *_args):
        if self.controller.is_busy:
            self._cancel_simulation()
        else:
            self._request_simulation()

    def _cancel_simulation(self):
        if not self.controller.is_busy:
            return
        self._show_status("Cancelling simulation...")
        self.controller.cancel()

    def _on_started(self, seq):
        self._simulate_verbose_text = ""
        self._set_simulate_running()
        self._show_status(
            f"Simulating request #{seq}...  (previous result kept on screen)"
        )

    def _on_cancelled(self, seq):
        self._simulate_verbose_text = ""
        self._set_simulate_idle()
        self._show_status(
            f"Simulation #{seq} **cancelled** — previous result kept on screen.",
            5000,
        )

    def _on_failed(self, seq, message):
        self._simulate_verbose_text = ""
        self._set_simulate_idle()
        last_line = message.strip().splitlines()[-1] if message.strip() else "unknown error"
        safe_line = last_line.replace("`", "'")
        self._show_status(
            f"Simulation #{seq} **failed:** `{safe_line}`", 0
        )

    def _on_finished(self, seq, trace):
        self._set_trace(trace)
        self._simulate_verbose_text = str(
            getattr(trace, "verbose", "") or ""
        ).strip()
        self._set_simulate_idle()
        msg = (
            f"Simulation #{seq} finished in {trace.elapsed_s:.3f} s "
            f"({trace.time.shape[0]} point(s))"
        )
        if trace.warning:
            msg += " — **Warning:** " + str(trace.warning)
            self._show_status(msg, 6000)
        else:
            self._show_status(msg, 5000)

    # ------------------------------------------------------- trace handling
    def _trace_frame_count(self, trace) -> int:
        counter = getattr(trace, "frame_count", None)
        if callable(counter):
            try:
                return max(1, int(counter()))
            except Exception:
                pass
        time_arr = np.asarray(getattr(trace, "time", []), dtype=float)
        if time_arr.size:
            return max(1, int(time_arr.shape[0]))
        return 1

    def _set_trace(self, trace):
        """Install a trace (simulation result or imported file) and reset views."""
        old_mode = self._layout_mode
        if old_mode:
            self._capture_view_ranges(old_mode)
        self.trace = trace
        self._legend_corners.clear()
        self.frame = 0
        self.frame_max = max(0, self._trace_frame_count(trace) - 1)
        self._need_autorange = False
        self._auto_fit_active = False
        self._play_accumulator = 0.0
        self._last_play_time = None
        time_arr = np.asarray(getattr(trace, "time", []), dtype=float)
        self._trace_dense = time_arr.shape[0] > 300
        self._transform_results.clear()
        self.custom_result = None
        self.custom_error = None
        self._custom_curves_key = None
        self.anim_timer.stop()
        self.playing = not bool(getattr(trace, "static", False))
        self._set_warning(getattr(trace, "warning", None))
        self._simulate_verbose_text = str(
            getattr(trace, "verbose", "") or ""
        ).strip()
        if not self.controller.is_busy:
            self._set_simulate_idle()

        self.frame_slider.blockSignals(True)
        self.frame_slider.setRange(0, self.frame_max)
        self.frame_slider.setValue(0)
        self.frame_slider.blockSignals(False)
        is_static = bool(getattr(trace, "static", False))
        self.frame_slider.setEnabled(not is_static)

        self._sync_play_button()
        if not is_static and self.playing:
            self.anim_timer.start()

        prepare_trace = getattr(self.plugin, "prepare_trace", None)
        if callable(prepare_trace):
            prepare_trace(self, trace)
        else:
            self._refresh_initial_curve()
            self._refresh_trace_curves()
        fallback = self._sync_view_modes()
        if fallback:
            self._set_view_key(fallback)
        mode = self._current_view_key()
        ensure_data = getattr(self.plugin, "ensure_view_data", None)
        if callable(ensure_data):
            ensure_data(self, mode)
        self._apply_view_layout(mode, force=True)
        customized = self._prepare_plot_settings_for_view(mode)
        self._need_autorange = not customized
        self._auto_fit_active = not customized
        self._update_export_actions()
        self._render()

    def _refresh_trace_curves(self):
        hook = getattr(self.plugin, "refresh_trace_curves", None)
        if callable(hook):
            hook(self)

    # ---------------------------------------------------- loaded scripts
    def _discover_transform_scripts(self):
        for item in discover_saved_scripts("transformations"):
            path_text = str(Path(item["path"]).expanduser().resolve())
            key = f"saved:{path_text}"
            if key not in self._transform_entries:
                self._transform_entries[key] = {
                    "key": key,
                    "label": item["name"],
                    "path": path_text,
                    "persistent": True,
                    "warning": None,
                }

    def _register_transform_entry(
        self, path, label, persistent: bool, warning=None
    ):
        path_text = str(Path(path).expanduser().resolve())
        for key, entry in self._transform_entries.items():
            try:
                same_path = (
                    str(Path(entry["path"]).expanduser().resolve()) == path_text
                )
            except OSError:
                same_path = entry["path"] == path_text
            if same_path:
                entry["label"] = str(label)
                entry["path"] = path_text
                entry["persistent"] = bool(
                    persistent or entry.get("persistent")
                )
                entry["warning"] = warning
                return key
        if persistent:
            key = f"saved:{path_text}"
        else:
            self._transform_session_counter += 1
            key = f"session:{self._transform_session_counter}"
        self._transform_entries[key] = {
            "key": key,
            "label": str(label),
            "path": path_text,
            "persistent": bool(persistent),
            "warning": warning,
        }
        return key

    def _ensure_transform_entry_for_reference(self, reference):
        resolved = resolve_saved_script("transformations", reference)
        if resolved is None:
            return None
        path_text = str(Path(resolved).expanduser().resolve())
        for key, entry in self._transform_entries.items():
            try:
                if str(Path(entry["path"]).expanduser().resolve()) == path_text:
                    return key
            except OSError:
                continue
        meta = read_static_metadata(path_text)
        label = meta.get("name") or "Local Script"
        return self._register_transform_entry(
            path_text, label, persistent=True, warning=None
        )

    def _store_transform_script(self, source_path: str, metadata: dict):
        """Return ``(target_path, label, persistent, warning)`` for a load."""
        source = Path(source_path).expanduser().resolve()
        raw_name = metadata.get("name")
        name = raw_name.strip() if isinstance(raw_name, str) else ""
        save = metadata.get("save") is True
        label = name if name else "Local Script"
        warning = None

        if not save:
            return str(source), label, False, None

        if not name:
            warning = (
                "`SCRIPT_SAVE = True` requires a non-empty `SCRIPT_NAME`; "
                "loaded as **Local Script** for this session only."
            )
            return str(source), "Local Script", False, warning

        destination = destination_for_script("transformations", name)
        try:
            same_path = (
                destination.exists()
                and destination.resolve() == source
            )
        except OSError:
            same_path = False
        if same_path:
            return str(destination), label, True, None

        overwrite = False
        if destination.exists():
            try:
                same_content = (
                    destination.read_bytes() == source.read_bytes()
                )
            except OSError:
                same_content = False
            if same_content:
                return str(destination), label, True, None
            answer = QMessageBox.question(
                self,
                "Replace saved transformation script",
                (
                    f"A saved transformation script named '{name}' already "
                    f"exists at:\n{destination}\n\nReplace it?"
                ),
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                warning = (
                    f"Existing saved script `{name}` was kept; this copy was "
                    "loaded for the session only."
                )
                return str(source), label, False, warning
            overwrite = True

        try:
            target = copy_script_to_project(
                source, "transformations", name, overwrite=overwrite
            )
        except Exception as exc:
            raise RuntimeError(
                f"Could not save script into the project: {exc}"
            ) from exc
        return str(target), label, True, None

    def _load_transformation_script(self):
        hook = getattr(self.plugin, "default_script_path", None)
        default_path = hook() if callable(hook) else ""
        start_dir = str(Path(default_path).parent) if default_path else ""
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Select transformation script",
            start_dir,
            "Python files (*.py);;All files (*)",
        )
        if filename:
            self._load_transformation_file(filename)

    def _load_transformation_file(self, filename: str):
        try:
            result, metadata = run_compression_isolated_with_metadata(
                filename, self.trace
            )
        except Exception as exc:
            error_text = f"{type(exc).__name__}: {exc}".replace("`", "'")
            self._show_status(
                f"Transformation script error: {error_text[:300]}", 8000
            )
            return None

        try:
            target, label, persistent, warning = self._store_transform_script(
                filename, metadata
            )
        except Exception as exc:
            error_text = f"{type(exc).__name__}: {exc}".replace("`", "'")
            self._show_status(
                f"Transformation script error: {error_text[:300]}", 8000
            )
            return None

        key = self._register_transform_entry(
            target, label, persistent=persistent, warning=warning
        )
        if self.trace is not None:
            self._transform_results[key] = {
                "trace_id": id(self.trace),
                "result": result,
                "error": None,
            }
        self._sync_view_modes()
        self._set_view_key(key)
        self._on_view_changed()
        if warning:
            self._show_status(
                f"Transformation script loaded: **{label}**. **Warning:** "
                f"{warning}",
                8000,
            )
        elif result is not None:
            self._show_status(
                f"Transformation script loaded: **{label}** "
                f"({len(result['series'])} series).",
                5000,
            )
        else:
            self._show_status(
                f"Transformation script loaded: **{label}** "
                "(no trace loaded yet).",
                5000,
            )
        return key

    def _evaluate_transform_entry(self, key: str, announce: bool = False):
        entry = self._transform_entries.get(key)
        if entry is None:
            return None
        if self.trace is None:
            payload = {"trace_id": None, "result": None, "error": None}
            self._transform_results[key] = payload
            return payload
        cached = self._transform_results.get(key)
        if cached is not None and cached.get("trace_id") == id(self.trace):
            return cached
        try:
            result = run_compression_isolated(entry["path"], self.trace)
            payload = {
                "trace_id": id(self.trace),
                "result": result,
                "error": None,
            }
        except Exception as exc:
            payload = {
                "trace_id": id(self.trace),
                "result": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
        self._transform_results[key] = payload
        if announce and payload["error"]:
            error_text = str(payload["error"]).replace("`", "'")
            self._show_status(
                f"Transformation script error: {error_text[:300]}", 6000
            )
        return payload

    def _populate_custom_curves(self, result, mode: str):
        cache_key = (mode, id(result) if result is not None else None)
        if cache_key == self._custom_curves_key:
            return
        self._custom_curves_key = cache_key
        for curve in self.custom_curves:
            curve.setData([], [])
        if result is None:
            return
        for idx, series in enumerate(result["series"][: len(self.custom_curves)]):
            curve = self.custom_curves[idx]
            color = series.get("color", PALETTE[idx % len(PALETTE)])
            state = self.plot_settings.state(f"{mode}::main")
            curve.setPen(pg.mkPen(
                color, width=trace_line_width(state, "standard")
            ))
            x_arr, y_arr = self._downsample_xy(series["x"], series["y"])
            curve.setData(x_arr, y_arr, connect="finite")

    # -------------------------------------------------------------- playback
    def _toggle_play(self):
        if self.trace is None or self.trace.static:
            return
        self.playing = not self.playing
        self._last_play_time = None
        self._play_accumulator = 0.0
        if self.playing:
            self.anim_timer.start()
        else:
            self.anim_timer.stop()
        self._sync_play_button()
        self._update_flow_dial()

    @staticmethod
    def _format_speed(value: float) -> str:
        return f"{value:.12g}x"

    def _apply_speed_input(self, *_args):
        raw = self.speed_edit.text().strip()
        cleaned = raw[:-1].strip() if raw.lower().endswith("x") else raw
        try:
            speed = float(cleaned)
            if not math.isfinite(speed) or speed <= 0.0:
                raise ValueError
        except (TypeError, ValueError):
            self.speed_edit.setText(self._format_speed(self._play_speed))
            self._show_status(
                "Playback speed must be a positive number "
                "(e.g. 0.5x, 2x, 100x).",
                5000,
            )
            return
        self._play_speed = float(speed)
        self.speed_edit.setText(self._format_speed(self._play_speed))

    def _update_speed(self, text: str):
        self.speed_edit.setText(str(text))
        self._apply_speed_input()

    def _advance(self):
        if self.trace is None or self.trace.static or self.frame_max <= 0:
            return
        now = time.monotonic()
        if self._last_play_time is None:
            self._last_play_time = now
            return
        elapsed = min(max(now - self._last_play_time, 0.0), 0.25)
        self._last_play_time = now
        advance = elapsed * self._play_speed * 30.0
        if not math.isfinite(advance):
            advance = float(self.frame_max + 1)
        self._play_accumulator += advance
        if self._play_accumulator > 1e18:
            self._play_accumulator = 1e18
        steps = int(self._play_accumulator)
        if steps <= 0:
            return
        self._play_accumulator -= steps
        n_frames = self.frame_max + 1
        nxt = (self.frame + steps) % n_frames
        self.frame_slider.setValue(nxt)

    def _on_scrub(self, value: int):
        self.frame = int(value)
        self._render()

    def _on_view_changed(self, *_args):
        old_mode = self._layout_mode
        mode = self._current_view_key()
        if mode not in self._available_view_modes():
            fallback = self._sync_view_modes()
            if fallback:
                self._set_view_key(fallback)
        mode = self._current_view_key()
        if old_mode and old_mode != mode:
            self._capture_view_ranges(old_mode)
        ensure_data = getattr(self.plugin, "ensure_view_data", None)
        if callable(ensure_data):
            ensure_data(self, mode)
        self._apply_view_layout(mode, force=True)
        customized = self._prepare_plot_settings_for_view(mode)
        self._need_autorange = not customized
        self._auto_fit_active = not customized
        self._render()

    def _on_view_controls_changed(self, *_args):
        mode = self._current_view_key()
        self._apply_view_layout(mode, force=True)
        customized = self._prepare_plot_settings_for_view(mode)
        self._need_autorange = not customized
        self._auto_fit_active = not customized
        self._render()

    # -------------------------------------------------------------- views
    def _apply_view_layout(self, mode: str, force: bool = False):
        """Show only the active output view and delegate model rendering."""
        available = self._available_view_modes()
        if mode not in available:
            mode = self._default_view_key()
        if self._current_view_key() != mode:
            self._set_view_key(mode)
        if not force and self._layout_mode == mode:
            sync = getattr(self.plugin, "sync_view_controls", None)
            if callable(sync):
                sync(self)
            return
        self._layout_mode = mode

        is_script = mode in self._transform_entries
        self.custom_result = None
        self.custom_error = None
        if is_script:
            payload = self._evaluate_transform_entry(mode)
            if payload is not None:
                self.custom_result = payload.get("result")
                self.custom_error = payload.get("error")
            self._populate_custom_curves(self.custom_result, mode)
        else:
            self._custom_curves_key = None
            for curve in self.custom_curves:
                curve.setData([], [])

        layout_hook = getattr(self.plugin, "apply_view_layout", None)
        if callable(layout_hook):
            layout_hook(self, mode, force=force)

        n_custom = 0
        if self.custom_result is not None:
            n_custom = min(
                len(self.custom_result.get("series", [])),
                len(self.custom_curves),
            )
        for idx, curve in enumerate(self.custom_curves):
            curve.setVisible(is_script and idx < n_custom)
        self.cursor_line.setVisible(False)

    def _on_user_range_changed(self, plot=None, *_args):
        """Manual pan/zoom locks the view and disables autozoom for it."""
        mode = self._layout_mode or self._current_view_key()
        role = None
        if plot is self.ax_main:
            role = "main"
        elif plot is self.ax_secondary:
            role = "secondary"
        if role is None:
            # Backwards-compatible fallback for direct calls.
            role = "main"
            plot = self.ax_main
        key = f"{mode}::{role}"
        target = self.plot_settings.target(key)
        if target is None:
            self._auto_fit_active = False
            self._need_autorange = False
            return
        state = self.plot_settings.state(key)
        try:
            xr, yr = visible_range(target.plot, state)
        except Exception:
            xr = yr = None
        if xr is not None and yr is not None:
            state.x_auto = False
            state.y_auto = False
            state.x_min, state.x_max = float(xr[0]), float(xr[1])
            state.y_min, state.y_max = float(yr[0]), float(yr[1])
            state.saved_x_range = (float(xr[0]), float(xr[1]))
            state.saved_y_range = (float(yr[0]), float(yr[1]))
            state.customized = True
        self._capture_view_ranges(mode)
        self._auto_fit_active = False
        self._need_autorange = False
        dialog = self.plot_settings.dialog
        if dialog is not None and dialog.isVisible():
            dialog.refresh()

    def _on_viewbox_resized(self, *_args):
        """Keep auto-fit centered when the viewport size changes.

        Only runs while auto-fit is still active; a user pan/zoom, changed
        plot settings or customised view must not be overridden by a resize.
        """
        if not self._auto_fit_active or self.trace is None:
            return
        if self._view_is_customized(self._current_view_key()):
            return
        if not self.ax_main.isVisible():
            return
        try:
            self._fit_view()
        except Exception:
            pass

    @staticmethod
    def _bounds_from_series(series, log_x: bool = False,
                            log_y: bool = False):
        """Return (x_lo, x_hi, y_lo, y_hi) for finite raw xy arrays."""
        return shared_series_bounds(
            series, log_x=log_x, log_y=log_y
        )

    @classmethod
    def _data_bounds(cls, items, log_x: bool = False,
                     log_y: bool = False):
        return shared_data_bounds(items, log_x=log_x, log_y=log_y)

    def _full_view_bounds(self, mode: str, log_x: bool = False,
                          log_y: bool = False):
        """Bounds for every visible plot from the whole trace, not one frame."""
        if self.trace is None:
            return None, None
        if mode in self._transform_entries:
            items = [
                curve for curve in self.custom_curves
                if curve.isVisible()
            ]
            return self._data_bounds(
                items, log_x=log_x, log_y=log_y
            ), None
        hook = getattr(self.plugin, "view_bounds", None)
        if callable(hook):
            return hook(self, mode, log_x=log_x, log_y=log_y)
        return None, None

    @staticmethod
    def _padded_range(lo: float, hi: float, is_log: bool = False):
        """Pad raw data bounds; logarithmic padding stays in log space."""
        return shared_padded_range(lo, hi, is_log=is_log)

    def _fit_plot_target(self, key: str, state,
                         update_x: bool = True,
                         update_y: bool = True) -> bool:
        """Fit one plot target, respecting manual limits and log scales."""
        target = self.plot_settings.target(key)
        if target is None:
            return False
        mode, role = self._split_target_key(key)
        self._sync_geometry_aspect(key, state)
        geometry_hook = getattr(self.plugin, "target_geometry", None)
        if state.equal_aspect is not None:
            geometry = bool(state.equal_aspect)
        else:
            geometry = (
                role == "main"
                and bool(geometry_hook(self, key, state))
                if callable(geometry_hook) else False
            ) and not state.x_log and not state.y_log
        fixed_hook = getattr(self.plugin, "target_fixed_y", None)
        fixed_y = (
            fixed_hook(self, key, state) if callable(fixed_hook) else None
        )
        main_bounds, secondary_bounds = self._full_view_bounds(
            mode, log_x=bool(state.x_log), log_y=bool(state.y_log)
        )
        bounds = main_bounds if role == "main" else secondary_bounds
        fallback_hook = getattr(self.plugin, "target_fallback_unit", None)
        if callable(fallback_hook):
            fallback_unit = bool(fallback_hook(self, key))
        else:
            fallback_unit = role == "main"
        if bounds is None and (state.x_log or state.y_log):
            # A no-data plot (for example a one-frame secondary time axis)
            # would otherwise retain linear plot coordinates after switching
            # to a logarithmic scale.
            fallback_unit = True
        return self.plot_workspace.fit_target(
            key,
            state,
            bounds=bounds,
            geometry=geometry,
            fixed_y=fixed_y,
            fallback_unit=fallback_unit,
            update_x=update_x,
            update_y=update_y,
        )

    def _fit_bounds_to_viewbox(
        self, vb, bounds, *, geometry: bool = False, fixed_y=None,
        fallback_unit: bool = False,
    ) -> bool:
        """Legacy linear-range fit helper kept for callers/tests."""
        if bounds is None:
            if not fallback_unit:
                return False
            x_lo, x_hi, y_lo, y_hi = -1.0, 1.0, -1.0, 1.0
        else:
            x_lo, x_hi, y_lo, y_hi = bounds
        xr = self._padded_range(x_lo, x_hi)
        if fixed_y is None:
            yr = self._padded_range(y_lo, y_hi)
        else:
            yr = (float(fixed_y[0]), float(fixed_y[1]))
        if geometry:
            vw = float(vb.width())
            vh = float(vb.height())
            if vw > 1.0 and vh > 1.0:
                px_aspect = vw / vh
                x_span = xr[1] - xr[0]
                y_span = yr[1] - yr[0]
                if y_span <= 0.0:
                    y_span = 1.0
                cx = 0.5 * (xr[0] + xr[1])
                cy = 0.5 * (yr[0] + yr[1])
                if x_span / y_span < px_aspect:
                    x_span = y_span * px_aspect
                elif x_span / y_span > px_aspect:
                    y_span = x_span / px_aspect
                xr = (cx - 0.5 * x_span, cx + 0.5 * x_span)
                yr = (cy - 0.5 * y_span, cy + 0.5 * y_span)
        try:
            vb.disableAutoRange()
            vb.setRange(
                xRange=xr,
                yRange=yr,
                padding=0.0,
                update=True,
                disableAutoRange=True,
            )
        except Exception:
            return False
        return True

    def _fit_items_to_viewbox(
        self, vb, items, *, geometry: bool = False, fixed_y=None,
        fallback_unit: bool = False,
    ) -> bool:
        return self._fit_bounds_to_viewbox(
            vb,
            self._data_bounds(items),
            geometry=geometry,
            fixed_y=fixed_y,
            fallback_unit=fallback_unit,
        )

    def _fit_view(self):
        """Fit every visible plot to the whole trace (or full script output)."""
        try:
            mode = self._current_view_key()
            for key, _label in self._active_plot_target_specs(mode):
                target = self.plot_settings.target(key)
                if target is None:
                    continue
                state = self.plot_settings.state(key)
                if state.customized:
                    # Customised views never autozoom.  Explicit reset calls
                    # _fit_plot_target directly after clearing customized.
                    continue
                if key.endswith("::secondary") and not self.ax_secondary.isVisible():
                    continue
                self._fit_plot_target(key, state)
        finally:
            self._need_autorange = False

    def _update_flow_dial(self):
        """Let the model plugin update live controls (e.g. flow dial)."""
        hook = getattr(self.plugin, "update_custom_controls", None)
        if callable(hook):
            hook(self)

    def _refresh_legend_samples(self):
        _shared_refresh_legend_samples(
            self.main_legend, self.secondary_legend
        )

    def _legend_cache_key(self, mode: str):
        pca_mode = None
        if str(mode) == "PCA":
            spin = getattr(self, "pca_modes", None)
            if spin is not None:
                try:
                    pca_mode = int(spin.value())
                except Exception:
                    pca_mode = None
        return (
            str(mode),
            id(self.trace) if self.trace is not None else None,
            getattr(self, "_custom_curves_key", None),
            pca_mode,
        )

    def _legend_extra_series(self, mode: str):
        hook = getattr(self.plugin, "legend_series", None)
        if not callable(hook):
            return (), ()
        try:
            result = hook(self, mode)
        except Exception:
            return (), ()
        if isinstance(result, dict):
            return (
                tuple(result.get("main") or ()),
                tuple(result.get("secondary") or ()),
            )
        try:
            main, secondary = result
        except Exception:
            return (), ()
        return tuple(main or ()), tuple(secondary or ())

    def _position_legends(self, *_args):
        """Place each visible pyqtgraph legend in a data-free corner.

        The chosen corner is cached for the current view/trace/animation so
        playback keeps one stable legend position.
        """
        if not hasattr(self, "ax_main"):
            return
        if self.trace is None:
            return
        mode = self._layout_mode or self._current_view_key()
        cache_key = self._legend_cache_key(mode)
        main_extra, secondary_extra = self._legend_extra_series(mode)
        for role, plot, legend, extra in (
            ("main", self.ax_main, self.main_legend, main_extra),
            (
                "secondary",
                self.ax_secondary,
                self.secondary_legend,
                secondary_extra,
            ),
        ):
            if legend is None or not legend.isVisible():
                continue
            rect = plot_viewport_rect(self.graphics, plot)
            if not rect.isValid() or rect.width() < 16 or rect.height() < 16:
                continue
            corner = self._legend_corners.get((cache_key, role))
            if corner is None:
                size = pyqtgraph_legend_size(legend)
                if size[0] <= 0 or size[1] <= 0:
                    continue
                corner = auto_legend_corner(
                    plot,
                    self.graphics,
                    size,
                    extra_series=extra,
                    view_rect=rect,
                )
                self._legend_corners[(cache_key, role)] = corner
            anchor_pyqtgraph_legend(plot, legend, corner)

    # ------------------------------------------------------------ rendering
    def _render(self):
        mode = self._current_view_key()
        self._apply_view_layout(mode)
        mode = self._current_view_key()

        if self.trace is None:
            if mode in self._transform_entries:
                entry = self._transform_entries[mode]
                if self.custom_error:
                    self._set_axis_label(self.ax_main, "bottom", r"$t$")
                    self._set_axis_label(self.ax_main, "left", "value")
                    error_text = str(self.custom_error).replace("`", "'")
                    self._set_plot_title(
                        self.ax_main,
                        f"**{entry['label']} error:** `{error_text}`",
                        14,
                    )
                else:
                    self._set_axis_label(self.ax_main, "bottom", r"$t$")
                    self._set_axis_label(self.ax_main, "left", "value")
                    self._set_plot_title(
                        self.ax_main,
                        f"**{entry['label']}** — run a simulation or import "
                        "a trace first",
                        14,
                    )
            return

        trace = self.trace
        frame = min(max(self.frame, 0), self.frame_max)
        time_arr = np.asarray(getattr(trace, "time", []), dtype=float)
        time_value = float(time_arr[frame]) if time_arr.size else 0.0

        if mode in self._transform_entries:
            entry = self._transform_entries.get(mode)
            if self.custom_error:
                self._set_axis_label(self.ax_main, "bottom", r"$t$")
                self._set_axis_label(self.ax_main, "left", "value")
                error_text = str(self.custom_error).replace("`", "'")
                self._set_plot_title(
                    self.ax_main,
                    f"**Transformation script error:** `{error_text}`",
                    14,
                )
            elif self.custom_result is not None:
                result = self.custom_result
                self._set_axis_label(
                    self.ax_main, "bottom", str(result.get("xlabel", ""))
                )
                self._set_axis_label(
                    self.ax_main, "left", str(result.get("ylabel", ""))
                )
                self._set_plot_title(
                    self.ax_main, str(result.get("title", "")), 14
                )
            else:
                self._set_axis_label(self.ax_main, "bottom", r"$t$")
                self._set_axis_label(self.ax_main, "left", "value")
                label = entry["label"] if entry else "Script"
                self._set_plot_title(
                    self.ax_main,
                    f"**{label}** — no output available",
                    14,
                )
        else:
            hook = getattr(self.plugin, "render_view", None)
            if callable(hook):
                hook(self, mode, trace, frame, time_value)

        if self._need_autorange:
            self._fit_view()

        is_static = bool(getattr(trace, "static", False))
        if is_static:
            self.cursor_line.setVisible(False)
            self.time_label.setText(f"{self._t_html} = {time_value:.3g}")
        else:
            cursor_hook = getattr(self.plugin, "cursor_enabled", None)
            cursor_visible = bool(
                cursor_hook(self, mode) if callable(cursor_hook) else False
            )
            self.cursor_line.setVisible(cursor_visible)
            if cursor_visible:
                self.cursor_line.setValue(time_value)
            end_time = float(time_arr[-1]) if time_arr.size else time_value
            self.time_label.setText(
                f"{self._t_html} = {time_value:.3g} / "
                f"{end_time:.3g}"
            )
            if not self.frame_slider.isSliderDown():
                self.frame_slider.blockSignals(True)
                self.frame_slider.setValue(frame)
                self.frame_slider.blockSignals(False)

        self._update_flow_dial()
        self._refresh_legend_samples()
        self._position_legends()

    # ------------------------------------------------------------ lifecycle
    def hideEvent(self, event):
        self._paused_by_hide = bool(
            self.anim_timer.isActive()
            and self.trace is not None
            and not self.trace.static
        )
        if self._paused_by_hide:
            self.anim_timer.stop()
            self._last_play_time = None
        super().hideEvent(event)

    def showEvent(self, event):
        super().showEvent(event)
        self._update_view_mode_width()
        if (
            getattr(self, "_paused_by_hide", False)
            and self.trace is not None
            and not self.trace.static
            and self.playing
        ):
            self._last_play_time = None
            self._play_accumulator = 0.0
            self.anim_timer.start()
        self._paused_by_hide = False
        self._update_flow_dial()
        self._position_legends()
        QTimer.singleShot(0, self._position_legends)

    def closeEvent(self, event):
        self.anim_timer.stop()
        self.controller.shutdown()
        super().closeEvent(event)
