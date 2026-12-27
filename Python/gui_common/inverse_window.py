"""Generic inverse-problem GUI shell driven by an inverse model plugin."""

import inspect
import json
import math
import re
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import (
    QBuffer,
    QEvent,
    QIODevice,
    QPoint,
    QPointF,
    QRectF,
    Qt,
    QTimer,
)
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QStyledItemDelegate,
    QTabBar,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from model_api.parameter_latex import parameter_latex
from model_api.schema import ParameterSchema
from model_plugins import get_inverse_plugin

from .collapsible import CollapsibleGroupBox, install_collapsible_scroll
from .inverse_display import format_inverse_number
from .markdown_math import md_latex
from .parameter_panel import ParameterPanel
from .segmented_toggle import SegmentedToggle
from .plot_alignment import align_plot_axes
from .plot_legend import auto_legend_corner, plot_viewport_rect
from .plot_settings import (
    PlotSettingsController,
    apply_plot_trace_style,
    autofit_plot,
    data_bounds,
    default_range_handler,
    fallback_plot_range,
    make_plot_settings_button,
    padded_range,
    prune_all_nan_scatters,
    to_plot_range,
    trace_line_width,
    trace_marker_size,
)
from .theme import (
    AXIS_COLOR, SURFACE, BORDER, TEXT, MUTED, PLOT_BG,
    GREEN, RED,
    LOSS_PALETTE, PARAMETER_PALETTE, SCAN_PASS_PALETTE,
    PRIMARY_ACTION_STYLE, STOP_ACTION_STYLE, DARK_QSS,
)
from .load_menu import (
    LoadMenuButton,
    make_load_save_widget,
    make_save_button,
)
from .ui import (
    NoWheelComboBox,
    RichTextComboBox,
    RichTextHeaderView,
    RichTextItemDelegate,
    RichTextLineEdit,
    parameter_html,
    parameter_symbols_for,
    parameter_text,
    rich_label as _rich_label,
)
from .workers import BackendJobController
from inference.loss_scan import (
    DEFAULT_SCAN_POINTS,
    finite_difference_derivatives,
    normalize_scan_quantity,
    normalize_scan_spacing,
    points_for_step,
    step_for_points,
    validate_scan_bounds,
    validate_scan_points,
    validate_scan_step,
)


_RUN_IDLE_STYLE = PRIMARY_ACTION_STYLE
_RUN_BUSY_STYLE = STOP_ACTION_STYLE

_BATCH_EXACT_ROLE = int(Qt.ItemDataRole.UserRole)
_BATCH_DISPLAY_ROLE = _BATCH_EXACT_ROLE + 1
_INSPECTOR_GROUP_ROLE = int(Qt.ItemDataRole.UserRole) + 101


class _InspectorResultsDelegate(RichTextItemDelegate):
    """Rich parameter cells with plain-text pass group headers."""

    def paint(self, painter, option, index):
        if bool(index.data(_INSPECTOR_GROUP_ROLE)):
            QStyledItemDelegate.paint(self, painter, option, index)
            return
        super().paint(painter, option, index)


class _InspectorPanel(QWidget):
    """Inspector container reporting content-aware compact height hints."""

    def __init__(self):
        super().__init__()
        self._minimum_height_provider = None
        self._size_hint_height_provider = None

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        provider = self._minimum_height_provider
        if callable(provider):
            try:
                height = int(provider())
            except Exception:
                height = 0
            if height > 0:
                hint.setHeight(height)
        return hint

    def sizeHint(self):
        hint = super().sizeHint()
        provider = self._size_hint_height_provider
        if callable(provider):
            try:
                height = int(provider())
            except Exception:
                height = 0
            if height > 0:
                hint.setHeight(height)
        return hint


@lru_cache(maxsize=128)
def _inferred_legend_marker_html(color: str, square: bool) -> str:
    """Build a crisp legend icon for an inferred vertical reference line."""
    qcolor = QColor(str(color or "#FFFFFF"))
    if not qcolor.isValid():
        qcolor = QColor("#FFFFFF")
    logical = 16
    scale = 2
    image = QImage(
        logical * scale, logical * scale, QImage.Format.Format_ARGB32
    )
    image.fill(QColor(0, 0, 0, 0))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.scale(scale, scale)
    line_pen = QPen(qcolor, 1.35)
    line_pen.setStyle(Qt.PenStyle.DashLine)
    line_pen.setCapStyle(Qt.PenCapStyle.FlatCap)
    if square:
        painter.setPen(QPen(qcolor, 1.2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(QRectF(2.25, 2.25, 11.5, 11.5))
        painter.setPen(line_pen)
        painter.drawLine(QPointF(8.0, 3.6), QPointF(8.0, 12.4))
    else:
        painter.setPen(line_pen)
        painter.drawLine(QPointF(8.0, 1.5), QPointF(8.0, 14.5))
    painter.end()
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    image.save(buffer, "PNG")
    payload = bytes(buffer.data().toBase64()).decode("ascii")
    return (
        f"<img src='data:image/png;base64,{payload}' "
        "width='16' height='16' style='vertical-align:middle;'>"
    )


class InverseWindow(QMainWindow):
    """Reusable inverse-GUI shell for an :class:`InverseModelPlugin`."""

    _PLOT_PARAM_KEY = "trajectory::parameters"
    _PLOT_LOSS_KEY = "trajectory::loss"
    _INSPECTOR_MIN_HEIGHT = 120
    _INSPECTOR_MAX_HEIGHT = 620
    _INSPECTOR_DEFAULT_HEIGHT = 380
    _INSPECTOR_TREE_MIN_HEIGHT = 44
    _INSPECTOR_RAIL_HEIGHT = 32
    _INSPECTOR_NARROW_WIDTH = 1240
    _INSPECTOR_DIM_OPACITY = 0.30
    _PARAMETER_RAIL_WIDTH = 34
    _PARAMETER_MAX_WIDTH = 640
    _SECTION_FORMATS = {
        "ground_truth": "rheoflag.inverse.ground_truth.v1",
        "experimental": "rheoflag.inverse.experimental_parameters.v1",
        "inference": "rheoflag.inverse.inference_parameters.v1",
        "passes": "rheoflag.inverse.passes.v1",
    }
    _SECTION_TITLES = {
        "ground_truth": "Ground truth",
        "experimental": "Experimental parameters",
        "inference": "Inference parameters",
        "passes": "Passes",
    }
    _SECTION_HOOKS = {
        "ground_truth": "ground_truth_presets",
        "experimental": "experimental_presets",
        "inference": "inference_parameter_presets",
        "passes": "pass_presets",
        "inverse": "inverse_presets",
    }

    def __init__(self, plugin=None):
        super().__init__()
        self.plugin = plugin if plugin is not None else get_inverse_plugin()
        self._parameter_symbols = parameter_symbols_for(self.plugin)
        title = str(
            getattr(self.plugin, "display_title", "Parameter Inference")
        )
        self.setWindowTitle(title)
        self.resize(1500, 940)
        self.setMinimumSize(1100, 720)
        self.setStyleSheet(DARK_QSS)

        default_config = getattr(self.plugin, "default_config", None)
        if callable(default_config):
            self.config = default_config()
        else:
            from inference.inverse_gui.schema import InferenceConfig

            self.config = InferenceConfig()
        self._default_checkpoint = str(
            getattr(self.config, "checkpoint_str", "") or
            "./checkpoints_inverse"
        )
        self._checkpoint_str = str(
            getattr(self.config, "checkpoint_str", "") or ""
        )
        self.result = None
        self._result_rows = []
        self._result_entries = []
        self._active_result_index = -1
        self._render_legend = None
        self._active_plot_target = ""
        self._param_order = []
        self._live_buffers = {}
        self._plot_mode = "value"
        self._view_key = "steps"
        self._plugin_views = {}
        self._plugin_view_pages = {}
        self._last_view_result = None
        self._loss_scan_result = None
        self._loss_scan_syncing = False
        self._loss_scan_last_truth = None
        self._loss_scan_center_follows_truth = True
        self._loss_scan_minimum_text = None
        self._loss_scan_minimum_result = None
        self._loss_scan_minimum_generation = 0
        self._loss_scan_logged_minima = set()
        self._legend_corners = {}
        self._live_mode = False
        self._result_param_keys = []
        self._result_tree_items = {}
        self._inspector_requested_open = False
        self._inspector_pending_open = False
        self._inspector_effective_open = False
        self._inspector_height = self._INSPECTOR_DEFAULT_HEIGHT
        self._inspector_user_sized = False
        self._inspector_log_unread = False
        self._inspector_layout_syncing = False
        self._inspector_tree_syncing = False
        self._inspector_selection_syncing = False
        self._parameter_collapsed = False
        self._parameter_width = None
        self._parameter_min_width = 340
        self._parameter_max_width = self._PARAMETER_MAX_WIDTH
        self._parameter_layout_syncing = False
        self._optimizer_panel = None
        self.opt_panel = None
        self.optimizer_panel = None
        self._optimizer_panel_optimizer = ""
        self._optimizer_panel_method = None
        self._optimizer_panel_syncing = False
        self._optimizer_values_cache = {}
        self._optimizer_local_cache = {}

        self.controller = BackendJobController(
            str(self.plugin.backend_entry), self
        )
        self.controller.started.connect(self._on_started)
        self.controller.finished.connect(self._on_finished)
        self.controller.failed.connect(self._on_failed)
        self.controller.cancelled.connect(self._on_cancelled)
        self.controller.progress.connect(self._on_progress)
        self.controller.live.connect(self._on_live)

        scan_entry = str(
            getattr(self.plugin, "loss_scan_backend_entry", "") or ""
        )
        self.scan_controller = BackendJobController(scan_entry, self)
        self.scan_controller.started.connect(self._on_loss_scan_started)
        self.scan_controller.finished.connect(self._on_loss_scan_finished)
        self.scan_controller.failed.connect(self._on_loss_scan_failed)
        self.scan_controller.cancelled.connect(
            self._on_loss_scan_cancelled
        )
        self.scan_controller.progress.connect(self._on_loss_scan_progress)

        self._aligning_plot_axes = False
        self._plot_axis_align_timer = QTimer(self)
        self._plot_axis_align_timer.setSingleShot(True)
        self._plot_axis_align_timer.setInterval(0)
        self._plot_axis_align_timer.timeout.connect(
            self._align_shared_plot_axes
        )

        self._build_ui()
        self._connect_controls()
        # Initialise panel values, passes, grid and ground-truth state.
        self._apply_config_to_ui(self.config)
        self._refresh_view_availability()
        self._sync_plot_view()
        self._set_run_idle()

    # ------------------------------------------------------------------ UI
    def _preset_catalog(self, section):
        hook = getattr(self.plugin, self._SECTION_HOOKS[section], None)
        raw = {}
        if callable(hook):
            try:
                raw = hook() or {}
            except Exception:
                raw = {}
        if not isinstance(raw, dict):
            return {}
        if section == "passes":
            return {
                str(key): [
                    dict(spec) for spec in (value or [])
                    if isinstance(spec, dict)
                ]
                for key, value in raw.items()
            }
        return {
            str(key): dict(value or {})
            for key, value in raw.items()
            if isinstance(value, dict)
        }

    def _preset_menu_items(self, section):
        catalog = self._preset_catalog(section)
        if section == "passes":
            hook = getattr(self.plugin, "pass_preset_options", None)
            options = []
            if callable(hook):
                try:
                    options = list(hook() or ())
                except Exception:
                    options = []
            items = [
                (str(label), str(key))
                for label, key in options
                if key is not None and str(key) in catalog
            ]
            if items:
                return items
            return [
                (str(key).replace("_", " ").title(), str(key))
                for key in catalog
            ]
        return [
            (str(preset.get("label", key)), str(key))
            for key, preset in catalog.items()
        ]

    def _make_section_header_controls(self, section, tooltip):
        title = self._SECTION_TITLES[section]
        load_button = LoadMenuButton(
            self, tooltip=md_latex(tooltip, font_px=12)
        )
        actions = {}
        for label, key in self._preset_menu_items(section):
            actions[key] = load_button.add_item(
                label,
                lambda k=key, s=section: self._apply_section_preset(s, k),
            )
        load_button.add_browse(
            lambda s=section: self._browse_section_preset(s)
        )
        save_button = make_save_button(
            self,
            tooltip=md_latex(
                f"Save the current {title.lower()} to a JSON file.",
                font_px=12,
            ),
        )
        save_button.clicked.connect(
            lambda _checked=False, s=section:
            self._save_section_preset(s)
        )
        widget = make_load_save_widget(load_button, save_button)
        return widget, load_button, save_button, actions

    def _build_ui(self):
        pg.setConfigOptions(antialias=True, background=PLOT_BG, foreground=TEXT)
        specs_hook = getattr(self.plugin, "result_view_specs", None)
        raw_specs = specs_hook() if callable(specs_hook) else ()
        self._result_specs = [dict(spec) for spec in (raw_specs or ())]
        if not self._result_specs:
            self._result_specs = [
                {
                    "key": "inference_results",
                    "label": "Results",
                    "plot": "main",
                    "title": "Inference results",
                },
                {
                    "key": "trajectory",
                    "label": "Trajectory",
                    "plot": "trajectory",
                    "title": "Loss vs global step",
                },
            ]
        filter_hook = getattr(self.plugin, "pass_filter_options", None)
        if callable(filter_hook):
            self._pass_filter_options = [
                (str(key), str(label))
                for key, label in (filter_hook() or ())
            ]
        else:
            self._pass_filter_options = [("all", "all data")]

        left = QWidget()
        left.setObjectName("parameterPanel")
        left.setMinimumWidth(340)
        self.left_panel = left
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(4, 4, 4, 4)
        left_layout.setSpacing(4)

        # ---------- Parameter panel header / collapse ----------
        parameter_header = QHBoxLayout()
        parameter_header.setContentsMargins(0, 0, 0, 0)
        parameter_header.setSpacing(4)
        self.parameter_title = QLabel("Parameters")
        self.parameter_title.setObjectName("parameterTitle")
        parameter_header.addWidget(self.parameter_title, 1)
        self.parameter_collapse_button = QPushButton("\u2039")
        self.parameter_collapse_button.setObjectName(
            "parameterToggleButton"
        )
        self.parameter_collapse_button.setFixedSize(24, 24)
        self.parameter_collapse_button.setToolTip(
            "Collapse parameters panel"
        )
        self.parameter_collapse_button.setCursor(
            Qt.CursorShape.PointingHandCursor
        )
        parameter_header.addWidget(
            self.parameter_collapse_button, 0
        )
        left_layout.addLayout(parameter_header)

        # ---------- Pinned Run / Stop action ----------
        self.run_button = QPushButton("Run inference")
        self.run_button.setMinimumHeight(44)
        self.run_button.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.run_button.setStyleSheet(_RUN_IDLE_STYLE)
        left_layout.addWidget(self.run_button, 0)

        # ---------- Scrollable setup body ----------
        self.left_scroll = QScrollArea()
        self.left_scroll.setWidgetResizable(True)
        self.left_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self.left_content = QWidget()
        body = QVBoxLayout(self.left_content)
        body.setContentsMargins(1, 1, 1, 1)
        body.setSpacing(4)

        # Two setup modes keep the scrolling form short: experiment inputs
        # live on one page and inference settings on the other.
        self.experiment_setup_page = QWidget()
        experiment_page_layout = QVBoxLayout(self.experiment_setup_page)
        experiment_page_layout.setContentsMargins(0, 0, 0, 0)
        experiment_page_layout.setSpacing(4)
        self.inference_setup_page = QWidget()
        inference_page_layout = QVBoxLayout(self.inference_setup_page)
        inference_page_layout.setContentsMargins(0, 0, 0, 0)
        inference_page_layout.setSpacing(4)
        body.addWidget(self.experiment_setup_page, 0)
        body.addWidget(self.inference_setup_page, 0)

        # ---------- Ground truth ----------
        gt_box = CollapsibleGroupBox("Ground truth")
        self.gt_box = gt_box
        self.ground_truth_box = gt_box
        gt_layout = gt_box.content_layout()
        gt_layout.setContentsMargins(0, 0, 0, 0)
        gt_layout.setSpacing(4)

        # Ground-truth presets and file I/O in the panel header.
        (
            gt_header,
            self.gt_preset_button,
            self.gt_save_button,
            self.gt_preset_actions,
        ) = self._make_section_header_controls(
            "ground_truth",
            "Load a built-in ground-truth preset or a ground-truth JSON "
            "file, or save the current ground-truth values.",
        )
        self.gt_preset_menu = self.gt_preset_button.menu()
        gt_box.set_header_widget(gt_header)

        factories_hook = getattr(self.plugin, "widget_factories", None)
        widget_factories = (
            factories_hook() if callable(factories_hook) else {}
        )
        self.true_panel = ParameterPanel(
            self.plugin.true_panel_schema,
            widget_factories=widget_factories,
            compact=True,
            value_formatter=format_inverse_number,
        )
        configure_true_panel = getattr(
            self.plugin, "configure_true_panel", None
        )
        if callable(configure_true_panel):
            configure_true_panel(self, self.true_panel)
        self.true_panel.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        self.true_panel.setToolTip(
            "These values define the synthetic ground truth's internal "
            "parameters and initial condition. External and simulation "
            "conditions are set in the batch editors below."
        )
        # No nested scroll area: the outer left scroll shows the full panel.
        gt_layout.addWidget(self.true_panel)
        experiment_page_layout.addWidget(gt_box, 0)

        # ---------- Experimental parameters ----------
        self.experimental_box = CollapsibleGroupBox("Experimental Parameters")
        (
            experimental_header,
            self.experimental_load_button,
            self.experimental_save_button,
            self.experimental_preset_actions,
        ) = self._make_section_header_controls(
            "experimental",
            "Load an experimental preset or JSON file for the external and "
            "simulation batches and their combination mode, or save the "
            "current batch settings.",
        )
        self.experimental_box.set_header_widget(experimental_header)
        experimental_layout = self.experimental_box.content_layout()
        experimental_layout.setContentsMargins(0, 0, 0, 0)
        experimental_layout.setSpacing(4)

        # Batch external parameters
        self._ext_grid_specs = self._external_batch_specs()
        self._sim_grid_specs = self._simulation_batch_specs()
        self.ext_batch_box = self._build_batch_box(
            "ext", "Batch external parameters", self._ext_grid_specs
        )
        self.ext_grid_box = self.ext_batch_box
        experimental_layout.addWidget(self.ext_batch_box, 0)

        # Batch simulation parameters
        self.sim_batch_box = self._build_batch_box(
            "sim", "Batch simulation parameters", self._sim_grid_specs
        )
        experimental_layout.addWidget(self.sim_batch_box, 0)

        # External + simulation combination
        self.combine_box = QGroupBox("External-Simulation combination")
        combine_layout = QVBoxLayout(self.combine_box)
        combine_layout.setContentsMargins(6, 4, 6, 4)
        combine_layout.setSpacing(4)
        self.combine_toggle = SegmentedToggle(
            "Product",
            "1-to-1",
            left_value="cross_product",
            right_value="one_to_one",
        )
        self.combine_toggle.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.combine_toggle.set_left_tooltip(
            "Combine every external condition with every simulation batch "
            "row (n_ext × n_sim traces)."
        )
        self.combine_toggle.set_right_tooltip(
            "Pair each external condition with one simulation batch row "
            "(counts must match)."
        )
        self.combine_toggle.setToolTip(md_latex(
            "Choose how the external batch and simulation batch are paired.",
            font_px=12,
        ))
        combine_layout.addWidget(self.combine_toggle)
        self.combine_mode_toggle = self.combine_toggle
        self.combine_summary = QLabel("")
        self.combine_summary.setTextFormat(Qt.TextFormat.RichText)
        self.combine_summary.setWordWrap(True)
        combine_layout.addWidget(self.combine_summary)
        experimental_layout.addWidget(self.combine_box, 0)
        if not (self._ext_grid_specs or self._sim_grid_specs):
            self.experimental_box.setVisible(False)
        experiment_page_layout.addWidget(self.experimental_box, 0)

        # ---------- Inference parameters ----------
        self.inference_box = CollapsibleGroupBox("Inference Parameters")
        (
            inference_header,
            self.inference_load_button,
            self.inference_save_button,
            self.inference_preset_actions,
        ) = self._make_section_header_controls(
            "inference",
            "Load an inference-parameter preset (passes, optimizer and "
            "Hessian settings) or save the current settings to JSON.",
        )
        self.inference_box.set_header_widget(inference_header)
        inference_layout = self.inference_box.content_layout()
        inference_layout.setContentsMargins(0, 0, 0, 0)
        inference_layout.setSpacing(4)

        # Passes
        self.pass_box = CollapsibleGroupBox("Passes")
        pass_box = self.pass_box
        (
            pass_header,
            self.pass_load_button,
            self.pass_save_button,
            self.pass_preset_actions,
        ) = self._make_section_header_controls(
            "passes",
            "Load a named inference-pass preset into the editable table "
            "or save the current passes to JSON.",
        )
        pass_box.set_header_widget(pass_header)
        pass_layout = pass_box.content_layout()
        pass_layout.setContentsMargins(0, 0, 0, 0)
        pass_layout.setSpacing(4)

        self.passes_table = QTableWidget(5, 0)
        self.passes_table.setVerticalHeader(RichTextHeaderView(
            Qt.Orientation.Vertical,
            self.passes_table,
            symbols=self._parameter_symbols,
        ))
        self.passes_table.setVerticalHeaderLabels([
            r"$\mathrm{Name}$",
            r"$\mathrm{Infer}$",
            r"$\mathrm{Filter}$",
            r"$\mathrm{Guess}$",
            r"$\mathrm{Fixed}$",
        ])
        self.passes_table.horizontalHeader().setVisible(False)
        self.passes_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.passes_table.verticalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Fixed
        )
        self.passes_table.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.passes_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectItems
        )
        self.passes_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        pass_layout.addWidget(self.passes_table)

        mod_row = QHBoxLayout()
        self.btn_add_pass = QPushButton("+ Add pass")
        self.btn_rem_pass = QPushButton("– Remove selected")
        self.btn_add_pass.setMinimumHeight(28)
        self.btn_rem_pass.setMinimumHeight(28)
        mod_row.addWidget(self.btn_add_pass)
        mod_row.addWidget(self.btn_rem_pass)
        mod_row.addStretch(1)
        pass_layout.addLayout(mod_row)
        self.pass_box.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self._fit_passes_table_height()
        inference_layout.addWidget(pass_box, 0)

        # Optimizer
        self.opt_box = CollapsibleGroupBox("Optimizer")
        opt_box = self.opt_box
        opt_layout = opt_box.content_layout()
        opt_layout.setContentsMargins(0, 0, 0, 0)
        opt_layout.setSpacing(2)
        self.opt_combo = NoWheelComboBox()
        self.opt_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.opt_combo.setMinimumContentsLength(10)
        self.opt_combo.setStyleSheet("font-size: 11px;")
        optimizer_hook = getattr(self.plugin, "optimizer_options", None)
        if callable(optimizer_hook):
            optimizer_options = [str(o) for o in optimizer_hook()]
        else:
            default_optimizer = str(
                getattr(self.config, "optimizer", "") or
                "basinhopping_optimizer"
            )
            optimizer_options = [default_optimizer]
        if not optimizer_options:
            optimizer_options = ["basinhopping_optimizer"]
        optimizer_labels = self._optimizer_labels()
        for option in optimizer_options:
            self.opt_combo.addItem(
                optimizer_labels.get(option, option), option
            )
        configured_optimizer = str(
            getattr(self.config, "optimizer", "") or ""
        )
        if configured_optimizer:
            self._select_optimizer(configured_optimizer)
        self._fit_optimizer_combo()

        self.compute_hess_cb = QCheckBox("Compute final hessian")
        self.compute_hess_cb.setStyleSheet("font-size: 11px;")
        self.compute_hess_cb.setChecked(
            bool(getattr(self.config, "compute_hessian", True))
        )
        self.compute_hess_cb.setToolTip(
            "When off, only the optimizer-provided inverse Hessian is used "
            "(quasi-Newton). When on, a numerical Hessian is computed at the "
            "final optimum."
        )
        opt_box.set_header_widget(self.opt_combo)
        opt_layout.addWidget(self.compute_hess_cb)
        self.opt_layout = opt_layout
        inference_layout.addWidget(opt_box, 0)

        inference_page_layout.addWidget(self.inference_box, 0)
        body.addStretch(1)
        self.left_scroll.setWidget(self.left_content)
        install_collapsible_scroll(
            self.left_scroll, self.left_content, self.left_content
        )
        self.inference_setup_page.setVisible(False)
        left_layout.addWidget(self.left_scroll, 1)

        # ---------- Setup mode selector ----------
        self.setup_mode_toggle = SegmentedToggle(
            "Experiment",
            "Inference",
            left_value="experiment",
            right_value="inference",
        )
        self.setup_mode_toggle.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.setup_mode_toggle.set_left_tooltip(md_latex(
            "Set up the synthetic ground truth and the experimental "
            "conditions.",
            font_px=12,
        ))
        self.setup_mode_toggle.set_right_tooltip(md_latex(
            "Configure inference passes, optimizer and Hessian settings.",
            font_px=12,
        ))
        left_layout.addWidget(self.setup_mode_toggle, 0)

        # ---------- Footer preset / reset actions ----------
        actions_row = QHBoxLayout()
        actions_row.setSpacing(4)
        self.reset_button = QPushButton("Reset")
        self.btn_save_preset = QPushButton("Save")
        self.btn_load_preset = LoadMenuButton(
            self,
            tooltip=md_latex(
                "Load a built-in full inverse preset or a saved inverse "
                "JSON preset.",
                font_px=13,
            ),
        )
        self.btn_load_preset.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.btn_load_preset.setMinimumWidth(0)
        self.btn_load_preset.setMaximumWidth(16777215)
        self.btn_load_preset.setMinimumHeight(28)
        self.btn_load_preset.clear_items()
        for preset_key, preset in self._preset_catalog("inverse").items():
            label = str(preset.get("label", preset_key))
            self.btn_load_preset.add_item(
                label,
                lambda k=str(preset_key): self._apply_inverse_preset(k),
            )
        self.btn_load_preset.add_browse(self._load_preset)
        self.btn_load_preset_menu = self.btn_load_preset.menu()
        # Legacy names retained for callers that used the old labels.
        self.btn_save_cfg = self.btn_save_preset
        self.btn_load_cfg = self.btn_load_preset
        self.reset_button.setMinimumHeight(28)
        self.btn_save_preset.setMinimumHeight(28)
        actions_row.addWidget(self.reset_button, 1)
        actions_row.addWidget(self.btn_save_preset, 1)
        actions_row.addWidget(self.btn_load_preset, 1)
        self.reset_button.setToolTip(md_latex(
            "Reset parameter values, initial condition, "
            "passes, batch settings and optimizer settings to model "
            "defaults. Current result plots are kept.",
            font_px=13,
        ))
        self.btn_save_preset.setToolTip(md_latex(
            "Save the full inverse setup to a JSON preset",
            font_px=13,
        ))
        left_layout.addLayout(actions_row)

        # Collapsed parameters rail shown in place of the setup panel.
        self.parameter_rail = QWidget()
        self.parameter_rail.setObjectName("parameterRail")
        self.parameter_rail.setFixedWidth(self._PARAMETER_RAIL_WIDTH)
        parameter_rail_layout = QVBoxLayout(self.parameter_rail)
        parameter_rail_layout.setContentsMargins(2, 5, 2, 5)
        parameter_rail_layout.setSpacing(4)
        self.parameter_rail_button = QPushButton(
            "\u203a\n" + "\n".join("Parameters")
        )
        self.parameter_rail_button.setObjectName("parameterRailButton")
        self.parameter_rail_button.setFlat(True)
        self.parameter_rail_button.setCursor(
            Qt.CursorShape.PointingHandCursor
        )
        self.parameter_rail_button.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.parameter_rail_button.setToolTip(
            "Expand parameters panel"
        )
        parameter_rail_layout.addWidget(self.parameter_rail_button, 1)
        self.parameter_rail.setVisible(False)

        self.parameter_host = QWidget()
        self.parameter_host.setObjectName("parameterHost")
        parameter_host_layout = QHBoxLayout(self.parameter_host)
        parameter_host_layout.setContentsMargins(0, 0, 0, 0)
        parameter_host_layout.setSpacing(0)
        parameter_host_layout.addWidget(left, 1)
        parameter_host_layout.addWidget(self.parameter_rail, 0)

        # ---------- Right panel ----------
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(6, 6, 6, 6)
        right_layout.setSpacing(4)

        plot_container = QWidget()
        plot_container_layout = QVBoxLayout(plot_container)
        plot_container_layout.setContentsMargins(0, 0, 0, 0)
        plot_container_layout.setSpacing(4)

        plot_controls = QHBoxLayout()
        plot_controls.setContentsMargins(0, 0, 0, 0)
        plot_controls.setSpacing(6)
        self.view_tabs = QTabBar()
        self.view_tabs.setObjectName("analysisTabs")
        self.view_tabs.setExpanding(False)
        self.view_tabs.setDrawBase(False)
        self.view_tabs.setSizePolicy(
            QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed
        )
        self.view_tabs.setToolTip(md_latex(
            "Choose what is drawn in the inverse plotting area. Model "
            "plugins can add additional views.",
            font_px=13,
        ))
        plot_controls.addWidget(self.view_tabs)
        plot_controls.addStretch(1)
        plot_container_layout.addLayout(plot_controls)

        # Persistent analysis context row: shared view summary plus the
        # current view's focused controls (Value/Error toggle or pass picker).
        self.view_context_bar = QWidget()
        self.view_context_bar.setObjectName("viewContextBar")
        self.view_context_layout = QHBoxLayout(self.view_context_bar)
        self.view_context_layout.setContentsMargins(0, 0, 0, 0)
        self.view_context_layout.setSpacing(8)
        self.view_context_label = QLabel("")
        self.view_context_label.setTextFormat(Qt.TextFormat.RichText)
        self.view_context_layout.addWidget(self.view_context_label, 0)
        self.view_context_layout.addStretch(1)
        self._active_context_widget = None
        plot_container_layout.addWidget(self.view_context_bar)

        # Inference-steps view: retain the shared-x parameter/error and loss
        # subplots; the Value/Error toggle lives in the context row above.
        self.steps_page = QWidget()
        steps_layout = QVBoxLayout(self.steps_page)
        steps_layout.setContentsMargins(0, 0, 0, 0)
        steps_layout.setSpacing(4)

        self.plot_mode_toggle = SegmentedToggle(
            "Value",
            "Error",
            left_value="value",
            right_value="error",
        )
        self.plot_mode_toggle.set_left_tooltip(
            "Show inferred parameter values along optimizer steps."
        )
        self.plot_mode_toggle.set_right_tooltip(
            "Show stepwise relative error against the true values."
        )
        self.plot_mode_toggle.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
        )

        self.plot_widget = pg.GraphicsLayoutWidget()
        self.plot_widget.setBackground(PLOT_BG)
        self.value_plot = self.plot_widget.addPlot(row=0, col=0)
        self.loss_plot = self.plot_widget.addPlot(row=1, col=0)
        self._syncing_trajectory_x = False
        self._wire_trajectory_x_sync()
        for plot in (self.value_plot, self.loss_plot):
            plot.setTitle("")
        self.value_plot.getAxis("bottom").setStyle(showValues=False)
        self._set_axis_label(self.value_plot, "bottom", "")
        self._set_axis_label(self.loss_plot, "bottom", "optimizer step")
        self._set_axis_label(self.loss_plot, "left", "loss")
        self._add_zero_loss_line()
        self._set_value_plot_label("value")
        self.ax = self.value_plot
        self.traj_ax = self.loss_plot
        steps_layout.addWidget(self.plot_widget, 1)

        # Loss-landscape view: scan controls live beside the scan plot and
        # selected-parameter optimizer trajectories.
        self.landscape_page = QWidget()
        landscape_layout = QVBoxLayout(self.landscape_page)
        landscape_layout.setContentsMargins(0, 0, 0, 0)
        landscape_layout.setSpacing(4)
        self.loss_scan_box = self._build_loss_scan_box()
        landscape_layout.addWidget(self.loss_scan_box, 0)
        self.loss_scan_widget = pg.GraphicsLayoutWidget()
        self.loss_scan_widget.setBackground(PLOT_BG)
        self.loss_scan_plot = self.loss_scan_widget.addPlot(row=0, col=0)
        self.loss_scan_plot.setTitle("")
        for axis_name in ("left", "bottom"):
            self.loss_scan_plot.getAxis(axis_name).enableAutoSIPrefix(False)
        self._set_axis_label(self.loss_scan_plot, "bottom", "parameter")
        self._set_axis_label(self.loss_scan_plot, "left", "loss")
        landscape_layout.addWidget(self.loss_scan_widget, 1)

        self.plot_stack = QStackedWidget()
        self.plot_stack.addWidget(self.steps_page)
        self.plot_stack.addWidget(self.landscape_page)
        self.plot_stack.setCurrentWidget(self.steps_page)
        plot_container_layout.addWidget(self.plot_stack, 1)
        self._populate_view_tabs()

        self.parameter_legend_label = self._make_plot_legend_label(
            self.plot_widget.viewport()
        )
        self.loss_legend_label = self._make_plot_legend_label(
            self.plot_widget.viewport()
        )
        self.loss_scan_legend_label = self._make_plot_legend_label(
            self.loss_scan_widget.viewport()
        )
        self.loss_scan_legend_label.setVisible(False)
        self._legend_views = (
            self.plot_widget.viewport(),
            self.loss_scan_widget.viewport(),
        )
        for view in self._legend_views:
            view.installEventFilter(self)
        for plot in (
            self.value_plot,
            self.loss_plot,
            self.loss_scan_plot,
        ):
            plot.vb.sigResized.connect(self._position_legends)
            plot.vb.sigResized.connect(self._schedule_plot_axis_alignment)
            plot.vb.sigRangeChanged.connect(
                self._schedule_plot_axis_alignment
            )
        self.loss_scan_plot.vb.sigRangeChanged.connect(
            lambda *args: self._position_legends()
        )

        self.inspector_host = self._build_inspector()
        self.inspector_splitter = QSplitter(Qt.Orientation.Vertical)
        self.inspector_splitter.setHandleWidth(8)
        self.inspector_splitter.setChildrenCollapsible(False)
        self.inspector_splitter.addWidget(plot_container)
        self.inspector_splitter.addWidget(self.inspector_host)
        self.inspector_splitter.setStretchFactor(0, 1)
        self.inspector_splitter.setStretchFactor(1, 0)
        self.inspector_splitter.splitterMoved.connect(
            self._on_inspector_splitter_moved
        )
        right_layout.addWidget(self.inspector_splitter, 1)
        self._set_inspector_effective_open(False)
        self.plot_settings = PlotSettingsController(
            self,
            axis_color=AXIS_COLOR,
            dialog_title="Plot settings",
            number_formatter=format_inverse_number,
            range_handler=self._handle_plot_range,
        )
        self.plot_settings.changed.connect(
            self._on_plot_settings_changed
        )
        self._result_view_keys = [
            self._PLOT_PARAM_KEY, self._PLOT_LOSS_KEY,
        ]
        self._main_target_key = self._PLOT_PARAM_KEY
        self._trajectory_target_key = self._PLOT_LOSS_KEY
        self._active_plot_target = self._PLOT_PARAM_KEY
        self.plot_settings_button = make_plot_settings_button(
            plot_container, color=TEXT
        )
        self.plot_settings_button.clicked.connect(
            self._open_plot_settings
        )
        plot_controls.addWidget(self.plot_settings_button)
        for key, label, plot in (
            (
                self._PLOT_PARAM_KEY,
                "Inferred parameters",
                self.value_plot,
            ),
            (self._PLOT_LOSS_KEY, "Loss", self.loss_plot),
        ):
            self.plot_settings.register_target(key, label, plot)
            self.plot_settings.prepare(key)
            self._wire_auto_button(plot, key)

        right.setMinimumWidth(480)
        self.right_panel = right
        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_splitter.setHandleWidth(8)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.addWidget(self.parameter_host)
        self.main_splitter.addWidget(right)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.splitterMoved.connect(
            self._on_main_splitter_moved
        )

        # Compact in-app header row with transient status/notice text. The
        # native OS title bar stays, while inference summaries live beside
        # the title instead of in a bottom status bar.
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

        header = QWidget()
        header.setObjectName("appHeader")
        header.setFixedHeight(32)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(10, 0, 10, 0)
        header_layout.setSpacing(6)
        title_label = QLabel(str(
            getattr(self.plugin, "display_title", "Parameter Inference")
        ))
        title_label.setObjectName("appTitle")
        subtitle_text = str(getattr(self.plugin, "display_subtitle", "") or "")
        subtitle_label = QLabel(subtitle_text)
        subtitle_label.setObjectName("appSubtitle")
        if not subtitle_text:
            subtitle_label.setVisible(False)
        header_layout.addWidget(title_label)
        header_layout.addWidget(subtitle_label)
        header_layout.addWidget(self.banner_widget, 1)

        # Keep the main splitter as the central widget and put the compact
        # header in the main window's top menu area.
        self.app_header = header
        self.setMenuWidget(header)
        self.setCentralWidget(self.main_splitter)

        self.left_scroll.verticalScrollBar().ensurePolished()
        left_margins = left_layout.contentsMargins()
        content_width = max(
            int(self.left_content.minimumSizeHint().width()),
            int(self.true_panel.preferred_width()),
        )
        scroll_chrome = (
            self.left_scroll.frameWidth() * 2
            + self.left_scroll.verticalScrollBar().sizeHint().width()
            + left_margins.left() + left_margins.right()
        )
        required_left_width = content_width + scroll_chrome
        left_panel_width = max(428, int(required_left_width))
        left_min_width = max(340, int(required_left_width))
        left.setMinimumWidth(left_min_width)
        self._parameter_min_width = left_min_width
        self._parameter_max_width = max(
            left_min_width, self._PARAMETER_MAX_WIDTH
        )
        self._parameter_width = left_panel_width
        self.left_scroll.setMinimumWidth(
            max(340, left_panel_width - left_margins.left()
                - left_margins.right())
        )
        self._update_parameter_splitter_handle()
        self.main_splitter.setSizes([
            left_panel_width, max(480, 1500 - left_panel_width)
        ])

    def _build_inspector(self):
        """Build the collapsible bottom Inspector panel and rail."""
        self.inspector_panel = _InspectorPanel()
        self.inspector_panel.setObjectName("inspectorPanel")
        self.inspector_panel.setMinimumWidth(0)
        panel_layout = QVBoxLayout(self.inspector_panel)
        panel_layout.setContentsMargins(6, 6, 6, 6)
        panel_layout.setSpacing(6)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(4)
        self.inspector_title = QLabel("Inspector")
        self.inspector_title.setObjectName("inspectorTitle")
        header.addWidget(self.inspector_title, 0)
        header.addStretch(1)
        self.inspector_header_tabs = QTabBar()
        self.inspector_header_tabs.setObjectName("inspectorHeaderTabs")
        self.inspector_header_tabs.setDrawBase(False)
        self.inspector_header_tabs.setExpanding(False)
        self.inspector_header_tabs.setUsesScrollButtons(False)
        self.inspector_header_tabs.addTab("Results")
        self.inspector_header_tabs.addTab("Log")
        header.addWidget(
            self.inspector_header_tabs, 0,
            Qt.AlignmentFlag.AlignVCenter,
        )
        self.inspector_collapse_button = QPushButton("\u25be")
        self.inspector_collapse_button.setObjectName("inspectorToggleButton")
        self.inspector_collapse_button.setFixedSize(24, 24)
        self.inspector_collapse_button.setToolTip("Collapse Inspector")
        self.inspector_collapse_button.setCursor(
            Qt.CursorShape.PointingHandCursor
        )
        header.addWidget(self.inspector_collapse_button, 0)
        panel_layout.addLayout(header)

        self.inspector_tabs = QTabWidget()
        self.inspector_tabs.setObjectName("inspectorTabs")
        self.inspector_tabs.setMinimumWidth(0)
        self.inspector_tabs.setDocumentMode(True)
        self.inspector_tabs.tabBar().hide()

        results_page = QWidget()
        results_page.setObjectName("inspectorResultsPage")
        results_layout = QVBoxLayout(results_page)
        results_layout.setContentsMargins(4, 6, 4, 4)
        results_layout.setSpacing(6)

        self.inspector_detail_card = QWidget()
        self.inspector_detail_card.setObjectName("inspectorDetailCard")
        card_layout = QHBoxLayout(self.inspector_detail_card)
        card_layout.setContentsMargins(8, 6, 8, 6)
        card_layout.setSpacing(12)

        detail_identity = QVBoxLayout()
        detail_identity.setContentsMargins(0, 0, 0, 0)
        detail_identity.setSpacing(2)
        self.inspector_detail_name = QLabel("No parameter selected")
        self.inspector_detail_name.setObjectName("inspectorDetailName")
        self.inspector_detail_name.setTextFormat(Qt.TextFormat.RichText)
        self.inspector_detail_name.setWordWrap(True)
        detail_identity.addWidget(self.inspector_detail_name)
        self.inspector_detail_pass = QLabel("")
        self.inspector_detail_pass.setObjectName("inspectorDetailPass")
        self.inspector_detail_pass.setWordWrap(True)
        detail_identity.addWidget(self.inspector_detail_pass)
        detail_identity.addStretch(1)
        card_layout.addLayout(detail_identity, 1)

        detail_grid = QGridLayout()
        detail_grid.setContentsMargins(0, 0, 0, 0)
        detail_grid.setHorizontalSpacing(12)
        detail_grid.setVerticalSpacing(3)
        self.inspector_detail_labels = {}
        for col, (key, caption) in enumerate((
            ("true", "True"),
            ("inferred", "Inferred"),
            ("error", "Error"),
            ("sigma", "\u03c3"),
            ("converged", "Converged"),
        )):
            key_label = QLabel(caption)
            key_label.setObjectName("inspectorDetailKey")
            value_label = QLabel("\u2014")
            value_label.setObjectName("inspectorDetailValue")
            value_label.setWordWrap(True)
            value_label.setMinimumWidth(0)
            value_label.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )
            detail_grid.addWidget(key_label, 0, col)
            detail_grid.addWidget(value_label, 1, col)
            detail_grid.setColumnStretch(col, 1)
            self.inspector_detail_labels[key] = value_label
        card_layout.addLayout(detail_grid, 3)
        self.inspector_detail_card.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum
        )
        results_layout.addWidget(self.inspector_detail_card, 0)

        self.results_tree = QTreeWidget()
        self.results_tree.setObjectName("inspectorResultsTree")
        self.results_tree.setColumnCount(3)
        self.results_tree.setHeaderHidden(True)
        self.results_tree.setRootIsDecorated(True)
        self.results_tree.setUniformRowHeights(True)
        self.results_tree.setIndentation(12)
        self.results_tree.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.results_tree.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.results_tree.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.results_tree.setToolTip(
            "Select a parameter row to inspect its pass trajectory in the "
            "linked plots."
        )
        self.results_tree.setMinimumWidth(0)
        self.results_tree.setMinimumHeight(
            self._INSPECTOR_TREE_MIN_HEIGHT
        )
        self.results_tree.setTextElideMode(Qt.TextElideMode.ElideNone)
        tree_header = self.results_tree.header()
        tree_header.setStretchLastSection(False)
        tree_header.setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch
        )
        tree_header.setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents
        )
        tree_header.setSectionResizeMode(
            2, QHeaderView.ResizeMode.ResizeToContents
        )
        self._results_parameter_delegate = _InspectorResultsDelegate(
            self.results_tree,
            symbols=self._parameter_symbols,
            include_single_letter=True,
            parameter_cell=True,
        )
        self.results_tree.setItemDelegateForColumn(
            0, self._results_parameter_delegate
        )
        results_layout.addWidget(self.results_tree, 1)

        self.log_edit = QTextEdit()
        self.log_edit.setObjectName("inspectorLogEdit")
        self.log_edit.setReadOnly(True)
        self.log_edit.setMinimumWidth(0)

        self.inspector_results_tab_index = self.inspector_tabs.addTab(
            results_page, "Results"
        )
        self.inspector_log_tab_index = self.inspector_tabs.addTab(
            self.log_edit, "Log"
        )
        panel_layout.addWidget(self.inspector_tabs, 1)

        self.inspector_rail = QWidget()
        self.inspector_rail.setObjectName("inspectorRail")
        self.inspector_rail.setFixedHeight(self._INSPECTOR_RAIL_HEIGHT)
        rail_layout = QHBoxLayout(self.inspector_rail)
        rail_layout.setContentsMargins(4, 2, 4, 2)
        rail_layout.setSpacing(6)
        self.inspector_rail_badge = QLabel("")
        self.inspector_rail_badge.setObjectName("inspectorRailBadge")
        self.inspector_rail_badge.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )
        self.inspector_rail_badge.setFixedSize(18, 18)
        self.inspector_rail_badge.setVisible(False)
        rail_layout.addWidget(
            self.inspector_rail_badge, 0,
            Qt.AlignmentFlag.AlignVCenter,
        )
        self.inspector_rail_button = QPushButton(
            "\u25b4  Inspector"
        )
        self.inspector_rail_button.setObjectName("inspectorRailButton")
        self.inspector_rail_button.setFlat(True)
        self.inspector_rail_button.setCursor(
            Qt.CursorShape.PointingHandCursor
        )
        self.inspector_rail_button.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.inspector_rail_button.setToolTip("Open Inspector")
        rail_layout.addWidget(self.inspector_rail_button, 1)

        host = QWidget()
        host.setObjectName("inspectorHost")
        host_layout = QVBoxLayout(host)
        host_layout.setContentsMargins(0, 0, 0, 0)
        host_layout.setSpacing(0)
        host_layout.addWidget(self.inspector_panel, 1)
        host_layout.addWidget(self.inspector_rail, 0)
        self.inspector_panel._minimum_height_provider = (
            self._inspector_minimum_height
        )
        self.inspector_panel._size_hint_height_provider = (
            self._inspector_size_hint_height
        )
        return host

    def _connect_controls(self):
        if getattr(self, "setup_mode_toggle", None) is not None:
            self.setup_mode_toggle.changed.connect(
                self._on_setup_mode_changed
            )
            self._on_setup_mode_changed(self.setup_mode_toggle.value())
        self.run_button.clicked.connect(self._on_run_clicked)
        self.btn_add_pass.clicked.connect(self._add_pass_row)
        self.btn_rem_pass.clicked.connect(self._remove_pass_row)
        self.results_tree.itemSelectionChanged.connect(
            self._on_result_selection_changed
        )
        self.results_tree.itemExpanded.connect(
            self._on_inspector_tree_toggled
        )
        self.results_tree.itemCollapsed.connect(
            self._on_inspector_tree_toggled
        )
        self.inspector_collapse_button.clicked.connect(
            self._collapse_inspector
        )
        self.inspector_rail_button.clicked.connect(
            self._toggle_inspector
        )
        self.inspector_header_tabs.currentChanged.connect(
            self._on_inspector_header_tab_changed
        )
        self.parameter_collapse_button.clicked.connect(
            self._collapse_parameter_panel
        )
        self.parameter_rail_button.clicked.connect(
            self._toggle_parameter_panel
        )
        self.inspector_tabs.currentChanged.connect(
            self._on_inspector_tab_changed
        )
        scene = self.plot_widget.scene()
        if scene is not None:
            scene.sigMouseClicked.connect(self._on_steps_plot_clicked)
        self.reset_button.clicked.connect(self._reset_all)
        self.btn_save_preset.clicked.connect(self._save_preset)
        self.true_panel.valueChanged.connect(self._on_panel_values_changed)
        if getattr(self, "opt_combo", None) is not None:
            self.opt_combo.currentIndexChanged.connect(
                self._on_optimizer_combo_changed
            )
        if getattr(self, "combine_toggle", None) is not None:
            self.combine_toggle.changed.connect(
                self._on_combine_mode_changed
            )
        if getattr(self, "loss_scan_param_combo", None) is not None:
            self.loss_scan_param_combo.currentIndexChanged.connect(
                self._on_loss_scan_param_changed
            )
            self.loss_scan_center_edit.textChanged.connect(
                self._on_loss_scan_center_edited
            )
            self.loss_scan_center_edit.editingFinished.connect(
                lambda: self._finish_loss_scan_edit(
                    self.loss_scan_center_edit, "center"
                )
            )
            self.loss_scan_min_edit.textChanged.connect(
                self._on_loss_scan_range_changed
            )
            self.loss_scan_min_edit.editingFinished.connect(
                lambda: self._finish_loss_scan_edit(
                    self.loss_scan_min_edit, "min"
                )
            )
            self.loss_scan_max_edit.textChanged.connect(
                self._on_loss_scan_range_changed
            )
            self.loss_scan_max_edit.editingFinished.connect(
                lambda: self._finish_loss_scan_edit(
                    self.loss_scan_max_edit, "max"
                )
            )
            self.loss_scan_points_edit.textChanged.connect(
                self._on_loss_scan_points_changed
            )
            self.loss_scan_points_edit.editingFinished.connect(
                lambda: self._finish_loss_scan_edit(
                    self.loss_scan_points_edit, "points"
                )
            )
            self.loss_scan_step_edit.textChanged.connect(
                self._on_loss_scan_step_changed
            )
            self.loss_scan_step_edit.editingFinished.connect(
                lambda: self._finish_loss_scan_edit(
                    self.loss_scan_step_edit, "step"
                )
            )
            self.loss_scan_spacing_combo.currentIndexChanged.connect(
                self._on_loss_scan_spacing_changed
            )
            self.loss_scan_quantity_combo.currentIndexChanged.connect(
                self._on_loss_scan_quantity_changed
            )
            self.loss_scan_button.clicked.connect(
                self._on_loss_scan_clicked
            )
        if getattr(self, "view_tabs", None) is not None:
            self.view_tabs.currentChanged.connect(
                self._on_view_tab_changed
            )
        self.plot_mode_toggle.changed.connect(self._on_plot_mode_changed)

    # ------------------------------------------------------------ plot views
    def _inverse_view_specs(self):
        specs = [
            {
                "key": "steps",
                "label": "Inference steps",
                "context": (
                    "Parameter values or stepwise error and loss along "
                    "optimizer steps."
                ),
                "tooltip": (
                    "Inspect inferred parameter values or relative errors "
                    "and loss along optimizer steps."
                ),
            },
            {
                "key": "landscape",
                "label": "Loss landscape",
                "context": (
                    "Scan ground-truth loss and inspect optimizer "
                    "trajectories."
                ),
                "tooltip": (
                    "Scan the ground-truth loss and plot selected-parameter "
                    "optimizer trajectories with 1D gradient/Hessian "
                    "quantities."
                ),
            },
        ]
        seen = {spec["key"] for spec in specs}
        hook = getattr(self.plugin, "inverse_view_specs", None)
        raw_specs = ()
        if callable(hook):
            try:
                try:
                    raw_specs = hook(self)
                except TypeError:
                    raw_specs = hook()
            except Exception:
                raw_specs = ()
        for raw in raw_specs or ():
            context = None
            if isinstance(raw, dict):
                key = str(raw.get("key") or "").strip()
                label = str(raw.get("label") or key).strip()
                tooltip = raw.get("tooltip")
                context = raw.get("context")
            else:
                try:
                    items = list(raw)
                except Exception:
                    continue
                key = str(items[0] if len(items) > 0 else "").strip()
                label = str(items[1] if len(items) > 1 else key).strip()
                tooltip = items[2] if len(items) > 2 else None
                context = items[3] if len(items) > 3 else None
            if not key or key in seen:
                continue
            seen.add(key)
            spec = {
                "key": key,
                "label": label or key,
                "tooltip": tooltip,
            }
            if context:
                spec["context"] = str(context)
            specs.append(spec)
        return specs

    def _view_tab_index(self, key):
        tabs = getattr(self, "view_tabs", None)
        if tabs is None:
            return -1
        key = str(key or "")
        for index in range(tabs.count()):
            if str(tabs.tabData(index) or "") == key:
                return index
        return -1

    def _populate_view_tabs(self):
        tabs = getattr(self, "view_tabs", None)
        if tabs is None:
            return
        tabs.blockSignals(True)
        try:
            while tabs.count():
                tabs.removeTab(0)
            for spec in self._inverse_view_specs():
                index = tabs.addTab(spec["label"])
                tabs.setTabData(index, spec["key"])
                tooltip = spec.get("tooltip")
                if tooltip:
                    tabs.setTabToolTip(
                        index, md_latex(str(tooltip), font_px=12)
                    )
            index = self._view_tab_index(self._view_key)
            if index >= 0:
                tabs.setCurrentIndex(index)
        finally:
            tabs.blockSignals(False)

    def _current_view_key(self):
        tabs = getattr(self, "view_tabs", None)
        if tabs is not None:
            index = tabs.currentIndex()
            if index >= 0:
                data = tabs.tabData(index)
                if data:
                    return str(data)
        return str(getattr(self, "_view_key", "steps") or "steps")

    def _view_item_available(self, key):
        key = str(key or "")
        if key in ("steps", "landscape"):
            return True
        hook = getattr(self.plugin, "inverse_view_available", None)
        if not callable(hook):
            return True
        try:
            try:
                return bool(hook(self, key))
            except TypeError:
                try:
                    return bool(hook(key))
                except TypeError:
                    return bool(hook())
        except Exception:
            return False

    def _refresh_view_availability(self):
        tabs = getattr(self, "view_tabs", None)
        if tabs is None:
            return
        current_index = tabs.currentIndex()
        current_key = (
            str(tabs.tabData(current_index) or "")
            if current_index >= 0 else self._current_view_key()
        )
        availability = {
            index: self._view_item_available(tabs.tabData(index))
            for index in range(tabs.count())
        }
        fallback_key = None
        tabs.blockSignals(True)
        try:
            for index, available in availability.items():
                tabs.setTabEnabled(index, bool(available))
            if not self._view_item_available(current_key):
                fallback = self._view_tab_index("steps")
                if fallback < 0 and tabs.count():
                    fallback = 0
                if fallback >= 0:
                    tabs.setCurrentIndex(fallback)
                    fallback_key = str(tabs.tabData(fallback) or "steps")
        finally:
            tabs.blockSignals(False)
        if fallback_key is not None:
            self._on_view_changed(fallback_key)

    def _on_view_tab_changed(self, index):
        tabs = getattr(self, "view_tabs", None)
        if tabs is None or index < 0:
            return
        key = str(tabs.tabData(index) or "")
        if not key:
            return
        if not self._view_item_available(key):
            self._refresh_view_availability()
            return
        self._on_view_changed(key)

    def _on_view_changed(self, key=None):
        if not hasattr(self, "plot_stack"):
            return
        key = str(key or self._current_view_key() or "steps")
        if not self._view_item_available(key):
            key = "steps"
        self._view_key = key
        tabs = getattr(self, "view_tabs", None)
        if tabs is not None:
            index = self._view_tab_index(key)
            if index >= 0 and tabs.currentIndex() != index:
                tabs.blockSignals(True)
                try:
                    tabs.setCurrentIndex(index)
                finally:
                    tabs.blockSignals(False)
        if key not in ("steps", "landscape"):
            self._ensure_plugin_view(key)
        self._sync_plot_view()
        if key == "landscape":
            self._render_loss_scan_result()
        elif key == "steps":
            if self._live_mode:
                self._render_live_views()
            else:
                self._render_result_plots()
        else:
            self._render_plugin_view(key)
            self._sync_plugin_plot_settings_target(key)

    def _update_view_context(self, key):
        label = getattr(self, "view_context_label", None)
        if label is None:
            return
        key = str(key or "")
        spec = next(
            (
                item for item in self._inverse_view_specs()
                if item.get("key") == key
            ),
            None,
        )
        if spec is None:
            label.setText("")
            return
        title = str(spec.get("label") or key)
        context = str(spec.get("context") or "").strip()
        if context:
            text = f"**{title}** \u00b7 {context}"
        else:
            text = f"**{title}**"
        label.setText(md_latex(text, font_px=13))

    def _view_context_extra(self, key):
        if key == "steps":
            return getattr(self, "plot_mode_toggle", None)
        if key == "landscape":
            return None
        view_obj = getattr(self, "_plugin_views", {}).get(key)
        if view_obj is None:
            return None
        widget = getattr(view_obj, "context_controls", None)
        if callable(widget):
            try:
                widget = widget()
            except Exception:
                widget = None
        return widget if isinstance(widget, QWidget) else None

    def _set_context_extra_widget(self, widget):
        current = getattr(self, "_active_context_widget", None)
        if current is widget:
            return
        layout = getattr(self, "view_context_layout", None)
        if current is not None:
            try:
                current.setVisible(False)
            except Exception:
                pass
            if layout is not None:
                layout.removeWidget(current)
        self._active_context_widget = widget
        if widget is not None and layout is not None:
            layout.insertWidget(1, widget)
            widget.setVisible(True)

    def _sync_view_context(self, key):
        self._update_view_context(key)
        self._set_context_extra_widget(self._view_context_extra(key))

    def _on_setup_mode_changed(self, mode=None):
        toggle = getattr(self, "setup_mode_toggle", None)
        if not mode and toggle is not None:
            mode = toggle.value()
        mode = str(mode or "experiment")
        show_experiment = mode != "inference"
        experiment_page = getattr(self, "experiment_setup_page", None)
        inference_page = getattr(self, "inference_setup_page", None)
        if experiment_page is not None:
            experiment_page.setVisible(show_experiment)
        if inference_page is not None:
            inference_page.setVisible(not show_experiment)
        if toggle is not None and toggle.value() != mode:
            toggle.set_value(mode, emit=False)
        scroll = getattr(self, "left_scroll", None)
        if scroll is not None:
            scroll.verticalScrollBar().setValue(0)
        content = getattr(self, "left_content", None)
        if content is not None:
            content.updateGeometry()

    def _ensure_plugin_view(self, key):
        key = str(key)
        existing = self._plugin_view_pages.get(key)
        if existing is not None:
            return existing
        hook = getattr(self.plugin, "create_inverse_view", None)
        view_obj = None
        if callable(hook):
            try:
                try:
                    view_obj = hook(self, key)
                except TypeError:
                    view_obj = hook(key)
            except Exception as exc:
                self._append_log(
                    f"ERROR: Could not create inverse view {key!r}: {exc}"
                )
                view_obj = None
        page = None
        if view_obj is not None:
            self._plugin_views[key] = view_obj
            page = (
                view_obj
                if isinstance(view_obj, QWidget)
                else getattr(view_obj, "widget", None)
            )
        if not isinstance(page, QWidget):
            page = QWidget()
            layout = QVBoxLayout(page)
            layout.setContentsMargins(0, 0, 0, 0)
            label = QLabel(f"View '{key}' is not available.")
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(label)
        self._plugin_view_pages[key] = page
        self.plot_stack.addWidget(page)
        return page

    @staticmethod
    def _call_compatible(method, candidates):
        try:
            sig = inspect.signature(method)
        except (TypeError, ValueError):
            for args in candidates:
                try:
                    return True, method(*args)
                except TypeError:
                    continue
            return False, None
        positional = [
            param for param in sig.parameters.values()
            if param.kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        has_varargs = any(
            param.kind == inspect.Parameter.VAR_POSITIONAL
            for param in sig.parameters.values()
        )
        required = sum(
            1 for param in positional
            if param.default is inspect.Parameter.empty
        )
        for args in candidates:
            count = len(args)
            if not has_varargs and not (required <= count <= len(positional)):
                continue
            try:
                return True, method(*args)
            except TypeError:
                continue
        return False, None

    @classmethod
    def _call_view_callable(cls, obj, method_name, host, key=None, *args):
        method = getattr(obj, method_name, None)
        if not callable(method):
            return False, None
        if method_name == "render":
            candidates = [
                (host, *args),
                (host, key, *args),
                (*args,),
                (key, *args),
                (),
            ]
        elif method_name == "invalidate":
            candidates = [
                (host,),
                (host, key),
                (key,),
                (),
            ]
        elif method_name == "shutdown":
            candidates = [
                (),
                (host,),
                (host, key),
            ]
        else:
            candidates = [(host, key, *args), (host, *args), (*args,), ()]
        return cls._call_compatible(method, candidates)

    def _render_plugin_view(self, key, result=None):
        key = str(key)
        if key not in self._plugin_view_pages:
            self._ensure_plugin_view(key)
        if result is None:
            result = getattr(self, "_last_view_result", None)
        view_obj = self._plugin_views.get(key)
        if view_obj is not None:
            try:
                handled, _ = self._call_view_callable(
                    view_obj, "render", self, key, result
                )
                if handled:
                    self._apply_inspector_selection_to_view(key)
                    return
            except Exception as exc:
                self._append_log(
                    f"ERROR: Inverse view {key!r} render failed: {exc}"
                )
                return
        hook = getattr(self.plugin, "render_inverse_view", None)
        if callable(hook):
            try:
                handled, _ = self._call_compatible(
                    hook,
                    [
                        (self, key, result),
                        (key, result),
                        (self, result),
                        (result,),
                        (),
                    ],
                )
                if handled:
                    self._apply_inspector_selection_to_view(key)
                else:
                    self._append_log(
                        f"ERROR: Inverse view {key!r} render hook "
                        "signature is incompatible."
                    )
            except Exception as exc:
                self._append_log(
                    f"ERROR: Inverse view {key!r} render failed: {exc}"
                )

    def _invalidate_plugin_views(self):
        self._last_view_result = None
        for key, view_obj in list(self._plugin_views.items()):
            try:
                handled, _ = self._call_view_callable(
                    view_obj, "invalidate", self, key
                )
                if handled:
                    continue
            except Exception:
                pass
            hook = getattr(self.plugin, "invalidate_inverse_view", None)
            if callable(hook):
                try:
                    self._call_compatible(
                        hook,
                        [(self, key), (key,), (self,), ()],
                    )
                except Exception:
                    pass

    def _shutdown_plugin_views(self):
        for key, view_obj in list(self._plugin_views.items()):
            try:
                handled, _ = self._call_view_callable(
                    view_obj, "shutdown", self, key
                )
                if handled:
                    continue
            except Exception:
                pass
            hook = getattr(self.plugin, "shutdown_inverse_view", None)
            if callable(hook):
                try:
                    self._call_compatible(
                        hook,
                        [(self, key), (key,), (self,), ()],
                    )
                except Exception:
                    pass

    # ------------------------------------------------------- batch editors
    def _batch_specs_from_plugin(self, hook_name, group_name):
        hook = getattr(self.plugin, hook_name, None)
        if callable(hook):
            try:
                specs = list(hook() or [])
            except Exception:
                specs = []
            if specs:
                return specs
        schema = getattr(self.plugin, "true_panel_schema", None)
        specs = list(getattr(schema, "specs", ()) or ())
        return [
            spec for spec in specs
            if str(getattr(spec, "group", "")).strip().lower()
            == group_name
        ]

    def _external_batch_specs(self):
        return self._batch_specs_from_plugin(
            "external_batch_specs", "external"
        )

    def _simulation_batch_specs(self):
        return self._batch_specs_from_plugin(
            "simulation_batch_specs", "simulation"
        )

    # ------------------------------------------------------ loss-scan panel
    def _loss_scan_parameters(self):
        hook = getattr(self.plugin, "loss_scan_parameters", None)
        if not callable(hook):
            return []
        try:
            return [
                str(key).strip()
                for key in (hook() or [])
                if str(key).strip()
            ]
        except Exception:
            return []

    def _build_loss_scan_box(self):
        box = CollapsibleGroupBox("Loss scan")
        layout = box.content_layout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(4)

        specs_by_key = {}
        schema = getattr(self.plugin, "true_panel_schema", None)
        for spec in getattr(schema, "specs", ()) or ():
            specs_by_key[str(getattr(spec, "key", ""))] = spec
        self._loss_scan_spec_by_key = specs_by_key

        self.loss_scan_param_combo = RichTextComboBox(
            symbols=self._parameter_symbols
        )
        self.loss_scan_param_combo.setToolTip(md_latex(
            "Numeric parameter offered by this model plugin to scan around "
            "its ground-truth value.",
            font_px=12,
        ))
        params = self._loss_scan_parameters()
        for key in params:
            spec = specs_by_key.get(key)
            label = (
                str(getattr(spec, "label", "") or key)
                if spec is not None else key
            )
            self.loss_scan_param_combo.addItem(key, key)
            if label != key:
                idx = self.loss_scan_param_combo.count() - 1
                self.loss_scan_param_combo.setItemData(
                    idx,
                    parameter_html(
                        f"**`{key}`** — {label}",
                        self._parameter_symbols,
                        font_px=12,
                    ),
                    Qt.ItemDataRole.ToolTipRole,
                )
        self.loss_scan_param_combo.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )

        self.loss_scan_center_edit = QLineEdit()
        self.loss_scan_center_edit.setToolTip(md_latex(
            "Central (ground-truth) reference value for the scanned "
            "parameter. Defaults to the current ground truth.",
            font_px=12,
        ))
        self.loss_scan_min_edit = QLineEdit()
        self.loss_scan_max_edit = QLineEdit()
        self.loss_scan_min_edit.setToolTip(md_latex(
            "Lower bound (min) of the scan range.", font_px=12
        ))
        self.loss_scan_max_edit.setToolTip(md_latex(
            "Upper bound (max) of the scan range.", font_px=12
        ))
        self.loss_scan_points_edit = QLineEdit()
        self.loss_scan_step_edit = QLineEdit()
        self.loss_scan_points_edit.setToolTip(md_latex(
            "Number of evenly spaced scan points; editing it updates the "
            "step size.", font_px=12
        ))
        self.loss_scan_step_edit.setToolTip(md_latex(
            "Spacing between scan points (linear difference, or "
            "multiplicative ratio for log spacing); editing it updates the "
            "number of points.", font_px=12
        ))
        self.loss_scan_spacing_combo = NoWheelComboBox()
        self.loss_scan_spacing_combo.addItem("Linear", "linear")
        self.loss_scan_spacing_combo.addItem("Log", "log")
        self.loss_scan_spacing_combo.setToolTip(md_latex(
            "Choose linearly or logarithmically spaced scan points. Log "
            "spacing requires a positive range minimum.",
            font_px=12,
        ))
        self.loss_scan_quantity_combo = NoWheelComboBox()
        self.loss_scan_quantity_combo.addItem("Loss", "loss")
        self.loss_scan_quantity_combo.addItem(
            "Gradient (dL/dp)", "gradient"
        )
        self.loss_scan_quantity_combo.addItem(
            "Hessian (d²L/dp²)", "hessian"
        )
        self.loss_scan_quantity_combo.setToolTip(md_latex(
            "Quantity drawn along the scan axis: the loss, or its 1D "
            "gradient/Hessian along the selected parameter scan grid "
            "(no full Hessian matrix).",
            font_px=12,
        ))

        grid.addWidget(QLabel("Parameter"), 0, 0)
        grid.addWidget(self.loss_scan_param_combo, 0, 1, 1, 3)
        grid.addWidget(QLabel("Central value"), 1, 0)
        grid.addWidget(self.loss_scan_center_edit, 1, 1, 1, 3)
        grid.addWidget(QLabel("Min"), 2, 0)
        grid.addWidget(self.loss_scan_min_edit, 2, 1)
        grid.addWidget(QLabel("Max"), 2, 2)
        grid.addWidget(self.loss_scan_max_edit, 2, 3)
        grid.addWidget(QLabel("Points"), 3, 0)
        grid.addWidget(self.loss_scan_points_edit, 3, 1)
        grid.addWidget(QLabel("Step size"), 3, 2)
        grid.addWidget(self.loss_scan_step_edit, 3, 3)
        grid.addWidget(QLabel("Spacing"), 4, 0)
        grid.addWidget(self.loss_scan_spacing_combo, 4, 1)
        grid.addWidget(QLabel("Quantity"), 4, 2)
        grid.addWidget(self.loss_scan_quantity_combo, 4, 3)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        layout.addLayout(grid)

        self.loss_scan_button = QPushButton("Compute loss function")
        self.loss_scan_button.setMinimumHeight(28)
        self.loss_scan_button.setToolTip(md_latex(
            "Simulate the ground-truth dataset once and evaluate the total "
            "loss at every point in the range, then plot it.",
            font_px=12,
        ))
        layout.addWidget(self.loss_scan_button)
        self.loss_scan_compute_button = self.loss_scan_button
        self.loss_scan_group = box
        return box

    def _current_loss_scan_param(self):
        combo = getattr(self, "loss_scan_param_combo", None)
        if combo is None:
            return ""
        data = combo.currentData()
        return str(data) if data else str(combo.currentText() or "")

    def _current_loss_scan_spacing(self):
        combo = getattr(self, "loss_scan_spacing_combo", None)
        if combo is None:
            return "linear"
        data = combo.currentData()
        return normalize_scan_spacing(
            data if data else combo.currentText()
        )

    def _current_loss_scan_quantity(self):
        combo = getattr(self, "loss_scan_quantity_combo", None)
        if combo is None:
            return "loss"
        data = combo.currentData()
        return normalize_scan_quantity(
            data if data else combo.currentText()
        )

    def _loss_scan_spec(self, param):
        return (getattr(self, "_loss_scan_spec_by_key", {}) or {}).get(
            str(param or "")
        )

    def _loss_scan_truth_value(self, param=None):
        param = str(param or self._current_loss_scan_param() or "")
        try:
            values = dict(self.true_panel.values())
        except Exception:
            values = {}
        if param in values:
            try:
                value = float(values[param])
                if np.isfinite(value):
                    return value
            except (TypeError, ValueError):
                pass
        spec = self._loss_scan_spec(param)
        try:
            return float(getattr(spec, "default", 0.0))
        except (TypeError, ValueError):
            return 0.0

    def _default_loss_scan_range(self, param, center):
        spec = self._loss_scan_spec(param)
        try:
            bound_lo = float(getattr(spec, "lo", -math.inf))
            bound_hi = float(getattr(spec, "hi", math.inf))
        except (TypeError, ValueError):
            bound_lo, bound_hi = -math.inf, math.inf
        center = float(center)
        if center > 0.0:
            lo, hi = center / 2.0, center * 2.0
        elif center < 0.0:
            lo, hi = center * 2.0, center / 2.0
        else:
            lo = 0.0 if bound_lo >= 0.0 else -1.0
            hi = 1.0
        if bound_lo < bound_hi:
            if lo < bound_lo and not (
                center == 0.0 and bound_lo >= 0.0
            ):
                lo = bound_lo
            if hi > bound_hi:
                hi = bound_hi
            if hi <= lo:
                lo, hi = bound_lo, bound_hi
        if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
            lo, hi = -1.0, 1.0
        return float(lo), float(hi)

    @staticmethod
    def _format_scan_value(value):
        return format_inverse_number(value)

    def _set_scan_edit_text(self, edit, text, exact=None):
        if edit is None:
            return
        text = str(text)
        edit.blockSignals(True)
        try:
            edit.setText(text)
        finally:
            edit.blockSignals(False)
        edit._inverse_display_text = text
        if exact is not None:
            edit._inverse_exact_value = exact

    @staticmethod
    def _scan_edit_matches_display(edit):
        if edit is None:
            return False
        snapshot = getattr(edit, "_inverse_display_text", None)
        return (
            snapshot is not None
            and edit.text().strip() == str(snapshot).strip()
        )

    @staticmethod
    def _scan_edit_source(edit):
        exact = getattr(edit, "_inverse_exact_value", None)
        if (
            exact is not None
            and InverseWindow._scan_edit_matches_display(edit)
        ):
            return exact
        return edit.text().strip()

    def _finish_loss_scan_edit(self, edit, kind):
        if self._scan_edit_matches_display(edit):
            return
        raw_text = edit.text().strip()
        try:
            if kind == "points":
                value = validate_scan_points(raw_text)
                text = str(int(value))
            else:
                value = float(raw_text)
                if not math.isfinite(value):
                    raise ValueError
                if kind == "step" and value <= 0.0:
                    raise ValueError
                text = self._format_scan_value(value)
        except (TypeError, ValueError):
            old = getattr(edit, "_inverse_exact_value", None)
            if old is not None:
                if kind == "points":
                    self._set_scan_edit_text(
                        edit, str(int(old)), int(old)
                    )
                else:
                    self._set_scan_edit_text(
                        edit, self._format_scan_value(old), old
                    )
            if kind == "center":
                self._update_loss_scan_center_follows_truth()
            elif kind in ("min", "max", "points"):
                self._recompute_loss_scan_step_from_points()
            return
        self._set_scan_edit_text(edit, text, value)
        if kind == "center":
            self._update_loss_scan_center_follows_truth(value)
        elif kind in ("min", "max", "points"):
            self._recompute_loss_scan_step_from_points()

    def _update_loss_scan_center_follows_truth(self, value=None):
        if value is None:
            try:
                value = float(
                    self._scan_edit_source(self.loss_scan_center_edit)
                )
            except (TypeError, ValueError):
                self._loss_scan_center_follows_truth = False
                return
        truth = self._loss_scan_truth_value()
        self._loss_scan_center_follows_truth = bool(
            np.isfinite(value)
            and np.isclose(value, truth, rtol=1e-12, atol=1e-15)
        )

    def _set_loss_scan_spacing(self, spacing):
        combo = getattr(self, "loss_scan_spacing_combo", None)
        if combo is None:
            return
        idx = combo.findData(normalize_scan_spacing(spacing))
        if idx < 0:
            idx = combo.findData("linear")
        combo.blockSignals(True)
        try:
            combo.setCurrentIndex(max(0, idx))
        finally:
            combo.blockSignals(False)

    def _loss_scan_bounds_from_ui(self):
        try:
            lo = float(self._scan_edit_source(self.loss_scan_min_edit))
            hi = float(self._scan_edit_source(self.loss_scan_max_edit))
        except (TypeError, ValueError):
            raise ValueError(
                "Loss scan range min and max must be numbers."
            ) from None
        return validate_scan_bounds(lo, hi)

    def _loss_scan_points_from_ui(self):
        return validate_scan_points(
            self._scan_edit_source(self.loss_scan_points_edit)
        )

    def _recompute_loss_scan_step_from_points(self):
        if self._loss_scan_syncing:
            return
        try:
            lo, hi = self._loss_scan_bounds_from_ui()
            points = self._loss_scan_points_from_ui()
            spacing = self._current_loss_scan_spacing()
            step = step_for_points(lo, hi, points, spacing)
        except ValueError:
            return
        self._set_scan_edit_text(
            self.loss_scan_step_edit,
            self._format_scan_value(step),
            step,
        )

    def _on_loss_scan_param_changed(self, *_args):
        if self._loss_scan_syncing:
            return
        param = self._current_loss_scan_param()
        truth = self._loss_scan_truth_value(param)
        lo, hi = self._default_loss_scan_range(param, truth)
        self._loss_scan_syncing = True
        try:
            self._set_scan_edit_text(
                self.loss_scan_center_edit,
                self._format_scan_value(truth),
                truth,
            )
            self._set_scan_edit_text(
                self.loss_scan_min_edit,
                self._format_scan_value(lo),
                lo,
            )
            self._set_scan_edit_text(
                self.loss_scan_max_edit,
                self._format_scan_value(hi),
                hi,
            )
            if self._current_loss_scan_spacing() == "log" and lo <= 0.0:
                self._set_loss_scan_spacing("linear")
        finally:
            self._loss_scan_syncing = False
        self._loss_scan_center_follows_truth = True
        self._loss_scan_last_truth = truth
        self._recompute_loss_scan_step_from_points()

    def _on_loss_scan_center_edited(self, text):
        if self._scan_edit_matches_display(self.loss_scan_center_edit):
            self._update_loss_scan_center_follows_truth()
            return
        try:
            value = float(text)
        except (TypeError, ValueError):
            self._loss_scan_center_follows_truth = False
            return
        truth = self._loss_scan_truth_value()
        self._loss_scan_center_follows_truth = bool(
            np.isfinite(value)
            and np.isclose(value, truth, rtol=1e-12, atol=1e-15)
        )

    def _on_loss_scan_range_changed(self, *_args):
        if self._loss_scan_syncing:
            return
        self._recompute_loss_scan_step_from_points()

    def _on_loss_scan_points_changed(self, *_args):
        if self._loss_scan_syncing:
            return
        try:
            self._loss_scan_points_from_ui()
        except ValueError:
            return
        self._recompute_loss_scan_step_from_points()

    def _on_loss_scan_step_changed(self, *_args):
        if self._loss_scan_syncing:
            return
        try:
            spacing = self._current_loss_scan_spacing()
            step = validate_scan_step(
                self._scan_edit_source(self.loss_scan_step_edit),
                spacing,
            )
            lo, hi = self._loss_scan_bounds_from_ui()
            points = points_for_step(lo, hi, step, spacing)
        except ValueError:
            return
        self._set_scan_edit_text(
            self.loss_scan_points_edit, str(points), int(points)
        )

    def _on_loss_scan_spacing_changed(self, *_args):
        if self._loss_scan_syncing:
            return
        self._recompute_loss_scan_step_from_points()

    def _on_loss_scan_quantity_changed(self, *_args):
        if self._loss_scan_syncing:
            return
        if self._loss_scan_result is not None:
            self._clear_legend_corners("loss_scan")
            self._render_loss_scan_result()

    def _loss_scan_config_fields(self):
        param = self._current_loss_scan_param()
        spacing = self._current_loss_scan_spacing()
        truth = self._loss_scan_truth_value(param)
        fields = {
            "loss_scan_param": param,
            "loss_scan_spacing": spacing,
            "loss_scan_quantity": self._current_loss_scan_quantity(),
            "loss_scan_center": truth,
        }
        try:
            center = float(
                self._scan_edit_source(self.loss_scan_center_edit)
            )
            if np.isfinite(center):
                fields["loss_scan_center"] = center
        except (TypeError, ValueError):
            pass
        try:
            lo, hi = self._loss_scan_bounds_from_ui()
            fields["loss_scan_min"] = lo
            fields["loss_scan_max"] = hi
        except ValueError:
            lo = hi = None
        try:
            points = self._loss_scan_points_from_ui()
            fields["loss_scan_points"] = int(points)
        except ValueError:
            points = None
        try:
            step = float(
                self._scan_edit_source(self.loss_scan_step_edit)
            )
            if np.isfinite(step) and step > 0.0:
                fields["loss_scan_step"] = step
        except (TypeError, ValueError):
            pass
        if (
            "loss_scan_step" not in fields
            and lo is not None and hi is not None
            and points is not None
        ):
            try:
                fields["loss_scan_step"] = step_for_points(
                    lo, hi, points, spacing
                )
            except ValueError:
                pass
        return fields

    def _validated_loss_scan_config(self):
        param = self._current_loss_scan_param()
        if not param:
            raise ValueError("Choose a parameter to scan.")
        available = self._loss_scan_parameters()
        if available and param not in available:
            raise ValueError(
                f"Parameter {param!r} is not available for loss scanning."
            )
        lo, hi = self._loss_scan_bounds_from_ui()
        spacing = self._current_loss_scan_spacing()
        try:
            points = self._loss_scan_points_from_ui()
        except ValueError:
            step = validate_scan_step(
                self._scan_edit_source(self.loss_scan_step_edit),
                spacing,
            )
            points = points_for_step(lo, hi, step, spacing)
        step = step_for_points(lo, hi, points, spacing)
        center_source = self._scan_edit_source(self.loss_scan_center_edit)
        truth = self._loss_scan_truth_value(param)
        if center_source != "" and center_source is not None:
            try:
                center = float(center_source)
            except (TypeError, ValueError):
                raise ValueError("Central value must be a number.") from None
            if not np.isfinite(center):
                raise ValueError("Central value must be finite.")
        else:
            center = truth
        config = self._build_config()
        if not isinstance(config, dict):
            raise ValueError("Could not build a loss-scan configuration.")
        config.update({
            "loss_scan_param": param,
            "loss_scan_center": float(center),
            "loss_scan_min": float(lo),
            "loss_scan_max": float(hi),
            "loss_scan_points": int(points),
            "loss_scan_step": float(step),
            "loss_scan_spacing": spacing,
            "loss_scan_quantity": self._current_loss_scan_quantity(),
        })
        return config

    def _apply_loss_scan_config(self, cfg):
        if not hasattr(self, "loss_scan_param_combo"):
            return
        combo = self.loss_scan_param_combo
        requested = str(getattr(cfg, "loss_scan_param", "") or "")
        idx = combo.findData(requested) if requested else -1
        if idx < 0 and combo.count():
            idx = 0
        combo.blockSignals(True)
        try:
            combo.setCurrentIndex(max(0, idx))
        finally:
            combo.blockSignals(False)
        param = self._current_loss_scan_param()
        truth = self._loss_scan_truth_value(param)

        center_raw = getattr(cfg, "loss_scan_center", None)
        try:
            center = (
                float(center_raw)
                if center_raw is not None and str(center_raw).strip()
                else truth
            )
        except (TypeError, ValueError):
            center = truth
        if not np.isfinite(center):
            center = truth

        default_lo, default_hi = self._default_loss_scan_range(param, center)
        lo_raw = getattr(cfg, "loss_scan_min", None)
        hi_raw = getattr(cfg, "loss_scan_max", None)
        try:
            lo = float(lo_raw) if lo_raw is not None else default_lo
            hi = float(hi_raw) if hi_raw is not None else default_hi
            lo, hi = validate_scan_bounds(lo, hi)
        except (TypeError, ValueError):
            lo, hi = default_lo, default_hi

        spacing = normalize_scan_spacing(
            getattr(cfg, "loss_scan_spacing", "linear")
        )
        points_raw = getattr(cfg, "loss_scan_points", None)
        try:
            points = (
                validate_scan_points(points_raw)
                if points_raw is not None else DEFAULT_SCAN_POINTS
            )
        except ValueError:
            points = DEFAULT_SCAN_POINTS
        try:
            step = step_for_points(lo, hi, points, spacing)
        except ValueError:
            if spacing == "log":
                spacing = "linear"
            try:
                step = step_for_points(lo, hi, points, spacing)
            except ValueError:
                step = (hi - lo) / max(1, points - 1)

        quantity = normalize_scan_quantity(
            getattr(cfg, "loss_scan_quantity", "loss")
        )
        self._loss_scan_syncing = True
        try:
            self._set_loss_scan_spacing(spacing)
            qcombo = getattr(self, "loss_scan_quantity_combo", None)
            if qcombo is not None:
                qidx = qcombo.findData(quantity)
                qcombo.blockSignals(True)
                try:
                    qcombo.setCurrentIndex(qidx if qidx >= 0 else 0)
                finally:
                    qcombo.blockSignals(False)
            self._set_scan_edit_text(
                self.loss_scan_center_edit,
                self._format_scan_value(center),
                center,
            )
            self._set_scan_edit_text(
                self.loss_scan_min_edit,
                self._format_scan_value(lo),
                lo,
            )
            self._set_scan_edit_text(
                self.loss_scan_max_edit,
                self._format_scan_value(hi),
                hi,
            )
            self._set_scan_edit_text(
                self.loss_scan_points_edit,
                str(int(points)),
                int(points),
            )
            self._set_scan_edit_text(
                self.loss_scan_step_edit,
                self._format_scan_value(step),
                step,
            )
        finally:
            self._loss_scan_syncing = False
        self._loss_scan_center_follows_truth = bool(
            np.isclose(center, truth, rtol=1e-12, atol=1e-15)
        )
        self._loss_scan_last_truth = truth
        if getattr(self, "_loss_scan_result", None) is not None:
            self._render_loss_scan_result()

    def _sync_loss_scan_truth(self):
        if not hasattr(self, "loss_scan_center_edit"):
            return
        param = self._current_loss_scan_param()
        truth = self._loss_scan_truth_value(param)
        previous_truth = self._loss_scan_last_truth
        self._loss_scan_last_truth = truth
        if (
            previous_truth is None
            or not np.isfinite(previous_truth)
            or np.isclose(truth, previous_truth, rtol=1e-12, atol=1e-15)
        ):
            return
        if not self._loss_scan_center_follows_truth:
            return
        old_lo, old_hi = self._default_loss_scan_range(
            param, previous_truth
        )
        new_lo, new_hi = self._default_loss_scan_range(param, truth)
        try:
            cur_lo, cur_hi = self._loss_scan_bounds_from_ui()
        except ValueError:
            cur_lo = cur_hi = None
        self._loss_scan_syncing = True
        try:
            self._set_scan_edit_text(
                self.loss_scan_center_edit,
                self._format_scan_value(truth),
                truth,
            )
            if (
                cur_lo is not None
                and np.isclose(cur_lo, old_lo, rtol=1e-12, atol=1e-15)
                and np.isclose(cur_hi, old_hi, rtol=1e-12, atol=1e-15)
            ):
                if self._current_loss_scan_spacing() == "log" and new_lo <= 0:
                    self._set_loss_scan_spacing("linear")
                self._set_scan_edit_text(
                    self.loss_scan_min_edit,
                    self._format_scan_value(new_lo),
                    new_lo,
                )
                self._set_scan_edit_text(
                    self.loss_scan_max_edit,
                    self._format_scan_value(new_hi),
                    new_hi,
                )
        finally:
            self._loss_scan_syncing = False
        self._recompute_loss_scan_step_from_points()

    def _on_batch_action(self, kind, action):
        hook = getattr(self.plugin, "run_batch_action", None)
        if not callable(hook):
            self._show_status("This model plugin provides no batch actions.", 6000)
            return
        try:
            result = dict(hook(self, kind, action) or {})
            rows = [
                dict(row) for row in (result.get("rows") or [])
                if isinstance(row, dict)
            ]
            if not rows:
                raise ValueError("no batch rows were produced.")
        except Exception as exc:
            self._show_status(f"Cannot run batch action: {exc}", 6000)
            return
        self._apply_batch_state(kind, "rows", rows=rows)
        combine = result.get("combine_mode")
        if combine and getattr(self, "combine_toggle", None) is not None:
            self.combine_toggle.set_value(str(combine), emit=False)
        self._refresh_batch_summaries()
        message = result.get("message") or (
            f"Built {len(rows)} {kind} batch row(s)."
        )
        self._show_status(str(message), 6000)

    def _on_loss_scan_clicked(self, *_args):
        if self.scan_controller.is_busy:
            self._show_status("A loss scan is already running.")
            return
        try:
            config = self._validated_loss_scan_config()
        except Exception as exc:
            self._show_status(f"Cannot compute loss function: {exc}")
            QMessageBox.warning(
                self, "Invalid loss scan", str(exc)
            )
            return
        self._show_status(
            f"Computing loss function over "
            f"{self._current_loss_scan_param()}..."
        )
        self.scan_controller.request_payload(config)

    def _set_loss_scan_idle(self):
        if hasattr(self, "loss_scan_button"):
            self.loss_scan_button.setEnabled(True)
            self.loss_scan_button.setText("Compute loss function")

    def _on_loss_scan_started(self, seq):
        if hasattr(self, "loss_scan_button"):
            self.loss_scan_button.setEnabled(False)
        self._show_status(f"Loss scan #{seq} running...")

    def _on_loss_scan_cancelled(self, seq):
        self._set_loss_scan_idle()
        self._show_status(
            f"Loss scan #{seq} cancelled — previous loss plot kept."
        )

    def _on_loss_scan_failed(self, seq, message):
        self._set_loss_scan_idle()
        last = (
            message.strip().splitlines()[-1]
            if message and message.strip() else "unknown error"
        )
        self._show_status(f"Loss scan #{seq} failed: {last}")
        self._append_log(f"ERROR: {message}")

    def _on_loss_scan_progress(self, text):
        text = str(text or "")
        if text.strip():
            self._append_log(text)

    def _on_loss_scan_finished(self, seq, result):
        self._set_loss_scan_idle()
        if not isinstance(result, dict) or not result.get("values"):
            self._show_status(
                f"Loss scan #{seq} finished without a usable grid."
            )
            return
        self._loss_scan_result = dict(result)
        self._clear_legend_corners("loss_scan")
        self._view_key = "landscape"
        self._on_view_changed("landscape")
        min_text = getattr(self, "_loss_scan_minimum_text", None)
        summary = (
            f"Loss scan #{seq} finished: {len(result.get('values', []))} "
            f"point(s) for {result.get('param', '')}."
        )
        if min_text:
            summary += f" {min_text}."
        self._show_status(summary)

    @staticmethod
    def _scan_quantity_axis_label(quantity):
        quantity = normalize_scan_quantity(quantity)
        if quantity == "gradient":
            return "dL/dp"
        if quantity == "hessian":
            return "d²L/dp²"
        return "loss"

    def _loss_scan_quantity_arrays(self, result, quantity):
        quantity = normalize_scan_quantity(quantity)
        try:
            values = np.asarray(result.get("values") or [], dtype=float)
            losses = np.asarray(result.get("losses") or [], dtype=float)
        except (TypeError, ValueError):
            values = losses = np.array([], dtype=float)
        n = min(values.size, losses.size)
        values = values[:n]
        losses = losses[:n]
        if quantity == "loss":
            return values, losses, losses
        key = "gradients" if quantity == "gradient" else "hessians"
        raw = result.get(key)
        y = None
        if raw is not None:
            try:
                candidate = np.asarray(raw, dtype=float).ravel()
            except (TypeError, ValueError):
                candidate = None
            if candidate is not None and candidate.size >= n and n:
                y = candidate[:n]
        if y is None:
            gradients, hessians = finite_difference_derivatives(
                values, losses, bounds=result.get("bounds")
            )
            y = gradients if quantity == "gradient" else hessians
        return values, y, losses

    @staticmethod
    def _entry_inferred_value(entry, param):
        candidates = [entry.get(f"{param}_inferred")]
        inferred = entry.get("inferred")
        if isinstance(inferred, dict):
            candidates.append(inferred.get(param))
        for candidate in candidates:
            try:
                value = float(candidate)
            except (TypeError, ValueError):
                continue
            if np.isfinite(value):
                return value
        return None

    def _landscape_entries_and_keys(self):
        if getattr(self, "_live_mode", False):
            entries = self._live_entries()
        else:
            entries = list(getattr(self, "_result_entries", []) or [])
        param_keys = list(getattr(self, "_result_param_keys", []) or [])
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            for param in self._entry_param_names(entry, param_keys):
                if param not in param_keys:
                    param_keys.append(param)
        return entries, param_keys

    def _entry_primary_trajectory_segment(self, entry, segments):
        segments = list(segments or [])
        if not segments:
            return None
        if any(bool(s.get("local_optimization")) for s in segments):
            segment = self._successful_local_start_segment(entry, segments)
            if segment is not None:
                return segment
        return segments[0]

    @staticmethod
    def _entry_final_hessian_diagonal(entry, p_idx):
        if not isinstance(entry, dict) or p_idx is None:
            return None
        if "converged" in entry and not bool(entry.get("converged")):
            return None
        raw = entry.get("hessian")
        if raw is None:
            return None
        try:
            matrix = np.asarray(raw, dtype=float)
        except (TypeError, ValueError):
            return None
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            return None
        try:
            idx = int(p_idx)
        except (TypeError, ValueError):
            return None
        if idx < 0 or idx >= matrix.shape[0]:
            return None
        value = float(matrix[idx, idx])
        return value if np.isfinite(value) else None

    def _landscape_trajectory(self, entry, segment, param, p_idx):
        guess_value = self._entry_initial_value(entry, param)
        inferred_value = self._entry_inferred_value(entry, param)
        xs = np.array([], dtype=float)
        ys = np.array([], dtype=float)
        guess_point = None
        inferred_point = None
        if segment is not None and p_idx is not None:
            vectors = segment.get("vectors") or []
            losses = np.asarray(
                segment.get("losses") if segment.get("losses") is not None
                else [], dtype=float
            ).ravel()
            x_list = []
            for vector in vectors:
                arr = np.asarray(vector, dtype=float).ravel()
                x_list.append(
                    float(arr[p_idx]) if p_idx < arr.size else np.nan
                )
            xs = np.asarray(x_list, dtype=float)
            n = min(xs.size, losses.size)
            if n:
                xs = xs[:n]
                ys = losses[:n]
                if np.isfinite(xs[0]):
                    guess_value = float(xs[0])
                    if np.isfinite(ys[0]):
                        guess_point = (float(xs[0]), float(ys[0]))
                if np.isfinite(xs[-1]):
                    inferred_value = float(xs[-1])
                    if np.isfinite(ys[-1]):
                        inferred_point = (float(xs[-1]), float(ys[-1]))
        return {
            "xs": xs,
            "ys": ys,
            "guess_value": guess_value,
            "inferred_value": inferred_value,
            "guess_point": guess_point,
            "inferred_point": inferred_point,
        }

    def _render_loss_scan_result(self, result=None):
        if not hasattr(self, "loss_scan_plot"):
            return
        if result is None:
            result = self._loss_scan_result
        plot = self.loss_scan_plot
        self._clear_plot(plot)
        plot.getAxis("bottom").setStyle(showValues=True)
        if not isinstance(result, dict):
            if hasattr(self, "loss_scan_legend_label"):
                self.loss_scan_legend_label.setText("")
            self._loss_scan_legend_entries = []
            self._loss_scan_minimum_text = None
            self._schedule_plot_axis_alignment()
            return
        if result is not self._loss_scan_minimum_result:
            self._loss_scan_minimum_result = result
            self._loss_scan_minimum_generation += 1
        param = str(result.get("param") or self._current_loss_scan_param())
        spacing = normalize_scan_spacing(result.get("spacing"))
        quantity = self._current_loss_scan_quantity()
        x, y, losses = self._loss_scan_quantity_arrays(result, quantity)
        use_log = bool(
            spacing == "log"
            and x.size
            and np.all(np.isfinite(x))
            and np.all(x > 0.0)
        )
        plot.setLogMode(x=use_log, y=False)
        plot.setTitle("")
        param_latex = parameter_latex(param, self._parameter_symbols)
        self._set_axis_label(plot, "bottom", param_latex, font_px=14)
        self._set_axis_label(
            plot, "left", self._scan_quantity_axis_label(quantity)
        )
        if quantity == "gradient":
            zero_line = pg.InfiniteLine(
                pos=0.0,
                angle=0,
                movable=False,
                pen=self._trajectory_reference_pen(
                    "#FFFFFF", 2.0, alpha=95
                ),
            )
            zero_line._trace_role = "reference"
            zero_line._zero_gradient_line = True
            plot.addItem(zero_line)

        entries = []

        def add_legend(label, display_label, color, marker,
                       marker_size=None, marker_html=None):
            entry = {
                "label": label,
                "display_label": display_label,
                "color": color,
                "marker": marker,
                "marker_size": marker_size,
            }
            if marker_html:
                entry["marker_html"] = marker_html
            entries.append(entry)

        curve_color = LOSS_PALETTE[0] if LOSS_PALETTE else TEXT
        quantity_word = normalize_scan_quantity(quantity)
        if self._plot_curve(
            plot,
            x,
            y,
            curve_color,
            Qt.PenStyle.SolidLine,
            3.0,
            6.0,
            f"{param} · {quantity_word}",
        ) is not None:
            add_legend(
                "Scan",
                "Scan",
                curve_color,
                "▬",
            )

        active_entries, param_keys = self._landscape_entries_and_keys()
        forbidden_colors = {self._color_key(curve_color)}
        loss_colors = {}
        plot_entries = []
        for run_idx, entry in enumerate(active_entries):
            if not isinstance(entry, dict):
                continue
            param_names = self._entry_param_names(entry, param_keys)
            if param not in param_names:
                continue
            p_idx = self._entry_param_index(entry, param, param_keys)
            if p_idx is None:
                continue
            segments = self._trajectory_segments(entry.get("trajectory"))
            segment = self._entry_primary_trajectory_segment(
                entry, segments
            )
            run_label = self._run_label_for(entry, run_idx)
            run_color = self._loss_color_for(
                entry,
                run_idx,
                loss_colors,
                forbidden_colors,
                palette=SCAN_PASS_PALETTE,
            )
            geometry = self._landscape_trajectory(
                entry, segment, param, p_idx
            )
            geometry["hessian_diagonal"] = (
                self._entry_final_hessian_diagonal(entry, p_idx)
                if quantity == "hessian" else None
            )
            plot_entries.append((run_label, run_color, geometry))

        # Vertical parameter reference lines are visible for every quantity.
        def add_vertical(pos, label, display_label, color, marker="│",
                         pen=None, show_legend=True, marker_size=None,
                         marker_html=None):
            try:
                pos = float(pos)
            except (TypeError, ValueError):
                return
            if not np.isfinite(pos):
                return
            line_pos = pos
            if use_log:
                if pos <= 0.0:
                    return
                line_pos = math.log10(pos)
            line = pg.InfiniteLine(
                pos=line_pos,
                angle=90,
                movable=False,
                pen=pen or pg.mkPen(
                    color, width=2.0, style=Qt.PenStyle.DashLine
                ),
            )
            line._trace_role = "reference"
            plot.addItem(line)
            if show_legend:
                add_legend(
                    label, display_label, color, marker,
                    marker_size=marker_size,
                    marker_html=marker_html,
                )

        try:
            center = float(result.get("center"))
        except (TypeError, ValueError):
            center = None
        if center is not None and np.isfinite(center):
            add_vertical(
                center,
                f"central {param}={self._format_scan_value(center)}",
                f"central {param_latex}="
                f"{self._format_scan_value(center)}",
                MUTED,
                pen=pg.mkPen(
                    MUTED, width=2.0, style=Qt.PenStyle.DashLine
                ),
                show_legend=False,
            )

        try:
            truth = float(result.get("true_value"))
        except (TypeError, ValueError):
            truth = None
        if truth is not None and np.isfinite(truth):
            truth_color = "#FFFFFF"
            add_vertical(
                truth,
                "Truth",
                "Truth",
                truth_color,
                marker="┆",
                pen=self._trajectory_reference_pen(
                    truth_color, 2.5, alpha=230
                ),
                show_legend=True,
            )

        has_inferred_square = (
            normalize_scan_quantity(quantity) != "gradient"
        )
        for run_label, run_color, geometry in plot_entries:
            inferred_value = geometry.get("inferred_value")
            if inferred_value is not None and np.isfinite(
                float(inferred_value)
            ):
                add_vertical(
                    inferred_value,
                    "Inferred",
                    "Inferred",
                    run_color,
                    marker="■" if has_inferred_square else "┆",
                    marker_size=16.0 if has_inferred_square else None,
                    marker_html=_inferred_legend_marker_html(
                        run_color, has_inferred_square
                    ),
                    pen=self._trajectory_reference_pen(
                        run_color, 2.0, alpha=200
                    ),
                    show_legend=True,
                )

        # The final computed Hessian diagonal is marked at each inferred
        # parameter value in Hessian mode when a finite Hessian is available.
        if quantity == "hessian":
            for run_label, run_color, geometry in plot_entries:
                hessian_diagonal = geometry.get("hessian_diagonal")
                inferred_value = geometry.get("inferred_value")
                if hessian_diagonal is None or inferred_value is None:
                    continue
                try:
                    ix = float(inferred_value)
                    iy = float(hessian_diagonal)
                except (TypeError, ValueError):
                    continue
                if not (np.isfinite(ix) and np.isfinite(iy)):
                    continue
                if use_log and ix <= 0.0:
                    continue
                marker = self._plot_marker(
                    plot,
                    ix,
                    iy,
                    run_color,
                    "s",
                    16.0,
                    f"{run_label} · final Hessian",
                    edge_color="#FFFFFF",
                    edge_width=1.5,
                )
                if marker is not None:
                    marker._hessian_marker = True

        # Trajectory curves and guess/inferred point markers are shown only
        # for the Loss quantity.
        if quantity == "loss":
            for run_label, run_color, geometry in plot_entries:
                xs = geometry.get("xs")
                if xs is None:
                    xs = np.array([], dtype=float)
                ys = geometry.get("ys")
                if ys is None:
                    ys = np.array([], dtype=float)
                if xs.size and ys.size:
                    n = min(xs.size, ys.size)
                    tx = np.asarray(xs[:n], dtype=float)
                    ty = np.asarray(ys[:n], dtype=float)
                    mask = np.isfinite(tx) & np.isfinite(ty)
                    if use_log:
                        mask &= tx > 0.0
                    if np.any(mask):
                        if self._plot_curve(
                            plot,
                            tx[mask],
                            ty[mask],
                            run_color,
                            Qt.PenStyle.SolidLine,
                            2.5,
                            5.0,
                            f"{run_label} · pass",
                        ) is not None:
                            add_legend(
                                f"{run_label} · pass",
                                f"{parameter_text(run_label, self._parameter_symbols)}"
                                " · pass",
                                run_color,
                                "▬",
                            )
                guess_point = geometry.get("guess_point")
                if guess_point is not None:
                    gx, gy = guess_point
                    if np.isfinite(gx) and np.isfinite(gy) and (
                        not use_log or gx > 0.0
                    ):
                        self._plot_marker(
                            plot,
                            gx,
                            gy,
                            run_color,
                            "t1",
                            9.0,
                            f"{run_label} · guess",
                        )
                inferred_point = geometry.get("inferred_point")
                if inferred_point is not None:
                    ix, iy = inferred_point
                    if np.isfinite(ix) and np.isfinite(iy) and (
                        not use_log or ix > 0.0
                    ):
                        self._plot_marker(
                            plot,
                            ix,
                            iy,
                            run_color,
                            "s",
                            12.0,
                            f"{run_label} · inferred",
                            edge_color="#FFFFFF",
                            edge_width=1.5,
                        )

        minimum_text = None
        finite_mask = np.isfinite(x) & np.isfinite(y)
        if np.any(finite_mask):
            valid_idx = np.where(finite_mask)[0]
            best_local = int(valid_idx[int(np.argmin(y[finite_mask]))])
            min_value = self._format_scan_value(y[best_local])
            min_param = self._format_scan_value(x[best_local])
            minimum_text = (
                f"min {quantity_word} {min_value} at {param}={min_param}"
            )
            self._show_status(
                f"min {quantity_word} {min_value} at "
                f"{parameter_text(param, self._parameter_symbols)}={min_param}"
            )
            log_key = (self._loss_scan_minimum_generation, quantity)
            if log_key not in self._loss_scan_logged_minima:
                self._append_log(minimum_text)
                self._loss_scan_logged_minima.add(log_key)
        self._loss_scan_minimum_text = minimum_text
        self._loss_scan_legend_entries = entries
        label = getattr(self, "loss_scan_legend_label", None)
        if label is not None:
            label.setText(
                self._legend_rich_text(entries, one_column=True)
            )
        self._position_legends()
        QTimer.singleShot(0, self._position_legends)
        self._sync_plot_view()
        self._schedule_plot_axis_alignment()

    def _active_shared_axis_plots(self):
        key = str(getattr(self, "_view_key", "steps") or "steps")
        if key == "steps":
            return [
                plot for plot in (
                    getattr(self, "value_plot", None),
                    getattr(self, "loss_plot", None),
                )
                if plot is not None
            ]
        if key == "landscape":
            plot = getattr(self, "loss_scan_plot", None)
            return [plot] if plot is not None else []
        return []

    def _align_shared_plot_axes(self, *_args):
        if getattr(self, "_aligning_plot_axes", False):
            return
        plots = self._active_shared_axis_plots()
        if not plots:
            return
        self._aligning_plot_axes = True
        try:
            align_plot_axes(plots, sides=("left", "right"))
            if hasattr(self, "plot_widget"):
                self._position_legends()
        finally:
            self._aligning_plot_axes = False

    def _schedule_plot_axis_alignment(self, *_args):
        timer = getattr(self, "_plot_axis_align_timer", None)
        if timer is None or getattr(self, "_aligning_plot_axes", False):
            return
        if not timer.isActive():
            timer.start()

    def _sync_plot_view(self):
        if not hasattr(self, "plot_stack"):
            return
        key = str(getattr(self, "_view_key", "steps") or "steps")
        if key == "steps":
            page = getattr(self, "steps_page", None)
        elif key == "landscape":
            page = getattr(self, "landscape_page", None)
        else:
            page = getattr(self, "_plugin_view_pages", {}).get(key)
        if page is not None:
            self.plot_stack.setCurrentWidget(page)
        is_steps = key == "steps"
        is_landscape = key == "landscape"
        for name in ("parameter_legend_label", "loss_legend_label"):
            label = getattr(self, name, None)
            if label is not None:
                label.setVisible(is_steps)
        scan_label = getattr(self, "loss_scan_legend_label", None)
        if scan_label is not None:
            scan_label.setVisible(is_landscape)
        self._sync_view_context(key)
        self._position_legends()
        self._schedule_plot_axis_alignment()
        QTimer.singleShot(0, self._position_legends)

    @staticmethod
    def _grid_spec_scale(spec):
        try:
            scale = float(getattr(spec, "display_scale", 1.0) or 1.0)
        except (TypeError, ValueError):
            scale = 1.0
        return scale if scale != 0.0 else 1.0

    def _format_grid_values(self, spec, values):
        scale = self._grid_spec_scale(spec)
        shown = []
        for value in values:
            try:
                display_value = float(value) / scale
            except (TypeError, ValueError):
                shown.append(str(value))
                continue
            if getattr(spec, "integer", False):
                if math.isfinite(display_value):
                    shown.append(str(int(round(display_value))))
                    continue
            shown.append(format_inverse_number(display_value))
        return ", ".join(shown)

    def _parse_grid_text(self, spec, text, label=None):
        prefix = str(label or getattr(spec, "key", "value"))
        raw_text = str(text or "").strip()
        if not raw_text:
            raise ValueError(
                f"{prefix}: enter at least one value."
            )
        tokens = [tok for tok in re.split(r"[,;\s]+", raw_text) if tok]
        if not tokens:
            raise ValueError(
                f"{prefix}: enter at least one value."
            )
        scale = self._grid_spec_scale(spec)
        values = []
        for tok in tokens:
            try:
                raw = float(tok)
            except (TypeError, ValueError):
                raise ValueError(
                    f"{prefix}: {tok!r} is not a number."
                ) from None
            if not np.isfinite(raw):
                raise ValueError(
                    f"{prefix}: values must be finite."
                )
            value = float(raw * scale)
            if getattr(spec, "integer", False):
                if abs(value - round(value)) > 1e-9:
                    raise ValueError(
                        f"{prefix}: {tok!r} must be an integer."
                    )
                value = int(round(value))
            values.append(value)
        return values

    def _parse_grid_cell(self, spec, text, row_no, label):
        raw_text = str(text or "").strip()
        if not raw_text:
            raise ValueError(
                f"{label}: row {row_no} column {spec.key} is empty."
            )
        try:
            raw = float(raw_text)
        except (TypeError, ValueError):
            raise ValueError(
                f"{label}: row {row_no} column {spec.key} "
                f"({raw_text!r}) is not a number."
            ) from None
        if not np.isfinite(raw):
            raise ValueError(
                f"{label}: row {row_no} column {spec.key} must be finite."
            )
        value = float(raw * self._grid_spec_scale(spec))
        if getattr(spec, "integer", False):
            if abs(value - round(value)) > 1e-9:
                raise ValueError(
                    f"{label}: row {row_no} column {spec.key} "
                    "must be an integer."
                )
            value = int(round(value))
        return value

    @staticmethod
    def _batch_label(kind):
        return "External batch" if kind == "ext" else "Simulation batch"

    def _batch_field_label(self, spec):
        key = str(getattr(spec, "key", "value"))
        symbol = parameter_latex(key, self._parameter_symbols)
        scale = self._grid_spec_scale(spec)
        if abs(scale - math.pi) < 1e-9:
            return rf"{symbol} ($\times\pi$)"
        if abs(scale - 1.0) > 1e-12:
            scale_text = format_inverse_number(scale)
            return rf"{symbol} ($\times {scale_text}$)"
        return symbol

    def _batch_actions(self, kind):
        hook = getattr(self.plugin, "batch_actions", None)
        if not callable(hook):
            return []
        try:
            raw_specs = hook(kind) or ()
        except Exception:
            return []
        actions = []
        for spec in raw_specs:
            if isinstance(spec, dict):
                key = spec.get("key")
                label = spec.get("label") or key
                tooltip = spec.get("tooltip", "")
            else:
                key = getattr(spec, "key", None)
                label = getattr(spec, "label", None) or key
                tooltip = getattr(spec, "tooltip", "")
            key = str(key or "").strip()
            if not key:
                continue
            actions.append({
                "key": key,
                "label": str(label or key),
                "tooltip": str(tooltip or ""),
            })
        return actions

    def _build_batch_box(self, kind, title, specs):
        box = QGroupBox(title)
        box.setVisible(bool(specs))
        layout = QVBoxLayout(box)
        layout.setSpacing(6)
        toggle = SegmentedToggle(
            "Product",
            "Rows",
            left_value="product",
            right_value="rows",
        )
        toggle.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        toggle.set_left_tooltip(
            "Give each parameter a comma-separated value list; conditions "
            "are the product of those lists."
        )
        toggle.set_right_tooltip(
            "Edit one full parameter condition per table row."
        )
        extension = (
            "External and simulation batches can then be paired 1-to-1 "
            "or combined as a product."
        )
        toggle.setToolTip(md_latex(
            f"Choose how the {self._batch_label(kind).lower()} is authored. "
            + extension,
            font_px=12,
        ))
        layout.addWidget(toggle)

        # Product editor.
        product_widget = QWidget()
        product_layout = QVBoxLayout(product_widget)
        product_layout.setContentsMargins(0, 0, 0, 0)
        product_layout.setSpacing(4)
        product_layout.addWidget(_rich_label(
            "Parameter lists (comma-separated)",
            font_px=11,
        ))
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(4)
        product_edits = {}
        for row, spec in enumerate(specs):
            label = QLabel()
            label.setTextFormat(Qt.TextFormat.RichText)
            label.setText(parameter_html(
                self._batch_field_label(spec),
                self._parameter_symbols,
                font_px=13,
            ))
            label.setToolTip(parameter_html(
                str(getattr(spec, "label", spec.key)),
                self._parameter_symbols,
                font_px=12,
            ))
            default_values = [getattr(spec, "default", 0.0)]
            edit = QLineEdit(self._format_grid_values(spec, default_values))
            self._prime_batch_product_edit(edit, default_values)
            edit.setPlaceholderText("comma-separated values")
            edit.setToolTip(md_latex(
                f"**{spec.key}** \u2014 enter one or more values separated "
                "by commas, spaces or semicolons.",
                font_px=12,
            ))
            edit.textChanged.connect(
                lambda _text, k=kind: self._update_batch_summary(k)
            )
            edit.editingFinished.connect(
                lambda k=kind, key=spec.key: (
                    self._on_batch_product_finished(k, key)
                )
            )
            grid.addWidget(label, row, 0)
            grid.addWidget(edit, row, 1)
            product_edits[spec.key] = edit
        grid.setColumnStretch(1, 1)
        product_layout.addLayout(grid)
        layout.addWidget(product_widget)

        # Explicit-rows editor.
        rows_widget = QWidget()
        rows_layout = QVBoxLayout(rows_widget)
        rows_layout.setContentsMargins(0, 0, 0, 0)
        rows_layout.setSpacing(4)
        rows_layout.addWidget(_rich_label(
            "Rows (one condition per row)",
            font_px=11,
        ))
        rows_table = QTableWidget(0, len(specs))
        rows_table.setHorizontalHeader(RichTextHeaderView(
            Qt.Orientation.Horizontal,
            rows_table,
            symbols=self._parameter_symbols,
        ))
        rows_table.setHorizontalHeaderLabels([spec.key for spec in specs])
        rows_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        rows_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        rows_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        rows_table.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        rows_table.itemChanged.connect(
            lambda _item, k=kind: self._update_batch_summary(k)
        )
        rows_layout.addWidget(rows_table)
        row_buttons = QHBoxLayout()
        row_buttons.setSpacing(6)
        add_btn = QPushButton("Add")
        remove_btn = QPushButton("Remove")
        action_buttons = []
        for action in self._batch_actions(kind):
            button = QPushButton(action["label"])
            if action["tooltip"]:
                button.setToolTip(md_latex(action["tooltip"], font_px=12))
            action_buttons.append((action["key"], button))
        row_buttons.addWidget(add_btn)
        row_buttons.addWidget(remove_btn)
        for _key, button in action_buttons:
            row_buttons.addWidget(button)
        row_buttons.addStretch(1)
        rows_layout.addLayout(row_buttons)
        layout.addWidget(rows_widget)

        summary = QLabel("")
        summary.setTextFormat(Qt.TextFormat.RichText)
        summary.setWordWrap(True)
        layout.addWidget(summary)

        setattr(self, f"{kind}_batch_toggle", toggle)
        setattr(self, f"{kind}_batch_mode_toggle", toggle)
        setattr(self, f"{kind}_product_widget", product_widget)
        setattr(self, f"{kind}_product_edits", product_edits)
        setattr(self, f"{kind}_rows_widget", rows_widget)
        setattr(self, f"{kind}_rows_table", rows_table)
        setattr(self, f"{kind}_add_row_btn", add_btn)
        setattr(self, f"{kind}_remove_row_btn", remove_btn)
        for key, button in action_buttons:
            setattr(self, f"{kind}_{key}_btn", button)
        setattr(self, f"{kind}_batch_summary", summary)
        if kind == "ext":
            # Compatibility aliases used by older code/tests.
            self.ext_grid_edits = product_edits
            self.ext_grid_summary = summary
            self.ext_grid_rows_table = rows_table

        toggle.changed.connect(
            lambda mode, k=kind: self._on_batch_mode_changed(k, mode)
        )
        add_btn.clicked.connect(
            lambda _checked=False, k=kind: self._add_batch_row(k)
        )
        remove_btn.clicked.connect(
            lambda _checked=False, k=kind: self._remove_batch_row(k)
        )
        for key, button in action_buttons:
            button.clicked.connect(
                lambda _checked=False, k=kind, a=key:
                self._on_batch_action(k, a)
            )
        self._on_batch_mode_changed(kind, "product", populate=False)
        return box

    def _batch_mode(self, kind):
        toggle = getattr(self, f"{kind}_batch_toggle", None)
        if toggle is None:
            return "product"
        try:
            return str(toggle.value() or "product")
        except Exception:
            return "product"

    def _combine_mode(self):
        toggle = getattr(self, "combine_toggle", None)
        if toggle is None:
            return "one_to_one"
        try:
            return str(toggle.value() or "one_to_one")
        except Exception:
            return "one_to_one"

    def _batch_specs(self, kind):
        if kind == "ext":
            return getattr(self, "_ext_grid_specs", []) or []
        return getattr(self, "_sim_grid_specs", []) or []

    def _batch_product_edits(self, kind):
        return getattr(self, f"{kind}_product_edits", {}) or {}

    def _batch_rows_table(self, kind):
        return getattr(self, f"{kind}_rows_table", None)

    def _fit_batch_rows_table_height(self, kind):
        table = self._batch_rows_table(kind)
        if table is None:
            return
        table.ensurePolished()
        header = table.horizontalHeader()
        header_height = (
            0 if header.isHidden() else int(header.sizeHint().height())
        )
        rows_height = 0
        default_row_height = max(
            1, int(table.verticalHeader().defaultSectionSize())
        )
        for row in range(table.rowCount()):
            row_height = max(
                default_row_height,
                int(table.rowHeight(row)),
            )
            hint = table.sizeHintForRow(row)
            if hint > 0:
                row_height = max(row_height, int(hint))
            rows_height += row_height
        frame = 2 * int(table.frameWidth()) + 4
        table.setFixedHeight(
            max(1, header_height + rows_height + frame)
        )

    def _batch_summary_label(self, kind):
        return getattr(self, f"{kind}_batch_summary", None)

    @staticmethod
    def _prime_batch_product_edit(edit, values):
        text = edit.text()
        edit._inverse_display_text = text
        edit._inverse_exact_values = list(values)

    def _set_batch_product_edit(self, edit, spec, values):
        text = self._format_grid_values(spec, values)
        edit.blockSignals(True)
        try:
            edit.setText(text)
        finally:
            edit.blockSignals(False)
        edit._inverse_display_text = text
        edit._inverse_exact_values = list(values)

    def _batch_product_values(self, kind, spec, edit, *, label=None):
        raw_text = edit.text()
        snapshot = getattr(edit, "_inverse_display_text", None)
        exact = getattr(edit, "_inverse_exact_values", None)
        if (
            snapshot is not None
            and raw_text.strip() == str(snapshot).strip()
            and isinstance(exact, (list, tuple))
        ):
            return list(exact)
        return self._parse_grid_text(
            spec,
            raw_text,
            label=label or f"{self._batch_label(kind)}.{spec.key}",
        )

    def _on_batch_product_finished(self, kind, key):
        specs = {spec.key: spec for spec in self._batch_specs(kind)}
        spec = specs.get(key)
        edit = self._batch_product_edits(kind).get(key)
        if spec is None or edit is None:
            return
        raw_text = edit.text()
        snapshot = getattr(edit, "_inverse_display_text", None)
        if snapshot is not None and raw_text.strip() == str(snapshot).strip():
            return
        try:
            values = self._parse_grid_text(
                spec,
                raw_text,
                label=f"{self._batch_label(kind)}.{key}",
            )
        except ValueError:
            old_values = getattr(edit, "_inverse_exact_values", None)
            if old_values is not None:
                self._set_batch_product_edit(edit, spec, old_values)
        else:
            self._set_batch_product_edit(edit, spec, values)
        self._update_batch_summary(kind)

    def _format_batch_row_cell(self, spec, value):
        return self._format_grid_values(spec, [value])

    def _batch_table_item(self, spec, value=None):
        text = (
            "" if value is None
            else self._format_batch_row_cell(spec, value)
        )
        item = QTableWidgetItem(text)
        item.setTextAlignment(
            Qt.AlignmentFlag.AlignRight |
            Qt.AlignmentFlag.AlignVCenter
        )
        if value is not None:
            try:
                if getattr(spec, "integer", False):
                    exact = int(round(float(value)))
                else:
                    exact = float(value)
            except (TypeError, ValueError):
                exact = value
            item.setData(_BATCH_EXACT_ROLE, exact)
            item.setData(_BATCH_DISPLAY_ROLE, text)
        return item

    def _default_batch_row(self, kind, seed_values=None):
        specs = self._batch_specs(kind)
        seed = dict(seed_values or {})
        if not seed:
            for spec in specs:
                edit = self._batch_product_edits(kind).get(spec.key)
                if edit is None:
                    continue
                try:
                    values = self._batch_product_values(
                        kind, spec, edit
                    )
                except ValueError:
                    continue
                if values:
                    seed[spec.key] = values[0]
        row = {}
        for spec in specs:
            value = seed.get(spec.key, getattr(spec, "default", 0.0))
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                numeric = float(getattr(spec, "default", 0.0))
            if getattr(spec, "integer", False):
                row[spec.key] = int(round(numeric))
            else:
                row[spec.key] = float(numeric)
        return row

    def _append_batch_row(self, kind, row):
        table = self._batch_rows_table(kind)
        specs = self._batch_specs(kind)
        if table is None:
            return
        r = table.rowCount()
        table.blockSignals(True)
        try:
            table.insertRow(r)
            for c, spec in enumerate(specs):
                value = row.get(spec.key, getattr(spec, "default", 0.0))
                table.setItem(r, c, self._batch_table_item(spec, value))
        finally:
            table.blockSignals(False)
        self._fit_batch_rows_table_height(kind)

    def _set_batch_rows(self, kind, rows):
        table = self._batch_rows_table(kind)
        if table is None:
            return
        table.blockSignals(True)
        try:
            table.setRowCount(0)
            for row in rows or []:
                if not isinstance(row, dict):
                    continue
                r = table.rowCount()
                table.insertRow(r)
                specs = self._batch_specs(kind)
                for c, spec in enumerate(specs):
                    if spec.key in row and row[spec.key] is not None:
                        item = self._batch_table_item(
                            spec, row[spec.key]
                        )
                    else:
                        item = self._batch_table_item(spec, None)
                    table.setItem(r, c, item)
        finally:
            table.blockSignals(False)
        self._fit_batch_rows_table_height(kind)

    def _add_batch_row(self, kind):
        self._append_batch_row(kind, self._default_batch_row(kind))
        self._update_batch_summary(kind)

    def _remove_batch_row(self, kind):
        table = self._batch_rows_table(kind)
        if table is None or table.rowCount() == 0:
            return
        row = table.currentRow()
        if row < 0 or row >= table.rowCount():
            row = table.rowCount() - 1
        table.blockSignals(True)
        try:
            table.removeRow(row)
        finally:
            table.blockSignals(False)
        self._fit_batch_rows_table_height(kind)
        self._update_batch_summary(kind)

    def _on_batch_mode_changed(self, kind, mode=None, *, populate=True):
        mode = str(mode or self._batch_mode(kind) or "product")
        if mode not in ("product", "rows"):
            mode = "product"
        product_widget = getattr(self, f"{kind}_product_widget", None)
        rows_widget = getattr(self, f"{kind}_rows_widget", None)
        if product_widget is not None:
            product_widget.setVisible(mode == "product")
        if rows_widget is not None:
            rows_widget.setVisible(mode == "rows")
        if mode == "rows" and populate:
            table = self._batch_rows_table(kind)
            if table is not None and table.rowCount() == 0:
                self._append_batch_row(kind, self._default_batch_row(kind))
        self._fit_batch_rows_table_height(kind)
        self._update_batch_summary(kind)

    def _parse_batch_product(self, kind):
        specs = self._batch_specs(kind)
        edits = self._batch_product_edits(kind)
        ranges = {}
        for spec in specs:
            edit = edits.get(spec.key)
            if edit is None:
                continue
            ranges[spec.key] = self._batch_product_values(
                kind,
                spec,
                edit,
                label=f"{self._batch_label(kind)}.{spec.key}",
            )
        return ranges

    def _parse_batch_rows(self, kind):
        specs = self._batch_specs(kind)
        table = self._batch_rows_table(kind)
        label = self._batch_label(kind)
        if table is None or table.rowCount() == 0:
            raise ValueError(
                f"{label}: enter at least one explicit row."
            )
        rows = []
        for r in range(table.rowCount()):
            row = {}
            for c, spec in enumerate(specs):
                item = table.item(r, c)
                text = item.text() if item is not None else ""
                exact = (
                    item.data(_BATCH_EXACT_ROLE)
                    if item is not None else None
                )
                snapshot = (
                    item.data(_BATCH_DISPLAY_ROLE)
                    if item is not None else None
                )
                if (
                    snapshot is not None
                    and exact is not None
                    and text.strip() == str(snapshot).strip()
                ):
                    try:
                        if getattr(spec, "integer", False):
                            row[spec.key] = int(round(float(exact)))
                        else:
                            row[spec.key] = float(exact)
                        continue
                    except (TypeError, ValueError):
                        pass
                row[spec.key] = self._parse_grid_cell(
                    spec, text, r + 1, label
                )
            rows.append(row)
        return rows

    def _validate_batch_payload(self, kind, mode, ranges=None, rows=None):
        hook = getattr(self.plugin, "validate_batch", None)
        if not callable(hook):
            return None
        return hook(
            self,
            kind,
            mode,
            ranges=ranges,
            rows=rows,
            label=self._batch_label(kind),
        )

    def _batch_state(self, kind):
        specs = self._batch_specs(kind)
        label = self._batch_label(kind)
        if not specs:
            return None, {
                "mode": "product",
                "ranges": {},
                "rows": [],
                "count": 1,
            }
        mode = self._batch_mode(kind)
        ranges = {}
        rows = []
        try:
            if mode == "rows":
                rows = self._parse_batch_rows(kind)
                count = len(rows)
            else:
                ranges = self._parse_batch_product(kind)
                count = 1
                for spec in specs:
                    count *= max(1, len(ranges.get(spec.key, [])))
        except ValueError as exc:
            return str(exc), {
                "mode": mode,
                "ranges": {},
                "rows": [],
                "count": None,
            }
        problem = self._validate_batch_payload(
            kind, mode, ranges=ranges, rows=rows
        )
        if problem:
            return problem, {
                "mode": mode,
                "ranges": ranges,
                "rows": rows,
                "count": None,
            }
        return None, {
            "mode": mode,
            "ranges": ranges,
            "rows": rows,
            "count": count,
        }

    def _validated_batch_config(self):
        ext_problem, ext = self._batch_state("ext")
        if ext_problem:
            return ext_problem, {}
        sim_problem, sim = self._batch_state("sim")
        if sim_problem:
            return sim_problem, {}
        combine = self._combine_mode()
        n_ext = ext.get("count", 1)
        n_sim = sim.get("count", 1)
        if combine == "one_to_one" and n_ext != n_sim:
            return (
                "1-to-1 combination requires equal external and "
                f"simulation batch sizes (got {n_ext} external and "
                f"{n_sim} simulation).",
                {},
            )
        return None, {
            "ext_batch_mode": ext.get("mode", "product"),
            "ext_param_ranges": ext.get("ranges", {})
            if ext.get("mode") == "product" else {},
            "ext_param_rows": ext.get("rows", [])
            if ext.get("mode") == "rows" else [],
            "sim_batch_mode": sim.get("mode", "product"),
            "sim_param_ranges": sim.get("ranges", {})
            if sim.get("mode") == "product" else {},
            "sim_param_rows": sim.get("rows", [])
            if sim.get("mode") == "rows" else [],
            "combine_mode": combine,
        }

    def _update_batch_summary(self, kind, *_args):
        summary = self._batch_summary_label(kind)
        problem, state = self._batch_state(kind)
        specs = self._batch_specs(kind)
        if summary is not None:
            if not specs:
                summary.setText("")
            elif problem:
                summary.setText(md_latex(
                    f"**Invalid batch:** {problem}",
                    color=TEXT,
                    font_px=12,
                ))
            elif state.get("mode") == "rows":
                count = state.get("count", 0)
                summary.setText(md_latex(
                    f"**{count} condition(s)** \u2014 "
                    f"{count} explicit row(s)",
                    color=TEXT,
                    font_px=12,
                ))
            else:
                count = state.get("count", 0)
                ranges = state.get("ranges", {})
                parts = [
                    f"{spec.key}: {len(ranges.get(spec.key, []))}"
                    for spec in specs
                ]
                summary.setText(md_latex(
                    f"**{count} condition(s)** \u2014 " + ", ".join(parts),
                    color=TEXT,
                    font_px=12,
                ))
        self._update_combine_summary()

    def _update_combine_summary(self, *_args):
        summary = getattr(self, "combine_summary", None)
        if summary is None:
            return
        ext_problem, ext = self._batch_state("ext")
        sim_problem, sim = self._batch_state("sim")
        problem = ext_problem or sim_problem
        if problem:
            text = f"**Invalid combination:** {problem}"
        else:
            n_ext = ext.get("count", 1)
            n_sim = sim.get("count", 1)
            combine = self._combine_mode()
            if combine == "one_to_one":
                if n_ext != n_sim:
                    text = (
                        "**Invalid combination:** 1-to-1 requires equal "
                        f"batch sizes (got {n_ext} external and {n_sim} "
                        "simulation)."
                    )
                else:
                    text = (
                        f"**{n_ext} condition(s)** \u2014 "
                        "1 external - 1 simulation"
                    )
            else:
                count = n_ext * n_sim
                text = (
                    f"**{count} condition(s)** \u2014 {n_ext} external "
                    f"\u00d7 {n_sim} simulation"
                )
        summary.setText(md_latex(text, color=TEXT, font_px=12))

    def _refresh_batch_summaries(self):
        self._update_batch_summary("ext")
        self._update_batch_summary("sim")
        self._update_combine_summary()

    def _on_combine_mode_changed(self, *_args):
        self._update_combine_summary()

    def _apply_batch_state(
        self,
        kind,
        mode,
        ranges=None,
        rows=None,
        *,
        fallback_ranges=None,
    ):
        specs = self._batch_specs(kind)
        if not specs:
            return
        mode = "rows" if str(mode or "").strip().lower() in (
            "rows", "row", "explicit", "explicit_rows", "linear"
        ) else "product"
        ranges = dict(ranges or {})
        fallback_ranges = dict(fallback_ranges or {})
        edits = self._batch_product_edits(kind)
        for spec in specs:
            values = ranges.get(spec.key)
            if not isinstance(values, (list, tuple)) or not values:
                values = fallback_ranges.get(spec.key)
            if not isinstance(values, (list, tuple)) or not values:
                values = [getattr(spec, "default", 0.0)]
            edit = edits.get(spec.key)
            if edit is None:
                continue
            self._set_batch_product_edit(edit, spec, values)
        row_list = [
            dict(row) for row in (rows or []) if isinstance(row, dict)
        ]
        if mode == "rows" and not row_list:
            row_list = [self._default_batch_row(kind)]
        self._set_batch_rows(kind, row_list)
        toggle = getattr(self, f"{kind}_batch_toggle", None)
        if toggle is not None:
            toggle.set_value(mode, emit=False)
        self._on_batch_mode_changed(kind, mode, populate=False)

    def _on_panel_values_changed(self, *_args):
        # Internal truth values no longer populate the batch editors; keep
        # combination summaries in sync when the panel changes.
        self._update_combine_summary()
        self._sync_loss_scan_truth()

    def _on_passes_ui_changed(self, *_args):
        self._update_combine_summary()

    # -------------------------------------------------------- section presets
    def _section_payload(self, section):
        fmt = self._SECTION_FORMATS.get(section)
        if fmt is None:
            raise ValueError(f"Unknown inverse section `{section}`.")
        if section == "ground_truth":
            return {
                "format": fmt,
                "true_params": dict(self.true_panel.values()),
            }
        if section == "experimental":
            payload = {"format": fmt}
            for kind in ("ext", "sim"):
                mode = self._batch_mode(kind)
                payload[f"{kind}_batch_mode"] = mode
                if mode == "rows":
                    payload[f"{kind}_param_ranges"] = {}
                    payload[f"{kind}_param_rows"] = self._parse_batch_rows(
                        kind
                    )
                else:
                    payload[f"{kind}_param_ranges"] = (
                        self._parse_batch_product(kind)
                    )
                    payload[f"{kind}_param_rows"] = []
            payload["combine_mode"] = self._combine_mode()
            return payload
        if section == "passes":
            return {
                "format": fmt,
                "passes": self._table_to_passes(),
            }
        if section == "inference":
            return {
                "format": fmt,
                "passes": self._table_to_passes(),
                "optimizer": self._current_optimizer(),
                "optimizer_kwargs": self._current_optimizer_kwargs(),
                "compute_hessian": bool(self.compute_hess_cb.isChecked()),
            }
        raise ValueError(f"Unknown inverse section `{section}`.")

    def _set_passes_specs(self, specs):
        if not isinstance(specs, (list, tuple)):
            raise ValueError("Inference passes must be a JSON list.")
        clean = []
        for spec in specs:
            if not isinstance(spec, dict):
                raise ValueError(
                    "Each inference pass must be a JSON object."
                )
            clean.append(dict(spec))
        self._clear_table()
        for spec in clean:
            self._add_pass_spec(spec)
        self._on_passes_ui_changed()
        self._sync_parameter_tabs(self._pass_table_param_keys())

    def _apply_section_payload(self, section, payload):
        expected = self._SECTION_FORMATS.get(section)
        if expected is None:
            raise ValueError(f"Unknown inverse section `{section}`.")
        if not isinstance(payload, dict):
            raise ValueError("Section JSON must contain an object.")
        actual = payload.get("format")
        if actual != expected:
            raise ValueError(
                f"Expected a `{expected}` JSON file, got `{actual}`."
            )
        if section == "ground_truth":
            values = payload.get("true_params")
            if not isinstance(values, dict):
                raise ValueError(
                    "Ground-truth JSON must contain a 'true_params' "
                    "object."
                )
            self.true_panel.set_values(values, emit=False)
            self._sync_loss_scan_truth()
            return
        if section == "experimental":
            from inference.inverse_gui.schema import (
                normalize_batch_mode,
                normalize_combine_mode,
            )

            for kind in ("ext", "sim"):
                mode = normalize_batch_mode(
                    payload.get(f"{kind}_batch_mode"),
                    default="product",
                )
                ranges = payload.get(f"{kind}_param_ranges") or {}
                rows = payload.get(f"{kind}_param_rows") or []
                if not isinstance(ranges, dict):
                    raise ValueError(
                        f"Experimental JSON field '{kind}_param_ranges' "
                        "must be an object."
                    )
                if not isinstance(rows, list):
                    raise ValueError(
                        f"Experimental JSON field '{kind}_param_rows' "
                        "must be a list."
                    )
                self._apply_batch_state(kind, mode, ranges, rows)
            combine = normalize_combine_mode(
                payload.get("combine_mode"), default="one_to_one"
            )
            if getattr(self, "combine_toggle", None) is not None:
                self.combine_toggle.set_value(combine, emit=False)
            self._refresh_batch_summaries()
            return
        if section == "passes":
            if "passes" not in payload:
                raise ValueError(
                    "Passes JSON must contain a 'passes' list."
                )
            self._set_passes_specs(payload.get("passes"))
            return
        if section == "inference":
            if "passes" in payload:
                self._set_passes_specs(payload.get("passes"))
            optimizer = payload.get("optimizer")
            if optimizer is not None:
                optimizer = str(optimizer or "")
                if optimizer:
                    self._optimizer_values_cache.clear()
                    self._optimizer_local_cache.clear()
                    self._optimizer_panel_syncing = True
                    try:
                        self._select_optimizer(optimizer)
                        self._fit_optimizer_combo()
                    finally:
                        self._optimizer_panel_syncing = False
                    self._apply_optimizer_panel_config(
                        optimizer, payload.get("optimizer_kwargs")
                    )
                else:
                    self._apply_optimizer_panel_config(
                        self._current_optimizer(),
                        payload.get("optimizer_kwargs"),
                    )
            elif "optimizer_kwargs" in payload:
                self._apply_optimizer_panel_config(
                    self._current_optimizer(),
                    payload.get("optimizer_kwargs"),
                )
            if "compute_hessian" in payload:
                self.compute_hess_cb.setChecked(
                    bool(payload.get("compute_hessian"))
                )
            return
        raise ValueError(f"Unknown inverse section `{section}`.")

    def _save_section_preset(self, section):
        title = self._SECTION_TITLES.get(section, str(section))
        filename, _ = QFileDialog.getSaveFileName(
            self,
            f"Save {title.lower()}",
            f"rheoflag_inverse_{section}.json",
            "JSON file (*.json);;All files (*)",
        )
        if not filename:
            return
        path = Path(filename)
        if path.suffix.lower() != ".json":
            path = path.with_suffix(".json")
        try:
            payload = self._section_payload(section)
            with open(path, "w") as handle:
                json.dump(payload, handle, indent=2)
            self._show_status(
                f"{title} saved to `{path.name}`.", 5000
            )
        except Exception as exc:
            QMessageBox.critical(
                self, f"Save {title.lower()} error", str(exc)
            )

    def _browse_section_preset(self, section):
        title = self._SECTION_TITLES.get(section, str(section))
        filename, _ = QFileDialog.getOpenFileName(
            self,
            f"Load {title.lower()}",
            "",
            "JSON file (*.json);;All files (*)",
        )
        if not filename:
            return
        try:
            with open(filename) as handle:
                payload = json.load(handle)
            self._apply_section_payload(section, payload)
            self._show_status(
                f"{title} loaded from `{Path(filename).name}`.", 5000
            )
        except Exception as exc:
            QMessageBox.critical(
                self, f"Load {title.lower()} error", str(exc)
            )

    def _apply_section_preset(self, section, key):
        catalog = self._preset_catalog(section)
        key = str(key)
        if key not in catalog:
            title = self._SECTION_TITLES.get(section, str(section))
            self._show_status(
                f"Unknown {title.lower()} preset `{key}`.", 5000
            )
            return False
        if section == "passes":
            payload = {
                "format": self._SECTION_FORMATS["passes"],
                "passes": [dict(spec) for spec in catalog[key]],
            }
        else:
            payload = dict(catalog[key])
            payload["format"] = self._SECTION_FORMATS[section]
        try:
            self._apply_section_payload(section, payload)
        except Exception as exc:
            title = self._SECTION_TITLES.get(section, str(section))
            QMessageBox.critical(
                self, f"Load {title.lower()} preset error", str(exc)
            )
            return False
        labels = {
            str(preset_key): str(label)
            for label, preset_key in self._preset_menu_items(section)
        }
        label = labels.get(key, key)
        title = self._SECTION_TITLES.get(section, str(section))
        self._show_status(
            f"Loaded {title.lower()} preset: **{label}**", 5000
        )
        return True

    def _apply_ground_truth_preset(self, key):
        return self._apply_section_preset("ground_truth", key)

    def _apply_inverse_preset(self, key):
        catalog = self._preset_catalog("inverse")
        preset = catalog.get(str(key))
        if not isinstance(preset, dict):
            self._show_status(f"Unknown inverse preset `{key}`.", 5000)
            return False
        payload = dict(preset)
        label = str(payload.pop("label", key))
        try:
            config_cls = type(self.config)
            cfg = config_cls.from_dict(payload)
            self.config = cfg
            self._apply_config_to_ui(cfg)
        except Exception as exc:
            QMessageBox.critical(self, "Load preset error", str(exc))
            return False
        self._show_status(
            f"Loaded inverse preset: **{label}**", 5000
        )
        return True

    # ------------------------------------------------------------------ passes table
    def _fit_passes_table_height(self):
        table = getattr(self, "passes_table", None)
        if table is None:
            return
        if table.rowCount() != 5:
            table.setRowCount(5)
        row_heights = []
        for row in range(5):
            needed = 28
            for col in range(table.columnCount()):
                widget = table.cellWidget(row, col)
                if widget is not None:
                    needed = max(needed, widget.sizeHint().height() + 2)
            row_heights.append(needed)
            table.setRowHeight(row, needed)
        height = table.frameWidth() * 2 + sum(row_heights)
        table.setFixedHeight(height)
        pass_box = getattr(self, "pass_box", None)
        if pass_box is not None and pass_box.layout() is not None:
            content_layout = getattr(pass_box, "content_layout", None)
            if callable(content_layout):
                content_layout().activate()
            pass_box.layout().activate()
            pass_box.updateGeometry()

    def _optimizer_labels(self):
        hook = getattr(self.plugin, "optimizer_labels", None)
        if not callable(hook):
            return {}
        try:
            return {
                str(key): str(label)
                for key, label in dict(hook() or {}).items()
            }
        except Exception:
            return {}

    def _select_optimizer(self, key):
        combo = getattr(self, "opt_combo", None)
        if combo is None:
            return
        key = str(key or "")
        if not key:
            return
        idx = combo.findData(key)
        if idx < 0:
            labels = self._optimizer_labels()
            combo.addItem(labels.get(key, key), key)
            idx = combo.findData(key)
        combo.setCurrentIndex(idx)

    def _current_optimizer(self):
        combo = getattr(self, "opt_combo", None)
        if combo is None:
            return ""
        data = combo.currentData()
        return str(data) if data else combo.currentText()

    def _fit_optimizer_combo(self):
        combo = getattr(self, "opt_combo", None)
        if combo is None:
            return
        fm = combo.fontMetrics()
        texts = [combo.itemText(i) for i in range(combo.count())]
        text_width = max([fm.horizontalAdvance(t) for t in texts] or [0])
        combo.setFixedWidth(int(text_width + 36))

    # ------------------------------------------------------- optimizer panel
    def _plugin_optimizer_schema(self, optimizer, local_minimizer=None):
        hook = getattr(self.plugin, "optimizer_parameter_schema", None)
        if not callable(hook):
            return None
        optimizer = str(optimizer or "")
        try:
            if local_minimizer is not None:
                schema = hook(
                    optimizer, local_minimizer=str(local_minimizer)
                )
            else:
                schema = hook(optimizer)
        except TypeError:
            try:
                schema = hook(optimizer)
            except Exception:
                return None
        except Exception:
            return None
        if isinstance(schema, ParameterSchema):
            return schema
        if schema is None:
            return None
        return schema

    def _clear_optimizer_panel(self):
        panel = getattr(self, "_optimizer_panel", None)
        if panel is not None:
            try:
                panel.valueChanged.disconnect(
                    self._on_optimizer_panel_changed
                )
            except Exception:
                pass
            layout = getattr(self, "opt_layout", None)
            if layout is not None:
                layout.removeWidget(panel)
            panel.setParent(None)
            panel.deleteLater()
            self._optimizer_panel = None
            self.opt_panel = None
            self.optimizer_panel = None
        self._optimizer_panel_optimizer = ""
        self._optimizer_panel_method = None

    def _cache_optimizer_panel_values(self):
        panel = getattr(self, "_optimizer_panel", None)
        optimizer = getattr(self, "_optimizer_panel_optimizer", "")
        if panel is None or not optimizer:
            return {}
        values = dict(panel.values())
        self._optimizer_values_cache[optimizer] = dict(values)
        method = values.get("local_minimizer")
        if method:
            self._optimizer_local_cache[
                (optimizer, str(method))
            ] = dict(values)
        return values

    def _rebuild_optimizer_panel(
        self, optimizer=None, local_minimizer=None, values=None
    ):
        optimizer = str(optimizer or self._current_optimizer() or "")
        cached = self._optimizer_values_cache.get(optimizer)
        if local_minimizer is None and isinstance(values, dict):
            local_minimizer = values.get("local_minimizer")
        if local_minimizer is None and isinstance(cached, dict):
            local_minimizer = cached.get("local_minimizer")
        schema = self._plugin_optimizer_schema(optimizer, local_minimizer)
        self._clear_optimizer_panel()
        self._optimizer_panel_optimizer = optimizer
        specs = tuple(getattr(schema, "specs", ()) or ()) if schema else ()
        if not specs:
            return
        panel = ParameterPanel(
            schema,
            compact=True,
            value_formatter=format_inverse_number,
        )
        self._optimizer_panel = panel
        self.opt_panel = panel
        self.optimizer_panel = panel
        method = None
        for spec in specs:
            if getattr(spec, "key", "") == "local_minimizer":
                method = str(
                    getattr(spec, "default", "") or "L-BFGS-B"
                )
                break
        self._optimizer_panel_method = method
        base = dict(panel.values())
        source = values if isinstance(values, dict) else cached
        if isinstance(source, dict):
            for key, value in source.items():
                if key in base:
                    base[key] = value
        panel.set_values(base, emit=False)
        panel.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        layout = getattr(self, "opt_layout", None)
        if layout is not None:
            # Keep the Hessian checkbox below the optimizer controls (and
            # therefore below the Local minimizer section) on every rebuild.
            layout.insertWidget(0, panel)
        else:
            panel.setParent(self.opt_box)
            panel.show()
        panel.valueChanged.connect(self._on_optimizer_panel_changed)
        final_values = dict(panel.values())
        self._optimizer_values_cache[optimizer] = dict(final_values)
        if method:
            self._optimizer_local_cache[(optimizer, method)] = (
                dict(final_values)
            )

    def _on_optimizer_combo_changed(self, *_args):
        if getattr(self, "_optimizer_panel_syncing", False):
            return
        self._cache_optimizer_panel_values()
        self._rebuild_optimizer_panel(self._current_optimizer())

    def _on_optimizer_panel_changed(self, values):
        if getattr(self, "_optimizer_panel_syncing", False):
            return
        values = dict(values or {})
        optimizer = getattr(self, "_optimizer_panel_optimizer", "")
        old_method = getattr(self, "_optimizer_panel_method", None)
        new_method = values.get("local_minimizer")
        method_changed = bool(
            optimizer
            and old_method is not None
            and new_method is not None
            and str(new_method) != str(old_method)
        )
        if optimizer:
            previous = self._optimizer_values_cache.get(optimizer)
            if method_changed:
                # Keep the edited controls of the method we are leaving.
                if isinstance(previous, dict):
                    self._optimizer_local_cache[
                        (optimizer, str(old_method))
                    ] = dict(previous)
            elif old_method:
                self._optimizer_local_cache[
                    (optimizer, str(old_method))
                ] = dict(values)
            self._optimizer_values_cache[optimizer] = dict(values)
        if method_changed:
            method = str(new_method)
            self._optimizer_panel_syncing = True
            try:
                schema = self._plugin_optimizer_schema(optimizer, method)
                base = (
                    dict(schema.default_values())
                    if schema is not None else {}
                )
                # Preserve global optimizer controls while swapping the
                # method-specific local minimizer controls.
                for key, value in values.items():
                    if (
                        key in base
                        and key != "local_minimizer"
                        and not str(key).startswith("local_")
                    ):
                        base[key] = value
                if "local_minimizer" in base:
                    base["local_minimizer"] = method
                cached_method = self._optimizer_local_cache.get(
                    (optimizer, method)
                )
                if isinstance(cached_method, dict):
                    for key, value in cached_method.items():
                        if (
                            key in base
                            and key != "local_minimizer"
                            and str(key).startswith("local_")
                        ):
                            base[key] = value
                self._rebuild_optimizer_panel(
                    optimizer, method, values=base
                )
            finally:
                self._optimizer_panel_syncing = False

    def _apply_optimizer_panel_config(self, optimizer, optimizer_kwargs):
        optimizer = str(optimizer or self._current_optimizer() or "")
        if not optimizer:
            return
        values = None
        hook = getattr(self.plugin, "optimizer_parameter_values", None)
        if callable(hook):
            try:
                raw = hook(optimizer, optimizer_kwargs)
            except Exception:
                raw = None
            if isinstance(raw, dict):
                values = dict(raw)
        method = values.get("local_minimizer") if values else None
        self._rebuild_optimizer_panel(optimizer, method, values=values)

    def _current_optimizer_kwargs(self):
        panel = getattr(self, "_optimizer_panel", None)
        if panel is None:
            return None
        optimizer = self._current_optimizer()
        if optimizer != getattr(self, "_optimizer_panel_optimizer", ""):
            return None
        hook = getattr(self.plugin, "optimizer_parameter_kwargs", None)
        if not callable(hook):
            return None
        try:
            payload = hook(optimizer, dict(panel.values()))
        except Exception:
            return None
        if not isinstance(payload, dict) or not payload:
            return None
        return payload

    def _clear_table(self):
        self.passes_table.setColumnCount(0)
        self._fit_passes_table_height()

    def _plugin_default_initial_guess(self, params):
        hook = getattr(self.plugin, "default_initial_guess", None)
        if callable(hook):
            try:
                raw = hook(list(params)) or {}
            except Exception:
                raw = {}
        else:
            raw = {}
        out = {}
        for key, value in dict(raw or {}).items():
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(number):
                out[str(key)] = number
        return out

    @staticmethod
    def _finite_numeric_mapping(mapping):
        out = {}
        for key, value in dict(mapping or {}).items():
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(number):
                out[str(key)] = number
        return out

    @staticmethod
    def _ordered_finite_mapping(mapping, params=None):
        finite = InverseWindow._finite_numeric_mapping(mapping)
        ordered = {}
        for key in (params or []):
            key = str(key)
            if key in finite and key not in ordered:
                ordered[key] = finite[key]
        for key, value in finite.items():
            if key not in ordered:
                ordered[key] = value
        return ordered

    @staticmethod
    def _fixed_exact_mapping(mapping):
        out = {}
        for key, value in dict(mapping or {}).items():
            try:
                out[str(key)] = float(value)
            except (TypeError, ValueError):
                out[str(key)] = value
        return out

    @staticmethod
    def _mapping_widget_matches_display(widget):
        if widget is None:
            return False
        snapshot = getattr(widget, "_inverse_display_text", None)
        return (
            snapshot is not None
            and widget.text().strip() == str(snapshot).strip()
        )

    @staticmethod
    def _set_mapping_widget(widget, text, mapping):
        if widget is None:
            return
        text = str(text)
        widget.blockSignals(True)
        try:
            widget.setText(text)
        finally:
            widget.blockSignals(False)
        widget._inverse_display_text = text
        widget._inverse_exact_mapping = dict(mapping or {})

    @staticmethod
    def _format_guess_mapping(mapping, params=None):
        ordered = InverseWindow._ordered_finite_mapping(mapping, params)
        return ", ".join(
            f"{key}={format_inverse_number(value)}"
            for key, value in ordered.items()
        )

    @staticmethod
    def _parse_guess_text(text, params=None, label="Pass"):
        raw_text = str(text or "").strip()
        if not raw_text or raw_text in ("—", "-"):
            return {}
        tokens = [tok for tok in re.split(r"[,;\s]+", raw_text) if tok]
        out = {}
        allowed = [str(p) for p in (params or [])]
        for token in tokens:
            if "=" not in token:
                raise ValueError(
                    f"{label}: initial guess {token!r} must use key=value."
                )
            key, raw_value = token.split("=", 1)
            key = key.strip()
            raw_value = raw_value.strip()
            if not key:
                raise ValueError(
                    f"{label}: initial guess {token!r} has no parameter name."
                )
            if allowed and key not in allowed:
                raise ValueError(
                    f"{label}: initial guess parameter {key!r} is not "
                    "inferred in this pass."
                )
            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                raise ValueError(
                    f"{label}: initial guess {key}={raw_value!r} is not "
                    "a number."
                ) from None
            if not np.isfinite(value):
                raise ValueError(
                    f"{label}: initial guess {key} must be finite."
                )
            out[key] = value
        return out

    def _add_row(self, name, params, data_subset, fixed,
                 initial_guess=None):
        c = self.passes_table.columnCount()
        self.passes_table.insertColumn(c)
        param_names = [
            part.strip() for part in str(params or "").split(",")
            if part.strip()
        ]
        defaults = self._plugin_default_initial_guess(param_names)
        guess_map = dict(defaults)
        if isinstance(initial_guess, dict):
            guess_map.update(initial_guess)
        w_name = QLineEdit(name)
        w_params = RichTextLineEdit(
            params, symbols=self._parameter_symbols
        )
        w_subset = RichTextComboBox(symbols=self._parameter_symbols)
        w_subset.addItems([
            label for _key, label in self._pass_filter_options
        ] or ["all data"])
        if data_subset:
            if w_subset.findText(data_subset) >= 0:
                w_subset.setCurrentText(data_subset)
            else:
                filter_key = self._subset_to_filter(data_subset)
                label = self._filter_to_subset(filter_key)
                if w_subset.findText(label) >= 0:
                    w_subset.setCurrentText(label)
        guess_exact = self._ordered_finite_mapping(
            guess_map, param_names
        )
        guess_text = self._format_guess_mapping(guess_exact, param_names)
        w_guess = RichTextLineEdit(
            guess_text, symbols=self._parameter_symbols
        )
        w_guess._inverse_display_text = guess_text
        w_guess._inverse_exact_mapping = dict(guess_exact)
        w_guess.setPlaceholderText("param=value, ...")
        w_guess.setToolTip(md_latex(
            "Per-pass initial guess as comma-separated `param=value` pairs. "
            "Leave blank to use plugin defaults.",
            font_px=12,
        ))
        if isinstance(fixed, dict):
            fixed_exact = self._fixed_exact_mapping(fixed)
            fixed_text = self._fixed_to_text(fixed_exact)
        else:
            fixed_text = str(fixed or "").strip() or "—"
            fixed_exact = self._text_to_fixed(fixed_text)
        w_fixed = RichTextLineEdit(
            fixed_text, symbols=self._parameter_symbols
        )
        w_fixed._inverse_display_text = fixed_text
        w_fixed._inverse_exact_mapping = dict(fixed_exact)
        self.passes_table.setCellWidget(0, c, w_name)
        self.passes_table.setCellWidget(1, c, w_params)
        self.passes_table.setCellWidget(2, c, w_subset)
        self.passes_table.setCellWidget(3, c, w_guess)
        self.passes_table.setCellWidget(4, c, w_fixed)
        w_subset.currentTextChanged.connect(self._on_passes_ui_changed)
        w_guess.editingFinished.connect(
            lambda w=w_guess: self._finish_guess_edit(w)
        )
        w_fixed.editingFinished.connect(
            lambda w=w_fixed: self._finish_fixed_edit(w)
        )
        self.passes_table.setCurrentCell(0, c)
        self._fit_passes_table_height()

    def _subset_to_filter(self, text):
        text = str(text or "").strip()
        for key, label in self._pass_filter_options:
            if text in (key, label):
                return key
        hook = getattr(self.plugin, "normalize_pass_filter", None)
        if callable(hook):
            key = hook(text)
            if key and any(key == k for k, _label in self._pass_filter_options):
                return key
        keys = [key for key, _label in self._pass_filter_options]
        if "all" in keys or not keys:
            return "all"
        return keys[0]

    def _filter_to_subset(self, f):
        for key, label in self._pass_filter_options:
            if f == key:
                return label
        hook = getattr(self.plugin, "pass_filter_label", None)
        if callable(hook):
            label = hook(f)
            if label:
                return str(label)
        if self._pass_filter_options:
            return self._pass_filter_options[0][1]
        return "all data"

    @staticmethod
    def _fixed_to_text(d):
        items = list(dict(d or {}).items())
        if not items:
            return "—"
        parts = []
        for key, value in items:
            try:
                number = float(value)
            except (TypeError, ValueError):
                parts.append(f"{key}={value}")
                continue
            parts.append(f"{key}={format_inverse_number(number)}")
        return ", ".join(parts)

    def _text_to_fixed(self, text):
        text = str(text or "").strip()
        if not text or text in ("—", "-"):
            return {}
        out = {}
        for part in text.split(","):
            part = part.strip()
            if "=" not in part:
                continue
            k, v = part.split("=", 1)
            try:
                out[k.strip()] = float(v.strip())
            except ValueError:
                out[k.strip()] = v.strip()
        return out

    @staticmethod
    def _parse_fixed_text(text, label="Pass"):
        raw_text = str(text or "").strip()
        if not raw_text or raw_text in ("—", "-"):
            return {}
        out = {}
        for part in raw_text.split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                raise ValueError(
                    f"{label}: fixed parameter {part!r} must use key=value."
                )
            key, raw_value = part.split("=", 1)
            key = key.strip()
            raw_value = raw_value.strip()
            if not key:
                raise ValueError(
                    f"{label}: fixed parameter {part!r} has no parameter name."
                )
            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                raise ValueError(
                    f"{label}: fixed parameter {key}={raw_value!r} is not "
                    "a number."
                ) from None
            if not np.isfinite(value):
                raise ValueError(
                    f"{label}: fixed parameter {key} must be finite."
                )
            out[key] = value
        return out

    def _pass_widget_context(self, widget, row):
        table = getattr(self, "passes_table", None)
        if table is None:
            return [], "Pass"
        for c in range(table.columnCount()):
            if table.cellWidget(row, c) is not widget:
                continue
            name_widget = table.cellWidget(0, c)
            params_widget = table.cellWidget(1, c)
            name = (
                name_widget.text().strip()
                if name_widget is not None else ""
            ) or f"Pass {c+1}"
            params = [
                part.strip()
                for part in (
                    params_widget.text()
                    if params_widget is not None else ""
                ).split(",")
                if part.strip()
            ]
            return params, name
        return [], "Pass"

    def _finish_guess_edit(self, widget):
        if widget is None or self._mapping_widget_matches_display(widget):
            return
        params, name = self._pass_widget_context(widget, 3)
        old_text = getattr(widget, "_inverse_display_text", None)
        old_exact = getattr(widget, "_inverse_exact_mapping", None)
        try:
            mapping = self._parse_guess_text(
                widget.text(), params=params, label=f"Pass '{name}'"
            )
        except ValueError:
            if old_text is not None:
                self._set_mapping_widget(
                    widget, old_text, old_exact or {}
                )
            return
        self._set_mapping_widget(
            widget,
            self._format_guess_mapping(mapping, params),
            mapping,
        )

    def _finish_fixed_edit(self, widget):
        if widget is None or self._mapping_widget_matches_display(widget):
            return
        _params, name = self._pass_widget_context(widget, 4)
        old_text = getattr(widget, "_inverse_display_text", None)
        old_exact = getattr(widget, "_inverse_exact_mapping", None)
        try:
            mapping = self._parse_fixed_text(
                widget.text(), label=f"Pass '{name}'"
            )
        except ValueError:
            if old_text is not None:
                self._set_mapping_widget(
                    widget, old_text, old_exact or {}
                )
            return
        self._set_mapping_widget(
            widget, self._fixed_to_text(mapping), mapping
        )

    def _guess_mapping_from_widget(self, widget, params=None, label="Pass"):
        if widget is None:
            return {}
        if self._mapping_widget_matches_display(widget):
            exact = getattr(widget, "_inverse_exact_mapping", None)
            if isinstance(exact, dict):
                if not params or all(
                    str(key) in [str(p) for p in params] for key in exact
                ):
                    return self._ordered_finite_mapping(exact, params)
        return self._parse_guess_text(
            widget.text(), params=params, label=label
        )

    def _fixed_mapping_from_widget(self, widget):
        if widget is None:
            return {}
        if self._mapping_widget_matches_display(widget):
            exact = getattr(widget, "_inverse_exact_mapping", None)
            if isinstance(exact, dict):
                return dict(exact)
        return self._text_to_fixed(widget.text())

    def _add_pass_spec(self, spec):
        spec = dict(spec or {})
        params = spec.get("params", [])
        if isinstance(params, (list, tuple)):
            params_text = ", ".join(str(p) for p in params)
        else:
            params_text = str(params)
        fixed = spec.get("fixed_params") or {}
        fixed_value = (
            dict(fixed) if isinstance(fixed, dict)
            else self._fixed_to_text(fixed)
        )
        self._add_row(
            str(spec.get("name", "Pass")),
            params_text,
            self._filter_to_subset(spec.get("data_filter", "all")),
            fixed_value,
            initial_guess=spec.get("initial_guess"),
        )

    def _apply_pass_preset(self, key):
        if key is None:
            self._clear_passes()
            return None
        return self._apply_section_preset("passes", str(key))

    def _set_passes_from_config(self, config):
        hook = getattr(self.plugin, "passes_from_config", None)
        if callable(hook):
            passes = list(hook(config) or [])
        else:
            passes = list(getattr(config, "passes", []) or [])
        self._set_passes_specs(passes)

    def _clear_passes(self):
        self._clear_table()
        self._on_passes_ui_changed()

    def _add_pass_row(self):
        self._add_row("New pass", "", "all data", {})
        self._on_passes_ui_changed()

    def _remove_pass_row(self):
        col = self.passes_table.currentColumn()
        if col < 0 and self.passes_table.columnCount():
            col = self.passes_table.columnCount() - 1
        if col >= 0:
            self.passes_table.removeColumn(col)
            self._fit_passes_table_height()
            self._on_passes_ui_changed()

    def _table_to_passes(self):
        passes = []
        for c in range(self.passes_table.columnCount()):
            name_widget = self.passes_table.cellWidget(0, c)
            params_widget = self.passes_table.cellWidget(1, c)
            subset_widget = self.passes_table.cellWidget(2, c)
            guess_widget = self.passes_table.cellWidget(3, c)
            fixed_widget = self.passes_table.cellWidget(4, c)
            name = (
                name_widget.text().strip()
                if name_widget is not None else ""
            ) or f"Pass {c+1}"
            params = [
                x.strip()
                for x in (
                    params_widget.text()
                    if params_widget is not None else ""
                ).split(",")
                if x.strip()
            ]
            subset = (
                subset_widget.currentText()
                if subset_widget is not None else "all data"
            )
            initial_guess = self._guess_mapping_from_widget(
                guess_widget,
                params=params,
                label=f"Pass '{name}'",
            )
            fixed = self._fixed_mapping_from_widget(fixed_widget)
            passes.append({
                "name": name,
                "params": params,
                "data_filter": self._subset_to_filter(subset),
                "initial_guess": initial_guess,
                "fixed_params": fixed,
            })
        return passes

    # ------------------------------------------------------------------ config
    def _build_config(self) -> dict:
        true_vals = dict(self.true_panel.values())
        passes = self._table_to_passes()
        batch_problem, batch = self._validated_batch_config()
        if batch_problem:
            raise ValueError(batch_problem)
        initial_kind = str(
            true_vals.get("initial_kind")
            or getattr(self.config, "initial_kind", "")
            or ""
        )
        config = dict(self.plugin.build_workflow_payload(
            true_params=true_vals,
            passes=passes,
            initial_kind=initial_kind,
            compute_hessian=bool(self.compute_hess_cb.isChecked()),
            optimizer=self._current_optimizer(),
            optimizer_kwargs=self._current_optimizer_kwargs(),
            checkpoint_str=(
                self._checkpoint_str.strip() or self._default_checkpoint
            ),
            ground_truth_mode="synthetic",
            ground_truth_file="",
            ext_batch_mode=batch["ext_batch_mode"],
            ext_param_ranges=batch["ext_param_ranges"],
            ext_param_rows=batch["ext_param_rows"],
            sim_batch_mode=batch["sim_batch_mode"],
            sim_param_ranges=batch["sim_param_ranges"],
            sim_param_rows=batch["sim_param_rows"],
            combine_mode=batch["combine_mode"],
            int_param_ranges={},
        ))
        config.update(self._loss_scan_config_fields())
        return config

    def _reset_all(self):
        """Reset inference settings to plugin defaults; keep result plots."""
        default_hook = getattr(self.plugin, "default_config", None)
        if callable(default_hook):
            cfg = default_hook()
        else:
            cfg = type(self.config)()
        self.config = cfg
        self._apply_config_to_ui(cfg)
        self._show_status("Settings reset to model defaults.", 5000)

    def _save_preset(self):
        fn, _ = QFileDialog.getSaveFileName(
            self,
            "Save preset",
            "rheoflag_inverse_preset.json",
            "JSON preset (*.json);;All files (*)",
        )
        if not fn:
            return
        path = Path(fn)
        if path.suffix.lower() != ".json":
            path = path.with_suffix(".json")
        try:
            config_cls = type(self.config)
            cfg = config_cls.from_dict(self._build_config())
            self.config = cfg
            cfg.save(str(path))
            self._show_status(f"Preset saved to `{path.name}`.", 5000)
        except Exception as exc:
            QMessageBox.critical(self, "Save preset error", str(exc))

    def _load_preset(self):
        fn, _ = QFileDialog.getOpenFileName(
            self,
            "Load preset",
            "",
            "JSON preset (*.json);;All files (*)",
        )
        if not fn:
            return
        try:
            with open(fn) as f:
                payload = json.load(f)
            if not isinstance(payload, dict):
                raise ValueError("Preset JSON must contain an object.")
            fmt = payload.get("format")
            if fmt in self._SECTION_FORMATS.values():
                raise ValueError(
                    "This is a panel-specific section JSON file. Load it "
                    "from the matching section's Load menu."
                )
            if fmt == "rheoflag.preset.v2":
                raise ValueError(
                    "This is a forward preset file, not a full inverse "
                    "preset."
                )
            config_cls = type(self.config)
            cfg = config_cls.from_dict(payload)
            self.config = cfg
            self._apply_config_to_ui(cfg)
            self._show_status(
                f"Preset loaded from `{Path(fn).name}`.", 5000
            )
        except Exception as exc:
            QMessageBox.critical(self, "Load preset error", str(exc))

    # Backward-compatible method names for older callers/tests.
    def _save_config(self):
        return self._save_preset()

    def _load_config(self):
        return self._load_preset()

    def _apply_config_to_ui(self, cfg):
        self._optimizer_values_cache.clear()
        self._optimizer_local_cache.clear()
        values_hook = getattr(self.plugin, "config_to_panel_values", None)
        if callable(values_hook):
            panel_vals = dict(values_hook(cfg) or {})
        else:
            panel_vals = {}
            for attr in ("base_int_params", "true_params"):
                value = getattr(cfg, attr, None)
                if isinstance(value, dict):
                    panel_vals.update(value)
            if "initial_kind" not in panel_vals:
                initial = getattr(cfg, "initial_kind", None)
                if initial:
                    panel_vals["initial_kind"] = initial
        self.true_panel.set_values(panel_vals, emit=False)

        optimizer = str(getattr(cfg, "optimizer", "") or "")
        self._optimizer_panel_syncing = True
        try:
            if optimizer:
                self._select_optimizer(optimizer)
            else:
                optimizer = self._current_optimizer()
            self._fit_optimizer_combo()
        finally:
            self._optimizer_panel_syncing = False
        self._apply_optimizer_panel_config(
            optimizer, getattr(cfg, "optimizer_kwargs", None)
        )
        self.compute_hess_cb.setChecked(
            bool(getattr(cfg, "compute_hessian", True))
        )
        self._checkpoint_str = (
            str(getattr(cfg, "checkpoint_str", "") or "")
            or self._default_checkpoint
        )
        self._set_passes_from_config(cfg)

        from inference.inverse_gui.schema import (
            normalize_batch_mode,
            normalize_combine_mode,
        )

        batch_hook = getattr(self.plugin, "batch_config_from_config", None)
        if callable(batch_hook):
            batch = dict(batch_hook(cfg) or {})
        else:
            batch = {
                "ext_batch_mode": getattr(cfg, "ext_batch_mode", "product"),
                "ext_param_ranges": getattr(cfg, "ext_param_ranges", {}) or {},
                "ext_param_rows": getattr(cfg, "ext_param_rows", []) or [],
                "sim_batch_mode": getattr(cfg, "sim_batch_mode", "product"),
                "sim_param_ranges": getattr(cfg, "sim_param_ranges", {}) or {},
                "sim_param_rows": getattr(cfg, "sim_param_rows", []) or [],
                "combine_mode": getattr(cfg, "combine_mode", "one_to_one"),
            }
        for kind in ("ext", "sim"):
            batch_mode = normalize_batch_mode(
                batch.get(f"{kind}_batch_mode"), default="product"
            )
            ranges = batch.get(f"{kind}_param_ranges") or {}
            rows = batch.get(f"{kind}_param_rows") or []
            self._apply_batch_state(kind, batch_mode, ranges, rows)
        combine = normalize_combine_mode(
            batch.get("combine_mode"), default="one_to_one"
        )
        if getattr(self, "combine_toggle", None) is not None:
            self.combine_toggle.set_value(combine, emit=False)
        self._refresh_batch_summaries()
        self._apply_loss_scan_config(cfg)
        self._sync_parameter_tabs(self._pass_table_param_keys())

    def _pass_table_param_keys(self):
        keys = []
        if not hasattr(self, "passes_table"):
            return keys
        for c in range(self.passes_table.columnCount()):
            widget = self.passes_table.cellWidget(1, c)
            text = widget.text() if widget is not None else ""
            for part in str(text).split(","):
                key = part.strip()
                if key and key not in keys:
                    keys.append(key)
        return keys

    def _validate_passes(self, passes):
        if not passes:
            return "Add at least one inference pass before running."
        for idx, p in enumerate(passes):
            name = str(p.get("name") or f"Pass {idx + 1}")
            params = p.get("params") or []
            if not params:
                return f"Pass '{name}' has no parameters to infer."
            for key, value in (p.get("fixed_params") or {}).items():
                try:
                    float(value)
                except (TypeError, ValueError):
                    return (
                        f"Pass '{name}' fixed parameter {key!r} must be numeric."
                    )
            raw_guess = p.get("initial_guess") or {}
            if not isinstance(raw_guess, dict):
                return (
                    f"Pass '{name}' initial_guess must be a mapping."
                )
            for key, value in raw_guess.items():
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    return (
                        f"Pass '{name}' initial guess for {key!r} must be "
                        "numeric."
                    )
                if not np.isfinite(number):
                    return (
                        f"Pass '{name}' initial guess for {key!r} must be "
                        "finite."
                    )
        return None

    # ------------------------------------------------------------------ run
    def _set_run_idle(self):
        if not hasattr(self, "run_button"):
            return
        self.run_button.setStyleSheet(_RUN_IDLE_STYLE)
        self.run_button.setText("Run inference")
        self.run_button.setEnabled(True)
        self.run_button.setToolTip(md_latex(
            "Run inference with the **current configuration**", font_px=13
        ))

    def _set_run_busy(self):
        self.run_button.setStyleSheet(_RUN_BUSY_STYLE)
        self.run_button.setText("Stop inference")
        self.run_button.setEnabled(True)
        self.run_button.setToolTip(md_latex(
            "Cancel the running inference", font_px=13
        ))

    def _on_run_clicked(self, *_args):
        if self.controller.is_busy:
            self._cancel()
        else:
            self._request_run()

    def _request_run(self):
        if self.controller.is_busy:
            self._show_status("Inference is already running.")
            return
        try:
            passes = self._table_to_passes()
        except ValueError as exc:
            self._show_status(f"Cannot run: {exc}")
            QMessageBox.warning(
                self, "Invalid inference passes", str(exc)
            )
            return
        problem = self._validate_passes(passes)
        if problem:
            self._show_status(f"Cannot run: {problem}")
            QMessageBox.warning(self, "Invalid inference passes", problem)
            return
        batch_problem, batch = self._validated_batch_config()
        if batch_problem:
            self._show_status(f"Cannot run: {batch_problem}")
            QMessageBox.warning(
                self, "Invalid batch parameters", batch_problem
            )
            return
        try:
            config = self._build_config()
        except Exception as exc:
            self._show_status(f"Cannot run: {exc}")
            QMessageBox.warning(
                self, "Invalid inference configuration", str(exc)
            )
            return
        self._show_initial_guesses(config)
        self.controller.request_payload(config)

    def _cancel(self):
        if not self.controller.is_busy:
            return
        self._show_status("Cancelling inference...")
        self.controller.cancel()

    def _update_banner_visibility(self):
        show_banner = bool(self.warning_label.text()) or bool(
            self.status_label.text()
        )
        self.banner_widget.setVisible(show_banner)

    def _clear_status(self):
        self.status_label.setText("")
        self.status_label.setVisible(False)
        self._update_banner_visibility()

    def _show_status(self, text, timeout=0):
        self._status_timer.stop()
        text = str(text or "")
        if not text:
            self._clear_status()
            return
        self.status_label.setText(md_latex(text, color=MUTED, font_px=13))
        self.status_label.setVisible(True)
        if int(timeout or 0) > 0:
            self._status_timer.start(int(timeout))
        self._update_banner_visibility()

    def _on_started(self, seq):
        self._set_run_busy()
        self._show_status(f"Inference #{seq} running...")
        self._clear_log()

    def _on_cancelled(self, seq):
        self._set_run_idle()
        self._show_status(f"Inference #{seq} cancelled — previous result kept.")
        self._append_log(md_latex(
            f"**Cancelled** request #{seq}", color=MUTED, font_px=13
        ))

    def _on_failed(self, seq, message):
        self._set_run_idle()
        last = message.strip().splitlines()[-1] if message.strip() else "unknown error"
        self._show_status(f"Inference #{seq} failed: {last}")
        self._append_log(f"ERROR: {message}")

    def _on_progress(self, text):
        text = str(text)
        if text.strip():
            self._append_log(text)

    def _on_finished(self, seq, result):
        self._set_run_idle()
        self.result = result
        self._populate_results(result)
        log_text = result.get("log")
        if log_text and str(log_text).strip():
            self._append_log(str(log_text).rstrip())
        self._show_status(
            f"Inference #{seq} finished. Passed: {result.get('passed', 0)}, "
            f"Failed: {result.get('failed', 0)}"
        )

    # ------------------------------------------------------------------ results
    @staticmethod
    def _format_value(value, *, sigma: bool = False):
        return format_inverse_number(value)

    @staticmethod
    def _result_param_keys(rows):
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

    @staticmethod
    def _result_row_label(row):
        pass_index = row.get("pass_index") or "?"
        pass_name = str(
            row.get("pass_name") or row.get("pass") or ""
        )
        n_cond = row.get("n_conditions")
        if n_cond is None:
            ext_list = row.get("ext_params_list")
            if isinstance(ext_list, (list, tuple)):
                n_cond = len(ext_list)
        label = f"Pass {pass_index}"
        if pass_name:
            label += f" ({pass_name})"
        if n_cond is not None:
            label += f" · {n_cond} cond."
        return label

    # ---------------------------------------------------------------- plots
    _RUN_PEN_STYLES = (Qt.PenStyle.SolidLine,)

    def _set_axis_label(self, plot, axis, text, font_px=14):
        plot.setLabel(
            axis,
            parameter_html(
                str(text),
                self._parameter_symbols,
                font_px=font_px,
            ),
        )

    def _set_value_plot_label(self, mode):
        label = "relative error" if mode == "error" else "inferred value"
        self._set_axis_label(self.value_plot, "left", label)

    def _on_plot_mode_changed(self, mode):
        mode = str(mode)
        if mode not in ("value", "error"):
            mode = "value"
        self._plot_mode = mode
        self._clear_legend_corners("parameter", "loss")
        self._set_value_plot_label(mode)
        if self._live_mode:
            self._render_live_views()
        else:
            self._render_result_plots()

    @staticmethod
    def _clear_plot(plot):
        if plot is None:
            return
        plot.clear()
        for axis_name in ("bottom", "left"):
            try:
                plot.getAxis(axis_name).setTicks(None)
            except Exception:
                pass

    @staticmethod
    def _trajectory_reference_pen(color, width, alpha=105):
        pen_color = QColor(str(color))
        if not pen_color.isValid():
            pen_color = QColor(MUTED)
        pen_color.setAlpha(int(alpha))
        return pg.mkPen(
            pen_color,
            width=float(width),
            style=Qt.PenStyle.DashLine,
        )

    def _add_zero_loss_line(self):
        plot = getattr(self, "loss_plot", None)
        if plot is None:
            return None
        line = pg.InfiniteLine(
            pos=0.0,
            angle=0,
            movable=False,
            pen=self._trajectory_reference_pen("#FFFFFF", 2.0, alpha=115),
        )
        line._trace_role = "reference"
        line._trace_kind = "reference"
        line._trace_param = None
        plot.addItem(line)
        return line

    _X_RANGE_FIELDS = frozenset({"x_log", "x_auto", "x_min", "x_max"})
    _Y_RANGE_FIELDS = frozenset({"y_log", "y_auto", "y_min", "y_max"})

    def _wire_trajectory_x_sync(self):
        self.value_plot.vb.sigXRangeChanged.connect(
            lambda *_: self._sync_trajectory_x_range(
                self.value_plot, self.loss_plot
            )
        )
        self.loss_plot.vb.sigXRangeChanged.connect(
            lambda *_: self._sync_trajectory_x_range(
                self.loss_plot, self.value_plot
            )
        )

    def _sync_trajectory_x_range(self, source_plot, target_plot):
        if getattr(self, "_syncing_trajectory_x", False):
            return
        try:
            x_range = tuple(source_plot.vb.viewRange()[0])
        except Exception:
            return
        if not all(math.isfinite(float(v)) for v in x_range):
            return
        self._syncing_trajectory_x = True
        try:
            target_plot.vb.setRange(
                xRange=x_range,
                padding=0.0,
                update=True,
                disableAutoRange=True,
            )
        finally:
            self._syncing_trajectory_x = False

    def _set_shared_trajectory_x_range(self, x_range):
        x0, x1 = (float(x_range[0]), float(x_range[1]))
        if not (math.isfinite(x0) and math.isfinite(x1) and x0 < x1):
            return
        self._syncing_trajectory_x = True
        try:
            for plot in (self.value_plot, self.loss_plot):
                plot.vb.setRange(
                    xRange=(x0, x1),
                    padding=0.0,
                    update=True,
                    disableAutoRange=True,
                )
        finally:
            self._syncing_trajectory_x = False

    def _apply_shared_trajectory_x_range(self, state):
        x_log = bool(getattr(state, "x_log", False))
        if getattr(state, "x_auto", True):
            x_bounds = []
            for plot in (self.value_plot, self.loss_plot):
                bounds = data_bounds(
                    plot.listDataItems(), log_x=x_log
                )
                if bounds is not None:
                    x_bounds.append((float(bounds[0]), float(bounds[1])))
            if x_bounds:
                lo = min(pair[0] for pair in x_bounds)
                hi = max(pair[1] for pair in x_bounds)
                x_range = padded_range(lo, hi, is_log=x_log)
            else:
                x_range = fallback_plot_range()
        elif (
            getattr(state, "x_min", None) is not None
            and getattr(state, "x_max", None) is not None
        ):
            x_range = to_plot_range(
                float(state.x_min), float(state.x_max), x_log
            )
        else:
            try:
                x_range = tuple(self.value_plot.vb.viewRange()[0])
            except Exception:
                x_range = fallback_plot_range()
        self._set_shared_trajectory_x_range(x_range)

    def _handle_plot_range(
        self, key, old_state, new_state, changed_fields, reason
    ):
        target = self.plot_settings.target(key)
        if target is None:
            return
        if key not in (self._PLOT_PARAM_KEY, self._PLOT_LOSS_KEY):
            view_key = str(getattr(target, "group", "") or "")
            if not view_key:
                view_key = str(key).split("::", 1)[0]
            view_obj = getattr(self, "_plugin_views", {}).get(view_key)
            handler = getattr(view_obj, "apply_plot_settings", None)
            if callable(handler):
                try:
                    if handler(
                        key, old_state, new_state, changed_fields, reason
                    ):
                        return
                except Exception:
                    pass
            default_range_handler(
                target.plot, old_state, new_state, changed_fields, reason
            )
            return
        prepare = reason in ("prepare", "reset")
        x_changed = prepare or bool(
            changed_fields & self._X_RANGE_FIELDS
        )
        y_changed = prepare or bool(
            changed_fields & self._Y_RANGE_FIELDS
        )
        if y_changed:
            default_range_handler(
                target.plot,
                old_state,
                new_state,
                self._Y_RANGE_FIELDS,
                "update",
            )
        if x_changed:
            self._apply_shared_trajectory_x_range(new_state)

    def _on_plot_settings_changed(
        self, key, old_state, new_state, changed_fields
    ):
        if key not in (self._PLOT_PARAM_KEY, self._PLOT_LOSS_KEY):
            return
        self._schedule_plot_axis_alignment()
        if not (changed_fields & self._X_RANGE_FIELDS):
            return
        other_key = (
            self._PLOT_LOSS_KEY
            if key == self._PLOT_PARAM_KEY
            else self._PLOT_PARAM_KEY
        )
        target = self.plot_settings.target(other_key)
        if target is None:
            return
        other_state = self.plot_settings.state(other_key)
        for field in self._X_RANGE_FIELDS:
            setattr(other_state, field, getattr(new_state, field))
        try:
            target.plot.setLogMode(
                x=bool(new_state.x_log),
                y=bool(other_state.y_log),
            )
            prune_all_nan_scatters(target.plot)
        except Exception:
            pass
        self._apply_shared_trajectory_x_range(new_state)

    def _wire_auto_button(self, plot, key):
        if plot is None:
            return
        try:
            plot.autoBtn.clicked.disconnect()
        except Exception:
            pass
        try:
            plot.autoBtn.clicked.connect(
                lambda *args, k=key: self._autofit_from_button(k)
            )
        except Exception:
            pass

    def _sync_parameter_tabs(self, param_keys):
        keys = []
        for key in param_keys or []:
            text = str(key or "").strip()
            if text and text not in keys:
                keys.append(text)
        self._param_order = keys

    def _plugin_plot_settings_target(self, view_key):
        view_obj = getattr(self, "_plugin_views", {}).get(str(view_key))
        hook = getattr(view_obj, "plot_settings_target", None)
        if not callable(hook):
            return None
        try:
            spec = hook()
        except Exception:
            return None
        if not isinstance(spec, (tuple, list)) or len(spec) < 3:
            return None
        return str(spec[0]), str(spec[1]), spec[2]

    def _sync_plugin_plot_settings_target(self, view_key):
        spec = self._plugin_plot_settings_target(view_key)
        if spec is None:
            return None
        key, label, plot = spec
        existing = self.plot_settings.target(key)
        plot_changed = existing is None or existing.plot is not plot
        self.plot_settings.register_target(
            key,
            label,
            plot,
            group=str(view_key),
            default_style=False,
        )
        if plot_changed:
            self.plot_settings.prepare(key)
        return key

    def _plot_settings_keys_for_current_view(self):
        current = self._current_view_key()
        if current in ("steps", "landscape"):
            return list(getattr(self, "_result_view_keys", []) or [])
        key = self._sync_plugin_plot_settings_target(current)
        return [key] if key else []

    def _on_plugin_plot_target_changed(self, view_key):
        if str(view_key) != self._current_view_key():
            return
        key = self._sync_plugin_plot_settings_target(view_key)
        dialog = self.plot_settings.dialog
        if dialog is None or not dialog.isVisible():
            return
        if key is None:
            try:
                dialog.close()
            except Exception:
                pass
            return
        new_dialog = self.plot_settings.open_dialog(
            self, [key], initial_key=key
        )
        if new_dialog is not None:
            new_dialog.refresh()

    def _open_plot_settings(self, *_args):
        if not hasattr(self, "plot_settings"):
            return None
        keys = self._plot_settings_keys_for_current_view()
        if not keys:
            return None
        initial_key = (
            keys[0]
            if len(keys) == 1 and keys[0] not in self._result_view_keys
            else self._active_plot_target
        )
        if initial_key not in keys:
            initial_key = keys[0]
        dialog = self.plot_settings.open_dialog(
            self,
            keys,
            initial_key=initial_key,
        )
        if dialog is not None:
            dialog.refresh()
        return dialog

    def _autofit_from_button(self, key: str) -> bool:
        """A-button handler: restore AutoRange and fit full visible data."""
        target = self.plot_settings.target(key)
        if target is None:
            return False
        state = self.plot_settings.state(key)
        old_state = replace(state)
        state.x_auto = True
        state.y_auto = True
        state.x_min = state.x_max = None
        state.y_min = state.y_max = None
        state.customized = False
        state.saved_x_range = None
        state.saved_y_range = None
        fitted = autofit_plot(target.plot, state, keep_auto_range=True)
        self._active_plot_target = key
        changed_fields = frozenset({
            "x_auto", "y_auto", "x_min", "x_max", "y_min", "y_max",
            "customized", "saved_x_range", "saved_y_range",
        })
        self.plot_settings.changed.emit(
            key, old_state, replace(state), changed_fields
        )
        dialog = self.plot_settings.dialog
        if dialog is not None and dialog.isVisible():
            dialog.refresh()
        try:
            target.plot.autoBtn.hide()
        except Exception:
            pass
        return fitted

    # -------------------------------------------------------- trajectory data
    @classmethod
    def _flatten_vector_items(cls, value):
        out = []
        if value is None:
            return out
        if isinstance(value, np.ndarray):
            if value.ndim == 0:
                return out
            if value.ndim == 1:
                if value.size:
                    out.append(np.asarray(value, dtype=float))
                return out
            for row in value:
                out.extend(cls._flatten_vector_items(row))
            return out
        if isinstance(value, (list, tuple)):
            if not value:
                return out
            if all(isinstance(v, (int, float, np.number)) for v in value):
                out.append(np.asarray(value, dtype=float))
                return out
            for part in value:
                out.extend(cls._flatten_vector_items(part))
            return out
        return out

    @staticmethod
    def _flatten_scalar_items(value):
        out = []

        def _walk(obj):
            if obj is None:
                return
            if isinstance(obj, np.ndarray):
                if obj.ndim == 0:
                    out.append(float(obj))
                else:
                    for item in obj.ravel():
                        out.append(float(item))
                return
            if isinstance(obj, (list, tuple)):
                for item in obj:
                    _walk(item)
                return
            try:
                out.append(float(obj))
            except (TypeError, ValueError):
                pass

        _walk(value)
        return out

    @staticmethod
    def _is_nested_vector_sequence(raw):
        if not isinstance(raw, (list, tuple)) or not raw:
            return False
        first = raw[0]
        if isinstance(first, np.ndarray):
            return first.ndim >= 2
        if isinstance(first, (list, tuple)) and first:
            return not np.isscalar(first[0])
        return False

    @staticmethod
    def _is_nested_scalar_sequence(raw):
        if not isinstance(raw, (list, tuple)) or not raw:
            return False
        first = raw[0]
        if isinstance(first, (list, tuple, np.ndarray)):
            try:
                return np.asarray(first, dtype=float).ndim >= 1
            except (TypeError, ValueError):
                return True
        return False

    @classmethod
    def _local_trajectory_segments(cls, trajectory):
        x_raw = trajectory.get("X_local")
        f_raw = trajectory.get("F_local")
        x_flat = cls._flatten_vector_items(x_raw)
        if not x_flat:
            return False, []

        if not cls._is_nested_vector_sequence(x_raw):
            losses = cls._flatten_scalar_items(f_raw)
            return False, [{"vectors": list(x_flat), "losses": losses}]

        groups = []
        if isinstance(x_raw, (list, tuple)):
            for group in x_raw:
                vectors = cls._flatten_vector_items(group)
                if vectors:
                    groups.append(vectors)
        else:
            groups.append(x_flat)
        if not groups:
            groups = [x_flat]

        if cls._is_nested_scalar_sequence(f_raw) and isinstance(
            f_raw, (list, tuple)
        ):
            f_groups = [cls._flatten_scalar_items(group) for group in f_raw]
        else:
            f_all = cls._flatten_scalar_items(f_raw)
            f_groups = []
            offset = 0
            for vectors in groups:
                n = len(vectors)
                f_groups.append(f_all[offset:offset + n])
                offset += n

        segments = []
        for idx, vectors in enumerate(groups):
            losses = list(f_groups[idx]) if idx < len(f_groups) else []
            segments.append({"vectors": list(vectors), "losses": losses})
        return True, segments

    @staticmethod
    def _make_trajectory_segment(
        vectors, losses, endpoint_index=None, local_optimization=False
    ):
        vectors = list(vectors or [])
        n = len(vectors)
        if n == 0:
            return None
        loss_list = list(losses or [])
        if len(loss_list) < n:
            loss_list.extend([np.nan] * (n - len(loss_list)))
        elif len(loss_list) > n:
            loss_list = loss_list[:n]
        return {
            "steps": np.arange(n, dtype=float),
            "vectors": vectors,
            "losses": np.asarray(loss_list, dtype=float),
            "endpoint_index": endpoint_index,
            "local_optimization": bool(local_optimization),
        }

    @classmethod
    def _trajectory_segments(cls, trajectory):
        if not isinstance(trajectory, dict):
            return []
        global_vectors = cls._flatten_vector_items(
            trajectory.get("X_global")
        )
        global_losses = cls._flatten_scalar_items(
            trajectory.get("F_global")
        )
        if len(global_losses) < len(global_vectors):
            global_losses.extend(
                [np.nan] * (len(global_vectors) - len(global_losses))
            )

        local_nested, local_segments = cls._local_trajectory_segments(
            trajectory
        )
        segments = []
        if local_nested and local_segments:
            for idx, local in enumerate(local_segments):
                vectors = list(local.get("vectors") or [])
                losses = list(local.get("losses") or [])
                endpoint = None
                if idx < len(global_vectors):
                    global_vector = global_vectors[idx]
                    global_loss = (
                        global_losses[idx]
                        if idx < len(global_losses) else np.nan
                    )
                    same = False
                    if vectors:
                        try:
                            same = (
                                vectors[-1].shape == global_vector.shape
                                and np.allclose(
                                    vectors[-1],
                                    global_vector,
                                    rtol=1e-10,
                                    atol=1e-12,
                                    equal_nan=True,
                                )
                            )
                        except Exception:
                            same = False
                    if same:
                        vectors[-1] = global_vector
                        if losses:
                            if np.isfinite(global_loss) or not np.isfinite(
                                losses[-1]
                            ):
                                losses[-1] = global_loss
                        else:
                            losses.append(global_loss)
                    else:
                        vectors.append(global_vector)
                        losses.append(global_loss)
                    endpoint = len(vectors) - 1
                segment = cls._make_trajectory_segment(
                    vectors, losses, endpoint, local_optimization=True
                )
                if segment is not None:
                    segments.append(segment)
            if len(global_vectors) > len(local_segments):
                extra_vectors = global_vectors[len(local_segments):]
                extra_losses = global_losses[len(local_segments):]
                segment = cls._make_trajectory_segment(
                    extra_vectors, extra_losses, None
                )
                if segment is not None:
                    segments.append(segment)
            return segments

        if global_vectors:
            segment = cls._make_trajectory_segment(
                global_vectors, global_losses, None
            )
            return [segment] if segment is not None else []

        if local_segments:
            if local_nested:
                for local in local_segments:
                    segment = cls._make_trajectory_segment(
                        local.get("vectors") or [],
                        local.get("losses") or [],
                        None,
                        local_optimization=True,
                    )
                    if segment is not None:
                        segments.append(segment)
            else:
                local = local_segments[0]
                segment = cls._make_trajectory_segment(
                    local.get("vectors") or [],
                    local.get("losses") or [],
                    None,
                    local_optimization=True,
                )
                if segment is not None:
                    segments.append(segment)
        return segments

    def _run_styles(self):
        return self._RUN_PEN_STYLES

    def _run_style_for(self, run_idx):
        styles = self._run_styles()
        return styles[int(run_idx) % len(styles)]

    @staticmethod
    def _pass_identity(entry, run_idx):
        pass_name = str(
            entry.get("pass_name") or entry.get("pass") or ""
        ).strip()
        pass_index = entry.get("pass_index")
        if pass_name or pass_index is not None:
            return (pass_index, pass_name)
        return ("entry", int(run_idx))

    @staticmethod
    def _color_key(color):
        qcolor = QColor(str(color))
        if qcolor.isValid():
            return qcolor.name().upper()
        return str(color).strip().upper()

    def _loss_color_for(
        self, entry, run_idx, assigned, forbidden_colors=None,
        palette=None,
    ):
        key = self._pass_identity(entry, run_idx)
        if key in assigned:
            return assigned[key]
        source_palette = list(palette or LOSS_PALETTE)
        forbidden = {
            self._color_key(color)
            for color in (forbidden_colors or ())
        }
        candidates = [
            color for color in source_palette
            if self._color_key(color) not in forbidden
        ]
        if candidates:
            assigned[key] = candidates[len(assigned) % len(candidates)]
            return assigned[key]

        # All theme loss colours collide with active parameter colours (for
        # example a model plugin supplying a custom palette). Generate a
        # deterministic colour that is guaranteed not to be reserved.
        used = {self._color_key(color) for color in assigned.values()}
        for offset in range(360):
            hue = (len(assigned) * 47 + offset * 7) % 360
            candidate = QColor.fromHsv(hue, 225, 255).name().upper()
            if candidate not in forbidden and candidate not in used:
                assigned[key] = candidate
                return candidate
        # Every hue was reserved or already used; strip saturation to obtain a
        # fallback outside typical saturated parameter palettes.
        for offset in range(360):
            hue = (len(assigned) * 47 + offset * 7) % 360
            candidate = QColor.fromHsv(hue, 120, 255).name().upper()
            if candidate not in forbidden:
                assigned[key] = candidate
                return candidate
        assigned[key] = source_palette[0] if source_palette else TEXT
        return assigned[key]

    def _param_color(self, param):
        param = str(param)
        colors = list(PARAMETER_PALETTE)
        hook = getattr(self.plugin, "parameter_color", None)
        if callable(hook):
            color = hook(param, tuple(self._param_order), tuple(colors))
            if color:
                return str(color)
        try:
            idx = self._param_order.index(param)
        except ValueError:
            idx = 0
        return colors[idx % len(colors)]

    @staticmethod
    def _best_local_segment_index(segments):
        """Return the local segment ending at the lowest finite loss."""
        best_idx = None
        best_loss = math.inf
        for idx, segment in enumerate(segments or []):
            if not segment.get("local_optimization"):
                continue
            raw_losses = segment.get("losses")
            losses = np.asarray(
                [] if raw_losses is None else raw_losses, dtype=float
            )
            score = math.inf
            if losses.size:
                endpoint = segment.get("endpoint_index")
                if endpoint is not None:
                    endpoint = int(endpoint)
                    if (
                        0 <= endpoint < losses.size
                        and np.isfinite(losses[endpoint])
                    ):
                        score = float(losses[endpoint])
                else:
                    finite = losses[np.isfinite(losses)]
                    if finite.size:
                        score = float(finite[-1])
            if not math.isfinite(score):
                continue
            if score < best_loss:
                best_idx = idx
                best_loss = score
        return best_idx

    @classmethod
    def _successful_local_start_segment(cls, entry, segments):
        """Return the local trajectory segment used by the finished fit."""
        local_segments = [
            segment for segment in (segments or [])
            if segment.get("local_optimization")
        ]
        if local_segments:
            best_idx = cls._best_local_segment_index(segments)
            if best_idx is None:
                return None
            return segments[best_idx]
        trajectory = entry.get("trajectory")
        if not isinstance(trajectory, dict):
            return None
        _, raw_locals = cls._local_trajectory_segments(trajectory)
        candidates = []
        for local in raw_locals:
            segment = cls._make_trajectory_segment(
                local.get("vectors") or [],
                local.get("losses") or [],
                None,
                local_optimization=True,
            )
            if segment is not None:
                candidates.append(segment)
        if not candidates:
            return None
        best_idx = cls._best_local_segment_index(candidates)
        return candidates[best_idx] if best_idx is not None else None

    @classmethod
    def _initial_guess_in_segment(
        cls, entry, segments, param_index, initial_value,
        completed=False,
    ):
        """Return True when the initial guess starts the successful local
        optimization (or when an unfinished live preview has no trajectory)."""
        if param_index is None:
            return False
        trajectory = entry.get("trajectory")
        has_trajectory = isinstance(trajectory, dict) and bool(
            cls._flatten_vector_items(trajectory.get("X_local"))
            or cls._flatten_vector_items(trajectory.get("X_global"))
        )
        if not segments:
            return not completed and not has_trajectory
        segment = cls._successful_local_start_segment(entry, segments)
        if segment is None:
            if completed:
                return False
            segment = segments[0]
        vectors = segment.get("vectors") or []
        if not vectors:
            return False
        start = np.asarray(vectors[0], dtype=float).ravel()
        if not (0 <= int(param_index) < start.size):
            return False
        value = float(start[int(param_index)])
        if not np.isfinite(value):
            return False
        return bool(
            np.isclose(value, float(initial_value), rtol=1e-9, atol=1e-12)
        )

    @staticmethod
    def _entry_param_names(entry, param_keys):
        entry_keys = entry.get("param_keys")
        if isinstance(entry_keys, (list, tuple)) and entry_keys:
            return [str(p) for p in entry_keys if str(p)]
        return [
            str(p) for p in (param_keys or [])
            if InverseWindow._entry_has_param(entry, p, param_keys)
        ]

    @staticmethod
    def _entry_param_index(entry, param, param_keys=None):
        keys = entry.get("param_keys")
        if not isinstance(keys, (list, tuple)) or not keys:
            keys = param_keys or []
        try:
            return list(keys).index(param)
        except ValueError:
            return None

    @staticmethod
    def _entry_true_value(entry, param):
        candidates = [entry.get(f"{param}_true")]
        truth = entry.get("true")
        if isinstance(truth, dict):
            candidates.append(truth.get(param))
        for candidate in candidates:
            try:
                value = float(candidate)
            except (TypeError, ValueError):
                continue
            if np.isfinite(value):
                return value
        return None

    @staticmethod
    def _entry_has_param(entry, param, param_keys):
        entry_keys = entry.get("param_keys")
        if isinstance(entry_keys, (list, tuple)) and param in entry_keys:
            return True
        return any(
            key in entry for key in (
                f"{param}_true",
                f"{param}_inferred",
                f"{param}_rel_error",
                f"{param}_sigma",
            )
        )

    @staticmethod
    def _run_label_for(entry, run_idx=0):
        pass_index = entry.get("pass_index")
        try:
            pass_index = int(pass_index) if pass_index is not None else 1
        except (TypeError, ValueError):
            pass_index = 1
        pass_name = str(
            entry.get("pass_name") or entry.get("pass") or ""
        ).strip()
        label = pass_name or f"Pass {pass_index}"
        try:
            int_idx = int(entry.get("int_idx", 0) or 0)
        except (TypeError, ValueError):
            int_idx = 0
        if int_idx > 0:
            label += f" \u00b7 int {int_idx}"
        return label

    def _relative_error_array(self, values, true_value):
        values = np.asarray(values, dtype=float)
        if true_value is None:
            return np.full(values.shape, np.nan, dtype=float)
        if abs(float(true_value)) <= 1e-300:
            return np.zeros(values.shape, dtype=float)
        return np.abs(values - float(true_value)) / abs(float(true_value))

    def _plot_curve(self, plot, x, y, color, style, line_width,
                    marker_size, name, endpoint_index=None, dimmed=False,
                    trace_kind=None, trace_param=None,
                    trace_entry_index=None):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if x.size == 0 or y.size == 0:
            return None
        n = min(x.size, y.size)
        x = x[:n]
        y = y[:n]
        if not np.any(np.isfinite(y)):
            return None
        pen_color = color
        if dimmed:
            pen_color = pg.mkColor(color)
            pen_color.setAlpha(70)
            line_width = max(0.5, float(line_width) * 0.5)
        curve = plot.plot(
            x,
            y,
            pen=pg.mkPen(pen_color, width=line_width, style=style),
            symbol=(
                None if dimmed
                else ("o" if n <= 300 else None)
            ),
            symbolSize=marker_size,
            symbolBrush=pen_color,
            symbolPen=pen_color,
            name=name,
        )
        curve._trace_role = "dimmed" if dimmed else "standard"
        curve._trace_kind = trace_kind
        curve._trace_param = trace_param
        curve._trace_entry_index = trace_entry_index
        curve.setDynamicRangeLimit(None)
        if (
            not dimmed
            and endpoint_index is not None
            and 0 <= int(endpoint_index) < n
        ):
            idx = int(endpoint_index)
            marker = plot.plot(
                [x[idx]],
                [y[idx]],
                pen=None,
                symbol="d",
                symbolSize=max(8.0, marker_size),
                symbolBrush=color,
                symbolPen=color,
                name=f"{name} \u00b7 global endpoint",
            )
            marker._trace_role = "standard"
            marker._trace_kind = trace_kind
            marker._trace_param = trace_param
            marker._trace_entry_index = trace_entry_index
            marker.setDynamicRangeLimit(None)
        return curve

    @staticmethod
    def _legend_label_style(has_content):
        if not has_content:
            return (
                f"color: {TEXT}; font-size: 10pt;"
                "background: transparent; border: none; padding: 0;"
            )
        return (
            f"color: {TEXT}; font-size: 10pt;"
            "background-color: rgba(20, 22, 26, 210);"
            f"border: 1px solid {BORDER}; border-radius: 4px;"
            "padding: 3px 5px;"
        )

    @classmethod
    def _make_plot_legend_label(cls, parent):
        label = QLabel("", parent)
        label.setTextFormat(Qt.TextFormat.RichText)
        label.setWordWrap(True)
        label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        )
        label.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents, True
        )
        label._legend_has_content = False
        label.setStyleSheet(cls._legend_label_style(False))
        label._legend_anchor = "top-right"
        return label

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Resize and any(
            watched is view
            for view in getattr(self, "_legend_views", ())
        ):
            QTimer.singleShot(0, self._position_legends)
            self._schedule_plot_axis_alignment()
        return super().eventFilter(watched, event)

    @staticmethod
    def _plot_viewport_rect(graphics_widget, plot_item):
        return plot_viewport_rect(graphics_widget, plot_item)

    @classmethod
    def _fit_legend_label(cls, label, rect, margin=8):
        if label is None or not rect.isValid():
            return None
        has_content = bool(label.text().strip())
        if getattr(label, "_legend_has_content", None) != has_content:
            label._legend_has_content = has_content
            label.setStyleSheet(cls._legend_label_style(has_content))
        if not has_content:
            label.setMaximumSize(0, 0)
            label.resize(0, 0)
            return 0, 0
        available_w = max(1, rect.width() - 2 * margin)
        available_h = max(1, rect.height() - 2 * margin)
        label.setMaximumSize(16777215, 16777215)
        hint = label.sizeHint()
        natural_w = max(1, int(hint.width()))
        natural_h = max(1, int(hint.height()))
        width = min(natural_w, available_w)
        height = natural_h
        if width < natural_w and label.hasHeightForWidth():
            try:
                needed_h = int(label.heightForWidth(width))
                if needed_h > 0:
                    height = max(height, needed_h)
            except Exception:
                pass
        height = min(max(1, height), available_h)
        label.setMaximumSize(available_w, available_h)
        label.resize(width, height)
        return width, height

    def _clear_legend_corners(self, *names):
        corners = getattr(self, "_legend_corners", None)
        if not isinstance(corners, dict):
            return
        if not names:
            corners.clear()
            return
        for name in names:
            corners.pop(name, None)

    def _position_legend(
        self,
        label,
        graphics_widget,
        plot,
        placement="auto",
        cache_key=None,
    ):
        if label is None or graphics_widget is None or plot is None:
            return
        rect = self._plot_viewport_rect(graphics_widget, plot)
        if not rect.isValid():
            return
        margin = 8
        fits = self._fit_legend_label(label, rect, margin)
        if fits is None:
            return
        width, height = fits
        if width <= 0 or height <= 0:
            return
        if placement == "auto":
            corners = getattr(self, "_legend_corners", None)
            anchor = (
                corners.get(cache_key)
                if isinstance(corners, dict) and cache_key else None
            )
            if anchor is None:
                anchor = auto_legend_corner(
                    plot,
                    graphics_widget,
                    (width, height),
                    margin=margin,
                    view_rect=rect,
                )
                if isinstance(corners, dict) and cache_key:
                    corners[cache_key] = anchor
        else:
            anchor = str(placement or "top-right")
        x = (
            rect.right() - width - margin + 1
            if "right" in anchor
            else rect.left() + margin
        )
        y = (
            rect.bottom() - height - margin + 1
            if "bottom" in anchor
            else rect.top() + margin
        )
        label._legend_anchor = anchor
        label.move(int(x), int(y))
        label.raise_()

    def _position_legends(self, *_args):
        if not hasattr(self, "plot_widget"):
            return
        self._position_legend(
            getattr(self, "parameter_legend_label", None),
            self.plot_widget,
            self.value_plot,
            "auto",
            "parameter",
        )
        self._position_legend(
            getattr(self, "loss_legend_label", None),
            self.plot_widget,
            self.loss_plot,
            "auto",
            "loss",
        )
        self._position_legend(
            getattr(self, "loss_scan_legend_label", None),
            getattr(self, "loss_scan_widget", None),
            getattr(self, "loss_scan_plot", None),
            "auto",
            "loss_scan",
        )

    def _legend_rich_text(self, entries, one_column=False):
        chunks = []
        for entry in entries or []:
            color = str(entry.get("color") or TEXT)
            marker_html = entry.get("marker_html")
            if marker_html:
                marker_chunk = str(marker_html)
            else:
                marker = str(entry.get("marker") or "\u25ac")
                marker_size = entry.get("marker_size")
                size_style = (
                    f" font-size:{float(marker_size):g}px;"
                    if marker_size is not None else ""
                )
                marker_chunk = (
                    f"<span style='color:{color}; font-weight:bold;"
                    f"{size_style}'>{marker}</span>"
                )
            if entry.get("display_label"):
                rendered = parameter_html(
                    str(entry["display_label"]),
                    self._parameter_symbols,
                    font_px=13,
                )
            else:
                text = str(entry.get("label") or "")
                rendered = (
                    text.replace("&", "&amp;")
                    .replace("<", "&lt;")
                    .replace(">", "&gt;")
                )
            chunks.append(f"{marker_chunk}&nbsp;{rendered}")
        separator = "<br>" if one_column else "&nbsp;&nbsp;&nbsp; "
        return separator.join(chunks)

    def _render_legends(self, parameter_entries, loss_entries):
        parameter_entries = list(parameter_entries or [])
        loss_entries = list(loss_entries or [])
        self._plot_parameter_legend_entries = parameter_entries
        self._plot_loss_legend_entries = loss_entries
        self._plot_legend_entries = parameter_entries + loss_entries
        parameter_label = getattr(self, "parameter_legend_label", None)
        if parameter_label is not None:
            parameter_label.setText(
                self._legend_rich_text(parameter_entries)
            )
        loss_label = getattr(self, "loss_legend_label", None)
        if loss_label is not None:
            loss_label.setText(self._legend_rich_text(loss_entries))
        self._position_legends()
        QTimer.singleShot(0, self._position_legends)

    def _schedule_plot_styles(self):
        for key, plot in (
            (self._PLOT_PARAM_KEY, self.value_plot),
            (self._PLOT_LOSS_KEY, self.loss_plot),
        ):
            state = self.plot_settings.state(key)
            apply_plot_trace_style(plot, state)
            prune_all_nan_scatters(plot)
            self.plot_settings.prepare(key)
        self._apply_inspector_emphasis()
        self._schedule_plot_axis_alignment()

    # ---------------------------------------------------------- draw results
    @staticmethod
    def _entry_initial_value(entry, param):
        candidates = []
        guess = entry.get("initial_guess")
        if isinstance(guess, dict):
            candidates.append(guess.get(param))
        candidates.append(entry.get(f"{param}_initial_guess"))
        for candidate in candidates:
            try:
                value = float(candidate)
            except (TypeError, ValueError):
                continue
            if np.isfinite(value):
                return value
        return None

    @staticmethod
    def _fallback_trajectory_from_points(points):
        vectors = []
        losses = []
        for point in points or []:
            if not isinstance(point, dict):
                continue
            raw_x = point.get("x")
            if isinstance(raw_x, (list, tuple, np.ndarray)):
                vector = [
                    float(v) for v in np.asarray(raw_x, dtype=float).ravel()
                ]
            else:
                vector = []
            vectors.append(vector)
            try:
                loss = (
                    float(point.get("loss"))
                    if point.get("loss") is not None else np.nan
                )
            except (TypeError, ValueError):
                loss = np.nan
            losses.append(loss)
        if not vectors:
            return None
        return {
            "X_global": vectors,
            "F_global": losses,
            "X_local": [],
            "F_local": [],
        }

    def _render_trajectory_entries(
        self, entries, param_keys, shade_non_best=False
    ):
        """Render aggregate parameter and loss curves from trajectory data.

        Live previews and final results are normalized to the same entry shape
        and rendered through this single function so the plots correspond
        exactly once inference completes.
        """
        if not hasattr(self, "value_plot"):
            return
        self._clear_plot(self.value_plot)
        self._clear_plot(self.loss_plot)
        self.value_plot.getAxis("bottom").setStyle(showValues=False)
        self.loss_plot.getAxis("bottom").setStyle(showValues=True)
        self._add_zero_loss_line()
        self._set_value_plot_label(self._plot_mode)
        self._set_axis_label(self.loss_plot, "bottom", "optimizer step")
        self._set_axis_label(self.loss_plot, "left", "loss")

        entries = [
            entry for entry in (entries or []) if isinstance(entry, dict)
        ]
        param_keys = list(param_keys or [])
        for entry in entries:
            for param in self._entry_param_names(entry, param_keys):
                if param not in self._param_order:
                    self._param_order.append(param)
        param_keys = list(self._param_order)

        top_key = self._PLOT_PARAM_KEY
        loss_key = self._PLOT_LOSS_KEY
        top_state = self.plot_settings.state(top_key)
        loss_state = self.plot_settings.state(loss_key)
        top_lw = trace_line_width(top_state, "standard")
        loss_lw = trace_line_width(loss_state, "standard")
        top_marker = trace_marker_size(top_state)
        loss_marker = trace_marker_size(loss_state)
        parameter_legend_entries = []
        loss_legend_entries = []
        seen_parameters = set()
        seen_losses = set()
        loss_colors = {}
        true_refs = []
        top_has_data = False

        forbidden_loss_colors = {
            self._color_key(self._param_color(param))
            for param in list(self._param_order) + list(param_keys)
            if str(param)
        }

        for run_idx, entry in enumerate(entries):
            param_names = self._entry_param_names(entry, param_keys)
            trajectory = entry.get("trajectory")
            segments = self._trajectory_segments(trajectory)
            has_initial = any(
                self._entry_initial_value(entry, param) is not None
                for param in param_names
            )
            if not segments and not has_initial:
                continue
            has_global = bool(
                isinstance(trajectory, dict)
                and self._flatten_vector_items(
                    trajectory.get("X_global")
                )
            )
            has_local = any(
                segment.get("local_optimization")
                for segment in segments
            )
            best_local_idx = (
                self._best_local_segment_index(segments)
                if shade_non_best and has_local
                else None
            )
            run_label = self._run_label_for(entry, run_idx)
            run_color = self._loss_color_for(
                entry, run_idx, loss_colors, forbidden_loss_colors
            )
            run_style = self._run_style_for(run_idx)
            if run_label not in seen_losses:
                seen_losses.add(run_label)
                loss_legend_entries.append({
                    "label": run_label,
                    "display_label": parameter_text(
                        run_label, self._parameter_symbols
                    ),
                    "color": run_color,
                    "marker": "\u25ac",
                })

            for param in param_names:
                pcolor = self._param_color(param)
                if param not in seen_parameters:
                    seen_parameters.add(param)
                    parameter_legend_entries.append({
                        "label": param,
                        "display_label": parameter_latex(
                            param, self._parameter_symbols
                        ),
                        "color": pcolor,
                        "marker": "\u25cf",
                    })
                p_idx = self._entry_param_index(
                    entry, param, param_keys
                )
                true_value = self._entry_true_value(entry, param)
                if true_value is not None:
                    ref_key = (param, round(float(true_value), 12))
                    if ref_key not in true_refs:
                        true_refs.append(ref_key)
                if p_idx is not None:
                    for seg_idx, segment in enumerate(segments):
                        if (
                            shade_non_best
                            and bool(segment.get("local_optimization"))
                            and best_local_idx is not None
                            and seg_idx != best_local_idx
                        ):
                            continue
                        dimmed = False
                        vectors = segment["vectors"]
                        values = []
                        for vector in vectors:
                            vector = np.asarray(vector, dtype=float).ravel()
                            values.append(
                                float(vector[p_idx])
                                if p_idx < vector.size else np.nan
                            )
                        values = np.asarray(values, dtype=float)
                        if self._plot_mode == "error":
                            y = self._relative_error_array(
                                values, true_value
                            )
                        else:
                            y = values
                        self._plot_curve(
                            self.value_plot,
                            segment["steps"],
                            y,
                            pcolor,
                            run_style,
                            top_lw,
                            top_marker,
                            f"{param} \u00b7 {run_label}",
                            endpoint_index=segment.get("endpoint_index"),
                            dimmed=dimmed,
                            trace_kind="parameter",
                            trace_param=param,
                            trace_entry_index=run_idx,
                        )
                        if np.any(np.isfinite(y)):
                            top_has_data = True
                initial_value = self._entry_initial_value(entry, param)
                if (
                    initial_value is not None
                    and self._initial_guess_in_segment(
                        entry, segments, p_idx, initial_value,
                        completed=shade_non_best,
                    )
                ):
                    if self._plot_mode == "error":
                        init_y = self._relative_error_array(
                            np.asarray([initial_value], dtype=float),
                            true_value,
                        )[0]
                    else:
                        init_y = initial_value
                    marker = self._plot_marker(
                        self.value_plot,
                        0.0,
                        init_y,
                        pcolor,
                        "t1",
                        top_marker,
                        f"{param} \u00b7 {run_label} \u00b7 initial guess",
                        trace_kind="parameter",
                        trace_param=param,
                        trace_entry_index=run_idx,
                    )
                    if marker is not None and np.isfinite(init_y):
                        top_has_data = True

            for seg_idx, segment in enumerate(segments):
                if (
                    shade_non_best
                    and bool(segment.get("local_optimization"))
                    and best_local_idx is not None
                    and seg_idx != best_local_idx
                ):
                    continue
                dimmed = False
                self._plot_curve(
                    self.loss_plot,
                    segment["steps"],
                    segment["losses"],
                    run_color,
                    run_style,
                    loss_lw,
                    loss_marker,
                    f"{run_label} \u00b7 loss",
                    endpoint_index=segment.get("endpoint_index"),
                    dimmed=dimmed,
                    trace_kind="loss",
                    trace_entry_index=run_idx,
                )

        if self._plot_mode == "value":
            for param, true_value in true_refs:
                line = pg.InfiniteLine(
                    pos=float(true_value),
                    angle=0,
                    pen=self._trajectory_reference_pen(
                        self._param_color(param), 3.0
                    ),
                )
                line._trace_role = "reference"
                line._trace_kind = "reference"
                line._trace_param = param
                self.value_plot.addItem(line)
        elif top_has_data:
            line = pg.InfiniteLine(
                pos=0.0,
                angle=0,
                pen=self._trajectory_reference_pen(MUTED, 3.0),
            )
            line._trace_role = "reference"
            line._trace_kind = "reference"
            line._trace_param = None
            self.value_plot.addItem(line)

        self._schedule_plot_styles()
        self._render_legends(
            parameter_legend_entries, loss_legend_entries
        )
        self._active_plot_target = top_key
        self._sync_plot_view()
        self._schedule_plot_axis_alignment()
        if (
            getattr(self, "_view_key", "steps") == "landscape"
            and getattr(self, "_loss_scan_result", None) is not None
        ):
            self._render_loss_scan_result()

    def _render_result_plots(self):
        entries = list(getattr(self, "_result_entries", []) or [])
        param_keys = list(getattr(self, "_result_param_keys", []) or [])
        self._render_trajectory_entries(
            entries, param_keys, shade_non_best=True
        )

    def _flat_rows_from_entries(self, entries, param_keys):
        flat = []
        for entry_idx, entry in enumerate(entries):
            entry = dict(entry or {})
            pass_index = int(entry.get("pass_index") or entry_idx + 1)
            entry["pass_index"] = pass_index
            pass_name = str(
                entry.get("pass_name") or entry.get("pass") or ""
            )
            entry_keys = entry.get("param_keys")
            if not isinstance(entry_keys, (list, tuple)) or not entry_keys:
                entry_keys = [
                    p for p in param_keys
                    if self._entry_has_param(entry, p, param_keys)
                ]
            entry["param_keys"] = list(entry_keys)
            converged = entry.get("converged")
            if converged is None:
                converged = all(
                    bool(entry.get(f"{p}_converged", True))
                    for p in entry_keys
                )
            for param in entry_keys:
                if not self._entry_has_param(entry, param, param_keys):
                    continue
                row = dict(entry)
                row.update({
                    "param": param,
                    "entry_idx": entry_idx,
                    "entry_index": entry_idx,
                    "pass_index": pass_index,
                    "pass_name": pass_name,
                    "true": entry.get(f"{param}_true"),
                    "inferred": entry.get(f"{param}_inferred"),
                    "rel_error": entry.get(f"{param}_rel_error"),
                    "sigma": entry.get(f"{param}_sigma"),
                    "initial_guess": entry.get(
                        f"{param}_initial_guess",
                        (entry.get("initial_guess") or {}).get(param)
                        if isinstance(entry.get("initial_guess"), dict)
                        else None,
                    ),
                    "converged": bool(converged),
                    "_entry": entry,
                    "_param": param,
                })
                flat.append(row)
        return flat

    def _populate_parameter_views(self, rows, param_keys):
        self._result_entries = list(rows or [])
        self._result_param_keys = list(param_keys or [])
        self._sync_parameter_tabs(self._result_param_keys)
        self._clear_legend_corners("parameter", "loss")
        self._live_mode = False
        self._render_result_plots()

    def _render_selected_result(self, row):
        """Compatibility hook for plugin-specific selected-row updates."""

    @staticmethod
    def _format_rel_error(rel):
        if rel is None:
            return "\u2014"
        try:
            value = float(rel)
        except (TypeError, ValueError):
            return "\u2014"
        if not math.isfinite(value):
            return "\u2014"
        return f"{format_inverse_number(value * 100.0)}%"

    def _current_result_row(self):
        rows = getattr(self, "_result_rows", [])
        index = int(getattr(self, "_active_result_index", -1))
        if 0 <= index < len(rows):
            return rows[index]
        return None

    def _populate_results_tree(self, flat):
        tree = self.results_tree
        self._inspector_tree_syncing = True
        tree.blockSignals(True)
        try:
            tree.clear()
            self._result_tree_items = {}
            groups = {}
            for row_index, row in enumerate(flat):
                entry_index = row.get("entry_index", row.get("entry_idx"))
                try:
                    entry_key = int(entry_index)
                except (TypeError, ValueError):
                    entry_key = row_index
                group_key = (
                    entry_key,
                    row.get("pass_index"),
                    str(row.get("pass_name") or ""),
                )
                group = groups.get(group_key)
                if group is None:
                    label = self._result_row_label(row)
                    group = QTreeWidgetItem([label, "", ""])
                    group.setFirstColumnSpanned(True)
                    group.setFlags(
                        group.flags() & ~Qt.ItemFlag.ItemIsSelectable
                    )
                    group.setData(0, _INSPECTOR_GROUP_ROLE, True)
                    font = group.font(0)
                    font.setBold(True)
                    group.setFont(0, font)
                    group.setForeground(0, QBrush(QColor(MUTED)))
                    tree.addTopLevelItem(group)
                    group.setExpanded(True)
                    groups[group_key] = group
                param = str(row.get("param", "\u2014"))
                converged = row.get("converged")
                if converged is None:
                    conv_text = "\u2014"
                    conv_color = MUTED
                elif bool(converged):
                    conv_text = "\u2713"
                    conv_color = GREEN
                else:
                    conv_text = "\u2717"
                    conv_color = RED
                item = QTreeWidgetItem([
                    param,
                    self._format_rel_error(row.get("rel_error")),
                    conv_text,
                ])
                item.setData(0, Qt.ItemDataRole.UserRole, int(row_index))
                item.setTextAlignment(
                    1,
                    Qt.AlignmentFlag.AlignRight
                    | Qt.AlignmentFlag.AlignVCenter,
                )
                item.setTextAlignment(
                    2,
                    Qt.AlignmentFlag.AlignCenter
                    | Qt.AlignmentFlag.AlignVCenter,
                )
                item.setForeground(2, QBrush(QColor(conv_color)))
                item.setToolTip(
                    0,
                    parameter_html(
                        param,
                        self._parameter_symbols,
                        font_px=12,
                        include_single_letter=True,
                    ),
                )
                group.addChild(item)
                self._result_tree_items[int(row_index)] = item
        finally:
            tree.blockSignals(False)
            self._inspector_tree_syncing = False

    def _select_tree_item(self, row_index, *, scroll=False):
        item = self._result_tree_items.get(int(row_index))
        if item is None:
            return
        tree = self.results_tree
        previous = getattr(self, "_inspector_tree_syncing", False)
        self._inspector_tree_syncing = True
        tree.blockSignals(True)
        try:
            tree.clearSelection()
            item.setSelected(True)
            tree.setCurrentItem(item)
            if scroll:
                tree.scrollToItem(
                    item, QAbstractItemView.ScrollHint.PositionAtCenter
                )
        finally:
            tree.blockSignals(False)
            self._inspector_tree_syncing = previous

    def _populate_results(self, result):
        rs = list(result.get("results_summary", []) or [])
        self._live_buffers = {}
        self._result_entries = rs
        self._inspector_user_sized = False
        keys_hook = getattr(self.plugin, "result_param_keys", None)
        if callable(keys_hook):
            param_keys = list(keys_hook(rs) or [])
        else:
            param_keys = self._result_param_keys(rs)
        flat = self._flat_rows_from_entries(rs, param_keys)
        self._result_rows = flat
        self._active_result_index = 0 if flat else -1

        self._sync_parameter_tabs(param_keys)
        self._populate_results_tree(flat)
        self._sync_results_tree_minimum_height()
        if flat:
            self._select_tree_item(0, scroll=True)
        self._update_inspector_detail_card()

        populate_hook = getattr(
            self.plugin, "populate_result_views", None
        )
        if callable(populate_hook):
            populate_hook(self, result, rs, param_keys)
        else:
            self._populate_parameter_views(rs, param_keys)

        for key in self._result_view_keys:
            self.plot_settings.prepare(key)
        if flat:
            self._set_active_result(0, sync_tree=False, sync_view=False)
        else:
            self._reset_trajectory_empty()
        self._last_view_result = result
        self._refresh_view_availability()
        current_key = getattr(self, "_view_key", "steps")
        if current_key not in ("steps", "landscape"):
            self._ensure_plugin_view(current_key)
        for key in list(getattr(self, "_plugin_views", {}).keys()):
            self._render_plugin_view(key, result)
        self._open_inspector_for_results()
        QTimer.singleShot(0, self._apply_inspector_splitter_sizes)

    # --------------------------------------------------------- parameters
    def _update_parameter_splitter_handle(self):
        splitter = getattr(self, "main_splitter", None)
        if splitter is None:
            return
        handle = splitter.handle(1)
        if handle is None:
            return
        collapsed = bool(getattr(self, "_parameter_collapsed", False))
        handle.setEnabled(not collapsed)
        handle.setCursor(
            Qt.CursorShape.ArrowCursor
            if collapsed else Qt.CursorShape.SplitHCursor
        )

    def _save_parameter_width(self):
        splitter = getattr(self, "main_splitter", None)
        if splitter is None:
            return
        sizes = splitter.sizes()
        if len(sizes) < 2:
            return
        width = int(sizes[0])
        if width <= int(self._PARAMETER_RAIL_WIDTH):
            return
        min_width = int(getattr(self, "_parameter_min_width", 340))
        max_width = int(getattr(
            self, "_parameter_max_width", self._PARAMETER_MAX_WIDTH
        ))
        self._parameter_width = max(
            min_width, min(max_width, width)
        )

    def _set_parameter_collapsed(self, collapsed):
        collapsed = bool(collapsed)
        if not collapsed:
            self._save_parameter_width()
        self._parameter_collapsed = collapsed
        panel = getattr(self, "left_panel", None)
        if panel is not None:
            panel.setVisible(not collapsed)
        rail = getattr(self, "parameter_rail", None)
        if rail is not None:
            rail.setVisible(collapsed)
        self._update_parameter_splitter_handle()
        self._apply_parameter_splitter_sizes()

    def _collapse_parameter_panel(self):
        if not getattr(self, "_parameter_collapsed", False):
            self._save_parameter_width()
        self._set_parameter_collapsed(True)

    def _toggle_parameter_panel(self):
        self._set_parameter_collapsed(
            not bool(getattr(self, "_parameter_collapsed", False))
        )

    def _apply_parameter_splitter_sizes(self):
        splitter = getattr(self, "main_splitter", None)
        if splitter is None:
            return
        if getattr(self, "_parameter_layout_syncing", False):
            return
        sizes = splitter.sizes()
        total = int(sum(sizes)) if sizes else 0
        if total <= 0:
            total = int(splitter.width()) - int(splitter.handleWidth())
        if total <= 0:
            return
        if getattr(self, "_parameter_collapsed", False):
            rail_width = int(self._PARAMETER_RAIL_WIDTH)
            rail_width = max(1, min(rail_width, max(1, total - 1)))
            target = [rail_width, max(1, total - rail_width)]
        else:
            min_width = int(getattr(self, "_parameter_min_width", 340))
            max_width = int(getattr(
                self, "_parameter_max_width", self._PARAMETER_MAX_WIDTH
            ))
            desired = getattr(self, "_parameter_width", None)
            if desired is None:
                desired = min_width
            desired = int(desired)
            desired = max(min_width, min(max_width, desired))
            right_min = 480
            max_left = max(min_width, total - right_min)
            desired = max(1, min(desired, max_left))
            target = [desired, max(1, total - desired)]
        current = splitter.sizes()
        if (
            len(current) == 2
            and abs(int(current[0]) - target[0]) <= 1
            and abs(int(current[1]) - target[1]) <= 1
        ):
            return
        self._parameter_layout_syncing = True
        try:
            splitter.setSizes(target)
        finally:
            self._parameter_layout_syncing = False
        QTimer.singleShot(0, self._apply_inspector_splitter_sizes)

    def _on_main_splitter_moved(self, pos, index):
        if getattr(self, "_parameter_layout_syncing", False):
            return
        if getattr(self, "_parameter_collapsed", False):
            QTimer.singleShot(0, self._apply_parameter_splitter_sizes)
            return
        splitter = getattr(self, "main_splitter", None)
        if splitter is None:
            return
        sizes = splitter.sizes()
        if len(sizes) < 2:
            return
        width = int(sizes[0])
        if width <= 0:
            return
        min_width = int(getattr(self, "_parameter_min_width", 340))
        max_width = int(getattr(
            self, "_parameter_max_width", self._PARAMETER_MAX_WIDTH
        ))
        clamped = max(min_width, min(max_width, width))
        self._parameter_width = clamped
        if clamped != width:
            QTimer.singleShot(0, self._apply_parameter_splitter_sizes)
        QTimer.singleShot(0, self._apply_inspector_splitter_sizes)

    # ----------------------------------------------------------- inspector
    def _inspector_is_narrow(self):
        try:
            width = int(self.width())
        except Exception:
            width = 0
        return width > 0 and width < self._INSPECTOR_NARROW_WIDTH

    def _set_inspector_effective_open(self, open_state):
        open_state = bool(open_state)
        self._inspector_effective_open = open_state
        panel = getattr(self, "inspector_panel", None)
        if panel is not None:
            panel.setVisible(open_state)
        header_tabs = getattr(self, "inspector_header_tabs", None)
        if header_tabs is not None:
            header_tabs.setVisible(open_state)
        rail = getattr(self, "inspector_rail", None)
        if rail is not None:
            rail.setVisible(not open_state)
        self._update_inspector_splitter_handle()
        self._update_inspector_rail_badge()
        self._apply_inspector_emphasis()
        self._apply_inspector_splitter_sizes()

    def _update_inspector_splitter_handle(self):
        splitter = getattr(self, "inspector_splitter", None)
        if splitter is None:
            return
        handle = splitter.handle(1)
        if handle is None:
            return
        opened = bool(getattr(self, "_inspector_effective_open", False))
        handle.setEnabled(opened)
        handle.setCursor(
            Qt.CursorShape.SplitVCursor
            if opened else Qt.CursorShape.ArrowCursor
        )

    def _set_inspector_open_intent(self, requested):
        requested = bool(requested)
        self._inspector_requested_open = requested
        narrow = self._inspector_is_narrow()
        self._inspector_pending_open = bool(requested and narrow)
        self._set_inspector_effective_open(bool(requested and not narrow))
        QTimer.singleShot(0, self._apply_inspector_splitter_sizes)

    def _open_inspector_for_results(self):
        tabs = getattr(self, "inspector_tabs", None)
        header_tabs = getattr(self, "inspector_header_tabs", None)
        index = int(getattr(self, "inspector_results_tab_index", 0))
        if tabs is not None or header_tabs is not None:
            widgets = [
                widget for widget in (tabs, header_tabs)
                if widget is not None
            ]
            for widget in widgets:
                widget.blockSignals(True)
            try:
                if tabs is not None and index >= 0:
                    if tabs.currentIndex() != index:
                        tabs.setCurrentIndex(index)
                if header_tabs is not None and index >= 0:
                    if header_tabs.currentIndex() != index:
                        header_tabs.setCurrentIndex(index)
            finally:
                for widget in widgets:
                    widget.blockSignals(False)
        self._set_inspector_open_intent(True)

    def _collapse_inspector(self):
        self._inspector_requested_open = False
        self._inspector_pending_open = False
        self._set_inspector_effective_open(False)

    def _toggle_inspector(self):
        if self._inspector_requested_open:
            self._collapse_inspector()
            return
        self._set_inspector_open_intent(True)

    def _apply_inspector_responsive_state(self):
        if not hasattr(self, "inspector_splitter"):
            return
        narrow = self._inspector_is_narrow()
        requested = bool(getattr(self, "_inspector_requested_open", False))
        self._inspector_pending_open = bool(requested and narrow)
        self._set_inspector_effective_open(bool(requested and not narrow))

    def _inspector_header_height(self):
        layout = getattr(self, "inspector_panel", None)
        layout = layout.layout() if layout is not None else None
        height = 0
        if layout is not None and layout.count() > 0:
            item = layout.itemAt(0)
            if item is not None:
                try:
                    height = int(item.sizeHint().height())
                except Exception:
                    height = 0
                try:
                    height = max(height, int(item.geometry().height()))
                except Exception:
                    pass
        if height <= 0:
            header_tabs = getattr(self, "inspector_header_tabs", None)
            title = getattr(self, "inspector_title", None)
            button = getattr(self, "inspector_collapse_button", None)
            for widget in (title, header_tabs, button):
                if widget is not None:
                    try:
                        height = max(
                            height, int(widget.sizeHint().height())
                        )
                    except Exception:
                        pass
        return max(1, height or 24)

    def _inspector_tabs_chrome(self):
        tabs = getattr(self, "inspector_tabs", None)
        page = tabs.currentWidget() if tabs is not None else None
        if (
            tabs is not None
            and page is not None
            and tabs.width() > 0
            and page.width() > 0
            and tabs.height() > 0
            and page.height() > 0
        ):
            width = int(tabs.width()) - int(page.width())
            height = int(tabs.height()) - int(page.height())
            if 0 <= width <= 8 and 0 <= height <= 8:
                return width, height
        return 2, 1

    def _results_tree_row_height(self):
        tree = self.results_tree
        if tree.topLevelItemCount() > 0:
            item = tree.topLevelItem(0)
            index = tree.indexFromItem(item)
            height = 0
            if index.isValid():
                try:
                    height = int(tree.sizeHintForIndex(index).height())
                except Exception:
                    height = 0
            if height <= 0:
                try:
                    height = int(tree.sizeHintForRow(0))
                except Exception:
                    height = 0
            if height > 0:
                return height
        return max(1, int(tree.fontMetrics().height()) + 8)

    def _results_tree_visible_row_count(self):
        tree = self.results_tree
        count = 0
        for top_index in range(tree.topLevelItemCount()):
            top = tree.topLevelItem(top_index)
            if top is None or top.isHidden():
                continue
            count += 1
            if not top.isExpanded():
                continue
            for child_index in range(top.childCount()):
                child = top.child(child_index)
                if child is not None and not child.isHidden():
                    count += 1
        return count

    def _results_tree_frame_height(self):
        tree = self.results_tree
        try:
            width = max(1, int(tree.frameWidth()))
        except Exception:
            width = 1
        return width * 2

    def _sync_results_tree_minimum_height(self):
        tree = getattr(self, "results_tree", None)
        if tree is None:
            return
        rows = self._results_tree_visible_row_count()
        row_height = self._results_tree_row_height()
        frame = self._results_tree_frame_height()
        minimum = min(
            max(1, rows) * row_height + frame,
            2 * row_height + frame,
        )
        minimum = max(frame + 1, int(minimum))
        if int(tree.minimumHeight()) != minimum:
            tree.setMinimumHeight(minimum)

    def _results_tree_minimum_height(self):
        tree = self.results_tree
        return max(
            1,
            int(tree.minimumHeight()),
            self._results_tree_frame_height(),
        )

    def _results_tree_content_height(self):
        rows = self._results_tree_visible_row_count()
        row_height = self._results_tree_row_height()
        frame = self._results_tree_frame_height()
        if rows <= 0:
            return self._results_tree_minimum_height()
        return max(
            self._results_tree_minimum_height(),
            rows * row_height + frame,
        )

    @staticmethod
    def _widget_required_height(widget, width):
        if widget is None:
            return 0
        if width > 0:
            try:
                if widget.hasHeightForWidth():
                    height = int(widget.heightForWidth(int(width)))
                    if height > 0:
                        return height
            except Exception:
                pass
        try:
            height = int(widget.sizeHint().height())
            if height > 0:
                return height
        except Exception:
            pass
        return max(0, int(widget.height()))

    def _inspector_results_page_height(self, *, full_rows):
        tabs = getattr(self, "inspector_tabs", None)
        if tabs is None:
            return 0
        page = tabs.widget(int(getattr(
            self, "inspector_results_tab_index", 0
        )))
        if page is None or page.layout() is None:
            return 0
        page_layout = page.layout()
        page_margins = page_layout.contentsMargins()
        panel = self.inspector_panel
        panel_width = int(panel.width())
        if panel_width <= 0:
            panel_width = int(self.inspector_splitter.width())
        if panel_width <= 0:
            panel_width = int(self.right_panel.width())
        if panel_width <= 0:
            panel_width = 1038
        panel_margins = panel.layout().contentsMargins()
        tabs_width_chrome, _ = self._inspector_tabs_chrome()
        page_width = max(
            1,
            panel_width
            - panel_margins.left()
            - panel_margins.right()
            - tabs_width_chrome,
        )
        card_width = max(
            1,
            page_width
            - page_margins.left()
            - page_margins.right(),
        )
        card_height = self._widget_required_height(
            self.inspector_detail_card, card_width
        )
        tree_height = (
            self._results_tree_content_height()
            if full_rows
            else self._results_tree_minimum_height()
        )
        spacing = int(page_layout.spacing())
        if spacing < 0:
            spacing = 0
        return int(
            page_margins.top()
            + page_margins.bottom()
            + card_height
            + spacing
            + tree_height
        )

    def _inspector_required_height(self, *, full_rows):
        panel = getattr(self, "inspector_panel", None)
        if panel is None or panel.layout() is None:
            return int(self._INSPECTOR_MIN_HEIGHT)
        panel_layout = panel.layout()
        margins = panel_layout.contentsMargins()
        spacing = int(panel_layout.spacing())
        if spacing < 0:
            spacing = 0
        _, tabs_height_chrome = self._inspector_tabs_chrome()
        return int(
            margins.top()
            + margins.bottom()
            + self._inspector_header_height()
            + spacing
            + tabs_height_chrome
            + self._inspector_results_page_height(full_rows=full_rows)
        )

    def _inspector_minimum_height(self):
        return max(
            int(self._INSPECTOR_MIN_HEIGHT),
            self._inspector_required_height(full_rows=False),
        )

    def _inspector_auto_height(self):
        return max(
            self._inspector_minimum_height(),
            self._inspector_required_height(full_rows=True),
        )

    def _inspector_size_hint_height(self):
        return min(
            self._inspector_auto_height(),
            int(self._INSPECTOR_MAX_HEIGHT),
        )

    def _apply_inspector_splitter_sizes(self):
        splitter = getattr(self, "inspector_splitter", None)
        if splitter is None:
            return
        if getattr(self, "_inspector_layout_syncing", False):
            return
        sizes = splitter.sizes()
        total = int(sum(sizes)) if sizes else 0
        if total <= 0:
            total = int(splitter.height()) - int(splitter.handleWidth())
        if total <= 0:
            return
        if self._inspector_effective_open:
            min_height = self._inspector_minimum_height()
            if getattr(self, "_inspector_user_sized", False):
                desired = int(getattr(
                    self, "_inspector_height",
                    self._INSPECTOR_DEFAULT_HEIGHT,
                ))
            else:
                desired = self._inspector_auto_height()
            plot_min = 220
            max_height = min(
                int(self._INSPECTOR_MAX_HEIGHT),
                max(min_height, total - plot_min),
            )
            max_height = max(min_height, max_height)
            desired = max(min_height, min(desired, max_height))
            desired = min(desired, max(1, total - 1))
            if not getattr(self, "_inspector_user_sized", False):
                self._inspector_height = desired
            target = [max(1, total - desired), desired]
        else:
            rail_height = int(self._INSPECTOR_RAIL_HEIGHT)
            rail_height = max(1, min(rail_height, max(1, total - 1)))
            target = [max(1, total - rail_height), rail_height]
        current = splitter.sizes()
        if (
            len(current) == 2
            and abs(int(current[0]) - target[0]) <= 1
            and abs(int(current[1]) - target[1]) <= 1
        ):
            return
        self._inspector_layout_syncing = True
        try:
            splitter.setSizes(target)
        finally:
            self._inspector_layout_syncing = False

    def _on_inspector_splitter_moved(self, pos, index):
        if getattr(self, "_inspector_layout_syncing", False):
            return
        if not self._inspector_effective_open:
            QTimer.singleShot(0, self._apply_inspector_splitter_sizes)
            return
        splitter = getattr(self, "inspector_splitter", None)
        if splitter is None:
            return
        sizes = splitter.sizes()
        if len(sizes) < 2:
            return
        height = int(sizes[1])
        if height <= 0:
            return
        min_height = self._inspector_minimum_height()
        clamped = max(
            min_height,
            min(self._INSPECTOR_MAX_HEIGHT, height),
        )
        self._inspector_user_sized = True
        self._inspector_height = clamped
        if clamped != height:
            QTimer.singleShot(0, self._apply_inspector_splitter_sizes)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply_inspector_responsive_state()
        QTimer.singleShot(0, self._apply_inspector_splitter_sizes)
        QTimer.singleShot(0, self._apply_parameter_splitter_sizes)
        self._schedule_plot_axis_alignment()

    def showEvent(self, event):
        super().showEvent(event)
        self._apply_inspector_responsive_state()
        QTimer.singleShot(0, self._apply_inspector_splitter_sizes)
        QTimer.singleShot(0, self._apply_parameter_splitter_sizes)

    def _update_inspector_tab_labels(self):
        unread = bool(getattr(self, "_inspector_log_unread", False))
        label = "Log \u2022" if unread else "Log"
        tabs = getattr(self, "inspector_tabs", None)
        if tabs is not None:
            index = int(getattr(self, "inspector_log_tab_index", -1))
            if 0 <= index < tabs.count():
                tabs.setTabText(index, label)
        header_tabs = getattr(self, "inspector_header_tabs", None)
        if header_tabs is not None:
            index = int(getattr(self, "inspector_log_tab_index", -1))
            if 0 <= index < header_tabs.count():
                header_tabs.setTabText(index, label)

    def _update_inspector_rail_badge(self):
        badge = getattr(self, "inspector_rail_badge", None)
        if badge is None:
            return
        pending = bool(getattr(self, "_inspector_pending_open", False))
        unread = bool(getattr(self, "_inspector_log_unread", False))
        if pending:
            text = "\u25cf"
            tip = "Pending: widen the window to open the Inspector."
        elif unread:
            text = "\u2022"
            tip = "New log output available."
        else:
            text = ""
            tip = ""
        badge.setText(text)
        badge.setToolTip(tip)
        badge.setVisible(
            bool(text) and not bool(self._inspector_effective_open)
        )
        button = getattr(self, "inspector_rail_button", None)
        if button is not None:
            if pending:
                button.setToolTip(
                    "Open Inspector (waiting for a wider window)"
                )
            elif unread:
                button.setToolTip("Open Inspector (new log output)")
            else:
                button.setToolTip("Open Inspector")

    def _on_inspector_header_tab_changed(self, index):
        tabs = getattr(self, "inspector_tabs", None)
        if tabs is None:
            return
        try:
            index = int(index)
        except (TypeError, ValueError):
            return
        if 0 <= index < tabs.count() and tabs.currentIndex() != index:
            tabs.setCurrentIndex(index)

    def _on_inspector_tab_changed(self, index):
        try:
            index = int(index)
        except (TypeError, ValueError):
            return
        header_tabs = getattr(self, "inspector_header_tabs", None)
        if (
            header_tabs is not None
            and 0 <= index < header_tabs.count()
            and header_tabs.currentIndex() != index
        ):
            header_tabs.blockSignals(True)
            try:
                header_tabs.setCurrentIndex(index)
            finally:
                header_tabs.blockSignals(False)
        if index == int(getattr(self, "inspector_log_tab_index", -1)):
            if getattr(self, "_inspector_log_unread", False):
                self._inspector_log_unread = False
                self._update_inspector_tab_labels()
                self._update_inspector_rail_badge()

    def _on_inspector_tree_toggled(self, _item):
        QTimer.singleShot(0, self._update_inspector_tree_height)

    def _update_inspector_tree_height(self):
        self._sync_results_tree_minimum_height()
        host = getattr(self, "inspector_host", None)
        if host is not None and host.layout() is not None:
            host.layout().invalidate()
            host.layout().activate()
        self.inspector_panel.updateGeometry()
        if not getattr(self, "_inspector_user_sized", False):
            self._apply_inspector_splitter_sizes()

    def _update_inspector_detail_card(self):
        row = self._current_result_row()
        labels = getattr(self, "inspector_detail_labels", {})
        if row is None:
            self.inspector_detail_name.setText("No parameter selected")
            self.inspector_detail_pass.setText("")
            for label in labels.values():
                label.setText("\u2014")
            QTimer.singleShot(0, self._apply_inspector_splitter_sizes)
            return
        param = str(row.get("param") or row.get("_param") or "")
        if param:
            self.inspector_detail_name.setText(parameter_html(
                param,
                self._parameter_symbols,
                font_px=14,
                include_single_letter=True,
            ))
        else:
            self.inspector_detail_name.setText("No parameter selected")
        self.inspector_detail_pass.setText(self._result_row_label(row))
        if "true" in labels:
            labels["true"].setText(self._format_value(row.get("true")))
        if "inferred" in labels:
            labels["inferred"].setText(
                self._format_value(row.get("inferred"))
            )
        if "error" in labels:
            labels["error"].setText(
                self._format_rel_error(row.get("rel_error"))
            )
        if "sigma" in labels:
            labels["sigma"].setText(
                self._format_value(row.get("sigma"), sigma=True)
            )
        if "converged" in labels:
            converged = row.get("converged")
            if converged is None:
                text = "\u2014"
            else:
                text = "True" if bool(converged) else "False"
            labels["converged"].setText(text)
        QTimer.singleShot(0, self._apply_inspector_splitter_sizes)

    def _current_inspector_selection(self):
        row = self._current_result_row()
        if row is None:
            return None
        entry_index = row.get("entry_index", row.get("entry_idx"))
        selection = {
            "row_index": int(self._active_result_index),
            "param": row.get("param") or row.get("_param"),
            "pass_index": row.get("pass_index"),
            "pass_name": row.get("pass_name") or "",
        }
        if entry_index is not None:
            try:
                selection["entry_index"] = int(entry_index)
            except (TypeError, ValueError):
                pass
        return selection

    def _apply_inspector_selection_to_view(self, key):
        key = str(key or "")
        if key in ("", "steps", "landscape"):
            return
        view_obj = getattr(self, "_plugin_views", {}).get(key)
        if view_obj is None:
            return
        method = getattr(view_obj, "apply_inspector_selection", None)
        if not callable(method):
            return
        selection = self._current_inspector_selection()
        previous = getattr(self, "_inspector_selection_syncing", False)
        self._inspector_selection_syncing = True
        try:
            method(selection)
        except Exception:
            pass
        finally:
            self._inspector_selection_syncing = previous

    def _resolve_inspector_row_for_view_selection(self, selection):
        rows = list(getattr(self, "_result_rows", []) or [])
        if not rows:
            return None
        if isinstance(selection, dict):
            entry_index = selection.get(
                "entry_index",
                selection.get("entry_idx", selection.get("row_index")),
            )
            pass_index = selection.get("pass_index")
            pass_name = selection.get("pass_name")
        else:
            entry_index = selection
            pass_index = None
            pass_name = None

        def _matches(row):
            if entry_index is not None:
                try:
                    row_entry = row.get(
                        "entry_index", row.get("entry_idx")
                    )
                    if row_entry is not None:
                        return int(row_entry) == int(entry_index)
                except (TypeError, ValueError):
                    pass
            if pass_index is not None:
                try:
                    if int(row.get("pass_index")) != int(pass_index):
                        return False
                except (TypeError, ValueError):
                    return False
                if pass_name:
                    row_name = str(row.get("pass_name") or "")
                    if row_name and row_name != str(pass_name):
                        return False
                return True
            if pass_name:
                return str(row.get("pass_name") or "") == str(pass_name)
            return False

        candidates = [
            index for index, row in enumerate(rows) if _matches(row)
        ]
        if not candidates:
            return None
        current = self._current_result_row()
        focused_param = None
        if current is not None:
            focused_param = current.get("param") or current.get("_param")
        if focused_param:
            for index in candidates:
                row = rows[index]
                if (
                    row.get("param") or row.get("_param")
                ) == focused_param:
                    return index
        return candidates[0]

    def on_view_selection_changed(self, view_key, selection):
        if getattr(self, "_inspector_selection_syncing", False):
            return
        if str(view_key or "") != self._current_view_key():
            return
        target = self._resolve_inspector_row_for_view_selection(selection)
        if target is None:
            return
        previous = getattr(self, "_inspector_selection_syncing", False)
        self._inspector_selection_syncing = True
        try:
            self._set_active_result(
                target, sync_tree=True, sync_view=False
            )
        finally:
            self._inspector_selection_syncing = previous

    def _apply_inspector_emphasis(self):
        row = (
            self._current_result_row()
            if (
                getattr(self, "_inspector_effective_open", False)
                and not getattr(self, "_live_mode", False)
            )
            else None
        )
        param = None
        matching_entries = set()
        if row is not None:
            param = row.get("param") or row.get("_param")
            if param:
                for candidate in getattr(self, "_result_rows", []) or []:
                    if (
                        candidate.get("param")
                        or candidate.get("_param")
                    ) != param:
                        continue
                    entry_index = candidate.get(
                        "entry_index", candidate.get("entry_idx")
                    )
                    try:
                        matching_entries.add(int(entry_index))
                    except (TypeError, ValueError):
                        continue
        plots = (
            getattr(self, "value_plot", None),
            getattr(self, "loss_plot", None),
        )
        dim = float(self._INSPECTOR_DIM_OPACITY)
        for plot in plots:
            if plot is None:
                continue
            for item in list(getattr(plot, "items", []) or []):
                kind = getattr(item, "_trace_kind", None)
                if kind is None:
                    continue
                if not param:
                    opacity = 1.0
                elif kind == "parameter":
                    opacity = (
                        1.0
                        if getattr(item, "_trace_param", None) == param
                        else dim
                    )
                elif kind == "loss":
                    entry_index = getattr(
                        item, "_trace_entry_index", None
                    )
                    try:
                        matched = int(entry_index) in matching_entries
                    except (TypeError, ValueError):
                        matched = False
                    opacity = 1.0 if matched else dim
                elif kind == "reference":
                    ref_param = getattr(item, "_trace_param", None)
                    if ref_param is None:
                        opacity = 1.0
                    else:
                        opacity = 1.0 if ref_param == param else dim
                else:
                    opacity = 1.0
                try:
                    item.setOpacity(opacity)
                except Exception:
                    pass

    @staticmethod
    def _point_segment_dist2(px, py, x1, y1, x2, y2):
        vx = x2 - x1
        vy = y2 - y1
        wx = px - x1
        wy = py - y1
        length2 = vx * vx + vy * vy
        if length2 <= 1e-12:
            return wx * wx + wy * wy
        t = (wx * vx + wy * vy) / length2
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
        dx = px - (x1 + t * vx)
        dy = py - (y1 + t * vy)
        return dx * dx + dy * dy

    def _hit_test_trace(self, plot, scene_pos):
        if plot is None:
            return None
        try:
            vb = plot.vb
            if not vb.sceneBoundingRect().contains(scene_pos):
                return None
        except Exception:
            return None
        best = None
        best_dist2 = None
        tolerance2 = 10.0 * 10.0
        px = float(scene_pos.x())
        py = float(scene_pos.y())
        for item in list(getattr(plot, "items", []) or []):
            kind = getattr(item, "_trace_kind", None)
            if kind not in ("parameter", "loss"):
                continue
            try:
                if not item.isVisible():
                    continue
                xs, ys = item.getData()
            except Exception:
                continue
            if xs is None or ys is None:
                continue
            try:
                x_arr = np.asarray(xs, dtype=float).ravel()
                y_arr = np.asarray(ys, dtype=float).ravel()
            except Exception:
                continue
            n = min(x_arr.size, y_arr.size)
            if n <= 0:
                continue
            mask = np.isfinite(x_arr[:n]) & np.isfinite(y_arr[:n])
            if not np.any(mask):
                continue
            previous = None
            for index in range(n):
                if not mask[index]:
                    previous = None
                    continue
                try:
                    scene_pt = vb.mapViewToScene(
                        QPointF(
                            float(x_arr[index]), float(y_arr[index])
                        )
                    )
                except Exception:
                    previous = None
                    continue
                sx = float(scene_pt.x())
                sy = float(scene_pt.y())
                if previous is None:
                    dx = sx - px
                    dy = sy - py
                    dist2 = dx * dx + dy * dy
                else:
                    dist2 = self._point_segment_dist2(
                        px, py, previous[0], previous[1], sx, sy
                    )
                previous = (sx, sy)
                if best_dist2 is None or dist2 < best_dist2:
                    best_dist2 = dist2
                    best = item
        if best is None or best_dist2 is None:
            return None
        if best_dist2 > tolerance2:
            return None
        return best

    def _find_result_row_index(self, *, param, entry_index=None):
        rows = getattr(self, "_result_rows", []) or []
        target_entry = None
        if entry_index is not None:
            try:
                target_entry = int(entry_index)
            except (TypeError, ValueError):
                target_entry = None
        for index, row in enumerate(rows):
            row_param = row.get("param") or row.get("_param")
            if row_param != param:
                continue
            if target_entry is not None:
                row_entry = row.get("entry_index", row.get("entry_idx"))
                try:
                    if int(row_entry) != target_entry:
                        continue
                except (TypeError, ValueError):
                    continue
            return index
        return None

    def _loss_click_row_index(self, entry_index):
        rows = getattr(self, "_result_rows", []) or []
        try:
            target_entry = int(entry_index)
        except (TypeError, ValueError):
            return None
        candidates = []
        for index, row in enumerate(rows):
            row_entry = row.get("entry_index", row.get("entry_idx"))
            try:
                if int(row_entry) == target_entry:
                    candidates.append(index)
            except (TypeError, ValueError):
                continue
        if not candidates:
            return None
        current = self._current_result_row()
        focused_param = None
        if current is not None:
            focused_param = current.get("param") or current.get("_param")
        if focused_param:
            for index in candidates:
                row = rows[index]
                if (
                    row.get("param") or row.get("_param")
                ) == focused_param:
                    return index
        return candidates[0]

    def _on_steps_plot_clicked(self, event):
        try:
            if not getattr(self, "_inspector_effective_open", False):
                return
            if event.button() != Qt.MouseButton.LeftButton:
                return
            if str(getattr(self, "_view_key", "steps")) != "steps":
                return
            if getattr(self, "_live_mode", False):
                return
            scene_pos = event.scenePos()
        except Exception:
            return
        hit = None
        for plot in (
            getattr(self, "value_plot", None),
            getattr(self, "loss_plot", None),
        ):
            hit = self._hit_test_trace(plot, scene_pos)
            if hit is not None:
                break
        if hit is None:
            return
        kind = getattr(hit, "_trace_kind", None)
        if kind == "parameter":
            target = self._find_result_row_index(
                param=getattr(hit, "_trace_param", None),
                entry_index=getattr(hit, "_trace_entry_index", None),
            )
        elif kind == "loss":
            target = self._loss_click_row_index(
                getattr(hit, "_trace_entry_index", None)
            )
        else:
            target = None
        if target is not None:
            self._set_active_result(target)

    def _on_result_selection_changed(self):
        if getattr(self, "_inspector_tree_syncing", False):
            return
        rows = getattr(self, "_result_rows", []) or []
        selected = self.results_tree.selectedItems()
        row_index = None
        for item in selected:
            data = item.data(0, Qt.ItemDataRole.UserRole)
            try:
                data = int(data)
            except (TypeError, ValueError):
                continue
            if 0 <= data < len(rows):
                row_index = data
                break
        if row_index is None:
            active = int(getattr(self, "_active_result_index", -1))
            if 0 <= active < len(rows):
                self._select_tree_item(active)
            return
        self._set_active_result(row_index, sync_tree=False)

    def _append_log(self, text):
        if not hasattr(self, "log_edit"):
            return
        self.log_edit.append(str(text))
        log_tab_active = bool(
            getattr(self, "_inspector_effective_open", False)
            and hasattr(self, "inspector_tabs")
            and self.inspector_tabs.currentIndex()
            == self.inspector_log_tab_index
        )
        self._inspector_log_unread = not log_tab_active
        self._update_inspector_tab_labels()
        self._update_inspector_rail_badge()

    def _clear_log(self):
        if hasattr(self, "log_edit"):
            self.log_edit.clear()
        self._loss_scan_logged_minima.clear()
        self._inspector_log_unread = False
        self._update_inspector_tab_labels()
        self._update_inspector_rail_badge()

    def _reset_trajectory_empty(self):
        self._result_entries = []
        self._result_param_keys = []
        self._live_mode = False
        self._clear_plot(self.value_plot)
        self._clear_plot(self.loss_plot)
        self.value_plot.getAxis("bottom").setStyle(showValues=False)
        self.loss_plot.getAxis("bottom").setStyle(showValues=True)
        self._add_zero_loss_line()
        self._set_value_plot_label(self._plot_mode)
        self._set_axis_label(self.loss_plot, "bottom", "optimizer step")
        self._set_axis_label(self.loss_plot, "left", "loss")
        self._clear_legend_corners("parameter", "loss")
        self._render_legends([], [])
        self._schedule_plot_styles()
        if (
            getattr(self, "_view_key", "steps") == "landscape"
            and getattr(self, "_loss_scan_result", None) is not None
        ):
            self._render_loss_scan_result()

    def _set_active_result(self, index, *, sync_tree=True, sync_view=True):
        rows = getattr(self, "_result_rows", [])
        if not rows:
            return
        index = min(max(int(index), 0), len(rows) - 1)
        self._active_result_index = index
        if sync_tree:
            self._select_tree_item(index, scroll=False)
        self._update_inspector_detail_card()
        self._apply_inspector_emphasis()
        row = rows[index]
        render_hook = getattr(
            self.plugin, "render_selected_result", None
        )
        if callable(render_hook):
            render_hook(self, row)
        else:
            self._render_selected_result(row)
        if sync_view:
            self._apply_inspector_selection_to_view(
                self._current_view_key()
            )

    # ------------------------------------------------------------------ live plots
    def _pass_initial_guess(self, spec):
        params = [
            str(p).strip() for p in (spec.get("params") or [])
            if str(p).strip()
        ]
        defaults = self._plugin_default_initial_guess(params)
        given = spec.get("initial_guess") or {}
        if not isinstance(given, dict):
            given = {}
        out = {}
        for key in params:
            value = given.get(key, defaults.get(key))
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(number):
                out[key] = number
        return out

    def _show_initial_guesses(self, config):
        cfg = dict(config or {})
        passes = list(cfg.get("passes") or [])
        if not passes:
            try:
                passes = self._table_to_passes()
            except Exception:
                passes = []
        true_params = dict(cfg.get("true_params") or {})
        base_int = cfg.get("base_int_params")
        if isinstance(base_int, dict):
            for key, value in base_int.items():
                true_params.setdefault(key, value)
        param_keys = []
        for spec in passes:
            if not isinstance(spec, dict):
                continue
            for key in spec.get("params") or []:
                key = str(key).strip()
                if key and key not in param_keys:
                    param_keys.append(key)
        if not param_keys:
            param_keys = self._pass_table_param_keys()
        self._live_buffers = {}
        for idx, spec in enumerate(passes, start=1):
            if not isinstance(spec, dict):
                continue
            params = [
                str(p).strip() for p in (spec.get("params") or [])
                if str(p).strip()
            ]
            if not params:
                continue
            self._live_buffers[(0, idx)] = {
                "int_idx": 0,
                "pass_index": idx,
                "pass_name": str(spec.get("name") or f"Pass {idx}"),
                "param_keys": params,
                "initial_guess": self._pass_initial_guess(spec),
                "true": {
                    key: true_params.get(key) for key in params
                },
                "points": [],
            }
        self._sync_parameter_tabs(param_keys)
        self._invalidate_plugin_views()
        self._clear_legend_corners("parameter", "loss")
        self._live_mode = True
        self._render_live_views()

    def _on_live(self, event):
        if not isinstance(event, dict):
            return
        event_type = str(event.get("type") or "")
        try:
            int_idx = int(event.get("int_idx", 0) or 0)
        except (TypeError, ValueError):
            int_idx = 0
        try:
            pass_index = int(event.get("pass_index", 1) or 1)
        except (TypeError, ValueError):
            pass_index = 1
        key = (int_idx, pass_index)
        if event_type == "pass_start":
            params = [
                str(p).strip() for p in (event.get("param_keys") or [])
                if str(p).strip()
            ]
            buf = self._live_buffers.setdefault(key, {
                "int_idx": int_idx,
                "pass_index": pass_index,
                "points": [],
                "true": {},
            })
            buf.update({
                "pass_name": str(
                    event.get("pass_name") or f"Pass {pass_index}"
                ),
                "param_keys": params,
                "initial_guess": dict(
                    event.get("initial_guess") or {}
                ),
                "points": [],
                "trajectory": None,
            })
        elif event_type in ("evaluation", "trajectory"):
            buf = self._live_buffers.get(key)
            if buf is None:
                params = [
                    str(p).strip()
                    for p in (event.get("param_keys") or [])
                    if str(p).strip()
                ]
                buf = {
                    "int_idx": int_idx,
                    "pass_index": pass_index,
                    "pass_name": (
                        str(event.get("pass_name"))
                        if event.get("pass_name")
                        else f"Pass {pass_index}"
                    ),
                    "param_keys": params,
                    "initial_guess": {},
                    "true": {},
                    "points": [],
                    "trajectory": None,
                }
                self._live_buffers[key] = buf
            if event_type == "trajectory":
                trajectory = event.get("trajectory")
                if not isinstance(trajectory, dict):
                    return
                buf["trajectory"] = trajectory
            else:
                try:
                    x_vals = [float(v) for v in (event.get("x") or [])]
                except (TypeError, ValueError):
                    return
                try:
                    loss_val = (
                        float(event.get("loss"))
                        if event.get("loss") is not None else None
                    )
                except (TypeError, ValueError):
                    loss_val = None
                buf["points"].append({
                    "step": len(buf["points"]),
                    "x": x_vals,
                    "loss": loss_val,
                })
        else:
            return

        param_keys = []
        for buf in self._live_buffers.values():
            for param in buf.get("param_keys") or []:
                if param and param not in param_keys:
                    param_keys.append(param)
        if param_keys:
            self._sync_parameter_tabs(param_keys)
            self._live_mode = True
            self._render_live_views()

    @staticmethod
    def _live_true_value(buf, param):
        true_map = buf.get("true") or {}
        if not isinstance(true_map, dict):
            true_map = {}
        candidates = [
            true_map.get(param),
            true_map.get(f"{param}_true"),
            buf.get(f"{param}_true"),
        ]
        for candidate in candidates:
            try:
                value = float(candidate)
            except (TypeError, ValueError):
                continue
            if np.isfinite(value):
                return value
        return None

    @staticmethod
    def _live_initial_value(buf, param):
        initial = (buf.get("initial_guess") or {}).get(param)
        true_map = buf.get("true") or {}
        if initial is None and isinstance(true_map, dict):
            initial = true_map.get(f"{param}_initial_guess")
        try:
            value = float(initial)
        except (TypeError, ValueError):
            return None
        return value if np.isfinite(value) else None

    def _plot_marker(self, plot, x, y, color, symbol, marker_size, name,
                     edge_color=None, edge_width=1.0, trace_kind=None,
                     trace_param=None, trace_entry_index=None):
        try:
            x = float(x)
            y = float(y)
        except (TypeError, ValueError):
            return None
        if not (np.isfinite(x) and np.isfinite(y)):
            return None
        symbol_pen = (
            pg.mkPen(edge_color, width=float(edge_width))
            if edge_color is not None else color
        )
        marker = plot.plot(
            [x],
            [y],
            pen=None,
            symbol=symbol,
            symbolSize=max(7.0, marker_size),
            symbolBrush=color,
            symbolPen=symbol_pen,
            name=name,
        )
        marker._trace_role = "standard"
        marker._trace_kind = trace_kind
        marker._trace_param = trace_param
        marker._trace_entry_index = trace_entry_index
        marker.setDynamicRangeLimit(None)
        return marker

    def _live_entries(self):
        buffers = [
            buf for buf in self._live_buffers.values()
            if isinstance(buf, dict)
        ]
        buffers.sort(key=lambda b: (
            int(b.get("int_idx", 0) or 0),
            int(b.get("pass_index", 0) or 0),
        ))
        entries = []
        for buf in buffers:
            trajectory = buf.get("trajectory")
            if not isinstance(trajectory, dict):
                trajectory = self._fallback_trajectory_from_points(
                    buf.get("points")
                )
            entries.append({
                "int_idx": buf.get("int_idx", 0),
                "pass_index": buf.get("pass_index", 1),
                "pass_name": buf.get("pass_name"),
                "param_keys": list(buf.get("param_keys") or []),
                "initial_guess": dict(buf.get("initial_guess") or {}),
                "true": dict(buf.get("true") or {}),
                "trajectory": trajectory,
            })
        return entries

    def _render_live_views(self):
        if not hasattr(self, "value_plot"):
            return
        entries = self._live_entries()
        param_keys = list(getattr(self, "_param_order", []) or [])
        for entry in entries:
            for key in entry.get("param_keys") or []:
                key = str(key).strip()
                if key and key not in param_keys:
                    param_keys.append(key)
        if param_keys:
            self._sync_parameter_tabs(param_keys)
        self._render_trajectory_entries(
            entries, list(getattr(self, "_param_order", []) or [])
        )

    def closeEvent(self, event):
        self.controller.shutdown()
        if hasattr(self, "scan_controller"):
            self.scan_controller.shutdown()
        self._shutdown_plugin_views()
        super().closeEvent(event)
