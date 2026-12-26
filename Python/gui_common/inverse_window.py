"""Generic inverse-problem GUI shell driven by an inverse model plugin."""

import json
import math
import pickle
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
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
    QSlider,
    QSizePolicy,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtWidgets import QMenu

from model_plugins import get_inverse_plugin

from .markdown_math import md_latex
from .parameter_panel import ParameterPanel
from .segmented_toggle import SegmentedToggle
from .plot_settings import (
    PlotSettingsController,
    apply_plot_trace_style,
    autofit_plot,
    make_plot_settings_button,
    prune_all_nan_scatters,
    trace_line_width,
    trace_marker_size,
)
from .theme import (
    AXIS_COLOR, SURFACE, BORDER, TEXT, MUTED, PLOT_BG, ORANGE,
    PALETTE, PRIMARY_ACTION_STYLE, STOP_ACTION_STYLE, DARK_QSS,
)
from .ui import rich_label as _rich_label
from .workers import BackendJobController


_RUN_IDLE_STYLE = PRIMARY_ACTION_STYLE
_RUN_BUSY_STYLE = STOP_ACTION_STYLE


# ---------------------------------------------------------------------------
# Ground-truth file parsing
# ---------------------------------------------------------------------------
def _parse_gt_file(path: str) -> dict:
    """Parse a ground-truth file (.pkl / .npz / .json) into a dict of param values."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {path}")
    suffix = p.suffix.lower()
    raw = None
    if suffix == ".json":
        with open(p) as f:
            raw = json.load(f)
    elif suffix == ".npz":
        with np.load(p, allow_pickle=True) as data:
            raw = {k: data[k] for k in data.files}
    elif suffix == ".pkl":
        with open(p, "rb") as f:
            raw = pickle.load(f)
    else:
        raise ValueError(f"Unsupported ground-truth file type: {suffix}")

    out = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            arr = np.asarray(v).ravel()
            if arr.size == 1:
                out[k] = float(arr[0])
            else:
                out[k] = arr.tolist()
    else:
        raise ValueError("Ground-truth file must contain a dict of parameters.")
    return out


class InverseWindow(QMainWindow):
    """Reusable inverse-GUI shell for an :class:`InverseModelPlugin`."""

    def __init__(self, plugin=None):
        super().__init__()
        self.plugin = plugin if plugin is not None else get_inverse_plugin()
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
        self._param_views = {}
        self._param_order = []
        self._param_plot_keys = {}
        self._plot_tab_keys = []
        self._live_buffers = {}

        self.controller = BackendJobController(
            str(self.plugin.backend_entry), self
        )
        self.controller.started.connect(self._on_started)
        self.controller.finished.connect(self._on_finished)
        self.controller.failed.connect(self._on_failed)
        self.controller.cancelled.connect(self._on_cancelled)
        self.controller.progress.connect(self._on_progress)
        self.controller.live.connect(self._on_live)

        self._build_ui()
        self._connect_controls()
        # Initialise panel values, passes, grid and ground-truth state.
        self._apply_config_to_ui(self.config)
        self._set_run_idle()

    # ------------------------------------------------------------------ UI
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
        left.setMinimumWidth(360)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(6, 6, 6, 6)
        left_layout.setSpacing(6)

        # ---------- Top Run / Stop action ----------
        self.run_button = QPushButton("Run inference")
        self.run_button.setMinimumHeight(44)
        self.run_button.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.run_button.setStyleSheet(_RUN_IDLE_STYLE)
        left_layout.addWidget(self.run_button)

        # ---------- Scrollable setup body ----------
        self.left_scroll = QScrollArea()
        self.left_scroll.setWidgetResizable(True)
        self.left_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self.left_content = QWidget()
        body = QVBoxLayout(self.left_content)
        body.setContentsMargins(2, 2, 2, 2)
        body.setSpacing(6)

        # ---------- Ground truth ----------
        gt_box = QGroupBox("Ground truth")
        gt_layout = QVBoxLayout(gt_box)
        gt_layout.setSpacing(6)
        self.gt_mode_combo = QComboBox()
        self.gt_mode_combo.addItems(
            ["Synthetic (panel values)", "Load parameters file"]
        )
        self.gt_mode_combo.setToolTip(
            "Synthetic uses the true-parameter panel below directly. "
            "A parameter file populates that panel when parsed."
        )
        gt_layout.addWidget(_rich_label("**Ground-truth source:**", font_px=12))
        gt_layout.addWidget(self.gt_mode_combo)

        # Ground-truth batch presets (QToolButton + QMenu).
        preset_row = QHBoxLayout()
        preset_row.setSpacing(6)
        preset_row.addWidget(_rich_label("**Ground-truth preset:**", font_px=12))
        self.gt_preset_button = QToolButton()
        self.gt_preset_button.setText("Load preset")
        self.gt_preset_button.setMinimumHeight(26)
        self.gt_preset_button.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.gt_preset_button.setPopupMode(
            QToolButton.ToolButtonPopupMode.InstantPopup
        )
        self.gt_preset_menu = QMenu(self.gt_preset_button)
        self.gt_preset_actions = {}
        presets_hook = getattr(self.plugin, "ground_truth_presets", None)
        gt_presets = {}
        if callable(presets_hook):
            try:
                gt_presets = dict(presets_hook() or {})
            except Exception:
                gt_presets = {}
        for preset_key, preset in gt_presets.items():
            preset = dict(preset or {})
            action = self.gt_preset_menu.addAction(
                str(preset.get("label", preset_key))
            )
            action.triggered.connect(
                lambda _checked=False, k=str(preset_key):
                self._apply_ground_truth_preset(k)
            )
            self.gt_preset_actions[str(preset_key)] = action
        self.gt_preset_button.setMenu(self.gt_preset_menu)
        self.gt_preset_button.setEnabled(bool(self.gt_preset_actions))
        self.gt_preset_button.setToolTip(md_latex(
            "Load a built-in ground-truth batch preset (external and "
            "simulation batches plus combination mode).",
            font_px=12,
        ))
        preset_row.addWidget(self.gt_preset_button, 1)
        gt_layout.addLayout(preset_row)

        # File controls are shown only when a parameters file is selected.
        self.gt_file_row_widget = QWidget()
        fr = QHBoxLayout(self.gt_file_row_widget)
        fr.setContentsMargins(0, 0, 0, 0)
        fr.setSpacing(4)
        self.gt_file_edit = QLineEdit("")
        self.gt_file_edit.setPlaceholderText(
            "Path to .pkl, .npz or .json parameters"
        )
        self.gt_browse_btn = QPushButton("Browse...")
        self.gt_parse_btn = QPushButton("Parse into panel")
        self.gt_parse_btn.setEnabled(False)
        self.gt_parse_btn.setToolTip(
            "Read the parameter file and populate matching rows of the true panel"
        )
        fr.addWidget(self.gt_file_edit, 1)
        fr.addWidget(self.gt_browse_btn)
        fr.addWidget(self.gt_parse_btn)
        gt_layout.addWidget(self.gt_file_row_widget)

        gt_layout.addWidget(_rich_label(
            "**True parameters (synthetic ground truth):**", font_px=12
        ))
        factories_hook = getattr(self.plugin, "widget_factories", None)
        widget_factories = (
            factories_hook() if callable(factories_hook) else {}
        )
        self.true_panel = ParameterPanel(
            self.plugin.true_panel_schema,
            widget_factories=widget_factories,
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

        self.gt_hint = QLabel("")
        self.gt_hint.setStyleSheet(f"color: {MUTED}; font-size: 10pt;")
        self.gt_hint.setWordWrap(True)
        gt_layout.addWidget(self.gt_hint)
        body.addWidget(gt_box, 0)

        # ---------- Experimental parameters ----------
        self.experimental_box = QGroupBox("Experimental Parameters")
        experimental_layout = QVBoxLayout(self.experimental_box)
        experimental_layout.setSpacing(6)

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
        combine_layout.setSpacing(6)
        combine_layout.addWidget(_rich_label(
            "**Combination mode:**", font_px=12
        ))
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
        body.addWidget(self.experimental_box, 0)

        # ---------- Inference parameters ----------
        self.inference_box = QGroupBox("Inference Parameters")
        inference_layout = QVBoxLayout(self.inference_box)
        inference_layout.setSpacing(6)

        # Passes
        self.pass_box = QGroupBox("Passes")
        pass_box = self.pass_box
        pass_layout = QVBoxLayout(pass_box)
        pass_layout.setSpacing(6)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(6)
        preset_row.addWidget(_rich_label("**Load preset:**", font_px=12))
        self.pass_preset_combo = QComboBox()
        self.pass_preset_combo.setMinimumHeight(28)
        self.pass_preset_combo.addItem("Load preset...", None)
        options_hook = getattr(self.plugin, "pass_preset_options", None)
        preset_options = []
        if callable(options_hook):
            try:
                preset_options = [
                    (str(label), str(key) if key is not None else None)
                    for label, key in (options_hook() or ())
                ]
            except Exception:
                preset_options = []
        if not preset_options:
            presets_hook = getattr(self.plugin, "pass_presets", None)
            presets = presets_hook() if callable(presets_hook) else {}
            preset_options = [
                (str(key).replace("_", " ").title(), str(key))
                for key in (presets or {})
            ]
        for label, preset_key in preset_options:
            if not preset_key:
                continue
            self.pass_preset_combo.addItem(label, preset_key)
        self.pass_preset_combo.setToolTip(md_latex(
            "Load a named inference-pass preset into the editable table.",
            font_px=12,
        ))
        preset_row.addWidget(self.pass_preset_combo, 1)
        self.pass_load_preset_combo = self.pass_preset_combo
        pass_layout.addLayout(preset_row)

        self.passes_table = QTableWidget(0, 5)
        self.passes_table.setHorizontalHeaderLabels([
            "Pass name", "Params to infer", "Data subset",
            "Initial guess", "Fixed params",
        ])
        self.passes_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.passes_table.setMinimumHeight(170)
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
        inference_layout.addWidget(pass_box, 0)

        # Optimizer
        self.opt_box = QGroupBox("Optimizer")
        opt_box = self.opt_box
        opt_layout = QVBoxLayout(opt_box)
        self.opt_combo = QComboBox()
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
        self.opt_combo.addItems(optimizer_options)
        configured_optimizer = str(
            getattr(self.config, "optimizer", "") or ""
        )
        if configured_optimizer:
            if self.opt_combo.findText(configured_optimizer) < 0:
                self.opt_combo.addItem(configured_optimizer)
            self.opt_combo.setCurrentText(configured_optimizer)
        opt_layout.addWidget(self.opt_combo)

        self.compute_hess_cb = QCheckBox(
            "Compute numerical Hessian (uncertainties)"
        )
        self.compute_hess_cb.setChecked(
            bool(getattr(self.config, "compute_hessian", True))
        )
        self.compute_hess_cb.setToolTip(
            "When off, only the optimizer-provided inverse Hessian is used "
            "(quasi-Newton). When on, a numerical Hessian is computed at the "
            "final optimum."
        )
        opt_layout.addWidget(self.compute_hess_cb)
        inference_layout.addWidget(opt_box, 0)

        body.addWidget(self.inference_box, 0)
        body.addStretch(1)
        self.left_scroll.setWidget(self.left_content)
        left_layout.addWidget(self.left_scroll, 1)

        # ---------- Footer preset / reset actions ----------
        actions_row = QHBoxLayout()
        actions_row.setSpacing(4)
        self.reset_button = QPushButton("Reset")
        self.btn_save_preset = QPushButton("Save preset")
        self.btn_load_preset = QPushButton("Load preset")
        # Legacy names retained for callers/tests that used the old labels.
        self.btn_save_cfg = self.btn_save_preset
        self.btn_load_cfg = self.btn_load_preset
        for button in (
            self.reset_button, self.btn_save_preset, self.btn_load_preset
        ):
            button.setMinimumHeight(28)
            actions_row.addWidget(button, 1)
        self.reset_button.setToolTip(md_latex(
            "Reset parameter values, ground-truth mode, initial condition, "
            "passes, batch settings and optimizer settings to model "
            "defaults. Current result plots are kept.",
            font_px=13,
        ))
        self.btn_save_preset.setToolTip(md_latex(
            "Save the full inverse setup to a JSON preset",
            font_px=13,
        ))
        self.btn_load_preset.setToolTip(md_latex(
            "Load a saved inverse JSON preset",
            font_px=13,
        ))
        left_layout.addLayout(actions_row)

        # ---------- Right panel ----------
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(6, 6, 6, 6)
        right_layout.setSpacing(4)

        plot_container = QWidget()
        plot_container_layout = QVBoxLayout(plot_container)
        plot_container_layout.setContentsMargins(0, 0, 0, 0)
        plot_container_layout.setSpacing(4)

        self.plot_tabs = QTabWidget()
        plot_container_layout.addWidget(self.plot_tabs, 1)

        step_row = QHBoxLayout()
        step_row.setContentsMargins(0, 0, 0, 0)
        step_row.addWidget(_rich_label("**Step:**", font_px=13))
        self.step_slider = QSlider(Qt.Orientation.Horizontal)
        self.step_slider.setRange(0, 0)
        step_row.addWidget(self.step_slider, 1)
        self.step_label = QLabel("0")
        step_row.addWidget(self.step_label)
        plot_container_layout.addLayout(step_row)

        self.details_tabs = QTabWidget()
        self.results_table = QTableWidget()
        self.results_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.results_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.results_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.results_table.setToolTip(
            "Select a parameter row to inspect its pass trajectory in the "
            "linked plots."
        )

        self.log_edit = QTextEdit()
        self.log_edit.setReadOnly(True)
        self.details_tabs.addTab(self.results_table, "Results")
        self.details_tabs.addTab(self.log_edit, "Log")

        self.right_splitter = QSplitter(Qt.Orientation.Vertical)
        self.right_splitter.setHandleWidth(8)
        self.right_splitter.addWidget(plot_container)
        self.right_splitter.addWidget(self.details_tabs)
        self.right_splitter.setStretchFactor(0, 3)
        self.right_splitter.setStretchFactor(1, 2)
        self.right_splitter.setSizes([540, 300])
        right_layout.addWidget(self.right_splitter, 1)
        # Compatibility alias for code that previously reached the tab widget
        # through ``window.tabs``; it now contains the parameter plot tabs.
        self.tabs = self.plot_tabs

        self.plot_settings = PlotSettingsController(
            self,
            axis_color=AXIS_COLOR,
            dialog_title="Plot settings",
        )
        self._result_plot_by_key = {}
        self._result_view_keys = []
        self._main_target_key = None
        self._trajectory_target_key = None
        self.ax = None
        self.traj_ax = None
        self._active_plot_target = ""
        self.plot_settings_button = make_plot_settings_button(
            self.plot_tabs, color=TEXT
        )
        self.plot_settings_button.clicked.connect(
            self._open_plot_settings
        )
        self.plot_tabs.setCornerWidget(
            self.plot_settings_button, Qt.Corner.TopRightCorner
        )

        right.setMinimumWidth(480)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(8)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([460, 1040])
        self.setCentralWidget(splitter)
        self.setStatusBar(QStatusBar(self))
        self.status_label = QLabel()
        self.status_label.setTextFormat(Qt.TextFormat.RichText)
        self.statusBar().addWidget(self.status_label, 1)

    def _connect_controls(self):
        self.run_button.clicked.connect(self._on_run_clicked)
        self.gt_browse_btn.clicked.connect(self._browse_gt)
        self.gt_mode_combo.currentIndexChanged.connect(self._on_gt_mode_changed)
        self.gt_parse_btn.clicked.connect(self._parse_gt)
        self.btn_add_pass.clicked.connect(self._add_pass_row)
        self.btn_rem_pass.clicked.connect(self._remove_pass_row)
        self.step_slider.valueChanged.connect(self._on_step_changed)
        self.results_table.itemSelectionChanged.connect(
            self._on_result_selection_changed
        )
        self.reset_button.clicked.connect(self._reset_all)
        self.btn_save_preset.clicked.connect(self._save_preset)
        self.btn_load_preset.clicked.connect(self._load_preset)
        self.gt_file_edit.textChanged.connect(self._on_gt_file_changed)
        self.true_panel.valueChanged.connect(self._on_panel_values_changed)
        if getattr(self, "pass_preset_combo", None) is not None:
            self.pass_preset_combo.currentIndexChanged.connect(
                self._on_pass_preset_selected
            )
        if getattr(self, "combine_toggle", None) is not None:
            self.combine_toggle.changed.connect(
                self._on_combine_mode_changed
            )
        self.plot_tabs.currentChanged.connect(self._on_tab_changed)

    def _on_gt_file_changed(self, *_args):
        is_file = self.gt_mode_combo.currentIndex() == 1
        self.gt_parse_btn.setEnabled(
            is_file and bool(self.gt_file_edit.text().strip())
        )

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
                shown.append(f"{float(value) / scale:.15g}")
            except (TypeError, ValueError):
                shown.append(str(value))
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
        scale = self._grid_spec_scale(spec)
        if abs(scale - math.pi) < 1e-9:
            return f"{key} (\u00d7\u03c0)"
        if abs(scale - 1.0) > 1e-12:
            return f"{key} (\u00d7{scale:g})"
        return key

    def _build_batch_box(self, kind, title, specs):
        box = QGroupBox(title)
        box.setVisible(bool(specs))
        layout = QVBoxLayout(box)
        layout.setSpacing(6)
        layout.addWidget(_rich_label("**Batch mode:**", font_px=12))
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
            "**Per-parameter value lists** (comma separated):",
            font_px=11,
        ))
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(4)
        product_edits = {}
        for row, spec in enumerate(specs):
            label = QLabel(self._batch_field_label(spec))
            label.setToolTip(md_latex(
                str(getattr(spec, "label", spec.key)), font_px=12
            ))
            edit = QLineEdit(
                self._format_grid_values(
                    spec, [getattr(spec, "default", 0.0)]
                )
            )
            edit.setPlaceholderText("comma-separated values")
            edit.setToolTip(md_latex(
                f"**{spec.key}** \u2014 enter one or more values separated "
                "by commas, spaces or semicolons.",
                font_px=12,
            ))
            edit.textChanged.connect(
                lambda _text, k=kind: self._update_batch_summary(k)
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
            "**Rows** (one full parameter condition per row):",
            font_px=11,
        ))
        rows_table = QTableWidget(0, len(specs))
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
        rows_table.setMinimumHeight(120)
        rows_table.itemChanged.connect(
            lambda _item, k=kind: self._update_batch_summary(k)
        )
        rows_layout.addWidget(rows_table)
        row_buttons = QHBoxLayout()
        row_buttons.setSpacing(6)
        add_btn = QPushButton("Add row")
        remove_btn = QPushButton("Remove row")
        row_buttons.addWidget(add_btn)
        row_buttons.addStretch(1)
        row_buttons.addWidget(remove_btn)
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

    def _batch_summary_label(self, kind):
        return getattr(self, f"{kind}_batch_summary", None)

    def _format_batch_row_cell(self, spec, value):
        return self._format_grid_values(spec, [value])

    def _default_batch_row(self, kind, seed_values=None):
        specs = self._batch_specs(kind)
        seed = dict(seed_values or {})
        if not seed:
            for spec in specs:
                edit = self._batch_product_edits(kind).get(spec.key)
                if edit is None:
                    continue
                try:
                    values = self._parse_grid_text(spec, edit.text())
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
                item = QTableWidgetItem(
                    self._format_batch_row_cell(spec, value)
                )
                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight |
                    Qt.AlignmentFlag.AlignVCenter
                )
                table.setItem(r, c, item)
        finally:
            table.blockSignals(False)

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
                        text = self._format_batch_row_cell(
                            spec, row[spec.key]
                        )
                    else:
                        text = ""
                    item = QTableWidgetItem(text)
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight |
                        Qt.AlignmentFlag.AlignVCenter
                    )
                    table.setItem(r, c, item)
        finally:
            table.blockSignals(False)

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
        self._update_batch_summary(kind)

    def _parse_batch_product(self, kind):
        specs = self._batch_specs(kind)
        edits = self._batch_product_edits(kind)
        ranges = {}
        for spec in specs:
            edit = edits.get(spec.key)
            if edit is None:
                continue
            ranges[spec.key] = self._parse_grid_text(
                spec, edit.text(), label=f"{self._batch_label(kind)}.{spec.key}"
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
                row[spec.key] = self._parse_grid_cell(
                    spec, text, r + 1, label
                )
            rows.append(row)
        return rows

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

    def _validate_batch_payload(self, kind, mode, ranges=None, rows=None):
        label = self._batch_label(kind)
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

        # Simulation batch validation.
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
                        f"**{n_ext} condition(s)** \u2014 {n_ext} external "
                        f"paired 1-to-1 with {n_sim} simulation"
                    )
            else:
                count = n_ext * n_sim
                text = (
                    f"**{count} condition(s)** \u2014 {n_ext} external "
                    f"\u00d7 {n_sim} simulation (product)"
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
            edit.blockSignals(True)
            edit.setText(self._format_grid_values(spec, values))
            edit.blockSignals(False)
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

    def _on_passes_ui_changed(self, *_args):
        self._update_combine_summary()

    def _apply_ground_truth_preset(self, key):
        hook = getattr(self.plugin, "ground_truth_presets", None)
        presets = {}
        if callable(hook):
            try:
                presets = dict(hook() or {})
            except Exception:
                presets = {}
        preset = presets.get(key)
        if not isinstance(preset, dict):
            self._show_status(
                f"Unknown ground-truth preset `{key}`.", 5000
            )
            return
        from inference.inverse_gui.schema import (
            normalize_batch_mode,
            normalize_combine_mode,
        )

        for kind in ("ext", "sim"):
            mode = normalize_batch_mode(
                preset.get(f"{kind}_batch_mode"), default="product"
            )
            ranges = preset.get(f"{kind}_param_ranges") or {}
            rows = preset.get(f"{kind}_param_rows") or []
            self._apply_batch_state(kind, mode, ranges, rows)
        combine = normalize_combine_mode(
            preset.get("combine_mode"), default="one_to_one"
        )
        if getattr(self, "combine_toggle", None) is not None:
            self.combine_toggle.set_value(combine, emit=False)
        self._refresh_batch_summaries()
        label = str(preset.get("label", key))
        self._show_status(
            f"Loaded ground-truth preset: **{label}**", 5000
        )

    # ------------------------------------------------------------------ passes table
    def _clear_table(self):
        self.passes_table.setRowCount(0)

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
    def _format_guess_mapping(mapping, params=None):
        mapping = dict(mapping or {})
        ordered = []
        for key in (params or []):
            if str(key) in mapping and str(key) not in ordered:
                ordered.append(str(key))
        for key in mapping:
            if str(key) not in ordered:
                ordered.append(str(key))
        parts = []
        for key in ordered:
            try:
                value = float(mapping[key])
            except (TypeError, ValueError):
                continue
            if np.isfinite(value):
                parts.append(f"{key}={value:g}")
        return ", ".join(parts)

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
        r = self.passes_table.rowCount()
        self.passes_table.insertRow(r)
        param_names = [
            part.strip() for part in str(params or "").split(",")
            if part.strip()
        ]
        defaults = self._plugin_default_initial_guess(param_names)
        guess_map = dict(defaults)
        if isinstance(initial_guess, dict):
            guess_map.update(initial_guess)
        w_name = QLineEdit(name)
        w_params = QLineEdit(params)
        w_subset = QComboBox()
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
        w_guess = QLineEdit(self._format_guess_mapping(guess_map, param_names))
        w_guess.setPlaceholderText("param=value, ...")
        w_guess.setToolTip(md_latex(
            "Per-pass initial guess as comma-separated `param=value` pairs. "
            "Leave blank to use plugin defaults.",
            font_px=12,
        ))
        w_fixed = QLineEdit(fixed)
        self.passes_table.setCellWidget(r, 0, w_name)
        self.passes_table.setCellWidget(r, 1, w_params)
        self.passes_table.setCellWidget(r, 2, w_subset)
        self.passes_table.setCellWidget(r, 3, w_guess)
        self.passes_table.setCellWidget(r, 4, w_fixed)
        w_subset.currentTextChanged.connect(self._on_passes_ui_changed)

    def _subset_to_filter(self, text):
        text = str(text or "").strip()
        for key, label in self._pass_filter_options:
            if text == label:
                return key
        if text.startswith("w0 = min"):
            return "w0_min"
        if text.startswith("w0 = 0"):
            return "w0_eq_0"
        if text.startswith("w0 > 0"):
            return "w0_gt_0"
        for key, _label in self._pass_filter_options:
            if text == key:
                return key
        return "all"

    def _filter_to_subset(self, f):
        for key, label in self._pass_filter_options:
            if f == key:
                return label
        if f == "w0_min":
            return "w0 = min(w0s) (elastic)"
        if f == "w0_eq_0":
            return "w0 = 0 (elastic)"
        if f == "w0_gt_0":
            return "w0 > 0 (viscous)"
        return "all data"

    def _fixed_to_text(self, d):
        if not d:
            return "—"
        return ", ".join(f"{k}={v}" for k, v in d.items())

    def _text_to_fixed(self, text):
        text = text.strip()
        if not text or text == "—":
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

    def _add_pass_spec(self, spec):
        spec = dict(spec or {})
        params = spec.get("params", [])
        if isinstance(params, (list, tuple)):
            params_text = ", ".join(str(p) for p in params)
        else:
            params_text = str(params)
        self._add_row(
            str(spec.get("name", "Pass")),
            params_text,
            self._filter_to_subset(spec.get("data_filter", "all")),
            self._fixed_to_text(spec.get("fixed_params") or {}),
            initial_guess=spec.get("initial_guess"),
        )

    def _on_pass_preset_selected(self, index):
        combo = getattr(self, "pass_preset_combo", None)
        if combo is None or index <= 0:
            return
        key = combo.itemData(index)
        if key is None:
            return
        self._apply_pass_preset(str(key))
        combo.blockSignals(True)
        try:
            combo.setCurrentIndex(0)
        finally:
            combo.blockSignals(False)

    def _apply_pass_preset(self, key):
        if key is None:
            self._clear_passes()
            return
        presets_hook = getattr(self.plugin, "pass_presets", None)
        presets = presets_hook() if callable(presets_hook) else {}
        self._clear_table()
        for spec in presets.get(key, []) or []:
            self._add_pass_spec(spec)
        self._on_passes_ui_changed()

    def _set_passes_from_config(self, config):
        hook = getattr(self.plugin, "passes_from_config", None)
        if callable(hook):
            passes = list(hook(config) or [])
        else:
            passes = list(getattr(config, "passes", []) or [])
        self._clear_table()
        for spec in passes:
            self._add_pass_spec(spec)
        self._on_passes_ui_changed()

    def _clear_passes(self):
        self._clear_table()
        self._on_passes_ui_changed()

    def _add_pass_row(self):
        self._add_row("New pass", "", "all data", "—")
        self._on_passes_ui_changed()

    def _remove_pass_row(self):
        row = self.passes_table.currentRow()
        if row >= 0:
            self.passes_table.removeRow(row)
            self._on_passes_ui_changed()

    def _table_to_passes(self):
        passes = []
        for r in range(self.passes_table.rowCount()):
            name = (
                self.passes_table.cellWidget(r, 0).text().strip()
                or f"Pass {r+1}"
            )
            params = [
                x.strip()
                for x in self.passes_table.cellWidget(r, 1).text().split(",")
                if x.strip()
            ]
            subset = self.passes_table.cellWidget(r, 2).currentText()
            guess_widget = self.passes_table.cellWidget(r, 3)
            initial_guess = self._parse_guess_text(
                guess_widget.text() if guess_widget is not None else "",
                params=params,
                label=f"Pass '{name}'",
            )
            fixed = self._text_to_fixed(
                self.passes_table.cellWidget(r, 4).text()
            )
            passes.append({
                "name": name,
                "params": params,
                "data_filter": self._subset_to_filter(subset),
                "initial_guess": initial_guess,
                "fixed_params": fixed,
            })
        return passes

    # ------------------------------------------------------------------ ground truth
    def _on_gt_mode_changed(self, *_args):
        is_file = self.gt_mode_combo.currentIndex() == 1
        self.gt_file_row_widget.setVisible(is_file)
        self.gt_file_edit.setEnabled(is_file)
        self.gt_browse_btn.setEnabled(is_file)
        self._on_gt_file_changed()
        if is_file:
            self.gt_hint.setText(
                "Choose a parameter file (.pkl/.npz/.json) and press "
                "Parse into panel. Parsed values are written into the true "
                "panel, which remains the single ground-truth source."
            )
            self.gt_hint.setStyleSheet(f"color: {MUTED}; font-size: 10pt;")
        else:
            self.gt_hint.setText(
                "Panel values below define the synthetic ground truth "
                "(internal, external and simulation parameters)."
            )
            self.gt_hint.setStyleSheet(f"color: {MUTED}; font-size: 10pt;")

    def _browse_gt(self):
        fn, _ = QFileDialog.getOpenFileName(
            self, "Load parameters file", "",
            "Parameter files (*.pkl *.npz *.json);;All (*)"
        )
        if fn:
            self.gt_file_edit.setText(fn)
            self._on_gt_file_changed()

    def _parse_gt(self):
        try:
            params = _parse_gt_file(self.gt_file_edit.text())
        except Exception as exc:
            QMessageBox.critical(
                self, "Parse error",
                f"Could not parse parameters file:\n{exc}",
            )
            return
        panel_specs = getattr(self.true_panel, "specs", [])
        panel_vals = {
            spec.key: params[spec.key]
            for spec in panel_specs
            if spec.key in params
        }
        if not panel_vals:
            QMessageBox.warning(
                self, "Parse error",
                "The file did not contain any recognized parameter names.",
            )
            self._show_status("Parameters file had no recognized parameters.")
            return
        self.true_panel.set_values(panel_vals, emit=False)
        self._on_panel_values_changed()
        self.gt_hint.setText(
            f"Loaded {len(panel_vals)} parameter(s) into the true panel from "
            f"{Path(self.gt_file_edit.text()).name}."
        )
        self.gt_hint.setStyleSheet(f"color: {TEXT}; font-size: 10pt;")
        self._show_status(
            f"Loaded {len(panel_vals)} parameter(s) into the true panel."
        )

    # ------------------------------------------------------------------ config
    def _batch_spec_defaults(self, kind):
        return {
            spec.key: getattr(spec, "default", 0.0)
            for spec in self._batch_specs(kind)
        }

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
        hook = getattr(self.plugin, "build_workflow_payload", None)
        payload_kwargs = {
            "true_params": true_vals,
            "passes": passes,
            "initial_kind": initial_kind,
            "compute_hessian": bool(self.compute_hess_cb.isChecked()),
            "optimizer": self.opt_combo.currentText(),
            "checkpoint_str": (
                self._checkpoint_str.strip() or self._default_checkpoint
            ),
            "ground_truth_mode": (
                "synthetic" if self.gt_mode_combo.currentIndex() == 0
                else "file"
            ),
            "ground_truth_file": self.gt_file_edit.text().strip(),
            "ext_batch_mode": batch["ext_batch_mode"],
            "ext_param_ranges": batch["ext_param_ranges"],
            "ext_param_rows": batch["ext_param_rows"],
            "sim_batch_mode": batch["sim_batch_mode"],
            "sim_param_ranges": batch["sim_param_ranges"],
            "sim_param_rows": batch["sim_param_rows"],
            "combine_mode": batch["combine_mode"],
            "int_param_ranges": {},
        }
        if callable(hook):
            return hook(**payload_kwargs)
        base_ext = self._batch_spec_defaults("ext")
        sim_time = self._batch_spec_defaults("sim")
        t_sim_max = float(
            sim_time.get(
                "T_sim_max", getattr(self.config, "t_sim_max", 20.0)
            )
        )
        if batch["sim_batch_mode"] == "product":
            sim_ranges = batch["sim_param_ranges"]
            if sim_ranges.get("T_sim_max"):
                try:
                    t_sim_max = float(sim_ranges["T_sim_max"][0])
                except (TypeError, ValueError):
                    pass
        elif batch["sim_param_rows"]:
            try:
                t_sim_max = float(
                    batch["sim_param_rows"][0].get("T_sim_max", t_sim_max)
                )
            except (TypeError, ValueError):
                pass
        sim_time["T_sim_max"] = t_sim_max
        base_int = {
            key: value
            for key, value in true_vals.items()
            if key != "initial_kind"
        }
        return {
            **payload_kwargs,
            "base_int_params": base_int,
            "base_ext_params": base_ext,
            "sim_time_params": sim_time,
            "initial_guess": None,
            "optimizer_kwargs": None,
            "n_jobs_simulation": 1,
            "n_jobs_inference": 1,
            "n_jobs_per_pass": -1,
            "t_sim_max": t_sim_max,
        }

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
        mode = str(getattr(cfg, "ground_truth_mode", "synthetic")).lower()
        idx = 1 if mode in (
            "file", "load file", "load parameters file", "parameters file"
        ) else 0
        self.gt_mode_combo.setCurrentIndex(idx)
        self.gt_file_edit.setText(str(
            getattr(cfg, "ground_truth_file", "") or ""
        ))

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
        if (
            optimizer and
            self.opt_combo.findText(optimizer) < 0
        ):
            self.opt_combo.addItem(optimizer)
        if optimizer:
            self.opt_combo.setCurrentText(optimizer)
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
        self._on_gt_mode_changed()
        self._on_gt_file_changed()
        if hasattr(self, "_sync_parameter_tabs"):
            self._sync_parameter_tabs(self._pass_table_param_keys())

    def _pass_table_param_keys(self):
        keys = []
        if not hasattr(self, "passes_table"):
            return keys
        for r in range(self.passes_table.rowCount()):
            widget = self.passes_table.cellWidget(r, 1)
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

    def _show_status(self, text, _timeout=0):
        self.status_label.setText(md_latex(text, color=MUTED, font_px=13))

    def _on_started(self, seq):
        self._set_run_busy()
        self._show_status(f"Inference #{seq} running...")
        self.log_edit.clear()

    def _on_cancelled(self, seq):
        self._set_run_idle()
        self._show_status(f"Inference #{seq} cancelled — previous result kept.")
        self.log_edit.append(md_latex(
            f"**Cancelled** request #{seq}", color=MUTED, font_px=13
        ))

    def _on_failed(self, seq, message):
        self._set_run_idle()
        last = message.strip().splitlines()[-1] if message.strip() else "unknown error"
        self._show_status(f"Inference #{seq} failed: {last}")
        self.log_edit.append(f"ERROR: {message}")

    def _on_progress(self, text):
        text = str(text)
        if text.strip():
            self.log_edit.append(text)

    def _on_finished(self, seq, result):
        self._set_run_idle()
        self.result = result
        self._populate_results(result)
        log_text = result.get("log")
        if log_text and str(log_text).strip():
            self.log_edit.append(str(log_text).rstrip())
        self._show_status(
            f"Inference #{seq} finished. Passed: {result.get('passed', 0)}, "
            f"Failed: {result.get('failed', 0)}"
        )

    # ------------------------------------------------------------------ results
    @staticmethod
    def _format_value(value, *, sigma: bool = False):
        if value is None:
            return "—"
        try:
            v = float(value)
        except (TypeError, ValueError):
            return str(value)
        if np.isnan(v):
            return "nan"
        if np.isposinf(v):
            return "∞"
        if np.isneginf(v):
            return "-∞"
        if v == 0:
            return "0"
        if sigma or abs(v) >= 1e4 or abs(v) < 1e-3:
            return f"{v:.3e}" if sigma else f"{v:.4g}"
        return f"{v:.5g}"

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

    # ------------------------------------------------------------ plot tabs
    @staticmethod
    def _plot_keys_for_param(param):
        prefix = f"param::{param}"
        return (
            f"{prefix}::value",
            f"{prefix}::error",
            f"{prefix}::loss",
        )

    def _ensure_plot_legend(self, plot):
        if plot is None:
            return None
        legend = getattr(plot, "legend", None)
        if legend is None:
            legend = plot.addLegend(
                offset=(10, 10),
                brush=pg.mkBrush(SURFACE),
                pen=pg.mkPen(BORDER),
                labelTextColor=TEXT,
            )
        else:
            try:
                legend.clear()
            except Exception:
                pass
        try:
            legend.setVisible(True)
        except Exception:
            pass
        return legend

    @staticmethod
    def _clear_plot(plot):
        if plot is None:
            return
        plot.clear()
        legend = getattr(plot, "legend", None)
        if legend is not None:
            try:
                legend.clear()
            except Exception:
                pass
        try:
            plot.getAxis("bottom").setTicks([])
        except Exception:
            pass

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
        if keys == list(getattr(self, "_param_order", [])) and all(
            key in getattr(self, "_param_views", {}) for key in keys
        ):
            return
        current_param = None
        if getattr(self, "_param_order", None):
            idx = self.plot_tabs.currentIndex()
            if 0 <= idx < len(self._param_order):
                current_param = self._param_order[idx]

        # Remove old plot-settings targets for parameters that disappear.
        for old_param, (_v, e_key, l_key) in (
            getattr(self, "_param_plot_keys", {}) or {}
        ).items():
            for key in self._plot_keys_for_param(old_param):
                try:
                    self.plot_settings.unregister_target(key)
                except Exception:
                    pass
                self._result_plot_by_key.pop(key, None)
                if key in self._result_view_keys:
                    self._result_view_keys.remove(key)

        self.plot_tabs.blockSignals(True)
        try:
            while self.plot_tabs.count():
                widget = self.plot_tabs.widget(0)
                self.plot_tabs.removeTab(0)
                if widget is not None:
                    widget.deleteLater()
        finally:
            self.plot_tabs.blockSignals(False)

        self._param_views = {}
        self._param_order = list(keys)
        self._param_plot_keys = {}
        self._plot_tab_keys = []

        for param in keys:
            tab = QWidget()
            layout = QVBoxLayout(tab)
            layout.setContentsMargins(2, 2, 2, 2)
            layout.setSpacing(2)
            glw = pg.GraphicsLayoutWidget()
            glw.setBackground(PLOT_BG)
            value_plot = glw.addPlot(row=0, col=0)
            error_plot = glw.addPlot(row=1, col=0)
            loss_plot = glw.addPlot(row=2, col=0)
            for plot, title, xlabel, ylabel in (
                (value_plot, f"{param} trajectory", "optimizer step", param),
                (error_plot, f"{param} relative error", "inference pass", "relative error"),
                (loss_plot, "Loss trajectory", "global step", "loss"),
            ):
                plot.setTitle(title)
                plot.setLabel("bottom", xlabel)
                plot.setLabel("left", ylabel)
            layout.addWidget(glw)
            self.plot_tabs.addTab(tab, param)

            v_key, e_key, l_key = self._plot_keys_for_param(param)
            self._param_plot_keys[param] = (v_key, e_key, l_key)
            self._param_views[param] = {
                "tab": tab,
                "plot_widget": glw,
                "value": value_plot,
                "error": error_plot,
                "loss": loss_plot,
            }
            self._plot_tab_keys.append(e_key)
            for key, label, plot in (
                (v_key, f"{param} value trajectory", value_plot),
                (e_key, f"{param} relative error", error_plot),
                (l_key, f"{param} loss trajectory", loss_plot),
            ):
                self._result_plot_by_key[key] = plot
                self._result_view_keys.append(key)
                self.plot_settings.register_target(key, label, plot)
                self.plot_settings.prepare(key)
                self._wire_auto_button(plot, key)

        target_index = 0
        if current_param in self._param_order:
            target_index = self._param_order.index(current_param)
        if self._param_order:
            self.plot_tabs.setCurrentIndex(target_index)
            self._on_tab_changed(target_index)
        else:
            self.ax = None
            self.traj_ax = None
            self._active_plot_target = ""

    def _on_tab_changed(self, index):
        if not (0 <= index < len(self._param_order)):
            return
        param = self._param_order[index]
        view = self._param_views.get(param)
        if view is None:
            return
        self.ax = view["error"]
        self.traj_ax = view["loss"]
        keys = self._param_plot_keys.get(param)
        if not keys:
            return
        key = keys[1]
        self._active_plot_target = key
        if hasattr(self, "plot_settings"):
            self.plot_settings.prepare(key)
            dialog = self.plot_settings.dialog
            if dialog is not None and dialog.isVisible():
                dialog.refresh()

    def _open_plot_settings(self, *_args):
        keys = list(getattr(self, "_result_view_keys", []) or [])
        if not keys:
            return None
        dialog = self.plot_settings.open_dialog(
            self,
            keys,
            initial_key=self._active_plot_target,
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

    def _trajectory_for_param(self, entry, param):
        traj = entry.get("trajectory")
        if not isinstance(traj, dict):
            return np.array([], dtype=float), np.array([], dtype=float), np.array([], dtype=float)
        param_keys = list(entry.get("param_keys") or [])
        if param in param_keys:
            idx = param_keys.index(param)
        else:
            idx = 0
        for x_key, f_key in (
            ("X_global", "F_global"),
            ("X_local", "F_local"),
        ):
            vectors = self._flatten_vector_items(traj.get(x_key))
            if not vectors:
                continue
            vals = []
            for vector in vectors:
                if idx < vector.size:
                    vals.append(float(vector[idx]))
            if not vals:
                continue
            losses = self._flatten_scalar_items(traj.get(f_key))
            if len(losses) != len(vals):
                losses = losses[: len(vals)] if len(losses) > len(vals) else []
            steps = np.arange(len(vals), dtype=float)
            return (
                steps,
                np.asarray(vals, dtype=float),
                np.asarray(losses, dtype=float),
            )
        return np.array([], dtype=float), np.array([], dtype=float), np.array([], dtype=float)

    def _loss_series_for_entry(self, entry):
        traj = entry.get("trajectory")
        if not isinstance(traj, dict):
            return np.array([], dtype=float)
        for f_key in ("F_global", "F_local"):
            values = self._flatten_scalar_items(traj.get(f_key))
            if values:
                return np.asarray(values, dtype=float)
        return np.array([], dtype=float)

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

    # ---------------------------------------------------------- draw results
    def _populate_parameter_views(self, rows, param_keys):
        entries = list(rows or [])
        self._sync_parameter_tabs(param_keys)
        for param in param_keys:
            view = self._param_views.get(param)
            if view is None:
                continue
            value_plot = view["value"]
            error_plot = view["error"]
            loss_plot = view["loss"]
            for plot in (value_plot, error_plot, loss_plot):
                self._clear_plot(plot)

            matching = [
                entry for entry in entries
                if self._entry_has_param(entry, param, param_keys)
            ]
            value_key, error_key, loss_key = self._param_plot_keys[param]
            value_state = self.plot_settings.state(value_key)
            error_state = self.plot_settings.state(error_key)

            self._clear_plot(value_plot)
            self._clear_plot(error_plot)
            loss_plot.setTitle("Loss trajectory")
            loss_plot.setLabel("bottom", "global step")
            loss_plot.setLabel("left", "loss")

            if not matching:
                value_plot.setTitle(f"{param} trajectory")
                value_plot.setLabel("bottom", "optimizer step")
                value_plot.setLabel("left", param)
                error_plot.setTitle(f"{param} relative error")
                error_plot.setLabel("bottom", "inference pass")
                error_plot.setLabel("left", "relative error")
                continue

            self._ensure_plot_legend(value_plot)
            self._ensure_plot_legend(error_plot)
            value_lw = trace_line_width(value_state, "standard")
            error_lw = trace_line_width(error_state, "standard")
            marker_size = trace_marker_size(value_state)
            colors = list(PALETTE)

            x_max = 1.0
            x_min = -0.5
            true_value = None
            for entry in matching:
                pass_index = int(entry.get("pass_index") or 1)
                pass_name = str(
                    entry.get("pass_name") or entry.get("pass") or ""
                )
                color = colors[(pass_index - 1) % len(colors)]
                pass_tag = f"Pass {pass_index}"
                if pass_name:
                    pass_tag += f" ({pass_name})"
                steps, vals, _losses = self._trajectory_for_param(entry, param)
                guess_map = entry.get("initial_guess")
                initial = (
                    guess_map.get(param)
                    if isinstance(guess_map, dict)
                    else entry.get(f"{param}_initial_guess")
                )
                if initial is not None:
                    try:
                        initial = float(initial)
                    except (TypeError, ValueError):
                        initial = None
                inferred = entry.get(f"{param}_inferred")
                try:
                    inferred = float(inferred) if inferred is not None else None
                except (TypeError, ValueError):
                    inferred = None
                if vals.size:
                    curve = value_plot.plot(
                        steps,
                        vals,
                        pen=pg.mkPen(color, width=value_lw),
                        symbol="o" if vals.size <= 300 else None,
                        symbolSize=marker_size,
                        symbolBrush=color,
                        symbolPen=color,
                        name=f"{pass_tag}: evolution",
                    )
                    curve._trace_role = "standard"
                    curve.setDynamicRangeLimit(None)
                    x_max = max(x_max, float(steps[-1]))
                if initial is not None:
                    x_init = -0.5 if vals.size else 0.0
                    marker = value_plot.plot(
                        [x_init],
                        [initial],
                        pen=None,
                        symbol="t1",
                        symbolSize=max(6.0, marker_size),
                        symbolBrush=color,
                        symbolPen=color,
                        name=f"{pass_tag}: initial guess",
                    )
                    marker.setDynamicRangeLimit(None)
                final_value = inferred if inferred is not None else (
                    float(vals[-1]) if vals.size else None
                )
                if final_value is not None:
                    x_final = float(steps[-1]) if vals.size else max(1.0, x_max)
                    marker = value_plot.plot(
                        [x_final],
                        [final_value],
                        pen=None,
                        symbol="star",
                        symbolSize=max(7.0, marker_size),
                        symbolBrush=color,
                        symbolPen=color,
                        name=f"{pass_tag}: final inferred",
                    )
                    marker.setDynamicRangeLimit(None)
                    x_max = max(x_max, x_final)

                true_candidate = entry.get(f"{param}_true")
                try:
                    if true_candidate is not None:
                        candidate_float = float(true_candidate)
                        if np.isfinite(candidate_float):
                            true_value = candidate_float
                except (TypeError, ValueError):
                    pass

            if true_value is not None:
                curve = value_plot.plot(
                    [x_min, x_max],
                    [true_value, true_value],
                    pen=pg.mkPen(MUTED, width=value_lw, style=Qt.PenStyle.DashLine),
                    name="True reference",
                )
                curve._trace_role = "reference"
                curve.setDynamicRangeLimit(None)
            value_plot.setTitle(f"{param}: value vs optimizer step")
            value_plot.setLabel("bottom", "optimizer step / pseudo-time")
            value_plot.setLabel("left", param)
            apply_plot_trace_style(value_plot, value_state)
            prune_all_nan_scatters(value_plot)

            # Relative error across inference passes.
            self._ensure_plot_legend(error_plot)
            xs = np.arange(len(matching), dtype=float)
            ys = []
            for entry in matching:
                raw = entry.get(f"{param}_rel_error")
                try:
                    val = float(raw)
                    ys.append(val if np.isfinite(val) else np.nan)
                except (TypeError, ValueError):
                    ys.append(np.nan)
            for idx, entry in enumerate(matching):
                pass_index = int(entry.get("pass_index") or idx + 1)
                pass_name = str(
                    entry.get("pass_name") or entry.get("pass") or ""
                )
                color = colors[(pass_index - 1) % len(colors)]
                pass_tag = f"Pass {pass_index}"
                if pass_name:
                    pass_tag += f" ({pass_name})"
                curve = error_plot.plot(
                    [xs[idx]],
                    [ys[idx]],
                    pen=pg.mkPen(color, width=error_lw),
                    symbol="o",
                    symbolSize=marker_size,
                    symbolBrush=color,
                    symbolPen=color,
                    name=pass_tag,
                )
                curve._trace_role = "standard"
                curve.setDynamicRangeLimit(None)
            ticks = [[
                (i, self._result_row_label(entry))
                for i, entry in enumerate(matching)
            ]]
            error_plot.getAxis("bottom").setTicks(ticks)
            error_plot.setLabel(
                "bottom", "inference pass / condition"
            )
            error_plot.setLabel("left", "relative error")
            error_plot.setTitle(f"{param}: relative error")
            if matching:
                error_plot.setXRange(
                    -0.5, len(matching) - 0.5, padding=0.0
                )
            apply_plot_trace_style(error_plot, error_state)
            prune_all_nan_scatters(error_plot)

    def _render_selected_result(self, row):
        entry = row.get("_entry") if isinstance(row, dict) else None
        if not isinstance(entry, dict):
            entry = dict(row or {})
        pass_index = int(
            row.get("pass_index") or entry.get("pass_index") or 1
        )
        pass_name = str(
            row.get("pass_name") or entry.get("pass_name")
            or entry.get("pass") or ""
        )
        pass_tag = f"Pass {pass_index}"
        if pass_name:
            pass_tag += f" ({pass_name})"
        losses = self._loss_series_for_entry(entry)
        for param, view in self._param_views.items():
            loss_plot = view["loss"]
            self._clear_plot(loss_plot)
            _v, _e, loss_key = self._param_plot_keys[param]
            state = self.plot_settings.state(loss_key)
            if losses.size:
                self._ensure_plot_legend(loss_plot)
                steps = np.arange(losses.size, dtype=float)
                curve = loss_plot.plot(
                    steps,
                    losses,
                    pen=pg.mkPen(
                        ORANGE,
                        width=trace_line_width(state, "standard"),
                    ),
                    symbol="o" if losses.size <= 300 else None,
                    symbolSize=trace_marker_size(state),
                    symbolBrush=ORANGE,
                    symbolPen=ORANGE,
                    name=f"{pass_tag}: loss",
                )
                curve._trace_role = "standard"
                curve.setDynamicRangeLimit(None)
                loss_plot.setTitle(f"Loss trajectory — {pass_tag}")
            else:
                loss_plot.setTitle(f"No loss trajectory — {pass_tag}")
            loss_plot.setLabel("bottom", "global step")
            loss_plot.setLabel("left", "loss")
            apply_plot_trace_style(loss_plot, state)
            prune_all_nan_scatters(loss_plot)
        max_step = max(0, losses.size - 1)
        self.step_slider.blockSignals(True)
        self.step_slider.setRange(0, max_step)
        self.step_slider.setValue(0)
        self.step_slider.blockSignals(False)
        self.step_label.setText("0")

    def _populate_results(self, result):
        rs = list(result.get("results_summary", []) or [])
        self._live_buffers = {}
        self._result_entries = rs
        keys_hook = getattr(self.plugin, "result_param_keys", None)
        if callable(keys_hook):
            param_keys = list(keys_hook(rs) or [])
        else:
            param_keys = self._result_param_keys(rs)
        flat = self._flat_rows_from_entries(rs, param_keys)
        self._result_rows = flat
        self._active_result_index = 0 if flat else -1

        self._sync_parameter_tabs(param_keys)

        cols = [
            "Parameter", "True", "Inferred", "Err%", "σ",
            "Pass", "Converged",
        ]
        self.results_table.blockSignals(True)
        self.results_table.clearContents()
        self.results_table.setColumnCount(len(cols))
        self.results_table.setHorizontalHeaderLabels(cols)
        self.results_table.setRowCount(len(flat))
        for i, r in enumerate(flat):
            rel = r.get("rel_error")
            if rel is None:
                err_text = "—"
            else:
                try:
                    rel_val = float(rel)
                    err_text = (
                        f"{rel_val * 100.0:.2f}%"
                        if np.isfinite(rel_val) else "nan"
                    )
                except (TypeError, ValueError):
                    err_text = "—"
            pass_index = r.get("pass_index")
            pass_name = str(r.get("pass_name") or "")
            if pass_index is not None and pass_name:
                pass_text = f"Pass {pass_index} · {pass_name}"
            elif pass_index is not None:
                pass_text = f"Pass {pass_index}"
            elif pass_name:
                pass_text = pass_name
            else:
                pass_text = "—"
            converged = r.get("converged")
            values = [
                str(r.get("param", "—")),
                self._format_value(r.get("true")),
                self._format_value(r.get("inferred")),
                err_text,
                self._format_value(r.get("sigma"), sigma=True),
                pass_text,
                "—" if converged is None else str(bool(converged)),
            ]
            for col, value in enumerate(values):
                self.results_table.setItem(
                    i, col, QTableWidgetItem(value)
                )
        if flat:
            self.results_table.selectRow(0)
        self.results_table.blockSignals(False)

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
            self._set_active_result(0)
        else:
            self._reset_trajectory_empty()

    def _on_result_selection_changed(self):
        selection = self.results_table.selectionModel()
        rows = selection.selectedRows() if selection is not None else []
        if rows:
            row = rows[0].row()
        else:
            row = self.results_table.currentRow()
        if row >= 0:
            self._set_active_result(row)

    def _reset_trajectory_empty(self):
        for param, view in self._param_views.items():
            self._clear_plot(view["loss"])
            view["loss"].setTitle("Loss trajectory")
            view["loss"].setLabel("bottom", "global step")
            view["loss"].setLabel("left", "loss")
            _v, _e, loss_key = self._param_plot_keys[param]
            self.plot_settings.prepare(loss_key)
        self.step_slider.blockSignals(True)
        self.step_slider.setRange(0, 0)
        self.step_slider.setValue(0)
        self.step_slider.blockSignals(False)
        self.step_label.setText("0")

    def _set_active_result(self, index: int):
        rows = getattr(self, "_result_rows", [])
        if not rows:
            return
        index = min(max(int(index), 0), len(rows) - 1)
        self._active_result_index = index
        row = rows[index]
        param = row.get("_param")
        if param in self._param_views:
            tab_index = self._param_order.index(param)
            if self.plot_tabs.currentIndex() != tab_index:
                self.plot_tabs.setCurrentIndex(tab_index)
        render_hook = getattr(
            self.plugin, "render_selected_result", None
        )
        if callable(render_hook):
            render_hook(self, row)
        else:
            self._render_selected_result(row)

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
            })
        elif event_type == "evaluation":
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
                    "pass_name": f"Pass {pass_index}",
                    "param_keys": params,
                    "initial_guess": {},
                    "true": {},
                    "points": [],
                }
                self._live_buffers[key] = buf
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
            self._render_live_views()

    def _render_live_views(self):
        if not self._param_order:
            return
        colors = list(PALETTE)
        for param in self._param_order:
            view = self._param_views.get(param)
            if view is None:
                continue
            value_plot = view["value"]
            error_plot = view["error"]
            loss_plot = view["loss"]
            for plot in (value_plot, error_plot, loss_plot):
                self._clear_plot(plot)
            value_key, error_key, loss_key = self._param_plot_keys[param]
            value_state = self.plot_settings.state(value_key)
            error_state = self.plot_settings.state(error_key)
            loss_state = self.plot_settings.state(loss_key)
            self._ensure_plot_legend(value_plot)
            self._ensure_plot_legend(loss_plot)
            value_lw = trace_line_width(value_state, "standard")
            loss_lw = trace_line_width(loss_state, "standard")
            marker_size = trace_marker_size(value_state)
            matching = [
                buf for buf in self._live_buffers.values()
                if param in (buf.get("param_keys") or [])
            ]
            matching.sort(key=lambda b: (
                int(b.get("int_idx", 0)), int(b.get("pass_index", 0))
            ))
            x_max = 1.0
            true_value = None
            for buf in matching:
                pass_index = int(buf.get("pass_index") or 1)
                pass_name = str(buf.get("pass_name") or "")
                color = colors[(pass_index - 1) % len(colors)]
                pass_tag = f"Pass {pass_index}"
                if pass_name:
                    pass_tag += f" ({pass_name})"
                params = list(buf.get("param_keys") or [])
                if param not in params:
                    continue
                p_idx = params.index(param)
                initial = (buf.get("initial_guess") or {}).get(param)
                if initial is None:
                    initial = (buf.get("true") or {}).get(
                        f"{param}_initial_guess"
                    )
                try:
                    initial = float(initial) if initial is not None else None
                except (TypeError, ValueError):
                    initial = None
                points = list(buf.get("points") or [])
                xs = []
                ys = []
                loss_x = []
                loss_y = []
                for point in points:
                    x_vec = point.get("x") or []
                    if p_idx < len(x_vec):
                        xs.append(float(point.get("step", len(xs))))
                        ys.append(float(x_vec[p_idx]))
                    if point.get("loss") is not None:
                        loss_x.append(float(point.get("step", len(loss_x))))
                        loss_y.append(float(point["loss"]))
                if ys:
                    curve = value_plot.plot(
                        xs,
                        ys,
                        pen=pg.mkPen(color, width=value_lw),
                        symbol="o" if len(xs) <= 300 else None,
                        symbolSize=marker_size,
                        symbolBrush=color,
                        symbolPen=color,
                        name=f"{pass_tag}: evolution",
                    )
                    curve._trace_role = "standard"
                    curve.setDynamicRangeLimit(None)
                    x_max = max(x_max, max(xs))
                    final_marker = value_plot.plot(
                        [xs[-1]],
                        [ys[-1]],
                        pen=None,
                        symbol="star",
                        symbolSize=max(7.0, marker_size),
                        symbolBrush=color,
                        symbolPen=color,
                        name=f"{pass_tag}: current",
                    )
                    final_marker.setDynamicRangeLimit(None)
                if initial is not None:
                    x_init = -0.5 if ys else 0.0
                    marker = value_plot.plot(
                        [x_init],
                        [initial],
                        pen=None,
                        symbol="t1",
                        symbolSize=max(6.0, marker_size),
                        symbolBrush=color,
                        symbolPen=color,
                        name=f"{pass_tag}: initial guess",
                    )
                    marker.setDynamicRangeLimit(None)
                true_candidate = (buf.get("true") or {}).get(param)
                try:
                    if true_candidate is not None:
                        cand = float(true_candidate)
                        if np.isfinite(cand):
                            true_value = cand
                except (TypeError, ValueError):
                    pass
                if loss_y:
                    lcurve = loss_plot.plot(
                        loss_x,
                        loss_y,
                        pen=pg.mkPen(color, width=loss_lw),
                        symbol="o" if len(loss_x) <= 300 else None,
                        symbolSize=marker_size,
                        symbolBrush=color,
                        symbolPen=color,
                        name=f"{pass_tag}: loss",
                    )
                    lcurve._trace_role = "standard"
                    lcurve.setDynamicRangeLimit(None)
            if true_value is not None:
                curve = value_plot.plot(
                    [-0.5, x_max],
                    [true_value, true_value],
                    pen=pg.mkPen(
                        MUTED, width=value_lw, style=Qt.PenStyle.DashLine
                    ),
                    name="True reference",
                )
                curve._trace_role = "reference"
                curve.setDynamicRangeLimit(None)
            value_plot.setTitle(f"{param}: value vs optimizer step")
            value_plot.setLabel("bottom", "optimizer step / pseudo-time")
            value_plot.setLabel("left", param)
            apply_plot_trace_style(value_plot, value_state)
            prune_all_nan_scatters(value_plot)

            error_plot.setTitle(f"{param}: relative error")
            error_plot.setLabel("bottom", "inference pass / condition")
            error_plot.setLabel("left", "relative error")
            apply_plot_trace_style(error_plot, error_state)

            loss_plot.setTitle("Loss trajectory (live)")
            loss_plot.setLabel("bottom", "global step")
            loss_plot.setLabel("left", "loss")
            apply_plot_trace_style(loss_plot, loss_state)
            prune_all_nan_scatters(loss_plot)

    # ------------------------------------------------------------------ step slider
    def _on_step_changed(self, value):
        self.step_label.setText(str(value))

    def closeEvent(self, event):
        self.controller.shutdown()
        super().closeEvent(event)
