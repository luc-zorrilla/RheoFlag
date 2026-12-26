"""Generic inverse-problem GUI shell driven by an inverse model plugin."""

import json
import pickle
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
    QVBoxLayout,
    QWidget,
)

from model_plugins import get_inverse_plugin

from .markdown_math import md_latex
from .parameter_panel import ParameterPanel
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
        self.result = None
        self._result_rows = []
        self._active_result_index = -1
        self._render_legend = None
        self._active_plot_target = ""

        self.controller = BackendJobController(
            str(self.plugin.backend_entry), self
        )
        self.controller.started.connect(self._on_started)
        self.controller.finished.connect(self._on_finished)
        self.controller.failed.connect(self._on_failed)
        self.controller.cancelled.connect(self._on_cancelled)
        self.controller.progress.connect(self._on_progress)

        self._build_ui()
        self._connect_controls()
        # Initialise the passes table and ground-truth state from config.
        self._set_passes_from_config(self.config)
        self._on_gt_mode_changed()
        self._on_gt_file_changed()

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
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(6, 6, 6, 6)
        left_layout.setSpacing(6)

        # ---------- Ground truth ----------
        gt_box = QGroupBox("Ground truth")
        gt_layout = QVBoxLayout(gt_box)
        self.gt_mode_combo = QComboBox()
        self.gt_mode_combo.addItems(["Synthetic (panel)", "Load parameters file"])
        self.gt_mode_combo.setToolTip(
            "Synthetic uses the true-parameter panel below directly. "
            "A parameter file populates that panel when parsed."
        )
        gt_layout.addWidget(_rich_label("**Source:**", font_px=13))
        gt_layout.addWidget(self.gt_mode_combo)

        # file row
        self.gt_file_edit = QLineEdit("")
        self.gt_file_edit.setPlaceholderText("Path to .pkl, .npz or .json parameters")
        self.gt_browse_btn = QPushButton("Browse...")
        self.gt_parse_btn = QPushButton("Parse into panel")
        self.gt_parse_btn.setEnabled(False)
        self.gt_parse_btn.setToolTip(
            "Read the parameter file and populate matching rows of the true panel"
        )
        fr = QHBoxLayout()
        fr.addWidget(self.gt_file_edit, 1)
        fr.addWidget(self.gt_browse_btn)
        fr.addWidget(self.gt_parse_btn)
        gt_layout.addLayout(fr)

        gt_layout.addWidget(_rich_label("**True parameters (panel-authoritative):**", font_px=12))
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
        scroll_tp = QScrollArea()
        scroll_tp.setWidgetResizable(True)
        scroll_tp.setWidget(self.true_panel)
        scroll_tp.setMinimumWidth(460)
        scroll_tp.setToolTip(
            "These values define the synthetic ground truth used by simulation "
            "and inference, including internal, external and simulation settings."
        )
        gt_layout.addWidget(scroll_tp, 1)

        self.gt_hint = QLabel("")
        self.gt_hint.setStyleSheet(f"color: {MUTED}; font-size: 10pt;")
        self.gt_hint.setWordWrap(True)
        gt_layout.addWidget(self.gt_hint)
        left_layout.addWidget(gt_box, 2)

        # ---------- Numerical settings (compact) ----------
        num_box = QGroupBox("Numerical settings")
        num_layout = QVBoxLayout(num_box)
        self.init_kind_combo = QComboBox()
        conditions_hook = getattr(self.plugin, "initial_conditions", None)
        conditions = (
            [str(c) for c in conditions_hook()]
            if callable(conditions_hook) else []
        )
        if not conditions:
            conditions = ["Default"]
        self.init_kind_combo.addItems(conditions)
        initial_hook = getattr(
            self.plugin, "initial_kind_from_config", None
        )
        initial_kind = (
            str(initial_hook(self.config))
            if callable(initial_hook)
            else str(getattr(self.config, "initial_kind", "") or "")
        )
        if initial_kind and self.init_kind_combo.findText(initial_kind) < 0:
            self.init_kind_combo.addItem(initial_kind)
        if initial_kind:
            self.init_kind_combo.setCurrentText(initial_kind)
        self.init_kind_combo.setToolTip(
            "Initial state used for the forward ground-truth simulation"
        )
        num_layout.addWidget(_rich_label("**Initial condition:**", font_px=12))
        num_layout.addWidget(self.init_kind_combo)
        self.dynamic_cb = QCheckBox("Force dynamic ODE for all conditions")
        self.dynamic_cb.setChecked(bool(getattr(self.config, "dynamic", False)))
        self.dynamic_cb.setToolTip(
            "When checked, every external condition is integrated with the "
            "dynamic BDF solver over the panel's T_min/T_max/N_T. When "
            "unchecked, w0 = 0 conditions use the static solver and w0 > 0 "
            "conditions use the dynamic solver automatically."
        )
        num_layout.addWidget(self.dynamic_cb)
        sim_hint = QLabel(
            "Simulation time settings (T_min, T_max, N_T, dT, T_sim_max) "
            "are taken from the matching rows in the true-parameter panel."
        )
        sim_hint.setWordWrap(True)
        sim_hint.setStyleSheet(f"color: {MUTED}; font-size: 9pt;")
        num_layout.addWidget(sim_hint)
        left_layout.addWidget(num_box, 0)

        # ---------- Passes ----------
        pass_box = QGroupBox("Inference passes")
        pass_layout = QVBoxLayout(pass_box)

        preset_row = QHBoxLayout()
        self.pass_preset_buttons = {}
        button_hook = getattr(self.plugin, "pass_preset_buttons", None)
        if callable(button_hook):
            button_specs = list(button_hook())
        else:
            presets_hook = getattr(self.plugin, "pass_presets", None)
            presets = presets_hook() if callable(presets_hook) else {}
            button_specs = [
                (str(key).replace("_", " ").title(), key)
                for key in presets
            ]
            button_specs.append(("Clear / custom", None))
        self._pass_preset_buttons = []
        for label, preset_key in button_specs:
            button = QPushButton(str(label))
            button.setMinimumHeight(30)
            button.clicked.connect(
                lambda _checked=False, k=preset_key: self._apply_pass_preset(k)
            )
            preset_row.addWidget(button)
            self._pass_preset_buttons.append((button, preset_key))
            self.pass_preset_buttons[preset_key] = button
        pass_layout.addLayout(preset_row)

        self.passes_table = QTableWidget(0, 4)
        self.passes_table.setHorizontalHeaderLabels(
            ["Pass name", "Params to infer", "Data subset", "Fixed params"]
        )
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

        left_layout.addWidget(pass_box, 1)

        # ---------- Optimizer ----------
        opt_box = QGroupBox("Optimizer")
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
        opt_layout.addWidget(_rich_label("**Optimizer:**", font_px=13))
        opt_layout.addWidget(self.opt_combo)

        self.compute_hess_cb = QCheckBox("Compute numerical Hessian (uncertainties)")
        self.compute_hess_cb.setChecked(
            bool(getattr(self.config, "compute_hessian", True))
        )
        self.compute_hess_cb.setToolTip(
            "When off, only the optimizer-provided inverse Hessian is shown "
            "(quasi-Newton). When on, a numerical Hessian is computed at the "
            "final optimum."
        )
        opt_layout.addWidget(self.compute_hess_cb)

        self.ckpt_edit = QLineEdit(self._default_checkpoint)
        opt_layout.addWidget(_rich_label("**Checkpoint dir:**", font_px=12))
        opt_layout.addWidget(self.ckpt_edit)
        left_layout.addWidget(opt_box, 0)

        # ---------- Config save / load ----------
        cfg_row = QHBoxLayout()
        self.btn_save_cfg = QPushButton("Save config JSON…")
        self.btn_load_cfg = QPushButton("Load config JSON…")
        for b in (self.btn_save_cfg, self.btn_load_cfg):
            b.setMinimumHeight(30)
        cfg_row.addWidget(self.btn_save_cfg)
        cfg_row.addWidget(self.btn_load_cfg)
        left_layout.addLayout(cfg_row)

        # ---------- Run ----------
        run_row = QHBoxLayout()
        run_row.setSpacing(6)
        self.run_button = QPushButton("Run inference")
        self.run_button.setMinimumHeight(46)
        self.run_button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.run_button.setStyleSheet(PRIMARY_ACTION_STYLE)
        run_row.addWidget(self.run_button, 1)

        self.cancel_button = QPushButton()
        self.cancel_button.setFixedSize(46, 46)
        self.cancel_button.setEnabled(False)
        self.cancel_button.setStyleSheet(STOP_ACTION_STYLE)
        self.cancel_button.setToolTip("Cancel inference")
        self.cancel_button.setAccessibleName("Cancel inference")
        run_row.addWidget(self.cancel_button)
        left_layout.addLayout(run_row)

        # ---------- Right panel ----------
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(6, 6, 6, 6)
        right_layout.setSpacing(4)

        self.tabs = QTabWidget()
        # Results table tab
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
            "Select a row to inspect its optimizer trajectory, Hessian and "
            "uncertainties on the Trajectory/Hessian tab."
        )
        self.tabs.addTab(self.results_table, "Results")
        # Plot tab
        def _spec_for_plot(plot_name):
            for spec in self._result_specs:
                if str(spec.get("plot", "main")).lower() == plot_name:
                    return spec
            return {}

        main_spec = _spec_for_plot("main")
        traj_spec = _spec_for_plot("trajectory")
        main_title = str(
            main_spec.get("empty_title") or
            main_spec.get("title") or "Inference results"
        )
        traj_title = str(
            traj_spec.get("empty_title") or
            traj_spec.get("title") or "Loss vs global step"
        )
        self.plot_widget = pg.GraphicsLayoutWidget()
        self.plot_widget.setMinimumHeight(360)
        self.plot_widget.setBackground(PLOT_BG)
        self.ax = self.plot_widget.addPlot(title=main_title)
        self.tabs.addTab(self.plot_widget, "Plot")
        # Trajectory / Hessian tab
        traj_widget = QWidget()
        traj_layout = QVBoxLayout(traj_widget)
        self.traj_plot = pg.GraphicsLayoutWidget()
        self.traj_plot.setMinimumHeight(240)
        self.traj_plot.setBackground(PLOT_BG)
        self.traj_ax = self.traj_plot.addPlot(title=traj_title)
        traj_layout.addWidget(self.traj_plot)
        step_row = QHBoxLayout()
        step_row.addWidget(_rich_label("**Step:**", font_px=13))
        self.step_slider = QSlider(Qt.Orientation.Horizontal)
        self.step_slider.setRange(0, 0)
        step_row.addWidget(self.step_slider, 1)
        self.step_label = QLabel("0")
        step_row.addWidget(self.step_label)
        traj_layout.addLayout(step_row)
        self.hess_text = QTextEdit()
        self.hess_text.setReadOnly(True)
        self.hess_text.setMaximumHeight(230)
        traj_layout.addWidget(self.hess_text)
        hess_hint = QLabel(
            "The selected result row's stored numerical Hessian/covariance "
            "(or optimizer inverse Hessian when no numerical Hessian is available) "
            "is shown above; step selection applies to that same condition."
        )
        hess_hint.setWordWrap(True)
        hess_hint.setStyleSheet(f"color: {MUTED}; font-size: 9pt;")
        traj_layout.addWidget(hess_hint)
        self.tabs.addTab(traj_widget, "Trajectory/Hessian")
        # Log tab
        self.log_edit = QTextEdit()
        self.log_edit.setReadOnly(True)
        self.tabs.addTab(self.log_edit, "Log")

        self.plot_settings = PlotSettingsController(
            self,
            axis_color=AXIS_COLOR,
            dialog_title="Plot settings",
        )
        self._result_plot_by_key = {}
        self._result_view_keys = []
        self._main_target_key = None
        self._trajectory_target_key = None
        for spec in self._result_specs:
            key = str(spec.get("key", ""))
            if not key:
                continue
            plot_name = str(spec.get("plot", "main")).lower()
            is_traj = plot_name in ("trajectory", "secondary")
            plot = self.traj_ax if is_traj else self.ax
            self._result_plot_by_key[key] = plot
            self._result_view_keys.append(key)
            if is_traj and self._trajectory_target_key is None:
                self._trajectory_target_key = key
            if not is_traj and self._main_target_key is None:
                self._main_target_key = key
            self.plot_settings.register_target(
                key, str(spec.get("label", key)), plot
            )
        if self._main_target_key is None and self._result_view_keys:
            self._main_target_key = self._result_view_keys[0]
        if (
            self._trajectory_target_key is None
            and len(self._result_view_keys) > 1
        ):
            self._trajectory_target_key = self._result_view_keys[1]
        self._active_plot_target = (
            self._main_target_key or ""
        )
        for key in self._result_view_keys:
            self.plot_settings.prepare(key)
        for key in self._result_view_keys:
            plot = self._result_plot_by_key.get(key)
            if plot is None:
                continue
            try:
                plot.autoBtn.clicked.disconnect(plot.autoBtnClicked)
                plot.autoBtn.clicked.connect(
                    lambda *args, k=key: self._autofit_from_button(k)
                )
            except Exception:
                pass
        self.plot_settings_button = make_plot_settings_button(
            self.tabs, color=TEXT
        )
        self.plot_settings_button.clicked.connect(
            self._open_plot_settings
        )
        self.tabs.setCornerWidget(
            self.plot_settings_button, Qt.Corner.TopRightCorner
        )

        right_layout.addWidget(self.tabs, 1)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(8)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([500, 1100])
        self.setCentralWidget(splitter)
        self.setStatusBar(QStatusBar(self))
        self.status_label = QLabel()
        self.status_label.setTextFormat(Qt.TextFormat.RichText)
        self.statusBar().addWidget(self.status_label, 1)

    def _connect_controls(self):
        self.run_button.clicked.connect(self._request_run)
        self.cancel_button.clicked.connect(self._cancel)
        self.gt_browse_btn.clicked.connect(self._browse_gt)
        self.gt_mode_combo.currentIndexChanged.connect(self._on_gt_mode_changed)
        self.gt_parse_btn.clicked.connect(self._parse_gt)
        self.btn_add_pass.clicked.connect(self._add_pass_row)
        self.btn_rem_pass.clicked.connect(self._remove_pass_row)
        self.step_slider.valueChanged.connect(self._on_step_changed)
        self.results_table.itemSelectionChanged.connect(
            self._on_result_selection_changed
        )
        self.btn_save_cfg.clicked.connect(self._save_config)
        self.btn_load_cfg.clicked.connect(self._load_config)
        self.gt_file_edit.textChanged.connect(self._on_gt_file_changed)
        self.tabs.currentChanged.connect(self._on_tab_changed)

    # ------------------------------------------------------- plot settings
    def _on_tab_changed(self, index):
        if index == 1:
            key = self._main_target_key
        elif index == 2:
            key = self._trajectory_target_key
        else:
            return
        if not key:
            return
        self._active_plot_target = key
        if hasattr(self, "plot_settings"):
            self.plot_settings.prepare(key)
            dialog = self.plot_settings.dialog
            if dialog is not None and dialog.isVisible():
                dialog.refresh()

    def _open_plot_settings(self, *_args):
        dialog = self.plot_settings.open_dialog(
            self,
            list(self._result_view_keys),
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

    def _on_gt_file_changed(self, *_args):
        is_file = self.gt_mode_combo.currentIndex() == 1
        self.gt_parse_btn.setEnabled(
            is_file and bool(self.gt_file_edit.text().strip())
        )

    # ------------------------------------------------------------------ passes table
    def _clear_table(self):
        self.passes_table.setRowCount(0)

    def _add_row(self, name, params, data_subset, fixed):
        r = self.passes_table.rowCount()
        self.passes_table.insertRow(r)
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
        w_fixed = QLineEdit(fixed)
        self.passes_table.setCellWidget(r, 0, w_name)
        self.passes_table.setCellWidget(r, 1, w_params)
        self.passes_table.setCellWidget(r, 2, w_subset)
        self.passes_table.setCellWidget(r, 3, w_fixed)

    def _subset_to_filter(self, text):
        text = str(text or "").strip()
        for key, label in self._pass_filter_options:
            if text == label:
                return key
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
        )

    def _apply_pass_preset(self, key):
        if key is None:
            self._clear_passes()
            return
        presets_hook = getattr(self.plugin, "pass_presets", None)
        presets = presets_hook() if callable(presets_hook) else {}
        self._clear_table()
        for spec in presets.get(key, []) or []:
            self._add_pass_spec(spec)

    def _set_passes_from_config(self, config):
        hook = getattr(self.plugin, "passes_from_config", None)
        if callable(hook):
            passes = list(hook(config) or [])
        else:
            passes = list(getattr(config, "passes", []) or [])
        self._clear_table()
        for spec in passes:
            self._add_pass_spec(spec)

    def _clear_passes(self):
        self._clear_table()

    def _add_pass_row(self):
        self._add_row("New pass", "", "all data", "—")

    def _remove_pass_row(self):
        row = self.passes_table.currentRow()
        if row >= 0:
            self.passes_table.removeRow(row)

    def _table_to_passes(self):
        passes = []
        for r in range(self.passes_table.rowCount()):
            name = self.passes_table.cellWidget(r, 0).text().strip() or f"Pass {r+1}"
            params = [x.strip() for x in self.passes_table.cellWidget(r, 1).text().split(",") if x.strip()]
            subset = self.passes_table.cellWidget(r, 2).currentText()
            fixed = self._text_to_fixed(self.passes_table.cellWidget(r, 3).text())
            passes.append({
                "name": name,
                "params": params,
                "data_filter": self._subset_to_filter(subset),
                "fixed_params": fixed,
            })
        return passes

    # ------------------------------------------------------------------ ground truth
    def _on_gt_mode_changed(self, *_args):
        is_file = self.gt_mode_combo.currentIndex() == 1
        self.gt_file_edit.setEnabled(is_file)
        self.gt_browse_btn.setEnabled(is_file)
        self.gt_parse_btn.setEnabled(
            is_file and bool(self.gt_file_edit.text().strip())
        )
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
        self.gt_hint.setText(
            f"Loaded {len(panel_vals)} parameter(s) into the true panel from "
            f"{Path(self.gt_file_edit.text()).name}."
        )
        self.gt_hint.setStyleSheet(f"color: {TEXT}; font-size: 10pt;")
        self._show_status(
            f"Loaded {len(panel_vals)} parameter(s) into the true panel."
        )

    # ------------------------------------------------------------------ config
    def _build_config(self) -> dict:
        true_vals = dict(self.true_panel.values())
        passes = self._table_to_passes()
        hook = getattr(self.plugin, "build_workflow_payload", None)
        payload_kwargs = {
            "true_params": true_vals,
            "passes": passes,
            "initial_kind": self.init_kind_combo.currentText(),
            "dynamic": bool(self.dynamic_cb.isChecked()),
            "compute_hessian": bool(self.compute_hess_cb.isChecked()),
            "optimizer": self.opt_combo.currentText(),
            "checkpoint_str": (
                self.ckpt_edit.text().strip() or
                self._default_checkpoint
            ),
            "ground_truth_mode": (
                "synthetic" if self.gt_mode_combo.currentIndex() == 0
                else "file"
            ),
            "ground_truth_file": self.gt_file_edit.text().strip(),
        }
        if callable(hook):
            return hook(**payload_kwargs)
        t_sim_max = float(
            true_vals.get(
                "T_sim_max", getattr(self.config, "t_sim_max", 20.0)
            )
        )
        return {
            "ground_truth_mode": payload_kwargs["ground_truth_mode"],
            "ground_truth_file": payload_kwargs["ground_truth_file"],
            "true_params": true_vals,
            "initial_kind": payload_kwargs["initial_kind"],
            "dynamic": payload_kwargs["dynamic"],
            "passes": passes,
            "compute_hessian": payload_kwargs["compute_hessian"],
            "base_int_params": dict(true_vals),
            "base_ext_params": dict(true_vals),
            "sim_time_params": dict(true_vals),
            "int_param_ranges": {},
            "ext_param_ranges": {},
            "initial_guess": None,
            "optimizer": payload_kwargs["optimizer"],
            "optimizer_kwargs": None,
            "n_jobs_simulation": 1,
            "n_jobs_inference": 1,
            "n_jobs_per_pass": -1,
            "checkpoint_str": payload_kwargs["checkpoint_str"],
            "t_sim_max": t_sim_max,
        }

    def _save_config(self):
        fn, _ = QFileDialog.getSaveFileName(
            self, "Save config", "inference_config.json", "JSON (*.json)"
        )
        if fn:
            try:
                config_cls = type(self.config)
                self.config = config_cls.from_dict(self._build_config())
                self.config.save(fn)
                self._show_status(f"Config saved to {fn}")
            except Exception as exc:
                QMessageBox.critical(self, "Save error", str(exc))

    def _load_config(self):
        fn, _ = QFileDialog.getOpenFileName(self, "Load config", "", "JSON (*.json)")
        if not fn:
            return
        try:
            config_cls = type(self.config)
            cfg = config_cls.load(fn)
            self.config = cfg
            self._apply_config_to_ui(cfg)
            self._show_status(f"Config loaded from {fn}")
        except Exception as exc:
            QMessageBox.critical(self, "Load error", str(exc))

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
            for attr in (
                "base_int_params", "base_ext_params",
                "sim_time_params", "true_params",
            ):
                value = getattr(cfg, attr, None)
                if isinstance(value, dict):
                    panel_vals.update(value)
            panel_vals.setdefault(
                "T_sim_max", getattr(cfg, "t_sim_max", 20.0)
            )
        self.true_panel.set_values(panel_vals, emit=False)

        initial_hook = getattr(
            self.plugin, "initial_kind_from_config", None
        )
        if callable(initial_hook):
            initial_kind = str(initial_hook(cfg))
        else:
            initial_kind = str(
                getattr(cfg, "initial_kind", "") or ""
            )
            if not initial_kind and self.init_kind_combo.count():
                initial_kind = self.init_kind_combo.itemText(0)
        if (
            initial_kind and
            self.init_kind_combo.findText(initial_kind) < 0
        ):
            self.init_kind_combo.addItem(initial_kind)
        if initial_kind:
            self.init_kind_combo.setCurrentText(initial_kind)
        self.dynamic_cb.setChecked(
            bool(getattr(cfg, "dynamic", False))
        )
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
        self.ckpt_edit.setText(
            str(getattr(cfg, "checkpoint_str", "") or "") or
            self._default_checkpoint
        )
        self._set_passes_from_config(cfg)
        self._on_gt_mode_changed()
        self._on_gt_file_changed()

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
        return None

    # ------------------------------------------------------------------ run
    def _request_run(self):
        if self.controller.is_busy:
            self._show_status("Inference is already running.")
            return
        config = self._build_config()
        passes = config.get("passes") or []
        problem = self._validate_passes(passes)
        if problem:
            self._show_status(f"Cannot run: {problem}")
            QMessageBox.warning(self, "Invalid inference passes", problem)
            return
        self.controller.request(config)

    def _cancel(self):
        if not self.controller.is_busy:
            return
        self.cancel_button.setEnabled(False)
        self._show_status("Cancelling inference...")
        self.controller.cancel()

    def _show_status(self, text):
        self.status_label.setText(md_latex(text, color=MUTED, font_px=13))

    def _on_started(self, seq):
        self.run_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self._show_status(f"Inference #{seq} running...")
        self.log_edit.clear()

    def _on_cancelled(self, seq):
        self.run_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self._show_status(f"Inference #{seq} cancelled.")
        self.log_edit.append(md_latex(f"**Cancelled** request #{seq}", color=MUTED, font_px=13))

    def _on_failed(self, seq, message):
        self.run_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        last = message.strip().splitlines()[-1] if message.strip() else "unknown error"
        self._show_status(f"Inference #{seq} failed: {last}")
        self.log_edit.append(f"ERROR: {message}")

    def _on_progress(self, text):
        text = str(text)
        if text.strip():
            self.log_edit.append(text)

    def _on_finished(self, seq, result):
        self.run_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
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

    def _populate_result_views_fallback(self, rows, param_keys):
        ax = self.ax
        ax.clear()
        if ax.legend is not None:
            ax.legend.clear()
        main_spec = {}
        for spec in self._result_specs:
            if str(spec.get("plot", "main")).lower() not in (
                "trajectory", "secondary"
            ):
                main_spec = spec
                break
        if rows and param_keys:
            if ax.legend is None:
                ax.addLegend(
                    offset=(10, 10),
                    brush=pg.mkBrush(SURFACE),
                    pen=pg.mkPen(BORDER),
                    labelTextColor=TEXT,
                )
            ax.legend.setVisible(True)
            xs = np.arange(len(rows), dtype=float)
            colors = list(PALETTE)
            state = self.plot_settings.state(self._main_target_key)
            line_width = trace_line_width(state, "standard")
            marker_size = trace_marker_size(state)
            for idx, pk in enumerate(param_keys):
                color = colors[idx % len(colors)]
                ys = []
                for r in rows:
                    raw = r.get(pk + "_rel_error")
                    try:
                        val = float(raw)
                        ys.append(val if np.isfinite(val) else np.nan)
                    except (TypeError, ValueError):
                        ys.append(np.nan)
                curve = ax.plot(
                    xs,
                    np.asarray(ys, dtype=float),
                    pen=pg.mkPen(color, width=line_width),
                    symbol="o" if len(rows) <= 300 else None,
                    symbolSize=marker_size,
                    symbolBrush=color,
                    symbolPen=color,
                    name=pk,
                )
                curve._trace_role = "standard"
                curve.setDynamicRangeLimit(None)
            apply_plot_trace_style(ax, state)
            prune_all_nan_scatters(ax)
            ticks = [[
                (i, f"({r.get('int_idx')}, {r.get('ext_idx')})")
                for i, r in enumerate(rows)
            ]]
            ax.getAxis("bottom").setTicks(ticks)
            ax.setLabel("bottom", "condition (int_idx, ext_idx)")
            ax.setLabel("left", "relative error")
            ax.setTitle(str(main_spec.get("title", "Inference results")))
            ax.setXRange(-0.5, len(rows) - 0.5, padding=0.0)
        else:
            if ax.legend is not None:
                ax.legend.setVisible(False)
            ax.getAxis("bottom").setTicks([])
            ax.setLabel(
                "bottom", str(main_spec.get("x_label", "condition"))
            )
            ax.setLabel(
                "left", str(main_spec.get("plot_label", "value"))
            )
            ax.setTitle(str(
                main_spec.get("empty_title") or
                main_spec.get("title") or "Inference results"
            ))

    def _populate_results(self, result):
        rs = list(result.get("results_summary", []) or [])
        self._result_rows = rs
        self._active_result_index = 0 if rs else -1
        keys_hook = getattr(self.plugin, "result_param_keys", None)
        if callable(keys_hook):
            param_keys = list(keys_hook(rs) or [])
        else:
            param_keys = self._result_param_keys(rs)

        cols = ["int_idx", "ext_idx", "status", "converged"]
        cols += [f"{p} true" for p in param_keys]
        cols += [f"{p} inferred" for p in param_keys]
        cols += [f"{p} err%" for p in param_keys]
        cols += [f"{p} σ" for p in param_keys]

        self.results_table.blockSignals(True)
        self.results_table.clearContents()
        self.results_table.setColumnCount(len(cols))
        self.results_table.setHorizontalHeaderLabels(cols)
        self.results_table.setRowCount(len(rs))
        for i, r in enumerate(rs):
            values = [
                str(r.get("int_idx", "—")),
                str(r.get("ext_idx", "—")),
                str(r.get("status", "—")),
                str(r.get("converged", "—")),
            ]
            for p in param_keys:
                values.append(self._format_value(r.get(p + "_true")))
            for p in param_keys:
                values.append(self._format_value(r.get(p + "_inferred")))
            for p in param_keys:
                e = r.get(p + "_rel_error")
                if e is None:
                    values.append("—")
                else:
                    try:
                        e = float(e)
                        values.append(
                            f"{e * 100.0:.2f}%" if np.isfinite(e) else "nan"
                        )
                    except (TypeError, ValueError):
                        values.append("—")
            for p in param_keys:
                values.append(
                    self._format_value(r.get(p + "_sigma"), sigma=True)
                )
            for col, value in enumerate(values):
                self.results_table.setItem(i, col, QTableWidgetItem(value))
        if rs:
            self.results_table.selectRow(0)
        self.results_table.blockSignals(False)

        populate_hook = getattr(
            self.plugin, "populate_result_views", None
        )
        if callable(populate_hook):
            populate_hook(self, result, rs, param_keys)
        else:
            self._populate_result_views_fallback(rs, param_keys)

        for key in self._result_view_keys:
            self.plot_settings.prepare(key)
        if rs:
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
        self.traj_ax.clear()
        traj_spec = {}
        for spec in self._result_specs:
            if str(spec.get("plot", "main")).lower() in (
                "trajectory", "secondary"
            ):
                traj_spec = spec
                break
        self.traj_ax.setTitle(str(
            traj_spec.get("empty_title") or
            traj_spec.get("title") or "Loss vs global step"
        ))
        self.step_slider.blockSignals(True)
        self.step_slider.setRange(0, 0)
        self.step_slider.setValue(0)
        self.step_slider.blockSignals(False)
        self.step_label.setText("0")
        self.hess_text.setPlainText("No results available.")
        if self._trajectory_target_key:
            self.plot_settings.prepare(self._trajectory_target_key)

    def _set_active_result(self, index: int):
        rows = getattr(self, "_result_rows", [])
        if not rows:
            return
        index = min(max(int(index), 0), len(rows) - 1)
        self._active_result_index = index
        row = rows[index]

        render_hook = getattr(
            self.plugin, "render_selected_result", None
        )
        if callable(render_hook):
            render_hook(self, row)
        else:
            self.traj_ax.clear()
            condition = f"({row.get('int_idx')}, {row.get('ext_idx')})"
            self.traj_ax.setLabel("bottom", "global step")
            self.traj_ax.setLabel("left", "loss")
            self.traj_ax.setTitle(f"No trajectory — condition {condition}")
            self.step_slider.blockSignals(True)
            self.step_slider.setRange(0, 0)
            self.step_slider.setValue(0)
            self.step_slider.blockSignals(False)
            self.step_label.setText("0")
        if self._trajectory_target_key:
            self.plot_settings.prepare(self._trajectory_target_key)
        self._show_step(0)

    # ------------------------------------------------------------------ hessian tab
    def _on_step_changed(self, value):
        self.step_label.setText(str(value))
        self._show_step(value)

    def _show_step(self, step):
        if self.result is None:
            return
        rows = getattr(self, "_result_rows", [])
        if not rows:
            self.hess_text.setPlainText("No results available.")
            return
        idx = self._active_result_index
        if idx < 0 or idx >= len(rows):
            idx = 0
        r = rows[idx]
        detail_hook = getattr(
            self.plugin, "format_result_details", None
        )
        if callable(detail_hook):
            text = detail_hook(self, r, step)
            if text is not None:
                self.hess_text.setPlainText(str(text))
                return
        condition = f"int_idx={r.get('int_idx')}, ext_idx={r.get('ext_idx')}"
        lines = [f"Condition: {condition}"]
        traj = r.get("trajectory")
        has_traj = False
        if isinstance(traj, dict):
            raw_f = traj.get("F_global")
            if raw_f is not None:
                try:
                    F = np.asarray(raw_f, dtype=float).ravel()
                except (TypeError, ValueError):
                    F = np.array([])
                if F.size > 0:
                    has_traj = True
                    step_i = min(max(int(step), 0), F.size - 1)
                    lines.append(f"Step {step_i}: loss = {F[step_i]:.6e}")
                    X = traj.get("X_global", [])
                    try:
                        if step_i < len(X):
                            vals = [
                                float(v)
                                for v in np.asarray(X[step_i]).ravel()
                            ]
                            lines.append(f"x = {vals}")
                    except Exception:
                        pass
        if not has_traj:
            lines.append("No trajectory available for this condition.")

        def _as_array(value):
            if value is None:
                return None
            try:
                return np.asarray(value, dtype=float)
            except (TypeError, ValueError):
                return None

        hessian = _as_array(r.get("hessian"))
        covariance = _as_array(r.get("covariance"))
        hess_inv = _as_array(r.get("hess_inv"))

        lines.append("")
        lines.append("--- Hessian / uncertainty ---")
        if hessian is not None:
            lines.append("Source: stored numerical Hessian (final optimum)")
            lines.append(f"hessian =\n{hessian}")
            if covariance is not None:
                lines.append(f"covariance =\n{covariance}")
                if covariance.ndim == 2:
                    try:
                        se = np.sqrt(np.abs(np.diag(covariance)))
                        lines.append(f"std_errors = {se}")
                    except Exception:
                        pass
            else:
                lines.append("covariance not available.")
        elif covariance is not None:
            lines.append("Source: stored covariance (inverse numerical Hessian)")
            lines.append(f"covariance =\n{covariance}")
            if covariance.ndim == 2:
                try:
                    se = np.sqrt(np.abs(np.diag(covariance)))
                    lines.append(f"std_errors = {se}")
                except Exception:
                    pass
        elif hess_inv is not None:
            lines.append(
                "Source: optimizer inverse Hessian (quasi-Newton estimate; "
                "no numerical Hessian was stored)"
            )
            lines.append(f"hess_inv =\n{hess_inv}")
            lines.append(
                "Standard errors unavailable without a stored numerical covariance."
            )
        else:
            lines.append(
                "No Hessian/covariance stored for this condition. Enable "
                "'Compute numerical Hessian (uncertainties)' and re-run."
            )

        self.hess_text.setPlainText("\n".join(lines))

    def closeEvent(self, event):
        self.controller.shutdown()
        super().closeEvent(event)
