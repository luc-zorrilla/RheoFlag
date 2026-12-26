"""Main window for the inverse-problem GUI."""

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

from .markdown_math import md_latex
from .schema import InferenceConfig, PARAM_SPECS
from .theme import (
    AXIS_COLOR, SURFACE, BORDER, TEXT, MUTED, PLOT_BG, ORANGE,
    PALETTE, PRIMARY_ACTION_STYLE, STOP_ACTION_STYLE, DARK_QSS,
)
from gui_common.plot_settings import (
    PlotSettingsController,
    apply_plot_trace_style,
    autofit_plot,
    make_plot_settings_button,
    prune_all_nan_scatters,
    trace_line_width,
    trace_marker_size,
)
from .workers import InferenceController

# Reuse forward parameter panel via import
from forward.forward_gui.widgets.parameter_panel import ParameterPanel as FwdParameterPanel


def _rich_label(text, font_px=13, color=TEXT):
    label = QLabel()
    label.setTextFormat(Qt.TextFormat.RichText)
    label.setText(md_latex(text, color=color, font_px=font_px))
    return label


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


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Inverse Viscoelastic Filament (Parameter Inference)")
        self.resize(1500, 940)
        self.setMinimumSize(1100, 720)
        self.setStyleSheet(DARK_QSS)

        self.config = InferenceConfig()
        self.result = None
        self._result_rows = []
        self._active_result_index = -1
        self._render_legend = None
        self._active_plot_target = "inference_results"
        self.controller = InferenceController(self)
        self.controller.started.connect(self._on_started)
        self.controller.finished.connect(self._on_finished)
        self.controller.failed.connect(self._on_failed)
        self.controller.cancelled.connect(self._on_cancelled)
        self.controller.progress.connect(self._on_progress)

        self._build_ui()
        self._connect_controls()
        # Initialise the passes table with the two-pass default
        self._set_two_pass()
        self._on_gt_mode_changed()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        pg.setConfigOptions(antialias=True, background=PLOT_BG, foreground=TEXT)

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
        self.true_panel = FwdParameterPanel()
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
        self.init_kind_combo.addItems(["Straight", "Proximal bend"])
        self.init_kind_combo.setToolTip(
            "Initial filament shape used for the forward ground-truth simulation"
        )
        num_layout.addWidget(_rich_label("**Initial condition:**", font_px=12))
        num_layout.addWidget(self.init_kind_combo)
        self.dynamic_cb = QCheckBox("Force dynamic ODE for all conditions")
        self.dynamic_cb.setChecked(self.config.dynamic)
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
        self.btn_two_pass = QPushButton("Two-pass (elastic + viscous)")
        self.btn_single_pass = QPushButton("Single pass")
        self.btn_clear_pass = QPushButton("Clear / custom")
        for b in (self.btn_two_pass, self.btn_single_pass, self.btn_clear_pass):
            b.setMinimumHeight(30)
        preset_row.addWidget(self.btn_two_pass)
        preset_row.addWidget(self.btn_single_pass)
        preset_row.addWidget(self.btn_clear_pass)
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
        self.opt_combo.addItems([
            "basinhopping_optimizer", "dual_annealing_optimizer",
            "dual_annealing_optimizer_three_pass", "identity_optimizer",
        ])
        opt_layout.addWidget(_rich_label("**Optimizer:**", font_px=13))
        opt_layout.addWidget(self.opt_combo)

        self.compute_hess_cb = QCheckBox("Compute numerical Hessian (uncertainties)")
        self.compute_hess_cb.setChecked(self.config.compute_hessian)
        self.compute_hess_cb.setToolTip(
            "When off, only the optimizer-provided inverse Hessian is shown "
            "(quasi-Newton). When on, a numerical Hessian is computed at the "
            "final optimum."
        )
        opt_layout.addWidget(self.compute_hess_cb)

        self.ckpt_edit = QLineEdit(self.config.checkpoint_str)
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
        self.plot_widget = pg.GraphicsLayoutWidget()
        self.plot_widget.setMinimumHeight(360)
        self.plot_widget.setBackground(PLOT_BG)
        self.ax = self.plot_widget.addPlot(title="Inference results")
        self.tabs.addTab(self.plot_widget, "Plot")
        # Trajectory / Hessian tab
        traj_widget = QWidget()
        traj_layout = QVBoxLayout(traj_widget)
        self.traj_plot = pg.GraphicsLayoutWidget()
        self.traj_plot.setMinimumHeight(240)
        self.traj_plot.setBackground(PLOT_BG)
        self.traj_ax = self.traj_plot.addPlot(title="Loss vs global step")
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
        self.plot_settings.register_target(
            "inference_results", "Relative error", self.ax
        )
        self.plot_settings.register_target(
            "trajectory", "Loss trajectory", self.traj_ax
        )
        self.plot_settings.prepare("inference_results")
        self.plot_settings.prepare("trajectory")
        for plot, key in (
            (self.ax, "inference_results"),
            (self.traj_ax, "trajectory"),
        ):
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
        self.btn_two_pass.clicked.connect(self._set_two_pass)
        self.btn_single_pass.clicked.connect(self._set_single_pass)
        self.btn_clear_pass.clicked.connect(self._clear_passes)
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
            key = "inference_results"
        elif index == 2:
            key = "trajectory"
        else:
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
            ["inference_results", "trajectory"],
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
        w_subset.addItems(["w0 = 0 (elastic)", "w0 > 0 (viscous)", "all data"])
        w_subset.setCurrentText(data_subset)
        w_fixed = QLineEdit(fixed)
        self.passes_table.setCellWidget(r, 0, w_name)
        self.passes_table.setCellWidget(r, 1, w_params)
        self.passes_table.setCellWidget(r, 2, w_subset)
        self.passes_table.setCellWidget(r, 3, w_fixed)

    def _subset_to_filter(self, text):
        if text.startswith("w0 = 0"):
            return "w0_eq_0"
        if text.startswith("w0 > 0"):
            return "w0_gt_0"
        return "all"

    def _filter_to_subset(self, f):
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

    def _set_two_pass(self):
        self._clear_table()
        self._add_row(
            "Elastic", "Sp4", "w0 = 0 (elastic)",
            self._fixed_to_text({"tau_b": 0.0, "tau_s": 0.0}),
        )
        self._add_row(
            "Viscous", "tau_b", "w0 > 0 (viscous)", "—",
        )

    def _set_single_pass(self):
        self._clear_table()
        self._add_row("Single", "Sp4, tau_b", "all data", "—")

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
        panel_vals = {
            spec.key: params[spec.key]
            for spec in PARAM_SPECS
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
        panel_w0 = float(true_vals.get("w0", 0.0))
        filters = [p.get("data_filter", "all") for p in passes]

        # The true panel defines the single internal condition. External
        # conditions include the w0 values required by the configured passes.
        w0_conditions = []

        def add_w0(value):
            value = float(value)
            if all(abs(value - existing) > 1e-12 for existing in w0_conditions):
                w0_conditions.append(value)

        if "w0_eq_0" in filters:
            add_w0(0.0)
        if "w0_gt_0" in filters:
            add_w0(panel_w0 if panel_w0 > 0.0 else 1.0)
        if "all" in filters or not w0_conditions:
            add_w0(panel_w0)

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
            "w0": panel_w0,
            "psi": float(true_vals.get("psi", np.pi / 2.0)),
        }
        t_sim_max = float(true_vals.get("T_sim_max", self.config.t_sim_max))
        sim_time_params = {
            "T_min": float(true_vals.get("T_min", 0.0)),
            "T_max": float(true_vals.get("T_max", 10.0)),
            "N_T": int(round(float(true_vals.get("N_T", 200)))),
            "T_sim_max": t_sim_max,
        }
        return {
            "ground_truth_mode": (
                "synthetic" if self.gt_mode_combo.currentIndex() == 0 else "file"
            ),
            "ground_truth_file": self.gt_file_edit.text().strip(),
            "true_params": true_vals,
            "initial_kind": self.init_kind_combo.currentText(),
            "dynamic": bool(self.dynamic_cb.isChecked()),
            "passes": passes,
            "compute_hessian": bool(self.compute_hess_cb.isChecked()),
            "base_int_params": base_int_params,
            "base_ext_params": base_ext_params,
            "sim_time_params": sim_time_params,
            "int_param_ranges": {},
            "ext_param_ranges": {
                "A": [float(base_ext_params["A"])],
                "psi": [float(base_ext_params["psi"])],
                "w0": w0_conditions,
            },
            "initial_guess": None,
            "optimizer": self.opt_combo.currentText(),
            "optimizer_kwargs": None,
            "n_jobs_simulation": 1,
            "n_jobs_inference": 1,
            "n_jobs_per_pass": -1,
            "checkpoint_str": (
                self.ckpt_edit.text().strip() or "./checkpoints_inverse"
            ),
            "t_sim_max": t_sim_max,
        }

    def _save_config(self):
        fn, _ = QFileDialog.getSaveFileName(
            self, "Save config", "inference_config.json", "JSON (*.json)"
        )
        if fn:
            try:
                self.config = InferenceConfig.from_dict(self._build_config())
                self.config.save(fn)
                self._show_status(f"Config saved to {fn}")
            except Exception as exc:
                QMessageBox.critical(self, "Save error", str(exc))

    def _load_config(self):
        fn, _ = QFileDialog.getOpenFileName(self, "Load config", "", "JSON (*.json)")
        if not fn:
            return
        try:
            cfg = InferenceConfig.load(fn)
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
        self.gt_file_edit.setText(cfg.ground_truth_file or "")

        panel_vals = {}
        if isinstance(cfg.base_int_params, dict):
            panel_vals.update(cfg.base_int_params)
        if isinstance(cfg.base_ext_params, dict):
            panel_vals.update(cfg.base_ext_params)
        if isinstance(cfg.sim_time_params, dict):
            panel_vals.update(cfg.sim_time_params)
        if isinstance(cfg.true_params, dict):
            panel_vals.update(cfg.true_params)
        panel_vals.setdefault("T_sim_max", cfg.t_sim_max)
        self.true_panel.set_values(panel_vals, emit=False)

        initial_kind = cfg.initial_kind or "Straight"
        if initial_kind not in ("Straight", "Proximal bend"):
            initial_kind = "Proximal bend" if initial_kind == "Curved" else "Straight"
        self.init_kind_combo.setCurrentText(initial_kind)
        self.dynamic_cb.setChecked(bool(cfg.dynamic))
        self.opt_combo.setCurrentText(cfg.optimizer)
        self.compute_hess_cb.setChecked(bool(cfg.compute_hessian))
        self.ckpt_edit.setText(cfg.checkpoint_str or "./checkpoints_inverse")
        self._clear_table()
        for p in cfg.passes:
            self._add_row(
                p.get("name", "Pass"),
                ", ".join(p.get("params", [])),
                self._filter_to_subset(p.get("data_filter", "all")),
                self._fixed_to_text(p.get("fixed_params", {})),
            )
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

    def _populate_results(self, result):
        rs = list(result.get("results_summary", []) or [])
        self._result_rows = rs
        self._active_result_index = 0 if rs else -1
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

        # Plot: relative error per parameter across conditions.
        self.ax.clear()
        if self.ax.legend is not None:
            self.ax.legend.clear()
        if rs and param_keys:
            if self.ax.legend is None:
                self.ax.addLegend(
                    offset=(10, 10),
                    brush=pg.mkBrush(SURFACE),
                    pen=pg.mkPen(BORDER),
                    labelTextColor=TEXT,
                )
            self.ax.legend.setVisible(True)
            xs = np.arange(len(rs), dtype=float)
            colors = list(PALETTE)
            state = self.plot_settings.state("inference_results")
            line_width = trace_line_width(state, "standard")
            marker_size = trace_marker_size(state)
            for idx, pk in enumerate(param_keys):
                color = colors[idx % len(colors)]
                ys = []
                for r in rs:
                    raw = r.get(pk + "_rel_error")
                    try:
                        val = float(raw)
                        ys.append(val if np.isfinite(val) else np.nan)
                    except (TypeError, ValueError):
                        ys.append(np.nan)
                curve = self.ax.plot(
                    xs,
                    np.asarray(ys, dtype=float),
                    pen=pg.mkPen(color, width=line_width),
                    symbol="o" if len(rs) <= 300 else None,
                    symbolSize=marker_size,
                    symbolBrush=color,
                    symbolPen=color,
                    name=pk,
                )
                curve._trace_role = "standard"
                # Log-mapped non-positive values become NaN; disable the
                # view-range re-mapping pass so panning does not recreate an
                # all-NaN scatter dataset after it has been pruned.
                curve.setDynamicRangeLimit(None)
            apply_plot_trace_style(self.ax, state)
            prune_all_nan_scatters(self.ax)
            ticks = [[
                (i, f"({r.get('int_idx')}, {r.get('ext_idx')})")
                for i, r in enumerate(rs)
            ]]
            self.ax.getAxis("bottom").setTicks(ticks)
            self.ax.setLabel("bottom", "condition (int_idx, ext_idx)")
            self.ax.setLabel("left", "relative error")
            self.ax.setTitle("Relative error per parameter")
            self.ax.setXRange(-0.5, len(rs) - 0.5, padding=0.0)
        else:
            if self.ax.legend is not None:
                self.ax.legend.setVisible(False)
            self.ax.getAxis("bottom").setTicks([])
            self.ax.setLabel("bottom", "condition")
            self.ax.setLabel("left", "relative error")
            self.ax.setTitle("Inference results")

        self.plot_settings.prepare("inference_results")
        if rs:
            self._set_active_result(0)
        else:
            self.traj_ax.clear()
            self.traj_ax.setTitle("Loss vs global step")
            self.step_slider.blockSignals(True)
            self.step_slider.setRange(0, 0)
            self.step_slider.setValue(0)
            self.step_slider.blockSignals(False)
            self.step_label.setText("0")
            self.hess_text.setPlainText("No results available.")
            self.plot_settings.prepare("trajectory")

    def _on_result_selection_changed(self):
        selection = self.results_table.selectionModel()
        rows = selection.selectedRows() if selection is not None else []
        if rows:
            row = rows[0].row()
        else:
            row = self.results_table.currentRow()
        if row >= 0:
            self._set_active_result(row)

    def _set_active_result(self, index: int):
        rows = getattr(self, "_result_rows", [])
        if not rows:
            return
        index = min(max(int(index), 0), len(rows) - 1)
        self._active_result_index = index
        r = rows[index]

        self.traj_ax.clear()
        traj = r.get("trajectory")
        F = None
        if isinstance(traj, dict):
            raw_f = traj.get("F_global")
            if raw_f is not None:
                try:
                    F = np.asarray(raw_f, dtype=float).ravel()
                except (TypeError, ValueError):
                    F = None
        condition = f"({r.get('int_idx')}, {r.get('ext_idx')})"
        if F is not None and F.size > 0:
            xs = np.arange(F.size, dtype=float)
            state = self.plot_settings.state("trajectory")
            curve = self.traj_ax.plot(
                xs,
                F,
                pen=pg.mkPen(
                    ORANGE, width=trace_line_width(state, "standard")
                ),
                symbol="o" if F.size <= 300 else None,
                symbolSize=trace_marker_size(state),
                symbolBrush=ORANGE,
                symbolPen=ORANGE,
            )
            curve._trace_role = "standard"
            curve.setDynamicRangeLimit(None)
            apply_plot_trace_style(self.traj_ax, state)
            prune_all_nan_scatters(self.traj_ax)
            self.traj_ax.setLabel("bottom", "global step")
            self.traj_ax.setLabel("left", "loss")
            self.traj_ax.setTitle(f"Loss vs global step — condition {condition}")
            self.step_slider.blockSignals(True)
            self.step_slider.setRange(0, F.size - 1)
            self.step_slider.setValue(0)
            self.step_slider.blockSignals(False)
            self.step_label.setText("0")
        else:
            self.traj_ax.setLabel("bottom", "global step")
            self.traj_ax.setLabel("left", "loss")
            self.traj_ax.setTitle(f"No trajectory — condition {condition}")
            self.step_slider.blockSignals(True)
            self.step_slider.setRange(0, 0)
            self.step_slider.setValue(0)
            self.step_slider.blockSignals(False)
            self.step_label.setText("0")
        self.plot_settings.prepare("trajectory")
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
