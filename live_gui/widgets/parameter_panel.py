"""Scrollable parameter panel generated from ParamSpec definitions."""

import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..markdown_math import md_latex
from ..schema import PARAM_SPECS, ParamSpec
from ..theme import MUTED, TEXT
from .direction_dial import FlowDirectionDial


LINKED_SIM_KEYS = {"T_min", "T_max", "N_T", "dT"}


def format_value(value: float) -> str:
    if value == 0:
        return "0"
    return f"{value:.5g}"


class ParameterPanel(QWidget):
    valueChanged = Signal(dict)

    def __init__(self, specs=None, parent=None):
        super().__init__(parent)
        self.specs = list(PARAM_SPECS if specs is None else specs)
        self._spec_by_key = {spec.key: spec for spec in self.specs}
        self._rows = {}
        self._values = {}
        self._building = True
        self._build_ui()
        self._building = False

    # ---- Coordinate mapping ------------------------------------------------
    @staticmethod
    def _ticks() -> int:
        return 5000

    @staticmethod
    def _wrap_display(spec: ParamSpec, display: float) -> float:
        if not spec.periodic:
            return display
        span = spec.hi - spec.lo
        wrapped = (display - spec.lo) % span + spec.lo
        if wrapped >= spec.hi - 1e-12:
            wrapped = spec.lo
        return wrapped

    def _value_to_tick(self, spec: ParamSpec, value: float) -> int:
        """Map an actual physical value to slider tick coordinates."""
        ticks = self._ticks()
        display = value / spec.display_scale
        if spec.periodic:
            display = self._wrap_display(spec, display)
            frac = (display - spec.lo) / (spec.hi - spec.lo)
            tick = int(round(frac * ticks))
            return max(0, min(ticks - 1, tick))
        if spec.integer:
            lo, hi = spec.lo, spec.hi
            frac = (display - lo) / (hi - lo)
            return int(round(max(0.0, min(1.0, frac)) * ticks))
        if spec.log:
            if display <= 0.0:
                return 0 if spec.allow_zero else 1
            display = min(max(display, spec.lo), spec.hi)
            frac = (math.log(display) - math.log(spec.lo)) / (
                math.log(spec.hi) - math.log(spec.lo)
            )
            frac = max(0.0, min(1.0, frac))
            if spec.allow_zero:
                return int(round(1 + frac * (ticks - 1)))
            return int(round(frac * ticks))
        frac = (display - spec.lo) / (spec.hi - spec.lo)
        return int(round(max(0.0, min(1.0, frac)) * ticks))

    def _tick_to_value(self, spec: ParamSpec, tick: int) -> float:
        """Map slider tick coordinates to an actual physical value."""
        ticks = self._ticks()
        if spec.periodic:
            display = spec.lo + (tick / ticks) * (spec.hi - spec.lo)
            return float(display * spec.display_scale)
        if spec.integer:
            lo, hi = spec.lo, spec.hi
            display = lo + (tick / ticks) * (hi - lo)
            actual = min(max(display, lo), hi) * spec.display_scale
            return int(round(actual))
        if spec.log:
            if spec.allow_zero and tick == 0:
                return 0.0
            if spec.allow_zero:
                frac = (tick - 1) / (ticks - 1)
            else:
                frac = tick / ticks
            display = math.exp(
                math.log(spec.lo) + frac * (math.log(spec.hi) - math.log(spec.lo))
            )
            return float(display * spec.display_scale)
        display = spec.lo + (tick / ticks) * (spec.hi - spec.lo)
        display = min(max(display, spec.lo), spec.hi)
        return float(display * spec.display_scale)

    def _coerce_input(self, spec: ParamSpec, raw_display: float) -> float:
        """Clamp a typed display value and convert it to the physical value."""
        if spec.periodic:
            display = self._wrap_display(spec, raw_display)
            return float(display * spec.display_scale)
        if spec.integer:
            display = min(max(raw_display, spec.lo), spec.hi)
            return float(int(round(display)))
        if spec.log:
            if spec.allow_zero and raw_display == 0.0:
                return 0.0
            if raw_display <= 0.0:
                if spec.allow_zero:
                    return 0.0
                raw_display = spec.lo
            display = min(max(raw_display, spec.lo), spec.hi)
            return float(display * spec.display_scale)
        display = min(max(raw_display, spec.lo), spec.hi)
        return float(display * spec.display_scale)

    # ---- UI construction ---------------------------------------------------
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(10)

        group_layouts = {}
        for group_name in ("Internal", "External", "Simulation"):
            box = QGroupBox(group_name)
            layout = QVBoxLayout(box)
            layout.setSpacing(6)
            root.addWidget(box)
            group_layouts[group_name] = layout

        for spec in self.specs:
            row = self._create_row(spec)
            group_layouts[spec.group].addWidget(row)

        hint = QLabel()
        hint.setTextFormat(Qt.TextFormat.RichText)
        hint.setText(md_latex(
            "**Simulation note:** "
            r"$\Delta T = (T_{\mathrm{max}} - T_{\mathrm{min}}) / (N_T - 1)$. "
            r"Changing $\Delta T$ updates $N_T$; changing $N_T$, "
            r"$T_{\mathrm{min}}$ or $T_{\mathrm{max}}$ updates $\Delta T$. "
            r"The flow angle $\psi$ is entered in units of $\pi$ on $[-1, 1)$ "
            r"(the full circle, with $+\pi$ excluded).",
            color=MUTED,
            font_px=13,
            block=True,
        ))
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #8fa1b7; background: transparent;")
        root.addWidget(hint)
        root.addStretch(1)

    def _create_row(self, spec: ParamSpec) -> QWidget:
        frame = QFrame()
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        label = QLabel()
        label.setTextFormat(Qt.TextFormat.RichText)
        label.setText(md_latex(spec.label, color=TEXT, font_px=14))
        label.setMinimumWidth(205)
        label.setMinimumHeight(26)
        if spec.periodic:
            range_text = (
                f"[{format_value(spec.lo)}, {format_value(spec.hi)})"
            )
        elif spec.log and spec.allow_zero:
            range_text = "[0 or {lo}, {hi}]".format(
                lo=format_value(spec.lo), hi=format_value(spec.hi)
            )
        else:
            range_text = f"[{format_value(spec.lo)}, {format_value(spec.hi)}]"
        tooltip = f"**`{spec.key}`** — range {range_text}"
        if spec.log:
            tooltip += " (log scale)"
        if spec.display_scale != 1.0:
            tooltip += r"; displayed in units of $\times$" + f"{spec.display_scale:g}" \
                + r" (actual value = shown $\times$ " + f"{spec.display_scale:g})"
        if spec.dial:
            tooltip += "; drag on the circle to set the flow direction"
        label.setToolTip(md_latex(tooltip, color=TEXT, font_px=13))
        layout.addWidget(label)

        if spec.dial:
            control = FlowDirectionDial()
            control.setRange(0, self._ticks() - 1)
            control.setValue(self._value_to_tick(spec, spec.default))
            layout.addWidget(control, 1, Qt.AlignmentFlag.AlignCenter)
        else:
            control = QSlider(Qt.Orientation.Horizontal)
            control.setRange(0, self._ticks())
            control.setSingleStep(1)
            control.setPageStep(max(1, self._ticks() // 100))
            control.setValue(self._value_to_tick(spec, spec.default))
            layout.addWidget(control, 1)

        control.setToolTip(tooltip)

        editor = QLineEdit()
        editor.setFixedWidth(105)
        editor.setAlignment(Qt.AlignmentFlag.AlignRight)
        editor.setText(format_value(spec.default / spec.display_scale))
        editor.setToolTip(md_latex(
            "Type a value and press **Enter**"
            + (r" (shown in units of $\times$" + f"{spec.display_scale:g})"
               if spec.display_scale != 1.0 else ""),
            color=TEXT,
            font_px=13,
        ))
        layout.addWidget(editor)

        self._values[spec.key] = spec.default
        self._rows[spec.key] = {
            "spec": spec,
            "slider": control,
            "editor": editor,
        }

        control.valueChanged.connect(
            lambda tick, key=spec.key: self._on_slider(key, tick)
        )
        editor.editingFinished.connect(
            lambda key=spec.key: self._on_editor(key)
        )
        return frame

    # ---- Event handlers ----------------------------------------------------
    def _editor_text(self, spec: ParamSpec, value: float) -> str:
        return format_value(value / spec.display_scale)

    def _set_row_value(self, key: str, value: float, update_slider: bool = True):
        """Update stored value and widget display without emitting signals."""
        row = self._rows[key]
        spec = row["spec"]
        self._values[key] = value
        row["editor"].setText(self._editor_text(spec, value))
        if update_slider:
            tick = self._value_to_tick(spec, value)
            row["slider"].blockSignals(True)
            row["slider"].setValue(tick)
            row["slider"].blockSignals(False)

    def _on_slider(self, key: str, tick: int):
        row = self._rows[key]
        spec = row["spec"]
        value = self._tick_to_value(spec, tick)
        self._set_row_value(key, value, update_slider=False)
        if key in LINKED_SIM_KEYS:
            self._relink_simulation(key)
        self._emit_if_ready()

    def _on_editor(self, key: str):
        row = self._rows[key]
        spec = row["spec"]
        text = row["editor"].text().strip()
        try:
            raw_display = float(text)
            if not math.isfinite(raw_display):
                raise ValueError
        except ValueError:
            row["editor"].setText(self._editor_text(spec, self._values[key]))
            return

        value = self._coerce_input(spec, raw_display)
        self._set_row_value(key, value, update_slider=True)
        if key in LINKED_SIM_KEYS:
            self._relink_simulation(key)
        self._emit_if_ready()

    def _relink_simulation(self, changed_key: str):
        """Enforce dT = (T_max - T_min) / (N_T - 1) after a linked edit."""
        tmin_spec = self._spec_by_key["T_min"]
        tmax_spec = self._spec_by_key["T_max"]
        nt_spec = self._spec_by_key["N_T"]
        dt_spec = self._spec_by_key["dT"]

        tmin = float(self._values["T_min"])
        tmax = float(self._values["T_max"])
        nt = int(round(float(self._values["N_T"])))
        dt = float(self._values["dT"])

        if changed_key == "dT":
            span = max(tmax - tmin, 1e-12)
            dt_input = max(dt, dt_spec.lo)
            nt_raw = int(round(span / dt_input)) + 1
            nt = max(int(nt_spec.lo), min(int(nt_spec.hi), nt_raw))
            self._set_row_value("N_T", nt)
            tmin = float(self._values["T_min"])
            tmax = float(self._values["T_max"])
            span = max(tmax - tmin, 1e-12)
            dt_actual = span / max(1, nt - 1)
            dt_actual = min(max(dt_actual, dt_spec.lo), dt_spec.hi)
            self._set_row_value("dT", dt_actual)
            return

        # T_min, T_max or N_T changed: keep T_max > T_min and recompute dT.
        if tmax <= tmin:
            gap = max(1e-6, (tmax_spec.hi - tmin_spec.lo) / 5000.0)
            if changed_key == "T_max":
                tmin = max(tmin_spec.lo, tmax - gap)
                if tmax <= tmin:
                    tmax = min(tmax_spec.hi, tmin + gap)
                self._set_row_value("T_min", tmin)
            else:
                tmax = min(tmax_spec.hi, tmin + gap)
                if tmax <= tmin:
                    tmin = max(tmin_spec.lo, tmax - gap)
                    self._set_row_value("T_min", tmin)
                self._set_row_value("T_max", tmax)

        tmin = float(self._values["T_min"])
        tmax = float(self._values["T_max"])
        nt = int(round(float(self._values["N_T"])))
        nt = max(int(nt_spec.lo), min(int(nt_spec.hi), nt))
        self._set_row_value("N_T", nt)
        span = max(tmax - tmin, 1e-12)
        dt_actual = span / max(1, nt - 1)
        dt_actual = min(max(dt_actual, dt_spec.lo), dt_spec.hi)
        self._set_row_value("dT", dt_actual)

    def _emit_if_ready(self):
        if not self._building:
            self.valueChanged.emit(self.values())

    # ---- Public API --------------------------------------------------------
    def values(self) -> dict:
        return dict(self._values)

    def reset(self):
        self._building = True
        try:
            for key, spec in self._spec_by_key.items():
                self._set_row_value(key, spec.default)
            self._relink_simulation("N_T")
        finally:
            self._building = False
        self.valueChanged.emit(self.values())
