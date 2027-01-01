"""Generic, non-modal plot-settings UI shared by the RheoFlag GUIs.

The module owns no application state beyond per-plot settings.  A GUI registers
``PlotItem`` targets with a :class:`PlotSettingsController`, optionally passes a
custom range handler (the forward GUI uses full-trace fitting per view), and
opens the dialog from an icon-only :func:`make_plot_settings_button`.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import math
from typing import Callable

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, QPointF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from .ui import NoWheelComboBox

# Defaults chosen to match the shared dark theme.
DEFAULT_AXIS_COLOR = "#B4BCC8"
DEFAULT_TICK_WIDTH = 1.5
DEFAULT_TICK_LENGTH = 5.0
DEFAULT_TICK_FONT_SIZE = 10.0
DEFAULT_TRACE_WIDTH = 6.0
DEFAULT_MARKER_SIZE = 12.0
_TRACE_ROLE_SCALES = {
    "primary": 1.5,
    "standard": 1.0,
    "reference": 0.65,
    "dimmed": 0.5,
}
FALLBACK_RANGE = (-1.0, 1.0)

_X_FIELDS = frozenset({"x_log", "x_auto", "x_min", "x_max"})
_Y_FIELDS = frozenset({"y_log", "y_auto", "y_min", "y_max"})


@dataclass
class PlotSettingsState:
    """Per-plot scale, range, tick-style and customisation state."""

    x_log: bool = False
    y_log: bool = False
    x_auto: bool = True
    y_auto: bool = True
    x_min: float | None = None
    x_max: float | None = None
    y_min: float | None = None
    y_max: float | None = None
    # ``None`` keeps the application's default aspect policy (for example,
    # geometry views in the forward GUI); explicit values override it.
    equal_aspect: bool | None = None
    tick_width: float = DEFAULT_TICK_WIDTH
    tick_length: float = DEFAULT_TICK_LENGTH
    tick_font_size: float = DEFAULT_TICK_FONT_SIZE
    trace_width: float = DEFAULT_TRACE_WIDTH
    marker_size: float = DEFAULT_MARKER_SIZE
    customized: bool = False
    # Last visible data-unit ranges.  The forward GUI uses these to restore a
    # customised view when switching back to it without invoking autozoom.
    saved_x_range: tuple[float, float] | None = None
    saved_y_range: tuple[float, float] | None = None


_ALL_FIELDS = frozenset(field.name for field in fields(PlotSettingsState))


@dataclass
class PlotTarget:
    key: str
    label: str
    plot: pg.PlotItem
    group: str | None = None
    default_style: bool = True


def format_number(value: float) -> str:
    """Compact, round-trippable numeric text for dialog fields."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(value):
        return ""
    if value == 0.0:
        return "0"
    return f"{value:.10g}"


class LogInfiniteLine(pg.InfiniteLine):
    """InfiniteLine that follows a plot's log-axis transform.

    PyQtGraph's ``PlotItem.setLogMode`` calls ``setLogMode`` on items that
    implement it, but ``pg.InfiniteLine`` does not.  This subclass keeps the
    caller-facing position in raw data units and maps horizontal/vertical
    lines to log10 view coordinates when the relevant axis is logarithmic.
    Non-positive values are hidden on a log axis because they cannot be
    represented there, and are restored when the axis returns to linear scale.
    """

    def __init__(self, pos=0.0, angle=90, **kwargs):
        self._log_x = False
        self._log_y = False
        self._data_value = None
        self._user_visible = True
        self._log_invalid = False
        super().__init__(pos=pos, angle=angle, **kwargs)
        if self._is_orthogonal():
            self._data_value = self._scalar_value(pos)
        self._apply_log_mode()

    def _is_orthogonal(self) -> bool:
        angle = abs(float(getattr(self, "angle", 0.0))) % 180.0
        return angle < 1e-6 or abs(angle - 90.0) < 1e-6

    def _is_vertical(self) -> bool:
        return abs(abs(float(getattr(self, "angle", 0.0))) % 180.0 - 90.0) < 1e-6

    def _scalar_value(self, value) -> float:
        if isinstance(value, np.ndarray) and value.ndim == 0:
            return float(value)
        if isinstance(value, (list, tuple)) and len(value) >= 2:
            return float(value[0] if self._is_vertical() else value[1])
        if hasattr(value, "x") and hasattr(value, "y"):
            return float(value.x() if self._is_vertical() else value.y())
        return float(value)

    def _active_log_flag(self) -> bool:
        angle = abs(float(getattr(self, "angle", 0.0))) % 180.0
        if angle < 1e-6:
            return self._log_y
        if abs(angle - 90.0) < 1e-6:
            return self._log_x
        return False

    def _apply_log_mode(self) -> None:
        if self._data_value is None or not self._is_orthogonal():
            return
        value = float(self._data_value)
        log_active = self._active_log_flag()
        if log_active and (not math.isfinite(value) or value <= 0.0):
            self._log_invalid = True
            super().setVisible(False)
            return
        mapped = math.log10(value) if log_active else value
        self._log_invalid = False
        super().setValue(mapped)
        super().setVisible(self._user_visible)

    def setLogMode(self, x=None, y=None) -> None:
        if x is not None:
            self._log_x = bool(x)
        if y is not None:
            self._log_y = bool(y)
        self._apply_log_mode()

    def setValue(self, value) -> None:
        if not self._is_orthogonal():
            self._data_value = None
            super().setValue(value)
            return
        self._data_value = self._scalar_value(value)
        self._apply_log_mode()

    def setVisible(self, visible) -> None:
        self._user_visible = bool(visible)
        super().setVisible(self._user_visible and not self._log_invalid)

    def data_value(self):
        """Return the raw data-unit position stored for this line."""
        return self._data_value


def plot_log_mode(plot) -> tuple[bool, bool]:
    """Return the current ``(x_log, y_log)`` flags for a PlotItem."""
    try:
        ctrl = getattr(plot, "ctrl", None)
        return (
            bool(ctrl.logXCheck.isChecked()),
            bool(ctrl.logYCheck.isChecked()),
        )
    except Exception:
        return (False, False)


def make_log_infinite_line(plot=None, *, pos=0.0, angle=90, **kwargs):
    """Create a :class:`LogInfiniteLine` synced with *plot*'s current log mode."""
    line = LogInfiniteLine(pos=pos, angle=angle, **kwargs)
    if plot is not None:
        x_log, y_log = plot_log_mode(plot)
        line.setLogMode(x_log, y_log)
    return line


def add_log_infinite_line(plot, *, pos=0.0, angle=90, **kwargs):
    """Add a log-aware infinite line to *plot* and return it."""
    line = make_log_infinite_line(plot, pos=pos, angle=angle, **kwargs)
    plot.addItem(line)
    return line


def to_plot_range(lo: float, hi: float, is_log: bool) -> tuple[float, float]:
    """Convert a data-unit range to PyQtGraph view coordinates."""
    lo = float(lo)
    hi = float(hi)
    if is_log:
        return math.log10(lo), math.log10(hi)
    return lo, hi


def visible_range(plot: pg.PlotItem, state: PlotSettingsState):
    """Return the current visible ``(x_range, y_range)`` in data units."""
    ranges = plot.vb.viewRange()
    x0, x1 = float(ranges[0][0]), float(ranges[0][1])
    y0, y1 = float(ranges[1][0]), float(ranges[1][1])
    if state.x_log:
        x0, x1 = 10.0 ** x0, 10.0 ** x1
    if state.y_log:
        y0, y1 = 10.0 ** y0, 10.0 ** y1
    return (x0, x1), (y0, y1)


def raw_item_data(item):
    """Return a plot item's original, untransformed ``(x, y)`` arrays.

    ``PlotDataItem.getData()`` returns the log-mapped coordinates when log
    mode is active.  Bounds and log filtering must start from the raw data so
    values are never logarithmically transformed twice.
    """
    try:
        getter = getattr(item, "getOriginalDataset", None)
        if callable(getter):
            x_data, y_data = getter()
        else:
            x_data, y_data = item.getData()
    except Exception:
        return None, None
    if x_data is None or y_data is None:
        return None, None
    try:
        x_arr = np.asarray(x_data, dtype=float).ravel()
        y_arr = np.asarray(y_data, dtype=float).ravel()
    except (TypeError, ValueError):
        return None, None
    n = min(x_arr.size, y_arr.size)
    if n == 0:
        return None, None
    return x_arr[:n], y_arr[:n]


def series_bounds(series, log_x: bool = False, log_y: bool = False):
    """Return ``(x_lo, x_hi, y_lo, y_hi)`` for finite raw xy arrays.

    On logarithmic axes non-positive values cannot be plotted and are
    excluded from the bounds.
    """
    xs = []
    ys = []
    for x_data, y_data in series:
        try:
            x_arr = np.asarray(x_data, dtype=float).ravel()
            y_arr = np.asarray(y_data, dtype=float).ravel()
        except (TypeError, ValueError):
            continue
        n = min(x_arr.size, y_arr.size)
        if n == 0:
            continue
        x_arr = x_arr[:n]
        y_arr = y_arr[:n]
        mask = np.isfinite(x_arr) & np.isfinite(y_arr)
        if log_x:
            mask &= x_arr > 0.0
        if log_y:
            mask &= y_arr > 0.0
        if not mask.any():
            continue
        xs.append(x_arr[mask])
        ys.append(y_arr[mask])
    if not xs:
        return None
    x_all = np.concatenate(xs)
    y_all = np.concatenate(ys)
    return (
        float(x_all.min()),
        float(x_all.max()),
        float(y_all.min()),
        float(y_all.max()),
    )


def data_bounds(items, log_x: bool = False, log_y: bool = False):
    """Bounds over all visible items using their raw data arrays."""
    series = []
    for item in items:
        try:
            if not item.isVisible():
                continue
        except Exception:
            pass
        x_data, y_data = raw_item_data(item)
        if x_data is not None and y_data is not None:
            series.append((x_data, y_data))
    return series_bounds(series, log_x=log_x, log_y=log_y)


def padded_range(lo: float, hi: float, is_log: bool = False):
    """Pad raw data bounds and return a range in plot coordinates.

    Logarithmic bounds are converted to log10 space before padding so the
    result can be passed directly to ``ViewBox.setRange``.
    """
    lo = float(lo)
    hi = float(hi)
    if is_log:
        lo = math.log10(max(lo, 1e-300))
        hi = math.log10(max(hi, 1e-300))
    center = 0.5 * (lo + hi)
    span = hi - lo
    if span <= 1e-12:
        pad = max(0.5, abs(center) * 0.05)
    else:
        pad = max(span * 0.12, abs(center) * 1e-9)
    return center - span * 0.5 - pad, center + span * 0.5 + pad


def fallback_plot_range():
    """Default visible range when no valid (log-positive) data exists."""
    return FALLBACK_RANGE


def prune_all_nan_scatters(plot: pg.PlotItem):
    """Clear scatter datasets that became entirely invalid after log mapping.

    ``PlotDataItem`` stores log-mapped coordinates in its child scatter item.
    If every point has a NaN coordinate on an axis, PyQtGraph's
    ``ScatterPlotItem.dataBounds`` emits ``RuntimeWarning: All-NaN slice``
    during painting.  Empty scatter data is valid and warning-free.
    """
    try:
        items = plot.listDataItems()
    except Exception:
        return
    for item in items:
        scatter = getattr(item, "scatter", None)
        data = getattr(scatter, "data", None)
        if scatter is None or data is None:
            continue
        try:
            # ScatterPlotItem stores a structured array, while some code
            # paths provide a plain mapping with ``x``/``y`` keys.
            xs = np.asarray(data["x"], dtype=float).ravel()
            ys = np.asarray(data["y"], dtype=float).ravel()
        except Exception:
            continue
        if xs.size == 0 or ys.size == 0:
            continue
        if not (np.isfinite(xs).any() and np.isfinite(ys).any()):
            try:
                scatter.setData([], [])
            except Exception:
                pass


def full_fit_ranges(plot: pg.PlotItem, state: PlotSettingsState):
    """Return log-aware auto-fit ranges for all visible plot data."""
    bounds = data_bounds(
        plot.listDataItems(),
        log_x=bool(state.x_log),
        log_y=bool(state.y_log),
    )
    if bounds is None:
        return fallback_plot_range(), fallback_plot_range()
    return (
        padded_range(bounds[0], bounds[1], is_log=bool(state.x_log)),
        padded_range(bounds[2], bounds[3], is_log=bool(state.y_log)),
    )


def autofit_plot(plot: pg.PlotItem, state: PlotSettingsState, *,
                 keep_auto_range: bool = True) -> bool:
    """Apply a log-aware full-data fit, optionally leaving AutoRange on."""
    vb = plot.vb
    xr, yr = full_fit_ranges(plot, state)
    if not state.x_auto:
        if state.x_min is not None and state.x_max is not None:
            xr = to_plot_range(
                float(state.x_min), float(state.x_max), bool(state.x_log)
            )
    if not state.y_auto:
        if state.y_min is not None and state.y_max is not None:
            yr = to_plot_range(
                float(state.y_min), float(state.y_max), bool(state.y_log)
            )
    if not (all(math.isfinite(v) for v in (*xr, *yr))
            and xr[0] < xr[1] and yr[0] < yr[1]):
        return False
    try:
        if keep_auto_range:
            vb.enableAutoRange(x=bool(state.x_auto), y=bool(state.y_auto))
            vb.setRange(
                xRange=xr, yRange=yr, padding=0.0,
                update=True, disableAutoRange=False,
            )
        else:
            vb.disableAutoRange()
            vb.setRange(
                xRange=xr, yRange=yr, padding=0.0,
                update=True, disableAutoRange=True,
            )
    except Exception:
        return False
    return True


def trace_line_width(state: PlotSettingsState,
                     role: str = "standard") -> float:
    """Return the line width for a data-trace role."""
    try:
        base = float(state.trace_width)
    except (TypeError, ValueError):
        base = DEFAULT_TRACE_WIDTH
    base = max(0.5, base)
    factor = _TRACE_ROLE_SCALES.get(str(role), 1.0)
    return max(0.5, base * factor)


def trace_marker_size(state: PlotSettingsState) -> float:
    """Return the marker diameter for data traces."""
    try:
        return max(0.0, float(state.marker_size))
    except (TypeError, ValueError):
        return DEFAULT_MARKER_SIZE


def apply_plot_trace_style(plot: pg.PlotItem, state: PlotSettingsState):
    """Apply trace line width and marker size to all data curves in *plot*."""
    try:
        items = plot.listDataItems()
    except Exception:
        return
    for item in items:
        opts = getattr(item, "opts", {})
        role = getattr(item, "_trace_role", "standard")
        pen = opts.get("pen")
        if pen is not None:
            width = trace_line_width(state, role)
            current = pen.widthF() if hasattr(pen, "widthF") else None
            if current is None or abs(float(current) - width) > 1e-6:
                new_pen = QPen(pen)
                new_pen.setWidthF(width)
                try:
                    item.setPen(new_pen)
                except Exception:
                    pass
        size = trace_marker_size(state)
        try:
            current_size = opts.get("symbolSize")
            if current_size is None or abs(float(current_size) - size) > 1e-6:
                # Store the size even when the curve currently has no
                # markers so dense/non-dense render transitions keep it.
                item.setSymbolSize(size)
        except Exception:
            pass


def apply_axis_style(plot: pg.PlotItem, state: PlotSettingsState,
                     axis_color: str = DEFAULT_AXIS_COLOR):
    """Apply axis/ticks pen width, tick length and tick-label font size."""
    width = max(0.1, float(state.tick_width))
    # PyQtGraph's AxisItem.setStyle requires an integer tickLength.
    length = max(0, int(round(float(state.tick_length))))
    font = QFont()
    font.setPointSizeF(max(1.0, float(state.tick_font_size)))
    pen = pg.mkPen(axis_color, width=width)
    for name in ("left", "bottom", "right", "top"):
        try:
            axis = plot.getAxis(name)
        except Exception:
            axis = None
        if axis is None:
            continue
        try:
            axis.setPen(pen)
            axis.setTickPen(pen)
            axis.setStyle(tickLength=-length)
            axis.setTickFont(font)
            # With unitless axis labels PyQtGraph otherwise appends an
            # unexpected multiplier such as ``(x1000)`` via its SI prefix
            # scaling.  Axis labels are already in the displayed units.
            axis.enableAutoSIPrefix(False)
        except Exception:
            pass


def default_range_handler(
    plot: pg.PlotItem,
    old_state: PlotSettingsState,
    new_state: PlotSettingsState,
    changed_fields: frozenset[str],
    reason: str,
):
    """Apply automatic/manual ranges using PyQtGraph's own auto-range engine."""
    if reason in ("prepare", "reset"):
        do_x = do_y = True
    else:
        do_x = bool(changed_fields & _X_FIELDS)
        do_y = bool(changed_fields & _Y_FIELDS)
    if not do_x and not do_y:
        return
    vb = plot.vb
    try:
        if do_x:
            if new_state.x_auto:
                vb.enableAutoRange(x=True)
            elif new_state.x_min is not None and new_state.x_max is not None:
                xr = to_plot_range(
                    new_state.x_min, new_state.x_max, new_state.x_log
                )
                vb.enableAutoRange(x=False)
                vb.setRange(
                    xRange=xr, padding=0.0, update=True,
                    disableAutoRange=False,
                )
            else:
                vb.enableAutoRange(x=False)
        if do_y:
            if new_state.y_auto:
                vb.enableAutoRange(y=True)
            elif new_state.y_min is not None and new_state.y_max is not None:
                yr = to_plot_range(
                    new_state.y_min, new_state.y_max, new_state.y_log
                )
                vb.enableAutoRange(y=False)
                vb.setRange(
                    yRange=yr, padding=0.0, update=True,
                    disableAutoRange=False,
                )
            else:
                vb.enableAutoRange(y=False)

        # Enabling AutoRange when it was already active does not mark the
        # ViewBox dirty, so log changes would otherwise leave a stale range.
        auto_states = vb.state.get("autoRange", [False, False])
        if any(bool(value) for value in auto_states):
            vb.updateAutoRange()

        # A log axis with only non-positive data produces no valid bounds;
        # PyQtGraph then leaves the previous range untouched.  Use a stable
        # fallback range while keeping AutoRange enabled.
        if (
            (new_state.x_log or new_state.y_log)
            and (
                (do_x and new_state.x_auto)
                or (do_y and new_state.y_auto)
                or any(bool(value) for value in auto_states)
            )
        ):
            bounds = data_bounds(
                plot.listDataItems(),
                log_x=bool(new_state.x_log),
                log_y=bool(new_state.y_log),
            )
            if bounds is None:
                ranges = {}
                if bool(auto_states[0]):
                    ranges["xRange"] = fallback_plot_range()
                if bool(auto_states[1]):
                    ranges["yRange"] = fallback_plot_range()
                if ranges:
                    vb.setRange(
                        **ranges, padding=0.0, update=True,
                        disableAutoRange=False,
                    )
    except Exception:
        pass


class PlotSettingsController(QObject):
    """Owns plot targets, persistent states and the shared settings dialog."""

    # key, old_state, new_state, changed_fields
    changed = Signal(str, object, object, object)

    def __init__(
        self,
        parent=None,
        *,
        axis_color: str = DEFAULT_AXIS_COLOR,
        range_handler: Callable | None = None,
        dialog_title: str = "Plot settings",
        number_formatter: Callable | None = None,
    ):
        super().__init__(parent)
        self.axis_color = axis_color
        self.dialog_title = dialog_title
        self.number_formatter = number_formatter or format_number
        self._targets: dict[str, PlotTarget] = {}
        self._states: dict[str, PlotSettingsState] = {}
        self._dialog: PlotSettingsDialog | None = None
        if range_handler is None:
            def range_handler(key, old, new, changed, reason):
                target = self._targets.get(key)
                if target is not None:
                    default_range_handler(
                        target.plot, old, new, changed, reason
                    )
        self._range_handler = range_handler

    # ---- target / state management ------------------------------------
    def register_target(self, key: str, label: str, plot: pg.PlotItem,
                        group: str | None = None,
                        default_style: bool = True) -> PlotTarget:
        key = str(key)
        old = self._targets.get(key)
        if old is None:
            target = PlotTarget(
                key, str(label), plot, group, bool(default_style)
            )
            self._targets[key] = target
        else:
            old.label = str(label)
            old.plot = plot
            old.group = group
            old.default_style = bool(default_style)
            target = old
        self._states.setdefault(key, PlotSettingsState())
        return target

    def unregister_target(self, key: str) -> None:
        key = str(key)
        self._targets.pop(key, None)
        self._states.pop(key, None)

    def target(self, key: str) -> PlotTarget | None:
        return self._targets.get(key)

    def target_keys(self) -> list[str]:
        return list(self._targets.keys())

    def state(self, key: str) -> PlotSettingsState:
        key = str(key)
        state = self._states.get(key)
        if state is None:
            state = PlotSettingsState()
            self._states[key] = state
        return state

    def is_customized(self, key: str) -> bool:
        return bool(self.state(key).customized)

    # ---- application ---------------------------------------------------
    def _apply_visual(self, key: str, old, new: PlotSettingsState,
                      force: bool = False):
        target = self._targets.get(key)
        if target is None:
            return
        if (
            force
            or old is None
            or old.x_log != new.x_log
            or old.y_log != new.y_log
        ):
            try:
                target.plot.setLogMode(x=bool(new.x_log), y=bool(new.y_log))
            except Exception:
                pass
            prune_all_nan_scatters(target.plot)
        axis_changed = (
            force
            or old is None
            or old.tick_width != new.tick_width
            or old.tick_length != new.tick_length
            or old.tick_font_size != new.tick_font_size
        )
        if axis_changed and (target.default_style or not force):
            apply_axis_style(target.plot, new, self.axis_color)
        trace_changed = (
            force
            or old is None
            or old.trace_width != new.trace_width
            or old.marker_size != new.marker_size
        )
        if trace_changed and (target.default_style or not force):
            apply_plot_trace_style(target.plot, new)
            prune_all_nan_scatters(target.plot)
        aspect_changed = old is None or old.equal_aspect != new.equal_aspect
        if new.equal_aspect is not None:
            if force or aspect_changed:
                try:
                    target.plot.setAspectLocked(
                        bool(new.equal_aspect), ratio=1
                    )
                except Exception:
                    pass
        elif old is not None and old.equal_aspect is not None:
            # Reset to the application default. Forward geometry views will
            # re-apply their own equal-aspect policy from the range handler.
            try:
                target.plot.setAspectLocked(False, ratio=1)
            except Exception:
                pass

    def _dispatch(self, key: str, old: PlotSettingsState,
                  new: PlotSettingsState, changed_fields: frozenset[str],
                  reason: str, *, force_visual: bool = False):
        self._apply_visual(key, old, new, force=force_visual)
        try:
            self._range_handler(
                key, old, new, frozenset(changed_fields), reason
            )
        except Exception:
            pass

    def prepare(self, key: str):
        """Apply log/tick/range settings without treating them as user edits."""
        key = str(key)
        target = self._targets.get(key)
        if target is None:
            return
        state = self.state(key)
        old = replace(state)
        self._dispatch(
            key, old, state, _ALL_FIELDS, "prepare", force_visual=True
        )

    def restore(self, key: str):
        """Restore a customised view's saved ranges without auto-fitting."""
        key = str(key)
        if key not in self._targets:
            return
        state = self.state(key)
        old = replace(state)
        self._dispatch(key, old, state, frozenset(), "restore")

    def update_state(self, key: str, **changes) -> bool:
        key = str(key)
        state = self.state(key)
        old = replace(state)
        changed = set()
        for name, value in changes.items():
            if not hasattr(state, name):
                continue
            current = getattr(state, name)
            if current != value:
                setattr(state, name, value)
                changed.add(name)
        if not changed:
            return False
        state.customized = True
        changed_fields = frozenset(changed)
        self._dispatch(key, old, state, changed_fields, "update")
        self.changed.emit(key, old, replace(state), changed_fields)
        return True

    def reset_state(self, key: str):
        """Reset defaults for the target's group (a view or a single plot)."""
        key = str(key)
        target = self._targets.get(key)
        if target is None:
            return
        group = target.group if target.group is not None else key
        keys = [
            k for k, item in self._targets.items()
            if (item.group if item.group is not None else k) == group
        ]
        if key not in keys:
            keys = [key]
        old_states = {k: replace(self.state(k)) for k in keys}
        for k in keys:
            self._states[k] = PlotSettingsState()
        for k in keys:
            new = self.state(k)
            self._dispatch(
                k, old_states[k], new, _ALL_FIELDS, "reset",
                force_visual=True,
            )
        for k in keys:
            self.changed.emit(
                k, old_states[k], replace(self.state(k)), _ALL_FIELDS
            )

    # ---- dialog --------------------------------------------------------
    def open_dialog(self, parent=None, target_keys=None,
                    title: str | None = None, initial_key: str | None = None):
        keys = [str(k) for k in (target_keys or self._targets.keys())]
        keys = [k for k in keys if k in self._targets]
        if not keys:
            return None
        if self._dialog is not None:
            try:
                self._dialog.close()
                self._dialog.deleteLater()
            except Exception:
                pass
        self._dialog = PlotSettingsDialog(
            self, keys, parent=parent,
            title=title or self.dialog_title,
        )
        if initial_key is not None and str(initial_key) in keys:
            idx = self._dialog.target_combo.findData(str(initial_key))
            if idx >= 0:
                self._dialog.target_combo.setCurrentIndex(idx)
        self._dialog.show()
        self._dialog.raise_()
        self._dialog.activateWindow()
        return self._dialog

    @property
    def dialog(self):
        return self._dialog


def make_plot_settings_icon(color: str = "#F2F4F7", size: int = 32) -> QIcon:
    """Return a compact three-slider 'tweak/settings' icon."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor(color), max(1.8, size * 0.075))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    s = float(size)
    knob_color = QColor(color)
    rows = [
        (0.27, 0.34),
        (0.50, 0.69),
        (0.73, 0.43),
    ]
    for frac_y, frac_x in rows:
        y = frac_y * s
        node_x = frac_x * s
        painter.setPen(pen)
        painter.drawLine(QPointF(0.16 * s, y), QPointF(0.84 * s, y))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(knob_color)
        radius = 0.105 * s
        painter.drawEllipse(QPointF(node_x, y), radius, radius)
    painter.end()
    return QIcon(pixmap)


def make_plot_settings_button(parent=None, color: str = "#F2F4F7"):
    """Create the icon-only plot-settings button with accessible labels."""
    button = QPushButton(parent)
    button.setObjectName("plotSettingsButton")
    button.setText("")
    button.setIcon(make_plot_settings_icon(color))
    button.setIconSize(QSize(18, 18))
    button.setFixedSize(28, 28)
    button.setToolTip("Plot settings")
    button.setAccessibleName("Plot settings")
    button.setAccessibleDescription(
        "Open plot scale, axis range and tick style settings"
    )
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    return button


class PlotSettingsDialog(QDialog):
    """Non-modal settings dialog with live preview and inline validation."""

    def __init__(self, controller: PlotSettingsController, target_keys,
                 parent=None, title: str = "Plot settings"):
        super().__init__(parent)
        self.setObjectName("plotSettingsDialog")
        self.setWindowTitle(title)
        self.setModal(False)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setMinimumWidth(340)
        self._controller = controller
        self._keys = [str(key) for key in target_keys if str(key) in controller._targets]
        self._current_key = self._keys[0] if self._keys else ""
        self._loading = True
        self._range_snapshots = {}
        self._build_ui()
        self._loading = False
        self._load_from_state(refresh_ranges=True)

    # ---- construction --------------------------------------------------
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        self.target_combo = NoWheelComboBox()
        self.target_label = QLabel("Plot:")
        for key in self._keys:
            target = self._controller.target(key)
            self.target_combo.addItem(target.label if target else key, key)
        target_row = QHBoxLayout()
        target_row.setContentsMargins(0, 0, 0, 0)
        target_row.setSpacing(6)
        target_row.addWidget(self.target_label)
        target_row.addWidget(self.target_combo, 1)
        if len(self._keys) <= 1:
            self.target_label.setVisible(False)
            self.target_combo.setVisible(False)
        root.addLayout(target_row)

        hint = QLabel(
            "Manual limits are in data units. Log scales ignore "
            "non-positive values. Equal-aspect locking keeps X and Y at "
            "the same visual scale without freezing ranges."
        )
        hint.setObjectName("plotSettingsHint")
        hint.setWordWrap(True)
        root.addWidget(hint)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(5)
        grid.setColumnStretch(1, 1)

        self.x_scale = NoWheelComboBox()
        self.y_scale = NoWheelComboBox()
        for combo in (self.x_scale, self.y_scale):
            combo.addItem("Linear", False)
            combo.addItem("Log\u2081\u2080", True)

        self.x_auto = QCheckBox("Auto")
        self.y_auto = QCheckBox("Auto")
        self.equal_aspect = QCheckBox("Lock X/Y (equal aspect)")
        self.equal_aspect.setToolTip(
            "Keep equal data scaling on both axes. This does not freeze "
            "the visible ranges or disable pan/zoom."
        )

        self.x_min = self._range_edit()
        self.x_max = self._range_edit()
        self.y_min = self._range_edit()
        self.y_max = self._range_edit()

        def range_row(lo_edit, hi_edit):
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(4)
            row.addWidget(lo_edit, 1)
            row.addWidget(QLabel("to"))
            row.addWidget(hi_edit, 1)
            return row

        grid.addWidget(QLabel("X scale"), 0, 0)
        grid.addWidget(self.x_scale, 0, 1)
        grid.addWidget(self.x_auto, 0, 2)
        grid.addWidget(QLabel("X range"), 1, 0)
        grid.addLayout(range_row(self.x_min, self.x_max), 1, 1, 1, 2)
        grid.addWidget(QLabel("Y scale"), 2, 0)
        grid.addWidget(self.y_scale, 2, 1)
        grid.addWidget(self.y_auto, 2, 2)
        grid.addWidget(QLabel("Y range"), 3, 0)
        grid.addLayout(range_row(self.y_min, self.y_max), 3, 1, 1, 2)
        grid.addWidget(self.equal_aspect, 4, 0, 1, 3)
        root.addLayout(grid)

        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.HLine)
        divider.setFrameShadow(QFrame.Shadow.Sunken)
        root.addWidget(divider)

        style_grid = QGridLayout()
        style_grid.setContentsMargins(0, 0, 0, 0)
        style_grid.setHorizontalSpacing(6)
        style_grid.setVerticalSpacing(5)
        style_grid.setColumnStretch(1, 1)

        self.tick_width = QDoubleSpinBox()
        self.tick_width.setRange(0.5, 8.0)
        self.tick_width.setSingleStep(0.25)
        self.tick_width.setDecimals(2)
        self.tick_length = QDoubleSpinBox()
        self.tick_length.setRange(0.0, 20.0)
        self.tick_length.setSingleStep(1.0)
        self.tick_length.setDecimals(0)
        self.tick_font_size = QDoubleSpinBox()
        self.tick_font_size.setRange(6.0, 24.0)
        self.tick_font_size.setSingleStep(0.5)
        self.tick_font_size.setDecimals(1)
        self.trace_width = QDoubleSpinBox()
        self.trace_width.setRange(1.0, 10.0)
        self.trace_width.setSingleStep(0.25)
        self.trace_width.setDecimals(2)
        self.marker_size = QDoubleSpinBox()
        self.marker_size.setRange(0.0, 16.0)
        self.marker_size.setSingleStep(0.5)
        self.marker_size.setDecimals(1)

        style_grid.addWidget(QLabel("Tick width"), 0, 0)
        style_grid.addWidget(self.tick_width, 0, 1)
        style_grid.addWidget(QLabel("Tick length"), 1, 0)
        style_grid.addWidget(self.tick_length, 1, 1)
        style_grid.addWidget(QLabel("Tick label size"), 2, 0)
        style_grid.addWidget(self.tick_font_size, 2, 1)
        root.addLayout(style_grid)

        trace_divider = QFrame()
        trace_divider.setFrameShape(QFrame.Shape.HLine)
        trace_divider.setFrameShadow(QFrame.Shadow.Sunken)
        root.addWidget(trace_divider)

        trace_grid = QGridLayout()
        trace_grid.setContentsMargins(0, 0, 0, 0)
        trace_grid.setHorizontalSpacing(6)
        trace_grid.setVerticalSpacing(5)
        trace_grid.setColumnStretch(1, 1)
        trace_grid.addWidget(QLabel("Trace width"), 0, 0)
        trace_grid.addWidget(self.trace_width, 0, 1)
        trace_grid.addWidget(QLabel("Marker size"), 1, 0)
        trace_grid.addWidget(self.marker_size, 1, 1)
        root.addLayout(trace_grid)

        self.message_label = QLabel("")
        self.message_label.setObjectName("plotSettingsError")
        self.message_label.setWordWrap(True)
        root.addWidget(self.message_label)

        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.setSpacing(6)
        self.reset_button = QPushButton("Reset defaults")
        self.close_button = QPushButton("Close")
        self.close_button.setDefault(True)
        buttons.addWidget(self.reset_button)
        buttons.addStretch(1)
        buttons.addWidget(self.close_button)
        root.addLayout(buttons)

        self.target_combo.currentIndexChanged.connect(
            self._on_target_changed
        )
        self.x_scale.currentIndexChanged.connect(
            lambda _index: self._on_scale_changed("x")
        )
        self.y_scale.currentIndexChanged.connect(
            lambda _index: self._on_scale_changed("y")
        )
        self.x_auto.toggled.connect(
            lambda checked: self._on_auto_toggled("x", checked)
        )
        self.y_auto.toggled.connect(
            lambda checked: self._on_auto_toggled("y", checked)
        )
        self.equal_aspect.toggled.connect(
            self._on_equal_aspect_toggled
        )
        self.x_min.editingFinished.connect(
            lambda: self._on_range_finished("x")
        )
        self.x_max.editingFinished.connect(
            lambda: self._on_range_finished("x")
        )
        self.y_min.editingFinished.connect(
            lambda: self._on_range_finished("y")
        )
        self.y_max.editingFinished.connect(
            lambda: self._on_range_finished("y")
        )
        self.tick_width.valueChanged.connect(self._on_tick_changed)
        self.tick_length.valueChanged.connect(self._on_tick_changed)
        self.tick_font_size.valueChanged.connect(self._on_tick_changed)
        self.trace_width.valueChanged.connect(self._on_trace_style_changed)
        self.marker_size.valueChanged.connect(self._on_trace_style_changed)
        self.reset_button.clicked.connect(self._reset_defaults)
        self.close_button.clicked.connect(self.close)

    @staticmethod
    def _range_edit() -> QLineEdit:
        edit = QLineEdit()
        edit.setAlignment(Qt.AlignmentFlag.AlignRight)
        edit.setPlaceholderText("auto")
        edit.setMinimumWidth(68)
        return edit

    def _format_range_number(self, value: float) -> str:
        return self._controller.number_formatter(value)

    def _set_range_text(self, edit: QLineEdit, text: str) -> None:
        edit.setText(text)
        self._range_snapshots[edit] = text

    # ---- state <-> widgets --------------------------------------------
    def _target(self):
        return self._controller.target(self._current_key)

    def _state(self) -> PlotSettingsState:
        return self._controller.state(self._current_key)

    def _refresh_range_fields(self):
        target = self._target()
        state = self._state()
        if target is None:
            return
        try:
            xr, yr = visible_range(target.plot, state)
        except Exception:
            return
        if state.x_auto:
            self._set_range_text(
                self.x_min, self._format_range_number(xr[0])
            )
            self._set_range_text(
                self.x_max, self._format_range_number(xr[1])
            )
        if state.y_auto:
            self._set_range_text(
                self.y_min, self._format_range_number(yr[0])
            )
            self._set_range_text(
                self.y_max, self._format_range_number(yr[1])
            )

    def _load_from_state(self, *, refresh_ranges: bool = True):
        target = self._target()
        if target is None:
            return
        state = self._state()
        was_loading = self._loading
        self._loading = True
        try:
            idx = self.target_combo.findData(self._current_key)
            if idx >= 0 and self.target_combo.currentIndex() != idx:
                self.target_combo.setCurrentIndex(idx)
            self.x_scale.setCurrentIndex(1 if state.x_log else 0)
            self.y_scale.setCurrentIndex(1 if state.y_log else 0)
            self.x_auto.setChecked(bool(state.x_auto))
            self.y_auto.setChecked(bool(state.y_auto))
            if state.equal_aspect is None:
                try:
                    aspect_locked = bool(
                        target.plot.vb.state.get("aspectLocked", False)
                    )
                except Exception:
                    aspect_locked = False
            else:
                aspect_locked = bool(state.equal_aspect)
            self.equal_aspect.setChecked(aspect_locked)
            self.x_min.setEnabled(not state.x_auto)
            self.x_max.setEnabled(not state.x_auto)
            self.y_min.setEnabled(not state.y_auto)
            self.y_max.setEnabled(not state.y_auto)
            if state.x_auto:
                if state.x_min is not None and state.x_max is not None and not refresh_ranges:
                    self._set_range_text(
                        self.x_min,
                        self._format_range_number(state.x_min),
                    )
                    self._set_range_text(
                        self.x_max,
                        self._format_range_number(state.x_max),
                    )
            else:
                self._set_range_text(
                    self.x_min,
                    self._format_range_number(state.x_min or 0.0),
                )
                self._set_range_text(
                    self.x_max,
                    self._format_range_number(state.x_max or 0.0),
                )
            if state.y_auto:
                if state.y_min is not None and state.y_max is not None and not refresh_ranges:
                    self._set_range_text(
                        self.y_min,
                        self._format_range_number(state.y_min),
                    )
                    self._set_range_text(
                        self.y_max,
                        self._format_range_number(state.y_max),
                    )
            else:
                self._set_range_text(
                    self.y_min,
                    self._format_range_number(state.y_min or 0.0),
                )
                self._set_range_text(
                    self.y_max,
                    self._format_range_number(state.y_max or 0.0),
                )
            if refresh_ranges:
                self._refresh_range_fields()
            self.tick_width.setValue(float(state.tick_width))
            self.tick_length.setValue(float(state.tick_length))
            self.tick_font_size.setValue(float(state.tick_font_size))
            self.trace_width.setValue(float(state.trace_width))
            self.marker_size.setValue(float(state.marker_size))
        finally:
            self._loading = was_loading
        self._show_data_warning()

    def _range_value(self, axis: str, bound: str, edit: QLineEdit) -> float:
        text = edit.text().strip()
        if text and text == self._range_snapshots.get(edit):
            exact = getattr(self._state(), f"{axis}_{bound}")
            if exact is not None:
                return float(exact)
        return float(text)

    def _parse_pair(self, axis: str):
        lo_edit = self.x_min if axis == "x" else self.y_min
        hi_edit = self.x_max if axis == "x" else self.y_max
        label = "X" if axis == "x" else "Y"
        try:
            lo = self._range_value(axis, "min", lo_edit)
            hi = self._range_value(axis, "max", hi_edit)
        except ValueError:
            return None, None, f"{label} range needs two numbers."
        if not (math.isfinite(lo) and math.isfinite(hi)):
            return None, None, f"{label} range values must be finite."
        if not lo < hi:
            return None, None, f"{label} minimum must be less than maximum."
        is_log = bool(getattr(self._state(), f"{axis}_log"))
        if is_log and lo <= 0.0:
            return (
                None, None,
                f"{label} range must be positive on a log scale.",
            )
        return lo, hi, ""

    def _show_data_warning(self):
        state = self._state()
        target = self._target()
        if target is None:
            return
        warnings = []
        try:
            items = target.plot.listDataItems()
        except Exception:
            items = []
        for item in items:
            x_data, y_data = raw_item_data(item)
            if x_data is None or y_data is None:
                continue
            xs = np.asarray(x_data, dtype=float)
            ys = np.asarray(y_data, dtype=float)
            if state.x_log and np.isfinite(xs).any() and (xs <= 0).any():
                warnings.append("non-positive X values are ignored")
            if state.y_log and np.isfinite(ys).any() and (ys <= 0).any():
                warnings.append("non-positive Y values are ignored")
        if warnings:
            # Preserve the order and avoid duplicate phrases.
            text = "Log scale: " + "; ".join(dict.fromkeys(warnings)) + "."
            self.message_label.setText(text)
        else:
            self.message_label.setText("")

    # ---- handlers ------------------------------------------------------
    def _on_target_changed(self, _index):
        if self._loading:
            return
        key = self.target_combo.currentData()
        if not key:
            return
        self._current_key = str(key)
        self._load_from_state(refresh_ranges=True)

    def _on_scale_changed(self, axis: str):
        if self._loading:
            return
        state = self._state()
        combo = self.x_scale if axis == "x" else self.y_scale
        new_log = bool(combo.currentData())
        old_log = bool(getattr(state, f"{axis}_log"))
        if new_log == old_log:
            return
        auto = bool(getattr(state, f"{axis}_auto"))
        if new_log and not auto:
            lo, hi, error = self._parse_pair(axis)
            if error:
                self._loading = True
                try:
                    combo.setCurrentIndex(1 if old_log else 0)
                finally:
                    self._loading = False
                self.message_label.setText(error)
                return
        if self._controller.update_state(
            self._current_key, **{f"{axis}_log": new_log}
        ):
            self._load_from_state(refresh_ranges=True)

    def _on_equal_aspect_toggled(self, checked: bool):
        if self._loading:
            return
        if self._controller.update_state(
            self._current_key, equal_aspect=bool(checked)
        ):
            self._load_from_state(refresh_ranges=True)

    def _on_auto_toggled(self, axis: str, checked: bool):
        if self._loading:
            return
        state = self._state()
        target = self._target()
        key = f"{axis}_auto"
        if bool(getattr(state, key)) == bool(checked):
            return
        if checked:
            self._controller.update_state(self._current_key, **{key: True})
            self._load_from_state(refresh_ranges=True)
            return
        # Turning Auto off starts from the currently visible data range.
        try:
            xr, yr = visible_range(target.plot, state)
            lo, hi = xr if axis == "x" else yr
        except Exception:
            lo, hi, error = self._parse_pair(axis)
            if error:
                self._load_from_state(refresh_ranges=False)
                self.message_label.setText(error)
                return
        self._controller.update_state(
            self._current_key,
            **{
                key: False,
                f"{axis}_min": float(lo),
                f"{axis}_max": float(hi),
            },
        )
        self._load_from_state(refresh_ranges=False)

    def _on_range_finished(self, axis: str):
        if self._loading:
            return
        state = self._state()
        if bool(getattr(state, f"{axis}_auto")):
            return
        lo_edit = self.x_min if axis == "x" else self.y_min
        hi_edit = self.x_max if axis == "x" else self.y_max
        if (
            lo_edit.text().strip()
            == self._range_snapshots.get(lo_edit)
            and hi_edit.text().strip()
            == self._range_snapshots.get(hi_edit)
        ):
            return
        lo, hi, error = self._parse_pair(axis)
        if error:
            self.message_label.setText(error)
            return
        changed = self._controller.update_state(
            self._current_key,
            **{
                f"{axis}_min": float(lo),
                f"{axis}_max": float(hi),
            },
        )
        self._load_from_state(refresh_ranges=False)
        if not changed:
            self._show_data_warning()

    def _on_tick_changed(self, *_args):
        if self._loading:
            return
        self._controller.update_state(
            self._current_key,
            tick_width=float(self.tick_width.value()),
            tick_length=float(self.tick_length.value()),
            tick_font_size=float(self.tick_font_size.value()),
        )
        self._show_data_warning()

    def _on_trace_style_changed(self, *_args):
        if self._loading:
            return
        self._controller.update_state(
            self._current_key,
            trace_width=float(self.trace_width.value()),
            marker_size=float(self.marker_size.value()),
        )
        self._show_data_warning()

    def _reset_defaults(self):
        self._controller.reset_state(self._current_key)
        self._load_from_state(refresh_ranges=True)
        self.message_label.setText("Defaults restored.")

    def refresh(self):
        """Reload widget values from the current state and view range."""
        self._load_from_state(refresh_ranges=True)
