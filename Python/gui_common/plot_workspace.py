"""Shared plot range/autofit mechanics used by both application shells."""

from __future__ import annotations

import math
from dataclasses import replace

from .plot_settings import (
    PlotSettingsController,
    fallback_plot_range,
    padded_range,
    prune_all_nan_scatters,
    to_plot_range,
    visible_range,
)


class PlotWorkspace:
    """Range capture, restoration, fitting and A-button behaviour.

    Model-specific views remain responsible for deciding *what* bounds and
    aspect constraints a target has. This class owns the reusable mechanics.
    """

    def __init__(self, settings: PlotSettingsController):
        self.settings = settings

    # ---- range validation / capture -------------------------------------
    @staticmethod
    def valid_plot_range(rng, is_log: bool):
        if rng is None:
            return None
        try:
            lo, hi = float(rng[0]), float(rng[1])
        except (TypeError, ValueError, IndexError):
            return None
        if not (math.isfinite(lo) and math.isfinite(hi)) or not lo < hi:
            return None
        if is_log and (lo <= 0.0 or hi <= 0.0):
            return None
        return to_plot_range(lo, hi, is_log)

    def capture_target_range(self, key: str):
        target = self.settings.target(key)
        if target is None:
            return
        state = self.settings.state(key)
        try:
            xr, yr = visible_range(target.plot, state)
        except Exception:
            return
        if all(math.isfinite(v) for v in (*xr, *yr)):
            state.saved_x_range = (float(xr[0]), float(xr[1]))
            state.saved_y_range = (float(yr[0]), float(yr[1]))

    def capture_view_ranges(self, target_keys):
        for key in target_keys:
            if self.settings.target(key) is not None:
                self.capture_target_range(key)

    def restore_ranges(self, plot, state):
        """Restore saved/manual ranges without invoking a fit or autozoom."""
        vb = plot.vb
        xr = self.valid_plot_range(state.saved_x_range, state.x_log)
        yr = self.valid_plot_range(state.saved_y_range, state.y_log)
        if xr is not None and yr is not None:
            try:
                vb.disableAutoRange()
                vb.setRange(
                    xRange=xr, yRange=yr, padding=0.0,
                    update=True, disableAutoRange=True,
                )
            except Exception:
                pass
            return
        x_manual = None
        y_manual = None
        if not state.x_auto and state.x_min is not None and state.x_max is not None:
            x_manual = self.valid_plot_range(
                (state.x_min, state.x_max), state.x_log
            )
        if not state.y_auto and state.y_min is not None and state.y_max is not None:
            y_manual = self.valid_plot_range(
                (state.y_min, state.y_max), state.y_log
            )
        try:
            if x_manual is not None and y_manual is not None:
                vb.setRange(
                    xRange=x_manual, yRange=y_manual, padding=0.0,
                    update=True, disableAutoRange=True,
                )
            elif x_manual is not None:
                vb.enableAutoRange(x=False)
                vb.setRange(
                    xRange=x_manual, padding=0.0,
                    disableAutoRange=False,
                )
            elif y_manual is not None:
                vb.enableAutoRange(y=False)
                vb.setRange(
                    yRange=y_manual, padding=0.0,
                    disableAutoRange=False,
                )
        except Exception:
            pass

    # ---- fitting ---------------------------------------------------------
    def fit_target(
        self,
        key: str,
        state,
        *,
        bounds=None,
        geometry: bool = False,
        fixed_y=None,
        fallback_unit: bool = True,
        update_x: bool = True,
        update_y: bool = True,
    ) -> bool:
        """Fit one plot target, respecting manual limits and log scales.

        ``bounds`` is ``(x_lo, x_hi, y_lo, y_hi)`` in raw data units, or
        ``None`` when the generic fallback range should be used.
        """
        target = self.settings.target(key)
        if target is None:
            return False
        plot = target.plot
        vb = plot.vb

        has_bounds = bounds is not None
        if has_bounds:
            x_lo, x_hi, y_lo, y_hi = bounds
        elif fallback_unit:
            x_lo = x_hi = y_lo = y_hi = 0.0
        else:
            # No data for this secondary plot; keep whatever is visible.
            update_x = update_y = False
            x_lo = x_hi = y_lo = y_hi = 0.0
        if not update_x and not update_y:
            return False

        try:
            current = vb.viewRange()
            cur_x = (float(current[0][0]), float(current[0][1]))
            cur_y = (float(current[1][0]), float(current[1][1]))
        except Exception:
            cur_x = cur_y = (0.0, 1.0)

        # X range in plot coordinates.
        xr = cur_x
        if update_x:
            if not state.x_auto and state.x_min is not None and state.x_max is not None:
                xr = to_plot_range(
                    float(state.x_min), float(state.x_max), bool(state.x_log)
                )
            elif has_bounds:
                xr = padded_range(x_lo, x_hi, is_log=bool(state.x_log))
            elif fallback_unit:
                xr = fallback_plot_range()

        # Y range in plot coordinates.
        yr = cur_y
        if update_y:
            if not state.y_auto and state.y_min is not None and state.y_max is not None:
                yr = to_plot_range(
                    float(state.y_min), float(state.y_max), bool(state.y_log)
                )
            elif has_bounds and fixed_y is not None:
                yr = (float(fixed_y[0]), float(fixed_y[1]))
            elif has_bounds:
                yr = padded_range(y_lo, y_hi, is_log=bool(state.y_log))
            elif fallback_unit:
                yr = fallback_plot_range()

        # Equal-aspect geometry views: expand the shorter dimension so the
        # shape is not distorted. Only adjust free/automatic dimensions.
        if geometry and update_x and update_y:
            x_locked = (
                not state.x_auto and state.x_min is not None
                and state.x_max is not None
            )
            y_locked = (
                not state.y_auto and state.y_min is not None
                and state.y_max is not None
            )
            try:
                vw = float(vb.width())
                vh = float(vb.height())
            except Exception:
                vw = vh = 0.0
            x_span = xr[1] - xr[0]
            y_span = yr[1] - yr[0]
            if vw > 1.0 and vh > 1.0 and x_span > 0.0 and y_span > 0.0:
                px_aspect = vw / vh
                cx = 0.5 * (xr[0] + xr[1])
                cy = 0.5 * (yr[0] + yr[1])
                if x_span / y_span < px_aspect:
                    new_x = y_span * px_aspect
                    if not x_locked:
                        xr = (cx - 0.5 * new_x, cx + 0.5 * new_x)
                    elif not y_locked:
                        new_y = x_span / px_aspect
                        yr = (cy - 0.5 * new_y, cy + 0.5 * new_y)
                elif x_span / y_span > px_aspect:
                    new_y = x_span / px_aspect
                    if not y_locked:
                        yr = (cy - 0.5 * new_y, cy + 0.5 * new_y)
                    elif not x_locked:
                        new_x = y_span * px_aspect
                        xr = (cx - 0.5 * new_x, cx + 0.5 * new_x)

        if not (all(math.isfinite(v) for v in (*xr, *yr))
                and xr[0] < xr[1] and yr[0] < yr[1]):
            return False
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
        # View-range changes make PlotDataItems re-map their data; under log
        # mode non-positive values can briefly become an all-NaN scatter
        # dataset before the curves are refreshed below.
        prune_all_nan_scatters(plot)

        # Remember the actually visible data-unit ranges only for customised
        # views. Automatic/reset fits must not masquerade as saved custom
        # ranges (for example when a resize or A-button refit follows).
        if state.customized:
            try:
                actual_xr, actual_yr = visible_range(plot, state)
                if all(math.isfinite(v) for v in (*actual_xr, *actual_yr)):
                    state.saved_x_range = (
                        float(actual_xr[0]), float(actual_xr[1])
                    )
                    state.saved_y_range = (
                        float(actual_yr[0]), float(actual_yr[1])
                    )
            except Exception:
                try:
                    state.saved_x_range = (
                        (10.0 ** xr[0], 10.0 ** xr[1])
                        if state.x_log else (float(xr[0]), float(xr[1]))
                    )
                    state.saved_y_range = (
                        (10.0 ** yr[0], 10.0 ** yr[1])
                        if state.y_log else (float(yr[0]), float(yr[1]))
                    )
                except Exception:
                    pass
        else:
            state.saved_x_range = None
            state.saved_y_range = None
        return True

    # ---- A-button --------------------------------------------------------
    def autofit_from_button(self, key: str, fit_fn, *, on_changed=None) -> bool:
        """Reset manual/auto flags, run *fit_fn*, and emit ``changed``.

        ``fit_fn(key, state) -> bool`` performs the actual view fitting. It is
        supplied by the application because bounds and constraints are
        view-specific.
        """
        target = self.settings.target(key)
        if target is None:
            return False
        state = self.settings.state(key)
        old_state = replace(state)
        state.x_auto = True
        state.y_auto = True
        state.x_min = state.x_max = None
        state.y_min = state.y_max = None
        state.customized = False
        state.saved_x_range = None
        state.saved_y_range = None
        fitted = bool(fit_fn(key, state))
        if on_changed is not None:
            on_changed(key)
        changed_fields = frozenset({
            "x_auto", "y_auto", "x_min", "x_max", "y_min", "y_max",
            "customized", "saved_x_range", "saved_y_range",
        })
        new_state = replace(state)
        self.settings.changed.emit(
            key, old_state, new_state, changed_fields
        )
        dialog = self.settings.dialog
        if dialog is not None and dialog.isVisible():
            dialog.refresh()
        try:
            target.plot.autoBtn.hide()
        except Exception:
            pass
        return fitted
