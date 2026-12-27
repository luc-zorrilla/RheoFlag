"""Align plot-area edges across stacked/shared-axis pyqtgraph plots.

PyQtGraph sizes a plot's left/right axis column from the widest tick label and
the axis label.  Stacked subplots or rows with shared x semantics therefore get
different plot-area widths unless those axis columns are equalised.  This module
keeps the calculation small and reusable by the inverse shell and model views.
"""

from __future__ import annotations

import math

from PySide6.QtGui import QImage, QPainter


def _refresh_axis_tick_metrics(axis) -> None:
    """Refresh ``axis.textWidth`` for the axis' current range and style.

    PyQtGraph normally updates the maximum tick-label width only while
    painting.  Offscreen widgets (and range/style updates before the next
    paint) can therefore expose stale metrics, so generate the draw specs once
    without changing the axis' configured fixed width.
    """
    try:
        if not axis.isVisible():
            return
        geometry = axis.geometry()
        if geometry.width() <= 0 or geometry.height() <= 0:
            return
        image = QImage(1, 1, QImage.Format.Format_ARGB32)
        painter = QPainter(image)
        try:
            axis.generateDrawSpecs(painter)
        finally:
            painter.end()
    except Exception:
        pass


def axis_natural_width(axis) -> int:
    """Return the unpinned width pyqtgraph would allocate to *axis*."""
    if axis is None:
        return 0
    try:
        if not axis.isVisible():
            return 0
        style = axis.style
        show_values = bool(style.get("showValues", True))
        if not show_values:
            width = 0.0
        elif style.get("autoExpandTextSpace", True):
            width = float(axis.textWidth)
        else:
            width = float(style.get("tickTextWidth", 0.0))
        if show_values:
            offset = style.get("tickTextOffset", (0, 0))
            width += float(offset[0]) if offset else 0.0
        width += max(0.0, float(style.get("tickLength", 0.0)))
        label = getattr(axis, "label", None)
        if label is not None and label.isVisible():
            width += float(label.boundingRect().height() * 0.8)
        return max(0, int(math.ceil(width)))
    except Exception:
        return 0


def align_plot_axes(plots, sides=("left",)) -> dict[str, int]:
    """Give every plot in *plots* the same axis-column widths.

    Only visible axes are resized; hidden axes are left alone.  The returned
    mapping records the common width chosen for each side.  Calling this again
    is cheap and lets range/style/resize changes recompute the shared width.
    """
    plots = [plot for plot in plots if plot is not None]
    result: dict[str, int] = {}
    if not plots:
        return result

    for side in sides:
        visible = []
        widths = []
        for plot in plots:
            try:
                axis = plot.getAxis(side)
            except Exception:
                axis = None
            if axis is None:
                continue
            try:
                visible_flag = bool(axis.isVisible())
            except Exception:
                visible_flag = False
            if not visible_flag:
                continue
            _refresh_axis_tick_metrics(axis)
            visible.append(axis)
            widths.append(axis_natural_width(axis))

        common = max(widths) if widths else 0
        for axis in visible:
            try:
                if common <= 0:
                    if getattr(axis, "fixedWidth", None) is not None:
                        axis.setWidth(None)
                    continue
                if getattr(axis, "fixedWidth", None) == common:
                    continue
                axis.setWidth(common)
            except Exception:
                pass
        result[str(side)] = int(common)
    return result


__all__ = ["align_plot_axes", "axis_natural_width"]
