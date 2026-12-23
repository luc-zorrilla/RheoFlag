"""Example custom compression script: select the filament tip.

A compression/transformation script must define a function:

    compress(trace) -> dict      (or transform(trace) -> dict)

`trace` has:
    trace.time   : shape (n_t,)        simulation times
    trace.nodes  : shape (n_t, N+1, 2) centerline node positions
    trace.theta  : shape (n_t, N)      segment angles
    trace.states : shape (N+2, n_t)    raw state variables
    trace.static : bool

The returned dict supports:
    title, xlabel, ylabel, x (optional common x-axis),
    series = [{"label": str, "y": array, "x": optional array,
               "color": optional colour}, ...]
"""

import numpy as np


def compress(trace):
    tip = trace.nodes[:, -1, :]
    return {
        "title": "**Custom compression:** filament tip position",
        "xlabel": r"$t$",
        "ylabel": r"tip position $(x, y)$",
        "x": trace.time,
        "series": [
            {"label": "tip $x$", "y": tip[:, 0], "color": "#6cb6ff"},
            {"label": "tip $y$", "y": tip[:, 1], "color": "#ffb86c"},
        ],
    }
