"""Example custom initial-position script.

Define a function:

    initial_position(N) -> np.ndarray

It may return either:

  - centerline node coordinates with shape ``(N+1, 2)``, or
  - the model state vector ``X_0`` with shape ``(N+2,)``:
    ``[x_0, y_0, theta_1, ..., theta_N]`` where the segment angles are
    stored as relative increments.

The GUI converts node coordinates to the canonical state vector and stores
that full vector in presets.
"""

import numpy as np


def initial_position(N):
    """A gently curved initial centerline with N unit-length segments."""
    n = int(N)
    # Relative turning angles varying smoothly along the filament.
    s = (np.arange(n) + 0.5) / max(1, n)
    relative = 0.03 + 0.10 * np.sin(np.pi * s)
    absolute = np.cumsum(relative)
    steps = np.stack((np.cos(absolute), np.sin(absolute)), axis=-1)
    nodes = np.zeros((n + 1, 2), dtype=float)
    nodes[1:] = np.cumsum(steps, axis=0)
    return nodes
