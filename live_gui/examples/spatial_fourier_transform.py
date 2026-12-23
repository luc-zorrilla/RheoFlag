"""Example transformation script: spatial Fourier transform of the centerline.

This works for both dynamic trajectories and static equilibrium snapshots.
For each frame the complex centerline z(s) = x(s) + i y(s) is centered and
Fourier transformed along the node index. The spectrum of the final frame
(which is the only frame of a static run) is returned for plotting.
"""

import numpy as np


def transform(trace):
    nodes = np.asarray(trace.nodes, dtype=float)
    x = nodes[..., 0]
    y = nodes[..., 1]
    z = (x - x.mean(axis=1, keepdims=True)) + 1j * (
        y - y.mean(axis=1, keepdims=True)
    )
    n_modes = z.shape[1]
    spectrum = np.fft.fftshift(np.fft.fft(z, axis=1), axes=1)
    amplitudes = np.abs(spectrum)
    modes = np.arange(-(n_modes // 2), n_modes - n_modes // 2, dtype=float)
    final_spectrum = amplitudes[-1]
    frame_label = "static snapshot" if trace.static else "final frame"
    return {
        "title": f"**Spatial Fourier transform** ({frame_label})",
        "xlabel": r"mode $k$",
        "ylabel": r"$|\hat{z}_k|$",
        "series": [
            {
                "label": r"$|\hat{z}_k|$",
                "x": modes,
                "y": final_spectrum,
                "color": "#5ed6e6",
            }
        ],
    }
