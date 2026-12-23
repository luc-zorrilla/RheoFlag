"""Compressed representations of simulated filament trajectories."""

import numpy as np


def tip_data(trace):
    """Tip position, tip angle, end-to-end distance and tip trajectory."""
    tip = trace.nodes[:, -1, :]
    tip_angle = trace.theta[:, -1]
    end_to_end = np.linalg.norm(tip - trace.nodes[:, 0, :], axis=1)
    return {
        "tip_xy": tip,
        "tip_angle": tip_angle,
        "end_to_end": end_to_end,
    }


def fit_pca(nodes: np.ndarray, n_modes: int = 3):
    """PCA/POD of centerline snapshots, shape (n_t, n_nodes, 2)."""
    if nodes.shape[0] < 2:
        return None

    flat = nodes.reshape(nodes.shape[0], -1)
    mean = flat.mean(axis=0)
    centered = flat - mean

    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    energy = singular_values ** 2
    total = float(energy.sum())
    ratios = energy / total if total > 0 else np.zeros_like(energy)

    k = max(1, min(int(n_modes), vt.shape[0]))
    scores = centered @ vt[:k].T
    modes = vt[:k].reshape((k,) + nodes.shape[1:])
    return {
        "mean": mean.reshape(nodes.shape[1:]),
        "modes": modes,
        "ratios": ratios[:k],
        "scores": scores,
        "n_modes_available": k,
    }


def reconstruct_pca_frame(pca: dict, frame_idx: int, k: int):
    k = min(max(1, int(k)), pca["n_modes_available"])
    return pca["mean"] + np.tensordot(
        pca["scores"][frame_idx, :k],
        pca["modes"][:k],
        axes=1,
    )


def spatial_fourier(nodes: np.ndarray) -> dict:
    """Spatial Fourier transform of the complex centerline signal.

    For every frame the complex centerline z(s) = x(s) + i y(s) is centered
    by subtracting its mean and transformed along the node index. This works
    for both a single (static) snapshot and a full dynamic trajectory.

    Returns mode indices ``k`` and spectral amplitudes ``|Z_k|`` with shape
    ``(n_t, n_modes)``.
    """
    arr = np.asarray(nodes, dtype=float)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3 or arr.shape[-1] != 2:
        raise ValueError("nodes must have shape (n_t, n_nodes, 2) or (n_nodes, 2).")

    x = arr[..., 0]
    y = arr[..., 1]
    z = (x - x.mean(axis=1, keepdims=True)) + 1j * (
        y - y.mean(axis=1, keepdims=True)
    )
    n_modes = z.shape[1]
    spectrum = np.fft.fftshift(np.fft.fft(z, axis=1), axes=1)
    amplitudes = np.abs(spectrum)
    modes = np.arange(-(n_modes // 2), n_modes - n_modes // 2, dtype=float)
    frequencies = modes / float(n_modes)
    return {
        "modes": modes,
        "frequencies": frequencies,
        "amplitudes": amplitudes,
        "spectrum": spectrum,
    }
