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


def fit_pca(nodes: np.ndarray, n_modes: int | None = None):
    """PCA/POD of centerline snapshots, shape (n_t, n_nodes, 2).

    The GUI numbers PCA modes from zero: mode 0 is the mean shape, mode 1 is
    PC1, mode n is pure PCn (mean excluded).  ``n_modes`` is the number of PCA
    components to keep; when ``None`` the full available rank is kept up to a
    memory-safe cap.
    """
    arr = np.asarray(nodes, dtype=float)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3 or arr.shape[-1] != 2 or arr.shape[0] < 2:
        return None

    n_t = arr.shape[0]
    flat = arr.reshape(n_t, -1)
    n_features = flat.shape[1]
    mean = flat.mean(axis=0)
    centered = flat - mean

    # Centering removes one degree of freedom, so at most n_t - 1 non-trivial
    # PCA components are available.
    rank_limit = max(1, min(n_t - 1, n_features))
    if n_modes is None:
        k = rank_limit
    else:
        k = max(1, min(int(n_modes), rank_limit))

    # Keep large traces from exploding SVD memory.  Small/medium traces get
    # the full rank so every available mode can be chosen.
    bytes_budget = 250_000_000
    max_modes = max(1, min(512, int(bytes_budget / max(1, 8 * (n_t + n_features)))))
    full_needed = int(centered.nbytes) <= 200_000_000 and rank_limit <= 512
    if n_modes is None:
        k = min(k, max_modes)
    else:
        k = min(k, max_modes)

    if full_needed:
        u, s, vt = np.linalg.svd(centered, full_matrices=False)
        s_all = s
        u = u[:, :k]
        s = s[:k]
        vt = vt[:k]
    else:
        from scipy.sparse.linalg import svds

        k_use = max(1, min(k, rank_limit - 1))
        try:
            u, s, vt = svds(centered, k=k_use)
            order = np.argsort(s)[::-1]
            u = u[:, order]
            s = s[order]
            vt = vt[order]
            k = k_use
        except Exception:
            # Fallback to a direct SVD if iterative decomposition fails.
            u, s, vt = np.linalg.svd(centered, full_matrices=False)
            s_all = s
            u = u[:, :k]
            s = s[:k]
            vt = vt[:k]
        else:
            s_all = s
            full_needed = True

    energy = s ** 2
    total = float(np.sum(s_all ** 2)) if len(s_all) else 0.0
    ratios = energy / total if total > 0 else np.zeros_like(energy)

    scores = centered @ vt.T
    modes = vt.reshape((k,) + arr.shape[1:])
    return {
        "mean": mean.reshape(arr.shape[1:]),
        "modes": modes,
        "ratios": ratios[:k],
        "singular_values": s,
        "scores": scores,
        "n_modes_available": k,
    }


def pca_mode_shape(pca: dict, frame_idx: int, mode_number: int):
    """Shape for one GUI PCA mode.

    GUI mode 0 is the mean shape.  GUI mode n >= 1 is the pure individual PCA
    component shape ``score_n * mode_n`` with no mean added.
    """
    mode_number = int(mode_number)
    if mode_number < 0:
        raise ValueError("PCA mode numbers start at 0 (mean shape).")
    if mode_number == 0:
        return np.asarray(pca["mean"], dtype=float).copy()
    j = mode_number - 1
    n_available = int(pca["n_modes_available"])
    if j < 0 or j >= n_available:
        raise ValueError(
            f"PCA mode {mode_number} is unavailable "
            f"(available GUI modes: 0..{n_available})."
        )
    score = float(pca["scores"][frame_idx, j])
    return score * np.asarray(pca["modes"][j], dtype=float)


def reconstruct_pca_frame(pca: dict, frame_idx: int, k: int):
    """Backwards-compatible wrapper for :func:`pca_mode_shape`."""
    return pca_mode_shape(pca, frame_idx, k)


def spatial_fourier(nodes: np.ndarray) -> dict:
    """Spatial Fourier transform of the complex centerline signal.

    For every frame the complex centerline z(s) = x(s) + i y(s) is centered
    by subtracting its mean and transformed along the node index. This works
    for both a single (static) snapshot and a full dynamic trajectory.

    Returns mode indices ``k``, spectral amplitudes ``|Z_k|`` and wrapped
    phases ``arg(Z_k)`` in the principal interval ``[-pi, pi]``, each with
    shape ``(n_t, n_modes)``.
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
    phases = np.angle(spectrum)
    modes = np.arange(-(n_modes // 2), n_modes - n_modes // 2, dtype=float)
    frequencies = modes / float(n_modes)
    return {
        "modes": modes,
        "frequencies": frequencies,
        "amplitudes": amplitudes,
        "phases": phases,
        "spectrum": spectrum,
    }
