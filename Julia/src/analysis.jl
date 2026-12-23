"""Compressed representations of simulated filament trajectories."""

using Statistics: mean

"""Tip position, tip angle and end-to-end distance for every frame."""
function tip_data(trace::SimulatedTrace)
    N = size(trace.states, 1) - 2
    n_t = length(trace.time)
    tip_xy = Matrix{Float64}(undef, n_t, 2)
    base_xy = Matrix{Float64}(undef, n_t, 2)
    for t in 1:n_t
        tip_xy[t, 1] = trace.nodes[t, N + 1, 1]
        tip_xy[t, 2] = trace.nodes[t, N + 1, 2]
        base_xy[t, 1] = trace.nodes[t, 1, 1]
        base_xy[t, 2] = trace.nodes[t, 1, 2]
    end
    end_to_end = [hypot(tip_xy[t, 1] - base_xy[t, 1],
                        tip_xy[t, 2] - base_xy[t, 2]) for t in 1:n_t]
    return (tip_xy = tip_xy,
            tip_angle = trace.theta[:, N],
            end_to_end = end_to_end)
end

"""
PCA/POD of centerline snapshots `nodes` with shape `(n_t, n_nodes, 2)`.

Returns `nothing` when fewer than two snapshots are available. The mode
ordering and energy ratios mirror `numpy.linalg.svd` in the Python version.
"""
function fit_pca(nodes::AbstractArray{<:Real,3}; n_modes::Integer = 3)
    n_t, n_nodes, dim = size(nodes)
    dim == 2 || throw(ArgumentError("nodes must have final dimension 2."))
    n_t >= 2 || return nothing

    flat = reshape(Float64.(nodes), n_t, n_nodes * 2)
    μ = mean(flat, dims = 1)
    centered = flat .- μ

    F = svd(centered; full = false)
    energy = F.S .^ 2
    total = sum(energy)
    ratios_all = total > 0 ? energy ./ total : zeros(Float64, length(energy))

    k = max(1, min(Int(n_modes), size(F.Vt, 1)))
    scores = centered * F.Vt[1:k, :]'
    modes = reshape(F.Vt[1:k, :], k, n_nodes, dim)
    return (mean = reshape(vec(μ), n_nodes, dim),
            modes = modes,
            ratios = ratios_all[1:k],
            scores = scores,
            n_modes_available = k)
end

"""Reconstruct frame `frame_idx` from the first `k` PCA modes."""
function reconstruct_pca_frame(pca, frame_idx::Integer, k::Integer)
    kk = min(max(1, Int(k)), pca.n_modes_available)
    out = copy(pca.mean)
    for m in 1:kk
        out .+= pca.scores[frame_idx, m] .* pca.modes[m, :, :]
    end
    return out
end

"""
Spatial Fourier transform of the complex centerline signal.

For every frame the complex centerline `z(s) = x(s) + i y(s)` is centered and
transformed along the node index, matching
`np.fft.fftshift(np.fft.fft(z, axis=1), axes=1)` (unnormalized DFT). Works for
one static snapshot or a full dynamic trajectory. The small node count
(`N + 1 <= 101` in the GUI) makes an explicit DFT both fast and dependency-free.

Returns `(modes, frequencies, amplitudes, spectrum)` where `amplitudes` has
shape `(n_t, n_modes)` and `spectrum` is complex with the same shape.
"""
function spatial_fourier(nodes::AbstractArray{<:Real})
    arr = if ndims(nodes) == 2
        reshape(Float64.(nodes), 1, size(nodes, 1), size(nodes, 2))
    elseif ndims(nodes) == 3
        Float64.(nodes)
    else
        throw(ArgumentError("nodes must have shape (n_t, n_nodes, 2) or (n_nodes, 2)."))
    end
    size(arr, 3) == 2 || throw(ArgumentError("nodes must have final dimension 2."))

    n_t, n_nodes, _ = size(arr)
    x = arr[:, :, 1]
    y = arr[:, :, 2]
    xc = x .- mean(x, dims = 2)
    yc = y .- mean(y, dims = 2)
    z = complex.(xc, yc)  # (n_t, n_nodes)

    half = n_nodes ÷ 2
    modes = collect(Float64, (-half):(n_nodes - 1 - half))
    frequencies = modes ./ n_nodes

    spectrum = zeros(ComplexF64, n_t, n_nodes)
    for t in 1:n_t
        for (mi, mode) in enumerate(modes)
            q = mod(round(Int, mode), n_nodes)
            s = zero(ComplexF64)
            for j in 1:n_nodes
                s += z[t, j] * cis(-2pi * q * (j - 1) / n_nodes)
            end
            spectrum[t, mi] = s
        end
    end
    return (modes = modes,
            frequencies = frequencies,
            amplitudes = abs.(spectrum),
            spectrum = spectrum)
end
