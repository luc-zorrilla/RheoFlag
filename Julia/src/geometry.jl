"""Initial conditions and geometry maps (`X_Np2 <-> X_3N`)."""

# ---------------------------------------------------------------------------
# Initial conditions (X_Np2 = [x0, y0, alpha_1, ..., alpha_N])
# ---------------------------------------------------------------------------

StraightLine(N::Integer) = zeros(Float64, N + 2)

function Bend(N::Integer; k::Integer = 2, phi::Real = pi / 4)
    X = zeros(Float64, N + 2)
    # Python uses 0-based X_0[k] = phi, where k=2 is alpha_0 (Julia index 3).
    X[k + 1] = phi
    return X
end

ProximalBend(N::Integer) = Bend(N; k = 2, phi = pi / 4)
SecondBend(N::Integer) = Bend(N; k = 3, phi = pi / 1024)

"""Return an initial state. Supported names: `Straight`, `Proximal bend`."""
function initial_state(N::Integer, kind::AbstractString = "Proximal bend")
    if kind == "Straight"
        return StraightLine(N)
    elseif kind == "Proximal bend" || kind == "ProximalBend"
        return ProximalBend(N)
    elseif kind == "Second bend" || kind == "SecondBend"
        return SecondBend(N)
    end
    throw(ArgumentError("Unknown initial condition: $kind"))
end

# ---------------------------------------------------------------------------
# X_Np2 -> X_3N helpers
# ---------------------------------------------------------------------------

"""Return the absolute angle of segment `k` (1-based), i.e. sum of alpha_1..alpha_k."""
function Theta(X::AbstractVector, k::Integer)
    N = length(X) - 2
    (1 <= k <= N) || throw(BoundsError(X, k))
    return sum(@view X[3:(k + 2)])
end

"""Return the non-dimensional position of node `i` (i segments from the base)."""
function X2(X::AbstractVector, i::Integer)
    N = length(X) - 2
    (0 <= i <= N) || throw(BoundsError(X, i))
    px = X[1]
    py = X[2]
    theta = zero(eltype(X))
    # Python adds cosine of Theta(X, k) for k = 0 .. i-1, which is theta_1..theta_i.
    for k in 1:i
        theta += X[2 + k]
        px += cos(theta)
        py += sin(theta)
    end
    return [px, py]
end

"""
Convert `X_Np2` (length N+2) to the `X_3N = [x_1..x_N, y_1..y_N, theta_1..theta_N]`
layout used by the operators. Element type is preserved.
"""
function X3N(X::AbstractVector{T}) where {T}
    N = length(X) - 2
    N >= 1 || throw(ArgumentError("State must contain at least one segment."))
    X3 = zeros(T, 3 * N)
    theta = zero(T)
    px = X[1]
    py = X[2]
    for i in 1:N
        theta += X[2 + i]
        X3[i] = px
        X3[N + i] = py
        X3[2 * N + i] = theta
        px += cos(theta)
        py += sin(theta)
    end
    return X3
end

"""Convert `X_3N` back to `X_Np2`."""
function XNp2(X3::AbstractMatrix)
    N = size(X3, 1) ÷ 3
    T = eltype(X3)
    X = zeros(T, N + 2)
    X[1] = X3[1]
    X[2] = X3[N + 1]
    X[3] = X3[2 * N + 1]
    for i in 2:N
        X[2 + i] = X3[2 * N + i] - X3[2 * N + i - 1]
    end
    return X
end

XNp2(X3::AbstractVector) = XNp2(reshape(X3, :, 1))

# Convenience accessors for packed geometry.
x_coords(X3::AbstractVector) = @view X3[1:(length(X3) ÷ 3)]
y_coords(X3::AbstractVector) = let N = length(X3) ÷ 3; @view X3[(N + 1):(2 * N)] end
theta_coords(X3::AbstractVector) = let N = length(X3) ÷ 3; @view X3[(2 * N + 1):(3 * N)] end

# ---------------------------------------------------------------------------
# Trace geometry
# ---------------------------------------------------------------------------

"""
Convert states of shape `(N + 2, n_t)` into centerline nodes `(n_t, N + 1, 2)`
and absolute segment angles `(n_t, N)`.
"""
function states_to_geometry(states::AbstractMatrix{<:Real}, N::Integer)
    n_t = size(states, 2)
    size(states, 1) == N + 2 || throw(DimensionMismatch(
        "states must have N+2=$(N + 2) rows, got $(size(states, 1))."))
    base = states[1:2, :]
    angles = cumsum(states[3:end, :], dims = 1)  # (N, n_t)

    nodes = Array{Float64,3}(undef, n_t, N + 1, 2)
    theta = Matrix{Float64}(undef, n_t, N)
    for t in 1:n_t
        px = Float64(base[1, t])
        py = Float64(base[2, t])
        nodes[t, 1, 1] = px
        nodes[t, 1, 2] = py
        for s in 1:N
            a = Float64(angles[s, t])
            theta[t, s] = a
            px += cos(a)
            py += sin(a)
            nodes[t, s + 1, 1] = px
            nodes[t, s + 1, 2] = py
        end
    end
    return nodes, theta
end
