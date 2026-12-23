"""Hydrodynamic drag, geometry and dissipation operators.

All functions are direct, allocation-light ports of `ViscoElasticFilament_Models.py`.
Segment indices are 1-based (Python index `k` corresponds to Julia `k + 1`).
"""

# ---------------------------------------------------------------------------
# Fluid drag (resistive force theory)
# ---------------------------------------------------------------------------

function Eta(mu, r, L; h = -1.0)
    if h < 0
        return 2 * pi * mu / (log(L / r) - 0.807)
    else
        return 2 * pi * mu / log(2 * h / r)
    end
end

function Xi(mu, r, L; h = -1.0)
    if h < 0
        return 4 * pi * mu / (log(L / r) + 0.193)
    else
        return 2 * Eta(mu, r, L; h = h)
    end
end

"""
Return the 3x5 RFT drag matrix `G(theta, gamma)`.

Columns 1:3 multiply `(x_dot, y_dot, theta_dot)`; columns 4:5 are the external
flow contributions (first moment terms).
"""
function GG(theta::Real, gamma::Real)
    T = promote_type(typeof(theta), typeof(gamma), Float64)
    G = zeros(T, 3, 5)
    c = cos(theta)
    s = sin(theta)
    G[1, 1] = (gamma - 1) * c * s
    G[2, 2] = -G[1, 1]
    G[1, 2] = -s^2 - gamma * c^2
    G[2, 1] = c^2 + gamma * s^2
    G[1, 3] = -gamma * c / 2
    G[3, 2] = G[1, 3]
    G[2, 3] = -gamma * s / 2
    G[3, 1] = -G[2, 3]
    G[3, 3] = -gamma / 3
    G[3, 4] = -gamma * s
    G[3, 5] = gamma * c
    return G
end

"""
Shape-dependent transfer matrix from `X_Np2_dot` to `X_3N_dot`.

`Q` has size `(3N, N + 2)` and satisfies `X_3N_dot = Q * X_Np2_dot`.
"""
function QQ(X3N::AbstractVector)
    N = length(X3N) ÷ 3
    T = promote_type(eltype(X3N), Float64)
    Q = zeros(T, 3 * N, N + 2)
    Qx = zeros(T, N, N)
    Qy = zeros(T, N, N)
    for i in 2:N
        theta_im1 = X3N[2 * N + i - 1]
        s = sin(theta_im1)
        c = cos(theta_im1)
        for k in 1:(i - 1)
            Qx[i, k] = Qx[i - 1, k] - s
            Qy[i, k] = Qy[i - 1, k] + c
        end
    end
    for i in 1:N
        Q[i, 1] = one(T)
        Q[N + i, 2] = one(T)
        for k in 1:i
            Q[2 * N + i, 2 + k] = one(T)
        end
    end
    Q[1:N, 3:(N + 2)] .= Qx
    Q[(N + 1):(2 * N), 3:(N + 2)] .= Qy
    return Q
end

"""Block operator `G(theta_k, gamma)` placed on segment `k` of `X_3N_dot`."""
function UU(X3N::AbstractVector, k::Integer, gamma::Real)
    N = length(X3N) ÷ 3
    (1 <= k <= N) || throw(BoundsError(X3N, k))
    T = promote_type(eltype(X3N), typeof(gamma), Float64)
    theta_k = X3N[2 * N + k]
    G = GG(theta_k, gamma)
    U = zeros(T, 3, 3 * N)
    U[:, k] = @view G[:, 1]
    U[:, N + k] = @view G[:, 2]
    U[:, 2 * N + k] = @view G[:, 3]
    return U
end

"""Return `[x_k - x_i, y_k - y_i, 1]` as a length-3 column vector."""
function DD(X3N::AbstractVector, k::Integer, i::Integer)
    N = length(X3N) ÷ 3
    T = promote_type(eltype(X3N), Float64)
    return T[X3N[k] - X3N[i], X3N[N + k] - X3N[N + i], one(T)]
end

"""
Transfer matrix `A(X_3N)` such that `A * Q * X_Np2_dot = B`.

The full `AA` is kept for validation; the right-hand side builds the same
matrix directly without constructing `UU` blocks.
"""
function AA(X3N::AbstractVector, gamma::Real)
    N = length(X3N) ÷ 3
    T = promote_type(eltype(X3N), typeof(gamma), Float64)
    A = zeros(T, N + 2, 3 * N)
    A[1, 1] = 1
    A[2, N + 1] = 1
    for j in 1:N
        row = j + 2
        for i in j:N
            A[row, :] .+= vec(DD(X3N, i, j)' * UU(X3N, i, gamma))
        end
    end
    return A
end

# ---------------------------------------------------------------------------
# Internal dissipation matrices
# ---------------------------------------------------------------------------

"""
Bending dashpot matrix. When `length(taus_b) == N - 1`, the diagonal is
`diag(0, 0, 0, taus_b...)`; otherwise zero.
"""
function ADB(taus_b::AbstractVector, N::Integer)
    T = promote_type(eltype(taus_b), Float64)
    A_DB = zeros(T, N + 2, N + 2)
    if length(taus_b) == N - 1
        for i in 1:(N - 1)
            A_DB[3 + i, 3 + i] = taus_b[i]
        end
    end
    return A_DB
end

"""Shear dissipation matrix `A_DS` applied to `X_3N_dot` (not `X_Np2_dot`)."""
function ADS(N::Integer)
    A_DS = zeros(Float64, N + 2, 3 * N)
    for i in 1:N
        for j in i:N
            A_DS[2 + i, 2 * N + j] = 1.0
        end
    end
    for i in 1:N
        A_DS[2 + i, 2 * N + 1] = -N + (i - 1)
    end
    return A_DS
end
