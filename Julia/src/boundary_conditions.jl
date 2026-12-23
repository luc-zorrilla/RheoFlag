"""Boundary conditions and forcing terms of the differential system."""

"""Distal boundary conditions at the free tip (`B_C`)."""
function BC_L(X3N::AbstractVector, n_L::NTuple{2,<:Real}, m_L::Real)
    N = length(X3N) ÷ 3
    T = promote_type(eltype(X3N), typeof(n_L[1]), typeof(n_L[2]), typeof(m_L), Float64)
    B = zeros(T, N + 2)
    x = @view X3N[1:N]
    y = @view X3N[(N + 1):(2 * N)]
    theta = @view X3N[(2 * N + 1):(3 * N)]
    x_L = x[N] + cos(theta[N])
    y_L = y[N] + sin(theta[N])
    B[1] = -n_L[1]
    B[2] = -n_L[2]
    for i in 1:N
        B[2 + i] = (y_L - y[i]) * n_L[1] - (x_L - x[i]) * n_L[2] - m_L
    end
    return B
end

"""Proximal boundary conditions at `s = 0` (`B_0`)."""
function BC_0(X3N::AbstractVector, n_0::NTuple{2,<:Real} = (0.0, 0.0), m_0::Real = 0.0)
    N = length(X3N) ÷ 3
    T = promote_type(eltype(X3N), typeof(n_0[1]), typeof(n_0[2]), typeof(m_0), Float64)
    B = zeros(T, N + 2)
    B[1] = n_0[1]
    B[2] = n_0[2]
    B[3] = m_0
    return B
end

"""Bending elasticity terms (`B_EI`)."""
function BB(X3N::AbstractVector)
    N = length(X3N) ÷ 3
    T = promote_type(eltype(X3N), Float64)
    B = zeros(T, N + 2)
    theta = @view X3N[(2 * N + 1):(3 * N)]
    for i in 1:(N - 1)
        B[3 + i] = theta[i + 1] - theta[i]
    end
    return B
end

"""Shear elasticity terms (`B_S`)."""
function BS(X3N::AbstractVector)
    N = length(X3N) ÷ 3
    T = promote_type(eltype(X3N), Float64)
    B = zeros(T, N + 2)
    theta = @view X3N[(2 * N + 1):(3 * N)]
    for i in 1:(N - 1)
        s = zero(T)
        for k in (i + 1):N
            s += theta[k]
        end
        B[3 + i] = s - (N - i) * theta[1]
    end
    return B
end

"""Moments due to the background flow (`B_flow`)."""
function BFlow(X3N::AbstractVector, X_dot_flow::AbstractVector, gamma::Real)
    N = length(X3N) ÷ 3
    T = promote_type(eltype(X3N), eltype(X_dot_flow), typeof(gamma), Float64)
    B = zeros(T, N + 2)
    theta = @view X3N[(2 * N + 1):(3 * N)]
    for j in 1:N
        for i in j:N
            G = GG(theta[i], gamma)
            D = DD(X3N, i, j)
            t = TT_flow(X_dot_flow, i)
            B[j + 2] += dot(D, G * t)
        end
    end
    return B
end

"""Moments of uniform-density segment forces (`B_F`)."""
function BF(X3N::AbstractVector, Lambdas::AbstractVector)
    N = length(X3N) ÷ 3
    length(Lambdas) == N || throw(ArgumentError("Lambdas must have length N=$N."))
    T = promote_type(eltype(X3N), typeof(Lambdas[1][1]), typeof(Lambdas[1][2]), Float64)
    B = zeros(T, N + 2)
    x = @view X3N[1:N]
    y = @view X3N[(N + 1):(2 * N)]
    theta = @view X3N[(2 * N + 1):(3 * N)]
    for j in 1:N
        for i in j:N
            lam = Lambdas[i]
            B[j + 2] += lam[2] * (x[i] - x[j] + cos(theta[i]) / 2) -
                        lam[1] * (y[i] - y[j] + sin(theta[i]) / 2)
        end
    end
    return B
end

"""Moments of inter-segment torques (`B_M`)."""
function BM(Zetas::AbstractVector)
    N = length(Zetas)
    T = promote_type(eltype(Zetas), Float64)
    B = zeros(T, N + 2)
    for j in 1:N
        s = zero(T)
        for k in j:N
            s += Zetas[k]
        end
        B[j + 2] = s
    end
    return B
end

"""Placeholder for active bending moments (zero in the current model)."""
function ActiveBending(X::AbstractVector)
    T = promote_type(eltype(X), Float64)
    return zeros(T, length(X))
end
