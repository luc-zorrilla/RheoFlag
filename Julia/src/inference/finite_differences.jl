"""Finite-difference gradients and Hessians for RheoFlag inference.

`ForwardDiff.jl` cannot be used directly here for two reasons:
1. The parameter structs (`InternalParams`, `ExternalParams`, `SimParams`) have
   concrete `Float64` fields, so Dual numbers cannot be stored in them.
2. ForwardDiff through the adaptive ODE integrator (OrdinaryDiffEq `FBDF`)
   fails with a Dual-tag ordering error.

This module provides scale-aware central finite differences instead, which work
with the existing Float64 simulation. This matches the Python implementation's
default of a numerical Hessian on demand (`compute_hessian=False`).

Phase 4 note: making the parameter structs parametric in their real type and
switching the dynamic integrator to a dual-compatible fixed-step scheme would
enable ForwardDiff exact gradients (roughly an `n+1`× reduction in simulation
count per gradient). Until then, central differences are used.
"""

# ---------------------------------------------------------------------------
# Step size: scale-aware, per parameter
# ---------------------------------------------------------------------------

"""
Step size for parameter `i` at value `x[i]`:
`h = eps_abs + eps_rel * abs(x[i])`. This handles parameters spanning many
orders of magnitude (e.g. `k0 ~ 1e12` vs `Sp4 ~ 1`).
"""
@inline function _fd_step(x_i::Float64, eps_rel::Float64, eps_abs::Float64)
    return eps_abs + eps_rel * abs(x_i)
end

"""
Central-difference gradient of scalar `f` at `x`. Returns a `Vector{Float64}`.

Uses `2n` objective evaluations (central differences). `eps_rel`/`eps_abs`
control the per-parameter step size.
"""
function fd_gradient(f::Function, x::AbstractVector{<:Real};
                    eps_rel::Float64 = 1e-5, eps_abs::Float64 = 1e-8)
    n = length(x)
    g = zeros(Float64, n)
    fx = f(x)
    for i in 1:n
        h = _fd_step(Float64(x[i]), eps_rel, eps_abs)
        xp = copy(x); xp[i] += h
        xm = copy(x); xm[i] -= h
        fp = f(xp); fm = f(xm)
        g[i] = (fp - fm) / (2h)
    end
    return g
end

"""
In-place central-difference gradient: writes into `g` and returns `g`.
Compatible with Optim's `grad!` interface.
"""
function fd_gradient!(g::AbstractVector{Float64}, f::Function,
                     x::AbstractVector{<:Real};
                     eps_rel::Float64 = 1e-5, eps_abs::Float64 = 1e-8)
    n = length(x)
    length(g) == n || throw(DimensionMismatch("g has length $(length(g)), expected $n"))
    fx = f(x)
    for i in 1:n
        h = _fd_step(Float64(x[i]), eps_rel, eps_abs)
        xp = copy(x); xp[i] += h
        xm = copy(x); xm[i] -= h
        fp = f(xp); fm = f(xm)
        g[i] = (fp - fm) / (2h)
    end
    return g
end

"""
Central-difference Hessian of scalar `f` at `x`, computed as the Jacobian of
the central-difference gradient. This is far more stable than a 2×2 stencil
directly on `f` when a parameter is near zero (the `f`-based stencil suffers
catastrophic cancellation against the large offset in `f`).

Returns a symmetric `Matrix{Float64}`. On-demand only (~4n² objective
evaluations). Step sizes use `_fd_step` per coordinate so mixed-scale
parameters are handled; `eps_abs` keeps steps reasonable near zero.
"""
function fd_hessian(f::Function, x::AbstractVector{<:Real};
                   eps_rel::Float64 = 1e-5, eps_abs::Float64 = 1e-6)
    n = length(x)
    H = zeros(Float64, n, n)
    for j in 1:n
        h = _fd_step(Float64(x[j]), eps_rel, eps_abs)
        xp = copy(x); xp[j] += h
        xm = copy(x); xm[j] -= h
        gp = fd_gradient(f, xp; eps_rel = eps_rel, eps_abs = eps_abs)
        gm = fd_gradient(f, xm; eps_rel = eps_rel, eps_abs = eps_abs)
        H[:, j] = (gp - gm) / (2h)
    end
    return 0.5 * (H + H')
end
