"""Global optimization helpers for RheoFlag inference.

Replaces Python's `basinhopping` / `dual_annealing` with a multistart
L-BFGS approach: many random starts refined with `Optim.LBFGS()`, keeping the
best result. Random restarts on a log-scale-friendly uniform grid in parameter
space give diverse starts cheaply; L-BFGS with finite-difference
gradients converges fast from each start.
"""

using Random
using Optim

# ---------------------------------------------------------------------------
# Multistart L-BFGS
# ---------------------------------------------------------------------------

"""
Run L-BFGS from many random starts and return the best result.

Args:
- `objective`: scalar function `x -> Float64`
- `x0`: initial guess (only used to infer the number of parameters)
- `lower`, `upper`: vectors of lower/upper bounds (same length as x0)
- `n_starts`: number of random restarts
- `seed`: RNG seed for reproducibility
- `tol`: stop multistart early once the best loss is below this value
- `options`: `Optim.Options` passed to each L-BFGS run

Returns the best `Optim.OptimizationResult` (lowest loss across starts), or
`nothing` if `n_starts == 0`.
"""
function multistart_lbfgs(objective::Function,
                         x0::AbstractVector{<:Real},
                         lower::AbstractVector{<:Real},
                         upper::AbstractVector{<:Real};
                         n_starts::Int = 10,
                         seed::Int = 42,
                         tol::Float64 = 1e-14,
                         options::Optim.Options = Optim.Options(
                             iterations=200, g_tol=1e-6, show_trace=false))
    n_params = length(x0)
    n_starts >= 1 || return nothing
    lb = Float64[Float64(v) for v in lower]
    ub = Float64[Float64(v) for v in upper]

    # Fall back to the supplied x0 if bounds are not usable.
    if !all(isfinite, lb) || !all(isfinite, ub)
        lb = fill(-Inf, n_params)
        ub = fill(Inf, n_params)
    end

    rng = MersenneTwister(seed)
    best_result = nothing
    best_loss = Inf

    # First start: the supplied initial guess.
    starts = Any[copy(x0)]
    for _ in 2:n_starts
        start = Float64[
            lb[i] + rand(rng) * (ub[i] - lb[i])
            for i in 1:n_params
        ]
        push!(starts, start)
    end

    for start in starts
        grad! = (g::AbstractVector{Float64}, x::AbstractVector{Float64}) ->
            fd_gradient!(g, objective, x)
        result = Optim.optimize(objective, grad!, start, Optim.LBFGS(), options)
        loss = Optim.minimum(result)
        if loss < best_loss
            best_loss = loss
            best_result = result
        end
        if best_loss < tol
            break
        end
    end

    return best_result
end
