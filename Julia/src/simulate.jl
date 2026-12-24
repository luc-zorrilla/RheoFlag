"""Static equilibrium and dynamic ODE simulation drivers."""

using NLsolve: nlsolve, converged
using OrdinaryDiffEq: ODEProblem, solve, FBDF, AutoFiniteDiff
using SciMLBase: successful_retcode

# ---------------------------------------------------------------------------
# Static equilibrium
# ---------------------------------------------------------------------------

"""Finite-difference Jacobian mirroring `scipy.optimize.approx_fprime`."""
function finite_difference_jacobian(f, x::Vector{Float64})
    n = length(x)
    fx = Float64.(f(x))
    J = zeros(Float64, n, n)
    base = sqrt(eps(Float64))
    for i in 1:n
        h = base * (1.0 + abs(x[i]))
        xp = copy(x)
        xp[i] += h
        fp = Float64.(f(xp))
        for r in 1:n
            J[r, i] = (fp[r] - fx[r]) / h
        end
    end
    return J
end

"""
Solve for a static equilibrium of the reduced state `[alpha_1..alpha_N]` and
check its linear stability. Throws `SimulationFailure` on non-convergence and
`UnstableEquilibriumError` if any eigenvalue has `Re(lambda) > 1e-6`.
"""
function static_equilibrium(sys::FilamentSystem, X0::AbstractVector)
    N = length(X0) - 2
    residual = function (u::Vector{Float64})
        check_timeout(sys.clock)
        X = Vector{Float64}(undef, N + 2)
        X[1] = 0.0
        X[2] = 0.0
        X[3:end] .= u
        return g(0.0, X, sys)[3:end]
    end

    # Static equilibria are independent of the initial condition, and a straight
    # line is the robust fast default (it is also what the Python reference uses
    # as X_0). For stiff bending stiffness (k0 ~ 1e13) a strongly curved start
    # such as a proximal bend can stall or diverge in the trust-region solver,
    # so a straight-line start is tried FIRST and the supplied X0 is a fallback.
    straight_u0 = Float64.(initial_state(N, "Straight")[3:end])
    candidates = [straight_u0]
    supplied = Float64.(X0[3:end])
    if norm(supplied .- straight_u0) > 0
        push!(candidates, supplied)
    end

    tol = 1e-6
    best_unconverged = nothing
    best_unstable = nothing
    for u0 in candidates
        result = nlsolve(residual, u0;
                         method = :trust_region,
                         ftol = 1e-12,
                         xtol = 1e-12,
                         iterations = 2000)
        check_timeout(sys.clock)
        rnorm = norm(residual(result.zero))
        converged_ok = converged(result) || rnorm <= 1e-8
        # Only evaluate stability at a converged root; a non-converged point
        # gives a meaningless Jacobian/eigenvalues (e.g. a bogus Re(lambda)).
        J = finite_difference_jacobian(residual, result.zero)
        eigvals_J = eigvals(J)
        is_stable = !any(e -> real(e) > tol, eigvals_J)
        if converged_ok && is_stable
            state = Vector{Float64}(undef, N + 2)
            state[1] = 0.0
            state[2] = 0.0
            state[3:end] .= result.zero
            return state, eigvals_J
        elseif !converged_ok
            best_unconverged === nothing && (best_unconverged = (result.zero, rnorm))
        else
            best_unstable === nothing && (best_unstable = (result.zero, eigvals_J))
        end
    end

    if best_unstable !== nothing
        throw(UnstableEquilibriumError(ComplexF64.(best_unstable[2]), tol))
    end
    if best_unconverged !== nothing
        throw(SimulationFailure(
            "Static equilibrium solver did not converge (residual norm $(best_unconverged[2]))."))
    end
    throw(SimulationFailure(
        "Static equilibrium solver failed to find a converged stable equilibrium."))
end

# ---------------------------------------------------------------------------
# Dynamic integration
# ---------------------------------------------------------------------------

"""
Integrate the ODE with an implicit BDF method on `[T_min, T_max]` and return
`(time, states)` with `states` of shape `(N + 2, n_t)`.
"""
function dynamic_integrate(sys::FilamentSystem, X0::AbstractVector, sim::SimParams)
    n_t = max(2, sim.N_T)
    sim.T_max > sim.T_min || throw(ArgumentError("T_max must be greater than T_min."))
    t_eval = Float64.(collect(range(sim.T_min, sim.T_max; length = n_t)))
    u0 = Float64.(X0)
    prob = ODEProblem((du, u, p, t) -> g!(du, t, u, p), u0,
                      (sim.T_min, sim.T_max), sys)
    sol = solve(prob, FBDF(; autodiff = AutoFiniteDiff());
                saveat = t_eval,
                abstol = 1e-6,
                reltol = 1e-3,
                maxiters = 1_000_000)
    check_timeout(sys.clock)
    if !successful_retcode(sol)
        throw(SimulationFailure("Dynamic ODE integration failed (retcode=$(sol.retcode))."))
    end

    states = Matrix{Float64}(Array(sol))
    if size(states, 2) != length(t_eval)
        # Defensive fallback: evaluate the dense solution at the exact grid.
        states = hcat([Float64.(sol(t)) for t in t_eval]...)
    end
    size(states, 1) == length(u0) || throw(SimulationFailure(
        "ODE solver returned states with unexpected shape $(size(states))."))
    if !all(isfinite, states)
        throw(SimulationFailure("Simulation failed or returned non-finite values."))
    end
    return t_eval, states
end

# ---------------------------------------------------------------------------
# Public simulation API
# ---------------------------------------------------------------------------

function _trace_params(int_params::InternalParams, ext_params::ExternalParams,
                       sim_params::SimParams)
    return Dict{String,Any}(
        "N" => int_params.N,
        "Sp4" => int_params.Sp4,
        "k0" => int_params.k0,
        "Beta" => int_params.Beta,
        "tau_b" => int_params.tau_b,
        "tau_s" => int_params.tau_s,
        "gamma" => int_params.gamma,
        "A" => ext_params.A,
        "w0" => ext_params.w0,
        "psi" => ext_params.psi,
        "T_min" => sim_params.T_min,
        "T_max" => sim_params.T_max,
        "N_T" => sim_params.N_T,
        "dT" => sim_params.dT,
        "T_sim_max" => sim_params.T_sim_max,
        "dynamic" => sim_params.dynamic,
        "bool_EI" => int_params.bool_EI,
    )
end

"""
Run one forward simulation from typed parameters.

Returns a [`SimulatedTrace`](@ref). The static mode returns a single frame at
`T_max`; the dynamic mode returns `N_T` frames on `[T_min, T_max]`.
"""
function run_simulation(int_params::InternalParams, ext_params::ExternalParams,
                        sim_params::SimParams; initial_kind::AbstractString = "Proximal bend")
    started = time_ns()
    N = int_params.N
    X0 = int_params.X0 === nothing ? initial_state(N, initial_kind) : Float64.(int_params.X0)
    length(X0) == N + 2 || throw(DimensionMismatch(
        "X0 must have length N+2=$(N + 2), got $(length(X0))."))
    int_eff = InternalParams(
        N = int_params.N, Sp4 = int_params.Sp4, k0 = int_params.k0,
        bool_EI = int_params.bool_EI, Beta = int_params.Beta,
        tau_b = int_params.tau_b, tau_s = int_params.tau_s,
        gamma = int_params.gamma, n_L = int_params.n_L, m_L = int_params.m_L,
        taus_b = int_params.taus_b, X0 = X0,
    )
    sim_params.T_max > sim_params.T_min ||
        throw(ArgumentError("T_max must be greater than T_min."))

    sys = build_system(int_eff, ext_params, sim_params;
                       clock = SimulationClock(max(0.01, sim_params.T_sim_max)))

    if sim_params.dynamic
        time_values, states = dynamic_integrate(sys, X0, sim_params)
        static = false
    else
        state, _ = static_equilibrium(sys, X0)
        time_values = Float64[sim_params.T_max]
        states = reshape(state, N + 2, 1)
        static = true
    end

    nodes, theta = states_to_geometry(states, N)
    elapsed_s = (time_ns() - started) / 1e9
    effective = _trace_params(int_eff, ext_params, sim_params)
    if !sim_params.dynamic
        effective["w0"] = 0.0
    end
    return SimulatedTrace(time_values, nodes, theta, states, static,
                          elapsed_s, effective)
end

"""
GUI/CLI entry point: run a simulation from a dictionary of GUI parameters.

Keys are the schema keys (`N`, `Sp4`, `k0`, `Beta`, `tau_b`, `tau_s`, `gamma`,
`A`, `w0`, `psi`, `T_min`, `T_max`, `N_T`, `dT`, `T_sim_max`, `dynamic`).
"""
function run_simulation(params::AbstractDict,
                        initial_kind::AbstractString = "Proximal bend")
    started = time_ns()
    int_params, ext_params, sim_params = params_from_dict(params; initial_kind = initial_kind)
    sim_params.T_max > sim_params.T_min ||
        throw(ArgumentError("T_max must be greater than T_min."))
    trace = run_simulation(int_params, ext_params, sim_params;
                           initial_kind = initial_kind)
    # Preserve user-facing parameters while recording the effective settings.
    effective = Dict{String,Any}(string(k) => v for (k, v) in pairs(params))
    effective["N"] = int_params.N
    effective["dynamic"] = sim_params.dynamic
    effective["w0"] = sim_params.dynamic ? ext_params.w0 : 0.0
    return SimulatedTrace(trace.time, trace.nodes, trace.theta, trace.states,
                          trace.static, (time_ns() - started) / 1e9, effective)
end

"""
Python-compatible low-level entry point.

Returns `(value = states_or_state, shape = size(value))` on success, or
`(value = NaN, shape = NaN)` on failure, mirroring `ViscoElasticFilament_Simulate`
in Python. Prefer [`run_simulation`](@ref) for typed errors.
"""
function ViscoElasticFilament_Simulate(int_params::InternalParams,
                                       ext_params::ExternalParams,
                                       sim_params::SimParams)
    try
        trace = run_simulation(int_params, ext_params, sim_params)
        value = trace.static ? trace.states[:, 1] : trace.states
        return (value = value, shape = size(value))
    catch err
        if err isa SimulationTimeout
            return (value = nothing, shape = nothing)
        end
        return (value = NaN, shape = NaN)
    end
end
