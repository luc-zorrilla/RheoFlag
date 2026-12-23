"""Core parameter, configuration, flow and result types for RheoFlag."""

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

struct SimulationTimeout <: Exception
    msg::String
end

SimulationTimeout() = SimulationTimeout("Simulation exceeded T_sim_max and was aborted.")

Base.showerror(io::IO, err::SimulationTimeout) = print(io, err.msg)

struct UnstableEquilibriumError <: Exception
    eigenvalues::Vector{ComplexF64}
    tol::Float64
end

function Base.showerror(io::IO, err::UnstableEquilibriumError)
    max_real = isempty(err.eigenvalues) ? NaN : maximum(real, err.eigenvalues)
    print(io, "NOT meta-stable equilibrium: max Re(λ) = ", max_real,
          " > ", err.tol)
end

struct SimulationFailure <: Exception
    msg::String
end

Base.showerror(io::IO, err::SimulationFailure) = print(io, err.msg)

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

"""
Internal (filament and fluid) parameters.

The field names mirror the Python implementation. `tau_b` is the uniform
scalar bending viscosity used by the GUI; an explicit `taus_b` vector may be
supplied to prescribe a different viscosity on every joint (length `N - 1`).
`X0` is the optional initial state in `X_Np2` ordering.
"""
@kwdef struct InternalParams
    N::Int = 10
    Sp4::Float64 = 1.0
    k0::Float64 = 1e12
    bool_EI::Bool = true
    Beta::Float64 = 0.0
    tau_b::Float64 = 0.0
    tau_s::Float64 = 0.0
    gamma::Float64 = 2.0
    n_L::NTuple{2,Float64} = (0.0, 0.0)
    m_L::Float64 = 0.0
    taus_b::Union{Nothing,Vector{Float64}} = nothing
    X0::Union{Nothing,Vector{Float64}} = nothing
end

"""
External (flow and forcing) parameters.

`InterpFlow` is an optional callable `t -> (vx, vy)` replacing the analytic
`A`, `w0`, `psi` flow. The Python array-style flow field is represented by the
typed flows in `flow.jl` once a simulation starts.
"""
@kwdef struct ExternalParams
    A::Float64 = 1e-3
    w0::Float64 = 0.0
    psi::Float64 = 0.5 * pi
    Lambdas::Union{Nothing,Vector{NTuple{2,Float64}}} = nothing
    Zetas::Union{Nothing,Vector{Float64}} = nothing
    InterpFlow::Any = nothing
end

"""
Simulation parameters.

`dynamic == false` selects the static equilibrium solver (a single output at
`T_max` and time-independent flow), while `dynamic == true` integrates the ODE
on `[T_min, T_max]` with `N_T` samples. `T_sim_max` is a wall-clock limit in
seconds.
"""
@kwdef struct SimParams
    T_min::Float64 = 0.0
    T_max::Float64 = 10.0
    N_T::Int = 200
    dT::Float64 = 10.0 / 199.0
    T_sim_max::Float64 = 20.0
    dynamic::Bool = false
end

# Wall-clock deadline context attached to every right-hand-side system.
struct SimulationClock
    started_ns::UInt64
    limit_s::Float64
    enabled::Bool
end

SimulationClock(limit_s::Real; enabled::Bool = true) =
    SimulationClock(time_ns(), Float64(limit_s), enabled)

elapsed_seconds(clock::SimulationClock) =
    (time_ns() - clock.started_ns) / 1e9

function check_timeout(clock::SimulationClock)
    if clock.enabled && elapsed_seconds(clock) > clock.limit_s
        throw(SimulationTimeout())
    end
    return nothing
end

# Abstract flow type (concrete flows are defined in flow.jl).
abstract type AbstractFlow end

# Pre-processed right-hand-side system (all operators use the X_3N layout).
struct FilamentSystem
    int::InternalParams
    ext::ExternalParams
    flow::AbstractFlow
    taus_b::Vector{Float64}
    Lambdas::Vector{NTuple{2,Float64}}
    Zetas::Vector{Float64}
    clock::SimulationClock
end

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

"""
Result of a static or dynamic simulation.

Field shapes follow the Python `SimulatedTrace`:
- `time`       `(n_t,)`
- `nodes`      `(n_t, N + 1, 2)`
- `theta`      `(n_t, N)`
- `states`     `(N + 2, n_t)`
- `static`     `true` for a single equilibrium snapshot
- `elapsed_s`  wall-clock duration of the simulation call
- `params`     effective GUI parameters (as a dictionary)
"""
struct SimulatedTrace
    time::Vector{Float64}
    nodes::Array{Float64,3}
    theta::Matrix{Float64}
    states::Matrix{Float64}
    static::Bool
    elapsed_s::Float64
    params::Dict{String,Any}
end
