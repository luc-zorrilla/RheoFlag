"""Right-hand side of `A_tilde * X_dot = B` (`g` / `g!`)."""

"""
Build the processed `FilamentSystem` from user parameters.

`clock` enforces `sim.T_sim_max` as a wall-clock limit during the simulation.
"""
function build_system(int_params::InternalParams, ext_params::ExternalParams,
                      sim_params::SimParams;
                      clock::SimulationClock = SimulationClock(sim_params.T_sim_max))
    N = int_params.N
    N >= 1 || throw(ArgumentError("N must be at least 1."))
    taus_b = resolved_taus_b(int_params)
    Lambdas = ext_params.Lambdas === nothing ? fill((0.0, 0.0), N) :
                                               Vector{NTuple{2,Float64}}(ext_params.Lambdas)
    Zetas = ext_params.Zetas === nothing ? zeros(Float64, N) :
                                            Float64.(ext_params.Zetas)
    length(Lambdas) == N || throw(ArgumentError("Lambdas must have length N=$N."))
    length(Zetas) == N || throw(ArgumentError("Zetas must have length N=$N."))
    flow = flow_from_params(ext_params, sim_params)
    return FilamentSystem(int_params, ext_params, flow, taus_b, Lambdas, Zetas, clock)
end

"""
In-place right-hand side.

`X` has length `N + 2` in `X_Np2` ordering and `dX` receives `X_dot`.
The implementation follows Python `g` exactly, including the optimized direct
assembly of `A` and the no-basal-translation constraint `dX[1] = dX[2] = 0`.
"""
function g!(dX::AbstractVector, t::Real, X::AbstractVector, sys::FilamentSystem)
    check_timeout(sys.clock)
    N = length(X) - 2
    N >= 1 || throw(ArgumentError("State must contain at least one segment."))
    length(dX) == N + 2 || throw(DimensionMismatch("dX must have length N+2."))

    ip = sys.int
    X3 = X3N(X)
    T = promote_type(eltype(X3), typeof(t))
    x = @view X3[1:N]
    y = @view X3[(N + 1):(2 * N)]
    theta = @view X3[(2 * N + 1):(3 * N)]

    # Boundary conditions at the base and precomputed drag matrices.
    n_0 = ip.n_L
    m_0 = ip.k0 * X[3]
    G_all = [GG(theta[i], ip.gamma) for i in 1:N]

    # Assemble A directly (equivalent to Python AA, without UU blocks).
    A = zeros(T, N + 2, 3 * N)
    A[1, 1] = one(T)
    A[2, N + 1] = one(T)
    for j in 1:N
        row = j + 2
        for i in j:N
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            G_i = G_all[i]
            A[row, i] += dx * G_i[1, 1] + dy * G_i[2, 1] + G_i[3, 1]
            A[row, N + i] += dx * G_i[1, 2] + dy * G_i[2, 2] + G_i[3, 2]
            A[row, 2 * N + i] += dx * G_i[1, 3] + dy * G_i[2, 3] + G_i[3, 3]
        end
    end

    Q = QQ(X3)
    A_DB = ip.bool_EI ? ADB(sys.taus_b, N) : zeros(T, N + 2, N + 2)
    A_DS = ip.tau_s * ADS(N)

    velocity = evaluate_flow(sys.flow, t)
    X_dot_flow = Flow(X3, velocity)

    # Flow contribution to torque/force balance rows (columns 4:5 of G).
    B_flow = zeros(T, N + 2)
    for j in 1:N
        for i in j:N
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            G_i = G_all[i]
            tvec = TT_flow(X_dot_flow, i)
            val = zero(T)
            for col in 1:5
                dG = dx * G_i[1, col] + dy * G_i[2, col] + G_i[3, col]
                val += dG * tvec[col]
            end
            B_flow[j + 2] += val
        end
    end

    B = zeros(T, N + 2)
    if ip.bool_EI
        B .+= BB(X3)
    end
    B .+= BC_L(X3, ip.n_L, ip.m_L)
    B .+= BC_0(X3, n_0, m_0)
    B .+= ip.Beta * BS(X3)
    B .-= BF(X3, sys.Lambdas)
    B .-= BM(sys.Zetas)
    B .+= ActiveBending(X)
    B .-= ip.Sp4 * B_flow

    A_tilde = (ip.Sp4 * A - ip.Beta * A_DS) * Q - A_DB
    local X_dot
    try
        X_dot = A_tilde \ B
    catch err
        err isa InterruptException && rethrow()
        X_dot = pinv(A_tilde) * B
    end
    dX .= X_dot
    dX[1] = zero(eltype(dX))
    dX[2] = zero(eltype(dX))
    return dX
end

"""Allocating wrapper around [`g!`](@ref)."""
function g(t::Real, X::AbstractVector, sys::FilamentSystem)
    dX = zeros(promote_type(eltype(X), typeof(t), Float64), length(X))
    return g!(dX, t, X, sys)
end

"""
Allocating wrapper mirroring Python `g(t, X, Sp4, k0, ... )` for callers that
prefer explicit parameters. `flow` defaults to no external flow.
"""
function g(t::Real, X::AbstractVector;
           Sp4::Real = 1.0, k0::Real = 1e12, bool_EI::Bool = true,
           Beta::Real = 0.0, taus_b = nothing, tau_s::Real = 0.0,
           gamma::Real = 2.0, n_L = (0.0, 0.0), m_L::Real = 0.0,
           Lambdas = nothing, Zetas = nothing, InterpFlow = nothing,
           flow::AbstractFlow = NoFlow(), sim::SimParams = SimParams(),
           T_sim_max::Real = 20.0, clock::SimulationClock = SimulationClock(T_sim_max))
    N = length(X) - 2
    int_params = InternalParams(
        N = N, Sp4 = Float64(Sp4), k0 = Float64(k0), bool_EI = bool_EI,
        Beta = Float64(Beta), tau_b = 0.0, tau_s = Float64(tau_s),
        gamma = Float64(gamma), n_L = (Float64(n_L[1]), Float64(n_L[2])),
        m_L = Float64(m_L),
        taus_b = taus_b === nothing ? zeros(Float64, max(N - 1, 0)) :
                                      Float64.(collect(taus_b)),
    )
    ext_params = ExternalParams(
        Lambdas = Lambdas === nothing ? nothing :
                  [(Float64(l[1]), Float64(l[2])) for l in Lambdas],
        Zetas = Zetas === nothing ? nothing : Float64.(collect(Zetas)),
        InterpFlow = InterpFlow,
    )
    effective_flow = InterpFlow === nothing ? flow : flow_from_params(ext_params, sim)
    system = FilamentSystem(int_params, ext_params, effective_flow,
                            resolved_taus_b(int_params),
                            ext_params.Lambdas === nothing ? fill((0.0, 0.0), N) : ext_params.Lambdas,
                            ext_params.Zetas === nothing ? zeros(Float64, N) : ext_params.Zetas,
                            clock)
    return g(t, X, system)
end
