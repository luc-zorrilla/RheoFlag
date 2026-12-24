using Test
using LinearAlgebra
using Statistics
using JSON3
using RheoFlag

const RF = RheoFlag

function synthetic_trace(; static::Bool = false)
    N = 3
    n_t = static ? 1 : 5
    time = static ? [2.0] : collect(0.0:0.5:2.0)
    nodes = zeros(Float64, n_t, N + 1, 2)
    theta = zeros(Float64, n_t, N)
    states = zeros(Float64, N + 2, n_t)
    for t in 1:n_t
        for j in 1:(N + 1)
            s = (j - 1) / N
            nodes[t, j, 1] = s * (1.0 + 0.05 * (t - 1))
            nodes[t, j, 2] = 0.1 * s^2 * (1.0 + 0.1 * (t - 1))
            states[2 + j - 1, t] = nodes[t, j, 2] / max(s, 1e-12)
        end
        states[1, t] = nodes[t, 1, 1]
        states[2, t] = nodes[t, 1, 2]
    end
    params = Dict{String,Any}("N" => N, "dynamic" => !static)
    return SimulatedTrace(time, nodes, theta, states, static, 0.01, params)
end

@testset "RheoFlag" begin
    @testset "types, clock and geometry" begin
        @test_throws SimulationTimeout RF.check_timeout(SimulationClock(-1.0))
        @test isnothing(RF.check_timeout(SimulationClock(-1.0; enabled = false)))
        @test_throws SimulationTimeout RF.check_timeout(
            SimulationClock(time_ns() - UInt64(2e9), 0.5, true))

        N = 4
        straight = initial_state(N, "Straight")
        @test length(straight) == N + 2
        @test all(abs.(straight[3:end]) .< 1e-12)
        bent = initial_state(N, "Proximal bend")
        @test length(bent) == N + 2
        @test bent != straight
        @test_throws ArgumentError initial_state(N, "not-a-condition")

        states = hcat(straight, bent)
        nodes, theta = states_to_geometry(states, N)
        @test size(nodes) == (2, N + 1, 2)
        @test size(theta) == (2, N)
        @test all(abs.(nodes[:, 1, :]) .< 1e-12)
    end

    @testset "operators and RHS" begin
        for angle in (-1.0, -0.2, 0.0, 0.7, 2.1)
            G = GG(angle, 2.0)
            @test size(G) == (3, 5)
            @test all(isfinite, G)
        end
        @test size(QQ(zeros(9))) == (9, 5)
        @test size(ADB(zeros(3), 4)) == (6, 6)

        ip = InternalParams(N = 3, Sp4 = 1.0, k0 = 1.0, tau_b = 0.0,
                            tau_s = 0.0, gamma = 2.0)
        ep = ExternalParams(A = 0.0, w0 = 0.0, psi = 0.0)
        sp = SimParams(T_min = 0.0, T_max = 0.1, N_T = 3, dynamic = true)
        sys = build_system(ip, ep, sp)
        X = initial_state(3, "Straight")
        dX = zeros(length(X))
        g!(dX, 0.0, X, sys)
        @test all(isfinite, dX)
        @test abs(dX[1]) < 1e-12 && abs(dX[2]) < 1e-12
        dX2 = g(0.0, X, sys)
        @test dX2 ≈ dX

        J = finite_difference_jacobian(x -> x .^ 2, [1.0, -2.0, 0.5])
        @test J ≈ Diagonal([2.0, -4.0, 1.0]) atol = 1e-6
    end

    @testset "flow evaluation" begin
        @test isnothing(evaluate_flow(NoFlow(), 0.3))
        cf = ConstantFlow(1.0, -2.0)
        @test evaluate_flow(cf, 0.0) == (1.0, -2.0)
        sf = SampledFlow([0.0, 1.0], [0.0, 2.0], [0.0, 4.0])
        @test evaluate_flow(sf, 0.5) == (1.0, 2.0)
        @test evaluate_flow(sf, -0.5) == (-1.0, -2.0)
        @test evaluate_flow(sf, 1.5) == (3.0, 6.0)
        ff = FunctionFlow(t -> (2.0 * t, -t))
        @test evaluate_flow(ff, 0.5) == (1.0, -0.5)
    end

    @testset "schema and parameter mapping" begin
        defaults = default_values()
        @test length(defaults) == length(PARAM_SPECS)
        @test defaults["N"] == 10.0
        @test defaults["Sp4"] == 1.0
        @test defaults["k0"] == 1e12
        @test defaults["Beta"] == 0.0
        @test defaults["tau_b"] == 0.0
        @test defaults["tau_s"] == 0.0
        @test defaults["w0"] == 0.0
        @test defaults["A"] == 1e-3
        @test defaults["gamma"] == 2.0
        @test defaults["psi"] ≈ 0.5 * pi
        @test defaults["T_sim_max"] == 20.0
        @test defaults["N_T"] == 200.0
        @test defaults["T_max"] == 10.0

        psi = param_spec("psi")
        @test format_value(psi, 0.5 * pi) == "0.5"
        @test parse_value(psi, "0.5") ≈ 0.5 * pi
        @test parse_value(psi, "1.0") ≈ -pi
        @test parse_value(psi, "-1.0") ≈ -pi
        @test parse_value(psi, "0") == 0.0
        @test_throws ArgumentError parse_value(psi, "pi")
        @test_throws ArgumentError parse_value(psi, "")
        @test_throws ArgumentError parse_value(psi, "nan")
        @test_throws ArgumentError parse_value(psi, "0.5*pi")

        for key in ("Beta", "tau_b", "tau_s", "A", "w0", "k0")
            spec = param_spec(key)
            @test position_to_value(spec, 0.0) == 0.0
            @test position_to_value(spec, 0.01) == 0.0
            @test position_to_value(spec, 0.5) > 0.0
            @test value_to_position(spec, 0.0) == 0.0
            lo, hi = spec.log ? (spec.lo, spec.hi) : (spec.lo, spec.hi)
            p = value_to_position(spec, sqrt(lo * hi))
            @test 0.48 < p < 0.52
        end
        @test parse_value(param_spec("Beta"), "-2") == 0.0
        @test parse_value(param_spec("A"), "1e-6") == 1e-6
        @test parse_value(param_spec("A"), "2*pi") ≈ 2 * pi
        @test parse_value(param_spec("N"), "12.6") == 13.0
        @test format_value(param_spec("N"), 12.6) == "13"

        for key in ("N", "Sp4", "k0", "Beta", "tau_b", "tau_s", "gamma",
                    "A", "w0", "psi", "T_min", "T_max", "N_T", "dT", "T_sim_max")
            spec = param_spec(key)
            @test value_to_position(spec, spec.default) >= 0.0
            @test value_to_position(spec, spec.default) <= 1.0
        end

        values = default_values()
        values["dynamic"] = false
        values["w0"] = 3.0
        values["N"] = 5
        ip, ep, sp = params_from_dict(values)
        @test ip.N == 5
        @test length(ip.X0) == 7
        @test ep.w0 == 0.0
        @test sp.dynamic == false
        ip_dyn, ep_dyn, sp_dyn = params_from_dict(values; initial_kind = "Proximal bend")
        @test ip_dyn.X0 != ip.X0

        values["dynamic"] = true
        _, ep2, sp2 = params_from_dict(values)
        @test ep2.w0 == 3.0
        @test sp2.dynamic == true
    end

    @testset "analysis and built-in transformations" begin
        trace = synthetic_trace()
        tip = tip_data(trace)
        @test size(tip.tip_xy) == (5, 2)
        @test length(tip.tip_angle) == 5
        @test size(tip.end_to_end) == (5,)

        pca = fit_pca(trace.nodes; n_modes = 3)
        @test pca !== nothing
        @test size(pca.scores) == (5, 3)
        rec = reconstruct_pca_frame(pca, 1, 3)
        @test size(rec) == (4, 2)
        @test fit_pca(reshape(trace.nodes[1, :, :], 1, 4, 2)) === nothing

        fourier = spatial_fourier(trace.nodes)
        @test size(fourier.amplitudes) == (5, 4)
        @test length(fourier.modes) == 4
        @test size(spatial_fourier(trace.nodes[1, :, :]).amplitudes) == (1, 4)

        for (name, fn) in (("tip", tip_compression),
                           ("fourier", spatial_fourier_transform),
                           ("autocorr", tip_autocorrelation))
            out = run_compression(fn, trace)
            @test !isempty(out.series)
            for s in out.series
                @test length(s.x) == length(s.y)
                @test all(isfinite, s.y)
            end
        end

        static_trace = synthetic_trace(static = true)
        out_static = run_compression(spatial_fourier_transform, static_trace)
        @test !isempty(out_static.series)

        @test isfile(default_script_path())
        for path in (default_script_path(),
                     joinpath(dirname(default_script_path()), "spatial_fourier_transform.jl"),
                     joinpath(dirname(default_script_path()), "autocorrelation.jl"))
            fn = load_compress_function(path)
            out = run_compression(fn, trace)
            @test !isempty(out.series)
        end

        mktempdir() do dir
            script = joinpath(dir, "array_script.jl")
            write(script, """
                function compress(trace)
                    return [sin.(trace.time) cos.(trace.time)]
                end
            """)
            fn = load_compress_function(script)
            out = run_compression(fn, trace)
            @test length(out.series) == 2
            @test out.series[1].y ≈ sin.(trace.time)

            bad = joinpath(dir, "bad_script.jl")
            write(bad, "x = 1\n")
            @test_throws ArgumentError load_compress_function(bad)
            @test_throws ArgumentError load_compress_function(joinpath(dir, "missing.jl"))
        end
    end

    @testset "trace persistence" begin
        trace = synthetic_trace()
        d = trace_to_dict(trace)
        @test d["format"] == TRACE_FORMAT
        @test d["N"] == 3
        @test d["n_t"] == 5
        @test length(d["nodes"]) == 5
        @test length(d["nodes"][1]) == 4
        @test length(d["nodes"][1][1]) == 2
        @test length(d["theta"]) == 5
        @test length(d["states"]) == 5

        mktempdir() do dir
            path = joinpath(dir, "trace.json")
            save_trace(path, trace)
            loaded = load_trace(path)
            @test loaded.time == trace.time
            @test loaded.nodes ≈ trace.nodes
            @test loaded.theta ≈ trace.theta
            @test loaded.states ≈ trace.states
            @test loaded.static == trace.static
            @test loaded.params["N"] == 3
            @test JSON3.read(read(path, String))["format"] == TRACE_FORMAT

            legacy = joinpath(dir, "checkpoint.json")
            write(legacy, "{\"params\": {\"N\": 10}, \"artifact\": \"x.pkl\"}")
            ck = read_checkpoint(legacy)
            @test ck["params"]["N"] == 10
            @test ck["artifact"] == "x.pkl"

            bad = joinpath(dir, "bad.json")
            write(bad, "{\"format\": \"unknown\"}")
            @test_throws ArgumentError load_trace(bad)
        end
    end

    @testset "simulations" begin
        base = Dict{String,Any}(
            "N" => 3, "Sp4" => 1.0, "k0" => 1.0, "Beta" => 0.0,
            "tau_b" => 0.0, "tau_s" => 0.0, "gamma" => 2.0,
            "A" => 0.0, "w0" => 0.0, "psi" => 0.0,
            "T_min" => 0.0, "T_max" => 0.1, "N_T" => 3,
            "dT" => 0.05, "T_sim_max" => 20.0, "dynamic" => false,
        )

        static_trace = run_simulation(base, "Straight")
        @test static_trace.static
        @test size(static_trace.time) == (1,)
        @test size(static_trace.nodes) == (1, 4, 2)
        @test size(static_trace.states) == (5, 1)
        @test all(isfinite, static_trace.states)
        @test static_trace.params["w0"] == 0.0

        dyn_params = copy(base)
        dyn_params["dynamic"] = true
        dyn_params["w0"] = 2.0
        dyn_trace = run_simulation(dyn_params, "Straight")
        @test !dyn_trace.static
        @test length(dyn_trace.time) == 3
        @test dyn_trace.time[1] == 0.0
        @test dyn_trace.time[end] ≈ 0.1
        @test size(dyn_trace.nodes) == (3, 4, 2)
        @test size(dyn_trace.theta) == (3, 3)
        @test size(dyn_trace.states) == (5, 3)
        @test all(isfinite, dyn_trace.states)
        @test dyn_trace.params["w0"] == 2.0

        # JSON worker roundtrip through the public trace serializer.
        mktempdir() do dir
            path = joinpath(dir, "dynamic.json")
            save_trace(path, dyn_trace)
            loaded = load_trace(path)
            @test loaded.nodes ≈ dyn_trace.nodes
            @test loaded.states ≈ dyn_trace.states
            @test loaded.static == false
        end
    end

    include(joinpath(@__DIR__, "inference_tests.jl"))
end
