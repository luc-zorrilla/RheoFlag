using Test
using LinearAlgebra
using Optim
using RheoFlag

const RF = RheoFlag

# Shared dynamic configuration. Proximal bend is the initial condition because
# a straight-line start makes Sp4/gamma nearly inert over short windows
# (params_from_dict defaults to "Straight"). N=10 is used for the recovery
# tests: N=8 has a shallow Sp4 minimum that under-converges (~1.19 vs 1.5),
# while N=10 recovers Sp4/gamma to ~1.57/2.01.
const SIM_FAST = SimParams(T_min = 0.0, T_max = 0.05, N_T = 11,
                           T_sim_max = 20.0, dynamic = true)
const EXT_FAST = ExternalParams(A = 0.001, w0 = 1.0, psi = pi / 2)
const INIT_KIND = "Proximal bend"
const TEST_N = 10

# Ground-truth internal params used across tests.
const GT_INT = Dict{String,Any}(
    "N" => TEST_N, "Sp4" => 1.5, "k0" => 1e12, "Beta" => 0.0,
    "tau_b" => 0.0, "tau_s" => 0.5, "gamma" => 2.0, "bool_EI" => true,
)

"Build a single-entry InferenceEngine from GT_INT (Proximal bend)."
function make_engine(; compute_hessian::Bool = false,
                     options::Optim.Options = Optim.Options(iterations = 200, g_tol = 1e-6, show_trace = false))
    gt_ip, _, _ = params_from_dict(GT_INT; initial_kind = INIT_KIND)
    gt_states = Float64.(run_simulation(gt_ip, EXT_FAST, SIM_FAST).states)
    return RF.InferenceEngine(
        ground_truths = [gt_states],
        ext_params_list = [EXT_FAST],
        sim_params_list = [SIM_FAST],
        initial_kind = INIT_KIND,
        options = options,
        compute_hessian = compute_hessian,
    )
end

@testset "Julia inference (Phase 1)" begin
    # Warm up JIT with a cheap small-N run so timing assertions are stable.
    @testset "warmup" begin
        sim6 = SimParams(T_min = 0.0, T_max = 0.05, N_T = 11, T_sim_max = 20.0, dynamic = true)
        gt6 = Dict{String,Any}("N" => 6, "Sp4" => 1.5, "k0" => 1e12, "Beta" => 0.0,
                               "tau_b" => 0.0, "tau_s" => 0.5, "gamma" => 2.0, "bool_EI" => true)
        gt_ip, _, _ = params_from_dict(gt6; initial_kind = INIT_KIND)
        gs = Float64.(run_simulation(gt_ip, EXT_FAST, sim6).states)
        eng6 = RF.InferenceEngine(ground_truths = [gs], ext_params_list = [EXT_FAST],
                                  sim_params_list = [sim6], initial_kind = INIT_KIND,
                                  options = Optim.Options(iterations = 3, g_tol = 1e-6, show_trace = false))
        RF.infer(eng6, Dict("Sp4" => 1.2), gt6, ["Sp4"])
    end

    @testset "finite-difference helpers" begin
        # f(x) = sum x_i^2  ->  grad = 2x,  hess = 2I
        f(x) = sum(x .^ 2)
        x = [0.3, -1.2, 2.0, 0.0]
        g = RF.fd_gradient(f, x)
        @test g ≈ 2 .* x atol = 1e-4
        H = RF.fd_hessian(f, x)
        @test H ≈ 2.0 .* Matrix{Float64}(I, 4, 4) atol = 1e-3
        @test H ≈ H'  # symmetric

        # In-place gradient matches out-of-place.
        g2 = zeros(4)
        RF.fd_gradient!(g2, f, x)
        @test g2 ≈ g atol = 1e-10

        # Hessian near a zero coordinate is stable (regression: the 2x2-on-f
        # stencil used to cancel to 0 there).
        H0 = RF.fd_hessian(f, [0.0, 1.0, -2.0])
        @test all(isfinite, H0)
        @test H0 ≈ 2.0 .* Matrix{Float64}(I, 3, 3) atol = 1e-3
    end

    @testset "infer recovers parameters" begin
        eng = make_engine()
        guess = Dict{String,Float64}("Sp4" => 1.0, "gamma" => 1.0)
        res = RF.infer(eng, guess, GT_INT, ["Sp4", "gamma"])

        @test res.converged
        @test res.loss < 1e-3
        # Recovery within a loose tolerance (FD precision + short window).
        @test res.params["Sp4"] ≈ 1.5 atol = 0.25
        @test res.params["gamma"] ≈ 2.0 atol = 0.35
        # Inferred dict contains exactly the inferred keys.
        @test Set(keys(res.params)) == Set(["Sp4", "gamma"])
        # n_iter is a positive integer.
        @test res.n_iter >= 1
    end

    @testset "infer with single parameter" begin
        eng = make_engine()
        res = RF.infer(eng, Dict("Sp4" => 1.0), GT_INT, ["Sp4"])
        @test res.converged
        @test res.params["Sp4"] ≈ 1.5 atol = 0.3
    end

    @testset "multistart_lbfgs improves over a bad start" begin
        eng = make_engine()
        keys = ["Sp4", "gamma"]
        objective = RF._make_objective(eng, GT_INT, keys)
        x0 = [0.2, 0.2]  # far from GT [1.5, 2.0]
        lower = [0.01, 0.01]
        upper = [100.0, 100.0]
        best = RF.multistart_lbfgs(objective, x0, lower, upper;
                                   n_starts = 3, seed = 7,
                                   options = Optim.Options(iterations = 30, g_tol = 1e-6))
        @test best !== nothing
        @test Optim.minimum(best) < objective(x0)  # better than the bad start
        # Should land near the GT (loose: multistart is allowed local minima).
        xm = Optim.minimizer(best)
        @test xm[1] ≈ 1.5 atol = 0.4
        @test xm[2] ≈ 2.0 atol = 0.5
    end

    @testset "hessian_at returns a finite symmetric matrix" begin
        eng = make_engine()
        keys = ["Sp4", "gamma"]
        x = [1.4, 2.1]
        H, C = RF.hessian_at(eng, x, GT_INT, keys)
        @test H !== nothing
        @test size(H) == (2, 2)
        @test all(isfinite, H)
        @test H ≈ H' atol = 1e-6
        # Covariance should be the inverse when invertible.
        if C !== nothing
            @test size(C) == (2, 2)
        end
    end

    @testset "pass specifications" begin
        # elastic_viscous_passes: two passes, correct params/filters/fixed.
        passes = RF.elastic_viscous_passes(["Sp4", "gamma"], ["tau_b", "tau_s"])
        @test length(passes) == 2
        @test passes[1].name == "Elastic"
        @test passes[1].params == ["Sp4", "gamma"]
        @test passes[1].fixed_params == Dict("tau_b" => 0.0, "tau_s" => 0.0)
        @test passes[1].data_filter(0.0) == true    # w0 == 0 -> elastic
        @test passes[1].data_filter(1.0) == false
        @test passes[2].name == "Viscous"
        @test passes[2].params == ["tau_b", "tau_s"]
        @test isempty(passes[2].fixed_params)
        @test passes[2].data_filter(0.0) == false
        @test passes[2].data_filter(1.0) == true

        # single_pass: one pass, no filter, no fixed params.
        sp = RF.single_pass(["Sp4", "gamma"])
        @test sp.name == "Single"
        @test sp.params == ["Sp4", "gamma"]
        @test sp.data_filter === nothing
        @test isempty(sp.fixed_params)

        # PassSpec defaults: no filter, no fixed params.
        ps = RF.PassSpec("Custom", ["k0"])
        @test ps.data_filter === nothing
        @test isempty(ps.fixed_params)
    end

    @testset "inference result fields" begin
        eng = make_engine()
        res = RF.infer(eng, Dict("Sp4" => 1.2), GT_INT, ["Sp4"])
        @test res.loss >= 0.0
        @test res.message isa String
        @test res.n_iter >= 0
        @test res.params isa Dict{String,Float64}
        # Hessian is opt-in: with compute_hessian=false it should be nothing
        # on success.
        if res.converged
            @test res.hessian === nothing
            @test res.covariance === nothing
            @test res.std_errors === nothing
        end
    end

    @testset "hessian opt-in compute" begin
        eng = make_engine(compute_hessian = true)
        res = RF.infer(eng, Dict("Sp4" => 1.4, "gamma" => 1.9), GT_INT, ["Sp4", "gamma"])
        @test res.converged
        @test res.hessian !== nothing
        @test size(res.hessian) == (2, 2)
        @test res.covariance !== nothing
        @test size(res.covariance) == (2, 2)
        @test res.std_errors !== nothing
        @test length(res.std_errors) == 2
        # Standard errors are non-negative and not NaN (Inf is a documented
        # fallback for a singular Hessian, but finite at a clean optimum).
        @test all(x -> !isnan(x) && x >= 0, res.std_errors)
        if all(isfinite, res.std_errors)
            @test res.std_errors ≈ sqrt.(max.(diag(res.covariance), 0.0)) atol = 1e-8
            @test all(isfinite, res.hessian)
            @test res.hessian ≈ res.hessian' atol = 1e-6
        end
    end
end