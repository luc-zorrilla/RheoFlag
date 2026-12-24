module RheoFlag

using LinearAlgebra
using JSON3
using Printf: @sprintf
using Statistics: mean
using NLsolve: nlsolve
using OrdinaryDiffEq: ODEProblem, solve, FBDF
using PrecompileTools
using SciMLBase: successful_retcode

include("types.jl")
include("geometry.jl")
include("operators.jl")
include("flow.jl")
include("boundary_conditions.jl")
include("rhs.jl")
include("schema.jl")
include("simulate.jl")
include("analysis.jl")
include("transformations.jl")
include("persistence.jl")

# ---------------------------------------------------------------------------
# Inverse problems (Julia)
# ---------------------------------------------------------------------------

include("inference/types.jl")
include("inference/finite_differences.jl")
include("inference/engine.jl")
include("inference/optimizers.jl")

using ForwardDiff
using Optim
using Random

"""
Launch the native Makie live visualisation GUI.

Makie/GLMakie are loaded lazily on the first call so that command-line and
simulation-only use of RheoFlag does not require graphics backend startup.
"""
function _ensure_gui_loaded()
    if !isdefined(@__MODULE__, :_launch_gui)
        Base.include(@__MODULE__, joinpath(@__DIR__, "gui.jl"))
    end
    return nothing
end

function launch_gui()
    _ensure_gui_loaded()
    # Wrap the binding lookup itself in invokelatest: `_launch_gui` is
    # defined by the lazy include above, in a newer world age.
    return Base.invokelatest() do
        getfield(@__MODULE__, :_launch_gui)()
    end
end

function _ensure_inference_gui_loaded()
    if !isdefined(@__MODULE__, :_launch_inference_gui)
        Base.include(@__MODULE__, joinpath(@__DIR__, "inference_gui.jl"))
    end
    return nothing
end

function launch_inference_gui()
    _ensure_inference_gui_loaded()
    return Base.invokelatest() do
        getfield(@__MODULE__, :_launch_inference_gui)()
    end
end

export InternalParams, ExternalParams, SimParams, SimulatedTrace, FilamentSystem,
       SimulationClock, SimulationTimeout, UnstableEquilibriumError, SimulationFailure,
       AbstractFlow, NoFlow, ConstantFlow, SampledFlow, FunctionFlow,
       StraightLine, Bend, ProximalBend, SecondBend, initial_state,
       Theta, X2, X3N, XNp2, states_to_geometry,
       Eta, Xi, GG, QQ, UU, DD, AA, ADB, ADS,
       CreateFlowField, Flow, TT_flow, evaluate_flow, flow_from_params,
       FlowParams_to_InterpFlow, tau_b_to_taus_b, resolved_taus_b,
       BC_L, BC_0, BB, BS, BFlow, BF, BM, ActiveBending,
       build_system, g, g!, finite_difference_jacobian, static_equilibrium,
       dynamic_integrate, run_simulation, ViscoElasticFilament_Simulate,
       ParameterSpec, PARAM_SPECS, DEFAULT_T_MAX, DEFAULT_N_T, DEFAULT_DT,
       default_values, param_spec, value_to_position, position_to_value,
       format_value, parse_value, params_from_dict,
       tip_data, fit_pca, reconstruct_pca_frame, spatial_fourier,
       tip_compression, spatial_fourier_transform, tip_autocorrelation,
       default_script_path, load_compress_function, run_compression,
       TRACE_FORMAT, trace_to_dict, trace_to_json, save_trace, trace_from_dict,
       load_trace, read_checkpoint, launch_gui,
       # Inference (Julia)
       InferenceResult, InferenceEngine, PassSpec, GroundTruthEntry, GroundTruthDataset,
       ResultsTableRow, ResultsTable,
       infer, hessian_at, multistart_lbfgs,
       single_pass, elastic_viscous_passes

# ---------------------------------------------------------------------------
# Precompilation workloads
#
# Without these, the first static/dynamic simulation in a fresh process pays
# several seconds of JIT compilation (NLsolve trust-region path, FBDF
# integrator) and the first GUI build pays ~20 s compiling Makie's layout
# and rendering pipeline. Executing representative calls here caches that
# compiled code in the package image. Every section is wrapped in try/catch
# so precompilation also succeeds on headless machines without a display.
# ---------------------------------------------------------------------------

function _precompile_sim_params(dynamic::Bool; A::Float64 = 0.001, w0::Float64 = 0.0)
    return Dict{String,Any}(
        "N" => 10, "Sp4" => 1.0, "k0" => 1e12, "Beta" => 0.0,
        "tau_b" => 0.0, "tau_s" => 0.0, "gamma" => 2.0,
        "A" => A, "w0" => w0, "psi" => 1.5707963267948966,
        "T_min" => 0.0, "T_max" => dynamic ? 0.1 : 1.0,
        "N_T" => 3, "dT" => dynamic ? 0.05 : 0.5,
        "T_sim_max" => 60.0, "dynamic" => dynamic,
    )
end

# Small inference workload to precompile the objective closure, finite-difference
# gradients/Hessians, Optim.LBFGS and multistart paths. Wrapped in try/catch by
# the caller so a non-converged sim can never break precompilation.
function _precompile_inference_workload()
    sim = SimParams(T_min = 0.0, T_max = 0.05, N_T = 6, T_sim_max = 20.0, dynamic = true)
    ext = ExternalParams(A = 0.001, w0 = 1.0, psi = pi / 2)
    gt_int = Dict{String,Any}(
        "N" => 6, "Sp4" => 1.5, "k0" => 1e12, "Beta" => 0.0,
        "tau_b" => 0.0, "tau_s" => 0.5, "gamma" => 2.0, "bool_EI" => true,
    )
    gt_ip, _, _ = params_from_dict(gt_int; initial_kind = "Proximal bend")
    gt_states = Float64.(run_simulation(gt_ip, ext, sim).states)
    eng = InferenceEngine(
        ground_truths = [gt_states],
        ext_params_list = [ext],
        sim_params_list = [sim],
        initial_kind = "Proximal bend",
        options = Optim.Options(iterations = 5, g_tol = 1e-6, show_trace = false),
    )
    infer(eng, Dict("Sp4" => 1.2, "gamma" => 1.8), gt_int, ["Sp4", "gamma"])
    # Exercise FD Hessian and multistart paths with tiny budgets.
    keys = ["Sp4", "gamma"]
    obj = _make_objective(eng, gt_int, keys)
    fd_hessian(obj, [1.4, 2.1])
    multistart_lbfgs(obj, [1.0, 1.0], [0.01, 0.01], [100.0, 100.0];
                    n_starts = 1, seed = 1,
                    options = Optim.Options(iterations = 3, g_tol = 1e-6))
    return nothing
end

@setup_workload begin
    @compile_workload begin
        # Static equilibrium (NLsolve + finite-difference Jacobian + eigvals),
        # dynamic FBDF integration with sampled flow, and the no-flow path.
        # Also compiles JSON serialisation of traces.
        for params in (_precompile_sim_params(false),
                       _precompile_sim_params(true; w0 = 1.0),
                       _precompile_sim_params(true; A = 0.0, w0 = 0.0))
            try
                trace = run_simulation(params, "Straight")
                _ = trace_to_json(trace)
                _ = trace_from_dict(JSON3.read(trace_to_json(trace)))
            catch
            end
        end
        # Inference path: warm up the objective closure, finite-difference
        # gradients/Hessians, Optim.LBFGS and multistart so the first real
        # inference does not pay JIT cost. Uses a small, dynamic, proximal-bend
        # config; wrapped in try/catch so precompilation is robust.
        try
            _precompile_inference_workload()
        catch
        end
        # GUI construction and rendering of every view. Uses an invisible
        # GLMakie screen so it also works without a display server; note
        # `_build_gui` itself never spawns the simulation worker (only
        # `_launch_gui` pre-spawns it), so nothing runs in parallel here.
        try
            _ensure_gui_loaded()
            Base.invokelatest() do
                GLMakie.activate!(visible = false)
                fig, app = _build_gui()
                screen = Base.display(fig; visible = false)
                trace = run_simulation(_precompile_sim_params(true; w0 = 1.0), "Straight")
                app.trace = trace
                app.tip = tip_data(trace)
                app.pca = fit_pca(trace.nodes; n_modes = 3)
                app.fourier = spatial_fourier(trace.nodes)
                app.frame = 1
                for mode in VIEW_MODES
                    _select_menu!(app.view_menu, mode, VIEW_MODES)
                    _render_view!(app)
                    try
                        Makie.save(IOBuffer(), fig)
                    catch
                        try
                            GLMakie.colorbuffer(fig.scene)
                        catch
                        end
                    end
                end
                GLMakie.closeall()
            end
        catch
        end
    end
end

end # module RheoFlag
