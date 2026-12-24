#!/usr/bin/env julia
"""Persistent inference worker server for the RheoFlag Julia GUI.

Protocol: one JSON object per line on stdin/stdout.

Startup: warms up the inference code paths (objective closure, finite-difference
gradients/Hessians, Optim.LBFGS, multistart) so JIT compilation is paid before
the first real request, then emits `{"event": "ready"}`.

Request:  `{"seq": <int>, "config": <InferenceConfig dict>}`

Responses (streamed on stdout):
  `{"event":"progress","seq":int,"point":int,"pass":int,"iter":int,"loss":float,"x":[...]}`
      live loss trace during one optimization (throttled).
  `{"event":"row","seq":int,"row":{...}}`
      one completed (pass, int_idx, ext_idx) result, emitted as soon as ready.
  `{"event":"result","seq":int,"status":"ok","n_rows":int}`
      all grid points processed.
  `{"event":"error","seq":int,"error":"string"}`
      fatal error for this request.

The GUI cancels a long run by killing this process and spawning a new one
(same pattern as `scripts/worker_server.jl` for the forward GUI).
"""

using RheoFlag
using Optim
using JSON3
using Printf

const RF = RheoFlag

# ---------------------------------------------------------------------------
# Warm-up: pay the JIT cost once at startup so the first GUI run is fast.
# ---------------------------------------------------------------------------

function _warmup()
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
        options = Optim.Options(iterations = 3, g_tol = 1e-6, show_trace = false),
    )
    keys = ["Sp4", "gamma"]
    infer(eng, Dict("Sp4" => 1.2, "gamma" => 1.8), gt_int, keys)
    obj = RF._make_objective(eng, gt_int, keys)
    try
        RF.fd_hessian(obj, [1.4, 2.1])
    catch
    end
    try
        multistart_lbfgs(obj, [1.0, 1.0], [0.01, 0.01], [100.0, 100.0];
                        n_starts = 1, seed = 1,
                        options = Optim.Options(iterations = 2, g_tol = 1e-6))
    catch
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Progress emitter (throttled so fast static grid points don't flood the pipe).
# ---------------------------------------------------------------------------

mutable struct ProgressEmitter
    last_emit::Ref{Float64}
    min_interval::Float64
    seq::Int
    point::Int
    pass_idx::Int
end
ProgressEmitter(seq::Int) = ProgressEmitter(Ref(0.0), 0.15, seq, 0, 0)

function (pe::ProgressEmitter)(iter::Int, x::AbstractVector, loss::Float64)
    now = time()
    if iter > 0 && (now - pe.last_emit[]) < pe.min_interval[]
        return nothing
    end
    pe.last_emit[] = now
    line = JSON3.write(Dict{String,Any}(
        "event" => "progress", "seq" => pe.seq, "point" => pe.point,
        "pass" => pe.pass_idx, "iter" => iter, "loss" => Float64(loss),
        "x" => Float64.(x)))
    println(stdout, line); flush(stdout)
    return nothing
end

# ---------------------------------------------------------------------------
# Config parsing helpers
# ---------------------------------------------------------------------------

"""Resolve a data_filter spec (String) to a `w0 -> Bool`."""
function _resolve_data_filter(df)
    if df === nothing || df == "all" || df == ""
        return w0 -> true
    elseif df == "w0_eq_0"
        return w0 -> w0 == 0.0
    elseif df == "w0_gt_0"
        return w0 -> w0 != 0.0
    elseif isa(df, AbstractString)
        return w0 -> true  # unknown named filter: pass-all
    else
        return df  # assume callable
    end
end

"""Cartesian product of named ranges: [Dict(name=>value, ...), ...]."""
function _grid_combos(ranges::Dict{String,Vector{Any}})
    names = collect(keys(ranges))
    if isempty(names)
        return [Dict{String,Any}()]
    end
    vals = [ranges[n] for n in names]
    combos = Dict{String,Any}[]
    function rec(i::Int, acc::Dict{String,Any})
        if i > length(names)
            push!(combos, copy(acc))
            return nothing
        end
        n = names[i]
        for v in vals[i]
            acc[n] = v
            rec(i + 1, acc)
        end
        delete!(acc, n)
        return nothing
    end
    rec(1, Dict{String,Any}())
    return combos
end

"""Build external params from an ext combo dict (+ fixed fields from config)."""
function _make_ext(combo::Dict{String,Any}, cfg::Dict{String,Any})
    A = Float64(get(combo, "A", get(cfg, "A", 1e-3)))
    w0 = Float64(get(combo, "w0", get(cfg, "w0", 0.0)))
    psi = Float64(get(combo, "psi", get(cfg, "psi", pi / 2)))
    Lambdas = get(combo, "Lambdas", get(cfg, "Lambdas", nothing))
    Zetas = get(combo, "Zetas", get(cfg, "Zetas", nothing))
    return ExternalParams(A = A, w0 = w0, psi = psi,
                          Lambdas = Lambdas, Zetas = Zetas)
end

"""Build sim params from config."""
function _make_sim(cfg::Dict{String,Any})
    dynamic = Bool(get(cfg, "dynamic", false))
    return SimParams(
        T_min = Float64(get(cfg, "T_min", 0.0)),
        T_max = Float64(get(cfg, "T_max", dynamic ? 0.05 : 1.0)),
        N_T = Int(get(cfg, "N_T", dynamic ? 11 : 1)),
        T_sim_max = Float64(get(cfg, "T_sim_max", dynamic ? 20.0 : 300.0)),
        dynamic = dynamic,
    )
end

# ---------------------------------------------------------------------------
# Core: run one (pass, int_idx, ext_idx) inference and return a row dict.
# ---------------------------------------------------------------------------

function _run_one_pass(eng::InferenceEngine, gt_int::Dict{String,Any},
                       pass_spec::PassSpec, guess::Dict{String,Float64},
                       cfg::Dict{String,Any}, emit::ProgressEmitter)
    keys = collect(String, pass_spec.params)
    # fixed_params merged into GT so they are held at the fixed value and
    # excluded from param_keys (matches Python run_passes semantics).
    gt_for_pass = Dict{String,Any}(gt_int)
    for (k, v) in pass_spec.fixed_params
        gt_for_pass[k] = Float64(v)
    end
    # Initial guess: user-supplied, else Python-convention default.
    x0_guess = Dict{String,Float64}()
    for k in keys
        if haskey(guess, k)
            x0_guess[k] = Float64(guess[k])
        elseif startswith(k, "Sp")
            x0_guess[k] = 1e-1
        else
            x0_guess[k] = 0.0
        end
    end

    compute_hessian = Bool(get(cfg, "compute_hessian", true))
    eng2 = InferenceEngine(
        ground_truths = eng.ground_truths,
        ext_params_list = eng.ext_params_list,
        sim_params_list = eng.sim_params_list,
        initial_kind = eng.initial_kind,
        options = eng.options,
        compute_hessian = compute_hessian,
    )

    stderr = nothing
    optimizer = String(get(cfg, "optimizer", "lbfgs"))
    if optimizer == "multistart"
        lo = Float64[]; hi = Float64[]
        b = get(cfg, "bounds", Dict{String,Any}())
        for k in keys
            kb = get(b, k, Dict{String,Any}("lo" => 1e-3, "hi" => 1e3))
            push!(lo, Float64(get(kb, "lo", 1e-3)))
            push!(hi, Float64(get(kb, "hi", 1e3)))
        end
        x0v = clamp.(Float64[x0_guess[k] for k in keys], lo, hi)
        n_starts = Int(get(cfg, "n_starts", 3))
        objective = RF._make_objective(eng2, gt_for_pass, keys)
        best = multistart_lbfgs(objective, x0v, lo, hi;
                                n_starts = n_starts, seed = Int(get(cfg, "seed", 7)),
                                options = eng2.options)
        best === nothing && error("multistart_lbfgs returned nothing")
        minimizer = Optim.minimizer(best)
        minimum_val = Float64(Optim.minimum(best))
        converged = Bool(Optim.converged(best))
        n_iter = Int(Optim.iterations(best))
        message = try string(Optim.message(best)) catch; string(best) end
        inferred = Dict{String,Float64}(k => Float64(minimizer[i])
                                        for (i, k) in enumerate(keys))
    else
        res = infer(eng2, x0_guess, gt_for_pass, keys;
                    progress_callback = (iter, x, f) -> pe(iter, x, f))
        inferred = res.params
        minimum_val = Float64(res.loss)
        converged = Bool(res.converged)
        n_iter = Int(res.n_iter)
        message = res.message
        stderr = res.std_errors
    end

    return (inferred = inferred, loss = minimum_val, converged = converged,
            n_iter = n_iter, message = message, stderr = stderr)
end

# ---------------------------------------------------------------------------
# Request handler
# ---------------------------------------------------------------------------

function _handle_request(seq::Int, cfg::Dict{String,Any})
    N = Int(get(cfg, "N", 10))
    initial_kind = String(get(cfg, "initial_kind", "Proximal bend"))
    sim = _make_sim(cfg)
    fixed_int = Dict{String,Any}()
    for (k, v) in get(cfg, "fixed_int_params", Dict{String,Any}())
        fixed_int[String(k)] = v
    end

    int_ranges = get(cfg, "int_param_ranges", Dict{String,Vector{Any}}("Sp4" => [1.0]))
    int_ranges = Dict(String(k) => Vector{Any}(v) for (k, v) in int_ranges)
    int_combos = _grid_combos(int_ranges)

    ext_ranges = get(cfg, "ext_param_ranges", Dict{String,Vector{Any}}("A" => [1e-3], "w0" => [0.0]))
    ext_ranges = Dict(String(k) => Vector{Any}(v) for (k, v) in ext_ranges)
    ext_combos = _grid_combos(ext_ranges)

    # Passes.
    passes_spec = get(cfg, "passes", nothing)
    if passes_spec !== nothing
        passes = PassSpec[]
        for ps in passes_spec
            name = String(get(ps, "name", "Pass"))
            params = collect(String, get(ps, "params", String[]))
            df = _resolve_data_filter(get(ps, "data_filter", nothing))
            fp = Dict{String,Float64}()
            for (k, v) in get(ps, "fixed_params", Dict{String,Any}())
                fp[String(k)] = Float64(v)
            end
            push!(passes, PassSpec(name, params, df, fp))
        end
    else
        elastic = collect(String, get(cfg, "elastic_params", ["Sp4"]))
        viscous = collect(String, get(cfg, "viscous_params", ["tau_b", "tau_s"]))
        passes = elastic_viscous_passes(elastic, viscous)
    end

    guess = Dict{String,Float64}()
    for (k, v) in get(cfg, "guess", Dict{String,Any}())
        guess[String(k)] = Float64(v)
    end

    pe = ProgressEmitter(seq)
    n_rows = 0
    point_idx = 0
    opt_kwargs = Dict{Symbol,Any}(
        :iterations => Int(get(get(cfg, "options", Dict{String,Any}()), "iterations", 200)),
        :g_tol => Float64(get(get(cfg, "options", Dict{String,Any}()), "g_tol", 1e-6)),
        :show_trace => false)
    for ic in int_combos
        int_params = Dict{String,Any}(fixed_int)
        for (k, v) in ic
            int_params[k] = v
        end
        for (k, v) in Dict("N" => N, "k0" => 1e12, "Beta" => 0.0,
                           "tau_b" => 0.0, "tau_s" => 0.0, "gamma" => 2.0,
                           "bool_EI" => true)
            haskey(int_params, k) || (int_params[k] = v)
        end
        int_params["N"] = N
        gt_ip, _, _ = params_from_dict(int_params; initial_kind = initial_kind)
        for ec in ext_combos
            point_idx += 1
            pe.point = point_idx
            ext = _make_ext(ec, cfg)
            w0 = Float64(get(ec, "w0", 0.0))
            gt_trace = run_simulation(gt_ip, ext, sim)
            gt_states = Float64.(gt_trace.states)
            eng = InferenceEngine(
                ground_truths = [gt_states],
                ext_params_list = [ext],
                sim_params_list = [sim],
                initial_kind = initial_kind,
                options = Optim.Options(; opt_kwargs...),
                compute_hessian = Bool(get(cfg, "compute_hessian", true)),
            )
            for (pi, pass) in enumerate(passes)
                pe.pass_idx = pi
                if pass.data_filter !== nothing && !Bool(pass.data_filter(w0))
                    continue
                end
                try
                    out = _run_one_pass(eng, int_params, pass, guess, cfg, pe)
                    row = Dict{String,Any}(
                        "pass_name" => pass.name,
                        "point" => point_idx,
                        "ext_idx" => point_idx - 1,
                        "inferred_params" => out.inferred,
                        "loss" => Float64(out.loss),
                        "converged" => Bool(out.converged),
                        "message" => out.message,
                        "n_iter" => Int(out.n_iter),
                        "int_true" => Dict(k => Float64(int_params[k])
                                           for k in pass.params if haskey(int_params, k)),
                        "ext" => Dict("A" => ext.A, "w0" => ext.w0, "psi" => ext.psi),
                    )
                    n_rows += 1
                    line = JSON3.write(Dict{String,Any}("event" => "row", "seq" => seq,
                                                      "point" => point_idx, "pass" => pi,
                                                      "row" => row))
                    println(stdout, line); flush(stdout)
                catch err
                    err_row = Dict{String,Any}(
                        "pass_name" => pass.name, "point" => point_idx,
                        "ext_idx" => point_idx - 1,
                        "inferred_params" => Dict{String,Float64}(),
                        "loss" => Inf, "converged" => false,
                        "message" => "error: $(sprint(showerror, err)[1:min(end,200)])",
                        "n_iter" => 0, "int_true" => Dict{String,Float64}(),
                        "ext" => Dict("A" => ext.A, "w0" => ext.w0, "psi" => ext.psi),
                    )
                    line = JSON3.write(Dict{String,Any}("event" => "row", "seq" => seq,
                                                      "point" => point_idx, "pass" => pi,
                                                      "row" => err_row))
                    println(stdout, line); flush(stdout)
                end
            end
        end
    end

    line = JSON3.write(Dict{String,Any}("event" => "result", "seq" => seq, "status" => "ok",
                                        "n_rows" => n_rows, "n_points" => point_idx))
    println(stdout, line); flush(stdout)
    return nothing
end

function main()
    try
        _warmup()
    catch err
        println(stderr, "inference worker warmup failed: ", sprint(showerror, err))
        flush(stderr)
    end
    println(stdout, JSON3.write(Dict{String,Any}("event" => "ready"))); flush(stdout)

    for line in eachline(stdin)
        stripped = strip(line)
        isempty(stripped) && continue
        seq = 0
        try
            payload = JSON3.read(stripped)
            seq = Int(get(payload, "seq", 0))
            cfg_raw = get(payload, "config", nothing)
            cfg_raw === nothing && throw(ArgumentError("Request must contain 'config'."))
            cfg = Dict{String,Any}(string(k) => v for (k, v) in pairs(cfg_raw))
            _handle_request(seq, cfg)
        catch err
            println(stdout, JSON3.write(Dict{String,Any}("event" => "error", "seq" => seq,
                                                         "error" => sprint(showerror, err))))
            flush(stdout)
        end
    end
    return nothing
end

main()
