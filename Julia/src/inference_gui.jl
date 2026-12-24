"""Native Makie live visualisation GUI for RheoFlag inverse problems.

Mirrors the Python `inference/inverse_gui` (Qt) in structure: ground-truth
setup, multi-pass specification, optimizer options, Run/Cancel, a results
table and live plots.

Responsiveness is handled the same way as the forward GUI (`gui.jl`): the
inference itself runs in a **separate worker process**
(`scripts/worker_server_inference.jl`) over JSON lines on stdin/stdout, so the
Makie render loop never blocks while an optimization (many finite-difference
simulations) is in flight. Cancelling kills the worker and the next Run
spawns a fresh one, amortising startup/JIT across clicks.
"""

using JSON3
using Printf

const RF = RheoFlag

# ---------------------------------------------------------------------------
# Ground-truth / inference parameters exposed in the GUI.
# Subset of PARAM_SPECS (schema.jl) most relevant to inverse problems.
# ---------------------------------------------------------------------------

const INFER_PARAM_KEYS = [
    "Sp4", "gamma", "k0", "Beta", "tau_b", "tau_s",   # internal
    "A", "w0", "psi",                                 # external
    "N",
]

_param_spec(key::AbstractString) = findfirst(s -> s.key == key, PARAM_SPECS) === nothing ?
    nothing : PARAM_SPECS[findfirst(s -> s.key == key, PARAM_SPECS)]

# Default ground-truth values used when a param is not otherwise specified.
const INFER_DEFAULTS = Dict{String,Float64}(
    "Sp4" => 1.0, "gamma" => 2.0, "k0" => 1e13, "Beta" => 0.0,
    "tau_b" => 0.0, "tau_s" => 0.0, "A" => 1e-3, "w0" => 0.0,
    "psi" => pi / 2, "N" => 10.0,
)

# ---------------------------------------------------------------------------
# Application state
# ---------------------------------------------------------------------------

@kwdef mutable struct InferenceApp
    fig::Any
    left::Any
    right::Any
    tabs::Any
    # widgets
    gt_mode_menu::Any          # "Synthetic" / "Load file"
    dynamic_cb::Any
    initial_kind_menu::Any
    optimizer_menu::Any        # "lbfgs" / "multistart"
    hessian_cb::Any
    n_starts_slider::Any
    passes_grid::Any
    pass_rows::Vector{Any}     # per-pass widget tuples
    run_btn::Any
    cancel_btn::Any
    status_label::Any
    note_label::Any
    iter_label::Any
    # param editors: key -> (slider, textbox)
    param_sliders::Dict{String,Any}
    param_boxes::Dict{String,Any}
    param_values::Dict{String,Float64}
    # passes (authoritative list, synced from widgets on Run)
    passes::Vector{PassSpec}
    # worker
    running::Bool
    cancel_requested::Bool
    proc::Any
    proc_in::Any
    seq::Int
    pending_seq::Int
    errfile::String
    tmpdir::String
    worker_script::String
    project_dir::String
    # live plots (Observable backed)
    loss_x::Observable{Vector{Float64}}
    loss_y::Observable{Vector{Float64}}
    loss_line::Any
    infer_x::Observable{Vector{Float64}}
    infer_y::Observable{Vector{Float64}}
    infer_scatter::Any
    true_line::Any
    infer_pts::Any
    true_pts::Any
    # results
    results::Vector{Dict{String,Any}}
    table_grid::Any
end

# ---------------------------------------------------------------------------
# Small widget helpers
# ---------------------------------------------------------------------------

"""Short status string from an Optim-style message."""
function _short_message(msg::AbstractString)
    isempty(msg) && return ""
    m = strip(msg)
    if occursin("success", m, ignorecase = true) || occursin("converged", m, ignorecase = true)
        return "converged"
    end
    firstline = split(m, '\n')[1]
    return isempty(firstline) ? m[1:min(end, 60)] : firstline[1:min(end, 60)]
end

"""Build one parameter editor row: label | slider | value box."""
function _param_row!(parent, spec::ParameterSpec, value::Float64, row::Int)
    label = Label(parent[row, 1], _plain_upper(spec.label); fontsize = 10,
                  tellwidth = false, tellheight = false)
    slider = _dark_slider(parent[row, 2];
                          range = range(0.0; stop = 1.0, length = 200),
                          startvalue = value_to_position(spec, value))
    box = Textbox(parent[row, 3]; stored_string = format_value(spec, value),
                  fontsize = 11, tellwidth = false, tellheight = false,
                  width = 70)
    return (label, slider, box)
end

"""Current float value of a spec from slider+box (box wins if focused/edited)."""
function _read_param(app::InferenceApp, key::String)
    spec = _param_spec(key)
    spec === nothing && return get(app.param_values, key, 0.0)
    box = app.param_boxes[key]
    txt = strip(String(box.stored_string[]))
    try
        v = parse_value(spec, txt)
        return Float64(v)
    catch
        return Float64(app.param_values[key])
    end
end

# ---------------------------------------------------------------------------
# Worker management (mirrors gui.jl's _ensure_worker! / _worker_reader!)
# ---------------------------------------------------------------------------

function _drop_worker!(app::InferenceApp)
    if app.proc_in !== nothing
        try
            close(app.proc_in)
        catch
        end
    end
    app.proc_in = nothing
    app.proc = nothing
    return nothing
end

function _kill_worker!(app::InferenceApp)
    if app.proc !== nothing
        try
            kill(app.proc, 9)
        catch
        end
    end
    _drop_worker!(app)
    return nothing
end

function _ensure_worker!(app::InferenceApp)
    app.proc === nothing || return true
    _drop_worker!(app)
    errf = joinpath(app.tmpdir, "inference_worker_stderr.txt")
    app.errfile = errf
    in_pipe = Pipe()
    out_pipe = Pipe()
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(app.project_dir) $(app.worker_script)`
    new_proc = run(pipeline(cmd; stdin = in_pipe, stdout = out_pipe, stderr = errf),
                   wait = false)
    close(in_pipe.out)
    close(out_pipe.in)
    app.proc = new_proc
    app.proc_in = in_pipe.in
    @async _inference_reader!(app, new_proc, out_pipe.out)
    return true
end

"""
Reader task for the inference worker: parses stdout lines and updates the GUI.
No-ops if superseded by a respawn.
"""
function _inference_reader!(app::InferenceApp, proc, io)
    try
        for line in eachline(io)
            try
                _handle_line!(app, line)
            catch err
                if app.running
                    app.running = false
                    app.pending_seq = 0
                    _set_status!(app, "Inference error: " *
                                 sprint(showerror, err)[1:min(end, 300)])
                end
            end
        end
    catch
    end
    if app.proc === proc && app.running
        app.running = false
        app.pending_seq = 0
        if app.cancel_requested
            app.cancel_requested = false
            _set_status!(app, "Inference #$(app.seq) cancelled.")
        else
            tail = ""
            try
                isfile(app.errfile) && (tail = strip(read(app.errfile, String)))
            catch
            end
            isempty(tail) && (tail = "Inference worker exited unexpectedly.")
            _set_status!(app, "Inference #$(app.seq) failed: " * tail)
        end
        _drop_worker!(app)
    end
    return nothing
end

"""Send one inference request to the worker."""
function _start_inference!(app::InferenceApp, cfg::Dict{String,Any})
    app.running && return false
    _ensure_worker!(app) || return false
    app.seq += 1
    seq = app.seq
    app.pending_seq = seq
    app.running = true
    app.cancel_requested = false
    empty!(app.loss_x[]); empty!(app.loss_y[])
    _set_status!(app, "Inference #$seq running…")
    try
        println(app.proc_in, JSON3.write(Dict("seq" => seq, "config" => cfg)))
        flush(app.proc_in)
    catch err
        app.running = false
        app.pending_seq = 0
        _drop_worker!(app)
        _set_status!(app, "Inference #$seq failed to send: " *
                      sprint(showerror, err)[1:min(end, 300)])
        return false
    end
    return true
end

function _cancel_inference!(app::InferenceApp)
    if !app.running
        _set_status!(app, "No inference is running.")
        return nothing
    end
    seq = app.seq
    app.cancel_requested = true
    app.running = false
    app.pending_seq = 0
    _kill_worker!(app)
    # Finalise immediately: the worker reader may be stale (we just dropped the
    # worker), so don't wait for it to notice EOF.
    _set_status!(app, "Inference #$seq cancelled.")
    return nothing
end

# ---------------------------------------------------------------------------
# Config building from widgets
# ---------------------------------------------------------------------------

function _passes_from_widgets(app::InferenceApp)
    passes = PassSpec[]
    for row in app.pass_rows
        name = String(row[1].text[])   # textbox
        params = collect(String, split(strip(String(row[2].text[])), ','; keepempty = false))
        params = filter(!isempty, params)
        fixed = Dict{String,Float64}()
        for kv in split(strip(String(row[3].text[])), ','; keepempty = false)
            kv = strip(kv)
            isempty(kv) && continue
            parts = split(kv, '='; limit = 2)
            if length(parts) == 2
                k = strip(String(parts[1])); v = tryparse(Float64, strip(String(parts[2])))
                if k !== nothing && v !== nothing
                    fixed[k] = v
                end
            end
        end
        df = String(row[4].selection[])  # "all"/"w0_eq_0"/"w0_gt_0"
        push!(passes, PassSpec(name, params, _df_from_name(df), fixed))
    end
    return isempty(passes) ? elastic_viscous_passes(["Sp4"], ["tau_b", "tau_s"]) : passes
end

_df_from_name(name::AbstractString) = _resolve_data_filter(name)
_resolve_data_filter(df::AbstractString) = begin
    if df == "all" || df == ""
        w0 -> true
    elseif df == "w0_eq_0"
        w0 -> w0 == 0.0
    elseif df == "w0_gt_0"
        w0 -> w0 != 0.0
    else
        w0 -> true
    end
end

function _build_inference_config(app::InferenceApp)
    dynamic = Bool(app.dynamic_cb.checked[])
    initial_kind = String(app.initial_kind_menu.selection[])
    int_ranges = Dict{String,Vector{Any}}()
    ext_ranges = Dict{String,Vector{Any}}()
    fixed_int = Dict{String,Any}()
    for key in INFER_PARAM_KEYS
        spec = _param_spec(key)
        spec === nothing && continue
        val = _read_param(app, key)
        app.param_values[key] = val
        if key == "N"
            continue  # N handled separately
        end
        # Ground truth is synthetic: each inferred/varied int param is a single
        # value (grid of one by default). External A/w0 are single values too;
        # the GUI can be extended to sweep them, but Figure 5 uses single A per
        # run with separate runs per A.
        if key in ("Sp4", "gamma", "k0", "Beta", "tau_b", "tau_s")
            fixed_int[key] = val
        else
            fixed_int[key] = val  # A, w0, psi go into ext below
        end
    end
    N = Int(round(_read_param(app, "N")))
    # External grid: the default two-pass elastic/viscous inference needs a
    # quiescent point (w0 == 0, for Elastic) and a flowing point (w0 != 0, for
    # Viscous). Include both so every pass has data; a single w0 would silently
    # filter one pass out. A stays a single value unless extended to a sweep.
    w0_editor = _read_param(app, "w0")
    w0_positive = w0_editor > 0 ? w0_editor : 0.5
    cfg = Dict{String,Any}(
        "N" => N,
        "initial_kind" => initial_kind,
        "dynamic" => dynamic,
        "T_min" => 0.0,
        "T_max" => dynamic ? 0.05 : 1.0,
        "N_T" => dynamic ? 11 : 1,
        "T_sim_max" => dynamic ? 20.0 : 300.0,
        "int_param_ranges" => Dict{String,Vector{Any}}("Sp4" => [_read_param(app, "Sp4")]),
        "ext_param_ranges" => Dict{String,Vector{Any}}(
            "A" => [_read_param(app, "A")],
            "w0" => [0.0, w0_positive]),
        "fixed_int_params" => fixed_int,
        "passes" => [Dict{String,Any}(
            "name" => p.name, "params" => p.params,
            "data_filter" => (p.data_filter === nothing ? "all" :
                               (p.data_filter(0.0) ? "w0_eq_0" : "w0_gt_0")),
            "fixed_params" => Dict(k => v for (k, v) in p.fixed_params)) for p in app.passes],
        "compute_hessian" => Bool(app.hessian_cb.checked[]),
        "optimizer" => String(app.optimizer_menu.selection[]),
        "n_starts" => Int(round(app.n_starts_slider.value[])),
        "guess" => Dict{String,Any}(),
        "options" => Dict{String,Any}("iterations" => 200, "g_tol" => 1e-6),
    )
    # initial guess: current param values for inferred keys.
    for p in app.passes
        for k in p.params
            cfg["guess"][k] = get(app.param_values, k, 0.0)
        end
    end
    return cfg
end

# ---------------------------------------------------------------------------
# Line handling + rendering
# ---------------------------------------------------------------------------

function _set_status!(app::InferenceApp, text::AbstractString)
    app.status_label.text[] = _plain_text(text)
    return nothing
end

function _set_note!(app::InferenceApp, text::AbstractString)
    app.note_label !== nothing && (app.note_label.text[] = _plain_text(text))
    return nothing
end

function _handle_line!(app::InferenceApp, line::AbstractString)
    obj = JSON3.read(line)
    seq_raw = _json_get(obj, "seq", 0)
    seq = seq_raw === nothing ? 0 : Int(seq_raw)
    # Ignore stale responses after a cancel/respawn.
    if !app.running || seq != app.pending_seq
        return nothing
    end
    event = String(_json_get(obj, "event", "row"))
    if event == "progress"
        iter = Int(_json_get(obj, "iter", 0))
        loss = Float64(_json_get(obj, "loss", NaN))
        push!(app.loss_x[], Float64(iter))
        push!(app.loss_y[], loss)
        app.loss_x[] = app.loss_x[]
        app.loss_y[] = app.loss_y[]
        app.iter_label.text[] = "iter $iter  loss = $(@sprintf("%.3e", loss))"
        return nothing
    elseif event == "row"
        row = _json_get(obj, "row", nothing)
        row === nothing && return nothing
        push!(app.results, Dict{String,Any}(
            "pass_name" => String(_json_get(row, "pass_name", "")),
            "point" => Int(_json_get(row, "point", 0)),
            "ext_idx" => Int(_json_get(row, "ext_idx", 0)),
            "inferred" => Dict(k => Float64(v) for (k, v) in
                               pairs(_json_get(row, "inferred_params", Dict{String,Any}()))),
            "loss" => Float64(_json_get(row, "loss", NaN)),
            "converged" => Bool(_json_get(row, "converged", false)),
            "message" => String(_json_get(row, "message", "")),
            "n_iter" => Int(_json_get(row, "n_iter", 0)),
            "int_true" => Dict(k => Float64(v) for (k, v) in
                               pairs(_json_get(row, "int_true", Dict{String,Any}()))),
            "ext" => Dict(k => Float64(v) for (k, v) in
                          pairs(_json_get(row, "ext", Dict{String,Any}()))),
        ))
        _render_results!(app)
        _render_plot!(app)
        return nothing
    elseif event == "result"
        app.running = false
        app.pending_seq = 0
        n_rows = Int(_json_get(obj, "n_rows", 0))
        _set_status!(app, "Inference #$seq finished — $n_rows result(s).")
        _render_plot!(app)
        _drop_worker!(app)
        return nothing
    elseif event == "error"
        app.running = false
        app.pending_seq = 0
        _set_status!(app, "Inference #$seq failed: " *
                      String(_json_get(obj, "error", "unknown error"))[1:min(end, 300)])
        _drop_worker!(app)
        return nothing
    end
    return nothing
end

"""Rebuild the results table grid from `app.results`."""
function _render_results!(app::InferenceApp)
    empty!(app.table_grid.content)
    header = ["Pass", "A", "w0", "Param", "Inferred", "True", "σ", "Conv.", "Iters"]
    for (j, h) in enumerate(header)
        app.table_grid[1, j] = Label(app.table_grid[1, j], h;
                                     fontsize = 10, font = :bold,
                                     tellwidth = false, tellheight = false)
    end
    for (i, r) in enumerate(app.results)
        rr = i + 1
        vals = [r["pass_name"], @sprintf("%.1e", get(r["ext"], "A", NaN)),
                @sprintf("%.1e", get(r["ext"], "w0", NaN)),
                first(keys(r["inferred"])),
                @sprintf("%.6g", first(values(r["inferred"]))),
                @sprintf("%.6g", first(values(r["int_true"]))),
                r["converged"] ? "✓" : "✗", string(r["n_iter"])]
        # sigma omitted here (kept compact); shown in plot tooltip via results.
        for (j, v) in enumerate(vals)
            col = r["converged"] ? C_TEXT : C_MUTED
            app.table_grid[rr, j] = Label(app.table_grid[rr, j], string(v);
                                          fontsize = 10, tellwidth = false,
                                          tellheight = false, color = col)
        end
    end
    return nothing
end

"""Update the live plots from `app.results` and the loss trace."""
function _render_plot!(app::InferenceApp)
    # Loss vs iteration: the line was created with the loss_x/loss_y observables,
    # which _handle_line! already updates in place, so no manual re-binding here.
    # Inferred vs true (scatter): one point per result row.
    pts = Point2f[]
    true_vals = Float64[]
    for r in app.results
        inf = r["inferred"]; tru = r["int_true"]
        if !isempty(inf) && !isempty(tru)
            k = first(keys(inf))
            push!(pts, Point2f(Float64(r["point"]), Float64(inf[k])))
            push!(true_vals, Float64(tru[k]))
        end
    end
    app.infer_pts[] = pts
    # True reference line across the x range (mean inferred value).
    if !isempty(pts)
        xs = [p[1] for p in pts]
        t = mean(true_vals)
        app.true_pts[] = Point2f[(minimum(xs), t), (maximum(xs), t)]
    else
        app.true_pts[] = Point2f[]
    end
    return nothing
end

# ---------------------------------------------------------------------------
# GUI construction
# ---------------------------------------------------------------------------

function _pass_row_widgets(app::InferenceApp, pass::PassSpec)
    g = app.passes_grid
    r = length(g.content) ÷ 5 + 2   # rough row (5 cols per pass row)
    # name
    name_box = Textbox(g[r, 1]; stored_string = pass.name, fontsize = 10,
                       tellwidth = false, tellheight = false, width = 90)
    # params
    params_box = Textbox(g[r, 2]; stored_string = join(pass.params, ", "), fontsize = 10,
                         tellwidth = false, tellheight = false, width = 110)
    # fixed
    fixed_txt = isempty(pass.fixed_params) ? "" : join(["$k=$v" for (k, v) in pass.fixed_params], ", ")
    fixed_box = Textbox(g[r, 3]; stored_string = fixed_txt, fontsize = 10,
                        tellwidth = false, tellheight = false, width = 110)
    # filter
    df_name = pass.data_filter === nothing ? "all" :
              (pass.data_filter(0.0) ? "w0_eq_0" : "w0_gt_0")
    filter_menu = Menu(g[r, 4]; options = ["all", "w0_eq_0", "w0_gt_0"],
                       default = df_name, fontsize = 10, tellwidth = false)
    # remove
    rem_btn = _dark_button(g[r, 5]; label = "✕", fontsize = 10,
                           buttoncolor = C_SURFACE, labelcolor = C_RED)
    return (name_box, params_box, fixed_box, filter_menu, rem_btn)
end

function _rebuild_passes_grid!(app::InferenceApp)
    empty!(app.passes_grid.content)
    # header
    for (j, h) in enumerate(["Name", "Params", "Fixed", "Filter (w0)", ""])
        app.passes_grid[1, j] = Label(app.passes_grid[1, j], h;
                                      fontsize = 10, font = :bold,
                                      tellwidth = false, tellheight = false)
    end
    empty!(app.pass_rows)
    for (i, p) in enumerate(app.passes)
        widgets = _pass_row_widgets(app, p)
        push!(app.pass_rows, widgets)
        # wire remove button
        rem = widgets[5]
        on(rem.clicks) do _
            idx = findfirst(==(widgets), app.pass_rows)
            if idx !== nothing
                deleteat!(app.passes, idx)
                _rebuild_passes_grid!(app)
            end
        end
    end
    return nothing
end

"""Build a parameter editor for `key` and register it."""
function _add_param_editor!(app::InferenceApp, parent, key::String)
    spec = _param_spec(key)
    spec === nothing && return nothing
    val = get(app.param_values, key, get(INFER_DEFAULTS, key, spec.default))
    row = _param_row!(parent, spec, Float64(val))
    app.param_sliders[key] = row[2]
    app.param_boxes[key] = row[3]
    app.param_values[key] = Float64(val)
    return row
end

"""Build the inference figure and return `(fig, app)`."""
function _build_inference_gui()
    project_dir = normpath(joinpath(@__DIR__, ".."))
    worker_script = joinpath(project_dir, "scripts", "worker_server_inference.jl")
    tmpdir = mktempdir(; prefix = "rheoflag_inference_gui_")
    atexit(() -> rm(tmpdir; force = true, recursive = true))

    fig_size = (1200, 760)
    fig = Figure(size = fig_size, backgroundcolor = C_BG, fontsize = 12,
                 figure_padding = (14, 14, 14, 14))
    # column widths set later via colsize! after content placement

    left = fig.layout[1, 1]
    right = fig.layout[1, 2]

    app = InferenceApp(
        fig = fig, left = left, right = right, tabs = nothing,
        gt_mode_menu = nothing, dynamic_cb = nothing, initial_kind_menu = nothing,
        optimizer_menu = nothing, hessian_cb = nothing, n_starts_slider = nothing,
        passes_grid = nothing, pass_rows = [], run_btn = nothing,
        cancel_btn = nothing, status_label = nothing, note_label = nothing,
        iter_label = nothing,
        param_sliders = Dict{String,Any}(), param_boxes = Dict{String,Any}(),
        param_values = Dict{String,Float64}(), passes = PassSpec[],
        running = false, cancel_requested = false, proc = nothing,
        proc_in = nothing, seq = 0, pending_seq = 0, errfile = "",
        tmpdir = tmpdir, worker_script = worker_script,
        project_dir = project_dir,
        loss_x = Observable(Float64[]), loss_y = Observable(Float64[]),
        loss_line = nothing,
        infer_x = Observable(Float64[]), infer_y = Observable(Float64[]),
        infer_scatter = nothing, true_line = nothing,
        infer_pts = nothing, true_pts = nothing,
        results = Dict{String,Any}[], table_grid = nothing,
    )

    # ================= LEFT PANEL =================
    r = 1
    section = (parent, title) -> begin
        lab = Label(parent[r, 1], title; fontsize = 13, font = :bold,
                    tellwidth = false, tellheight = false, color = C_ACCENT)
        r += 1
        lab
    end

    # -- Ground truth --
    gt_lab = Label(left[r, 1], "Ground truth"; fontsize = 13, font = :bold,
                   tellwidth = false, tellheight = false, color = C_ACCENT)
    r += 1
    app.gt_mode_menu = Menu(left[r, 1]; options = ["Synthetic", "Load file"],
                            default = "Synthetic", fontsize = 11, tellwidth = false)
    left[r, 2] = Label(left[r, 2], "source"; fontsize = 10, tellwidth = false)
    r += 1
    app.dynamic_cb = Checkbox(left[r, 1]; checked = false)
    left[r, 2] = Label(left[r, 2], "dynamic flow"; fontsize = 10, tellwidth = false)
    r += 1
    app.initial_kind_menu = Menu(left[r, 1]; options = INITIAL_KINDS,
                                 default = "Proximal bend", fontsize = 11,
                                 tellwidth = false)
    left[r, 2] = Label(left[r, 2], "initial condition"; fontsize = 10,
                       tellwidth = false)
    r += 1

    r = 1
    left[r, 1] = Label(left[r, 1], "Ground truth"; fontsize = 13, font = :bold,
                       tellwidth = false, tellheight = false, color = C_ACCENT)
    r += 1
    left[r, 1] = app.gt_mode_menu
    left[r, 2] = Label(left[r, 2], "source"; fontsize = 10, tellwidth = false)
    r += 1
    left[r, 1] = app.dynamic_cb
    left[r, 2] = Label(left[r, 2], "dynamic flow"; fontsize = 10, tellwidth = false)
    r += 1
    left[r, 1] = app.initial_kind_menu
    left[r, 2] = Label(left[r, 2], "initial condition"; fontsize = 10,
                       tellwidth = false)
    r += 1
    left[r, 1] = Label(left[r, 1], "Parameters"; fontsize = 11, font = :bold,
                       tellwidth = false, tellheight = false, color = C_TEXT)
    r += 1
    # place each param editor across 3 columns
    for key in INFER_PARAM_KEYS
        spec = _param_spec(key)
        spec === nothing && continue
        val = get(app.param_values, key, get(INFER_DEFAULTS, key, spec.default))
        lbl = Label(left[r, 1], _plain_upper(spec.label); fontsize = 10,
                    tellwidth = false, tellheight = false)
        slider = _dark_slider(left[r, 2], range(0.0; stop = 1.0, length = 200),
                              value_to_position(spec, Float64(val)))
        box = Textbox(left[r, 3]; stored_string = format_value(spec, Float64(val)),
                      fontsize = 11, tellwidth = false, tellheight = false, width = 70)
        app.param_sliders[key] = slider
        app.param_boxes[key] = box
        app.param_values[key] = Float64(val)
        r += 1
    end

    # -- Passes --
    left[r, 1] = Label(left[r, 1], "Inference passes"; fontsize = 13, font = :bold,
                       tellwidth = false, tellheight = false, color = C_ACCENT)
    r += 1
    preset = GridLayout(left[r, 1:3])
    r += 1
    btn_two = _dark_button(preset[1, 1]; label = "Two-pass (elastic + viscous)",
                           fontsize = 11)
    btn_one = _dark_button(preset[1, 2]; label = "Single pass", fontsize = 11)
    btn_clr = _dark_button(preset[1, 3]; label = "Clear / custom", fontsize = 11)
    on(btn_two.clicks) do _
        app.passes = elastic_viscous_passes(["Sp4", "gamma"], ["tau_b", "tau_s"])
        _rebuild_passes_grid!(app)
    end
    on(btn_one.clicks) do _
        app.passes = single_pass(["Sp4", "gamma"])
        _rebuild_passes_grid!(app)
    end
    on(btn_clr.clicks) do _
        app.passes = PassSpec[]
        _rebuild_passes_grid!(app)
    end
    app.passes_grid = GridLayout(left[r, 1:3])
    r += 1
    app.passes = elastic_viscous_passes(["Sp4", "gamma"], ["tau_b", "tau_s"])
    _rebuild_passes_grid!(app)   # build header + rows into app.passes_grid
    left[r, 1:3] = app.passes_grid
    # NOTE: _rebuild_passes_grid! empties & refills app.passes_grid; add add/remove row
    r += 1
    modrow = GridLayout(left[r, 1:3])
    r += 1
    btn_add = _dark_button(modrow[1, 1]; label = "+ Add pass", fontsize = 11)
    btn_rem = _dark_button(modrow[1, 2]; label = "– Remove last", fontsize = 11)
    on(btn_add.clicks) do _
        push!(app.passes, PassSpec("Pass", String[], nothing, Dict{String,Float64}()))
        _rebuild_passes_grid!(app)
    end
    on(btn_rem.clicks) do _
        isempty(app.passes) || (pop!(app.passes); _rebuild_passes_grid!(app))
    end
    left[r, 1:3] = modrow

    # -- Options --
    left[r, 1] = Label(left[r, 1], "Options"; fontsize = 13, font = :bold,
                       tellwidth = false, tellheight = false, color = C_ACCENT)
    r += 1
    app.optimizer_menu = Menu(left[r, 1]; options = ["lbfgs", "multistart"],
                              default = "lbfgs", fontsize = 11, tellwidth = false)
    left[r, 2] = Label(left[r, 2], "optimizer"; fontsize = 10, tellwidth = false)
    r += 1
    app.hessian_cb = Checkbox(left[r, 1]; checked = true)
    left[r, 2] = Label(left[r, 2], "compute Hessian / std errors";
                       fontsize = 10, tellwidth = false)
    r += 1
    app.n_starts_slider = Slider(left[r, 1]; range = 1:10, startvalue = 3,
                                 linewidth = 7, color_active = C_ACCENT)
    left[r, 2] = Label(left[r, 2], "multistart starts"; fontsize = 10,
                       tellwidth = false)
    r += 1

    # -- Run / Cancel --
    btnrow = GridLayout(left[r, 1:2])
    r += 1
    app.run_btn = _dark_button(btnrow[1, 1]; label = "Run inference", fontsize = 15)
    app.cancel_btn = _dark_button(btnrow[1, 2]; label = "Cancel", fontsize = 13,
                                  labelcolor = C_RED)
    left[r, 1:2] = btnrow
    # status
    app.status_label = Label(left[r, 1:2], "Set parameters and press Run inference.";
                             fontsize = 10, tellwidth = false, tellheight = false,
                             color = C_MUTED)
    r += 1
    app.iter_label = Label(left[r, 1:2], ""; fontsize = 10,
                           tellwidth = false, tellheight = false, color = C_MUTED)
    r += 1
    app.note_label = Label(left[r, 1:2], ""; fontsize = 10, font = :italic,
                          tellwidth = false, tellheight = false, color = C_ACCENT_LIGHT)
    r += 1
    # spacer
    left[r, 1] = Label(left[r, 1], ""; tellheight = true)

    # wire sliders to update param_values on change
    for key in keys(app.param_sliders)
        on(app.param_sliders[key].value) do pos
            spec = _param_spec(key)
            spec === nothing && return
            app.param_values[key] = position_to_value(spec, Float64(pos))
        end
    end

    # ================= RIGHT PANEL (tabs) =================
    app.tabs = GridLayout(right[1, 1])
    # Notebook-style tabs via Menu + content swap is complex; use a simple tab
    # menu that swaps the visible content grid.
    tab_menu = Menu(app.tabs[1, 1]; options = ["Results", "Plot"],
                    default = "Results", fontsize = 11, tellwidth = false)
    results_box = GridLayout(app.tabs[2, 1])
    plot_box = GridLayout(app.tabs[2, 1])
    app.table_grid = results_box
    app.tabs = tab_menu  # reuse field to hold the tab menu

    # Results table header placeholder
    _render_results!(app)

    # Plot: loss vs iteration (top) + inferred vs true (bottom)
    plot_grid = GridLayout(plot_box[1, 1])
    loss_ax = Axis(plot_grid[1, 1]; title = "Loss vs iteration",
                   titlesize = 11, xlabel = "iter", ylabel = "loss",
                   xlabelsize = 10, ylabelsize = 10,
                   backgroundcolor = C_PLOT_BG)
    app.infer_pts = Observable(Point2f[])
    app.true_pts = Observable(Point2f[])
    app.loss_line = lines!(loss_ax, app.loss_x, app.loss_y; color = C_BLUE,
                           linewidth = 2)
    infer_ax = Axis(plot_grid[2, 1]; title = "Inferred vs true",
                    titlesize = 11, xlabel = "point", ylabel = "value",
                    xlabelsize = 10, ylabelsize = 10,
                    backgroundcolor = C_PLOT_BG)
    app.infer_scatter = scatter!(infer_ax, app.infer_pts;
                                 color = C_ORANGE, markersize = 8)
    app.true_line = lines!(infer_ax, app.true_pts; color = C_GREEN,
                           linewidth = 2, linestyle = :dash)

    rowsize!(plot_grid, 1, Relative(0.5))
    rowsize!(plot_grid, 2, Relative(0.5))

    # tab switching: show/hide boxes
    on(tab_menu.selection) do sel
        s = String(sel)
        if s == "Results"
            try results_box.visible[] = true catch; end
            try plot_box.visible[] = false catch; end
        else
            try results_box.visible[] = false catch; end
            try plot_box.visible[] = true catch; end
            _render_plot!(app)
        end
    end

    # ================= Run / Cancel callbacks =================
    on(app.run_btn.clicks) do _
        cfg = _build_inference_config(app)
        # Warn (but still run) when a viscous pass is requested in static mode:
        # tau_b/tau_s do not affect the static equilibrium, so they are
        # unidentifiable there. Dynamic mode is required for viscous inference.
        viscous = any(p -> any(k -> k in ("tau_b", "tau_s"), p.params), app.passes)
        if !dynamic && viscous
            _set_note!(app, "Note: static mode ignores tau_b/tau_s (viscous); " *
                           "enable dynamic flow to identify them.")
        else
            _set_note!(app, "")
        end
        _start_inference!(app, cfg)
    end
    on(app.cancel_btn.clicks) do _
        _cancel_inference!(app)
    end

    _set_status!(app, "Set parameters and press Run inference.")
    _render_plot!(app)
    return fig, app
end

"""Launch the inference GUI (blocking)."""
function _launch_inference_gui()
    GLMakie.activate!()
    fig, app = _build_inference_gui()
    screen = Base.display(fig; visible = false)
    try
        screen.config.visible = true
    catch
    end
    try
        GLMakie.set_screen_visibility!(screen, true)
    catch
        try
            GLMakie.GLFW.ShowWindow(screen.glscreen)
            GLMakie.GLFW.PollEvents()
        catch
        end
    end
    try
        wait(screen)
    catch
    end
    _kill_worker!(app)
    return fig
end
