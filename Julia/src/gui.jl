"""Native Makie/GLMakie live visualisation GUI for RheoFlag."""

using Makie
using GLMakie
using LaTeXStrings: LaTeXString
using Observables: Observable

# ---------------------------------------------------------------------------
# Dark palette (mirrors Python/live_gui/theme.py)
# ---------------------------------------------------------------------------

const THEME_BG = "#0b1118"
const THEME_PANEL = "#111923"
const THEME_SURFACE = "#192332"
const THEME_BORDER = "#283548"
const THEME_TEXT = "#d8e2ee"
const THEME_MUTED = "#8fa1b7"
const THEME_ACCENT = "#4f8cff"
const THEME_ACCENT_LIGHT = "#9dc1ff"
const THEME_PLOT_BG = "#0d141d"

const COL_BLUE = "#6cb6ff"
const COL_ORANGE = "#ffb86c"
const COL_GREEN = "#7ee787"
const COL_RED = "#ff7b8a"
const COL_PURPLE = "#c4a7f5"
const COL_PINK = "#f78fb3"
const COL_CYAN = "#5ed6e6"
const COL_YELLOW = "#f7d774"

const THEME_PALETTE = [COL_BLUE, COL_ORANGE, COL_GREEN, COL_RED,
                       COL_PURPLE, COL_PINK, COL_CYAN, COL_YELLOW]

const VIEW_MODES = ["Full filament", "Tip", "PCA", "Spatial Fourier", "Custom script"]
const INITIAL_KINDS = ["Straight", "Proximal bend"]
const SOLVER_METHODS = ["Static equilibrium", "Dynamic ODE"]
const LINKED_SIM_KEYS = Set(["T_min", "T_max", "N_T", "dT"])

function _rgb(hex::AbstractString)
    h = lstrip(hex, '#')
    r = parse(Int, h[1:2]; base = 16) / 255
    g = parse(Int, h[3:4]; base = 16) / 255
    b = parse(Int, h[5:6]; base = 16) / 255
    return RGBf(Float32(r), Float32(g), Float32(b))
end

const C_BG = _rgb(THEME_BG)
const C_PANEL = _rgb(THEME_PANEL)
const C_SURFACE = _rgb(THEME_SURFACE)
const C_BORDER = _rgb(THEME_BORDER)
const C_TEXT = _rgb(THEME_TEXT)
const C_MUTED = _rgb(THEME_MUTED)
const C_ACCENT = _rgb(THEME_ACCENT)
const C_ACCENT_LIGHT = _rgb(THEME_ACCENT_LIGHT)
const C_PLOT_BG = _rgb(THEME_PLOT_BG)
const C_BLUE = _rgb(COL_BLUE)
const C_ORANGE = _rgb(COL_ORANGE)
const C_GREEN = _rgb(COL_GREEN)
const C_RED = _rgb(COL_RED)
const C_PURPLE = _rgb(COL_PURPLE)
const C_PINK = _rgb(COL_PINK)
const C_CYAN = _rgb(COL_CYAN)

# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

# Convert simple LaTeX in mixed plain/math labels to Unicode when a label is not
# pure math (Makie's LaTeXString requires one math expression).
const _TEXT_LATEX_UNICODE = [
    ("\\mathrm{Sp}^4", "Sp⁴"), ("\\mathrm{min}", "min"),
    ("\\mathrm{max}", "max"), ("\\mathrm{sim,max}", "sim,max"),
    ("\\mathrm{tip}", "tip"), ("\\mathrm{position}", "position"),
    ("\\omega_0", "ω₀"), ("\\tau_b", "τ_b"), ("\\tau_s", "τ_s"),
    ("\\Delta", "Δ"), ("\\times", "×"), ("\\psi", "ψ"), ("\\pi", "π"),
    ("\\beta", "β"), ("\\gamma", "γ"), ("\\lambda", "λ"),
]

function _plain_text(text::AbstractString)
    s = String(text)
    s = replace(s, "**" => "", "`" => "")
    s = replace(s, r"\$([^$]+)\$" => s"\1")
    for (cmd, uni) in _TEXT_LATEX_UNICODE
        s = replace(s, cmd => uni)
    end
    return strip(s)
end

function _latex_escape_text(s::AbstractString)
    out = IOBuffer()
    for c in s
        if c == ' '
            print(out, "\\ ")
        elseif c in ('{', '}', '_', '^', '%', '&', '#', '$')
            print(out, "\\", c)
        elseif c == '\\'
            print(out, "\\backslash ")
        elseif c == '~'
            print(out, "\\sim ")
        else
            print(out, c)
        end
    end
    return String(take!(out))
end

"""
Convert a markdown/LaTeX label to a Makie label: pure dollar-delimited math
becomes a `LaTeXString`; mixed plain text and math is converted into one
`LaTeXString` (plain parts wrapped in `\\mathrm{...}`); plain text falls back
to a readable string without markdown markers.
"""
function _makie_label(text::AbstractString)
    s = strip(replace(String(text), "**" => "", "`" => ""))
    isempty(s) && return ""
    m = match(r"^\$([^$]+)\$$", s)
    if m !== nothing
        return LaTeXString(String(m.captures[1]))
    end
    if occursin('$', s)
        parts = split(s, '$')
        if length(parts) % 2 == 1
            chunks = String[]
            for (idx, part) in enumerate(parts)
                isempty(part) && continue
                if iseven(idx)
                    push!(chunks, String(part))
                else
                    escaped = _latex_escape_text(strip(part))
                    isempty(escaped) || push!(chunks, "\\mathrm{" * escaped * "}")
                end
            end
            isempty(chunks) || return LaTeXString(join(chunks, "\\ "))
        end
        return _plain_text(s)
    end
    return _plain_text(s)
end

# ---------------------------------------------------------------------------
# Widget helpers
# ---------------------------------------------------------------------------

"""Set both the stored and displayed text of a Makie `Textbox`."""
function _set_box_text!(box, text::AbstractString)
    try
        box.displayed_string[] = text
    catch
    end
    try
        box.stored_string[] = text
    catch
    end
    return nothing
end

"""Return the current editor text of a `Textbox`, or `nothing`."""
function _box_displayed(box)
    try
        s = box.displayed_string[]
        return s === nothing ? nothing : String(s)
    catch
        return nothing
    end
end

"""Programmatically move a Makie `Slider` (updates the knob visually)."""
function _set_slider!(slider, value::Real)
    try
        set_close_to!(slider, value)
    catch
        try
            slider.value[] = value
        catch
        end
    end
    return nothing
end

"""Hide or show a Makie `Axis` including its decorations and labels."""
function _set_axis_visible!(ax, visible::Bool)
    for prop in (:blockscene, :scene)
        try
            s = getproperty(ax, prop)
            s.visible[] = visible
        catch
        end
    end
    return nothing
end

"""Programmatically select an entry in a Makie `Menu`."""
function _select_menu!(menu, value::AbstractString, options)
    idx = findfirst(==(String(value)), collect(options))
    idx === nothing && return nothing
    try
        menu.i_selected[] = idx
    catch
        try
            menu.selection[] = String(value)
        catch
        end
    end
    return nothing
end

function _dark_menu(pos, options, default; fontsize::Real = 13)
    return Menu(pos;
                options = options, default = default, fontsize = fontsize,
                textcolor = C_TEXT, textcolor_active = RGBf(1, 1, 1),
                textcolor_hover = C_TEXT,
                cell_color_inactive_even = C_SURFACE,
                cell_color_inactive_odd = C_PANEL,
                selection_cell_color_inactive = C_SURFACE,
                cell_color_hover = _rgb("#22344d"),
                cell_color_active = _rgb("#2b5cad"),
                dropdown_arrow_color = C_MUTED,
                searchable = false)
end

function _dark_textbox(pos; stored_string::AbstractString = "",
                       placeholder::AbstractString = "",
                       fontsize::Real = 12)
    return Textbox(pos;
                   stored_string = String(stored_string),
                   placeholder = String(placeholder),
                   fontsize = fontsize,
                   boxcolor = C_PANEL, textcolor = C_TEXT,
                   textcolor_placeholder = C_MUTED,
                   boxcolor_focused = C_SURFACE,
                   boxcolor_hover = C_SURFACE,
                   bordercolor = C_BORDER,
                   bordercolor_focused = C_BLUE,
                   bordercolor_hover = C_ACCENT_LIGHT,
                   borderwidth = 1, cornerradius = 4)
end

function _dark_slider(pos, rng, startvalue)
    return Slider(pos; range = rng, startvalue = startvalue,
                  linewidth = 7,
                  color_inactive = _rgb("#2a3a52"),
                  color_active_dimmed = _rgb("#315a9e"),
                  color_active = C_ACCENT)
end

function _dark_button(pos; label::AbstractString, fontsize::Real = 13,
                      buttoncolor = C_SURFACE, labelcolor = C_TEXT,
                      hovercolor = _rgb("#223047"),
                      activecolor = _rgb("#151f2e"),
                      strokecolor = C_BORDER, cornerradius = 6)
    return Button(pos; label = String(label), fontsize = fontsize,
                  buttoncolor = buttoncolor,
                  buttoncolor_hover = hovercolor,
                  buttoncolor_active = activecolor,
                  labelcolor = labelcolor,
                  labelcolor_hover = labelcolor,
                  labelcolor_active = labelcolor,
                  strokecolor = strokecolor, strokewidth = 1,
                  cornerradius = cornerradius)
end

_plain_upper(text::AbstractString) = uppercase(_plain_text(text))

# ---------------------------------------------------------------------------
# Circular flow-direction dial (psi) with instantaneous flow overlay
# ---------------------------------------------------------------------------

mutable struct FlowDial
    ax::Any
    value::Observable{Float64}
    psi_shaft::Observable{Vector{Point2f}}
    psi_head::Observable{Vector{Point2f}}
    psi_knob::Observable{Vector{Point2f}}
    flow_shaft::Observable{Vector{Point2f}}
    flow_head::Observable{Vector{Point2f}}
    flow_end::Observable{Vector{Point2f}}
    flow_plots::Vector{Any}
    flow_shown::Base.RefValue{Bool}
    last_sig::Base.RefValue{Any}
end

function _dial_arrow(angle::Float64, tip_r::Float64;
                     head_len::Float64 = 0.15, half_angle::Float64 = 0.46)
    ux, uy = cos(angle), sin(angle)
    tip = Point2f(Float32(tip_r * ux), Float32(tip_r * uy))
    origin = Point2f(0f0, 0f0)
    back = angle + pi
    lx, ly = cos(back - half_angle), sin(back - half_angle)
    rx, ry = cos(back + half_angle), sin(back + half_angle)
    p1 = Point2f(Float32(tip_r * ux + head_len * lx),
                 Float32(tip_r * uy + head_len * ly))
    p2 = Point2f(Float32(tip_r * ux + head_len * rx),
                 Float32(tip_r * uy + head_len * ry))
    return Point2f[origin, tip], Point2f[p1, tip, p2], tip
end

"""Build the circular flow-angle dial widget in a layout cell."""
function _build_flow_dial(pos, initial_pos::Float64)
    ax = Axis(pos; aspect = DataAspect(), backgroundcolor = C_BG,
              xgridvisible = false, ygridvisible = false,
              xticksvisible = false, yticksvisible = false,
              xticklabelsvisible = false, yticklabelsvisible = false,
              xlabelvisible = false, ylabelvisible = false,
              topspinevisible = false, rightspinevisible = false,
              bottomspinevisible = false, leftspinevisible = false)
    try
        hidedecorations!(ax)
        hidespines!(ax)
        for name in (:rectanglezoom, :limitreset, :scrollzoom, :dragpan)
            try
                Makie.deactivate_interaction!(ax, name)
            catch
            end
        end
    catch
    end
    try
        limits!(ax, -1.42f0, 1.42f0, -1.42f0, 1.42f0)
    catch
    end

    # Filled dial disc and accent ring.
    n = 128
    disc = [Point2f(Float32(cos(t)), Float32(sin(t)))
            for t in range(0.0, 2pi; length = n + 1)]
    poly!(ax, disc; color = C_PANEL, strokecolor = C_BORDER, strokewidth = 1.5)
    lines!(ax, disc; color = C_ACCENT, linewidth = 2.2)

    # Cardinal tick marks and labels in units of pi.
    for ang in (-pi, -pi / 2, 0.0, pi / 2)
        r1, r2 = 0.88, 1.07
        lines!(ax, [Point2f(Float32(r1 * cos(ang)), Float32(r1 * sin(ang))),
                    Point2f(Float32(r2 * cos(ang)), Float32(r2 * sin(ang)))];
               color = C_MUTED, linewidth = 1.5)
    end
    text!(ax, Point2f(1.15f0, 0f0); text = "0", align = (:left, :center),
          fontsize = 11, color = C_MUTED, inspectable = false)
    text!(ax, Point2f(0f0, 1.15f0); text = "+π/2", align = (:center, :bottom),
          fontsize = 11, color = C_MUTED, inspectable = false)
    text!(ax, Point2f(0f0, -1.15f0); text = "-π/2", align = (:center, :top),
          fontsize = 11, color = C_MUTED, inspectable = false)
    text!(ax, Point2f(-1.15f0, 0f0); text = "±π", align = (:right, :center),
          fontsize = 11, color = C_MUTED, inspectable = false)

    psi_shaft = Observable(Point2f[])
    psi_head = Observable(Point2f[])
    psi_knob = Observable(Point2f[])
    flow_shaft = Observable(Point2f[])
    flow_head = Observable(Point2f[])
    flow_end = Observable(Point2f[])

    lines!(ax, psi_shaft; color = C_BLUE, linewidth = 2.6, linecap = :round,
           inspectable = false)
    lines!(ax, psi_head; color = C_BLUE, linewidth = 2.6, joinstyle = :round,
           inspectable = false)
    scatter!(ax, psi_knob; color = C_BLUE, markersize = 11,
             strokecolor = C_PANEL, strokewidth = 2, inspectable = false)

    flow_shaft_plot = lines!(ax, flow_shaft; color = C_ORANGE, linewidth = 2.6,
                             linecap = :round, inspectable = false)
    flow_head_plot = lines!(ax, flow_head; color = C_ORANGE, linewidth = 2.6,
                            joinstyle = :round, inspectable = false)
    flow_end_plot = scatter!(ax, flow_end; color = C_ORANGE, markersize = 7,
                             inspectable = false)
    for p in (flow_shaft_plot, flow_head_plot, flow_end_plot)
        try
            p.visible[] = false
        catch
        end
    end
    scatter!(ax, [Point2f(0f0, 0f0)]; color = C_MUTED, markersize = 5,
             inspectable = false)

    dial = FlowDial(ax, Observable(Float64(initial_pos)),
                    psi_shaft, psi_head, psi_knob,
                    flow_shaft, flow_head, flow_end,
                    Any[flow_shaft_plot, flow_head_plot, flow_end_plot],
                    Ref(false), Ref{Any}(nothing))

    # Initial psi arrow.
    angle0 = pi * (-1.0 + 2.0 * initial_pos)
    shaft, head, _ = _dial_arrow(angle0, 0.78)
    psi_shaft[] = shaft
    psi_head[] = head
    psi_knob[] = [Point2f(Float32(cos(angle0)), Float32(sin(angle0)))]

    # Drag/click on the dial to set the direction.
    try
        mouseevents = Makie.addmouseevents!(ax.scene)
        onmouseleftdown(mouseevents) do event
            dial.ax.scene.visible[] || return Makie.Consume(false)
            _dial_set_from_point!(dial, event.data)
            return Makie.Consume(true)
        end
        onmouseleftdrag(mouseevents) do event
            dial.ax.scene.visible[] || return Makie.Consume(false)
            _dial_set_from_point!(dial, event.data)
            return Makie.Consume(true)
        end
    catch
    end
    return dial
end

function _dial_set_from_point!(dial::FlowDial, point)
    x, y = Float64(point[1]), Float64(point[2])
    angle = atan(y, x)
    if angle >= pi - 1e-9
        angle = -pi
    end
    pos = clamp((angle + pi) / (2pi), 0.0, 1.0 - 1e-9)
    if abs(dial.value[] - pos) > 1e-9
        dial.value[] = pos
    end
    return nothing
end

function _solver_is_dynamic(app)
    try
        return String(app.solver_menu.selection[]) != "Static equilibrium"
    catch
        return false
    end
end

"""
Update the psi arrow and the instantaneous flow-direction overlay.
The analytic flow is `A sin(w0 t) (cos psi, sin psi)` in dynamic runs
(`A (cos psi, sin psi)` when `w0 == 0` or in static runs), so the flow arrow
flips by pi whenever `sin(w0 t)` changes sign and its length tracks the
instantaneous flow strength.
"""
function _update_dial!(app)
    dial = app.dial
    dial === nothing && return nothing
    psi = get(app.params, "psi", 0.5 * pi)
    A = get(app.params, "A", 1e-3)
    w0 = get(app.params, "w0", 0.0)
    dynamic = _solver_is_dynamic(app)

    t = 0.0
    trace = app.trace
    if trace !== nothing && !isempty(trace.time)
        t = trace.time[clamp(app.frame, 1, length(trace.time))]
    else
        t = get(app.params, "T_min", 0.0)
    end
    phase = (dynamic && w0 > 0.0) ? sin(w0 * t) : 1.0
    show_flow = isfinite(A) && abs(A) > 0.0 && abs(phase) > 1e-6
    flow_angle = show_flow ? (phase >= 0.0 ? psi : psi + pi) : 0.0
    flow_strength = show_flow ? min(abs(phase), 1.0) : 0.0
    flow_tip_r = show_flow ? (0.26 + 0.42 * flow_strength) : 0.0

    sig = (round(psi; digits = 8),
           dynamic,
           show_flow,
           round(flow_angle; digits = 8),
           round(flow_tip_r; digits = 4))
    if dial.last_sig[] == sig
        return nothing
    end
    dial.last_sig[] = sig

    shaft, head, _ = _dial_arrow(psi, 0.78)
    dial.psi_shaft[] = shaft
    dial.psi_head[] = head
    dial.psi_knob[] = [Point2f(Float32(cos(psi)), Float32(sin(psi)))]

    if show_flow
        fshaft, fhead, ftip = _dial_arrow(flow_angle, flow_tip_r;
                                          head_len = 0.14, half_angle = 0.48)
        dial.flow_shaft[] = fshaft
        dial.flow_head[] = fhead
        dial.flow_end[] = [ftip]
    else
        dial.flow_shaft[] = Point2f[]
        dial.flow_head[] = Point2f[]
        dial.flow_end[] = Point2f[]
    end
    if show_flow != dial.flow_shown[]
        dial.flow_shown[] = show_flow
        for p in dial.flow_plots
            try
                p.visible[] = show_flow
            catch
            end
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Foldable parameter sections
# ---------------------------------------------------------------------------

mutable struct ParamGroup
    name::String
    title::String
    layout::Any
    header::Any
    widgets::Vector{Any}
    rows::Vector{Int}
    row_heights::Vector{Float64}
    outer_row::Int
    expanded_height::Float64
    collapsed_height::Float64
end

# ---------------------------------------------------------------------------
# Application state
# ---------------------------------------------------------------------------

mutable struct GuiApp
    fig::Any
    right::Any
    ax_main::Any
    ax_detail::Any
    main_plots::Vector{Any}
    detail_plots::Vector{Any}
    main_legend::Any
    detail_legend::Any
    # parameter widgets
    specs::Dict{String,ParameterSpec}
    params::Dict{String,Float64}
    sliders::Dict{String,Any}
    boxes::Dict{String,Any}
    dial::Any
    solver_menu::Any
    initial_menu::Any
    # controls
    view_menu::Any
    pca_slider::Any
    pca_label::Any
    play_btn::Any
    frame_slider::Any
    speed_menu::Any
    time_label::Any
    custom_path_box::Any
    reload_btn::Any
    status_label::Any
    # simulation state
    trace::Union{Nothing,SimulatedTrace}
    tip::Any
    pca::Any
    fourier::Any
    custom_result::Any
    custom_error::Union{Nothing,String}
    custom_path_cached::String
    frame::Int
    frame_accum::Float64
    playing::Bool
    speed::Float64
    running::Bool
    cancel_requested::Bool
    process::Any
    seq::Int
    updating::Bool
    updating_frame::Bool
    tmpdir::String
    project_dir::String
    worker_script::String
    # persistent simulation worker (see `_ensure_worker!`)
    worker_proc::Any
    worker_in::Any
    worker_ready::Bool
    worker_errfile::String
    pending_seq::Int
    # persistent plot objects for observable-based rendering (see `_render_view!`)
    plot_cache::Dict{String,Any}
    legend_state::Dict{String,Any}
    limits_cache::Dict{String,Any}
    last_layout::String
    desired_keys::Set{String}
    # foldable parameter sections and responsive left panel
    left::Any
    groups::Dict{String,Any}
    group_expanded::Dict{String,Bool}
    group_state::Dict{String,Bool}
    sim_btn::Any
    cancel_btn::Any
    btn_row::Any
    left_width::Float64
end

function _set_widget_visible!(w, visible::Bool)
    if w isa FlowDial
        _set_axis_visible!(w.ax, visible)
        return nothing
    end
    if !visible
        try
            if hasproperty(w, :is_open)
                w.is_open[] = false
            end
        catch
        end
    end
    try
        w.blockscene.visible[] = visible
    catch
    end
    try
        if hasproperty(w, :scene) && isdefined(w, :scene)
            w.scene.visible[] = visible
        end
    catch
    end
    return nothing
end

function _apply_group_states!(app::GuiApp, states::Dict{String,Bool})
    for (name, g) in app.groups
        expanded = get(states, name, true)
        if haskey(app.group_state, name) && app.group_state[name] == expanded
            continue
        end
        app.group_state[name] = expanded
        for w in g.widgets
            _set_widget_visible!(w, expanded)
        end
        for (i, row) in enumerate(g.rows)
            rowsize!(g.layout, row, Fixed(expanded ? g.row_heights[i] : 0.0))
        end
        for i in 1:length(g.rows)
            try
                rowgap!(g.layout, i, expanded ? 3 : 0)
            catch
            end
        end
        rowsize!(app.left, g.outer_row,
                 Fixed(expanded ? g.expanded_height : g.collapsed_height))
        try
            g.header.label[] = (expanded ? "▾ " : "▸ ") * g.title
        catch
        end
    end
    return nothing
end

function _left_total_height(app::GuiApp, states::Dict{String,Bool})
    # title + initial condition + buttons + reset + status + outer gaps + spacer
    total = 30.0 + 28.0 + 52.0 + 32.0 + 40.0 + 24.0 + 1.0
    for (name, g) in app.groups
        total += get(states, name, true) ? g.expanded_height : g.collapsed_height
    end
    return total
end

function _fit_groups!(app::GuiApp; keep::Union{Nothing,String} = nothing)
    vp = try
        app.fig.scene.viewport[]
    catch
        Rect2i(0, 0, 1600, 1000)
    end
    avail = max(120.0, Float64(height(vp)) - 28.0)
    states = Dict{String,Bool}(name => get(app.group_expanded, name, true)
                               for name in keys(app.groups))
    total = _left_total_height(app, states)
    if total > avail
        for name in ("External", "Internal", "Simulation")
            total <= avail && break
            name == keep && continue
            haskey(states, name) || continue
            if states[name]
                states[name] = false
                total = _left_total_height(app, states)
            end
        end
    end
    _apply_group_states!(app, states)
    return nothing
end

function _update_left_width!(app::GuiApp)
    vp = try
        app.fig.scene.viewport[]
    catch
        Rect2i(0, 0, 1600, 1000)
    end
    W = Float64(width(vp))
    new_w = W >= 1100.0 ? 460.0 : (W >= 900.0 ? 420.0 : 380.0)
    if abs(new_w - app.left_width) < 0.5
        return nothing
    end
    app.left_width = new_w
    try
        colsize!(app.fig.layout, 1, Fixed(new_w))
    catch
    end
    try
        colsize!(app.btn_row, 1, Fixed(new_w - 52.0 - 6.0))
        colsize!(app.btn_row, 2, Fixed(52.0))
        app.sim_btn.width = new_w - 52.0 - 6.0
        app.cancel_btn.width = 52.0
        app.status_label.width = new_w
    catch
    end
    return nothing
end

function _initial_figure_size()
    w, h = 1600, 1000
    try
        mon = GLMakie.GLFW.GetPrimaryMonitor()
        if mon !== nothing
            mode = GLMakie.GLFW.GetVideoMode(mon)
            sx, sy = GLMakie.GLFW.GetMonitorContentScale(mon)
            sx = sx > 0 ? Float64(sx) : 1.0
            sy = sy > 0 ? Float64(sy) : 1.0
            lw = mode.width / sx
            lh = mode.height / sy
            w = clamp(floor(Int, lw - 60.0), 760, 1600)
            h = clamp(floor(Int, lh - 70.0), 480, 1000)
        end
    catch
    end
    return (w, h)
end


# ---------------------------------------------------------------------------
# Status and labels
# ---------------------------------------------------------------------------

function _set_status!(app::GuiApp, text::AbstractString)
    try
        app.status_label.text[] = _plain_text(text)
    catch
    end
end

function _update_play_label!(app::GuiApp)
    label = if app.trace === nothing
        "Pause"
    elseif app.trace.static
        "Static"
    elseif app.playing
        "Pause"
    else
        "Play"
    end
    try
        app.play_btn.label[] = label
    catch
    end
end

# ---------------------------------------------------------------------------
# Parameter editing and linked simulation values
# ---------------------------------------------------------------------------

function _mark_params_changed!(app::GuiApp)
    if app.running
        _set_status!(app, "Parameters changed — simulation still running " *
                          "(press the cancel button, then Simulate to run the new setup).")
    else
        _set_status!(app, "Parameters changed — press Simulate to run.")
    end
    return nothing
end

"""Commit any unsubmitted editor text in a `Textbox` to `stored_string`."""
function _commit_box!(box)
    txt = _box_displayed(box)
    txt === nothing && return nothing
    stored = try
        s = box.stored_string[]
        s === nothing ? nothing : String(s)
    catch
        nothing
    end
    if stored === nothing || txt != stored
        try
            box.stored_string[] = txt
        catch
        end
    end
    return nothing
end

"""Set a parameter and update its slider/textbox without firing relinking."""
function _set_param_direct!(app::GuiApp, key::String, value::Float64)
    spec = app.specs[key]
    app.params[key] = value
    old = app.updating
    app.updating = true
    try
        _set_slider!(app.sliders[key], value_to_position(spec, value))
        _set_box_text!(app.boxes[key], format_value(spec, value))
    finally
        app.updating = old
    end
    return value
end

"""Enforce `dT = (T_max - T_min) / (N_T - 1)` after a linked edit."""
function _relink_simulation!(app::GuiApp, changed_key::String)
    tmin_spec = app.specs["T_min"]
    tmax_spec = app.specs["T_max"]
    nt_spec = app.specs["N_T"]
    dt_spec = app.specs["dT"]

    tmin = app.params["T_min"]
    tmax = app.params["T_max"]
    nt = round(Int, app.params["N_T"])
    dt = app.params["dT"]

    if changed_key == "dT"
        span = max(tmax - tmin, 1e-12)
        dt_input = max(dt, dt_spec.lo)
        nt_raw = round(Int, span / dt_input) + 1
        nt = clamp(nt_raw, round(Int, nt_spec.lo), round(Int, nt_spec.hi))
        _set_param_direct!(app, "N_T", Float64(nt))
        tmin = app.params["T_min"]
        tmax = app.params["T_max"]
        span = max(tmax - tmin, 1e-12)
        dt_actual = span / max(1, nt - 1)
        dt_actual = clamp(dt_actual, dt_spec.lo, dt_spec.hi)
        _set_param_direct!(app, "dT", dt_actual)
        return
    end

    if tmax <= tmin
        gap = max(1e-6, (tmax_spec.hi - tmin_spec.lo) / 5000.0)
        if changed_key == "T_max"
            tmin = max(tmin_spec.lo, tmax - gap)
            if tmax <= tmin
                tmax = min(tmax_spec.hi, tmin + gap)
            end
            _set_param_direct!(app, "T_min", tmin)
        else
            tmax = min(tmax_spec.hi, tmin + gap)
            if tmax <= tmin
                tmin = max(tmin_spec.lo, tmax - gap)
                _set_param_direct!(app, "T_min", tmin)
            end
            _set_param_direct!(app, "T_max", tmax)
        end
    end

    tmin = app.params["T_min"]
    tmax = app.params["T_max"]
    nt = clamp(round(Int, app.params["N_T"]),
               round(Int, nt_spec.lo), round(Int, nt_spec.hi))
    _set_param_direct!(app, "N_T", Float64(nt))
    span = max(tmax - tmin, 1e-12)
    dt_actual = span / max(1, nt - 1)
    dt_actual = clamp(dt_actual, dt_spec.lo, dt_spec.hi)
    _set_param_direct!(app, "dT", dt_actual)
    return
end

function _configure_frame_slider!(app::GuiApp, n_t::Int)
    old = app.updating_frame
    app.updating_frame = true
    try
        rng = n_t <= 1 ? (0.0:1.0:1.0) : range(0.0, 1.0; length = n_t)
        try
            app.frame_slider.range[] = rng
        catch
        end
        frac = n_t <= 1 ? 0.0 : (clamp(app.frame, 1, n_t) - 1) / (n_t - 1)
        _set_slider!(app.frame_slider, frac)
    finally
        app.updating_frame = old
    end
    return nothing
end

function _reset_parameters!(app::GuiApp)
    app.updating = true
    try
        for spec in PARAM_SPECS
            app.params[spec.key] = spec.default
            _set_slider!(app.sliders[spec.key], value_to_position(spec, spec.default))
            _set_box_text!(app.boxes[spec.key], format_value(spec, spec.default))
        end
        _relink_simulation!(app, "N_T")
        _select_menu!(app.solver_menu, "Static equilibrium", SOLVER_METHODS)
        _select_menu!(app.initial_menu, "Straight", INITIAL_KINDS)
        _set_slider!(app.pca_slider, 3)
        try
            app.pca_label.text[] = "PCA modes: 3"
        catch
        end
        _select_menu!(app.speed_menu, "1x", ["0.25x", "0.5x", "1x", "2x", "4x"])
        app.speed = 1.0
        _set_box_text!(app.custom_path_box, default_script_path())
        _select_menu!(app.view_menu, "Full filament", VIEW_MODES)
    finally
        app.updating = false
    end
    _refresh_custom!(app)
    _set_status!(app, "Parameters reset to defaults.")
    _update_dial!(app)
    _render_view!(app)
end

# ---------------------------------------------------------------------------
# Custom compression/transformation scripts
# ---------------------------------------------------------------------------

function _refresh_custom!(app::GuiApp)
    app.custom_result = nothing
    app.custom_error = nothing
    _commit_box!(app.custom_path_box)
    app.trace === nothing && return
    stored = try
        s = app.custom_path_box.stored_string[]
        s === nothing ? "" : String(s)
    catch
        ""
    end
    path = strip(stored)
    if isempty(path)
        app.custom_error = "No compression script selected."
        app.custom_path_cached = path
        return
    end
    try
        fn = load_compress_function(path)
        app.custom_result = run_compression(fn, app.trace)
        app.custom_path_cached = path
    catch err
        app.custom_error = "$(typeof(err)): $(sprint(showerror, err))"
        app.custom_path_cached = path
    end
    return
end

# ---------------------------------------------------------------------------
# View rendering
# ---------------------------------------------------------------------------

"""Set an axis text property only when its content actually changes."""
function _set_ax_text!(ax, prop::Symbol, value)
    current = getproperty(ax, prop)[]
    if string(current) != string(value)
        setproperty!(ax, prop, value)
    end
    return nothing
end

"""
Set default axis labels once at build time. Titles are deliberately not
touched here: `_render_view!` sets each view's title (guarded), because
resetting title/labels every render forces a full Makie layout recompute
per assignment even when the visible result is unchanged.
"""
function _configure_axis!(ax, main::Bool)
    if main
        _set_ax_text!(ax, :xlabel, LaTeXString("x"))
        _set_ax_text!(ax, :ylabel, LaTeXString("y"))
    else
        _set_ax_text!(ax, :xlabel, LaTeXString("t"))
        _set_ax_text!(ax, :ylabel, "")
    end
    return nothing
end

function _delete_legend!(legend)
    legend === nothing && return nothing
    try
        delete!(legend)
        return nothing
    catch
    end
    try
        Makie.hide!(legend)
    catch
    end
    return nothing
end

function _padded_limits(lo::Float64, hi::Float64; margin::Float64 = 0.12)
    if !isfinite(lo) || !isfinite(hi) || lo > hi
        return (-1.0, 1.0)
    end
    span = hi - lo
    pad = span <= 1e-12 ? max(abs(lo) * 0.2, 0.5) : span * margin
    return (lo - pad, hi + pad)
end

"""
Apply padded axis limits only when the computed tuple changed since the
last application for this axis (animation frames reuse fixed limits, so
this avoids a layout pass per frame).
"""
function _apply_limits!(app::GuiApp, key::AbstractString, ax,
                        xlo::Real, xhi::Real, ylo::Real, yhi::Real;
                        margin::Float64 = 0.12)
    x0, x1 = _padded_limits(Float64(xlo), Float64(xhi); margin = margin)
    y0, y1 = _padded_limits(Float64(ylo), Float64(yhi); margin = margin)
    tup = (x0, x1, y0, y1)
    if get(app.limits_cache, key, nothing) != tup
        app.limits_cache[key] = tup
        try
            limits!(ax, x0, x1, y0, y1)
        catch
            try
                autolimits!(ax)
            catch
            end
        end
    end
    return nothing
end

"""
Recreate an axis legend only when its signature (view + entries) changed.
Legends are built from explicit plot/label lists so hidden plots belonging
to other views never leak entries.
"""
function _sync_legend!(app::GuiApp, axkey::AbstractString, ax,
                       signature::AbstractString, plots, labels)
    if get(app.legend_state, axkey, "") != signature
        app.legend_state[axkey] = signature
        old = axkey == "main" ? app.main_legend : app.detail_legend
        _delete_legend!(old)
        newlegend = nothing
        if !isempty(plots)
            try
                newlegend = axislegend(ax, collect(plots), collect(labels);
                                       position = :lt, framevisible = false,
                                       labelsize = 11, labelcolor = C_TEXT,
                                       titlecolor = C_TEXT)
            catch
                newlegend = nothing
            end
        end
        if axkey == "main"
            app.main_legend = newlegend
        else
            app.detail_legend = newlegend
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Persistent plots backed by Observables
#
# Makie plot creation (scene-graph insertion, attribute processing, legend
# layout) costs tens of milliseconds; rebuilding plots every animation
# frame capped playback at ~10 fps for detail views. Instead each view's
# plots are created once with Observable data and updated in place.
# ---------------------------------------------------------------------------

function _cached_plot!(app::GuiApp, key::AbstractString, kind::Symbol, ax;
                       color, linewidth = 2.0, markersize = 10)
    entry = get(app.plot_cache, key, nothing)
    entry !== nothing && return entry
    xs = Observable(Float64[])
    ys = Observable(Float64[])
    plot = if kind === :lines
        lines!(ax, xs, ys; color = color, linewidth = linewidth)
    else
        scatter!(ax, xs, ys; color = color, markersize = markersize)
    end
    entry = (plot = plot, xs = xs, ys = ys,
             shown = Ref(false), xs_stamp = Ref{Any}(nothing),
             ys_stamp = Ref{Any}(nothing), key = String(key), app = app)
    # Start hidden; `_reconcile_visibility!` shows it if this render uses it.
    try
        plot.visible[] = false
    catch
    end
    app.plot_cache[key] = entry
    return entry
end

"""
Update a cached plot's data and show it. `xs_stamp`/`ys_stamp` identify the
source object a coordinate array came from (e.g. the trace): when the stamp
is unchanged the corresponding observable is left untouched, so
frame-independent series (tip responses, PCA scores) cost nothing per frame.
"""
function _show_plot!(entry, xs, ys; xs_stamp = nothing, ys_stamp = nothing)
    if xs_stamp === nothing || entry.xs_stamp[] !== xs_stamp
        entry.xs[] = Float64.(collect(xs))
        entry.xs_stamp[] = xs_stamp
    end
    if ys_stamp === nothing || entry.ys_stamp[] !== ys_stamp
        entry.ys[] = Float64.(collect(ys))
        entry.ys_stamp[] = ys_stamp
    end
    push!(entry.app.desired_keys, entry.key)
    return entry
end

"""
Toggle plot visibility only for plots whose desired state this render
differs from their current state. (Toggling Makie plot visibility is
expensive; doing it for every plot on every frame dominated render cost.)
"""
function _reconcile_visibility!(app::GuiApp)
    for (key, entry) in app.plot_cache
        want = key in app.desired_keys
        if want && !entry.shown[]
            try
                entry.plot.visible[] = true
            catch
            end
            entry.shown[] = true
        elseif !want && entry.shown[]
            try
                entry.plot.visible[] = false
            catch
            end
            entry.shown[] = false
        end
    end
    return nothing
end

function _set_plot_color!(entry, color)
    try
        if entry.plot.color[] != color
            entry.plot.color[] = color
        end
    catch
    end
    return nothing
end

"""Draw the currently selected output view. Only that view's plots are shown."""
function _render_view!(app::GuiApp)
    _update_dial!(app)
    mode = try
        String(app.view_menu.selection[])
    catch
        "Full filament"
    end
    trace = app.trace

    detail_visible = false
    if trace !== nothing
        if mode == "Tip"
            detail_visible = true
        elseif mode == "PCA"
            detail_visible = !(trace.static || app.pca === nothing)
        elseif mode == "Spatial Fourier"
            detail_visible = app.fourier !== nothing
        elseif mode == "Custom script"
            detail_visible = true
        end
    end
    is_custom = mode == "Custom script"
    main_visible = (!is_custom) || trace === nothing

    # Layout and visibility (applied only when visibility actually changes)
    layout_key = "$(main_visible)|$(detail_visible)"
    if app.last_layout != layout_key
        app.last_layout = layout_key
        _set_axis_visible!(app.ax_main, main_visible)
        _set_axis_visible!(app.ax_detail, detail_visible)
        if !main_visible
            rowsize!(app.right, 4, Fixed(1))
            rowsize!(app.right, 5, Auto(1.0))
        elseif detail_visible
            rowsize!(app.right, 4, Auto(0.68))
            rowsize!(app.right, 5, Auto(0.32))
        else
            rowsize!(app.right, 4, Auto(1.0))
            rowsize!(app.right, 5, Fixed(1))
        end
    end

    empty!(app.desired_keys)

    if trace === nothing
        _sync_legend!(app, "main", app.ax_main, "", Any[], Any[])
        _sync_legend!(app, "detail", app.ax_detail, "", Any[], Any[])
        _set_ax_text!(app.ax_main, :title, "Filament shape")
        _apply_limits!(app, "main", app.ax_main, -1.0, 1.0, -1.0, 1.0)
        _reconcile_visibility!(app)
        return
    end

    n_t = length(trace.time)
    frame = clamp(app.frame, 1, n_t)
    tval = trace.time[frame]

    # Keep main-axis limits fixed across animation frames: use the bounds of
    # the complete trajectory so the view does not jump while playing.
    if !is_custom
        all_x = @view trace.nodes[:, :, 1]
        all_y = @view trace.nodes[:, :, 2]
        _apply_limits!(app, "main", app.ax_main, minimum(all_x), maximum(all_x),
                       minimum(all_y), maximum(all_y); margin = 0.12)
    end

    if mode == "Full filament"
        nodes = trace.nodes[frame, :, :]
        _show_plot!(_cached_plot!(app, "full_line", :lines, app.ax_main;
                                  color = C_BLUE, linewidth = 4),
                    nodes[:, 1], nodes[:, 2])
        _show_plot!(_cached_plot!(app, "full_tip", :scatter, app.ax_main;
                                  color = C_RED, markersize = 14),
                    [nodes[end, 1]], [nodes[end, 2]])
        _set_ax_text!(app.ax_main, :title,
                      trace.static ? "Equilibrium shape" : "Filament shape")
        _sync_legend!(app, "detail", app.ax_detail, "", Any[], Any[])

    elseif mode == "Tip"
        nodes = trace.nodes[frame, :, :]
        _show_plot!(_cached_plot!(app, "tip_line", :lines, app.ax_main;
                                  color = C_BLUE, linewidth = 2),
                    nodes[:, 1], nodes[:, 2])
        _show_plot!(_cached_plot!(app, "tip_tip", :scatter, app.ax_main;
                                  color = C_RED, markersize = 14),
                    [nodes[end, 1]], [nodes[end, 2]])
        if !trace.static
            trail = app.tip.tip_xy[1:frame, :]
            _show_plot!(_cached_plot!(app, "tip_trail", :lines, app.ax_main;
                                      color = C_RED, linewidth = 2.5),
                        trail[:, 1], trail[:, 2])
        end
        _set_ax_text!(app.ax_main, :title, "Tip trajectory")

        tip_x = app.tip.tip_xy[:, 1]
        tip_y = app.tip.tip_xy[:, 2]
        entry_x = _show_plot!(_cached_plot!(app, "tip_x", :lines, app.ax_detail;
                                            color = C_BLUE, linewidth = 3),
                              trace.time, tip_x;
                              xs_stamp = trace, ys_stamp = trace)
        entry_y = _show_plot!(_cached_plot!(app, "tip_y", :lines, app.ax_detail;
                                            color = C_ORANGE, linewidth = 3),
                              trace.time, tip_y;
                              xs_stamp = trace, ys_stamp = trace)
        if trace.static
            _show_plot!(_cached_plot!(app, "tip_x_pt", :scatter, app.ax_detail;
                                      color = C_BLUE, markersize = 10),
                        [trace.time[1]], [tip_x[1]])
            _show_plot!(_cached_plot!(app, "tip_y_pt", :scatter, app.ax_detail;
                                      color = C_ORANGE, markersize = 10),
                        [trace.time[1]], [tip_y[1]])
        end
        _set_ax_text!(app.ax_detail, :xlabel, LaTeXString("t"))
        _set_ax_text!(app.ax_detail, :ylabel, LaTeXString("\\mathrm{tip}\\ x\\,/\\,y"))
        _set_ax_text!(app.ax_detail, :title, trace.static ?
            LaTeXString("\\mathrm{Tip\\ response}\\quad(\\mathrm{static\\ run};\\ t = T_{\\mathrm{max}})") :
            LaTeXString("\\mathrm{Tip\\ response}\\quad(\\mathrm{blue}:\\ x,\\ \\mathrm{orange}:\\ y)"))
        ylo = min(minimum(tip_x), minimum(tip_y))
        yhi = max(maximum(tip_x), maximum(tip_y))
        _apply_limits!(app, "detail", app.ax_detail, trace.time[1], trace.time[end],
                       ylo, yhi; margin = 0.1)
        _sync_legend!(app, "detail", app.ax_detail, "tip",
                      [entry_x.plot, entry_y.plot],
                      [LaTeXString("\\mathrm{tip}\\ x"),
                       LaTeXString("\\mathrm{tip}\\ y")])

    elseif mode == "PCA"
        if app.pca !== nothing && !trace.static
            k = min(round(Int, app.pca_slider.value[]), app.pca.n_modes_available)
            rec = reconstruct_pca_frame(app.pca, frame, k)
            _show_plot!(_cached_plot!(app, "pca_line", :lines, app.ax_main;
                                      color = C_PURPLE, linewidth = 4),
                        rec[:, 1], rec[:, 2])
            _show_plot!(_cached_plot!(app, "pca_tip", :scatter, app.ax_main;
                                      color = C_RED, markersize = 14),
                        [rec[end, 1]], [rec[end, 2]])
            variance = 100.0 * sum(app.pca.ratios[1:k])
            _set_ax_text!(app.ax_main, :title,
                LaTeXString("\\mathrm{PCA\\ reconstruction}\\quad(k = $k,\\ $(round(variance; digits=1))\\%\\ \\mathrm{variance})"))

            pca_colors = [C_BLUE, C_ORANGE, C_GREEN]
            legend_plots = Any[]
            legend_labels = Any[]
            for idx in 1:k
                color = pca_colors[mod1(idx, length(pca_colors))]
                entry = _show_plot!(_cached_plot!(app, "pca_score_$idx", :lines,
                                                  app.ax_detail;
                                                  color = color, linewidth = 2),
                                    trace.time, app.pca.scores[:, idx];
                                    xs_stamp = trace, ys_stamp = (trace, k))
                push!(legend_plots, entry.plot)
                push!(legend_labels, LaTeXString("\\mathrm{PC}\\ $idx"))
            end
            _set_ax_text!(app.ax_detail, :xlabel, LaTeXString("t"))
            _set_ax_text!(app.ax_detail, :ylabel, LaTeXString("\\mathrm{PCA\\ score}"))
            _set_ax_text!(app.ax_detail, :title, "PCA scores")
            score_view = @view app.pca.scores[:, 1:k]
            _apply_limits!(app, "detail", app.ax_detail, trace.time[1], trace.time[end],
                           minimum(score_view), maximum(score_view);
                           margin = 0.1)
            _sync_legend!(app, "detail", app.ax_detail, "pca$k",
                          legend_plots, legend_labels)
        else
            nodes = trace.nodes[frame, :, :]
            _show_plot!(_cached_plot!(app, "full_line", :lines, app.ax_main;
                                      color = C_BLUE, linewidth = 4),
                        nodes[:, 1], nodes[:, 2])
            _show_plot!(_cached_plot!(app, "full_tip", :scatter, app.ax_main;
                                      color = C_RED, markersize = 14),
                        [nodes[end, 1]], [nodes[end, 2]])
            _set_ax_text!(app.ax_main, :title,
                          "PCA unavailable for static run (enable Dynamic ODE)")
            _set_ax_text!(app.ax_detail, :xlabel, LaTeXString("t"))
            _set_ax_text!(app.ax_detail, :ylabel, "")
            _set_ax_text!(app.ax_detail, :title, "")
            _sync_legend!(app, "detail", app.ax_detail, "", Any[], Any[])
        end

    elseif mode == "Spatial Fourier"
        nodes = trace.nodes[frame, :, :]
        _show_plot!(_cached_plot!(app, "fourier_main_line", :lines, app.ax_main;
                                  color = C_CYAN, linewidth = 4),
                    nodes[:, 1], nodes[:, 2])
        _show_plot!(_cached_plot!(app, "fourier_main_tip", :scatter, app.ax_main;
                                  color = C_RED, markersize = 14),
                    [nodes[end, 1]], [nodes[end, 2]])
        _set_ax_text!(app.ax_main, :title,
                      trace.static ? "Equilibrium shape" : "Filament shape")

        if app.fourier !== nothing
            f_idx = clamp(frame, 1, size(app.fourier.amplitudes, 1))
            entry = _show_plot!(_cached_plot!(app, "fourier_line", :lines,
                                              app.ax_detail;
                                              color = C_CYAN, linewidth = 2.5),
                                app.fourier.modes,
                                app.fourier.amplitudes[f_idx, :];
                                xs_stamp = app.fourier)
            _show_plot!(_cached_plot!(app, "fourier_scatter", :scatter,
                                      app.ax_detail;
                                      color = C_CYAN, markersize = 8),
                        app.fourier.modes,
                        app.fourier.amplitudes[f_idx, :];
                        xs_stamp = app.fourier)
            _apply_limits!(app, "detail", app.ax_detail,
                           minimum(app.fourier.modes), maximum(app.fourier.modes),
                           0.0, maximum(app.fourier.amplitudes); margin = 0.1)
            _sync_legend!(app, "detail", app.ax_detail, "fourier",
                          [entry.plot], [LaTeXString("|\\hat{z}_k|")])
        else
            _apply_limits!(app, "detail", app.ax_detail, -1.0, 1.0, -1.0, 1.0)
            _sync_legend!(app, "detail", app.ax_detail, "", Any[], Any[])
        end
        _set_ax_text!(app.ax_detail, :xlabel, LaTeXString("\\mathrm{mode}\\ k"))
        _set_ax_text!(app.ax_detail, :ylabel, LaTeXString("|\\hat{z}_k|"))
        suffix = trace.static ?
            "\\quad(\\mathrm{static\\ snapshot})" :
            "\\quad\\mathrm{at}\\ t = $(round(tval; sigdigits=3))"
        _set_ax_text!(app.ax_detail, :title,
            LaTeXString("\\mathrm{Spatial\\ Fourier\\ transform\\ of}\\ z(s) = x(s) + i\\,y(s)$suffix"))

    else  # Custom script
        _set_ax_text!(app.ax_main, :title, "")
        if app.custom_error !== nothing
            _set_ax_text!(app.ax_detail, :xlabel, LaTeXString("t"))
            _set_ax_text!(app.ax_detail, :ylabel, "value")
            _set_ax_text!(app.ax_detail, :title,
                          "Custom compression error: $(app.custom_error)")
            _apply_limits!(app, "detail", app.ax_detail, -1.0, 1.0, -1.0, 1.0)
            _sync_legend!(app, "detail", app.ax_detail, "", Any[], Any[])
        elseif app.custom_result !== nothing
            result = app.custom_result
            xmin, xmax = Inf, -Inf
            ymin, ymax = Inf, -Inf
            legend_plots = Any[]
            legend_labels = Any[]
            legend_sig = IOBuffer()
            for (idx, series) in enumerate(result.series)
                color = try
                    _rgb(series.color)
                catch
                    _rgb(THEME_PALETTE[mod1(idx, length(THEME_PALETTE))])
                end
                entry = _cached_plot!(app, "custom_line_$idx", :lines, app.ax_detail;
                                      color = color, linewidth = 2)
                _set_plot_color!(entry, color)
                _show_plot!(entry, series.x, series.y;
                            xs_stamp = result, ys_stamp = result)
                push!(legend_plots, entry.plot)
                push!(legend_labels, _makie_label(series.label))
                print(legend_sig, series.label, "|")
                if !isempty(series.x)
                    xmin = min(xmin, minimum(series.x))
                    xmax = max(xmax, maximum(series.x))
                end
                if !isempty(series.y)
                    ymin = min(ymin, minimum(series.y))
                    ymax = max(ymax, maximum(series.y))
                end
            end
            _set_ax_text!(app.ax_detail, :xlabel, _makie_label(result.xlabel))
            _set_ax_text!(app.ax_detail, :ylabel, _makie_label(result.ylabel))
            _set_ax_text!(app.ax_detail, :title, _makie_label(result.title))
            _apply_limits!(app, "detail", app.ax_detail, xmin, xmax, ymin, ymax; margin = 0.1)
            _sync_legend!(app, "detail", app.ax_detail,
                          "custom:" * String(take!(legend_sig)),
                          legend_plots, legend_labels)
        else
            _set_ax_text!(app.ax_detail, :xlabel, LaTeXString("t"))
            _set_ax_text!(app.ax_detail, :ylabel, "value")
            _set_ax_text!(app.ax_detail, :title,
                          "Custom compressed output — press Simulate to run")
            _apply_limits!(app, "detail", app.ax_detail, -1.0, 1.0, -1.0, 1.0)
            _sync_legend!(app, "detail", app.ax_detail, "", Any[], Any[])
        end
    end

    _reconcile_visibility!(app)

    # Time label and frame slider synchronization
    try
        txt = trace.static ?
            LaTeXString("t = $(round(tval; sigdigits=3))") :
            LaTeXString("t = $(round(tval; sigdigits=3)) / $(round(trace.time[end]; sigdigits=3))")
        if string(app.time_label.text[]) != string(txt)
            app.time_label.text[] = txt
        end
    catch
    end
    if trace.static
        old = app.updating_frame
        app.updating_frame = true
        try
            _set_slider!(app.frame_slider, 0.0)
        finally
            app.updating_frame = old
        end
    end
    return
end

# ---------------------------------------------------------------------------
# Persistent simulation worker controller
#
# One long-lived `worker_server.jl` process serves all simulation requests
# over stdin/stdout JSON lines (see that script for the protocol). Spawning
# it once amortises Julia startup, package loading, JIT compilation and the
# server-side warm-up across every Simulate click; cancelling kills it and
# the next request spawns a fresh one.
# ---------------------------------------------------------------------------

"""Drop references to the worker process (without killing it)."""
function _drop_worker!(app::GuiApp)
    if app.worker_in !== nothing
        try
            close(app.worker_in)
        catch
        end
    end
    app.worker_in = nothing
    app.worker_proc = nothing
    app.worker_ready = false
    return nothing
end

"""Apply a finished trace to the GUI and report completion."""
function _apply_trace!(app::GuiApp, seq::Int, trace)
    app.trace = trace
    app.tip = tip_data(trace)
    app.pca = fit_pca(trace.nodes; n_modes = 3)
    app.fourier = spatial_fourier(trace.nodes)
    app.frame = 1
    app.frame_accum = 0.0
    app.playing = !trace.static
    _refresh_custom!(app)
    _configure_frame_slider!(app, length(trace.time))
    _update_play_label!(app)
    _render_view!(app)
    _set_status!(app,
        "Simulation #$seq finished in $(round(trace.elapsed_s; digits=3)) s " *
        "($(length(trace.time)) point(s))")
    return nothing
end

function _fail_simulation!(app::GuiApp, seq::Int, errmsg::AbstractString)
    short = length(errmsg) > 300 ? errmsg[1:300] * "…" : errmsg
    _set_status!(app, "Simulation #$seq failed: " * short)
    return nothing
end

"""Handle one JSON line received from the persistent worker."""
function _handle_worker_line!(app::GuiApp, line::AbstractString)
    obj = JSON3.read(line)
    if _json_has(obj, "event")
        app.worker_ready = true
        return nothing
    end
    seq_raw = _json_get(obj, "seq", 0)
    seq = seq_raw === nothing ? 0 : Int(seq_raw)
    # Ignore stale responses (e.g. arriving after a cancel/respawn cycle).
    if !app.running || seq != app.pending_seq
        return nothing
    end
    status = String(_json_get(obj, "status", "error"))
    app.running = false
    app.pending_seq = 0
    if status == "ok"
        try
            trace = trace_from_dict(_json_get(obj, "trace", nothing))
            _apply_trace!(app, seq, trace)
        catch err
            _fail_simulation!(app, seq,
                "Could not load simulation result: " * sprint(showerror, err))
        end
    else
        _fail_simulation!(app, seq, String(_json_get(obj, "error", "Simulation failed.")))
    end
    return nothing
end

"""
Reader task for one worker process: forwards stdout lines to the GUI and,
on EOF (worker exit), finalises any pending simulation as failed/cancelled.
No-ops if this worker has already been superseded by a respawn.
"""
function _worker_reader!(app::GuiApp, proc, io)
    try
        for line in eachline(io)
            try
                _handle_worker_line!(app, line)
            catch err
                if app.running && app.worker_proc === proc
                    seq = app.pending_seq
                    app.running = false
                    app.pending_seq = 0
                    _fail_simulation!(app, seq, sprint(showerror, err))
                end
            end
        end
    catch
    end
    if app.worker_proc === proc
        was_running = app.running
        seq = app.pending_seq
        cancelled = app.cancel_requested
        _drop_worker!(app)
        if was_running
            app.running = false
            app.pending_seq = 0
            app.cancel_requested = false
            if cancelled
                _set_status!(app, "Simulation #$seq cancelled.")
            else
                tail = ""
                try
                    isfile(app.worker_errfile) &&
                        (tail = strip(read(app.worker_errfile, String)))
                catch
                end
                isempty(tail) && (tail = "Simulation worker exited unexpectedly.")
                _fail_simulation!(app, seq, tail)
            end
        end
    end
    return nothing
end

"""Spawn the persistent worker if needed (idempotent while it is alive)."""
function _ensure_worker!(app::GuiApp)
    proc = app.worker_proc
    if proc !== nothing && app.worker_in !== nothing && process_running(proc)
        return true
    end
    _drop_worker!(app)
    errf = joinpath(app.tmpdir, "worker_stderr.txt")
    app.worker_errfile = errf
    in_pipe = Pipe()
    out_pipe = Pipe()
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(app.project_dir) $(app.worker_script)`
    new_proc = run(pipeline(cmd; stdin = in_pipe, stdout = out_pipe, stderr = errf),
                   wait = false)
    # Pipe convention: `in` is the write end (into the child's stdin),
    # `out` is the read end (from the child's stdout). Close the parent's
    # copies of the child-side ends so EOF propagates in both directions.
    close(in_pipe.out)
    close(out_pipe.in)
    app.worker_proc = new_proc
    app.worker_in = in_pipe.in
    app.worker_ready = false
    @async _worker_reader!(app, new_proc, out_pipe.out)
    return true
end

function _start_simulation!(app::GuiApp)
    app.running && return
    app.seq += 1
    seq = app.seq

    # Commit any text still being edited in a parameter box before snapshotting.
    for spec in PARAM_SPECS
        _commit_box!(app.boxes[spec.key])
    end
    snapshot = Dict{String,Any}(k => v for (k, v) in app.params)
    snapshot["dynamic"] = _solver_is_dynamic(app)
    initial_kind = String(app.initial_menu.selection[])

    try
        _ensure_worker!(app)
    catch err
        _set_status!(app, "Simulation #$seq failed: could not start worker: " *
                          sprint(showerror, err))
        return
    end
    app.pending_seq = seq
    app.running = true
    app.cancel_requested = false
    _set_status!(app, "Simulation #$seq running...")
    try
        println(app.worker_in,
                JSON3.write(Dict("seq" => seq, "params" => snapshot,
                                 "initial_kind" => initial_kind)))
        flush(app.worker_in)
    catch err
        app.running = false
        app.pending_seq = 0
        _drop_worker!(app)
        _fail_simulation!(app, seq, sprint(showerror, err))
    end
    return
end

function _cancel_simulation!(app::GuiApp)
    if app.running
        app.cancel_requested = true
        if app.worker_proc !== nothing
            try
                kill(app.worker_proc, 9)
            catch
            end
        end
        _set_status!(app, "Cancelling simulation...")
    else
        _set_status!(app, "No simulation is running.")
    end
    return
end

# ---------------------------------------------------------------------------
# GUI construction
# ---------------------------------------------------------------------------

"""Build the native Makie live visualisation figure and return `(fig, app)`."""
function _build_gui()
    project_dir = normpath(joinpath(@__DIR__, ".."))
    worker_script = joinpath(project_dir, "scripts", "worker_server.jl")
    tmpdir = mktempdir(; prefix = "rheoflag_gui_")
    atexit(() -> rm(tmpdir; force = true, recursive = true))

    fig_size = _initial_figure_size()
    fig = Figure(size = fig_size, backgroundcolor = C_BG, fontsize = 13,
                 figure_padding = (16, 16, 16, 16))
    try
        colsize!(fig.layout, 1, Fixed(460))
        colsize!(fig.layout, 2, Relative(1.0))
        rowsize!(fig.layout, 1, Relative(1.0))
    catch
    end
    left = GridLayout(fig[1, 1]; tellwidth = false, tellheight = false,
                      default_rowgap = 3, default_colgap = 8)
    right = GridLayout(fig[1, 2]; tellwidth = false, tellheight = false,
                       default_rowgap = 6, default_colgap = 8)

    specs = Dict{String,ParameterSpec}(s.key => s for s in PARAM_SPECS)
    params = default_values()
    sliders = Dict{String,Any}()
    boxes = Dict{String,Any}()
    dial_ref = Ref{Any}(nothing)
    solver_ref = Ref{Any}(nothing)
    groups = Dict{String,Any}()

    # Relative column geometry lets the parameter panel narrow on small screens.
    try
        colsize!(left, 1, Relative(0.45))
        colsize!(left, 2, Relative(0.36))
        colsize!(left, 3, Relative(0.19))
    catch
    end
    left_w = 460.0

    # ---- Left panel: title, initial condition, foldable parameter groups ----
    r = 1
    Label(left[r, 1:3], "Live Viscoelastic Filament Simulator";
          fontsize = 17, color = C_ACCENT_LIGHT, halign = :left,
          justification = :left, tellwidth = false)
    rowsize!(left, r, Fixed(30))
    r += 1

    Label(left[r, 1], "Initial condition"; color = C_TEXT, halign = :left,
          justification = :left, fontsize = 13, tellwidth = false)
    initial_menu = _dark_menu(left[r, 2:3], INITIAL_KINDS, "Straight")
    rowsize!(left, r, Fixed(28))
    r += 1

    group_order = ["Internal", "External", "Simulation"]
    group_titles = Dict("Internal" => "Internal parameters",
                        "External" => "External parameters",
                        "Simulation" => "Simulation parameters")

    app_ref = Ref{Any}(nothing)

    for group in group_order
        outer_row = r
        gl = GridLayout(left[r, 1:3]; tellwidth = false, tellheight = false,
                        default_rowgap = 3, default_colgap = 8)
        try
            colsize!(gl, 1, Relative(0.45))
            colsize!(gl, 2, Relative(0.36))
            colsize!(gl, 3, Relative(0.19))
        catch
        end

        title = group_titles[group]
        header = _dark_button(gl[1, 1:3]; label = "▾ " * title, fontsize = 14,
                              buttoncolor = C_BG, labelcolor = C_ACCENT_LIGHT,
                              hovercolor = C_SURFACE,
                              activecolor = C_PANEL,
                              strokecolor = C_BG, cornerradius = 4)
        try
            header.width = Auto()
            header.height = 26
            header.halign = :left
            header.valign = :center
            header.padding = (4, 4, 4, 4)
            header.labelcolor_hover = C_ACCENT_LIGHT
            header.labelcolor_active = C_ACCENT_LIGHT
            header.strokewidth = 0
        catch
        end
        rowsize!(gl, 1, Fixed(26))

        grows = Int[]
        gheights = Float64[]
        gwidgets = Any[]
        gr = 2

        if group == "Simulation"
            lbl = Label(gl[gr, 1], "Solving method";
                        fontsize = 12, color = C_TEXT, halign = :left,
                        justification = :left, tellwidth = false)
            solver_ref[] = _dark_menu(gl[gr, 2:3], SOLVER_METHODS,
                                      "Static equilibrium"; fontsize = 12)
            push!(gwidgets, lbl, solver_ref[])
            push!(grows, gr)
            push!(gheights, 28.0)
            rowsize!(gl, gr, Fixed(28))
            gr += 1
        end

        for spec in PARAM_SPECS
            spec.group == group || continue
            row_h = spec.dial ? 160.0 : 28.0
            lbl = Label(gl[gr, 1], _makie_label(spec.label);
                        fontsize = 12, color = C_TEXT, halign = :left,
                        justification = :left, valign = :center,
                        tellwidth = false, padding = (0, 0, 0, 0))
            local_control = if spec.dial
                d = _build_flow_dial(gl[gr, 2],
                                     value_to_position(spec, params[spec.key]))
                dial_ref[] = d
                d
            else
                sl = _dark_slider(gl[gr, 2], 0.0:0.001:1.0,
                                  value_to_position(spec, params[spec.key]))
                try
                    sl.width = Relative(1.0)
                    sl.tellwidth = false
                catch
                end
                sl
            end
            box = _dark_textbox(gl[gr, 3];
                                stored_string = format_value(spec, params[spec.key]),
                                placeholder = "", fontsize = 12)
            sliders[spec.key] = local_control
            boxes[spec.key] = box
            push!(gwidgets, lbl, local_control, box)
            push!(grows, gr)
            push!(gheights, row_h)
            rowsize!(gl, gr, Fixed(row_h))

            let local_spec = spec, local_slider = local_control, local_box = box
                # Slider/dial -> value + textbox
                on(local_slider.value) do pos
                    app = app_ref[]
                    app === nothing && return
                    app.updating && return
                    app.updating = true
                    try
                        key = local_spec.key
                        val = position_to_value(local_spec, pos)
                        app.params[key] = val
                        _set_box_text!(local_box, format_value(local_spec, val))
                        if key in LINKED_SIM_KEYS
                            _relink_simulation!(app, key)
                        end
                    finally
                        app.updating = false
                    end
                    _mark_params_changed!(app)
                    _update_dial!(app)
                    return
                end

                # Textbox -> value + slider/dial (with revert on invalid input)
                on(local_box.stored_string) do text
                    app = app_ref[]
                    app === nothing && return
                    app.updating && return
                    app.updating = true
                    try
                        key = local_spec.key
                        val = parse_value(local_spec, text)
                        app.params[key] = val
                        _set_slider!(local_slider, value_to_position(local_spec, val))
                        _set_box_text!(local_box, format_value(local_spec, val))
                        if key in LINKED_SIM_KEYS
                            _relink_simulation!(app, key)
                        end
                    catch err
                        _set_box_text!(local_box,
                                       format_value(local_spec, app.params[local_spec.key]))
                        _set_status!(app, "Invalid value for $(local_spec.key): " *
                                          sprint(showerror, err))
                    finally
                        app.updating = false
                    end
                    _update_dial!(app)
                    return
                end

                # Commit edited text when the box loses focus.
                on(local_box.focused) do focused
                    app = app_ref[]
                    app === nothing && return
                    focused && return
                    app.updating && return
                    _commit_box!(local_box)
                    return
                end
            end
            gr += 1
        end

        expanded_h = 26.0 + sum(gheights) + 3.0 * length(grows)
        groups[group] = ParamGroup(group, title, gl, header, gwidgets,
                                   grows, gheights, outer_row,
                                   expanded_h, 26.0)
        rowsize!(left, outer_row, Fixed(expanded_h))
        r += 1
    end

    # Spacer anchors the action area to the bottom of the panel.
    Label(left[r, 1:3], ""; tellwidth = false, tellheight = false)
    rowsize!(left, r, Auto(1.0))
    r += 1

    # Large central Simulate button and adjacent square Cancel button.
    btn_row = GridLayout(left[r, 1:3]; tellwidth = false, tellheight = false,
                         default_colgap = 6)
    try
        colsize!(btn_row, 1, Fixed(left_w - 52.0 - 6.0))
        colsize!(btn_row, 2, Fixed(52.0))
        rowsize!(btn_row, 1, Fixed(52))
    catch
    end
    sim_btn = _dark_button(btn_row[1, 1]; label = "Simulate", fontsize = 16,
                           buttoncolor = _rgb("#3b82f6"),
                           labelcolor = RGBf(1, 1, 1),
                           hovercolor = _rgb("#4f8cff"),
                           activecolor = _rgb("#2563eb"),
                           strokecolor = C_BLUE, cornerradius = 8)
    cancel_btn = _dark_button(btn_row[1, 2]; label = "■", fontsize = 20,
                              buttoncolor = _rgb("#1d1519"), labelcolor = C_RED,
                              hovercolor = _rgb("#2a1b20"),
                              activecolor = _rgb("#140d10"),
                              strokecolor = _rgb("#5a2c2c"), cornerradius = 6)
    try
        sim_btn.width = left_w - 52.0 - 6.0
        sim_btn.height = 52
        sim_btn.halign = :center
        sim_btn.valign = :center
        cancel_btn.width = 52
        cancel_btn.height = 52
        cancel_btn.halign = :center
        cancel_btn.valign = :center
    catch
    end
    rowsize!(left, r, Fixed(52))
    r += 1

    reset_btn = _dark_button(left[r, 1:3]; label = "Reset parameters", fontsize = 13)
    try
        reset_btn.width = 180
        reset_btn.height = 30
        reset_btn.halign = :center
        reset_btn.valign = :center
    catch
    end
    rowsize!(left, r, Fixed(32))
    r += 1

    status_label = Label(left[r, 1:3],
                         "Set parameters and press Simulate to run a simulation.";
                         fontsize = 11, color = C_MUTED, halign = :left,
                         valign = :top, justification = :left,
                         width = left_w, word_wrap = true,
                         tellwidth = false, tellheight = true)
    rowsize!(left, r, Fixed(40))
    r += 1

    # ---- Right panel: two compact control rows, custom script row, plots ----
    controls1 = GridLayout(right[1, 1]; tellwidth = false, tellheight = false,
                           default_colgap = 8)
    Label(controls1[1, 1], "View"; color = C_TEXT, fontsize = 13,
          tellwidth = false, valign = :center)
    view_menu = _dark_menu(controls1[1, 2], VIEW_MODES, "Full filament";
                           fontsize = 12)
    pca_label = Label(controls1[1, 3], "PCA modes: 3"; color = C_TEXT, fontsize = 13,
                      tellwidth = false, valign = :center)
    pca_slider = _dark_slider(controls1[1, 4], 1:3, 3)
    play_btn = _dark_button(controls1[1, 5]; label = "Pause", fontsize = 13)
    try
        colsize!(controls1, 1, Fixed(28))
        colsize!(controls1, 2, Fixed(130))
        colsize!(controls1, 3, Fixed(84))
        colsize!(controls1, 4, Fixed(80))
        colsize!(controls1, 5, Fixed(58))
        view_menu.width = 130
        pca_slider.width = Relative(1.0)
        pca_slider.tellwidth = false
        play_btn.width = 58
        play_btn.height = 28
    catch
    end

    controls2 = GridLayout(right[2, 1]; tellwidth = false, tellheight = false,
                           default_colgap = 8)
    frame_slider = _dark_slider(controls2[1, 1], 0.0:0.001:1.0, 0.0)
    time_label = Label(controls2[1, 2], LaTeXString("t = -");
                       color = C_TEXT, fontsize = 13, tellwidth = false,
                       valign = :center)
    Label(controls2[1, 3], "Speed"; color = C_TEXT, fontsize = 13,
          tellwidth = false, valign = :center)
    speed_menu = _dark_menu(controls2[1, 4],
                            ["0.25x", "0.5x", "1x", "2x", "4x"], "1x";
                            fontsize = 12)
    try
        colsize!(controls2, 1, Auto())
        colsize!(controls2, 2, Fixed(108))
        colsize!(controls2, 3, Fixed(40))
        colsize!(controls2, 4, Fixed(60))
        frame_slider.width = Relative(1.0)
        frame_slider.tellwidth = false
        time_label.width = 108
        speed_menu.width = 60
    catch
    end

    custom = GridLayout(right[3, 1]; tellwidth = false, tellheight = false,
                        default_colgap = 8)
    Label(custom[1, 1], "Compression / transformation script";
          color = C_TEXT, fontsize = 13, tellwidth = false, halign = :left,
          justification = :left, valign = :center)
    custom_path_box = _dark_textbox(custom[1, 2];
                                     stored_string = default_script_path(),
                                     placeholder = "Path to a .jl script",
                                     fontsize = 12)
    reload_btn = _dark_button(custom[1, 3]; label = "Reload", fontsize = 13)
    try
        colsize!(custom, 1, Fixed(220))
        colsize!(custom, 2, Auto())
        colsize!(custom, 3, Fixed(72))
        rowsize!(custom, 1, Fixed(32))
        custom_path_box.width = Relative(1.0)
        custom_path_box.tellwidth = false
        reload_btn.width = 72
        reload_btn.height = 28
    catch
    end

    _axis_common = (; backgroundcolor = C_PLOT_BG,
                    xlabelcolor = C_MUTED, ylabelcolor = C_MUTED,
                    titlecolor = C_TEXT, xticklabelcolor = C_MUTED,
                    yticklabelcolor = C_MUTED,
                    bottomspinecolor = C_BORDER,
                    leftspinecolor = C_BORDER,
                    topspinecolor = C_BORDER,
                    rightspinecolor = C_BORDER,
                    xtickcolor = C_BORDER, ytickcolor = C_BORDER,
                    xgridcolor = C_BORDER, ygridcolor = C_BORDER,
                    xgridwidth = 0.5, ygridwidth = 0.5)
    ax_main = Axis(right[4, 1]; _axis_common...)
    ax_detail = Axis(right[5, 1]; _axis_common...)
    _configure_axis!(ax_main, true)
    _configure_axis!(ax_detail, false)
    try
        colsize!(right, 1, Relative(1.0))
        rowsize!(right, 1, Fixed(30))
        rowsize!(right, 2, Fixed(30))
        rowsize!(right, 3, Fixed(32))
    catch
    end
    rowsize!(right, 4, Auto(1.0))
    rowsize!(right, 5, Fixed(1))

    dial = dial_ref[]
    solver_menu = solver_ref[]
    app = GuiApp(fig, right, ax_main, ax_detail,
                 Any[], Any[], nothing, nothing,
                 specs, params, sliders, boxes,
                 dial, solver_menu, initial_menu,
                 view_menu, pca_slider, pca_label,
                 play_btn, frame_slider, speed_menu, time_label,
                 custom_path_box, reload_btn, status_label,
                 nothing, nothing, nothing, nothing, nothing, nothing, "",
                 1, 0.0, true, 1.0, false, false, nothing, 0,
                 false, false, tmpdir, project_dir, worker_script,
                 nothing, nothing, false, "", 0,
                 Dict{String,Any}(), Dict{String,Any}(), Dict{String,Any}(), "",
                 Set{String}(),
                 left, groups, Dict{String,Bool}(name => true for name in group_order),
                 Dict{String,Bool}(), sim_btn, cancel_btn, btn_row, left_w)
    app_ref[] = app

    # ---- Foldable section headers ----
    for (name, g) in groups
        let group_name = name
            on(g.header.clicks) do _
                shown = get(app.group_state, group_name, true)
                desired = !shown
                app.group_expanded[group_name] = desired
                _fit_groups!(app; keep = desired ? group_name : nothing)
                return
            end
        end
    end

    # ---- Button/control callbacks ----
    on(sim_btn.clicks) do _
        _start_simulation!(app)
    end
    on(cancel_btn.clicks) do _
        _cancel_simulation!(app)
    end
    on(reset_btn.clicks) do _
        _reset_parameters!(app)
    end
    on(custom_path_box.focused) do focused
        focused && return
        app.updating && return
        _commit_box!(custom_path_box)
        return
    end
    on(reload_btn.clicks) do _
        app.trace === nothing && return
        _refresh_custom!(app)
        _render_view!(app)
        _set_status!(app, app.custom_error === nothing ?
                     "Compression script reloaded." :
                     "Compression script error: " * app.custom_error)
    end
    on(view_menu.selection) do selection
        mode = String(selection)
        if mode == "Custom script" && app.trace !== nothing
            _commit_box!(custom_path_box)
            stored = try
                s = custom_path_box.stored_string[]
                s === nothing ? "" : String(s)
            catch
                ""
            end
            path = strip(stored)
            if path != app.custom_path_cached
                _refresh_custom!(app)
            end
        end
        _render_view!(app)
    end
    on(solver_menu.selection) do selection
        app.updating && return
        _update_dial!(app)
        _mark_params_changed!(app)
        return
    end
    on(pca_slider.value) do v
        try
            pca_label.text[] = "PCA modes: $(round(Int, v))"
        catch
        end
        _render_view!(app)
        return
    end
    on(play_btn.clicks) do _
        app.trace === nothing && return
        app.trace.static && return
        app.playing = !app.playing
        _update_play_label!(app)
        return
    end
    on(frame_slider.value) do v
        app.updating_frame && return
        app.trace === nothing && return
        n_t = length(app.trace.time)
        app.frame = clamp(round(Int, v * (n_t - 1)) + 1, 1, n_t)
        app.frame_accum = 0.0
        _render_view!(app)
    end
    on(speed_menu.selection) do selection
        txt = replace(String(selection), "x" => "")
        app.speed = tryparse(Float64, txt) === nothing ? 1.0 : parse(Float64, txt)
    end

    # ---- Responsive layout: fit sections and width to the window ----
    on(fig.scene.viewport) do _
        try
            _update_left_width!(app)
            _fit_groups!(app)
        catch
        end
        return
    end
    _update_left_width!(app)
    _fit_groups!(app)

    # ---- Animation driven by the Makie render loop ticks ----
    on(fig.scene.events.tick) do tick
        try
            trace = app.trace
            if trace !== nothing && !trace.static && app.playing && !app.running
                dt = clamp(Float64(tick.delta_time), 0.0, 0.25)
                app.frame_accum += dt * 30.0 * app.speed
                inc = floor(Int, app.frame_accum)
                if inc > 0
                    app.frame_accum -= inc
                    n_t = length(trace.time)
                    app.frame = mod1(app.frame + inc, n_t)
                    old = app.updating_frame
                    app.updating_frame = true
                    try
                        frac = n_t <= 1 ? 0.0 : (app.frame - 1) / (n_t - 1)
                        _set_slider!(app.frame_slider, frac)
                    finally
                        app.updating_frame = old
                    end
                    _render_view!(app)
                end
            end
        catch
            # Ignore callbacks arriving after the window has been closed.
        end
        return
    end

    _update_play_label!(app)
    _update_dial!(app)
    _render_view!(app)
    _set_status!(app, "Set parameters and press Simulate to run a simulation.")

    # Warm up first-use interaction code paths (menu open, textbox focus) so the
    # first click on these controls does not pay one-off compilation latency.
    try
        app.updating = true
        view_menu.is_open[] = true
        view_menu.is_open[] = false
        solver_menu.is_open[] = true
        solver_menu.is_open[] = false
        initial_menu.is_open[] = true
        initial_menu.is_open[] = false
        custom_path_box.focused[] = true
        custom_path_box.focused[] = false
        for box in values(boxes)
            box.focused[] = true
            box.focused[] = false
        end
    catch
    finally
        app.updating = false
    end
    return fig, app
end

"""Launch the native Makie live visualisation application (blocking)."""
function _warm_interactions!(app::GuiApp, screen)
    # Render one hidden frame through the menu-open and textbox-focus states so
    # their first-use plotting/compilation cost is paid before the window is
    # shown rather than on the user's first click.
    try
        app.updating = true
        try
            GLMakie.colorbuffer(screen)
            app.view_menu.is_open[] = true
            GLMakie.colorbuffer(screen)
            app.view_menu.is_open[] = false
            GLMakie.colorbuffer(screen)
            app.custom_path_box.focused[] = true
            GLMakie.colorbuffer(screen)
            app.custom_path_box.focused[] = false
            GLMakie.colorbuffer(screen)
        finally
            app.updating = false
        end
    catch
    end
    return nothing
end

function _launch_gui()
    GLMakie.activate!()
    fig, app = _build_gui()
    screen = Base.display(fig; visible = false)
    _warm_interactions!(app, screen)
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
    # Pre-spawn the persistent simulation worker so its startup and
    # warm-up overlap with the user setting parameters.
    try
        _ensure_worker!(app)
    catch
    end
    try
        wait(screen)
    catch
    end
    return fig
end


