"""Filament-specific parameter definitions for the live GUI."""

from dataclasses import replace
import math

from model_api.schema import (
    ChoiceParamSpec,
    ParamSpec,
    ParameterSchema,
    TimeGridLink,
)


_DEFAULT_T_MAX = 10.0
_DEFAULT_N_T = 200
_DEFAULT_DT = _DEFAULT_T_MAX / (_DEFAULT_N_T - 1)

# Logarithmic sliders:
#   - A, Sp4, Beta, k0, tau_b, tau_s, w0 are mapped logarithmically.
#   - A, Beta, k0, tau_b, tau_s, w0 also have a dedicated zero position at the
#     left end of the slider.
PARAM_SPECS = [
    # Internal parameters
    ParamSpec("N", "Internal", "Segments $N$", 2, 10_000, 10, integer=True),
    ParamSpec("Sp4", "Internal", r"Elasto-hydrodynamic timescale $\mathrm{Sp}^4$",
              1e-12, 1e12, 1.0, log=True),
    ParamSpec("k0", "Internal", r"Base elasticity $k_0$",
              1e-12, 1e12, 1e12, log=True, allow_zero=True),
    ParamSpec("Beta", "Internal", r"Shear elasticity $\beta$",
              1e-12, 1e12, 0.0, log=True, allow_zero=True),
    ParamSpec("tau_b", "Internal", r"Bending viscosity $\tau_b$",
              1e-12, 1e12, 0.0, log=True, allow_zero=True),
    ParamSpec("tau_s", "Internal", r"Shear viscosity $\tau_s$",
              1e-12, 1e12, 0.0, log=True, allow_zero=True),
    ParamSpec("gamma", "Internal", r"Drag ratio $\gamma$",
              1e-3, 1e3, 2.0, log=True),

    # External parameters
    ParamSpec("A", "External", "Flow amplitude $A$",
              1e-12, 1e12, 1e-3, log=True, allow_zero=True),
    ParamSpec("w0", "External", r"Flow frequency $\omega_0$",
              1e-12, 1e12, 0.0, log=True, allow_zero=True),
    # psi is shown/edited in units of pi on the full circle [-1, 1), and
    # stored in radians on [-pi, pi). Default displayed value is +1/2.
    ParamSpec("psi", "External", r"Flow angle $\psi$ ($\times\pi$)",
              -1.0, 1.0, 0.5 * math.pi, decimals=4, display_scale=math.pi,
              dial=True, periodic=True),

    # Simulation parameters
    ParamSpec("T_min", "Simulation", r"Start time $T_{\mathrm{min}}$",
              1e-12, 1e12, 0.0, log=True, allow_zero=True),
    ParamSpec("T_max", "Simulation", r"End time $T_{\mathrm{max}}$",
              1e-12, 1e12, _DEFAULT_T_MAX, log=True, allow_zero=True),
    ParamSpec("N_T", "Simulation", r"Number of samples $N_T$",
              2, 1e12, _DEFAULT_N_T, integer=True, log=True),
    ParamSpec("dT", "Simulation", r"Time step $\Delta T$",
              1e-12, 1e12, _DEFAULT_DT, log=True),
    ParamSpec("T_sim_max", "Simulation", "Max simulation time",
              1e-12, 1e12, 20.0, log=True, decimals=2),
]


# SciPy solver methods supported by the forward GUI.  Dynamic runs call
# scipy.integrate.solve_ivp; static runs call scipy.optimize.root.
DYNAMIC_SOLVER_METHODS = (
    "BDF",
    "RK23",
    "RK45",
    "DOP853",
    "Radau",
    "LSODA",
)
STATIC_SOLVER_METHODS = (
    "hybr",
    "lm",
    "broyden1",
    "broyden2",
    "anderson",
    "linearmixing",
    "diagbroyden",
    "excitingmixing",
    "krylov",
    "df-sane",
)
DEFAULT_DYNAMIC_SOLVER = "BDF"
DEFAULT_STATIC_SOLVER = "hybr"

SOLVER_METHOD_SPEC = ChoiceParamSpec(
    "solver_method",
    "Simulation",
    "Solver method",
    STATIC_SOLVER_METHODS,
    DEFAULT_STATIC_SOLVER,
    tooltip=(
        r"Numerical method passed to SciPy's $\mathrm{solve\_ivp}$ (dynamic) "
        r"or $\mathrm{optimize.root}$ (static)."
    ),
)

STATIC_SOLVER_OPTION_SPECS = [
    ParamSpec(
        "solver_tol", "Simulation", "Solver tolerance",
        1e-15, 1e-1, 1e-8, log=True,
    ),
    ParamSpec(
        "solver_work_limit", "Simulation", "Solver work limit",
        0, 1_000_000, 0, integer=True,
    ),
]
STATIC_SOLVER_OPTION_KEYS = tuple(
    spec.key for spec in STATIC_SOLVER_OPTION_SPECS
)

# Options shared by all SciPy solve_ivp methods exposed in the forward GUI.
DYNAMIC_SOLVER_OPTION_SPECS = [
    ParamSpec(
        "solver_rtol", "Simulation", "Relative tolerance",
        1e-12, 1e-1, 1e-3, log=True,
    ),
    ParamSpec(
        "solver_atol", "Simulation", "Absolute tolerance",
        1e-15, 1e12, 1e-6, log=True,
    ),
    ParamSpec(
        "solver_max_step", "Simulation", "Max solver step",
        1e-12, 1e12, 0.0, log=True, allow_zero=True,
    ),
    ParamSpec(
        "solver_first_step", "Simulation", "Initial solver step",
        1e-12, 1e12, 0.0, log=True, allow_zero=True,
    ),
]
DYNAMIC_SOLVER_OPTION_KEYS = tuple(
    spec.key for spec in DYNAMIC_SOLVER_OPTION_SPECS
)

# Forward-GUI-only specs.  PARAM_SPECS remains numeric-only so the inverse GUI
# can keep sharing the same numeric parameter panel and saved config schema.
FORWARD_PARAM_SPECS = [
    *PARAM_SPECS,
    SOLVER_METHOD_SPEC,
    *STATIC_SOLVER_OPTION_SPECS,
    *DYNAMIC_SOLVER_OPTION_SPECS,
]

FORWARD_SCHEMA = ParameterSchema(
    specs=tuple(FORWARD_PARAM_SPECS),
    links=(TimeGridLink(),),
)

# Inverse-GUI true panel: internal parameters plus the initial condition.
# External and simulation amounts are supplied by the batch editors instead.
INTERNAL_PARAM_SPECS = tuple(
    spec for spec in PARAM_SPECS if spec.group == "Internal"
)
INITIAL_CONDITION_SPEC = ChoiceParamSpec(
    "initial_kind",
    "Internal",
    "Initial condition",
    ("Straight", "Proximal bend"),
    "Straight",
    tooltip="Initial filament shape used by the ground-truth simulations.",
)
INVERSE_TRUE_PARAM_SPECS = tuple(
    replace(spec, group="Internal parameters")
    for spec in (*INTERNAL_PARAM_SPECS, INITIAL_CONDITION_SPEC)
)
INVERSE_TRUE_SCHEMA = ParameterSchema(
    specs=INVERSE_TRUE_PARAM_SPECS,
    links=(),
)

# Keep the legacy all-parameter truth schema available for older callers.
TRUE_PARAM_SPECS = tuple(PARAM_SPECS)
TRUE_PARAM_SCHEMA = ParameterSchema(
    specs=TRUE_PARAM_SPECS,
    links=(TimeGridLink(),),
)


def default_values() -> dict:
    return {spec.key: spec.default for spec in PARAM_SPECS}
