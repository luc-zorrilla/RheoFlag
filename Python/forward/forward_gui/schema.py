"""Declarative parameter definitions for the live filament GUI."""

from dataclasses import dataclass
import math
from typing import Literal


@dataclass(frozen=True)
class ParamSpec:
    key: str
    group: Literal["Internal", "External", "Simulation"]
    label: str
    lo: float
    hi: float
    default: float
    log: bool = False
    allow_zero: bool = False
    integer: bool = False
    decimals: int = 5
    # Display scale: slider/editor work in spec units, while values() returns
    # the actual physical value = displayed value * display_scale.
    display_scale: float = 1.0
    dial: bool = False
    # Periodic parameters wrap around on [lo, hi); e.g. psi in [-pi, pi).
    periodic: bool = False


@dataclass(frozen=True)
class ChoiceParamSpec:
    key: str
    group: Literal["Internal", "External", "Simulation"]
    label: str
    choices: tuple[str, ...]
    default: str
    tooltip: str = ""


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
    ParamSpec("Sp4", "Internal", r"Hydrodynamic timescale $\mathrm{Sp}^4$",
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
    ParamSpec("T_sim_max", "Simulation",
              r"Max simulation time $T_{\mathrm{sim,max}}$",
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


def default_values() -> dict:
    return {spec.key: spec.default for spec in PARAM_SPECS}
