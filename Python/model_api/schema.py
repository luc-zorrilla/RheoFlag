"""Generic declarative parameter definitions and schema containers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence


@dataclass(frozen=True)
class ParamSpec:
    key: str
    group: str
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
    # Periodic parameters wrap around on [lo, hi).
    periodic: bool = False


@dataclass(frozen=True)
class ChoiceParamSpec:
    key: str
    group: str
    label: str
    choices: tuple[str, ...]
    default: str
    tooltip: str = ""


@dataclass(frozen=True)
class ParameterGroup:
    """A named section in a parameter form."""

    key: str
    label: str
    index: int | None = None


class ParameterLink:
    """Hook invoked by a parameter panel after linked values change.

    Models can provide arbitrary value relationships without the generic panel
    knowing parameter names or physical formulas.
    """

    keys: tuple[str, ...] = ()

    def changed(self, panel, changed_key: str) -> None:
        raise NotImplementedError


@dataclass(frozen=True)
class TimeGridLink(ParameterLink):
    """Keep a uniform time grid consistent: dT = (T_max - T_min)/(N_T - 1)."""

    t_min_key: str = "T_min"
    t_max_key: str = "T_max"
    n_t_key: str = "N_T"
    dt_key: str = "dT"

    @property
    def keys(self) -> tuple[str, ...]:
        return (self.t_min_key, self.t_max_key, self.n_t_key, self.dt_key)

    @property
    def computed_key(self) -> str:
        return self.dt_key

    @property
    def reset_key(self) -> str:
        return self.n_t_key

    def changed(self, panel, changed_key: str) -> None:
        """Enforce dT = (T_max - T_min) / (N_T - 1) after a linked edit."""
        import math

        tmin_key, tmax_key, nt_key, dt_key = self.keys
        tmin_spec = panel._spec_by_key[tmin_key]
        tmax_spec = panel._spec_by_key[tmax_key]
        nt_spec = panel._spec_by_key[nt_key]
        dt_spec = panel._spec_by_key[dt_key]

        tmin = float(panel._values[tmin_key])
        tmax = float(panel._values[tmax_key])
        nt = int(round(float(panel._values[nt_key])))
        nt = max(int(round(nt_spec.lo)), min(int(round(nt_spec.hi)), nt))
        dt = float(panel._values[dt_key])

        def _order_time_bounds(changed: str):
            nonlocal tmin, tmax
            if tmax > tmin:
                return
            eps = max(1e-12, abs(tmin) * 1e-6)
            if changed == tmax_key:
                if tmax > tmin_spec.lo:
                    tmin = max(
                        tmin_spec.lo,
                        min(tmin_spec.hi, tmax - eps,
                            tmax * 0.5 if tmax > 0 else 0.0),
                    )
                if tmax <= tmin:
                    tmax = min(tmax_spec.hi, max(tmin + eps, tmax_spec.lo))
                if tmax <= tmin:
                    tmin = max(tmin_spec.lo, tmax - eps)
            else:
                if tmin < tmax_spec.hi:
                    tmax = min(tmax_spec.hi, max(tmax_spec.lo, tmin + eps))
                if tmax <= tmin:
                    tmin = max(tmin_spec.lo, min(tmin_spec.hi, tmax - eps))
            panel._set_row_value(tmin_key, tmin)
            panel._set_row_value(tmax_key, tmax)

        if changed_key == dt_key:
            _order_time_bounds(changed_key)
            span = max(tmax - tmin, 0.0)
            dt_input = max(dt, dt_spec.lo)
            if span <= 0.0:
                nt = max(int(round(nt_spec.lo)), 2)
            else:
                nt_float = span / dt_input + 1.0
                nt_hi = int(round(nt_spec.hi))
                if not math.isfinite(nt_float) or nt_float >= nt_hi:
                    nt = nt_hi
                else:
                    nt = int(round(nt_float))
                nt = max(int(round(nt_spec.lo)), min(nt_hi, nt))
            panel._set_row_value(nt_key, nt)
            span = max(tmax - tmin, 0.0)
            dt_actual = span / max(1, nt - 1)
            if not math.isfinite(dt_actual) or dt_actual <= 0.0:
                dt_actual = dt_spec.lo
            dt_actual = min(max(dt_actual, dt_spec.lo), dt_spec.hi)
            panel._set_row_value(dt_key, dt_actual)
            return

        _order_time_bounds(changed_key)
        nt = max(int(round(nt_spec.lo)), min(int(round(nt_spec.hi)), nt))
        panel._set_row_value(nt_key, nt)
        span = max(tmax - tmin, 0.0)
        dt_actual = span / max(1, nt - 1)
        if not math.isfinite(dt_actual) or dt_actual <= 0.0:
            dt_actual = dt_spec.lo
        dt_actual = min(max(dt_actual, dt_spec.lo), dt_spec.hi)
        panel._set_row_value(dt_key, dt_actual)


@dataclass(frozen=True)
class ParameterSchema:
    """Ordered parameter specs, groups and optional value-link rules."""

    specs: tuple = ()
    groups: tuple[ParameterGroup, ...] = ()
    links: tuple[ParameterLink, ...] = ()

    def __post_init__(self):
        specs = tuple(self.specs)
        groups = tuple(self.groups)
        if not groups:
            seen: dict[str, str] = {}
            for spec in specs:
                seen.setdefault(spec.group, str(spec.group))
            groups = tuple(
                ParameterGroup(key, label)
                for key, label in seen.items()
            )
        object.__setattr__(self, "specs", specs)
        object.__setattr__(self, "groups", groups)
        object.__setattr__(self, "links", tuple(self.links))

    @property
    def spec_by_key(self) -> dict:
        return {spec.key: spec for spec in self.specs}

    def default_values(self, *, numeric_only: bool = False) -> dict:
        out = {}
        for spec in self.specs:
            if numeric_only and isinstance(spec, ChoiceParamSpec):
                continue
            out[spec.key] = spec.default
        return out

    def keys(self) -> tuple[str, ...]:
        return tuple(spec.key for spec in self.specs)

    def group(self, key: str) -> ParameterGroup | None:
        for group in self.groups:
            if group.key == key:
                return group
        return None


def infer_schema(specs: Sequence, *, groups: Iterable = (),
                 links: Iterable[ParameterLink] = ()) -> ParameterSchema:
    """Build a schema from a list of specs, deriving groups by first use."""
    return ParameterSchema(
        specs=tuple(specs),
        groups=tuple(groups),
        links=tuple(links),
    )
