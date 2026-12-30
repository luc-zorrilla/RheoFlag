#!/usr/bin/env python3
"""Generate the precomputed inverse-showcase assets.

The inverse web GUI is preset-first: every curated recovery scenario is run
here with the same browser inference runner used by custom Pyodide runs, and
the full result (estimates, diagnostics, inference steps and filament traces)
is bundled as a static asset. Selecting a stored preset is instant; editing
the setup switches to a custom case that runs locally in the browser.

Usage:
    python3 scripts/generate_inverse_showcase.py          # write asset
    python3 scripts/generate_inverse_showcase.py --check  # verify asset
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WEB = HERE.parent
sys.path.insert(0, str(WEB / "python"))

from rheoflag_web.inference_runner import run_inference  # noqa: E402
from rheoflag_web.model import FIXED  # noqa: E402

DEST = WEB / "src" / "showcase" / "inverseShowcase.generated.json"

PROVENANCE_FILES = (
    "scripts/generate_inverse_showcase.py",
    "python/rheoflag_web/model.py",
    "python/rheoflag_web/physics.py",
    "python/rheoflag_web/models.py",
    "python/rheoflag_web/engine.py",
    "python/rheoflag_web/inference_runner.py",
    "python/rheoflag_web/desktop_inference/inference/engine.py",
    "python/rheoflag_web/desktop_inference/inference/passes.py",
    "python/rheoflag_web/desktop_inference/inference/transforms.py",
)


def _provenance() -> dict:
    """Deterministic fingerprint of the source files that produce this asset."""
    digest = hashlib.sha256()
    for rel in PROVENANCE_FILES:
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update((WEB / rel).read_bytes())
        digest.update(b"\0")
    return {
        "schemaVersion": 1,
        "sourceHash": digest.hexdigest(),
        "sources": list(PROVENANCE_FILES),
    }


PI2 = math.pi / 2.0
A_DEFAULT = 1e-3
W0_DEFAULT = 1.0

# Fixed inference bounds shown in the UI pill and sent with every request.
BOUNDS = {
    "Sp4": [1e-6, 1e6],
    "tau_b": [0.0, 1e6],
}
GUESSES = {
    "Sp4": 0.1,
    "tau_b": 0.0,
}
OPTIMIZER = {
    "method": "basinhopping",
    "seed": 0,
    "time_budget_s": 600.0,
}


def _internal(sp4: float, tau_b: float) -> dict:
    return {
        "Sp4": float(sp4),
        "Beta": 0.0,
        "tau_b": float(tau_b),
        "tau_s": 0.0,
    }


def _condition(label: str, dynamic: bool) -> dict:
    return {
        "label": label,
        "A": A_DEFAULT,
        "w0": W0_DEFAULT if dynamic else 0.0,
        "psi": PI2,
        "initial_kind": "Straight",
    }


def _param(key: str) -> dict:
    lower, upper = BOUNDS[key]
    return {
        "key": key,
        "guess": GUESSES[key],
        "lower": lower,
        "upper": upper,
    }


PRESETS = [
    {
        "id": "elasticity-recovery",
        "name": "Elasticity recovery",
        "summary": "Sp⁴ inferred from a static bend",
        "description": (
            "Recover bending elasticity Sp⁴ from one static simulation under "
            "constant flow. The ground-truth viscosity is τ = 0, so only a "
            "static observation is allowed."
        ),
        "setup": {
            "true_internal": _internal(1.0, 0.0),
            "base_internal": _internal(1.0, 0.0),
            "conditions": [_condition("Static bend", dynamic=False)],
            "params": [_param("Sp4")],
            "passes": [{"kind": "elastic"}],
        },
    },
    {
        "id": "viscous-recovery",
        "name": "Viscous recovery",
        "summary": "τ inferred from oscillatory flow",
        "description": (
            "Recover bending viscosity τ from one dynamic observation under "
            "oscillatory flow. The elastic pass is skipped because viscosity "
            "is inferred on its own; Sp⁴ is held at its ground-truth value."
        ),
        "setup": {
            "true_internal": _internal(1.0, 1.0),
            "base_internal": _internal(1.0, 1.0),
            "conditions": [_condition("Dynamic oscillation", dynamic=True)],
            "params": [_param("tau_b")],
            "passes": [{"kind": "viscous"}],
        },
    },
    {
        "id": "two-pass-recovery",
        "name": "Two-pass recovery",
        "summary": "Static Sp⁴, then dynamic τ",
        "description": (
            "Infer Sp⁴ from the static observation in an elastic pass, then "
            "carry that estimate into a viscous pass that infers τ from the "
            "dynamic observation."
        ),
        "setup": {
            "true_internal": _internal(1.0, 1.0),
            "base_internal": _internal(1.0, 1.0),
            "conditions": [
                _condition("Static bend", dynamic=False),
                _condition("Dynamic oscillation", dynamic=True),
            ],
            "params": [_param("Sp4"), _param("tau_b")],
            "passes": [{"kind": "elastic"}, {"kind": "viscous"}],
        },
    },
    {
        "id": "joint-recovery",
        "name": "Joint recovery",
        "summary": "Sp⁴ and τ inferred together",
        "description": (
            "Infer Sp⁴ and τ simultaneously from the combined static and "
            "dynamic observations in one joint pass."
        ),
        "setup": {
            "true_internal": _internal(1.0, 1.0),
            "base_internal": _internal(1.0, 1.0),
            "conditions": [
                _condition("Static bend", dynamic=False),
                _condition("Dynamic oscillation", dynamic=True),
            ],
            "params": [_param("Sp4"), _param("tau_b")],
            "passes": [{"kind": "joint"}],
        },
    },
]

SCHEMA_VERSION = 1


def _round_sig(value: float, digits: int = 9) -> float:
    v = float(value)
    if v == 0.0:
        return 0.0
    if not math.isfinite(v):
        return None
    return float(f"{v:.{digits}g}")


def _jsonable(value, digits: int = 9):
    if isinstance(value, dict):
        return {str(k): _jsonable(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v, digits) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist(), digits)
    if isinstance(value, (np.floating, float)):
        return _round_sig(float(value), digits)
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _run_preset(preset: dict) -> dict:
    setup = preset["setup"]
    request = {
        "target": {
            "source": "synthetic",
            "base_internal": setup["base_internal"],
            "true_internal": setup["true_internal"],
            "conditions": setup["conditions"],
        },
        "params": setup["params"],
        "passes": setup["passes"],
        "optimizer": OPTIMIZER,
    }
    return run_inference(request)


# ---------------------------------------------------------------------------
# Bounds / grid metadata (kept in the asset so the UI never hardcodes drift)
# ---------------------------------------------------------------------------
def _grid_rule() -> dict:
    return {
        "mode": "period-window",
        "T_min": "10 * T0",
        "T_max": "20 * T0",
        "N_T": 501,
        "dT": "T0 / 50",
        "note": (
            "T0 = 1 / f0 = 2*pi / w0. The derived grid is [10 T0, 20 T0] "
            "with dT = T0 / 50 and 501 samples; for w0 = 1 this is "
            "[20*pi, 40*pi] with dT = pi / 25."
        ),
    }


def build_payload() -> dict:
    presets_out = []
    for preset in PRESETS:
        started = time.perf_counter()
        raw_result = _run_preset(preset)
        elapsed = time.perf_counter() - started
        print(
            f"  {preset['id']}: {elapsed:.2f}s, "
            f"loss={raw_result.get('inferred_loss')}",
            file=sys.stderr,
            flush=True,
        )
        presets_out.append({
            "id": preset["id"],
            "name": preset["name"],
            "summary": preset["summary"],
            "description": preset["description"],
            "setup": _jsonable(preset["setup"]),
            "result": _jsonable(raw_result),
        })

    return {
        "schemaVersion": SCHEMA_VERSION,
        "generatedBy": "Web/scripts/generate_inverse_showcase.py",
        "provenance": _provenance(),
        "fixed": {
            "N": int(FIXED["N"]),
            "k0": float(FIXED["k0"]),
            "gamma": float(FIXED["gamma"]),
            "psi": float(PI2),
            "T_min": float(FIXED["T_min"]),
            "T_sim_max": float(FIXED["T_sim_max"]),
            "A_default": A_DEFAULT,
            "w0_default": W0_DEFAULT,
            "bounds": BOUNDS,
            "guesses": GUESSES,
            "optimizer": OPTIMIZER,
            "dynamic_grid": _grid_rule(),
        },
        "presets": presets_out,
    }


def _close(existing, recomputed, label: str, rtol: float, atol: float) -> list[str]:
    a = np.asarray(existing, dtype=float)
    b = np.asarray(recomputed, dtype=float)
    if a.shape != b.shape:
        return [f"{label}: shape {a.shape} != {b.shape}"]
    if not np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True):
        return [f"{label}: numerical values differ"]
    return []


def _compare_value(
    existing, recomputed, label: str, rtol: float = 1e-4, atol: float = 1e-8
) -> list[str]:
    """Compare JSON values, allowing solver-build drift in numbers."""
    if isinstance(existing, dict) and isinstance(recomputed, dict):
        if set(existing) != set(recomputed):
            return [f"{label}: keys differ"]
        problems: list[str] = []
        for key in sorted(existing):
            problems += _compare_value(
                existing[key], recomputed[key], f"{label}.{key}", rtol, atol
            )
        return problems
    if isinstance(existing, (list, tuple)) and isinstance(recomputed, (list, tuple)):
        if len(existing) != len(recomputed):
            return [f"{label}: length differs"]
        problems = []
        for i, (a, b) in enumerate(zip(existing, recomputed)):
            problems += _compare_value(a, b, f"{label}[{i}]", rtol, atol)
        return problems
    if (
        isinstance(existing, (int, float))
        and not isinstance(existing, bool)
        and isinstance(recomputed, (int, float))
        and not isinstance(recomputed, bool)
    ):
        a, b = float(existing), float(recomputed)
        if not (math.isnan(a) and math.isnan(b)) and not math.isclose(
            a, b, rel_tol=rtol, abs_tol=atol
        ):
            return [f"{label}: numerical values differ"]
        return []
    if existing != recomputed:
        return [f"{label}: value differs"]
    return []


def _result_core(result: dict) -> dict:
    return {
        "target": result.get("target"),
        "rows": result.get("rows"),
        "merged": result.get("merged"),
        "fitted_internal": result.get("fitted_internal"),
        "initial_internal": result.get("initial_internal"),
        "initial_loss": result.get("initial_loss"),
        "inferred_loss": result.get("inferred_loss"),
        "passes": result.get("passes"),
        "observations": result.get("observations"),
    }


def check_payload(existing: dict, recomputed: dict) -> list[str]:
    problems: list[str] = []
    if existing.get("schemaVersion") != recomputed["schemaVersion"]:
        problems.append("schemaVersion differs")
    if existing.get("provenance") != recomputed["provenance"]:
        problems.append("provenance differs (simulation/model source changed)")
    if existing.get("fixed") != recomputed["fixed"]:
        problems.append("fixed parameters differ")
    old_presets = existing.get("presets") or []
    if len(old_presets) != len(recomputed["presets"]):
        problems.append("preset count differs")
        return problems
    for old, new in zip(old_presets, recomputed["presets"]):
        pid = new["id"]
        for key in ("id", "name", "summary", "description", "setup"):
            if old.get(key) != new[key]:
                problems.append(f"preset {pid}.{key} differs")
        old_res = old.get("result") or {}
        new_res = new["result"]
        for key in (
            "target", "merged", "fitted_internal", "initial_internal",
            "optimizer_method",
        ):
            problems += _compare_value(
                old_res.get(key), new_res.get(key), f"preset {pid}.result.{key}"
            )
        for key in ("initial_loss", "inferred_loss"):
            old_v = old_res.get(key)
            new_v = new_res.get(key)
            if old_v is None or new_v is None:
                if old_v is not new_v:
                    problems.append(f"preset {pid}.result.{key} differs")
            elif not math.isclose(float(old_v), float(new_v), rel_tol=1e-4, abs_tol=1e-8):
                problems.append(f"preset {pid}.result.{key} differs")
        old_rows = old_res.get("rows") or []
        new_rows = new_res.get("rows") or []
        if len(old_rows) != len(new_rows):
            problems.append(f"preset {pid}.result.rows differs in length")
        else:
            for i, (a, b) in enumerate(zip(old_rows, new_rows)):
                for key in ("pass_name", "param", "true", "converged"):
                    if a.get(key) != b.get(key):
                        problems.append(f"preset {pid}.rows[{i}].{key} differs")
                for key in ("initial", "inferred", "loss", "rel_error", "std_error"):
                    av, bv = a.get(key), b.get(key)
                    label = f"preset {pid}.rows[{i}].{key}"
                    if av is None or bv is None:
                        if av is not bv:
                            problems.append(f"{label} differs")
                        continue
                    if key == "std_error":
                        rtol, atol = 5e-3, 1e-6
                    elif key == "rel_error":
                        rtol, atol = 1e-3, 1e-6
                    else:
                        rtol, atol = 1e-4, 1e-8
                    if not math.isclose(float(av), float(bv), rel_tol=rtol, abs_tol=atol):
                        problems.append(f"{label} differs")
        old_obs = old_res.get("observations") or []
        new_obs = new_res.get("observations") or []
        if len(old_obs) != len(new_obs):
            problems.append(f"preset {pid}.result.observations differs in length")
        else:
            for i, (a, b) in enumerate(zip(old_obs, new_obs)):
                # Dynamic solver runs can drift slightly across SciPy builds;
                # static traces are compared tightly.
                dynamic = bool(b.get("dynamic"))
                rtol, atol = (5e-3, 1e-5) if dynamic else (1e-5, 1e-8)
                for pack_name in ("", "initial", "inferred"):
                    prefix = f"preset {pid}.obs[{i}]" + (f".{pack_name}" if pack_name else "")
                    src_a = a if not pack_name else (a.get(pack_name) or {})
                    src_b = b if not pack_name else (b.get(pack_name) or {})
                    for key in ("states", "nodes", "theta"):
                        if key not in src_b:
                            continue
                        if key not in src_a:
                            problems.append(f"{prefix}.{key} missing")
                            continue
                        problems += _close(
                            src_a[key], src_b[key], f"{prefix}.{key}", rtol, atol
                        )
                for key in ("time",):
                    problems += _close(
                        a.get(key, []), b.get(key, []), f"preset {pid}.obs[{i}].{key}",
                        rtol, atol,
                    )
    return problems


def main() -> int:
    check = "--check" in sys.argv[1:]
    existing = None
    if check:
        if not DEST.is_file():
            print(f"Missing generated inverse asset: {DEST.relative_to(WEB)}")
            return 1
        existing = json.loads(DEST.read_text())
        expected = _provenance()
        if existing.get("provenance") != expected:
            print(
                "Stored inverse showcase asset provenance is stale "
                "(simulation/model source changed; run npm run gen:inverse):"
            )
            print(f"  stored:   {existing.get('provenance')}")
            print(f"  expected: {expected}")
            return 1
    started = time.perf_counter()
    payload = build_payload()
    text = json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n"
    if check:
        problems = check_payload(existing, payload)
        if problems:
            print("Stored inverse showcase asset is stale (run npm run gen:inverse):")
            for item in problems:
                print(f"  {item}")
            return 1
        print(
            f"Inverse showcase asset is up to date "
            f"({len(text) / 1024:.0f} KB, {time.perf_counter() - started:.1f}s)."
        )
        return 0
    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_text(text)
    print(
        f"Wrote {DEST.relative_to(WEB)} ({len(text) / 1024:.0f} KB, "
        f"{len(payload['presets'])} presets, {time.perf_counter() - started:.1f}s)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
