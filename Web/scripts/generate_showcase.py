#!/usr/bin/env python3
"""Generate the precomputed forward-showcase assets.

The forward web GUI is preset-first: every preset trace is precomputed here
and bundled as a static asset, together with the versioned ``Bent`` initial
state vector derived from the first preset's static solution. The browser
never recomputes preset traces; custom runs use the same Python engine contract
and the stored ``Bent`` state.

Usage:
    python3 scripts/generate_showcase.py          # write generated asset
    python3 scripts/generate_showcase.py --check  # verify committed asset
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WEB = HERE.parent
sys.path.insert(0, str(WEB / "python"))

from rheoflag_web.engine import run  # noqa: E402
from rheoflag_web.model import FIXED  # noqa: E402

DEST = WEB / "src" / "showcase" / "forwardShowcase.generated.json"

# ---------------------------------------------------------------------------
# Preset catalogue (edit here and regenerate; placeholders until final values)
# ---------------------------------------------------------------------------
PSI = math.pi / 2.0

PRESETS = [
    {
        "id": "pure-bending",
        "name": "Pure bending",
        "summary": "Small constant flow vs. analytical solution",
        "description": (
            "Pure bending elasticity under a small, steady vertical flow. "
            "The equilibrium is the small-deflection benchmark used to build "
            "the stored Bent initial shape."
        ),
        "defaultScale": "linear",
        "params": {
            "Sp4": 1.0,
            "Beta": 0.0,
            "tau": 0.0,
            "A": 1e-3,
            "w0": 0.0,
            "T_max": 10.0,
            "N_T": 200,
            "dynamic": False,
            "initial_kind": "Straight",
        },
    },
    {
        "id": "counterbend",
        "name": "Counterbend",
        "summary": "Bending + shear elasticity",
        "description": (
            "Bending and shear elasticity together produce a counterbend: "
            "the tip bends back against the imposed flow direction."
        ),
        "defaultScale": "linear",
        "params": {
            "Sp4": 1.0,
            "Beta": 1.0,
            "tau": 0.0,
            "A": 0.01,
            "w0": 0.0,
            "T_max": 10.0,
            "N_T": 200,
            "dynamic": False,
            "initial_kind": "Straight",
        },
    },
    {
        "id": "relaxation",
        "name": "Relaxation",
        "summary": "Bent filament · exponential decay",
        "description": (
            "A filament initialized from the stored Bent shape relaxes with no "
            "imposed flow. The tip height decays exponentially and stays "
            "positive, so the chart defaults to logarithmic scale."
        ),
        "defaultScale": "log",
        "params": {
            "Sp4": 0.1,
            "Beta": 0.0,
            "tau": 0.0,
            "A": 0.0,
            "w0": 0.0,
            "T_max": 1000.0,
            "N_T": 200,
            "dynamic": True,
            "initial_kind": "Bent",
        },
    },
    {
        "id": "oscillatory-tau-0",
        "name": "Oscillatory flow · τ = 0",
        "summary": "Instantaneous viscous response",
        "description": (
            "Reversing oscillatory flow with no internal viscoelastic "
            "timescale (τ = 0). The tip oscillates roughly in phase with the "
            "imposed flow."
        ),
        "defaultScale": "linear",
        "params": {
            "Sp4": 1.0,
            "Beta": 0.0,
            "tau": 0.0,
            "A": 0.2,
            "w0": 1.0,
            "T_max": 20.0,
            "N_T": 200,
            "dynamic": True,
            "initial_kind": "Straight",
        },
    },
    {
        "id": "oscillatory-tau",
        "name": "Oscillatory flow · τ > 0",
        "summary": "Viscoelastic lag and damping",
        "description": (
            "The same oscillatory flow with a finite viscoelastic timescale "
            "(τ = 10, split as τ_b = τ_s = τ / 2). The response lags and is "
            "damped compared with the τ = 0 case."
        ),
        "defaultScale": "linear",
        "params": {
            "Sp4": 1.0,
            "Beta": 0.0,
            "tau": 10.0,
            "A": 0.2,
            "w0": 1.0,
            "T_max": 20.0,
            "N_T": 200,
            "dynamic": True,
            "initial_kind": "Straight",
        },
    },
]

SCHEMA_VERSION = 1
BENT_VERSION = 1


def _round_sig(value: float, digits: int = 9) -> float:
    v = float(value)
    if v == 0.0:
        return 0.0
    return float(f"{v:.{digits}g}")


def _round_array(values, digits: int = 9) -> list[float]:
    return [_round_sig(v, digits) for v in np.asarray(values, dtype=float).ravel()]


def _run_preset(params: dict, initial_state=None) -> dict:
    request = {
        **params,
        "psi": PSI,
    }
    if initial_state is not None and params.get("initial_kind") == "Bent":
        request["initial_state"] = list(initial_state)
    return run(request)


def build_payload() -> dict:
    # The first preset is static and Straight, so its state vector supplies the
    # stored Bent shape used by relaxation presets and custom Bent runs.
    first_preset = PRESETS[0]
    first_result = _run_preset(first_preset["params"])
    first_states = np.asarray(first_result["states"], dtype=float).reshape(
        first_result["states_shape"]
    )
    if first_states.shape[1] != 1:
        raise RuntimeError("First preset must produce a single static state.")
    bent_state = [float(v) for v in first_states[:, 0]]

    presets_out = []
    for preset in PRESETS:
        result = _run_preset(preset["params"], initial_state=bent_state)
        n_t = int(result["time"].size)
        n_nodes = int(result["nodes_shape"][1])
        nodes = np.asarray(result["nodes"], dtype=float).reshape(n_t, n_nodes * 2)
        tip = np.asarray(result["tip"], dtype=float).reshape(n_t, 2)
        time_values = np.asarray(result["time"], dtype=float)
        presets_out.append({
            "id": preset["id"],
            "name": preset["name"],
            "summary": preset["summary"],
            "description": preset["description"],
            "defaultScale": preset["defaultScale"],
            "params": dict(preset["params"]),
            "result": {
                "time": _round_array(time_values),
                "nodes": _round_array(nodes),
                "nodesShape": [n_t, n_nodes, 2],
                "tipY": _round_array(tip[:, 1]),
                "static": bool(result["static"]),
            },
        })

    return {
        "schemaVersion": SCHEMA_VERSION,
        "generatedBy": "Web/scripts/generate_showcase.py",
        "fixed": {
            "N": int(FIXED["N"]),
            "k0": float(FIXED["k0"]),
            "gamma": float(FIXED["gamma"]),
            "psi": float(PSI),
            "T_min": float(FIXED["T_min"]),
            "T_sim_max": float(FIXED["T_sim_max"]),
            "tau_b_ratio": 0.5,
            "tau_s_ratio": 0.5,
        },
        "bent": {
            "version": BENT_VERSION,
            "sourcePreset": first_preset["id"],
            "N": int(FIXED["N"]),
            "state": bent_state,
        },
        "presets": presets_out,
    }


def _close_arrays(existing, recomputed, label: str, rtol=1e-5, atol=1e-8) -> list[str]:
    a = np.asarray(existing, dtype=float)
    b = np.asarray(recomputed, dtype=float)
    if a.shape != b.shape:
        return [f"{label}: shape {a.shape} != {b.shape}"]
    if not np.allclose(a, b, rtol=rtol, atol=atol):
        return [f"{label}: numerical values differ"]
    return []


def check_payload(existing: dict, recomputed: dict) -> list[str]:
    problems: list[str] = []
    if existing.get("schemaVersion") != recomputed["schemaVersion"]:
        problems.append("schemaVersion differs")
    if existing.get("fixed") != recomputed["fixed"]:
        problems.append("fixed parameters differ")
    old_bent = existing.get("bent") or {}
    new_bent = recomputed["bent"]
    for key in ("version", "sourcePreset", "N"):
        if old_bent.get(key) != new_bent[key]:
            problems.append(f"bent.{key} differs")
    problems += _close_arrays(
        old_bent.get("state", []), new_bent["state"], "bent.state", rtol=1e-6, atol=1e-9
    )
    old_presets = existing.get("presets") or []
    if len(old_presets) != len(recomputed["presets"]):
        problems.append("preset count differs")
        return problems
    for old, new in zip(old_presets, recomputed["presets"]):
        pid = new["id"]
        for key in ("id", "name", "summary", "description", "defaultScale", "params"):
            if old.get(key) != new[key]:
                problems.append(f"preset {pid}.{key} differs")
        old_result = old.get("result") or {}
        new_result = new["result"]
        if old_result.get("static") != new_result["static"]:
            problems.append(f"preset {pid}.result.static differs")
        if old_result.get("nodesShape") != new_result["nodesShape"]:
            problems.append(f"preset {pid}.result.nodesShape differs")
        for key in ("time", "nodes", "tipY"):
            problems += _close_arrays(
                old_result.get(key, []), new_result[key], f"preset {pid}.result.{key}"
            )
    return problems


def main() -> int:
    payload = build_payload()
    text = json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n"
    check = "--check" in sys.argv[1:]
    if check:
        if not DEST.is_file():
            print(f"Missing generated showcase asset: {DEST.relative_to(WEB)}")
            return 1
        existing = json.loads(DEST.read_text())
        problems = check_payload(existing, payload)
        if problems:
            print("Stored forward showcase asset is stale (run npm run gen:showcase):")
            for item in problems:
                print(f"  {item}")
            return 1
        print(f"Forward showcase asset is up to date ({len(text) / 1024:.0f} KB).")
        return 0
    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_text(text)
    print(f"Wrote {DEST.relative_to(WEB)} ({len(text) / 1024:.0f} KB, "
          f"{len(payload['presets'])} presets, Bent state from "
          f"{payload['bent']['sourcePreset']}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
