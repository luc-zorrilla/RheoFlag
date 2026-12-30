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

import hashlib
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

PROVENANCE_FILES = (
    "scripts/generate_showcase.py",
    "python/rheoflag_web/model.py",
    "python/rheoflag_web/physics.py",
    "python/rheoflag_web/models.py",
    "python/rheoflag_web/engine.py",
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

# ---------------------------------------------------------------------------
# Preset catalogue (edit here and regenerate; placeholders until final values)
# ---------------------------------------------------------------------------
PSI = math.pi / 2.0

PRESETS = [
    {
        "id": "pure-bending",
        "name": "Pure bending",
        "summary": "Bending elasticity",
        "description": (
            "Filament with bending elasticity reaches a deflected shape under "
            "a constant vertical flow."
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
        "summary": "Bending+Shear elasticity",
        "description": (
            "Bending and shear elasticity together produce a counterbend: "
            "the tip bends back against the imposed flow direction."
        ),
        "defaultScale": "linear",
        "params": {
            "Sp4": 1.0,
            "Beta": 1.0,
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
        "id": "relaxation",
        "name": "Relaxation",
        "summary": "Bending elasticity",
        "description": (
            "An initially bent filament relaxes with no imposed flow. The tip "
            "deflection decays exponentially."
        ),
        "defaultScale": "log",
        "params": {
            "Sp4": 1.0,
            "Beta": 0.0,
            "tau": 0.0,
            "A": 0.0,
            "w0": 0.0,
            "T_max": 1e4,
            "N_T": 200,
            "dynamic": True,
            "initial_kind": "Bent",
        },
    },
    {
        "id": "oscillatory-tau-0",
        "name": "Harmonic response · τ = 0",
        "summary": "Oscillatory flow without internal dissipation",
        "description": (
            "Filament with no internal dissipation oscillates in response to "
            "flow oscillations. The tip is roughly in phase with the imposed "
            "flow."
        ),
        "defaultScale": "linear",
        "params": {
            "Sp4": 1.0,
            "Beta": 0.0,
            "tau": 0.0,
            "A": 1e-3,
            "w0": 1e-4,
            "T_max": 2e5,
            "N_T": 200,
            "dynamic": True,
            "initial_kind": "Straight",
        },
    },
    {
        "id": "oscillatory-tau",
        "name": "Harmonic response · τ > 0",
        "summary": "Oscillatory flow with internal dissipation",
        "description": (
            "Filament with internal dissipation oscillates in response to "
            "flow oscillations. The response lags and is damped compared with "
            "the τ = 0 case."
        ),
        "defaultScale": "linear",
        "params": {
            "Sp4": 1.0,
            "Beta": 0.0,
            "tau": 5e4,
            "A": 1e-3,
            "w0": 1e-4,
            "T_max": 2e5,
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
        "provenance": _provenance(),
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


def _close_arrays(existing, recomputed, label: str, rtol=1e-5, atol=1e-5) -> list[str]:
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
    if existing.get("provenance") != recomputed["provenance"]:
        problems.append("provenance differs (simulation/model source changed)")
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
            # Adaptive BDF dynamics can vary slightly across NumPy/SciPy builds
            # at the solver's own default tolerances; keep static cases strict.
            if key != "time" and not new_result["static"]:
                rtol, atol = 1e-2, 1e-2
            else:
                rtol, atol = 1e-5, 1e-5
            problems += _close_arrays(
                old_result.get(key, []),
                new_result[key],
                f"preset {pid}.result.{key}",
                rtol=rtol,
                atol=atol,
            )
    return problems


def main() -> int:
    check = "--check" in sys.argv[1:]
    existing = None
    if check:
        if not DEST.is_file():
            print(f"Missing generated showcase asset: {DEST.relative_to(WEB)}")
            return 1
        existing = json.loads(DEST.read_text())
        expected = _provenance()
        if existing.get("provenance") != expected:
            print(
                "Stored forward showcase asset provenance is stale "
                "(simulation/model source changed; run npm run gen:showcase):"
            )
            print(f"  stored:   {existing.get('provenance')}")
            print(f"  expected: {expected}")
            return 1
    payload = build_payload()
    text = json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n"
    if check:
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
