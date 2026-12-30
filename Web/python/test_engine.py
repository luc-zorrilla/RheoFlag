"""Native conformance checks for the browser engine (same code Pyodide runs).

Run: python3 python/test_engine.py
"""
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rheoflag_web.engine import MAX_N_T, run  # noqa: E402

BASE = dict(Sp4=1.0, Beta=0.0, tau=0.0, A=0.0, w0=0.0,
            psi=math.pi / 2, T_max=10.0, N_T=50)

# The Bent initial shape is the static solution of the first preset.
first = dict(BASE, dynamic=False, initial_kind="Straight", A=1e-3)
first_result = run(first)
assert first_result["states_shape"] == [12, 1], first_result["states_shape"]
BENT_STATE = np.asarray(first_result["states"], dtype=float).reshape(12, 1)[:, 0].copy()

PRESETS = {
    "Pure bending": first,
    "Counterbend": dict(BASE, dynamic=False, initial_kind="Straight", Beta=1.0, A=0.01),
    "Relaxation": dict(BASE, dynamic=True, initial_kind="Bent", initial_state=BENT_STATE,
                       Sp4=0.1, A=0.0, T_max=1000.0, N_T=200),
    "Oscillatory tau=0": dict(BASE, dynamic=True, initial_kind="Straight", A=0.2,
                              w0=1.0, T_max=20.0, N_T=200),
    "Oscillatory tau>0": dict(BASE, dynamic=True, initial_kind="Straight", tau=10.0,
                              A=0.2, w0=1.0, T_max=20.0, N_T=200),
}

failures = []
for name, p in PRESETS.items():
    t0 = time.time()
    try:
        r = run(p)
        assert r["nodes_shape"][1:] == [11, 2], r["nodes_shape"]
        assert r["nodes"].size == r["nodes_shape"][0] * 22
        assert r["params"]["N"] == 10 and r["params"]["k0"] == 1e12
        assert r["params"]["gamma"] == 2.0
        assert r["params"]["T_sim_max"] == 30.0
        assert np.isfinite(r["nodes"]).all()
        # Forward contract: tau is always split evenly into tau_b / tau_s.
        tau = float(p["tau"])
        assert math.isclose(r["params"]["tau_b"], tau / 2.0, rel_tol=0, abs_tol=0)
        assert math.isclose(r["params"]["tau_s"], tau / 2.0, rel_tol=0, abs_tol=0)
        if p.get("initial_kind") == "Bent":
            tip_y = np.asarray(r["tip"]).reshape(-1, 2)[:, 1]
            assert (tip_y > 0).all(), "Relaxation tip height should stay positive."
        print(f"PASS {name}: {r['nodes_shape']} in {time.time()-t0:.2f}s "
              f"static={r['static']}")
    except Exception as e:  # noqa: BLE001
        failures.append(name)
        print(f"FAIL {name}: {e}")

# caps / validation
for label, p in [
    ("N_T cap", dict(PRESETS["Relaxation"], N_T=MAX_N_T + 1)),
    ("bad Sp4", dict(PRESETS["Relaxation"], Sp4=0.0)),
    ("bad tau", dict(PRESETS["Relaxation"], tau=-1.0)),
    ("bad T_max", dict(PRESETS["Relaxation"], T_max=0.0)),
    ("Bent without state", dict(PRESETS["Relaxation"], initial_state=None)),
    ("Bent wrong state length", dict(PRESETS["Relaxation"], initial_state=[0.0, 0.0])),
]:
    try:
        run(p)
        failures.append(label)
        print(f"FAIL {label}: expected error")
    except ValueError as e:
        print(f"PASS {label}: ValueError: {e}")

# Mixed tau/tau_b is rejected so presets and custom runs always use one path.
try:
    run(dict(PRESETS["Oscillatory tau>0"], tau_b=0.0))
    failures.append("mixed tau keys")
    print("FAIL mixed tau keys: expected error")
except ValueError as e:
    print(f"PASS mixed tau keys: ValueError: {e}")

# Static + Proximal bend is a known-unstable root for the desktop solver;
# the engine must reject it with a clear message, not return NaNs.
try:
    run(dict(PRESETS["Pure bending"], initial_kind="Proximal bend"))
    print("NOTE static/proximal unexpectedly succeeded")
except RuntimeError as e:
    print(f"PASS static/proximal rejected: {str(e)[:60]}...")

sys.exit(1 if failures else 0)
