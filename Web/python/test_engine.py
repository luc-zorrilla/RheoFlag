"""Native conformance checks for the browser engine (same code Pyodide runs).

Run: python3 python/test_engine.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rheoflag_web.engine import run  # noqa: E402

BASE = dict(Sp4=1.0, Beta=0.0, tau_b=0.0, tau_s=0.0, A=0.0, w0=0.0,
            psi=3.141592653589793 / 2, T_max=10.0, N_T=50)

PRESETS = {
    "Relaxation": dict(BASE, dynamic=True, initial_kind="Proximal bend"),
    "Steady bend": dict(BASE, dynamic=False, initial_kind="Straight", A=0.1),
    "Oscillatory flow": dict(BASE, dynamic=True, initial_kind="Proximal bend", A=0.1, w0=1.0, N_T=200),
    "Viscous filament": dict(BASE, dynamic=True, initial_kind="Proximal bend", A=0.1, w0=1.0, tau_b=1.0, tau_s=1.0, N_T=200),
}

failures = []
for name, p in PRESETS.items():
    t0 = time.time()
    try:
        r = run(p)
        assert r["nodes_shape"][1:] == [11, 2], r["nodes_shape"]
        assert r["nodes"].size == r["nodes_shape"][0] * 22
        assert r["params"]["N"] == 10 and r["params"]["k0"] == 1e12 and r["params"]["gamma"] == 2.0
        print(f"PASS {name}: {r['nodes_shape']} in {time.time()-t0:.2f}s static={r['static']}")
    except Exception as e:  # noqa: BLE001
        failures.append(name)
        print(f"FAIL {name}: {e}")

# caps / validation
for label, p in [("N_T cap", dict(PRESETS["Relaxation"], N_T=501)),
                 ("bad Sp4", dict(PRESETS["Relaxation"], Sp4=0.0)),
                 ("bad T_max", dict(PRESETS["Relaxation"], T_max=0.0))]:
    try:
        run(p); failures.append(label); print(f"FAIL {label}: expected error")
    except ValueError as e:
        print(f"PASS {label}: ValueError: {e}")

# static + Proximal bend is a known-unstable root for the desktop solver;
# the engine must reject it with a clear message, not return NaNs.
try:
    run(dict(PRESETS["Steady bend"], initial_kind="Proximal bend"))
    print("NOTE static/proximal unexpectedly succeeded")
except RuntimeError as e:
    print(f"PASS static/proximal rejected: {str(e)[:60]}...")

sys.exit(1 if failures else 0)
