"""Native conformance checks for the browser inference runner.

Run: python3 python/test_inference.py
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rheoflag_web.inference_runner import run_inference, run_landscape  # noqa: E402

PI2 = math.pi / 2
STATIC_SIM = {"dynamic": False, "initial_kind": "Straight", "T_max": 10.0, "N_T": 50}
DYNAMIC_SIM = {"dynamic": True, "initial_kind": "Proximal bend", "T_max": 5.0, "N_T": 25}
TRUE = {"Sp4": 1.0, "Beta": 0.0, "tau_b": 0.0, "tau_s": 0.0}


def static_request(**overrides):
    req = {
        "target": {
            "source": "synthetic",
            "sim": dict(STATIC_SIM),
            "base_internal": dict(TRUE),
            "true_internal": dict(TRUE),
            "conditions": [{"label": "Steady bend", "A": 0.1, "w0": 0.0, "psi": PI2}],
        },
        "params": [{"key": "Sp4", "guess": 0.25, "lower": 0.01, "upper": 10.0}],
        "passes": [{"name": "Single", "params": ["Sp4"], "filter": "all", "fixed": {}}],
        "optimizer": {"method": "lbfgsb", "max_iter": 200, "max_evals": 1000,
                      "time_budget_s": 90},
        "compute_hessian": True,
    }
    req.update(overrides)
    return req


failures = []


def check(name, cond, detail=""):
    if cond:
        print(f"PASS {name}{(': ' + detail) if detail else ''}")
    else:
        failures.append(name)
        print(f"FAIL {name}{(': ' + detail) if detail else ''}")


# 1. Static single-parameter recovery (the walkthrough figure case).
t0 = time.time()
events = []
res = run_inference(static_request(), progress=lambda s: events.append(json.loads(s)))
dt = time.time() - t0
row = res["rows"][0]
check("static Sp4 recovery", row["converged"] and abs(row["inferred"] - 1.0) < 1e-3,
      f"inferred={row['inferred']:.8f} loss={row['loss']:.2e} iters={row['n_iter']} "
      f"nfev={row['nfev']} in {dt:.2f}s")
check("static Sp4 walkthrough value", abs(row["inferred"] - 0.9998468) < 2e-4,
      f"inferred={row['inferred']:.7f}")
check("static initial/inferred loss", res["initial_loss"] > 1e-3 and res["inferred_loss"] < 1e-8,
      f"{res['initial_loss']:.3g} -> {res['inferred_loss']:.3g}")
check("static progress events", len(events) >= 3 and res["rows"][0]["n_iter"] == len(res["loss_history"]),
      f"{len(events)} events, {len(res['loss_history'])} steps")
obs = res["observations"][0]
check("static geometry shapes",
      obs["states_shape"] == [12, 1] and obs["nodes_shape"] == [1, 11, 2]
      and len(obs["observed"] if "observed" in obs else obs["nodes"]) == 22
      and len(obs["initial"]["nodes"]) == 22 and len(obs["inferred"]["nodes"]) == 22
      and obs["inferred"]["loss"] < 1e-8)
hs = res["passes"][0]["result"]
check("static Hessian/std error", hs["hessian"] is not None and hs["std_errors"] is not None
      and math.isfinite(hs["std_errors"][0]), f"std={hs['std_errors']}")

# 2. Captured/loaded observations path reproduces the same recovery.
req_obs = static_request()
obs_states = [float(v) for v in obs["states"]]
req_obs["target"] = {
    "source": "observations",
    "sim": dict(STATIC_SIM),
    "base_internal": dict(TRUE),
    "true_internal": dict(TRUE),
    "observations": [{"label": "Captured steady bend", "A": 0.1, "w0": 0.0,
                      "psi": PI2, "states": obs_states}],
}
res_obs = run_inference(req_obs)
check("captured observation recovery",
      abs(res_obs["rows"][0]["inferred"] - row["inferred"]) < 1e-6,
      f"inferred={res_obs['rows'][0]['inferred']:.8f}")

# 3. Pass filtering: a static-only dataset skips the w0 != 0 pass.
req_pass = static_request()
req_pass["passes"] = [
    {"name": "Elastic", "params": ["Sp4"], "filter": "w0_eq_0", "fixed": {}},
    {"name": "Viscous", "params": ["Sp4"], "filter": "w0_gt_0", "fixed": {}},
]
res_pass = run_inference(req_pass)
check("pass filter skip",
      len(res_pass["passes"]) == 2 and not res_pass["passes"][0]["skipped"]
      and res_pass["passes"][1]["skipped"]
      and any("skipped" in m for m in res_pass["messages"]))

# 4. 1D cost landscape.
land = run_landscape(static_request(), "Sp4", 11, reference_internal=res["merged"])
check("landscape sweep", len(land["values"]) == 11 and len(land["losses"]) == 11
      and all(v is not None for v in land["losses"])
      and land["values"][0] < land["values"][-1])

# 5. Validation failures.
for label, mutate in [
    ("bad bounds", lambda r: r["params"][0].update(lower=2.0, upper=1.0)),
    ("guess outside bounds", lambda r: r["params"][0].update(guess=20.0)),
    ("unknown param", lambda r: r["params"].__setitem__(0, {**r["params"][0], "key": "gamma"})),
    ("no observations", lambda r: r["target"].update(conditions=[])),
    ("bad filter", lambda r: r["passes"][0].update(filter="nope")),
]:
    r = static_request()
    mutate(r)
    try:
        run_inference(r)
        check(label, False, "expected ValueError")
    except ValueError as exc:
        check(label, True, str(exc)[:70])

# 6. Time budget is enforced.
r = static_request()
r["optimizer"]["time_budget_s"] = 1e-6
try:
    run_inference(r)
    check("time budget", False, "expected budget error")
except RuntimeError as exc:
    check("time budget", "time budget" in str(exc), str(exc)[:70])

# 7. Dynamic recovery (slow; opt out with RF_SKIP_DYNAMIC=1).
if os.environ.get("RF_SKIP_DYNAMIC") != "1":
    req_dyn = {
        "target": {
            "source": "synthetic",
            "sim": dict(DYNAMIC_SIM),
            "base_internal": dict(TRUE),
            "true_internal": dict(TRUE),
            "conditions": [{"label": "Relaxation", "A": 0.0, "w0": 0.0, "psi": PI2}],
        },
        "params": [{"key": "Sp4", "guess": 0.5, "lower": 0.05, "upper": 5.0}],
        "passes": [{"name": "Single", "params": ["Sp4"], "filter": "all", "fixed": {}}],
        "optimizer": {"method": "lbfgsb", "max_iter": 30, "max_evals": 40,
                      "time_budget_s": 60},
        "compute_hessian": False,
    }
    t0 = time.time()
    rd = run_inference(req_dyn)
    drow = rd["rows"][0]
    check("dynamic Sp4 recovery", drow["converged"] and abs(drow["inferred"] - 1.0) < 5e-3,
          f"inferred={drow['inferred']:.6f} loss={drow['loss']:.2e} nfev={drow['nfev']} "
          f"in {time.time() - t0:.1f}s")
    check("dynamic geometry", rd["observations"][0]["nodes_shape"] == [25, 11, 2])

print()
if failures:
    print(f"{len(failures)} failure(s): {', '.join(failures)}")
    sys.exit(1)
print("All inference conformance checks passed.")
