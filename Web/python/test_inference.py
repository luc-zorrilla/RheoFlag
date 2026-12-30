"""Native conformance checks for the browser inference runner.

Run: python3 python/test_inference.py
Set RF_SKIP_DYNAMIC=1 to skip the slower dynamic-recovery checks.
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rheoflag_web.inference_runner import run_inference  # noqa: E402

PI2 = math.pi / 2.0
A_DEFAULT = 1e-3
STATIC_TRUE = {"Sp4": 1.0, "Beta": 0.0, "tau_b": 0.0, "tau_s": 0.0}
VISCOUS_TRUE = {"Sp4": 1.0, "Beta": 0.0, "tau_b": 1.0, "tau_s": 0.0}
SP4_PARAM = {"key": "Sp4", "guess": 0.1, "lower": 1e-6, "upper": 1e6}
TAU_PARAM = {"key": "tau_b", "guess": 0.0, "lower": 0.0, "upper": 1e6}
DEFAULT_OPTIMIZER = {
    "method": "basinhopping",
    "seed": 0,
    "time_budget_s": 600.0,
}


def condition(label: str, w0: float) -> dict:
    return {
        "label": label,
        "A": A_DEFAULT,
        "w0": float(w0),
        "psi": PI2,
        "initial_kind": "Straight",
    }


def make_request(
    conditions: list[dict],
    params: list[dict],
    passes: list[dict],
    *,
    true: dict | None = None,
    optimizer: dict | None = None,
) -> dict:
    truth = dict(VISCOUS_TRUE if true is None else true)
    return {
        "target": {
            "source": "synthetic",
            "base_internal": dict(truth),
            "true_internal": dict(truth),
            "conditions": copy.deepcopy(conditions),
        },
        "params": copy.deepcopy(params),
        "passes": copy.deepcopy(passes),
        "optimizer": copy.deepcopy(DEFAULT_OPTIMIZER if optimizer is None else optimizer),
    }


failures: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"PASS {name}{(': ' + detail) if detail else ''}")
    else:
        failures.append(name)
        print(f"FAIL {name}{(': ' + detail) if detail else ''}")


# ---------------------------------------------------------------------------
# 1. Static elasticity recovery (automatic elastic pass, relative MSE loss)
# ---------------------------------------------------------------------------
static_req = make_request(
    [condition("Steady bend", 0.0)],
    [SP4_PARAM],
    [{"kind": "elastic"}],
    true=STATIC_TRUE,
)
events: list[dict] = []
t0 = time.time()
res = run_inference(static_req, progress=lambda s: events.append(json.loads(s)))
dt = time.time() - t0
row = res["rows"][0]
check(
    "static Sp4 recovery",
    row["converged"] and abs(row["inferred"] - 1.0) < 1e-5,
    f"inferred={row['inferred']:.9f} loss={row['loss']:.2e} "
    f"nfev={row['nfev']} in {dt:.2f}s",
)
check(
    "static relative-MSE loss",
    res["initial_loss"] > 0.1 and res["inferred_loss"] < 1e-12,
    f"{res['initial_loss']:.4g} -> {res['inferred_loss']:.3g}",
)
check(
    "static progress events",
    events[0]["event"] == "pass_start"
    and events[-1]["event"] == "pass_done"
    and any(e["event"] == "iter" for e in events)
    and any(e["event"] == "hessian" for e in events)
    and row["n_iter"] == len(res["loss_history"]),
    f"{len(events)} events, {len(res['loss_history'])} recorded steps",
)
obs = res["observations"][0]
check(
    "static observation payload",
    obs["dynamic"] is False
    and obs["static"] is True
    and obs["initial_kind"] == "Straight"
    and obs["states_shape"] == [12, 1]
    and obs["nodes_shape"] == [1, 11, 2]
    and len(obs["time"]) == 1
    and len(obs["nodes"]) == 22
    and len(obs["initial"]["nodes"]) == 22
    and len(obs["inferred"]["nodes"]) == 22
    and obs["inferred"]["loss"] < 1e-12,
)
elastic_pass = res["passes"][0]
check(
    "elastic pass semantics",
    elastic_pass["kind"] == "elastic"
    and elastic_pass["skipped"] is False
    and elastic_pass["fixed"]["tau_b"] == 0.0
    and elastic_pass["fixed"]["tau_s"] == 0.0
    and elastic_pass["result"]["converged"] is True,
)
hd = elastic_pass["result"]
check(
    "Hessian always computed",
    res["optimizer_method"] == "basinhopping"
    and hd["hessian"] is not None
    and hd["covariance"] is not None
    and hd["std_errors"] is not None
    and math.isfinite(hd["std_errors"][0])
    and row["std_error"] is not None,
    f"std={hd['std_errors']}",
)

# ---------------------------------------------------------------------------
# 2. Captured/loaded observations path reproduces the same recovery
# ---------------------------------------------------------------------------
obs_states = [float(v) for v in obs["states"]]
req_obs = {
    "target": {
        "source": "observations",
        "base_internal": dict(STATIC_TRUE),
        "true_internal": dict(STATIC_TRUE),
        "observations": [
            {
                **condition("Captured steady bend", 0.0),
                "states": obs_states,
            }
        ],
    },
    "params": [copy.deepcopy(SP4_PARAM)],
    "passes": [{"kind": "elastic"}],
    "optimizer": copy.deepcopy(DEFAULT_OPTIMIZER),
}
res_obs = run_inference(req_obs)
check(
    "captured observation recovery",
    abs(res_obs["rows"][0]["inferred"] - row["inferred"]) < 1e-7
    and res_obs["observations"][0]["label"] == "Captured steady bend",
    f"inferred={res_obs['rows'][0]['inferred']:.9f}",
)

# ---------------------------------------------------------------------------
# 3. Viscous-only recovery with derived period-window dynamic grid
# ---------------------------------------------------------------------------
if os.environ.get("RF_SKIP_DYNAMIC") != "1":
    viscous_req = make_request(
        [condition("Dynamic oscillation", 1.0)],
        [TAU_PARAM],
        [{"kind": "viscous"}],
        true=VISCOUS_TRUE,
    )
    t0 = time.time()
    res_v = run_inference(viscous_req)
    row_v = res_v["rows"][0]
    obs_v = res_v["observations"][0]
    v_pass = res_v["passes"][0]
    check(
        "viscous tau recovery",
        row_v["converged"] and abs(row_v["inferred"] - 1.0) < 1e-4,
        f"inferred={row_v['inferred']:.9f} loss={row_v['loss']:.2e} "
        f"in {time.time() - t0:.2f}s",
    )
    check(
        "viscous fixes Sp4 to ground truth on first pass",
        v_pass["fixed"]["Sp4"] == 1.0 and v_pass["fixed"]["tau_s"] == 0.0,
    )
    check(
        "viscous period-window dynamic grid",
        obs_v["dynamic"] is True
        and obs_v["static"] is False
        and math.isclose(obs_v["T_min"], 20.0 * math.pi, rel_tol=0, abs_tol=1e-9)
        and math.isclose(obs_v["T_max"], 40.0 * math.pi, rel_tol=0, abs_tol=1e-9)
        and obs_v["N_T"] == 501
        and obs_v["nodes_shape"] == [501, 11, 2]
        and len(obs_v["time"]) == 501
        and math.isclose(obs_v["time"][0], 20.0 * math.pi, rel_tol=0, abs_tol=1e-9)
        and math.isclose(obs_v["time"][-1], 40.0 * math.pi, rel_tol=0, abs_tol=1e-9)
        and math.isclose(
            obs_v["time"][1] - obs_v["time"][0],
            math.pi / 25.0,
            rel_tol=0,
            abs_tol=1e-9,
        ),
        f"grid=[{obs_v['time'][0]}, {obs_v['time'][-1]}], dT={obs_v['time'][1] - obs_v['time'][0]:.4g}",
    )
    check(
        "viscous Hessian computed",
        v_pass["result"]["hessian"] is not None
        and v_pass["result"]["std_errors"] is not None
        and math.isfinite(v_pass["result"]["std_errors"][0]),
    )

    # -----------------------------------------------------------------------
    # 4. Two-pass recovery: elastic then viscous, carrying Sp4 forward
    # -----------------------------------------------------------------------
    two_pass_req = make_request(
        [condition("Static bend", 0.0), condition("Dynamic oscillation", 1.0)],
        [SP4_PARAM, TAU_PARAM],
        [{"kind": "elastic"}, {"kind": "viscous"}],
        true=VISCOUS_TRUE,
    )
    t0 = time.time()
    res_2 = run_inference(two_pass_req)
    rows_2 = {r["param"]: r for r in res_2["rows"]}
    p1, p2 = res_2["passes"]
    check(
        "two-pass recovery",
        set(rows_2) == {"Sp4", "tau_b"}
        and abs(rows_2["Sp4"]["inferred"] - 1.0) < 1e-4
        and abs(rows_2["tau_b"]["inferred"] - 1.0) < 1e-4
        and res_2["inferred_loss"] < 1e-12,
        f"Sp4={rows_2['Sp4']['inferred']:.9f} tau={rows_2['tau_b']['inferred']:.9f} "
        f"in {time.time() - t0:.2f}s",
    )
    check(
        "two-pass carries inferred Sp4 into viscous pass",
        p1["name"] == "Elastic"
        and p2["name"] == "Viscous"
        and p1["fixed"]["tau_b"] == 0.0
        and p2["fixed"]["Sp4"] == res_2["merged"]["Sp4"]
        and p2["fixed"]["tau_s"] == 0.0,
    )

    # -----------------------------------------------------------------------
    # 5. Joint recovery of Sp4 and tau in one pass
    # -----------------------------------------------------------------------
    joint_req = make_request(
        [condition("Static bend", 0.0), condition("Dynamic oscillation", 1.0)],
        [SP4_PARAM, TAU_PARAM],
        [{"kind": "joint"}],
        true=VISCOUS_TRUE,
    )
    t0 = time.time()
    res_j = run_inference(joint_req)
    rows_j = {r["param"]: r for r in res_j["rows"]}
    check(
        "joint recovery",
        res_j["passes"][0]["kind"] == "joint"
        and set(rows_j) == {"Sp4", "tau_b"}
        and abs(rows_j["Sp4"]["inferred"] - 1.0) < 1e-4
        and abs(rows_j["tau_b"]["inferred"] - 1.0) < 1e-4
        and res_j["inferred_loss"] < 1e-12,
        f"Sp4={rows_j['Sp4']['inferred']:.9f} tau={rows_j['tau_b']['inferred']:.9f} "
        f"in {time.time() - t0:.2f}s",
    )

# ---------------------------------------------------------------------------
# 6. Pass filtering: a static-only dataset skips the viscous pass
# ---------------------------------------------------------------------------
skip_req = make_request(
    [condition("Static bend", 0.0)],
    [SP4_PARAM, TAU_PARAM],
    [{"kind": "elastic"}, {"kind": "viscous"}],
    true=STATIC_TRUE,
)
res_skip = run_inference(skip_req)
check(
    "pass skip semantics",
    len(res_skip["passes"]) == 2
    and res_skip["passes"][0]["skipped"] is False
    and res_skip["passes"][1]["skipped"] is True
    and any("skipped" in m for m in res_skip["messages"])
    and [r["param"] for r in res_skip["rows"]] == ["Sp4"],
)

# ---------------------------------------------------------------------------
# 7. Missing/non-finite Hessian degrades gracefully
# ---------------------------------------------------------------------------
unidentifiable_req = make_request(
    [condition("Static bend", 0.0)],
    [SP4_PARAM, {**TAU_PARAM, "guess": 0.5}],
    [{"kind": "joint"}],
    true=STATIC_TRUE,
    optimizer={**DEFAULT_OPTIMIZER, "niter": 1},
)
res_u = run_inference(unidentifiable_req)
u_pass = res_u["passes"][0]["result"]
hessian_ok = (
    u_pass["hessian"] is None
    or all(math.isfinite(float(v)) for row_h in u_pass["hessian"] for v in row_h)
)
check(
    "singular Hessian handled gracefully",
    hessian_ok
    and u_pass["std_errors"] is None
    and u_pass["covariance"] is None
    and all(r["std_error"] is None for r in res_u["rows"]),
    f"hessian={'present' if u_pass['hessian'] is not None else 'None'} "
    f"std={u_pass['std_errors']}",
)

# ---------------------------------------------------------------------------
# 8. Validation failures
# ---------------------------------------------------------------------------
validation_cases = [
    ("bad bounds", lambda r: r["params"][0].update(lower=2.0, upper=1.0)),
    ("Sp4 nonpositive lower", lambda r: r["params"][0].update(lower=0.0)),
    ("guess outside bounds", lambda r: r["params"][0].update(guess=20.0, upper=10.0)),
    ("unknown param", lambda r: r["params"][0].update(key="gamma")),
    ("no observations", lambda r: r["target"].update(conditions=[])),
    ("no passes", lambda r: r.update(passes=[])),
    ("unknown pass kind", lambda r: r["passes"][0].update(kind="nope")),
    ("pass missing parameter", lambda r: r.update(
        params=[copy.deepcopy(SP4_PARAM)],
        passes=[{"kind": "viscous"}],
    )),
    ("unknown optimizer", lambda r: r["optimizer"].update(method="nope")),
    ("tau=0 forbids dynamic observations", lambda r: r["target"].update(
        conditions=[condition("Dynamic", 1.0)]
    )),
    ("dynamic requires positive w0", lambda r: r["target"].update(
        conditions=[{**condition("Dynamic", 0.0), "dynamic": True}]
    )),
    ("static requires w0=0", lambda r: r["target"].update(
        conditions=[{**condition("Static", 1.0), "dynamic": False}]
    )),
]
for label, mutate in validation_cases:
    req = make_request(
        [condition("Steady bend", 0.0)],
        [SP4_PARAM],
        [{"kind": "elastic"}],
        true=STATIC_TRUE,
    )
    mutate(req)
    try:
        run_inference(req)
        check(f"validation: {label}", False, "expected ValueError")
    except ValueError as exc:
        check(f"validation: {label}", True, str(exc)[:80])

# ---------------------------------------------------------------------------
# 9. Time budget is enforced
# ---------------------------------------------------------------------------
budget_req = make_request(
    [condition("Steady bend", 0.0)],
    [SP4_PARAM],
    [{"kind": "elastic"}],
    true=STATIC_TRUE,
    optimizer={**DEFAULT_OPTIMIZER, "time_budget_s": 1e-9},
)
try:
    run_inference(budget_req)
    check("time budget", False, "expected budget error")
except RuntimeError as exc:
    check("time budget", "time budget" in str(exc).lower(), str(exc)[:80])

print()
if failures:
    print(f"{len(failures)} failure(s): {', '.join(failures)}")
    sys.exit(1)
print("All inference conformance checks passed.")
