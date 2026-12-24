"""Export the website parameter schema from the desktop PARAM_SPECS snapshot.

Run: python3 python/export_schema.py

If the parent project's Python/live_gui/schema.py is present (local dev), the
snapshot python/desktop_param_specs.json is refreshed from it first. In a
standalone Web/ checkout (GitHub Actions or a separate clone), only the
committed snapshot is used so the export is deterministic.

Fixed website parameters (N, k0, gamma, T_min, T_sim_max, dT) are dropped
from the tunable list and recorded under "fixed". N_T is capped at 500.
"""
import json
import sys
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE / "desktop_param_specs.json"
DEST = HERE.parent / "src" / "paramSpec.generated.json"

desktop_schema = HERE.parent.parent / "Python" / "live_gui" / "schema.py"
if desktop_schema.is_file():
    sys.path.insert(0, str(desktop_schema.parent))
    from schema import PARAM_SPECS  # noqa: E402

    specs = [asdict(s) for s in PARAM_SPECS]
    SNAPSHOT.write_text(json.dumps(specs, indent=2) + "\n")
else:
    specs = json.loads(SNAPSHOT.read_text())

DROP = {"N", "k0", "gamma", "T_sim_max", "dT", "T_min"}
FIXED = {"N": 10, "k0": 1e12, "gamma": 2.0, "T_min": 0.0, "T_sim_max": 60.0}

out = {"fixed": FIXED, "maxN_T": 500, "params": []}
for d in specs:
    if d["key"] in DROP:
        continue
    if d["key"] == "N_T":
        d["hi"] = 500
    out["params"].append(d)

DEST.write_text(json.dumps(out, indent=2) + "\n")
print(f"wrote {DEST} ({len(out['params'])} tunable params)")
