"""Qt-free architecture contract checks for the generic plugin layers."""

import base64
import json
import math
import os
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

from model_api import (
    ChoiceParamSpec,
    ModelAdapter,
    ParamSpec,
    ParameterSchema,
    SimulationRequest,
    TraceFrame,
)
from model_plugins import get_model_adapter
from model_plugins.filament.adapter import default_adapter

PYTHON_DIR = Path(__file__).resolve().parents[1]


def _run_qt_free(code: str) -> str:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PYTHON_DIR)
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(PYTHON_DIR),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def _run_worker_without_pythonpath(entry: str, payload: dict):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    worker = PYTHON_DIR / "gui_common" / "remote_worker.py"
    return subprocess.run(
        [sys.executable, "-u", str(worker), entry],
        cwd=str(PYTHON_DIR),
        env=env,
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_remote_worker_runs_forward_backend_without_pythonpath():
    payload = {
        "params": {
            "N": 10,
            "Sp4": 1.0,
            "k0": 1e12,
            "Beta": 0.0,
            "tau_b": 0.0,
            "tau_s": 0.0,
            "gamma": 2.0,
            "A": 1e-3,
            "w0": 0.0,
            "psi": math.pi / 2.0,
            "T_min": 0.0,
            "T_max": 10.0,
            "N_T": 200,
            "dT": 10.0 / 199.0,
            "T_sim_max": 20.0,
            "solver_method": "hybr",
            "solver_tol": 1e-8,
            "solver_work_limit": 0,
            "solver_rtol": 1e-3,
            "solver_atol": 1e-6,
            "solver_max_step": 0.0,
            "solver_first_step": 0.0,
            "dynamic": False,
        },
        "initial_kind": "Straight",
        "initial_position": None,
        "metadata": {},
    }
    result = _run_worker_without_pythonpath(
        "model_plugins.filament.backend:run_forward", payload
    )

    assert result.returncode == 0, result.stderr
    result_line = next(
        line
        for line in result.stdout.splitlines()
        if line.startswith("__RESULT__")
    )
    trace = pickle.loads(
        base64.b64decode(result_line[len("__RESULT__"):])
    )
    assert trace.frame_count() == 1
    assert trace.static is True


def test_remote_worker_runs_snapshot_backend_without_pythonpath():
    payload = {
        "int_params": {
            "N": 10,
            "Sp4": 1.0,
            "k0": 1e12,
            "Beta": 0.0,
            "tau_b": 0.0,
            "tau_s": 0.0,
            "gamma": 2.0,
        },
        "ext_params": {
            "A": 1e-3,
            "w0": 0.0,
            "psi": math.pi / 2.0,
        },
        "sim_params": {
            "T_span": (0.0, 0.0),
            "T_eval": [0.0],
            "method": "hybr",
            "T_sim_max": 20.0,
        },
        "initial_kind": "Straight",
    }
    result = _run_worker_without_pythonpath(
        "model_plugins.filament.backend:run_snapshot", payload
    )

    assert result.returncode == 0, result.stderr
    result_line = next(
        line
        for line in result.stdout.splitlines()
        if line.startswith("__RESULT__")
    )
    trace = pickle.loads(
        base64.b64decode(result_line[len("__RESULT__"):])
    )
    assert trace.frame_count() == 1
    assert trace.static is True


def test_remote_worker_snapshot_errors_return_error_dict():
    result = _run_worker_without_pythonpath(
        "model_plugins.filament.backend:run_snapshot",
        {"int_params": [], "job_id": "bad-job"},
    )

    assert result.returncode == 0, result.stderr
    result_line = next(
        line
        for line in result.stdout.splitlines()
        if line.startswith("__RESULT__")
    )
    out = pickle.loads(
        base64.b64decode(result_line[len("__RESULT__"):])
    )
    assert isinstance(out, dict)
    assert out["job_id"] == "bad-job"
    assert "error" in out and "int_params" in out["error"]


def test_remote_worker_imports_inverse_backend_without_pythonpath():
    result = _run_worker_without_pythonpath(
        "model_plugins.filament.backend:run_inference",
        {"passes": []},
    )

    assert result.returncode == 1
    assert "ModuleNotFoundError" not in result.stderr
    assert "At least one inference pass is required." in result.stderr


def test_inference_config_is_model_independent():
    from inference.inverse_gui.schema import InferenceConfig

    first = InferenceConfig()
    second = InferenceConfig()
    first.true_params["x"] = 1.0
    first.passes.append({"name": "p"})
    first.ext_param_ranges["w"] = [1.0]
    assert second.true_params == {}
    assert second.passes == []
    assert second.ext_param_ranges == {}
    assert first.ext_param_ranges == {"w": [1.0]}

    payload = first.to_dict()
    payload["unknown_legacy_key"] = 123
    restored = InferenceConfig.from_dict(payload)
    assert restored.to_dict() == first.to_dict()

    # Importing the generic config schema must not pull in filament GUI
    # parameter definitions/defaults.
    out = _run_qt_free(
        "import sys; import inference.inverse_gui.schema; "
        "assert not any(m.startswith('forward.forward_gui') for m in sys.modules); "
        "assert not any(m.startswith('PySide6') for m in sys.modules); "
        "print('ok')"
    )
    assert out == "ok"


def test_inference_config_save_load_roundtrip(tmp_path):
    from inference.inverse_gui.schema import InferenceConfig

    config = InferenceConfig(
        true_params={"x": 2.5},
        passes=[{"name": "P", "params": ["x"], "data_filter": "all",
                 "fixed_params": {}}],
        ext_batch_mode="rows",
        ext_param_rows=[{
            "A": 1e-3, "w0": 0.0, "psi": math.pi / 2.0,
        }],
        sim_batch_mode="rows",
        sim_param_rows=[{
            "T_min": 0.0, "T_max": 10.0, "N_T": 200, "T_sim_max": 20.0,
        }],
        combine_mode="cross_product",
        t_sim_max=42.0,
    )
    path = tmp_path / "config.json"
    config.save(str(path))
    assert json.loads(path.read_text())["true_params"] == {"x": 2.5}
    loaded = InferenceConfig.load(str(path))
    assert loaded == config
    assert loaded.ext_batch_mode == "rows"
    assert loaded.sim_batch_mode == "rows"
    assert loaded.combine_mode == "cross_product"


def test_inference_config_migrates_legacy_batch_fields():
    from inference.inverse_gui.schema import InferenceConfig

    legacy = {
        "true_params": {"x": 1.0},
        "dynamic": True,
        "ext_grid_mode": "rows",
        "ext_param_ranges": {"w0": [0.0, 1.0]},
        "unknown_legacy_key": 123,
    }
    migrated = InferenceConfig.from_dict(legacy)
    assert migrated.ext_batch_mode == "rows"
    assert migrated.sim_batch_mode == "product"
    assert migrated.combine_mode == "one_to_one"
    assert migrated.ext_param_ranges == {"w0": [0.0, 1.0]}
    assert not hasattr(migrated, "dynamic")

    normalized = InferenceConfig.from_dict({
        "ext_batch_mode": "cartesian",
        "sim_batch_mode": "explicit_rows",
        "combine_mode": "cross",
    })
    assert normalized.ext_batch_mode == "product"
    assert normalized.sim_batch_mode == "rows"
    assert normalized.combine_mode == "cross_product"


def test_registry_lazy_adapter_is_qt_free():
    out = _run_qt_free(
        "import sys; from model_plugins import get_model_adapter; "
        "adapter = get_model_adapter(); "
        "assert adapter.model_id == 'filament'; "
        "assert not any(m.startswith('PySide6') for m in sys.modules); "
        "assert not any(m.startswith('gui_common') for m in sys.modules); "
        "assert 'model_plugins.filament.plugin' not in sys.modules; "
        "print('ok')"
    )
    assert out == "ok"


def test_default_adapter_protocol_and_policy():
    adapter = default_adapter()
    assert get_model_adapter() is adapter or get_model_adapter().model_id == adapter.model_id
    assert isinstance(adapter, ModelAdapter)
    assert adapter.model_id == "filament"
    assert adapter.default_int_ranges()
    assert adapter.default_ext_ranges()
    assert adapter.default_pass_specs()
    assert adapter.default_initial_guess(["Sp4", "tau_b"]) == {
        "Sp4": 0.1,
        "tau_b": 0.0,
    }
    assert adapter.validate_forward_params({"dynamic": False, "N_T": 10**9}) is None
    error = adapter.validate_forward_params({"dynamic": True, "N_T": 10**9})
    assert error and "exceeds" in error


def test_model_api_qt_free_contract_helpers():
    schema = ParameterSchema(
        specs=(
            ParamSpec("x", "Internal", "X", 0.0, 10.0, 1.0),
            ChoiceParamSpec(
                "kind", "Mode", "Kind", ("a", "b"), "a"
            ),
        )
    )
    assert schema.default_values() == {"x": 1.0, "kind": "a"}
    assert schema.default_values(numeric_only=True) == {"x": 1.0}
    request = SimulationRequest(params={"x": 2.0}, initial_kind="a")
    assert isinstance(request, SimulationRequest)
    frame = TraceFrame(index=1, time=0.5, data={"v": 2.5})
    assert frame.channel("v") == 2.5
    assert frame.channel("missing", 7) == 7


def test_remote_worker_forwards_live_keyword_to_inference_backend():
    from gui_common.remote_worker import _accepts_live, _accepts_progress
    from model_plugins.filament.backend import run_forward, run_inference

    assert _accepts_live(run_inference)
    assert _accepts_progress(run_inference)
    assert not _accepts_live(run_forward)


def test_inference_config_loss_scan_roundtrip_and_migration(tmp_path):
    from inference.inverse_gui.schema import InferenceConfig

    defaults = InferenceConfig()
    assert defaults.loss_scan_param == "Sp4"
    assert defaults.loss_scan_center is None
    assert defaults.loss_scan_min is None
    assert defaults.loss_scan_max is None
    assert defaults.loss_scan_points == 21
    assert defaults.loss_scan_step is None
    assert defaults.loss_scan_spacing == "linear"
    assert defaults.loss_scan_quantity == "loss"

    config = InferenceConfig(
        loss_scan_param="tau_b",
        loss_scan_center=1.5,
        loss_scan_min=0.25,
        loss_scan_max=4.0,
        loss_scan_points=31,
        loss_scan_step=0.125,
        loss_scan_spacing="log",
        loss_scan_quantity="hessian",
    )
    path = tmp_path / "loss_scan_config.json"
    config.save(str(path))
    saved = json.loads(path.read_text())
    assert saved["loss_scan_param"] == "tau_b"
    assert saved["loss_scan_center"] == 1.5
    assert saved["loss_scan_min"] == 0.25
    assert saved["loss_scan_max"] == 4.0
    assert saved["loss_scan_points"] == 31
    assert saved["loss_scan_step"] == 0.125
    assert saved["loss_scan_spacing"] == "log"
    assert saved["loss_scan_quantity"] == "hessian"
    loaded = InferenceConfig.load(str(path))
    assert loaded == config

    migrated = InferenceConfig.from_dict({
        "loss_scan_param": "Beta",
        "loss_scan_spacing": "logarithmic",
        "loss_scan_points": 15,
        "loss_scan_quantity": "not-a-quantity",
    })
    assert migrated.loss_scan_param == "Beta"
    assert migrated.loss_scan_spacing == "log"
    assert migrated.loss_scan_points == 15
    assert migrated.loss_scan_quantity == "loss"
    fallback = InferenceConfig.from_dict({
        "loss_scan_spacing": "not-a-spacing",
    })
    assert fallback.loss_scan_spacing == "linear"
    # A legacy config without loss-scan fields picks up safe defaults.
    legacy = InferenceConfig.from_dict({
        "true_params": {"Sp4": 1.0},
        "ext_grid_mode": "rows",
    })
    assert legacy.loss_scan_param == "Sp4"
    assert legacy.loss_scan_points == 21
    assert legacy.loss_scan_spacing == "linear"


def test_run_snapshot_backend_contract_is_qt_free():
    code = r"""
import sys
from types import SimpleNamespace
from model_plugins.filament import backend

assert not any(m.startswith('PySide6') for m in sys.modules)
assert not any(m.startswith('gui_common') for m in sys.modules)

seen = {}

def fake_timeout(params, initial_kind, initial_position=None):
    seen['params'] = dict(params)
    seen['initial_kind'] = initial_kind
    seen['initial_position'] = initial_position
    return SimpleNamespace(
        static=not params['dynamic'],
        nodes=[[(0.0, 0.0), (1.0, 1.0)]],
        verbose='',
    )

backend._run_with_timeout = fake_timeout

int_params = {
    'N': 10, 'Sp4': 1.0, 'k0': 1e12, 'Beta': 0.0,
    'tau_b': 0.0, 'tau_s': 0.0, 'gamma': 2.0,
}
static_payload = {
    'int_params': int_params,
    'ext_params': {'A': 1e-3, 'w0': 0.0, 'psi': 1.5707963267948966},
    'sim_params': {
        'T_span': (0.0, 0.0), 'T_eval': [0.0],
        'method': 'hybr', 'T_sim_max': 20.0,
    },
    'initial_kind': 'Straight',
}
trace = backend.run_snapshot(static_payload)
assert trace.static is True
assert seen['params']['dynamic'] is False
assert seen['params']['solver_method'] == 'hybr'
assert seen['params']['N_T'] == 1
assert seen['params']['T_min'] == 0.0
assert seen['params']['T_max'] == 0.0
assert seen['initial_kind'] == 'Straight'
assert seen['initial_position'] is not None

dynamic_payload = {
    'int_params': int_params,
    'ext_params': {'A': 1e-3, 'w0': 2.0, 'psi': 1.5707963267948966},
    'sim_params': {
        'T_span': (0.0, 10.0), 'T_eval': [0.0, 5.0, 10.0],
        'method': 'BDF', 'T_sim_max': 20.0,
    },
    'initial_kind': 'Straight',
}
trace = backend.run_snapshot(dynamic_payload)
assert trace.static is False
assert seen['params']['dynamic'] is True
assert seen['params']['solver_method'] == 'BDF'
assert seen['params']['N_T'] == 3
assert seen['params']['T_min'] == 0.0
assert seen['params']['T_max'] == 10.0

progress = []
batch = backend.run_snapshot({'jobs': [
    {**static_payload, 'job_id': 'ok'},
    {**static_payload, 'job_id': 'bad', 'int_params': []},
    'not-a-dict',
]}, progress=progress.append)
assert len(batch) == 3
assert batch[0].static is True
assert batch[1]['job_id'] == 'bad' and 'error' in batch[1]
assert 'error' in batch[2]
assert any('Snapshot simulation 1/3' in line for line in progress)
assert any('Snapshot batch finished: 3 job(s).' in line for line in progress)

failed = backend.run_snapshot({
    'int_params': 5,
    'job_id': 'single-bad',
})
assert isinstance(failed, dict)
assert failed['job_id'] == 'single-bad'
assert 'error' in failed
print('ok')
"""
    assert _run_qt_free(code) == "ok"


def test_filament_snapshot_backend_entry_constants():
    from model_plugins.filament.adapter import (
        FILAMENT_INVERSE_VIEW_BACKEND_ENTRY,
        FILAMENT_SNAPSHOT_BACKEND_ENTRY,
    )
    from model_plugins.filament.plugin import FilamentInversePlugin

    assert (
        FILAMENT_SNAPSHOT_BACKEND_ENTRY
        == "model_plugins.filament.backend:run_snapshot"
    )
    assert FILAMENT_INVERSE_VIEW_BACKEND_ENTRY == (
        FILAMENT_SNAPSHOT_BACKEND_ENTRY
    )
    plugin = FilamentInversePlugin()
    assert plugin.snapshot_backend_entry == FILAMENT_SNAPSHOT_BACKEND_ENTRY
    assert plugin.inverse_view_backend_entry == (
        FILAMENT_SNAPSHOT_BACKEND_ENTRY
    )


def test_loss_scan_module_is_qt_free():
    out = _run_qt_free(
        "import sys; import inference.loss_scan; "
        "assert not any(m.startswith('PySide6') for m in sys.modules); "
        "assert not any(m.startswith('gui_common') for m in sys.modules); "
        "print('ok')"
    )
    assert out == "ok"


def test_filament_plugin_optimal_rows_and_loss_scan_parameters():
    from model_plugins.filament.plugin import FilamentInversePlugin

    plugin = FilamentInversePlugin()
    params = plugin.loss_scan_parameters()
    assert params == ["Sp4", "k0", "Beta", "tau_b", "tau_s", "gamma"]
    assert "N" not in params
    assert "X0" not in params
    assert "X_0" not in params
    assert "initial_kind" not in params

    base_row = {
        "T_min": 1.0,
        "T_max": 5.0,
        "N_T": 50,
        "T_sim_max": 17.0,
    }
    rows = plugin.optimal_simulation_rows(
        [0.0, 2.5, 10.0], base_row=base_row
    )
    assert len(rows) == 3
    assert rows[0] == {
        "T_min": 1.0,
        "T_max": 5.0,
        "N_T": 50,
        "T_sim_max": 17.0,
    }
    expected_dynamic = [
        (2.5, 4.0, 8.0),
        (10.0, 1.0, 2.0),
    ]
    for row, (w0, t_min, t_max) in zip(rows[1:], expected_dynamic):
        assert row["T_min"] == pytest.approx(t_min)
        assert row["T_max"] == pytest.approx(t_max)
        assert row["N_T"] == 101
        assert row["T_sim_max"] == pytest.approx(17.0)
        t0 = 1.0 / w0
        d_t = (row["T_max"] - row["T_min"]) / (row["N_T"] - 1)
        assert d_t == pytest.approx(t0 / 10.0)

    # Defaults are static row values before any custom base row is applied.
    assert plugin.optimal_simulation_rows([0]) == [{
        "T_min": 0.0,
        "T_max": 10.0,
        "N_T": 200,
        "T_sim_max": 20.0,
    }]
    with pytest.raises(ValueError):
        plugin.optimal_simulation_rows([-1.0])
    with pytest.raises(ValueError):
        plugin.optimal_simulation_rows([float("nan")])
