"""Qt-free architecture contract checks for the generic plugin layers."""

import json
import os
import subprocess
import sys
from pathlib import Path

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
        dynamic=True,
        t_sim_max=42.0,
    )
    path = tmp_path / "config.json"
    config.save(str(path))
    assert json.loads(path.read_text())["true_params"] == {"x": 2.5}
    loaded = InferenceConfig.load(str(path))
    assert loaded == config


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
