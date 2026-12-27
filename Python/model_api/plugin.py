"""Capability protocols implemented by model plugins.

The interfaces intentionally use plain Python objects and dictionaries. A
model's physics and backend remain Qt-free; optional methods returning Qt
widgets are implemented by the model's GUI contribution module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

from .schema import ParameterSchema
from .trace import PlotTargetSpec, SimulationRequest, SimulationTrace


@dataclass(frozen=True)
class BatchActionSpec:
    """A plugin-provided action shown alongside a batch editor."""

    key: str
    label: str
    tooltip: str = ""


@runtime_checkable
class ModelAdapter(Protocol):
    """Qt-free model operations shared by workflow/simulation and backends."""

    model_id: str
    display_title: str
    display_subtitle: str
    forward_backend_entry: str
    inference_backend_entry: str

    def model_class(self):
        ...

    def bounds(self, param_keys):
        ...

    def default_initial_guess(self, param_keys):
        ...

    def default_pass_specs(self):
        ...

    def default_int_ranges(self) -> Mapping[str, Sequence[Any]]:
        ...

    def default_ext_ranges(self) -> Mapping[str, Sequence[Any]]:
        ...

    def initial_state(self, N: int, initial_kind: str = "Default"):
        ...

    def build_int_params(self, values: Mapping[str, Any], *,
                         initial_kind: str = "Default"):
        ...

    def build_ext_params(self, values: Mapping[str, Any]):
        ...

    def build_sim_params(self, values: Mapping[str, Any]):
        ...

    def sim_params_for_w0(self, w0: float, t_sim_max: float = 300.0):
        ...

    def sim_params_for_condition(
        self,
        w0: float,
        sim_params: Mapping[str, Any] | None = None,
        *,
        t_sim_max: float | None = None,
    ):
        ...

    def compose_model(self, int_params, param_keys_to_infer,
                      model_class=None):
        ...


@runtime_checkable
class ForwardModelPlugin(Protocol):
    """Model-specific behaviour needed by the generic forward GUI shell.

    The shell owns layout, playback, plot settings, persistence and job
    management.  A plugin contributes parameter/schema bindings, model views,
    rendering and request construction.
    """

    model_id: str
    display_title: str
    display_subtitle: str
    schema: ParameterSchema
    # module:callable entry point used by the generic subprocess worker
    backend_entry: str
    default_view: str
    trace_export_name: str
    plot_export_name: str

    def widget_factories(self) -> Mapping[str, Callable]:
        ...  # model-specific parameter controls (e.g. angle dial)

    def parameter_symbols(self) -> Mapping[str, str]:
        ...

    def initial_solver_methods(self) -> Mapping[str, str]:
        ...

    def default_script_path(self) -> str:
        ...

    def configure_panel(self, host: Any, panel: Any) -> None:
        ...  # insert model controls into generic groups

    def create_view_controls(self, host: Any, control_bar: Any) -> None:
        ...

    def initialize_plots(self, host: Any, ax_main: Any,
                         ax_secondary: Any) -> Sequence[Any]:
        ...

    def connect_panel_controls(self, host: Any, panel: Any) -> None:
        ...

    def after_ui_ready(self, host: Any) -> None:
        ...

    def apply_solver_choices(self, host: Any, emit: bool = False) -> None:
        ...

    def update_static_controls(self, host: Any) -> None:
        ...

    def on_mode_changed(self, host: Any, dynamic: bool) -> None:
        ...

    def on_parameters_changed(self, host: Any) -> None:
        ...

    def reset_before_panel(self, host: Any) -> None:
        ...

    def reset_after_panel(self, host: Any) -> None:
        ...

    def forward_presets(self) -> Mapping[str, Mapping[str, Any]]:
        ...

    def preset_state(self, host: Any) -> Mapping[str, Any]:
        ...

    def restore_preset_state(self, host: Any, payload: Mapping[str, Any],
                             params: dict) -> None:
        ...

    def available_views(self, host: Any) -> Sequence[tuple[str, str]]:
        ...

    def active_targets(self, host: Any, mode: str) -> Sequence[PlotTargetSpec]:
        ...

    def prepare_trace(self, host: Any, trace: SimulationTrace) -> None:
        ...

    def refresh_trace_curves(self, host: Any) -> None:
        ...

    def ensure_view_data(self, host: Any, mode: str) -> None:
        ...

    def apply_view_layout(self, host: Any, mode: str, force: bool = False) -> None:
        ...

    def render_view(self, host: Any, mode: str, trace: SimulationTrace,
                    frame: int, time_value: float) -> None:
        ...

    def view_bounds(self, host: Any, mode: str, *, log_x: bool = False,
                    log_y: bool = False):
        ...

    def target_geometry(self, host: Any, key: str, state: Any) -> bool:
        ...

    def target_fixed_y(self, host: Any, key: str, state: Any):
        ...

    def target_fallback_unit(self, host: Any, key: str) -> bool:
        ...

    def cursor_enabled(self, host: Any, mode: str) -> bool:
        ...

    def update_custom_controls(self, host: Any) -> None:
        ...

    def build_request(self, host: Any) -> SimulationRequest | None:
        ...

    def update_trace_actions(self, host: Any) -> None:
        ...

    def encode_trace(self, trace: SimulationTrace, path) -> None:
        ...

    def decode_trace(self, path) -> SimulationTrace:
        ...

    def use_current_frame_as_initial(self, host: Any) -> None:
        ...

    def refresh_initial_curve(self, host: Any) -> None:
        ...

    def initial_feedback(self, host: Any) -> tuple[str | None, str | None]:
        ...

    def sync_view_controls(self, host: Any) -> None:
        ...


@runtime_checkable
class InverseModelPlugin(Protocol):
    """Model-specific mapping needed by the generic inverse GUI shell."""

    model_id: str
    display_title: str
    backend_entry: str
    loss_scan_backend_entry: str
    true_panel_schema: ParameterSchema

    def default_config(self) -> Any:
        ...

    def widget_factories(self) -> Mapping[str, Callable]:
        ...

    def initial_conditions(self) -> Sequence[str]:
        ...

    def configure_true_panel(self, host: Any, panel: Any) -> None:
        ...

    def optimizer_options(self) -> Sequence[str]:
        ...

    def pass_filter_options(self) -> Sequence[tuple[str, str]]:
        ...

    def normalize_pass_filter(self, text: str) -> str | None:
        ...

    def pass_filter_label(self, key: str) -> str | None:
        ...

    def parameter_color(self, param: str, order: Sequence[str],
                        palette: Sequence[str]) -> str | None:
        ...

    def loss_scan_parameters(self) -> Sequence[str]:
        ...

    def batch_actions(self, kind: str) -> Sequence[BatchActionSpec]:
        ...

    def run_batch_action(self, host: Any, kind: str,
                         action: str) -> Mapping[str, Any]:
        ...

    def validate_batch(self, host: Any, kind: str, mode: str,
                       ranges: Mapping[str, Sequence[Any]] | None,
                       rows: Sequence[Mapping[str, Any]] | None,
                       label: str) -> str | None:
        ...

    def pass_presets(self) -> Mapping[str, Sequence[dict]]:
        ...

    def pass_preset_options(self) -> Sequence[tuple[str, str]]:
        ...

    def experimental_presets(self) -> Mapping[str, Mapping[str, Any]]:
        ...

    def inference_parameter_presets(self) -> Mapping[str, Mapping[str, Any]]:
        ...

    def inverse_presets(self) -> Mapping[str, Mapping[str, Any]]:
        ...

    def external_batch_specs(self) -> Sequence[ParamSpec]:
        ...

    def simulation_batch_specs(self) -> Sequence[ParamSpec]:
        ...

    def ground_truth_presets(self) -> Mapping[str, Mapping[str, Any]]:
        ...

    def batch_config_from_config(self, config: Any) -> Mapping[str, Any]:
        ...

    def populate_result_views(self, host: Any, result: Mapping[str, Any],
                              rows: Sequence[Mapping[str, Any]],
                              param_keys: Sequence[str]) -> None:
        ...

    def render_selected_result(self, host: Any,
                               row: Mapping[str, Any]) -> None:
        ...

    def build_workflow_payload(
        self,
        *,
        true_params: Mapping[str, Any],
        passes: Sequence[dict],
        initial_kind: str,
        compute_hessian: bool,
        optimizer: str,
        checkpoint_str: str,
        ground_truth_mode: str,
        ground_truth_file: str,
        ext_batch_mode: str = "product",
        ext_param_ranges: Mapping[str, Sequence[float]] | None = None,
        ext_param_rows: Sequence[Mapping[str, Any]] | None = None,
        sim_batch_mode: str = "product",
        sim_param_ranges: Mapping[str, Sequence[float]] | None = None,
        sim_param_rows: Sequence[Mapping[str, Any]] | None = None,
        combine_mode: str = "one_to_one",
        int_param_ranges: Mapping[str, Sequence[float]] | None = None,
        initial_guess: Mapping[str, float] | None = None,
    ) -> dict:
        ...

    def config_to_panel_values(self, config: Any) -> dict:
        ...

    def initial_kind_from_config(self, config: Any) -> str:
        ...

    def passes_from_config(self, config: Any) -> Sequence[dict]:
        ...

    def result_param_keys(self, rows: Sequence[Mapping[str, Any]]) -> list[str]:
        ...

    def result_view_specs(self) -> Sequence[dict]:
        ...
