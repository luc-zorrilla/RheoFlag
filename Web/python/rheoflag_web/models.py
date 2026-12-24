"""Minimal browser-safe subset of Python/Models.py.

Only the pieces ViscoElasticFilament_Models.py actually uses:
the ``Model`` dataclass and its ``compose`` classmethod.
Persistence (joblib/dill/json helpers in the desktop Models.py)
is intentionally omitted — it is not available/needed under Pyodide.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Type


@dataclass
class Model:
    int_params: Any
    ext_params: Any
    sim_params: Any
    sim_output: Optional[Dict[str, Any]] = field(default=None, init=False, repr=True)

    def simulate_single(self) -> Dict[str, Any]:
        raise NotImplementedError

    @classmethod
    def compose(
        cls,
        compose_int_params: Optional[Callable[[Any, Any, Any], Any]] = None,
        compose_ext_params: Optional[Callable[[Any, Any, Any], Any]] = None,
        compose_sim_params: Optional[Callable[[Any, Any, Any], Any]] = None,
    ) -> Type["Model"]:
        class ComposedModel(cls):
            def simulate_single(self) -> Dict[str, Any]:
                int_params = self.int_params
                ext_params = self.ext_params
                sim_params = self.sim_params

                if compose_int_params:
                    int_params = compose_int_params(int_params, ext_params, sim_params)
                if compose_ext_params:
                    ext_params = compose_ext_params(int_params, ext_params, sim_params)
                if compose_sim_params:
                    sim_params = compose_sim_params(int_params, ext_params, sim_params)

                orig_int, orig_ext, orig_sim = self.int_params, self.ext_params, self.sim_params
                self.int_params, self.ext_params, self.sim_params = int_params, ext_params, sim_params
                try:
                    return super(ComposedModel, self).simulate_single()
                finally:
                    self.int_params, self.ext_params, self.sim_params = orig_int, orig_ext, orig_sim

        ComposedModel.__name__ = f"Composed{cls.__name__}"
        return ComposedModel
