"""Compatibility wrapper for the filament parameter panel."""

from .direction_dial import FlowDirectionDial
from ..schema import FORWARD_SCHEMA
from model_api.schema import ParameterSchema, TimeGridLink
from gui_common.parameter_panel import (  # noqa: F401
    EDITOR_WIDTH,
    LABEL_WIDTH,
    ROW_HEIGHT,
    ParameterPanel as _GenericParameterPanel,
    format_value,
)


class ParameterPanel(_GenericParameterPanel):
    """Filament parameter panel using the shared generic implementation."""

    def __init__(self, schema=None, parent=None, **kwargs):
        if schema is None:
            schema = FORWARD_SCHEMA
        elif not isinstance(schema, ParameterSchema):
            schema = ParameterSchema(
                specs=tuple(schema), links=(TimeGridLink(),)
            )
        factories = dict(kwargs.pop("widget_factories", {}) or {})
        factories.setdefault("dial", FlowDirectionDial)
        super().__init__(
            schema, parent, widget_factories=factories, **kwargs
        )
