"""Registry for mathematical-model plugins used by the generic GUIs.

Physics, dataset and subprocess adapter code stays Qt-free.  A model's
optional GUI contribution is loaded lazily only when an application shell asks
for a plugin instance.
"""

from __future__ import annotations

from typing import Any

DEFAULT_MODEL_ID = "filament"

_adapters: dict[str, Any] = {}
_forward_plugins: dict[str, Any] = {}
_inverse_plugins: dict[str, Any] = {}
_default_model: str | None = None
_default_forward: str | None = None
_default_inverse: str | None = None


def register_model_adapter(adapter: Any, *, default: bool = False) -> Any:
    global _default_model
    model_id = str(getattr(adapter, "model_id", "") or "").strip()
    if not model_id:
        raise ValueError("Model adapters must define a non-empty model_id.")
    _adapters[model_id] = adapter
    if default or _default_model is None:
        _default_model = model_id
    return adapter


def _load_default_adapter():
    from .filament.adapter import default_adapter

    return register_model_adapter(default_adapter(), default=True)


def get_model_adapter(model_id: str | None = None) -> Any:
    """Return a Qt-free model adapter (never imports GUI modules)."""
    if model_id is None:
        model_id = _default_model or DEFAULT_MODEL_ID
    model_id = str(model_id)
    adapter = _adapters.get(model_id)
    if adapter is None and model_id == DEFAULT_MODEL_ID:
        adapter = _adapters.get(DEFAULT_MODEL_ID) or _load_default_adapter()
    if adapter is None:
        raise KeyError(f"Unknown model adapter: {model_id!r}")
    return adapter


def register_forward_plugin(plugin: Any, *, default: bool = False) -> Any:
    global _default_forward
    model_id = str(getattr(plugin, "model_id", "") or "").strip()
    if not model_id:
        raise ValueError("Forward plugins must define a non-empty model_id.")
    _forward_plugins[model_id] = plugin
    if default or _default_forward is None:
        _default_forward = model_id
    return plugin


def register_inverse_plugin(plugin: Any, *, default: bool = False) -> Any:
    global _default_inverse
    model_id = str(getattr(plugin, "model_id", "") or "").strip()
    if not model_id:
        raise ValueError("Inverse plugins must define a non-empty model_id.")
    _inverse_plugins[model_id] = plugin
    if default or _default_inverse is None:
        _default_inverse = model_id
    return plugin


def _load_default_forward():
    from .filament.plugin import FilamentForwardPlugin

    return register_forward_plugin(FilamentForwardPlugin(), default=True)


def _load_default_inverse():
    from .filament.plugin import FilamentInversePlugin

    return register_inverse_plugin(FilamentInversePlugin(), default=True)


def get_forward_plugin(model_id: str | None = None) -> Any:
    """Return a forward plugin by model id (defaults to the configured model)."""
    if model_id is None:
        model_id = _default_forward or DEFAULT_MODEL_ID
    model_id = str(model_id)
    plugin = _forward_plugins.get(model_id)
    if plugin is None and model_id == DEFAULT_MODEL_ID:
        plugin = _forward_plugins.get(DEFAULT_MODEL_ID) or _load_default_forward()
    if plugin is None:
        raise KeyError(f"Unknown forward model plugin: {model_id!r}")
    return plugin


def get_inverse_plugin(model_id: str | None = None) -> Any:
    """Return an inverse plugin by model id (defaults to the configured model)."""
    if model_id is None:
        model_id = _default_inverse or DEFAULT_MODEL_ID
    model_id = str(model_id)
    plugin = _inverse_plugins.get(model_id)
    if plugin is None and model_id == DEFAULT_MODEL_ID:
        plugin = _inverse_plugins.get(DEFAULT_MODEL_ID) or _load_default_inverse()
    if plugin is None:
        raise KeyError(f"Unknown inverse model plugin: {model_id!r}")
    return plugin


def get_default_forward() -> Any:
    return get_forward_plugin(_default_forward or DEFAULT_MODEL_ID)


def get_default_inverse() -> Any:
    return get_inverse_plugin(_default_inverse or DEFAULT_MODEL_ID)


__all__ = [
    "DEFAULT_MODEL_ID",
    "register_model_adapter",
    "get_model_adapter",
    "register_forward_plugin",
    "register_inverse_plugin",
    "get_forward_plugin",
    "get_inverse_plugin",
    "get_default_forward",
    "get_default_inverse",
]
