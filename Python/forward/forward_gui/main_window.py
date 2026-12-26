"""Compatibility entry point for the filament forward GUI window."""

from gui_common.forward_window import ForwardWindow
from gui_common.ui import pause_icon as _pause_icon, play_icon as _play_icon


VIEW_MODES = [
    "Full filament",
    "Filament Tip",
    "PCA",
    "Spatial Fourier",
]


class MainWindow(ForwardWindow):
    """Filament forward window using the generic :class:`ForwardWindow`."""


__all__ = ["MainWindow", "VIEW_MODES", "_play_icon", "_pause_icon"]
