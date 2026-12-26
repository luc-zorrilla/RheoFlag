"""Compatibility entry point for the filament inverse GUI window."""

from gui_common.inverse_window import InverseWindow, _parse_gt_file


class MainWindow(InverseWindow):
    """Filament inverse window using the generic :class:`InverseWindow`."""

    def __init__(self, plugin=None):
        super().__init__(plugin)

    def _set_two_pass(self):
        self._apply_pass_preset("two_pass")

    def _set_single_pass(self):
        self._apply_pass_preset("single_pass")


__all__ = ["MainWindow", "_parse_gt_file"]
