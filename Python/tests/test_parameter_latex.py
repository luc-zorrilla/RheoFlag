"""Parameter math metadata and shared rich-text Qt helper checks."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QHeaderView,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from gui_common.ui import (
    NoWheelComboBox,
    RichTextComboBox,
    RichTextHeaderView,
    RichTextItemDelegate,
    RichTextLineEdit,
    parameter_html,
    parameter_symbols_for,
    rich_text_width,
)
from model_api.parameter_latex import (
    fallback_parameter_symbol,
    format_parameter_text,
    parameter_latex,
    parameter_symbol,
)
from model_plugins.filament.plugin import FilamentInversePlugin

APP = QApplication.instance() or QApplication([])


def test_parameter_latex_helpers_and_plugin_symbols():
    symbols = {"w0": r"\omega_0", "tau_b": r"\tau_b", "A": "A"}

    assert parameter_symbol("w0", symbols) == r"\omega_0"
    assert parameter_symbol("missing_key", symbols) == (
        r"\mathrm{missing\_key}"
    )
    assert parameter_symbol("w0", {"w0": r"$\omega_0$"}) == r"\omega_0"
    assert fallback_parameter_symbol("") == r"\mathrm{?}"
    assert parameter_latex("tau_b", symbols) == r"$\tau_b$"
    assert format_parameter_text(
        "tau_b and w0 are fitted", symbols
    ) == r"$\tau_b$ and $\omega_0$ are fitted"
    assert format_parameter_text(
        "A loss scan uses w0", symbols
    ) == r"A loss scan uses $\omega_0$"
    assert format_parameter_text(
        "A loss scan", symbols, include_single_letter=True
    ) == r"$A$ loss scan"
    assert format_parameter_text(
        "keep $w0$ and `tau_b` intact", symbols
    ) == "keep $w0$ and `tau_b` intact"

    plugin = FilamentInversePlugin()
    plugin_symbols = plugin.parameter_symbols()
    assert plugin_symbols["Sp4"] == r"\mathrm{Sp}^4"
    assert plugin_symbols["w0"] == r"\omega_0"
    assert plugin_symbols["tau_b"] == r"\tau_b"
    assert plugin_symbols["T_sim_max"] == r"T_{\mathrm{sim,max}}"
    assert parameter_symbols_for(plugin) == plugin_symbols
    assert parameter_symbols_for(plugin_symbols) == plugin_symbols


def test_rich_text_widgets_preserve_raw_text_and_paint():
    symbols = {
        "w0": r"\omega_0",
        "Sp4": r"\mathrm{Sp}^4",
        "tau_b": r"\tau_b",
    }

    combo = RichTextComboBox(symbols=symbols)
    try:
        combo.addItem("w0", "w0")
        combo.addItem("Sp4", "Sp4")
        assert isinstance(combo, NoWheelComboBox)
        assert combo.currentText() == "w0"
        assert combo.currentData() == "w0"
        assert combo._rich_delegate.rendered_html("w0") == parameter_html(
            "w0", symbols=symbols, font_px=13
        )
        combo.resize(160, 32)
        combo.show()
        APP.processEvents()
        pixmap = QPixmap(160, 32)
        pixmap.fill(Qt.GlobalColor.transparent)
        combo.render(pixmap)
    finally:
        combo.close()

    table = QTableWidget(1, 1)
    try:
        table.setHorizontalHeaderLabels(["w0"])
        table.setItem(0, 0, QTableWidgetItem("Sp4"))
        header = RichTextHeaderView(
            Qt.Orientation.Horizontal, table, symbols=symbols
        )
        table.setHorizontalHeader(header)
        delegate = RichTextItemDelegate(table, symbols=symbols)
        table.setItemDelegate(delegate)
        table.resize(200, 100)
        table.show()
        APP.processEvents()
        assert table.horizontalHeaderItem(0).text() == "w0"
        assert table.item(0, 0).text() == "Sp4"
        assert delegate.rendered_html("Sp4") == parameter_html(
            "Sp4", symbols=symbols, font_px=13
        )
        assert rich_text_width(
            "Sp4", symbols=symbols, font=table.font()
        ) > 0.0
        assert not table.grab().isNull()
    finally:
        table.close()

    raw = "Sp4=0.1, tau_b=0"
    edit = RichTextLineEdit(raw, symbols=symbols)
    try:
        assert edit.text() == raw
        html = edit.rendered_html()
        assert html == parameter_html(
            raw,
            symbols=symbols,
            font_px=edit._effective_font_px(),
        )
        assert "<img" in html
        edit.resize(220, 28)
        edit.show()
        APP.processEvents()
        assert not edit.grab().isNull()
        edit.setFocus()
        APP.processEvents()
        assert not edit.grab().isNull()
        edit.clearFocus()
        APP.processEvents()
        assert edit.text() == raw
    finally:
        edit.close()

    parent = QWidget()
    try:
        vertical = RichTextHeaderView(
            Qt.Orientation.Vertical,
            parent,
            symbols={"w0": r"\omega_0"},
        )
        assert isinstance(vertical, QHeaderView)
        assert vertical.orientation() == Qt.Orientation.Vertical
    finally:
        parent.close()
