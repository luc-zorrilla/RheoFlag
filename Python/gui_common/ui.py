"""Small shared Qt/pyqtgraph presentation helpers."""

from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np
import pyqtgraph as pg
from pyqtgraph.graphicsItems.LegendItem import ItemSample, drawSymbol
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QIcon,
    QPainter,
    QPalette,
    QPixmap,
    QPolygonF,
    QTextDocument,
)
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QHeaderView,
    QLabel,
    QLineEdit,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionComboBox,
    QStyleOptionFrame,
    QStyleOptionHeader,
    QStyleOptionViewItem,
    QStylePainter,
    QWidget,
)

from model_api.parameter_latex import (
    format_parameter_text,
    parameter_latex,
)

from .markdown_math import md_latex
from .theme import DISABLED, TEXT


class NoWheelComboBox(QComboBox):
    """Combo box that ignores mouse-wheel changes until the user clicks it.

    Scrolling inside long parameter panels or pass tables should scroll the
    surrounding view rather than silently changing a dropdown value.  The
    dropdown can still be opened and changed with an explicit click.
    """

    def wheelEvent(self, event):
        event.ignore()


# ---------------------------------------------------------------- rich text
def parameter_symbols_for(source) -> dict[str, str]:
    """Return a parameter-symbol mapping from a plugin, mapping or hook."""
    if source is None:
        return {}
    if isinstance(source, Mapping):
        return {str(key): str(value) for key, value in source.items()}
    hook = getattr(source, "parameter_symbols", None)
    if not callable(hook) and callable(source):
        hook = source
    if callable(hook):
        try:
            raw = hook()
        except Exception:
            return {}
        if isinstance(raw, Mapping):
            return {str(key): str(value) for key, value in raw.items()}
    return {}


def parameter_text(
    text,
    symbols: Mapping[str, str] | None = None,
    *,
    keys=None,
    include_single_letter: bool = False,
) -> str:
    """Convert raw parameter identifiers in *text* to inline LaTeX math."""
    return format_parameter_text(
        text,
        symbols=symbols,
        keys=keys,
        include_single_letter=include_single_letter,
    )


def parameter_html(
    text,
    symbols: Mapping[str, str] | None = None,
    *,
    color: str = TEXT,
    font_px: int = 14,
    keys=None,
    include_single_letter: bool = False,
) -> str:
    """Render Markdown text with parameter names as Qt rich-text HTML."""
    source = parameter_text(
        text,
        symbols=symbols,
        keys=keys,
        include_single_letter=include_single_letter,
    )
    return md_latex(source, color=color, font_px=font_px)


def _font_px(font, fallback: int = 13) -> int:
    try:
        if font is not None:
            px = int(font.pixelSize())
            if px > 0:
                return px
            pt = float(font.pointSizeF())
            if pt > 0:
                return max(1, int(round(pt * 96.0 / 72.0)))
    except Exception:
        pass
    return int(fallback)


def _display_color(
    *,
    enabled: bool = True,
    selected: bool = False,
    palette: QPalette | None = None,
    color: str = TEXT,
) -> str:
    if not enabled:
        return DISABLED
    if selected and palette is not None:
        highlighted = palette.color(QPalette.ColorRole.HighlightedText)
        if highlighted.isValid():
            return highlighted.name()
    return str(color)


def _paint_rich_html(
    painter: QPainter,
    html: str,
    rect: QRectF,
    *,
    font: QFont | None = None,
    color: str = TEXT,
    alignment=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
) -> None:
    if not html or rect.width() <= 0 or rect.height() <= 0:
        return
    doc = QTextDocument()
    doc.setDocumentMargin(0)
    if font is not None:
        doc.setDefaultFont(font)
    doc.setHtml(f'<span style="color:{color};">{html}</span>')
    doc.setTextWidth(max(1.0, float(rect.width())))
    size = doc.size()
    text_width = max(0.0, float(doc.idealWidth()))
    text_height = max(1.0, float(size.height()))
    x = float(rect.left())
    y = float(rect.top())
    if alignment & Qt.AlignmentFlag.AlignHCenter:
        x += max(0.0, (rect.width() - text_width) / 2.0)
    elif alignment & Qt.AlignmentFlag.AlignRight:
        x += max(0.0, rect.width() - text_width)
    if alignment & Qt.AlignmentFlag.AlignVCenter:
        y += max(0.0, (rect.height() - text_height) / 2.0)
    elif alignment & Qt.AlignmentFlag.AlignBottom:
        y += max(0.0, rect.height() - text_height)
    painter.save()
    painter.setClipRect(rect)
    painter.translate(x, y)
    doc.drawContents(
        painter, QRectF(0.0, 0.0, float(rect.width()), text_height)
    )
    painter.restore()


def rich_text_width(
    text,
    symbols: Mapping[str, str] | None = None,
    *,
    font: QFont | None = None,
    font_px: int | None = None,
    include_single_letter: bool = False,
    parameter_cell: bool = False,
) -> float:
    """Measure the rendered width of parameter-aware rich text."""
    if font is None:
        font = QFont()
    px = int(font_px) if font_px is not None else _font_px(font, fallback=13)
    source = str(text)
    if parameter_cell and source.strip():
        source = parameter_latex(source.strip(), symbols)
    html = parameter_html(
        source,
        symbols=symbols,
        font_px=px,
        include_single_letter=include_single_letter,
    )
    if not html:
        return 0.0
    doc = QTextDocument()
    doc.setDocumentMargin(0)
    doc.setDefaultFont(font)
    doc.setHtml(html)
    return max(0.0, float(doc.idealWidth()))


class RichTextItemDelegate(QStyledItemDelegate):
    """Paint item cells as parameter-aware rich text while keeping raw data.

    The model's ``DisplayRole`` text stays unchanged so editing, selection and
    other code continue to use raw identifiers.
    """

    def __init__(
        self,
        parent=None,
        *,
        symbols: Mapping[str, str] | None = None,
        color: str = TEXT,
        font_px: int | None = None,
        include_single_letter: bool = False,
        parameter_cell: bool = False,
    ):
        super().__init__(parent)
        self._symbols = parameter_symbols_for(symbols)
        self._color = str(color)
        self._font_px = int(font_px) if font_px is not None else None
        self._include_single_letter = bool(include_single_letter)
        self._parameter_cell = bool(parameter_cell)

    def set_parameter_symbols(self, symbols) -> None:
        self._symbols = parameter_symbols_for(symbols)
        parent = self.parent()
        if isinstance(parent, QWidget):
            parent.update()

    def _rich_html(
        self,
        text,
        *,
        font: QFont | None = None,
        color: str = TEXT,
    ) -> str:
        font_px = (
            self._font_px
            if self._font_px is not None
            else _font_px(font, fallback=13)
        )
        source = str(text)
        if self._parameter_cell and source.strip():
            source = parameter_latex(source.strip(), self._symbols)
        return parameter_html(
            source,
            symbols=self._symbols,
            color=color,
            font_px=font_px,
            include_single_letter=self._include_single_letter,
        )

    def rendered_html(self, text, *, font: QFont | None = None,
                      color: str = TEXT) -> str:
        return self._rich_html(text, font=font, color=color)

    def rendered_width(
        self,
        text,
        *,
        font: QFont | None = None,
        font_px: int | None = None,
    ) -> float:
        if font_px is None:
            font_px = self._font_px
        if font is None:
            font = QFont()
        if font_px is None:
            font_px = _font_px(font, fallback=13)
        return rich_text_width(
            text,
            symbols=self._symbols,
            font=font,
            font_px=font_px,
            include_single_letter=self._include_single_letter,
            parameter_cell=self._parameter_cell,
        )

    def _text_for_index(self, index) -> str:
        if index is None or not index.isValid():
            return ""
        value = index.data(Qt.ItemDataRole.DisplayRole)
        return "" if value is None else str(value)

    def _resolve_color(self, option) -> str:
        return _display_color(
            enabled=bool(option.state & QStyle.StateFlag.State_Enabled),
            selected=bool(option.state & QStyle.StateFlag.State_Selected),
            palette=option.palette,
            color=self._color,
        )

    def paint(self, painter, option, index):
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        raw_text = opt.text
        opt.text = ""
        widget = opt.widget
        style = widget.style() if widget is not None else QApplication.style()
        style.drawControl(
            QStyle.ControlElement.CE_ItemViewItem, opt, painter, widget
        )
        if not raw_text:
            return
        color = self._resolve_color(opt)
        html = self._rich_html(
            raw_text, font=opt.font, color=color
        )
        alignment = opt.displayAlignment
        if not (
            alignment
            & (
                Qt.AlignmentFlag.AlignLeft
                | Qt.AlignmentFlag.AlignRight
                | Qt.AlignmentFlag.AlignHCenter
            )
        ):
            alignment |= Qt.AlignmentFlag.AlignLeft
        if not (
            alignment
            & (
                Qt.AlignmentFlag.AlignTop
                | Qt.AlignmentFlag.AlignBottom
                | Qt.AlignmentFlag.AlignVCenter
            )
        ):
            alignment |= Qt.AlignmentFlag.AlignVCenter
        _paint_rich_html(
            painter,
            html,
            QRectF(opt.rect.adjusted(4, 0, -4, 0)),
            font=opt.font,
            color=color,
            alignment=alignment,
        )


class RichTextHeaderDelegate(RichTextItemDelegate):
    """Paint header sections richly (used by :class:`RichTextHeaderView`)."""

    def __init__(
        self,
        parent=None,
        *,
        symbols: Mapping[str, str] | None = None,
        color: str = TEXT,
        font_px: int | None = None,
        include_single_letter: bool = True,
    ):
        super().__init__(
            parent,
            symbols=symbols,
            color=color,
            font_px=font_px,
            include_single_letter=include_single_letter,
        )

    def paint_section(
        self,
        painter: QPainter,
        option: QStyleOptionHeader,
        text: str,
        widget: QWidget | None = None,
    ) -> None:
        opt = QStyleOptionHeader(option)
        opt.text = ""
        style = widget.style() if widget is not None else QApplication.style()
        style.drawControl(
            QStyle.ControlElement.CE_HeaderSection, opt, painter, widget
        )
        if not text:
            return
        color = _display_color(
            enabled=bool(opt.state & QStyle.StateFlag.State_Enabled),
            selected=bool(opt.state & QStyle.StateFlag.State_Selected),
            palette=opt.palette,
            color=self._color,
        )
        font = widget.font() if widget is not None else QFont()
        font_px = (
            self._font_px
            if self._font_px is not None
            else _font_px(font, fallback=13)
        )
        html = parameter_html(
            text,
            symbols=self._symbols,
            color=color,
            font_px=font_px,
            include_single_letter=self._include_single_letter,
        )
        alignment = opt.textAlignment or Qt.AlignmentFlag.AlignCenter
        _paint_rich_html(
            painter,
            html,
            QRectF(opt.rect.adjusted(4, 0, -4, 0)),
            font=font,
            color=color,
            alignment=alignment,
        )


class RichTextHeaderView(QHeaderView):
    """Header view that renders section labels via rich text."""

    def __init__(
        self,
        orientation=Qt.Orientation.Horizontal,
        parent=None,
        *,
        symbols: Mapping[str, str] | None = None,
        color: str = TEXT,
        font_px: int | None = None,
        include_single_letter: bool = True,
    ):
        super().__init__(orientation, parent)
        self._rich_delegate = RichTextHeaderDelegate(
            self,
            symbols=symbols,
            color=color,
            font_px=font_px,
            include_single_letter=include_single_letter,
        )
        self.setItemDelegate(self._rich_delegate)
        self.setDefaultAlignment(Qt.AlignmentFlag.AlignCenter)

    def set_parameter_symbols(self, symbols) -> None:
        self._rich_delegate.set_parameter_symbols(symbols)
        self.viewport().update()

    def sectionSizeFromContents(self, logicalIndex):
        size = super().sectionSizeFromContents(logicalIndex)
        if self.orientation() != Qt.Orientation.Vertical:
            return size
        model = self.model()
        if model is None or logicalIndex < 0:
            return size
        value = model.headerData(
            logicalIndex,
            self.orientation(),
            Qt.ItemDataRole.DisplayRole,
        )
        text = "" if value is None else str(value)
        if not text:
            return size
        needed = rich_text_width(
            text,
            symbols=self._rich_delegate._symbols,
            font=self.font(),
            font_px=(
                self._rich_delegate._font_px
                if self._rich_delegate._font_px is not None
                else _font_px(self.font(), fallback=13)
            ),
        )
        # Vertical row titles should be only as wide as the widest rendered
        # title.  Qt's base implementation sizes against the raw ``$...$``
        # text, which is much wider than the math-rendered result.
        size.setWidth(int(math.ceil(float(needed))) + 18)
        return size

    def paintSection(self, painter, rect, logicalIndex):
        if not rect.isValid():
            return
        opt = QStyleOptionHeader()
        self.initStyleOptionForIndex(opt, logicalIndex)
        opt.rect = rect
        if self.isEnabled():
            opt.state |= QStyle.StateFlag.State_Enabled
        else:
            opt.state &= ~QStyle.StateFlag.State_Enabled
        text = ""
        model = self.model()
        if model is not None and logicalIndex >= 0:
            value = model.headerData(
                logicalIndex,
                self.orientation(),
                Qt.ItemDataRole.DisplayRole,
            )
            text = "" if value is None else str(value)
        self._rich_delegate.paint_section(painter, opt, text, self)


class RichTextLineEdit(QLineEdit):
    """Line edit that renders parameter names richly while retaining raw text.

    The widget stores and edits the same plain text as ``QLineEdit``.  When
    unfocused it paints that text through the parameter-aware rich-text
    renderer; focusing it switches to the native editor so cursor movement,
    selection and raw expression editing continue to work normally.
    """

    def __init__(
        self,
        text: str = "",
        parent=None,
        *,
        symbols: Mapping[str, str] | None = None,
        color: str = TEXT,
        font_px: int | None = None,
    ):
        super().__init__(text, parent)
        self._parameter_symbols = parameter_symbols_for(symbols)
        self._rich_color = str(color)
        self._rich_font_px = int(font_px) if font_px is not None else None

    def set_parameter_symbols(self, symbols) -> None:
        self._parameter_symbols = parameter_symbols_for(symbols)
        self.update()

    def _effective_font_px(self) -> int:
        if self._rich_font_px is not None:
            return self._rich_font_px
        return _font_px(self.font(), fallback=13)

    def rendered_html(self, text: str | None = None) -> str:
        source = self.text() if text is None else str(text)
        if not source:
            return ""
        return parameter_html(
            source,
            symbols=self._parameter_symbols,
            color=self._rich_color,
            font_px=self._effective_font_px(),
        )

    def focusInEvent(self, event):
        super().focusInEvent(event)
        self.update()

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        self.update()

    def paintEvent(self, event):
        if (
            self.hasFocus()
            or not self.text()
            or self.echoMode() != QLineEdit.EchoMode.Normal
        ):
            super().paintEvent(event)
            return
        painter = QPainter(self)
        try:
            opt = QStyleOptionFrame()
            self.initStyleOption(opt)
            self.style().drawPrimitive(
                QStyle.PrimitiveElement.PE_PanelLineEdit,
                opt,
                painter,
                self,
            )
            rect = self.style().subElementRect(
                QStyle.SubElement.SE_LineEditContents, opt, self
            )
            alignment = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            if self.alignment() & Qt.AlignmentFlag.AlignRight:
                alignment = (
                    Qt.AlignmentFlag.AlignRight
                    | Qt.AlignmentFlag.AlignVCenter
                )
            elif self.alignment() & Qt.AlignmentFlag.AlignHCenter:
                alignment = (
                    Qt.AlignmentFlag.AlignHCenter
                    | Qt.AlignmentFlag.AlignVCenter
                )
            _paint_rich_html(
                painter,
                self.rendered_html(),
                QRectF(rect.adjusted(2, 0, -2, 0)),
                font=self.font(),
                color=self._rich_color,
                alignment=alignment,
            )
        finally:
            painter.end()


class RichTextComboBox(NoWheelComboBox):
    """No-wheel combo box painting its closed value and items richly.

    Item text/data stay raw for existing code and tests; only painting uses
    parameter-aware HTML conversion.
    """

    def __init__(
        self,
        parent=None,
        *,
        symbols: Mapping[str, str] | None = None,
        color: str = TEXT,
        font_px: int | None = None,
    ):
        super().__init__(parent)
        self._parameter_symbols = parameter_symbols_for(symbols)
        self._rich_color = str(color)
        self._rich_font_px = int(font_px) if font_px is not None else None
        self._rich_delegate = RichTextItemDelegate(
            self,
            symbols=self._parameter_symbols,
            color=self._rich_color,
            font_px=self._rich_font_px,
        )
        self.setItemDelegate(self._rich_delegate)

    def set_parameter_symbols(self, symbols) -> None:
        self._parameter_symbols = parameter_symbols_for(symbols)
        self._rich_delegate.set_parameter_symbols(self._parameter_symbols)
        self.update()

    def _effective_font_px(self) -> int:
        if self._rich_font_px is not None:
            return self._rich_font_px
        return _font_px(self.font(), fallback=13)

    def paintEvent(self, event):
        if self.isEditable():
            super().paintEvent(event)
            return
        painter = QStylePainter(self)
        try:
            opt = QStyleOptionComboBox()
            self.initStyleOption(opt)
            opt.currentText = ""
            painter.drawComplexControl(
                QStyle.ComplexControl.CC_ComboBox, opt
            )
            text = self.currentText()
            if not text:
                return
            color = _display_color(
                enabled=self.isEnabled(),
                palette=self.palette(),
                color=self._rich_color,
            )
            html = parameter_html(
                text,
                symbols=self._parameter_symbols,
                color=color,
                font_px=self._effective_font_px(),
            )
            field_rect = self.style().subControlRect(
                QStyle.ComplexControl.CC_ComboBox,
                opt,
                QStyle.SubControl.SC_ComboBoxEditField,
                self,
            )
            _paint_rich_html(
                painter,
                html,
                QRectF(field_rect.adjusted(2, 1, -2, -1)),
                font=self.font(),
                color=color,
                alignment=Qt.AlignmentFlag.AlignLeft
                | Qt.AlignmentFlag.AlignVCenter,
            )
        finally:
            painter.end()


class TraceLegendSample(ItemSample):
    """Legend swatch drawn from the same style options as the actual trace.

    PyQtGraph's default :class:`ItemSample` reads symbol style from the child
    ``scatter.opts``. Before a curve has received data, that child still holds
    its default purple brush even though the ``PlotDataItem`` itself is already
    configured with the real trace colour. Reading the item's own options here
    keeps the legend representation identical to the rendered trace.
    """

    def paint(self, painter, *args):
        item = self.item
        opts = getattr(item, "opts", {}) or {}
        if opts.get("antialias"):
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not item.isVisible():
            super().paint(painter, *args)
            return

        if not isinstance(item, pg.ScatterPlotItem):
            pen = opts.get("pen")
            if pen is not None:
                painter.setPen(pg.mkPen(pen))
                painter.drawLine(0, 11, 20, 11)
            if (
                opts.get("fillLevel", None) is not None
                and opts.get("fillBrush", None) is not None
            ):
                painter.setBrush(pg.mkBrush(opts["fillBrush"]))
                painter.setPen(pg.mkPen(opts["pen"]))
                painter.drawPolygon(QPolygonF([
                    QPointF(2, 18), QPointF(18, 2), QPointF(18, 18),
                ]))
            symbol = opts.get("symbol")
            if symbol is not None:
                size = opts.get("symbolSize", 10)
                symbol_pen = opts.get("symbolPen", opts.get("pen"))
                symbol_brush = opts.get("symbolBrush", opts.get("pen"))
                painter.save()
                try:
                    painter.translate(10, 10)
                    drawSymbol(
                        painter,
                        symbol,
                        size,
                        pg.mkPen(symbol_pen),
                        pg.mkBrush(symbol_brush),
                    )
                finally:
                    painter.restore()
            return

        symbol = opts.get("symbol", "o")
        if symbol is not None:
            painter.save()
            try:
                painter.translate(10, 10)
                drawSymbol(
                    painter,
                    symbol,
                    opts.get("size", 10),
                    pg.mkPen(opts.get("pen")),
                    pg.mkBrush(opts.get("brush")),
                )
            finally:
                painter.restore()


# Historical private name retained for compatibility.
_TraceLegendSample = TraceLegendSample


def rich_label(markdown_text: str, font_px: int = 14,
               color: str = TEXT) -> QLabel:
    label = QLabel()
    label.setTextFormat(Qt.TextFormat.RichText)
    label.setText(md_latex(markdown_text, color=color, font_px=font_px))
    return label


_rich_label = rich_label


def _make_playback_icon(kind: str) -> QIcon:
    size = 32

    def draw(color: str) -> QPixmap:
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(color))
        s = float(size)
        if kind == "play":
            painter.drawPolygon(QPolygonF([
                QPointF(0.31 * s, 0.21 * s),
                QPointF(0.81 * s, 0.50 * s),
                QPointF(0.31 * s, 0.79 * s),
            ]))
        else:
            bar_w = 0.20 * s
            bar_h = 0.58 * s
            top = 0.21 * s
            painter.drawRoundedRect(
                QRectF(0.27 * s, top, bar_w, bar_h), 1.5, 1.5
            )
            painter.drawRoundedRect(
                QRectF(0.53 * s, top, bar_w, bar_h), 1.5, 1.5
            )
        painter.end()
        return pixmap

    icon = QIcon()
    icon.addPixmap(draw(TEXT), QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(draw(DISABLED), QIcon.Mode.Disabled, QIcon.State.Off)
    return icon


def play_icon() -> QIcon:
    return _make_playback_icon("play")


def pause_icon() -> QIcon:
    return _make_playback_icon("pause")


_play_icon = play_icon
_pause_icon = pause_icon


def downsample_xy(x, y, max_points: int = 20000):
    """Return finite, optionally decimated 1D series for display."""
    try:
        x_arr = np.asarray(x, dtype=float).ravel()
        y_arr = np.asarray(y, dtype=float).ravel()
    except (TypeError, ValueError):
        return np.array([], dtype=float), np.array([], dtype=float)
    n = min(x_arr.size, y_arr.size)
    if n == 0:
        return x_arr[:0], y_arr[:0]
    x_arr = x_arr[:n]
    y_arr = y_arr[:n]
    finite = np.isfinite(x_arr) & np.isfinite(y_arr)
    if not finite.all():
        x_arr = x_arr[finite]
        y_arr = y_arr[finite]
        n = x_arr.size
    if n > max_points:
        indices = np.linspace(0, n - 1, max_points).round().astype(int)
        x_arr = x_arr[indices]
        y_arr = y_arr[indices]
    return x_arr, y_arr


_downsample_xy = downsample_xy


def clear_curve(curve):
    """Clear a PlotDataItem and any stale scatter data kept hidden."""
    try:
        curve.setData([], [])
    except Exception:
        pass
    scatter = getattr(curve, "scatter", None)
    if scatter is not None:
        try:
            scatter.setData([], [])
        except Exception:
            pass


_clear_curve = clear_curve


def set_curve_data(curve, x, y, *, color=None, symbol=None):
    x_arr, y_arr = downsample_xy(x, y)
    try:
        log_mode = curve.opts.get("logMode", [False, False])
        x_log, y_log = bool(log_mode[0]), bool(log_mode[1])
    except Exception:
        x_log = y_log = False
    if x_log or y_log:
        mask = np.ones(x_arr.shape, dtype=bool)
        if x_log:
            mask &= x_arr > 0.0
        if y_log:
            mask &= y_arr > 0.0
        x_arr = x_arr[mask]
        y_arr = y_arr[mask]
    if x_arr.size == 0:
        clear_curve(curve)
        return
    kwargs = {"connect": "finite", "symbol": symbol}
    if symbol is not None:
        kwargs.update(symbolBrush=color, symbolPen=color)
    curve.setData(x_arr, y_arr, **kwargs)


_set_curve_data = set_curve_data


def refresh_legend_samples(*legends):
    """Repaint legend swatches after trace data or styling changes."""
    for legend in legends:
        for sample, _label in getattr(legend, "items", []):
            try:
                sample.update()
            except Exception:
                pass


_refresh_legend_samples = refresh_legend_samples


class PlotTextCache:
    """Avoid repeated Markdown-to-HTML rendering for unchanged plot text."""

    def __init__(self):
        self._titles = {}
        self._axis_labels = {}

    def set_title(self, plot, markdown_text: str, font_px: int = 15,
                  color: str = TEXT):
        key = id(plot)
        state = (markdown_text, font_px, color)
        if self._titles.get(key) == state:
            return
        self._titles[key] = state
        if markdown_text:
            plot.setTitle(md_latex(
                markdown_text, color=color, font_px=font_px
            ))
        else:
            plot.setTitle("")

    def set_axis_label(self, plot, axis: str, markdown_text: str,
                       font_px: int = 14, color: str = TEXT):
        key = (id(plot), axis)
        state = (markdown_text, font_px, color)
        if self._axis_labels.get(key) == state:
            return
        self._axis_labels[key] = state
        if markdown_text:
            plot.setLabel(
                axis, md_latex(markdown_text, color=color, font_px=font_px)
            )
        else:
            plot.setLabel(axis, "")
