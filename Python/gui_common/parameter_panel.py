"""Scrollable parameter panel generated from ParamSpec definitions."""

import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from model_api.schema import (
    ChoiceParamSpec,
    ParamSpec,
    ParameterSchema,
    TimeGridLink,
    infer_schema,
)
from .collapsible import CollapsibleGroupBox
from .markdown_math import md_latex
from .theme import TEXT
from .ui import NoWheelComboBox, rich_text_width


LABEL_WIDTH = 168
LABEL_WRAP_WIDTH = 188
EDITOR_WIDTH = 80
ROW_HEIGHT = 22
SLIDER_WIDTH = 100

COMPACT_LABEL_WIDTH = 158
COMPACT_LABEL_WRAP_WIDTH = 180
COMPACT_EDITOR_WIDTH = 68
COMPACT_ROW_HEIGHT = 20
COMPACT_SLIDER_WIDTH = 112


def format_value(value: float) -> str:
    if value == 0:
        return "0"
    return f"{value:.5g}"


class ParameterPanel(QWidget):
    valueChanged = Signal(dict)

    def __init__(self, schema=None, parent=None, *, widget_factories=None,
                 compact=False, collapsible_groups=False,
                 value_formatter=None):
        super().__init__(parent)
        if schema is None:
            schema = ParameterSchema()
        elif not isinstance(schema, ParameterSchema):
            schema = infer_schema(schema)
        self.schema = schema
        self.specs = list(schema.specs)
        self._spec_by_key = {spec.key: spec for spec in self.specs}
        self._widget_factories = dict(widget_factories or {})
        self._links = list(schema.links)
        self._compact = bool(compact)
        self._collapsible_groups = bool(collapsible_groups)
        self._value_formatter = value_formatter or format_value
        self._custom_formatter = value_formatter is not None
        label_width = (
            COMPACT_LABEL_WIDTH if self._compact else LABEL_WIDTH
        )
        label_wrap_width = (
            COMPACT_LABEL_WRAP_WIDTH
            if self._compact else LABEL_WRAP_WIDTH
        )
        self._editor_width = (
            COMPACT_EDITOR_WIDTH if self._compact else EDITOR_WIDTH
        )
        self._slider_width = (
            COMPACT_SLIDER_WIDTH if self._compact else SLIDER_WIDTH
        )
        self._row_height = (
            COMPACT_ROW_HEIGHT if self._compact else ROW_HEIGHT
        )
        self._label_font_px = 12 if self._compact else 14
        for spec in self.specs:
            measured = rich_text_width(
                spec.label, font_px=self._label_font_px
            )
            measured_width = int(math.ceil(float(measured))) + 6
            label_width = max(
                label_width,
                min(measured_width, label_wrap_width),
            )
        self._label_width = label_width
        self._rows = {}
        self._values = {}
        self._group_boxes = {}
        self._group_layouts = {}
        self._building = True
        self._build_ui()
        self._building = False

    def register_widget_factory(self, kind: str, factory):
        """Register a factory for a named custom control kind."""
        self._widget_factories[str(kind)] = factory

    def _format_display_value(self, value, spec=None) -> str:
        if (
            self._custom_formatter
            and spec is not None
            and getattr(spec, "integer", False)
        ):
            try:
                number = float(value)
                if math.isfinite(number):
                    return str(int(round(number)))
            except (TypeError, ValueError):
                pass
        return self._value_formatter(value)

    # ---- Coordinate mapping ------------------------------------------------
    @staticmethod
    def _ticks(spec: ParamSpec | None = None) -> int:
        # Linear integer slider spans (e.g. N in [2, 10000]) get one tick per
        # integer so every integer value is directly selectable.
        if (
            spec is not None
            and spec.integer
            and not spec.log
            and not spec.periodic
        ):
            return max(1, int(round(spec.hi - spec.lo)))
        return 5000

    @staticmethod
    def _wrap_display(spec: ParamSpec, display: float) -> float:
        if not spec.periodic:
            return display
        span = spec.hi - spec.lo
        wrapped = (display - spec.lo) % span + spec.lo
        if wrapped >= spec.hi - 1e-12:
            wrapped = spec.lo
        return wrapped

    def _value_to_tick(self, spec: ParamSpec, value: float) -> int:
        """Map an actual physical value to slider tick coordinates."""
        ticks = self._ticks(spec)
        display = value / spec.display_scale
        if spec.periodic:
            display = self._wrap_display(spec, display)
            frac = (display - spec.lo) / (spec.hi - spec.lo)
            tick = int(round(frac * ticks))
            return max(0, min(ticks - 1, tick))
        if spec.log:
            if display <= 0.0:
                if spec.allow_zero:
                    return 0
                display = spec.lo
            display = min(max(display, spec.lo), spec.hi)
            frac = (math.log(display) - math.log(spec.lo)) / (
                math.log(spec.hi) - math.log(spec.lo)
            )
            frac = max(0.0, min(1.0, frac))
            if spec.allow_zero:
                return int(round(1 + frac * (ticks - 1)))
            return int(round(frac * ticks))
        frac = (display - spec.lo) / (spec.hi - spec.lo)
        return int(round(max(0.0, min(1.0, frac)) * ticks))

    def _tick_to_value(self, spec: ParamSpec, tick: int) -> float:
        """Map slider tick coordinates to an actual physical value."""
        ticks = self._ticks(spec)
        if spec.periodic:
            display = spec.lo + (tick / ticks) * (spec.hi - spec.lo)
            return float(display * spec.display_scale)
        if spec.log:
            if spec.allow_zero and tick <= 0:
                return 0.0
            if spec.allow_zero:
                frac = (tick - 1) / max(1, ticks - 1)
            else:
                frac = tick / ticks
            frac = max(0.0, min(1.0, frac))
            display = math.exp(
                math.log(spec.lo)
                + frac * (math.log(spec.hi) - math.log(spec.lo))
            )
            actual = display * spec.display_scale
            if spec.integer:
                lo_i = int(round(spec.lo * spec.display_scale))
                hi_i = int(round(spec.hi * spec.display_scale))
                return int(round(min(max(actual, lo_i), hi_i)))
            return float(actual)
        display = spec.lo + (tick / ticks) * (spec.hi - spec.lo)
        display = min(max(display, spec.lo), spec.hi)
        actual = display * spec.display_scale
        if spec.integer:
            return int(round(actual))
        return float(actual)

    def _coerce_input(self, spec: ParamSpec, raw_display: float) -> float:
        """Clamp a typed display value and convert it to the physical value."""
        if spec.periodic:
            display = self._wrap_display(spec, raw_display)
            return float(display * spec.display_scale)
        if spec.log:
            if raw_display <= 0.0:
                if spec.allow_zero:
                    return 0.0
                raw_display = spec.lo
            display = min(max(raw_display, spec.lo), spec.hi)
        else:
            display = min(max(raw_display, spec.lo), spec.hi)
        if spec.integer:
            return float(int(round(display)))
        return float(display * spec.display_scale)

    # ---- UI construction ---------------------------------------------------
    def _build_ui(self):
        root = QVBoxLayout(self)
        if self._compact:
            root.setContentsMargins(1, 1, 1, 1)
            root.setSpacing(3)
        else:
            root.setContentsMargins(4, 4, 4, 4)
            root.setSpacing(6)

        for group in self.schema.groups:
            if self._collapsible_groups:
                box = CollapsibleGroupBox(group.label)
                outer_layout = box.layout()
                if self._compact:
                    outer_layout.setContentsMargins(1, 2, 1, 1)
                else:
                    outer_layout.setContentsMargins(2, 4, 2, 3)
                outer_layout.setSpacing(2 if self._compact else 3)
                layout = box.content_layout()
                layout.setContentsMargins(0, 0, 0, 0)
                layout.setSpacing(2 if self._compact else 3)
            else:
                box = QGroupBox(group.label)
                layout = QVBoxLayout(box)
                if self._compact:
                    layout.setContentsMargins(1, 4, 1, 1)
                    layout.setSpacing(2)
                else:
                    layout.setContentsMargins(2, 8, 2, 3)
                    layout.setSpacing(3)
            root.addWidget(box)
            self._group_boxes[group.key] = box
            self._group_layouts[group.key] = layout

        for spec in self.specs:
            row = self._create_row(spec)
            self._group_layouts[spec.group].addWidget(row)

        root.addStretch(1)

    def _create_row(self, spec) -> QWidget:
        if isinstance(spec, ChoiceParamSpec):
            return self._create_choice_row(spec)
        return self._create_numeric_row(spec)

    def _create_label(self, spec, *, expanding=False) -> QLabel:
        label = QLabel()
        label.setTextFormat(Qt.TextFormat.RichText)
        label.setText(md_latex(
            spec.label, color=TEXT, font_px=self._label_font_px
        ))
        label.setWordWrap(True)
        if expanding:
            label.setMinimumWidth(self._label_width)
            label.setSizePolicy(
                QSizePolicy.Policy.Expanding,
                QSizePolicy.Policy.Preferred,
            )
        else:
            label.setFixedWidth(self._label_width)
            label.setSizePolicy(
                QSizePolicy.Policy.Fixed,
                QSizePolicy.Policy.Preferred,
            )
        label.setMinimumHeight(self._row_height)
        label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        if self._compact:
            label.setStyleSheet("font-size: 12px;")
        return label

    def preferred_width(self) -> int:
        """Minimum panel width that keeps every parameter row unclipped."""
        return max(
            int(self.sizeHint().width()),
            int(self.minimumSizeHint().width()),
        )

    def _create_choice_row(self, spec: ChoiceParamSpec) -> QWidget:
        frame = QFrame()
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3 if self._compact else 4)

        label = self._create_label(spec)
        tooltip = spec.tooltip or f"**`{spec.key}`**"
        label.setToolTip(md_latex(tooltip, color=TEXT, font_px=13))
        layout.addWidget(label)

        combo = NoWheelComboBox()
        combo.addItems(list(spec.choices))
        combo.setCurrentText(spec.default)
        combo.setToolTip(md_latex(tooltip, color=TEXT, font_px=13))
        combo.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        layout.addWidget(combo, 1, Qt.AlignmentFlag.AlignVCenter)

        self._values[spec.key] = spec.default
        self._rows[spec.key] = {
            "spec": spec,
            "combo": combo,
            "frame": frame,
            "choice": True,
        }
        combo.currentTextChanged.connect(
            lambda text, key=spec.key: self._on_choice_changed(key, text)
        )
        return frame

    def _create_numeric_row(self, spec: ParamSpec) -> QWidget:
        frame = QFrame()
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3 if self._compact else 4)

        label = self._create_label(spec, expanding=True)
        if spec.periodic:
            range_text = (
                f"[{self._format_display_value(spec.lo, spec)}, "
                f"{self._format_display_value(spec.hi, spec)})"
            )
        elif spec.log and spec.allow_zero:
            range_text = "[0 or {lo}, {hi}]".format(
                lo=self._format_display_value(spec.lo, spec),
                hi=self._format_display_value(spec.hi, spec),
            )
        else:
            range_text = (
                f"[{self._format_display_value(spec.lo, spec)}, "
                f"{self._format_display_value(spec.hi, spec)}]"
            )
        tooltip = f"**`{spec.key}`** — range {range_text}"
        if spec.log:
            tooltip += " (log scale"
            if spec.integer:
                tooltip += ", integer"
            tooltip += ")"
        elif spec.integer:
            tooltip += " (integer)"
        if spec.display_scale != 1.0:
            scale_text = (
                self._format_display_value(spec.display_scale)
                if self._custom_formatter else f"{spec.display_scale:g}"
            )
            tooltip += (
                r"; displayed in units of $\times$"
                + scale_text
                + r" (actual value = shown $\times$ "
                + scale_text + ")"
            )
        if spec.dial:
            tooltip += "; drag on the circle to set the flow direction"
        label.setToolTip(md_latex(tooltip, color=TEXT, font_px=13))
        layout.addWidget(label, 1)

        ticks = self._ticks(spec)
        if spec.dial:
            factory = self._widget_factories.get("dial")
            if factory is None:
                raise ValueError(
                    f"No dial widget factory registered for dial parameter "
                    f"{spec.key!r}"
                )
            control = factory()
            control.setRange(0, ticks - 1)
            control.setValue(self._value_to_tick(spec, spec.default))
            layout.addWidget(control, 0, Qt.AlignmentFlag.AlignCenter)
        else:
            control = QSlider(Qt.Orientation.Horizontal)
            control.setRange(0, ticks)
            control.setSingleStep(1)
            control.setPageStep(max(1, ticks // 100))
            control.setValue(self._value_to_tick(spec, spec.default))
            control.setFixedWidth(self._slider_width)
            layout.addWidget(
                control, 0, Qt.AlignmentFlag.AlignVCenter
            )

        control.setToolTip(md_latex(tooltip, color=TEXT, font_px=13))

        editor = QLineEdit()
        editor.setFixedWidth(self._editor_width)
        editor.setAlignment(Qt.AlignmentFlag.AlignRight)
        display_text = self._format_display_value(
            spec.default / spec.display_scale, spec
        )
        editor.setText(display_text)
        scale_text = (
            self._format_display_value(spec.display_scale)
            if self._custom_formatter else f"{spec.display_scale:g}"
        )
        editor.setToolTip(md_latex(
            "Type a value and press **Enter**"
            + (r" (shown in units of $\times$" + scale_text + ")"
               if spec.display_scale != 1.0 else ""),
            color=TEXT,
            font_px=13,
        ))
        layout.addWidget(editor, 0, Qt.AlignmentFlag.AlignVCenter)

        self._values[spec.key] = spec.default
        self._rows[spec.key] = {
            "spec": spec,
            "slider": control,
            "editor": editor,
            "display_text": display_text,
            "frame": frame,
        }

        control.valueChanged.connect(
            lambda tick, key=spec.key: self._on_slider(key, tick)
        )
        editor.editingFinished.connect(
            lambda key=spec.key: self._on_editor(key)
        )
        return frame

    def insert_group_widget(self, group_name: str, widget: QWidget,
                            after_key: str | None = None,
                            index: int | None = None):
        """Insert an extra widget into a named parameter group box."""
        layout = self._group_layouts.get(group_name)
        if layout is None:
            raise KeyError(f"Unknown parameter group: {group_name}")
        if after_key is not None and after_key in self._rows:
            target = self._rows[after_key]["frame"]
            for pos in range(layout.count()):
                if layout.itemAt(pos).widget() is target:
                    layout.insertWidget(pos + 1, widget)
                    return
        if index is None:
            index = layout.count()
        layout.insertWidget(max(0, min(int(index), layout.count())), widget)

    def group_box(self, group_name: str):
        return self._group_boxes.get(group_name)

    def group_layout(self, group_name: str):
        return self._group_layouts.get(group_name)

    # ---- Event handlers ----------------------------------------------------
    def _editor_text(self, spec: ParamSpec, value: float) -> str:
        return self._format_display_value(value / spec.display_scale, spec)

    def _set_row_value(self, key: str, value, update_slider: bool = True):
        """Update stored value and widget display without emitting signals."""
        row = self._rows[key]
        spec = row["spec"]
        if isinstance(spec, ChoiceParamSpec):
            value = str(value)
            self._values[key] = value
            row["combo"].blockSignals(True)
            row["combo"].setCurrentText(value)
            row["combo"].blockSignals(False)
            return
        self._values[key] = value
        display_text = self._editor_text(spec, value)
        row["editor"].setText(display_text)
        row["display_text"] = display_text
        if update_slider:
            tick = self._value_to_tick(spec, value)
            row["slider"].blockSignals(True)
            row["slider"].setValue(tick)
            row["slider"].blockSignals(False)

    def _on_choice_changed(self, key: str, text: str):
        row = self._rows[key]
        if text not in row["spec"].choices:
            return
        self._values[key] = text
        self._emit_if_ready()

    def _on_slider(self, key: str, tick: int):
        row = self._rows[key]
        spec = row["spec"]
        value = self._tick_to_value(spec, tick)
        self._set_row_value(key, value, update_slider=False)
        self._apply_links(key)
        self._emit_if_ready()

    def _on_editor(self, key: str):
        row = self._rows[key]
        spec = row["spec"]
        text = row["editor"].text().strip()
        # A rounded display must not overwrite the full-precision stored value
        # when the field merely loses focus without an actual edit.
        if text == row.get("display_text"):
            return
        try:
            raw_display = float(text)
            if not math.isfinite(raw_display):
                raise ValueError
        except ValueError:
            row["editor"].setText(self._editor_text(spec, self._values[key]))
            row["display_text"] = row["editor"].text()
            return

        value = self._coerce_input(spec, raw_display)
        self._set_row_value(key, value, update_slider=True)
        self._apply_links(key)
        self._emit_if_ready()

    def _apply_links(self, changed_key: str):
        """Invoke schema-provided value links affected by one edited key."""
        seen = set()
        for link in self._links:
            if changed_key not in link.keys or id(link) in seen:
                continue
            seen.add(id(link))
            link.changed(self, changed_key)

    def _apply_links_for_touched(self, touched_keys):
        """Apply links after a bulk update, preserving display order semantics."""
        touched = set(touched_keys)
        for link in self._links:
            link_touched = [key for key in link.keys if key in touched]
            if not link_touched:
                continue
            # Interactive widgets pass the actual edited key. For a bulk update
            # containing several grid keys, use the first non-trailing key so
            # computed fields are refreshed from their authoritative inputs.
            primary = [
                key for key in link.keys
                if key in touched and key != getattr(link, "computed_key", None)
            ]
            if primary:
                changed_key = link.keys[0]
            else:
                changed_key = link_touched[0]
            link.changed(self, changed_key)

    def _emit_if_ready(self):
        if not self._building:
            self.valueChanged.emit(self.values())

    def _coerce_physical(self, spec: ParamSpec, raw_value):
        """Clamp/coerce a physical-unit value to a valid value for ``spec``."""
        try:
            raw = float(raw_value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(raw):
            return None
        if spec.periodic:
            display = self._wrap_display(spec, raw / spec.display_scale)
            return float(display * spec.display_scale)
        display_raw = raw / spec.display_scale
        if spec.log:
            if display_raw <= 0.0:
                if spec.allow_zero:
                    return 0.0
                display_raw = spec.lo
            display = min(max(display_raw, spec.lo), spec.hi)
        else:
            display = min(max(display_raw, spec.lo), spec.hi)
        if spec.integer:
            return float(int(round(display)))
        return float(display * spec.display_scale)

    # ---- Public API --------------------------------------------------------
    def values(self) -> dict:
        return dict(self._values)

    def value(self, key: str):
        return self._values.get(key)

    def slider(self, key: str):
        """Return the slider/dial widget for a parameter key, if present."""
        row = self._rows.get(key)
        return None if row is None else row["slider"]

    def set_choices(self, key: str, choices, value=None, emit: bool = False):
        """Replace the options of a choice row, keeping its stored value."""
        row = self._rows.get(key)
        if row is None or not row.get("choice"):
            raise KeyError(f"Unknown choice parameter: {key}")
        options = tuple(str(choice) for choice in choices)
        if not options:
            raise ValueError(f"No choices supplied for {key!r}")
        spec = row["spec"]
        if value is None:
            value = self._values.get(key)
        if value not in options:
            value = spec.default if spec.default in options else options[0]
        new_spec = ChoiceParamSpec(
            spec.key,
            spec.group,
            spec.label,
            options,
            spec.default,
            spec.tooltip,
        )
        row["spec"] = new_spec
        self._spec_by_key[key] = new_spec
        self.specs = [
            new_spec if item.key == key else item for item in self.specs
        ]
        combo = row["combo"]
        combo.blockSignals(True)
        try:
            combo.clear()
            combo.addItems(list(options))
            combo.setCurrentText(str(value))
        finally:
            combo.blockSignals(False)
        self._values[key] = str(value)
        if emit:
            self.valueChanged.emit(self.values())

    def set_choice_tooltip(self, key: str, markdown_text: str):
        row = self._rows.get(key)
        if row is None or not row.get("choice"):
            return
        rendered = md_latex(str(markdown_text), color=TEXT, font_px=13)
        row["combo"].setToolTip(rendered)
        frame = row["frame"]
        layout = frame.layout()
        if layout is not None and layout.count() > 0:
            widget = layout.itemAt(0).widget()
            if widget is not None:
                widget.setToolTip(rendered)

    def set_values(self, values: dict, emit: bool = True):
        """Apply physical-unit values to matching rows without firing each row.

        Unknown keys and non-numeric values are ignored. Linked simulation
        parameters are re-derived after the update.
        """
        if not values:
            return
        touched = []
        self._building = True
        try:
            for key, raw in values.items():
                if key not in self._rows:
                    continue
                spec = self._rows[key]["spec"]
                if isinstance(spec, ChoiceParamSpec):
                    if isinstance(raw, str) and raw in spec.choices:
                        self._set_row_value(key, raw)
                    continue
                if isinstance(raw, (list, tuple, dict, bool)):
                    continue
                coerced = self._coerce_physical(spec, raw)
                if coerced is None:
                    continue
                self._set_row_value(key, coerced)
                touched.append(key)
            self._apply_links_for_touched(touched)
        finally:
            self._building = False
        if emit:
            self.valueChanged.emit(self.values())

    def set_row_visible(self, key: str, visible: bool):
        row = self._rows.get(key)
        if row is not None:
            row["frame"].setVisible(bool(visible))

    def set_keys_visible(self, keys, visible: bool):
        for key in keys:
            self.set_row_visible(key, visible)

    def set_row_enabled(self, key: str, enabled: bool):
        row = self._rows.get(key)
        if row is not None:
            # Disabling the frame also greys out/blurs both slider and editor.
            row["frame"].setEnabled(bool(enabled))

    def set_keys_enabled(self, keys, enabled: bool):
        for key in keys:
            self.set_row_enabled(key, enabled)

    def reset(self):
        self._building = True
        try:
            for key, spec in self._spec_by_key.items():
                if isinstance(spec, ChoiceParamSpec):
                    value = (
                        spec.default
                        if spec.default in spec.choices
                        else spec.choices[0]
                    )
                    self._set_row_value(key, value)
                else:
                    self._set_row_value(key, spec.default)
            for link in self._links:
                if all(key in self._spec_by_key for key in link.keys):
                    reset_key = getattr(link, "reset_key", link.keys[0])
                    link.changed(self, reset_key)
        finally:
            self._building = False
        self.valueChanged.emit(self.values())
