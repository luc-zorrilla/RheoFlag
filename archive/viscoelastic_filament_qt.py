#!/usr/bin/env python3
"""Qt GUI for live simulation of a viscoelastic filament."""

import sys

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas

from ViscoElasticFilament_Models import (
    ViscoElasticFilament_FlowParams_ScalarBending,
    ProximalBend,
    CreateFlowField,
)


class FilamentSimulatorGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Viscoelastic Filament Simulator")
        self.resize(1200, 800)

        self.int_params = {
            "N": 10,
            "Sp4": 1.0,
            "k0": 1.0,
            "bool_EI": True,
            "Beta": 0.1,
            "tau_b": 0.1,
            "tau_s": 0.01,
            "gamma": 2.0,
            "n_L": [0, 0],
            "m_L": 0.0,
            "X_0": ProximalBend(10),
        }
        self.ext_params = {
            "Lambdas": None,
            "Zetas": None,
            "A": 0.0,
            "w0": 0.0,
            "psi": 0.0,
        }

        self.sim_params = {
            "T_span": [0.0, 10.0],
            "T_eval": np.linspace(0.0, 10.0, 101),
            "T_sim_max": 30,
            "method": "RK45",
        }

        self.is_running = False
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_simulation)

        self.int_sliders = {}
        self.ext_sliders = {}
        self.sim_sliders = {}

        self.create_ui()
        self.initialize_plot()
        self.update_simulation()

    def create_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QVBoxLayout(main_widget)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)

        control_panel = QGroupBox("Controls")
        control_layout = QHBoxLayout(control_panel)

        button_layout = QVBoxLayout()
        self.run_button = QPushButton("Run Simulation")
        self.run_button.clicked.connect(self.toggle_simulation)
        self.reset_button = QPushButton("Reset")
        self.reset_button.clicked.connect(self.reset_simulation)
        button_layout.addWidget(self.run_button)
        button_layout.addWidget(self.reset_button)
        button_layout.addStretch()
        control_layout.addLayout(button_layout)

        # Keep this name distinct from the individual slider-row widgets.
        param_scroll = QScrollArea()
        param_scroll.setWidgetResizable(True)
        param_container = QWidget()
        param_layout = QVBoxLayout(param_container)

        int_group = QGroupBox("Internal Parameters")
        int_layout = QVBoxLayout(int_group)
        int_params_config = {
            "N": {
                "min": 5, "max": 30, "label": "Number of Segments",
                "default": 10, "step": 1,
            },
            "Sp4": {
                "min": 0.1, "max": 10.0, "label": "Hydrodynamic Timescale",
                "default": 1.0, "step": 0.1,
            },
            "k0": {
                "min": 0.1, "max": 10.0, "label": "Elasticity Timescale",
                "default": 1.0, "step": 0.1,
            },
            "Beta": {
                "min": 0.0, "max": 1.0, "label": "Shear Dissipation",
                "default": 0.1, "step": 0.01,
            },
            "tau_b": {
                "min": 0.0, "max": 1.0, "label": "Bending Viscosity",
                "default": 0.1, "step": 0.01,
            },
            "tau_s": {
                "min": 0.0, "max": 1.0, "label": "Shear Viscosity",
                "default": 0.01, "step": 0.01,
            },
            "gamma": {
                "min": 0.1, "max": 10.0, "label": "Drag Ratio",
                "default": 2.0, "step": 0.1,
            },
        }
        for name, config in int_params_config.items():
            int_layout.addWidget(
                self.create_slider_widget(name, config, self.int_sliders)
            )
        param_layout.addWidget(int_group)

        ext_group = QGroupBox("External Parameters")
        ext_layout = QVBoxLayout(ext_group)
        ext_params_config = {
            "A": {
                "min": 0.0, "max": 5.0, "label": "Flow Amplitude",
                "default": 0.0, "step": 0.1,
            },
            "w0": {
                "min": 0.0, "max": 5.0, "label": "Flow Frequency",
                "default": 0.0, "step": 0.1,
            },
            "psi": {
                "min": -np.pi, "max": np.pi, "label": "Flow Angle (rad)",
                "default": 0.0, "step": 0.1,
            },
        }
        for name, config in ext_params_config.items():
            ext_layout.addWidget(
                self.create_slider_widget(name, config, self.ext_sliders)
            )
        param_layout.addWidget(ext_group)

        sim_group = QGroupBox("Simulation Parameters")
        sim_layout = QVBoxLayout(sim_group)
        sim_params_config = {
            "T_min": {
                "min": 0.0, "max": 20.0, "label": "Start Time",
                "default": 0.0, "step": 0.1,
            },
            "T_max": {
                "min": 0.0, "max": 50.0, "label": "End Time",
                "default": 10.0, "step": 0.1,
            },
            "dT": {
                "min": 0.01, "max": 2.0, "label": "Time Step",
                "default": 0.1, "step": 0.01,
            },
        }
        for name, config in sim_params_config.items():
            sim_layout.addWidget(
                self.create_slider_widget(name, config, self.sim_sliders)
            )
        param_layout.addWidget(sim_group)
        param_layout.addStretch()

        param_scroll.setWidget(param_container)
        control_layout.addWidget(param_scroll, 1)
        main_layout.addWidget(control_panel)

        plot_group = QGroupBox("Filament Shape")
        plot_layout = QVBoxLayout(plot_group)
        self.fig, self.ax = plt.subplots(figsize=(10, 6))
        self.canvas = FigureCanvas(self.fig)
        plot_layout.addWidget(self.canvas)
        main_layout.addWidget(plot_group, 1)

        self.status_label = QLabel("Ready")
        self.status_label.setStyleSheet(
            "QLabel { background-color: lightgray; padding: 5px; }"
        )
        main_layout.addWidget(self.status_label)

    def create_slider_widget(self, param_name, config, slider_dict):
        """Create a slider row; slider values count steps from the minimum."""
        row = QFrame()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)

        label = QLabel(f"{config['label']}:")
        label.setFixedWidth(150)
        layout.addWidget(label)

        step = float(config["step"])
        minimum = int(round((config["min"] / step)))
        maximum = int(round((config["max"] / step)))
        initial = int(round((config["default"] / step)))

        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(minimum, maximum)
        slider.setSingleStep(1)
        slider.setPageStep(max(1, int(round(0.1 / step))))
        slider.setValue(initial)
        layout.addWidget(slider, 1)

        value_label = QLabel()
        value_label.setFixedWidth(80)
        layout.addWidget(value_label)

        slider_dict[param_name] = (slider, value_label, config)
        slider.valueChanged.connect(
            lambda tick, name=param_name, cfg=config:
                self.update_parameter(name, tick, cfg)
        )

        self._set_value_label(value_label, initial * step)
        return row

    @staticmethod
    def _set_value_label(label, value):
        label.setText(f"{value:.2f}")

    def update_parameter(self, param_name, slider_tick, config):
        value = float(slider_tick) * float(config["step"])
        if param_name == "N":
            value = int(round(value))

        if param_name in self.int_params:
            self.int_params[param_name] = value
            if param_name == "N":
                self.int_params["X_0"] = ProximalBend(value)
        elif param_name in self.ext_params:
            self.ext_params[param_name] = value
        elif param_name == "T_min":
            self.sim_params["T_span"][0] = value
        elif param_name == "T_max":
            self.sim_params["T_span"][1] = value
        elif param_name == "dT":
            self._update_time_samples(value)

        slider_dict = (
            self.int_sliders if param_name in self.int_sliders
            else self.ext_sliders if param_name in self.ext_sliders
            else self.sim_sliders
        )
        self._set_value_label(slider_dict[param_name][1], value)

        # Keep the requested interval valid if the user moves an endpoint past
        # the other endpoint.
        t_min, t_max = self.sim_params["T_span"]
        if t_max <= t_min:
            self.status_label.setText("End time must be greater than start time")
            return

        self._update_time_samples(
            self.sim_sliders["dT"][0].value()
            * float(self.sim_sliders["dT"][2]["step"])
        )
        self.update_simulation()

    def _update_time_samples(self, dt):
        t_min, t_max = self.sim_params["T_span"]
        if dt > 0 and t_max > t_min:
            self.sim_params["T_eval"] = np.arange(
                t_min, t_max + 0.5 * dt, dt
            )

    def toggle_simulation(self):
        if self.is_running:
            self.timer.stop()
            self.run_button.setText("Run Simulation")
            self.status_label.setText("Simulation stopped")
            self.is_running = False
        else:
            self.is_running = True
            self.timer.start(500)
            self.run_button.setText("Stop Simulation")
            self.status_label.setText("Simulation running...")

    def initialize_plot(self):
        self.ax.clear()
        self.ax.set_xlim(-5, 5)
        self.ax.set_ylim(-5, 5)
        self.ax.set_aspect("equal")
        self.ax.grid(True)
        self.ax.set_title("Viscoelastic Filament Shape")
        self.ax.set_xlabel("X position")
        self.ax.set_ylabel("Y position")
        self.canvas.draw()

    def update_simulation(self):
        try:
            t_min, t_max = self.sim_params["T_span"]
            if t_max <= t_min:
                raise ValueError("End time must be greater than start time.")

            n_segments = int(self.int_params["N"])
            self.int_params["X_0"] = ProximalBend(n_segments)

            if self.ext_params["A"] > 0 or self.ext_params["w0"] > 0:
                flow_times = self.sim_params["T_eval"]
                _, flow_field = CreateFlowField(
                    A=self.ext_params["A"],
                    w0=self.ext_params["w0"],
                    psi=self.ext_params["psi"],
                    T_meas=flow_times,
                )
                self.ext_params["InterpFlow"] = flow_field
            else:
                self.ext_params["InterpFlow"] = 0

            self.status_label.setText("Running simulation...")
            QApplication.processEvents()

            model = ViscoElasticFilament_FlowParams_ScalarBending(
                int_params=self.int_params,
                ext_params=self.ext_params,
                sim_params=self.sim_params,
            )
            result = model.simulate_single()
            self.plot_result(result)
            self.status_label.setText("Simulation complete")

        except Exception as exc:
            self.status_label.setText(f"Error: {exc}")
            print(f"Simulation error: {exc}")

    def plot_result(self, result):
        try:
            values = result.get("value") if isinstance(result, dict) else None
            if values is None:
                raise ValueError("Simulation result has no 'value' field.")

            values = np.asarray(values)
            if not np.isfinite(values).all():
                raise ValueError("Simulation returned non-finite values.")

            if values.ndim == 1:
                final_state = values
            elif values.ndim == 2:
                final_state = values[:, -1]
            else:
                raise ValueError(f"Unexpected result shape: {values.shape}")

            if len(final_state) < 2:
                raise ValueError("Final state must contain at least x and y.")

            n_segments = int(self.int_params["N"])
            x_positions = [float(final_state[0])]
            y_positions = [float(final_state[1])]

            for i in range(n_segments):
                if i + 2 < len(final_state):
                    theta = np.sum(final_state[2:i + 3])
                    x_positions.append(x_positions[-1] + np.cos(theta))
                    y_positions.append(y_positions[-1] + np.sin(theta))
                else:
                    x_positions.append(x_positions[-1])
                    y_positions.append(y_positions[-1])

            self.ax.clear()
            self.ax.plot(
                x_positions, y_positions, "b-o",
                linewidth=2, markersize=4,
            )
            self.ax.set_aspect("equal")
            self.ax.grid(True)
            self.ax.set_title("Viscoelastic Filament Shape")
            self.ax.set_xlabel("X position")
            self.ax.set_ylabel("Y position")
            self.ax.relim()
            self.ax.autoscale_view()
            self.canvas.draw_idle()

        except Exception as exc:
            print(f"Plotting error: {exc}")
            self.initialize_plot()

    def reset_simulation(self):
        defaults = {
            "N": 10, "Sp4": 1.0, "k0": 1.0, "Beta": 0.1,
            "tau_b": 0.1, "tau_s": 0.01, "gamma": 2.0,
            "A": 0.0, "w0": 0.0, "psi": 0.0,
            "T_min": 0.0, "T_max": 10.0, "dT": 0.1,
        }

        for name, value in defaults.items():
            slider_dict = (
                self.int_sliders if name in self.int_sliders
                else self.ext_sliders if name in self.ext_sliders
                else self.sim_sliders
            )
            slider, _, config = slider_dict[name]
            slider.setValue(int(round(value / float(config["step"]))))

        self.int_params["X_0"] = ProximalBend(self.int_params["N"])
        self._update_time_samples(0.1)
        self.update_simulation()
        self.status_label.setText("Reset to initial state")

    def closeEvent(self, event):
        self.timer.stop()
        plt.close(self.fig)
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    window = FilamentSimulatorGUI()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
