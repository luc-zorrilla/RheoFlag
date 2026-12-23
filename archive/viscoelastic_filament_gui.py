#!/usr/bin/env python3
"""
Tkinter GUI for live simulation of viscoelastic filament
"""

import tkinter as tk
from tkinter import ttk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from scipy.interpolate import interp1d
import time
from dataclasses import dataclass
import threading
from ViscoElasticFilament_Models import (
    ViscoElasticFilament_FlowParams_ScalarBending, 
    ProximalBend, 
    StraightLine,
    CreateFlowField,
    ViscoElasticFilament_Simulate
)

class FilamentSimulatorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Viscoelastic Filament Simulator")
        self.root.geometry("1200x800")
        
        # Simulation parameters
        self.int_params = {
            'N': 10,  # Number of segments
            'Sp4': 1.0,  # Hydrodynamic timescale
            'k0': 0,  # Elasticity timescale
            'bool_EI': True,  # Enable elasticity
            'Beta': 0,  # Shear dissipation
            'tau_b': 0,  # Bending viscosity (will be converted to taus_b)
            'tau_s': 0,  # Shear viscosity
            'gamma': 2.0,  # Drag ratio
            'n_L': [0, 0],  # Tip force
            'm_L': 0.0,  # Tip moment
            'X_0': StraightLine(10)  # Initial configuration
        }
        
        self.ext_params = {
            'Lambdas': None,  # Force at nodes
            'Zetas': None,  # Torque at nodes
            'A': 1e-6,  # Flow amplitude
            'w0': 0.0,  # Flow frequency
            'psi': np.pi/2,  # Flow angle
        }
        
        self.sim_params = {
            'T_span': [0, 1e6],  # Time span
            'T_eval': np.linspace(0, 1e6, 1),  # Time evaluation points
            'T_sim_max': 360,  # Maximum simulation time
            'method': 'hybr'  # Integration method
        }
        
        # Simulation state
        self.is_running = False
        self.simulation_thread = None
        self.current_result = None
        self.current_time = 0
        
        # Create GUI
        self.create_widgets()
        
        # Initialize plot
        self.initialize_plot()
        
        # Start with a default simulation
        self.update_simulation()
    
    def create_widgets(self):
        # Main frame
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Control frame
        control_frame = ttk.LabelFrame(main_frame, text="Simulation Controls", padding=10)
        control_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Buttons
        button_frame = ttk.Frame(control_frame)
        button_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.start_button = ttk.Button(button_frame, text="Start Simulation", command=self.start_simulation)
        self.start_button.pack(side=tk.LEFT, padx=(0, 5))
        
        self.stop_button = ttk.Button(button_frame, text="Stop Simulation", command=self.stop_simulation, state=tk.DISABLED)
        self.stop_button.pack(side=tk.LEFT, padx=(0, 5))
        
        self.reset_button = ttk.Button(button_frame, text="Reset", command=self.reset_simulation)
        self.reset_button.pack(side=tk.LEFT, padx=(0, 5))
        
        # Parameter frame
        param_frame = ttk.LabelFrame(main_frame, text="Parameters", padding=10)
        param_frame.pack(fill=tk.BOTH, expand=True)
        
        # Create parameter sliders
        self.create_parameter_sliders(param_frame)
        
        # Plot frame
        plot_frame = ttk.LabelFrame(main_frame, text="Filament Shape", padding=10)
        plot_frame.pack(fill=tk.BOTH, expand=True)
        
        # Matplotlib figure
        self.fig, self.ax = plt.subplots(figsize=(10, 6))
        self.canvas = FigureCanvasTkAgg(self.fig, plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Status bar
        self.status_var = tk.StringVar()
        self.status_var.set("Ready")
        status_bar = ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)
    
    def create_parameter_sliders(self, parent):
        # Internal parameters
        int_frame = ttk.LabelFrame(parent, text="Internal Parameters", padding=5)
        int_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.int_sliders = {}
        int_params_config = {
            'N': {'from_': 5, 'to': 30, 'label': 'Number of Segments'},
            'Sp4': {'from_': 0.1, 'to': 10.0, 'label': 'ElastoHydrodynamic Timescale'},
            'k0': {'from_': 0.1, 'to': 10.0, 'label': 'Basal Elasticity'},
            'Beta': {'from_': 0.0, 'to': 1.0, 'label': 'Shear/Bending Elasticity ratio'},
            'tau_b': {'from_': 0.0, 'to': 1.0, 'label': 'Bending Timescale'},
            'tau_s': {'from_': 0.0, 'to': 1.0, 'label': 'Shear Timescale'},
            'gamma': {'from_': 0.1, 'to': 10.0, 'label': 'Anisotropic Drag Ratio'}
        }
        
        for param_name, config in int_params_config.items():
            frame = ttk.Frame(int_frame)
            frame.pack(fill=tk.X, pady=2)
            
            label = ttk.Label(frame, text=config['label'])
            label.pack(side=tk.LEFT, padx=(0, 10))
            
            slider = ttk.Scale(frame, from_=config['from_'], to=config['to'], orient=tk.HORIZONTAL, 
                              command=lambda val, name=param_name: self.update_parameter(name, float(val)))
            slider.pack(side=tk.LEFT, fill=tk.X, expand=True)
            
            value_label = ttk.Label(frame, text=f"{self.int_params[param_name]:.2f}")
            value_label.pack(side=tk.RIGHT, padx=(0, 10))
            
            self.int_sliders[param_name] = (slider, value_label)
        
        # External parameters
        ext_frame = ttk.LabelFrame(parent, text="External Parameters", padding=5)
        ext_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.ext_sliders = {}
        ext_params_config = {
            'A': {'from_': 0.0, 'to': 5.0, 'label': 'Flow Amplitude'},
            'w0': {'from_': 0.0, 'to': 5.0, 'label': 'Flow Frequency'},
            'psi': {'from_': -np.pi, 'to': np.pi, 'label': 'Flow Angle (rad)'}
        }
        
        for param_name, config in ext_params_config.items():
            frame = ttk.Frame(ext_frame)
            frame.pack(fill=tk.X, pady=2)
            
            label = ttk.Label(frame, text=config['label'])
            label.pack(side=tk.LEFT, padx=(0, 10))
            
            slider = ttk.Scale(frame, from_=config['from_'], to=config['to'], orient=tk.HORIZONTAL,
                              command=lambda val, name=param_name: self.update_parameter(name, float(val)))
            slider.pack(side=tk.LEFT, fill=tk.X, expand=True)
            
            value_label = ttk.Label(frame, text=f"{self.ext_params[param_name]:.2f}")
            value_label.pack(side=tk.RIGHT, padx=(0, 10))
            
            self.ext_sliders[param_name] = (slider, value_label)
        
        # Simulation parameters
        sim_frame = ttk.LabelFrame(parent, text="Simulation Parameters", padding=5)
        sim_frame.pack(fill=tk.X)
        
        self.sim_sliders = {}
        sim_params_config = {
        }
        
        for param_name, config in sim_params_config.items():
            frame = ttk.Frame(sim_frame)
            frame.pack(fill=tk.X, pady=2)
            
            label = ttk.Label(frame, text=config['label'])
            label.pack(side=tk.LEFT, padx=(0, 10))
            
            slider = ttk.Scale(frame, from_=config['from_'], to=config['to'], orient=tk.HORIZONTAL,
                              command=lambda val, name=param_name: self.update_parameter(name, int(val)))
            slider.pack(side=tk.LEFT, fill=tk.X, expand=True)
            
            value_label = ttk.Label(frame, text=f"{self.sim_params[param_name]}")
            value_label.pack(side=tk.RIGHT, padx=(0, 10))
            
            self.sim_sliders[param_name] = (slider, value_label)
    
    def update_parameter(self, param_name, value):
        """Update parameter value and refresh display"""
        if param_name in self.int_params:
            self.int_params[param_name] = value
            # Update slider label
            if param_name in self.int_sliders:
                self.int_sliders[param_name][1].config(text=f"{value:.2f}")
        elif param_name in self.ext_params:
            self.ext_params[param_name] = value
            # Update slider label
            if param_name in self.ext_sliders:
                self.ext_sliders[param_name][1].config(text=f"{value:.2f}")
        elif param_name in self.sim_params:
            self.sim_params[param_name] = value
            # Update slider label
            if param_name in self.sim_sliders:
                self.sim_sliders[param_name][1].config(text=f"{value}")
        
        # Update simulation when parameters change
        self.update_simulation()
    
    def initialize_plot(self):
        """Initialize the plot with a straight line"""
        self.ax.clear()
        self.ax.set_xlim(-5, 5)
        self.ax.set_ylim(-5, 5)
        self.ax.set_aspect('equal')
        self.ax.grid(True)
        self.ax.set_title('Viscoelastic Filament Shape')
        self.ax.set_xlabel('X position')
        self.ax.set_ylabel('Y position')
        self.canvas.draw()
    
    def update_simulation(self):
        """Update the simulation with current parameters"""
        try:
            # Update the initial configuration based on current parameters
            if 'N' in self.int_params:
                N = self.int_params['N']
                self.int_params['X_0'] = ProximalBend(N)
            
            # Update flow field
            if self.ext_params['A'] > 0 or self.ext_params['w0'] > 0:
                T_eval = np.linspace(0, self.sim_params['T_span'][1], 100)
                X_flow_field_string, X_flow_field = CreateFlowField(
                    A=self.ext_params['A'], 
                    w0=self.ext_params['w0'], 
                    psi=self.ext_params['psi'], 
                    T_meas=T_eval
                )
                self.ext_params['InterpFlow'] = X_flow_field
            else:
                self.ext_params['InterpFlow'] = 0
            
            # Update simulation
            self.status_var.set("Running simulation...")
            self.root.update()
            
            # Create model instance
            model = ViscoElasticFilament_FlowParams_ScalarBending(
                int_params=self.int_params,
                ext_params=self.ext_params,
                sim_params=self.sim_params
            )
            
            # Run simulation
            result = model.simulate_single()
            
            # Update plot with result
            self.plot_result(result)
            
            self.status_var.set("Simulation complete")
            
        except Exception as e:
            self.status_var.set(f"Error: {str(e)}")
            print(f"Simulation error: {e}")
    
    def plot_result(self, result):
        """Plot the filament shape based on simulation result"""
        if result and result['value'] is not None and not np.isnan(result['value']).any():
            try:
                # Extract the result data
                y = result['value']
                N = self.int_params['N']
                
                # If we have a time-dependent solution, plot the final state
                if len(y.shape) > 1:
                    # Extract the final time step
                    final_state = y[:, -1] 
                else:
                    final_state = y
                    
                # Convert X_Np2 to X_3N for plotting
                X_3N = np.zeros((3*N, 1))
                X_3N[0] = final_state[0]  # x_0
                X_3N[N] = final_state[1]  # y_0
                X_3N[2*N] = final_state[2]  # alpha_0
                
                # Calculate positions for each segment
                x_positions = [final_state[0]]
                y_positions = [final_state[1]]
                
                for i in range(N):
                    theta = np.sum(final_state[2:i+3]) if i+3 <= len(final_state) else 0
                    x_positions.append(x_positions[-1] + np.cos(theta))
                    y_positions.append(y_positions[-1] + np.sin(theta))
                
                # Plot the filament
                self.ax.clear()
                self.ax.plot(x_positions, y_positions, 'b-o', linewidth=2, markersize=4)
                self.ax.set_xlim(-5, 5)
                self.ax.set_ylim(-5, 5)
                self.ax.set_aspect('equal')
                self.ax.grid(True)
                self.ax.set_title('Viscoelastic Filament Shape')
                self.ax.set_xlabel('X position')
                self.ax.set_ylabel('Y position')
                self.canvas.draw()
                
            except Exception as e:
                print(f"Plotting error: {e}")
        else:
            # Plot a straight line if no valid result
            self.ax.clear()
            self.ax.plot([0, 0], [0, 0], 'b-o', linewidth=2, markersize=4)
            self.ax.set_xlim(-5, 5)
            self.ax.set_ylim(-5, 5)
            self.ax.set_aspect('equal')
            self.ax.grid(True)
            self.ax.set_title('Viscoelastic Filament Shape')
            self.ax.set_xlabel('X position')
            self.ax.set_ylabel('Y position')
            self.canvas.draw()
    
    def start_simulation(self):
        """Start the simulation"""
        self.is_running = True
        self.start_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.NORMAL)
        self.status_var.set("Simulation running...")
        
        # Start simulation in background thread
        self.simulation_thread = threading.Thread(target=self.run_simulation_loop, daemon=True)
        self.simulation_thread.start()
    
    def stop_simulation(self):
        """Stop the simulation"""
        self.is_running = False
        self.start_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
        self.status_var.set("Simulation stopped")
    
    def reset_simulation(self):
        """Reset simulation to initial state"""
        self.int_params['X_0'] = ProximalBend(self.int_params['N'])
        self.update_simulation()
        self.status_var.set("Reset to initial state")
    
    def run_simulation_loop(self):
        """Run simulation loop for live updates"""
        while self.is_running:
            self.update_simulation()
            time.sleep(0.5)  # Update every 0.5 seconds
    
    def on_closing(self):
        """Handle window closing"""
        self.is_running = False
        if self.simulation_thread and self.simulation_thread.is_alive():
            self.simulation_thread.join(timeout=1)
        self.root.destroy()

def main():
    root = tk.Tk()
    app = FilamentSimulatorGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()

if __name__ == "__main__":
    main()