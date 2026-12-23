# 🌊 Forward Simulations: Model Generation

Forward simulations are the initial, data-generating phase of the RheoFlag workflow. Their primary goal is to establish a reliable predictive model, which is critical for the subsequent inverse problem solving.

## Objective
To generate a comprehensive dataset stored in a `ModelList`, where each model accurately maps a set of input parameters ($\mathbf{P_{input}}$) to an observable result ($\mathbf{O_{result}}$) based on the physical laws of the system.

## Mechanism (`ModelInferenceWorkflow.py`)
The simulation mechanism, found within `ModelInferenceWorkflow.py`, employs a nested, parallel structure:

### 1. Parameter Nesting
The simulation iterates over two parameter sets:
*   **Internal Parameters ($\mathbf{P_{int}}$):** These are the core structural parameters indexed by `int_idx` (e.g., viscosity coefficients). The outer loop in `parallel_simulate_nested` iterates over `int_params_list` (lines 232-254).
*   **External/Simulation Parameters ($\mathbf{P_{ext}}, \mathbf{P_{sim}}$):** These define specific experimental or boundary conditions and are paired together. The inner loop handles pairs defined by `ext_params_list` and `sim_params_list` (lines 209-211).

### 2. Model Instantiation and Simulation
For each $\mathbf{P_{int}}$, a `ModelList` is constructed. This list aggregates multiple models, one for every $(\mathbf{P_{ext}}, \mathbf{P_{sim}})$ pair.
$$\text{ModelList}_{\text{int}} = \{ M_{i,j} \mid \mathbf{P_{int},i} \text{ and } (\mathbf{P_{ext},j}, \mathbf{P_{sim},j}) \}$$
The simulation is executed in parallel:
$$ M_{i,j} \xrightarrow{\text{simulate}} \mathbf{O_{i,j}} $$
This operation is handled by `run_single_simulation`, utilizing `n_jobs=-1` for maximum concurrency.

### 3. Checkpointing
The final `ModelList` is checkpointed under the key `int_{int\_idx}_pair_all` (line 197), ensuring that the generated data can be resumed from (line 227). This persistence is managed by the `CheckpointManager` class.