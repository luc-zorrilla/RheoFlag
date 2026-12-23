# 📄 Paper Workflow Sequence: The Orchestrator

The entire process is managed by the `SimulationInferenceWorkflow` class in `ModelInferenceWorkflow.py` (line 427). This class dictates a strict, three-stage sequence that mirrors the typical structure of a scientific investigation, ensuring that complex problems are solved systematically.

## Overall Workflow Diagram
$$\text{Simulation} \xrightarrow[\text{Data Generation}]{\text{Forward Problem}} \text{ModelList} \xrightarrow[\text{Optimization}]{\text{Inverse Problem}} \text{Inference Result}$$

## Phase 1: Validation of the Forward Problem (Simulation)
*   **Function:** `run_simulations` (lines 433-454)
*   **Purpose:** To validate that the physical model accurately predicts results across a wide parameter space. This creates the ground truth dataset.
*   **Action:** Generates the comprehensive `ModelList`s. This step ensures that the underlying physics is correctly modeled before attempting to solve for unknowns. The output is saved under keys like `int_{int\_idx}_pair_all`.

## Phase 2: Testing a Reduced Model for the Tip (Inference Preparation)
*   **Function:** Configuration within `InferenceTask` (lines 308-313).
*   **Purpose:** To efficiently test a focused hypothesis or subsystem (e.g., the "tip" behavior) without the computational burden of the full system model.
*   **Action:** This phase uses the `make_pipeline_fn` callable. This function is crucial as it defines how the optimization process should be constrained to a specific, reduced set of dynamics, effectively isolating the required physical domain for testing.

## Phase 3: Systematically Solving the Inverse Problem (Inference Execution)
*   **Function:** `run_inferences` (lines 456-468)
*   **Purpose:** To find the specific parameters $\mathbf{P_{unknown}}^{*}$ that satisfy the experimental observations using the pre-validated models.
*   **Action:**
    1.  The system iterates through all defined `InferenceTask`s.
    2.  The `InferencePipeline` runs the iterative optimization loop: $\mathbf{P}^{(k)} \rightarrow \text{Model} \rightarrow \mathbf{O_{predicted}}$.
    3.  The loop systematically adjusts $\mathbf{P}^{(k)}$ using the optimization routine until the error $C(\mathbf{P})$ is minimized, yielding $\mathbf{P_{unknown}}^{*}$.
*   **Resilience:** Checkpoints for inference tasks (key: `task_key`) ensure that this potentially long, iterative convergence process is fault-tolerant.