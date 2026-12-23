# 🧠 Inference (Inverse Problem): Parameter Estimation

Inference, often referred to as solving the inverse problem, is the critical step where the unknown input parameters ($\mathbf{P_{unknown}}$) are determined by optimizing against the physical results ($\mathbf{O_{observed}}$) generated in the forward simulation phase.

## Objective
To find the set of parameters $\mathbf{P_{unknown}}$ that minimizes the cost function $C$:
$$\mathbf{P_{unknown}}^{*} = \underset{\mathbf{P}}{\text{argmin}} \left( C(\mathbf{P}) \right)$$
where $C(\mathbf{P})$ is typically an error metric (e.g., Mean Squared Error) between the model's prediction and the target data.

## Mechanism (`ModelInferenceWorkflow.py`)
The inference is orchestrated through the `InferencePipeline` and is defined by an `InferenceTask`.

### 1. Task Definition
An `InferenceTask` (line 308) specifies:
*   `int_idx`: Identifies which pre-computed `ModelList` to use (line 311).
*   `pair_indices`: Allows filtering to a subset of models within the `ModelList` (line 312).
*   `make_pipeline_fn`: A callable that configures the specific optimization goal (line 313).

### 2. Pipeline Execution
The `InferencePipeline.from_factory` (line 348) builds the optimization engine. The pipeline runs iteratively:
$$ \mathbf{P}^{(k+1)} = \text{Optimizer} \left( \mathbf{P}^{(k)}, \text{ModelList}_{\text{filtered}} \right) $$
The key mechanism involves passing filtered initial guesses ($\mathbf{G}$) to each pass of the pipeline (lines 354-364). This ensures that each pass of the optimization only deals with the specific parameters it is designed to infer ($\text{param\_keys\_to\_infer}$).

### 3. Parallel Inference
The entire set of tasks is run using parallel processing (`parallel_infer_nested`, lines 399-412). This leverages the pre-computed `ModelList`s to perform many independent inverse problems concurrently.

### 4. Checkpointing
Results are saved under the key `task_key` (line 373) to allow for resumption of the computationally expensive optimization process. This is managed by `CheckpointManager` (line 380).