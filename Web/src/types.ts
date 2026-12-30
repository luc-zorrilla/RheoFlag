export interface ParamSpec {
  key: string;
  group: "Internal" | "External" | "Simulation";
  label: string;
  lo: number;
  hi: number;
  default: number;
  log: boolean;
  allow_zero: boolean;
  integer: boolean;
  decimals: number;
  display_scale: number;
  dial: boolean;
  periodic: boolean;
}

export interface FixedParams {
  N: number;
  k0: number;
  gamma: number;
  T_min: number;
  T_sim_max: number;
}

export interface SimParams {
  dynamic: boolean;
  initial_kind: string;
  initial_state?: number[];
  [key: string]: number | string | boolean | number[] | undefined;
}

export interface SimResult {
  time: Float64Array;
  nodes: Float64Array; // (n_t, N+1, 2) flattened
  theta: Float64Array; // (n_t, N) flattened
  states: Float64Array; // (N+2, n_t) flattened
  states_shape: number[];
  tip: Float64Array; // (n_t, 2) flattened
  tip_angle: Float64Array;
  end_to_end: Float64Array;
  nT: number;
  nNodes: number;
  nSeg: number;
  static: boolean;
  elapsed_s: number;
  params: Record<string, unknown>;
}

export interface Series {
  label: string;
  x: number[];
  y: number[];
  color: string;
}

// ---------------------------------------------------------------------------
// Inference lab
// ---------------------------------------------------------------------------
export type InferParamKey = "Sp4" | "Beta" | "tau_b" | "tau_s";
export type PassFilter = "all" | "w0_eq_0" | "w0_gt_0";
export type OptimizerMethod = "lbfgsb" | "nelder-mead" | "powell" | "multistart-lbfgsb";

export interface ConditionConfig {
  label: string;
  A: number;
  w0: number;
  psi: number;
}

export interface StoredObservation extends ConditionConfig {
  /** Observed state vector, flattened (N+2, n_t) C-order. */
  states: number[];
  true_internal?: Record<InferParamKey, number>;
}

export interface InferSimSettings {
  dynamic: boolean;
  initial_kind: string;
  T_max: number;
  N_T: number;
}

export interface InferParamConfig {
  key: InferParamKey;
  guess: number;
  lower: number;
  upper: number;
}

export interface PassConfig {
  name: string;
  params: InferParamKey[];
  filter: PassFilter;
  fixed: Partial<Record<InferParamKey, number>>;
}

export interface OptimizerConfig {
  method: OptimizerMethod;
  max_iter: number;
  max_evals: number;
  starts: number;
  seed: number;
  time_budget_s: number;
}

export interface InferenceTargetRequest {
  source: "synthetic" | "observations";
  sim: InferSimSettings;
  base_internal: Record<InferParamKey, number>;
  true_internal?: Record<InferParamKey, number> | null;
  conditions?: ConditionConfig[];
  observations?: StoredObservation[];
}

export interface InferenceRequest {
  target: InferenceTargetRequest;
  params: InferParamConfig[];
  passes: PassConfig[];
  optimizer: OptimizerConfig;
  compute_hessian: boolean;
}

/** UI setup state; URL-encodes the synthetic configuration (not observed arrays). */
export interface InferUiConfig {
  targetSource: "synthetic" | "observations";
  sim: InferSimSettings;
  /** Assumed values for parameters not inferred (used with observations). */
  baseInternal: Record<InferParamKey, number>;
  trueInternal: Record<InferParamKey, number>;
  trueInternalKnown: boolean;
  conditions: ConditionConfig[];
  observations: StoredObservation[];
  paramSettings: Record<InferParamKey, InferParamConfig & { enabled: boolean }>;
  passes: PassConfig[];
  optimizer: OptimizerConfig;
  computeHessian: boolean;
}

export interface PackedStates {
  states: Float64Array;
  states_shape: number[];
  nodes: Float64Array;
  nodes_shape: number[];
  theta: Float64Array;
  theta_shape: number[];
}

export interface PackedWithLoss extends PackedStates {
  loss: number | null;
}

export interface ObservationResult extends PackedStates {
  label: string;
  A: number;
  w0: number;
  psi: number;
  initial: PackedWithLoss | { loss: null };
  inferred: PackedWithLoss | { loss: null };
}

export interface PassResultData {
  params: Record<string, number>;
  loss: number | null;
  converged: boolean;
  message: string;
  n_iter: number;
  nfev: number;
  std_errors: (number | null)[] | null;
  hessian: number[][] | null;
  covariance: number[][] | null;
  starts: number;
  best_start: number;
}

export interface PassOut {
  name: string;
  params: string[];
  filter: PassFilter;
  fixed: Record<string, number>;
  skipped: boolean;
  skip_reason?: string;
  initial: Record<string, number>;
  result: PassResultData | null;
}

export interface ResultRow {
  pass_name: string;
  param: string;
  true: number | null;
  initial: number;
  inferred: number;
  rel_error: number | null;
  loss: number | null;
  converged: boolean;
  n_iter: number;
  nfev: number;
  std_error: number | null;
}

export interface LossStep {
  pass_name: string;
  start: number | null;
  iteration: number;
  loss: number | null;
  nfev?: number | null;
  elapsed_s: number;
  params: Record<string, number>;
}

export interface InferenceResult {
  ok: boolean;
  elapsed_s: number;
  target: {
    source: string;
    sim: InferSimSettings;
    base_internal: Record<InferParamKey, number>;
    true_internal: Record<InferParamKey, number> | null;
  };
  observations: ObservationResult[];
  passes: PassOut[];
  rows: ResultRow[];
  merged: Record<string, number>;
  initial_loss: number | null;
  inferred_loss: number | null;
  loss_history: LossStep[];
  messages: string[];
}

export interface InferenceProgress {
  event: "pass_start" | "iter" | "pass_done" | "hessian" | "note";
  pass_name?: string;
  start?: number | null;
  iteration?: number;
  loss?: number | null;
  nfev?: number;
  elapsed_s?: number;
  params?: Record<string, number>;
  message?: string;
  result?: PassResultData;
  param_keys?: string[];
  starts?: number;
}

export interface LandscapeResult {
  param: string;
  values: number[];
  losses: (number | null)[];
  reference_internal: Record<InferParamKey, number>;
  elapsed_s: number;
}
