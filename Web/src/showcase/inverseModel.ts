import type {
  ConditionConfig,
  InferParamConfig,
  InferParamKey,
  InferenceRequest,
  InferenceResult,
  ObservationResult,
  OptimizerConfig,
  PackedStates,
} from "../types";
import inverseDataRaw from "./inverseShowcase.generated.json";
import { formatValue } from "./params";

export type PlanKind = "elastic" | "viscous" | "two-pass" | "joint";

interface PresetCondition {
  label: string;
  A: number;
  w0: number;
  psi: number;
  initial_kind?: string;
}

interface PresetSetup {
  true_internal: Record<string, number>;
  base_internal: Record<string, number>;
  conditions: PresetCondition[];
  params: Array<{ key: string; guess: number; lower: number; upper: number }>;
  passes: Array<{ kind?: string }>;
}

export interface InversePreset {
  id: string;
  name: string;
  summary: string;
  description: string;
  setup: PresetSetup;
  result: unknown;
}

export interface InverseShowcaseData {
  schemaVersion: number;
  generatedBy: string;
  fixed: {
    N: number;
    k0: number;
    gamma: number;
    psi: number;
    T_min: number;
    T_sim_max: number;
    A_default: number;
    w0_default: number;
    bounds: Record<string, [number, number]>;
    guesses: Record<string, number>;
    optimizer: { method: string; seed: number; time_budget_s: number };
    dynamic_grid: {
      mode: string;
      T_min: string;
      T_max: string;
      N_T: number;
      dT: string;
      note: string;
    };
  };
  presets: InversePreset[];
}

export interface ObservationSetup {
  id: number;
  label: string;
  A: number;
  w0: number;
}

export interface SetupState {
  trueSp4: number;
  trueTau: number;
  guessSp4: number;
  guessTau: number;
  observations: ObservationSetup[];
  planKind: PlanKind;
}

export interface StoredPresetState {
  preset: InversePreset;
  setup: SetupState;
  result: InferenceResult;
}

export const SHOWCASE_DATA = inverseDataRaw as unknown as InverseShowcaseData;
export const PRESETS = SHOWCASE_DATA.presets;

let nextObservationId = 1;

export function createObservation(label: string, A: number, w0: number): ObservationSetup {
  return { id: nextObservationId++, label, A, w0 };
}

export function escapeHtml(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// ---------------------------------------------------------------------------
// Number formatting
// ---------------------------------------------------------------------------
export function formatNum(value: number | null | undefined, sig = 4): string {
  if (value == null || !Number.isFinite(value)) return "—";
  if (value === 0) return "0";
  const abs = Math.abs(value);
  if (abs < 1e-3 || abs >= 1e4) {
    const digits = Math.max(1, Math.min(8, sig - 1));
    return value.toExponential(digits).replace(/\.?0+e/, "e").replace("e+", "e");
  }
  return String(Number(value.toPrecision(Math.max(2, Math.min(10, sig)))));
}

export function formatLoss(value: number | null | undefined): string {
  return formatNum(value, 3);
}

export function formatEstimate(value: number | null | undefined): string {
  return formatNum(value, 7);
}

export function formatRelError(rel: number | null | undefined): string {
  if (rel == null || !Number.isFinite(rel)) return "—";
  if (rel === 0) return "0%";
  const pct = rel * 100;
  if (Math.abs(pct) < 1e-3 || Math.abs(pct) >= 1e4) {
    return `${pct.toExponential(2).replace(/e\+/, "e")}%`;
  }
  return `${Number(pct.toPrecision(4))}%`;
}

export function relativeErrorText(value: number, truth: number | null | undefined): string {
  if (truth == null || !Number.isFinite(truth) || !Number.isFinite(value)) return "—";
  if (truth === 0) {
    return value === 0 ? "0" : `|Δ| ${formatNum(Math.abs(value), 3)}`;
  }
  return formatRelError(Math.abs(value - truth) / Math.abs(truth));
}

export function formatParamName(key: string): string {
  if (key === "Sp4") return "Sp⁴";
  if (key === "tau_b") return "τ";
  if (key === "tau_s") return "τ_s";
  return key;
}

export function paramColor(key: string): string {
  if (key === "Sp4") return "#FF7A1A";
  if (key === "tau_b") return "#26B8FF";
  if (key === "Beta") return "#A65CFF";
  return "#19E3A8";
}

// ---------------------------------------------------------------------------
// Hydration: JSON asset arrays and worker payloads -> typed Float64Arrays
// ---------------------------------------------------------------------------
function toFloat64(value: unknown): Float64Array {
  if (value instanceof Float64Array) return value;
  if (ArrayBuffer.isView(value)) {
    const view = value as ArrayBufferView;
    return new Float64Array(view.buffer.slice(view.byteOffset, view.byteOffset + view.byteLength));
  }
  return Float64Array.from((value ?? []) as ArrayLike<number>, Number);
}

function toNumberArray(value: unknown): number[] {
  if (!Array.isArray(value)) return [];
  return value.map(Number);
}

function hydratePack(raw: unknown): ObservationResult["initial"] {
  if (!raw || typeof raw !== "object") return { loss: null };
  const o = raw as Record<string, unknown>;
  const rawLoss = o.loss;
  const loss = typeof rawLoss === "number" && Number.isFinite(rawLoss) ? rawLoss : null;
  if (o.nodes == null) return { loss };
  return {
    states: toFloat64(o.states),
    states_shape: toNumberArray(o.states_shape),
    nodes: toFloat64(o.nodes),
    nodes_shape: toNumberArray(o.nodes_shape),
    theta: toFloat64(o.theta),
    theta_shape: toNumberArray(o.theta_shape),
    loss,
  };
}

function hydrateObservation(raw: unknown): ObservationResult {
  const o = raw as Record<string, unknown>;
  const dynamic = Boolean(o.dynamic);
  return {
    label: String(o.label ?? "Observation"),
    A: Number(o.A ?? 0),
    w0: Number(o.w0 ?? 0),
    psi: Number(o.psi ?? SHOWCASE_DATA.fixed.psi),
    dynamic,
    static: Boolean(o.static ?? !dynamic),
    initial_kind: String(o.initial_kind ?? "Straight"),
    T_min: Number(o.T_min ?? 0),
    T_max: Number(o.T_max ?? 0),
    N_T: Number(o.N_T ?? 0),
    time: toFloat64(o.time),
    states: toFloat64(o.states),
    states_shape: toNumberArray(o.states_shape),
    nodes: toFloat64(o.nodes),
    nodes_shape: toNumberArray(o.nodes_shape),
    theta: toFloat64(o.theta),
    theta_shape: toNumberArray(o.theta_shape),
    initial: hydratePack(o.initial),
    inferred: hydratePack(o.inferred),
  };
}

export function hydrateResult(raw: unknown): InferenceResult {
  const r = raw as unknown as InferenceResult & Record<string, unknown>;
  const rawObs = Array.isArray(r.observations) ? r.observations : [];
  return {
    ...r,
    observations: rawObs.map((obs) => hydrateObservation(obs)),
  };
}

export function packNodes(pack: unknown): Float64Array | null {
  if (!pack || typeof pack !== "object") return null;
  const nodes = (pack as Partial<PackedStates>).nodes;
  if (nodes == null) return null;
  return toFloat64(nodes);
}

export function packLoss(pack: unknown): number | null {
  if (!pack || typeof pack !== "object") return null;
  const loss = (pack as { loss?: unknown }).loss;
  return typeof loss === "number" && Number.isFinite(loss) ? loss : null;
}

// ---------------------------------------------------------------------------
// Plan semantics
// ---------------------------------------------------------------------------
export function planFromPasses(passes: Array<{ kind?: string }>): PlanKind {
  const kinds = passes.map((p) => p.kind);
  if (kinds.length === 1 && kinds[0] === "elastic") return "elastic";
  if (kinds.length === 1 && kinds[0] === "viscous") return "viscous";
  if (kinds.length === 1 && kinds[0] === "joint") return "joint";
  if (kinds.includes("elastic") && kinds.includes("viscous")) return "two-pass";
  if (kinds.includes("joint")) return "joint";
  return "elastic";
}

export function planNeedsSp4(kind: PlanKind): boolean {
  return kind !== "viscous";
}

export function planNeedsTau(kind: PlanKind): boolean {
  return kind !== "elastic";
}

export function planPassKinds(kind: PlanKind): Array<"elastic" | "viscous" | "joint"> {
  if (kind === "elastic") return ["elastic"];
  if (kind === "viscous") return ["viscous"];
  if (kind === "two-pass") return ["elastic", "viscous"];
  return ["joint"];
}

export function planTitle(kind: PlanKind): string {
  if (kind === "elastic") return "Elastic recovery";
  if (kind === "viscous") return "Viscous recovery";
  if (kind === "two-pass") return "Two-pass recovery";
  return "Joint recovery";
}

export function planSteps(kind: PlanKind): string[] {
  if (kind === "elastic") {
    return [
      "Elastic pass — infer Sp⁴ from static observations (ω₀ = 0); assumes τ = 0.",
    ];
  }
  if (kind === "viscous") {
    return [
      "Viscous pass — infer τ from dynamic observations (ω₀ > 0); holds Sp⁴ at its ground-truth value.",
    ];
  }
  if (kind === "two-pass") {
    return [
      "Elastic pass — infer Sp⁴ from static observations (ω₀ = 0); assumes τ = 0.",
      "Viscous pass — infer τ from dynamic observations (ω₀ > 0), carrying the Sp⁴ inferred in step 1.",
    ];
  }
  return [
    "Joint pass — infer Sp⁴ and τ together from all observations.",
  ];
}

export function gridInfo(w0: number): { dynamic: boolean; text: string; detail: string } {
  if (Number.isFinite(w0) && w0 > 0) {
    const T0 = (2 * Math.PI) / w0;
    const tMin = 10 * T0;
    const tMax = 20 * T0;
    const dT = T0 / 50;
    const nT = SHOWCASE_DATA.fixed.dynamic_grid.N_T;
    return {
      dynamic: true,
      text: `Dynamic · T ∈ [${formatValue(tMin)}, ${formatValue(tMax)}] · N_T = ${nT} · dT = ${formatValue(dT)}`,
      detail: `Derived grid: T_min = 10 T0, T_max = 20 T0, N_T = ${nT}, dT = T0/50 (T0 = 2π/ω₀).`,
    };
  }
  return {
    dynamic: false,
    text: "Static equilibrium · no time grid (ω₀ = 0)",
    detail: "Static mode solves directly for equilibrium with ω₀ = 0.",
  };
}

// ---------------------------------------------------------------------------
// Setup state helpers
// ---------------------------------------------------------------------------
function setupFromPreset(preset: InversePreset): SetupState {
  const setup = preset.setup;
  const sp4Param = setup.params.find((p) => p.key === "Sp4");
  const tauParam = setup.params.find((p) => p.key === "tau_b");
  return {
    trueSp4: Number(setup.true_internal.Sp4),
    trueTau: Number(setup.true_internal.tau_b ?? 0),
    guessSp4: Number(sp4Param?.guess ?? SHOWCASE_DATA.fixed.guesses.Sp4 ?? 0.1),
    guessTau: Number(tauParam?.guess ?? SHOWCASE_DATA.fixed.guesses.tau_b ?? 0),
    observations: setup.conditions.map((c, idx) =>
      createObservation(c.label || `Observation ${idx + 1}`, Number(c.A), Number(c.w0)),
    ),
    planKind: planFromPasses(setup.passes),
  };
}

export const PRESET_STATES: StoredPresetState[] = PRESETS.map((preset) => ({
  preset,
  setup: setupFromPreset(preset),
  result: hydrateResult(preset.result),
}));

export function cloneSetup(setup: SetupState): SetupState {
  return {
    ...setup,
    observations: setup.observations.map((obs) => ({ ...obs })),
  };
}

function closeNumber(a: number, b: number): boolean {
  if (a === b) return true;
  if (!Number.isFinite(a) || !Number.isFinite(b)) return false;
  const scale = Math.max(1, Math.abs(a), Math.abs(b));
  return Math.abs(a - b) <= 1e-12 * scale;
}

export function setupsEqual(a: SetupState, b: SetupState): boolean {
  if (a.planKind !== b.planKind) return false;
  if (!closeNumber(a.trueSp4, b.trueSp4) || !closeNumber(a.trueTau, b.trueTau)) return false;
  if (!closeNumber(a.guessSp4, b.guessSp4) || !closeNumber(a.guessTau, b.guessTau)) return false;
  if (a.observations.length !== b.observations.length) return false;
  for (let i = 0; i < a.observations.length; i++) {
    const x = a.observations[i];
    const y = b.observations[i];
    if (x.label !== y.label) return false;
    if (!closeNumber(x.A, y.A) || !closeNumber(x.w0, y.w0)) return false;
  }
  return true;
}

export function findPresetMatch(setup: SetupState): StoredPresetState | null {
  for (const stored of PRESET_STATES) {
    if (setupsEqual(setup, stored.setup)) return stored;
  }
  return null;
}

export function validateSetup(setup: SetupState): string | null {
  if (!Number.isFinite(setup.trueSp4) || setup.trueSp4 <= 0) {
    return "Ground-truth Sp⁴ must be positive.";
  }
  if (!Number.isFinite(setup.trueTau) || setup.trueTau < 0) {
    return "Ground-truth τ must be ≥ 0.";
  }
  if (setup.observations.length === 0) {
    return "Add at least one observation.";
  }
  for (let i = 0; i < setup.observations.length; i++) {
    const obs = setup.observations[i];
    if (!Number.isFinite(obs.A) || obs.A < 0) {
      return `Observation ${i + 1}: A must be ≥ 0.`;
    }
    if (!Number.isFinite(obs.w0) || obs.w0 < 0) {
      return `Observation ${i + 1}: ω₀ must be ≥ 0.`;
    }
    if (setup.trueTau === 0 && obs.w0 > 0) {
      return `Observation ${i + 1}: when ground-truth τ = 0, only static observations (ω₀ = 0) are allowed.`;
    }
  }
  const hasStatic = setup.observations.some((obs) => obs.w0 === 0);
  const hasDynamic = setup.observations.some((obs) => obs.w0 > 0);
  if (setup.planKind === "elastic" && !hasStatic) {
    return "Elastic pass needs at least one static observation (ω₀ = 0).";
  }
  if (setup.planKind === "viscous" && !hasDynamic) {
    return "Viscous pass needs at least one dynamic observation (ω₀ > 0).";
  }
  const bounds = SHOWCASE_DATA.fixed.bounds;
  if (planNeedsSp4(setup.planKind)) {
    if (!Number.isFinite(setup.guessSp4) || setup.guessSp4 <= 0) {
      return "Sp⁴ initial guess must be positive.";
    }
    if (setup.guessSp4 > bounds.Sp4[1]) {
      return `Sp⁴ initial guess must be ≤ ${formatValue(bounds.Sp4[1])}.`;
    }
  }
  if (planNeedsTau(setup.planKind)) {
    if (!Number.isFinite(setup.guessTau) || setup.guessTau < 0) {
      return "τ initial guess must be ≥ 0.";
    }
    if (setup.guessTau > bounds.tau_b[1]) {
      return `τ initial guess must be ≤ ${formatValue(bounds.tau_b[1])}.`;
    }
  }
  return null;
}

export function buildInferenceRequest(setup: SetupState): InferenceRequest {
  const bounds = SHOWCASE_DATA.fixed.bounds;
  const trueInternal: Record<InferParamKey, number> = {
    Sp4: setup.trueSp4,
    Beta: 0,
    tau_b: setup.trueTau,
    tau_s: 0,
  };
  const baseInternal: Record<InferParamKey, number> = { ...trueInternal };
  const conditions: ConditionConfig[] = setup.observations.map((obs, idx) => ({
    label: obs.label.trim() || `Observation ${idx + 1}`,
    A: obs.A,
    w0: obs.w0,
    psi: SHOWCASE_DATA.fixed.psi,
    initial_kind: "Straight",
  }));
  const params: InferParamConfig[] = [];
  if (planNeedsSp4(setup.planKind)) {
    params.push({
      key: "Sp4",
      guess: setup.guessSp4,
      lower: bounds.Sp4[0],
      upper: bounds.Sp4[1],
    });
  }
  if (planNeedsTau(setup.planKind)) {
    params.push({
      key: "tau_b",
      guess: setup.guessTau,
      lower: bounds.tau_b[0],
      upper: bounds.tau_b[1],
    });
  }
  const optimizer: OptimizerConfig = {
    method: "basinhopping",
    seed: SHOWCASE_DATA.fixed.optimizer.seed,
    time_budget_s: SHOWCASE_DATA.fixed.optimizer.time_budget_s,
  };
  return {
    target: {
      source: "synthetic",
      base_internal: baseInternal,
      true_internal: trueInternal,
      conditions,
    },
    params,
    passes: planPassKinds(setup.planKind).map((kind) => ({ kind })),
    optimizer,
  };
}
