export type InitialKind = "Straight" | "Bent";
export type TipScale = "log" | "linear";
export type ParamKey = "Sp4" | "Beta" | "tau" | "A" | "w0" | "T_max" | "N_T";

export interface ForwardParams {
  Sp4: number;
  Beta: number;
  tau: number;
  A: number;
  w0: number;
  T_max: number;
  N_T: number;
  dynamic: boolean;
  initial_kind: InitialKind;
}

export interface PresetResult {
  time: number[];
  nodes: number[];
  nodesShape: number[];
  tipY: number[];
  static: boolean;
}

export interface PresetDef {
  id: string;
  name: string;
  summary: string;
  description: string;
  defaultScale: TipScale;
  params: ForwardParams;
  result: PresetResult;
}

export interface ShowcaseData {
  schemaVersion: number;
  generatedBy: string;
  fixed: {
    N: number;
    k0: number;
    gamma: number;
    psi: number;
    T_min: number;
    T_sim_max: number;
    tau_b_ratio: number;
    tau_s_ratio: number;
  };
  bent: {
    version: number;
    sourcePreset: string;
    N: number;
    state: number[];
  };
  presets: PresetDef[];
}

export interface ParamDef {
  key: ParamKey;
  label: string;
  symbol: string;
  symbolLatex?: string;
  min: number;
  max: number;
  log: boolean;
  zero: boolean;
  integer: boolean;
}

export const PARAM_DEFS: Record<ParamKey, ParamDef> = {
  Sp4: {
    key: "Sp4", label: "Elasto-hydrodynamic timescale", symbol: "Sp⁴",
    min: 1e-3, max: 1e3, log: true, zero: false, integer: false,
  },
  Beta: {
    key: "Beta", label: "Shear-to-bending elasticities ratio", symbol: "β",
    min: 1e-3, max: 1e3, log: true, zero: true, integer: false,
  },
  tau: {
    key: "tau", label: "Viscoelastic timescale", symbol: "τ",
    min: 1e-6, max: 1e6, log: true, zero: true, integer: false,
  },
  A: {
    key: "A", label: "Flow amplitude", symbol: "A",
    min: 1e-6, max: 1, log: true, zero: true, integer: false,
  },
  w0: {
    key: "w0", label: "Flow frequency", symbol: "ω₀",
    min: 1e-6, max: 1e6, log: true, zero: true, integer: false,
  },
  T_max: {
    key: "T_max", label: "Duration", symbol: "T",
    min: 1e-6, max: 1e6, log: true, zero: false, integer: false,
  },
  N_T: {
    key: "N_T", label: "Time samples", symbol: "N_T", symbolLatex: "N_T",
    min: 2, max: 1000, log: false, zero: false, integer: true,
  },
};

export const FORWARD_PARAM_KEYS: ParamKey[] = ["Sp4", "Beta", "tau", "A", "w0"];

const LOG_SLIDER_STEPS = 1000;

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

export function clampParam(def: ParamDef, value: number): number {
  if (!Number.isFinite(value)) return def.zero ? 0 : def.min;
  if (def.zero && value <= 0) return 0;
  if (def.integer) return clamp(Math.round(value), def.min, def.max);
  const lower = def.zero ? def.min : def.min;
  return clamp(value, lower, def.max);
}

export function valueToSlider(def: ParamDef, value: number): number {
  if (def.integer) return Math.round(clamp(value, def.min, def.max));
  if (!def.log) {
    const f = (value - def.min) / (def.max - def.min || 1);
    return Math.round(clamp(f, 0, 1) * LOG_SLIDER_STEPS);
  }
  if (def.zero) {
    if (value <= 0) return 0;
    const f = (Math.log(value) - Math.log(def.min)) / (Math.log(def.max) - Math.log(def.min));
    return Math.round(1 + clamp(f, 0, 1) * (LOG_SLIDER_STEPS - 1));
  }
  const f = (Math.log(Math.max(value, def.min)) - Math.log(def.min)) /
    (Math.log(def.max) - Math.log(def.min));
  return Math.round(clamp(f, 0, 1) * LOG_SLIDER_STEPS);
}

export function sliderToValue(def: ParamDef, slider: number): number {
  if (def.integer) return clamp(Math.round(slider), def.min, def.max);
  if (!def.log) return def.min + (clamp(slider, 0, LOG_SLIDER_STEPS) / LOG_SLIDER_STEPS) * (def.max - def.min);
  if (def.zero) {
    if (slider <= 0) return 0;
    const f = (slider - 1) / (LOG_SLIDER_STEPS - 1);
    return Math.exp(Math.log(def.min) + clamp(f, 0, 1) * (Math.log(def.max) - Math.log(def.min)));
  }
  const f = slider / LOG_SLIDER_STEPS;
  return Math.exp(Math.log(def.min) + clamp(f, 0, 1) * (Math.log(def.max) - Math.log(def.min)));
}

export function sliderBounds(def: ParamDef): { min: number; max: number; step: number } {
  if (def.integer) return { min: def.min, max: def.max, step: 1 };
  return { min: 0, max: LOG_SLIDER_STEPS, step: 1 };
}

export function formatCompact(value: number, digits = 4): string {
  if (value === 0) return "0";
  const a = Math.abs(value);
  if (a < 1e-3 || a >= 1e4) {
    return value.toExponential(Math.max(0, Math.min(3, digits - 1)))
      .replace(/\.?0+e/, "e")
      .replace("e+", "e");
  }
  return String(Number(value.toPrecision(digits)));
}

export function formatInput(value: number): string {
  if (value === 0) return "0";
  const a = Math.abs(value);
  if (a < 1e-3 || a >= 1e4) {
    return value.toExponential(4).replace(/\.?0+e/, "e").replace("e+", "e");
  }
  return String(Number(value.toPrecision(8)));
}

export function formatValue(value: number): string {
  if (value === 0) return "0";
  const a = Math.abs(value);
  if (a < 1e-3 || a >= 1e4) {
    return value.toExponential(3).replace(/\.?0+e/, "e").replace("e+", "e");
  }
  return String(Number(value.toPrecision(4)));
}

export function parseNumeric(text: string): number | null {
  const cleaned = text.trim().replace(/,/g, ".").replace(/[−–]/g, "-");
  if (!cleaned) return null;
  const value = Number(cleaned);
  return Number.isFinite(value) ? value : null;
}

export function cloneParams(params: ForwardParams): ForwardParams {
  return { ...params };
}

function closeNumber(a: number, b: number): boolean {
  if (a === b) return true;
  const scale = Math.max(1, Math.abs(a), Math.abs(b));
  return Math.abs(a - b) <= 1e-12 * scale;
}

export function paramsEqual(a: ForwardParams, b: ForwardParams): boolean {
  return a.dynamic === b.dynamic
    && a.initial_kind === b.initial_kind
    && a.N_T === b.N_T
    && closeNumber(a.Sp4, b.Sp4)
    && closeNumber(a.Beta, b.Beta)
    && closeNumber(a.tau, b.tau)
    && closeNumber(a.A, b.A)
    && closeNumber(a.w0, b.w0)
    && closeNumber(a.T_max, b.T_max);
}

export function findMatchingPreset(presets: PresetDef[], params: ForwardParams): PresetDef | null {
  for (const preset of presets) {
    if (paramsEqual(preset.params, params)) return preset;
  }
  return null;
}

export function geometryFromState(state: ArrayLike<number>, nSeg: number): Float64Array {
  const nodes = new Float64Array((nSeg + 1) * 2);
  let x = Number(state[0] ?? 0);
  let y = Number(state[1] ?? 0);
  nodes[0] = x;
  nodes[1] = y;
  let angle = 0;
  for (let i = 0; i < nSeg; i++) {
    angle += Number(state[2 + i] ?? 0);
    x += Math.cos(angle);
    y += Math.sin(angle);
    nodes[(i + 1) * 2] = x;
    nodes[(i + 1) * 2 + 1] = y;
  }
  return nodes;
}

export function straightNodes(nSeg: number): Float64Array {
  const nodes = new Float64Array((nSeg + 1) * 2);
  for (let i = 0; i <= nSeg; i++) {
    nodes[i * 2] = i;
    nodes[i * 2 + 1] = 0;
  }
  return nodes;
}

export function initialShapeNodes(kind: InitialKind, nSeg: number, bentState: number[]): Float64Array {
  return kind === "Bent" ? geometryFromState(bentState, nSeg) : straightNodes(nSeg);
}
