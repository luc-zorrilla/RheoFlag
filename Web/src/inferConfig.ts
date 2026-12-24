import { FIXED } from "./schema";
import type {
  ConditionConfig,
  InferParamConfig,
  InferParamKey,
  InferSimSettings,
  InferUiConfig,
  InferenceRequest,
  InferenceResult,
  ObservationResult,
  OptimizerConfig,
  OptimizerMethod,
  PackedStates,
  PackedWithLoss,
  PassConfig,
  PassFilter,
  PassOut,
  StoredObservation,
} from "./types";

export const PARAM_KEYS: InferParamKey[] = ["Sp4", "Beta", "tau_b", "tau_s"];
export const PI = Math.PI;
export const OPT_METHODS: OptimizerMethod[] = ["lbfgsb", "multistart-lbfgsb", "nelder-mead", "powell"];
export const FILTERS: PassFilter[] = ["all", "w0_eq_0", "w0_gt_0"];
export const MAX_PASSES = 8;
export const MAX_STARTS = 10;
export const OPT_METHOD_LABELS: Record<OptimizerMethod, string> = {
  lbfgsb: "L-BFGS-B (bounded, fast)",
  "multistart-lbfgsb": "L-BFGS-B multistart (sequential)",
  "nelder-mead": "Nelder-Mead (derivative-free)",
  powell: "Powell (derivative-free)",
};
export const FILTER_LABELS: Record<PassFilter, string> = {
  all: "All observations",
  w0_eq_0: "ω₀ = 0 (steady / elastic)",
  w0_gt_0: "ω₀ ≠ 0 (oscillatory / viscous)",
};
export const INITIAL_KINDS = ["Straight", "Proximal bend", "Second bend"];

export const paramLabelHtml = (key: InferParamKey): string => ({
  Sp4: "Sp<sup>4</sup> <span class=\"hint\">hydrodynamic timescale</span>",
  Beta: "β <span class=\"hint\">shear elasticity</span>",
  tau_b: "τ<sub>b</sub> <span class=\"hint\">bending viscosity</span>",
  tau_s: "τ<sub>s</sub> <span class=\"hint\">shear viscosity</span>",
})[key];
export const paramLabelText: Record<InferParamKey, string> = {
  Sp4: "Sp^4", Beta: "Beta", tau_b: "tau_b", tau_s: "tau_s",
};

export const attr = (s: string) => s.replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;");
export const num = (v: number) => (Number.isFinite(v) ? String(v) : "");
export const fin = (x: unknown, fallback: number) => {
  const v = typeof x === "number" ? x : Number(x);
  return Number.isFinite(v) ? v : fallback;
};
export const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

export function defaultConfig(): InferUiConfig {
  const zeros = { Sp4: 1, Beta: 0, tau_b: 0, tau_s: 0 };
  return {
    targetSource: "synthetic",
    sim: { dynamic: false, initial_kind: "Straight", T_max: 10, N_T: 50 },
    baseInternal: { ...zeros },
    trueInternal: { ...zeros },
    trueInternalKnown: true,
    conditions: [{ label: "Steady bend", A: 0.1, w0: 0, psi: PI / 2 }],
    observations: [],
    paramSettings: {
      Sp4: { key: "Sp4", enabled: true, guess: 0.25, lower: 0.01, upper: 10 },
      Beta: { key: "Beta", enabled: false, guess: 0, lower: 0, upper: 1 },
      tau_b: { key: "tau_b", enabled: false, guess: 0, lower: 0, upper: 1 },
      tau_s: { key: "tau_s", enabled: false, guess: 0, lower: 0, upper: 1 },
    },
    passes: [{ name: "Single", params: ["Sp4"], filter: "all", fixed: {} }],
    optimizer: { method: "lbfgsb", max_iter: 200, max_evals: 1000, starts: 3, seed: 0, time_budget_s: 90 },
    computeHessian: true,
  };
}

export interface InferPreset {
  id: string;
  name: string;
  note: string;
  make: () => InferUiConfig;
}

export const INFER_PRESETS: InferPreset[] = [
  {
    id: "static",
    name: "Static Sp⁴ recovery",
    note: "Fast equilibrium steady-bend dataset generated at Sp⁴ = 1; recover Sp⁴ from the guess 0.25 with L-BFGS-B and Hessian uncertainty.",
    make: () => defaultConfig(),
  },
  {
    id: "dynamic",
    name: "Dynamic relaxation",
    note: "Dynamic BDF relaxation from Sp⁴ = 1 (N_T = 25, T_max = 5). Takes tens of seconds in the browser: single pass with a conservative iteration budget and time limit.",
    make: () => {
      const c = defaultConfig();
      c.sim = { dynamic: true, initial_kind: "Proximal bend", T_max: 5, N_T: 25 };
      c.conditions = [{ label: "Relaxation", A: 0, w0: 0, psi: PI / 2 }];
      c.paramSettings.Sp4 = { key: "Sp4", enabled: true, guess: 0.5, lower: 0.05, upper: 5 };
      c.optimizer = { method: "lbfgsb", max_iter: 30, max_evals: 40, starts: 1, seed: 0, time_budget_s: 120 };
      c.computeHessian = false;
      return c;
    },
  },
  {
    id: "two-pass",
    name: "Two-pass (elastic → viscous)",
    note: "Dynamic dataset with steady (ω₀ = 0) and oscillatory (ω₀ = 1) conditions. Pass 1 infers Sp⁴ on steady data; pass 2 inherits it and infers τ_b, τ_s on oscillatory data. Very slow in-browser.",
    make: () => {
      const c = defaultConfig();
      c.sim = { dynamic: true, initial_kind: "Proximal bend", T_max: 1.5, N_T: 12 };
      c.trueInternal = { Sp4: 1, Beta: 0, tau_b: 0.2, tau_s: 0.2 };
      c.baseInternal = { Sp4: 1, Beta: 0, tau_b: 0.2, tau_s: 0.2 };
      c.conditions = [
        { label: "Relaxation", A: 0, w0: 0, psi: PI / 2 },
        { label: "Oscillatory", A: 0.1, w0: 1, psi: PI / 2 },
      ];
      c.paramSettings.Sp4 = { key: "Sp4", enabled: true, guess: 0.7, lower: 0.05, upper: 5 };
      c.paramSettings.tau_b = { key: "tau_b", enabled: true, guess: 0.05, lower: 0, upper: 2 };
      c.paramSettings.tau_s = { key: "tau_s", enabled: true, guess: 0.05, lower: 0, upper: 2 };
      c.passes = [
        { name: "Elastic", params: ["Sp4"], filter: "w0_eq_0", fixed: { tau_b: 0, tau_s: 0 } },
        { name: "Viscous", params: ["tau_b", "tau_s"], filter: "w0_gt_0", fixed: {} },
      ];
      c.optimizer = { method: "lbfgsb", max_iter: 15, max_evals: 20, starts: 1, seed: 0, time_budget_s: 180 };
      c.computeHessian = false;
      return c;
    },
  },
];

export function enabledParamKeys(cfg: InferUiConfig): InferParamKey[] {
  return PARAM_KEYS.filter((k) => cfg.paramSettings[k].enabled);
}

export function sanitizeConfig(raw: unknown): InferUiConfig {
  const base = defaultConfig();
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return base;
  const r = raw as Record<string, any>;
  const cfg: InferUiConfig = {
    ...base,
    targetSource: r.targetSource === "observations" || r.targetSource === "synthetic" ? r.targetSource : base.targetSource,
    trueInternalKnown: typeof r.trueInternalKnown === "boolean" ? r.trueInternalKnown : base.trueInternalKnown,
    computeHessian: typeof r.computeHessian === "boolean" ? r.computeHessian : base.computeHessian,
  };
  if (r.sim && typeof r.sim === "object") {
    cfg.sim = {
      dynamic: Boolean(r.sim.dynamic),
      initial_kind: INITIAL_KINDS.includes(String(r.sim.initial_kind)) ? String(r.sim.initial_kind) : base.sim.initial_kind,
      T_max: fin(r.sim.T_max, base.sim.T_max),
      N_T: clamp(Math.round(fin(r.sim.N_T, base.sim.N_T)), 2, 500),
    };
  }
  for (const key of PARAM_KEYS) {
    cfg.trueInternal[key] = fin(r.trueInternal?.[key], base.trueInternal[key]);
    cfg.baseInternal[key] = fin(r.baseInternal?.[key], cfg.trueInternal[key]);
  }
  cfg.paramSettings = { ...base.paramSettings };
  for (const key of PARAM_KEYS) {
    const p = r.paramSettings?.[key];
    const d = base.paramSettings[key];
    if (p && typeof p === "object") {
      cfg.paramSettings[key] = {
        key,
        enabled: Boolean(p.enabled),
        guess: fin(p.guess, d.guess),
        lower: fin(p.lower, d.lower),
        upper: fin(p.upper, d.upper),
      };
    }
  }
  if (Array.isArray(r.conditions)) {
    cfg.conditions = r.conditions.slice(0, 20).map((c: any, i: number) => normalizeCondition(c, i));
  }
  if (Array.isArray(r.observations)) {
    cfg.observations = r.observations.map((o: any, i: number) => normalizeObservation(o, i));
  }
  if (Array.isArray(r.passes) && r.passes.length) {
    cfg.passes = r.passes.slice(0, MAX_PASSES).map((p: any, i: number) => normalizePass(p, i));
  }
  // Drop pass references to disabled inference parameters so the form stays coherent.
  const enabled = new Set(enabledParamKeys(cfg));
  for (const pass of cfg.passes) {
    pass.params = pass.params.filter((k) => enabled.has(k));
  }
  if (r.optimizer && typeof r.optimizer === "object") {
    const o = r.optimizer;
    cfg.optimizer = {
      method: OPT_METHODS.includes(o.method) ? o.method : base.optimizer.method,
      max_iter: clamp(Math.round(fin(o.max_iter, base.optimizer.max_iter)), 1, 100000),
      max_evals: clamp(Math.round(fin(o.max_evals, base.optimizer.max_evals)), 1, 100000),
      starts: clamp(Math.round(fin(o.starts, base.optimizer.starts)), 1, MAX_STARTS),
      seed: Math.round(fin(o.seed, base.optimizer.seed)),
      time_budget_s: clamp(fin(o.time_budget_s, base.optimizer.time_budget_s), 1, 3600),
    };
  }
  return cfg;
}

export function normalizeCondition(raw: any, i: number): ConditionConfig {
  return {
    label: String(raw?.label ?? `Condition ${i + 1}`).slice(0, 120),
    A: fin(raw?.A, 0.1),
    w0: fin(raw?.w0, 0),
    psi: fin(raw?.psi, PI / 2),
  };
}

export function normalizeObservation(raw: any, i: number): StoredObservation {
  if (!raw || typeof raw !== "object") throw new Error(`Observation ${i + 1} is not an object.`);
  const statesRaw = Array.isArray(raw.states) ? raw.states 
    : raw.states && typeof raw.states === "object" && typeof (raw.states as any).length === "number"
      ? Array.from(raw.states as ArrayLike<unknown>) : null;
  if (!statesRaw) throw new Error(`Observation ${i + 1} has no numeric states array.`);
  const states = statesRaw.map((v: unknown) => {
    const x = Number(v);
    if (!Number.isFinite(x)) throw new Error(`Observation ${i + 1} contains non-finite state values.`);
    return x;
  });
  if (!states.length) throw new Error(`Observation ${i + 1} has an empty states array.`);
  const obs: StoredObservation = {
    label: String(raw.label ?? `Observation ${i + 1}`).slice(0, 120),
    A: fin(raw.A, 0),
    w0: fin(raw.w0, 0),
    psi: fin(raw.psi, PI / 2),
    states,
  };
  if (raw.true_internal && typeof raw.true_internal === "object") {
    obs.true_internal = {
      Sp4: fin(raw.true_internal.Sp4, 1),
      Beta: fin(raw.true_internal.Beta, 0),
      tau_b: fin(raw.true_internal.tau_b, 0),
      tau_s: fin(raw.true_internal.tau_s, 0),
    };
  }
  return obs;
}

export function normalizePass(raw: any, i: number): PassConfig {
  const params = Array.isArray(raw?.params)
    ? raw.params.filter((k: unknown) => PARAM_KEYS.includes(k as InferParamKey))
    : [];
  const fixed: Partial<Record<InferParamKey, number>> = {};
  if (raw?.fixed && typeof raw.fixed === "object") {
    for (const key of PARAM_KEYS) {
      if (raw.fixed[key] != null && Number.isFinite(Number(raw.fixed[key]))) {
        fixed[key] = Number(raw.fixed[key]);
      }
    }
  }
  const filter = FILTERS.includes(raw?.filter) ? raw.filter : "all";
  return {
    name: String(raw?.name ?? `Pass ${i + 1}`).slice(0, 80),
    params: Array.from(new Set(params)) as InferParamKey[],
    filter,
    fixed,
  };
}

/** Parse an imported JSON file: config bundle, InferenceRequest, or observations. */
export function parseConfigImport(raw: unknown): { config: InferUiConfig; note: string } {
  if (Array.isArray(raw)) {
    const obs = raw.map((o, i) => normalizeObservation(o, i));
    const cfg = defaultConfig();
    cfg.targetSource = "observations";
    cfg.observations = obs;
    cfg.trueInternalKnown = false;
    estimateSimFromObservations(cfg);
    return { config: cfg, note: `Imported ${obs.length} observation(s).` };
  }
  if (!raw || typeof raw !== "object") throw new Error("Unrecognized JSON file.");
  const r = raw as Record<string, any>;
  if (r.type === "rheoflag-inference-config" && r.config) {
    const cfg = sanitizeConfig(r.config);
    return { config: cfg, note: "Imported inference configuration." };
  }
  if (r.config && typeof r.config === "object" && !r.target && !r.observations) {
    const cfg = sanitizeConfig(r.config);
    return { config: cfg, note: "Imported inference configuration." };
  }
  if (r.target && typeof r.target === "object" && Array.isArray(r.params)) {
    const cfg = defaultConfig();
    const t = r.target;
    cfg.targetSource = t.source === "observations" ? "observations" : "synthetic";
    if (t.sim && typeof t.sim === "object") {
      cfg.sim = {
        dynamic: Boolean(t.sim.dynamic),
        initial_kind: INITIAL_KINDS.includes(String(t.sim.initial_kind)) ? String(t.sim.initial_kind) : cfg.sim.initial_kind,
        T_max: fin(t.sim.T_max, cfg.sim.T_max),
        N_T: clamp(Math.round(fin(t.sim.N_T, cfg.sim.N_T)), 2, 500),
      };
    }
    for (const key of PARAM_KEYS) {
      cfg.baseInternal[key] = fin(t.base_internal?.[key], cfg.baseInternal[key]);
      cfg.trueInternal[key] = fin(t.true_internal?.[key], cfg.trueInternal[key]);
    }
    cfg.trueInternalKnown = Boolean(t.true_internal);
    if (Array.isArray(t.conditions)) cfg.conditions = t.conditions.map((c: any, i: number) => normalizeCondition(c, i));
    if (Array.isArray(t.observations)) cfg.observations = t.observations.map((o: any, i: number) => normalizeObservation(o, i));
    for (const key of PARAM_KEYS) cfg.paramSettings[key].enabled = false;
    for (const p of r.params) {
      const key = p?.key as InferParamKey;
      if (!PARAM_KEYS.includes(key)) continue;
      cfg.paramSettings[key] = {
        key,
        enabled: true,
        guess: fin(p.guess, cfg.paramSettings[key].guess),
        lower: fin(p.lower, cfg.paramSettings[key].lower),
        upper: fin(p.upper, cfg.paramSettings[key].upper),
      };
    }
    if (Array.isArray(r.passes)) cfg.passes = r.passes.map((p: any, i: number) => normalizePass(p, i));
    if (r.optimizer && typeof r.optimizer === "object") {
      cfg.optimizer = {
        method: OPT_METHODS.includes(r.optimizer.method) ? r.optimizer.method : cfg.optimizer.method,
        max_iter: clamp(Math.round(fin(r.optimizer.max_iter, cfg.optimizer.max_iter)), 1, 100000),
        max_evals: clamp(Math.round(fin(r.optimizer.max_evals, cfg.optimizer.max_evals)), 1, 100000),
        starts: clamp(Math.round(fin(r.optimizer.starts, cfg.optimizer.starts)), 1, MAX_STARTS),
        seed: Math.round(fin(r.optimizer.seed, cfg.optimizer.seed)),
        time_budget_s: clamp(fin(r.optimizer.time_budget_s, cfg.optimizer.time_budget_s), 1, 3600),
      };
    }
    cfg.computeHessian = r.compute_hessian !== false;
    return { config: sanitizeConfig(cfg), note: "Imported inference request." };
  }
  if (Array.isArray(r.observations)) {
    const cfg = sanitizeConfig({ ...r, targetSource: "observations" });
    cfg.observations = r.observations.map((o: any, i: number) => normalizeObservation(o, i));
    if (!r.targetSource) cfg.targetSource = "observations";
    if (!r.trueInternalKnown && !r.trueInternal) cfg.trueInternalKnown = false;
    estimateSimFromObservations(cfg);
    return { config: cfg, note: `Imported ${cfg.observations.length} observation(s).` };
  }
  if (Array.isArray(r.conditions) && r.sim) {
    const cfg = sanitizeConfig({ ...r, targetSource: r.targetSource ?? "synthetic" });
    return { config: cfg, note: "Imported synthetic target configuration." };
  }
  const cfg = sanitizeConfig(r);
  return { config: cfg, note: "Imported configuration." };
}

function estimateSimFromObservations(cfg: InferUiConfig) {
  if (!cfg.observations.length) return;
  const len = cfg.observations[0].states.length;
  const sampleSize = FIXED.N + 2;
  if (len === sampleSize) {
    cfg.sim.dynamic = false;
  } else if (len % sampleSize === 0) {
    cfg.sim.dynamic = true;
    cfg.sim.N_T = len / sampleSize;
  }
}

export function encodeInferUrl(cfg: InferUiConfig): string {
  const params = new URLSearchParams();
  params.set("view", "infer");
  if (cfg.targetSource === "synthetic") {
    const slim: InferUiConfig = { ...cfg, observations: [] };
    params.set("config", JSON.stringify(slim));
  }
  return `?${params}`;
}

export function loadConfigFromUrl(): InferUiConfig {
  const raw = new URLSearchParams(location.search).get("config");
  if (!raw) return defaultConfig();
  try {
    return sanitizeConfig(JSON.parse(raw));
  } catch {
    return defaultConfig();
  }
}

function validateInternal(key: InferParamKey, value: number, label: string): string | null {
  if (!Number.isFinite(value)) return `${label}: ${paramLabelText[key]} must be finite.`;
  if (key === "Sp4" && value <= 0) return `${label}: Sp⁴ must be positive.`;
  if (key !== "Sp4" && value < 0) return `${label}: ${paramLabelText[key]} must be ≥ 0.`;
  return null;
}

export function expectedObservationLength(sim: InferSimSettings): number {
  return (FIXED.N + 2) * (sim.dynamic ? Math.round(sim.N_T) : 1);
}

export function buildRequest(cfg: InferUiConfig): InferenceRequest {
  const sim: InferSimSettings = {
    dynamic: cfg.sim.dynamic,
    initial_kind: cfg.sim.initial_kind,
    T_max: Number(cfg.sim.T_max),
    N_T: Math.round(Number(cfg.sim.N_T)),
  };
  if (!Number.isFinite(sim.T_max) || sim.T_max <= 0) throw new Error("T_max must be > 0.");
  if (!INITIAL_KINDS.includes(sim.initial_kind)) throw new Error("Unknown initial condition.");
  if (sim.dynamic) {
    if (!(sim.N_T >= 2 && sim.N_T <= 500)) throw new Error("N_T must be between 2 and 500 in dynamic mode.");
  } else {
    sim.N_T = Math.max(2, sim.N_T || 50);
  }

  const params: InferParamConfig[] = [];
  for (const key of PARAM_KEYS) {
    const s = cfg.paramSettings[key];
    if (!s.enabled) continue;
    if (![s.guess, s.lower, s.upper].every(Number.isFinite)) {
      throw new Error(`${paramLabelText[key]}: guess, lower and upper bounds must be finite.`);
    }
    if (!(s.lower < s.upper)) throw new Error(`${paramLabelText[key]}: lower bound must be less than upper bound.`);
    if (s.guess < s.lower || s.guess > s.upper) {
      throw new Error(`${paramLabelText[key]}: initial guess must lie within bounds.`);
    }
    const lbErr = validateInternal(key, s.lower, `Parameter ${paramLabelText[key]}`);
    if (lbErr) throw new Error(lbErr);
    params.push({ key, guess: s.guess, lower: s.lower, upper: s.upper });
  }
  if (!params.length) throw new Error("Select at least one parameter to infer.");

  let target: InferenceRequest["target"];
  if (cfg.targetSource === "synthetic") {
    if (!cfg.conditions.length) throw new Error("Add at least one synthetic observation condition.");
    for (const [i, c] of cfg.conditions.entries()) {
      if (![c.A, c.w0, c.psi].every(Number.isFinite)) throw new Error(`Condition ${i + 1} needs finite A, ω₀ and ψ.`);
      if (c.A < 0) throw new Error(`Condition ${i + 1}: A must be ≥ 0.`);
      if (c.w0 < 0) throw new Error(`Condition ${i + 1}: ω₀ must be ≥ 0.`);
    }
    for (const key of PARAM_KEYS) {
      const err = validateInternal(key, cfg.trueInternal[key], "True internal parameter");
      if (err) throw new Error(err);
    }
    target = {
      source: "synthetic",
      sim,
      base_internal: { ...cfg.baseInternal },
      true_internal: { ...cfg.trueInternal },
      conditions: cfg.conditions.map((c, i) => ({
        label: c.label || `Condition ${i + 1}`, A: c.A, w0: c.w0, psi: c.psi,
      })),
    };
  } else {
    if (!cfg.observations.length) {
      throw new Error("No observations: run a forward simulation and capture it, or import observations JSON/CSV.");
    }
    for (const key of PARAM_KEYS) {
      const err = validateInternal(key, cfg.baseInternal[key], "Background internal parameter");
      if (err) throw new Error(err);
      if (cfg.trueInternalKnown) {
        const errT = validateInternal(key, cfg.trueInternal[key], "True internal parameter");
        if (errT) throw new Error(errT);
      }
    }
    const expectedLen = expectedObservationLength(sim);
    for (const [i, o] of cfg.observations.entries()) {
      if (!Number.isFinite(o.A) || !Number.isFinite(o.w0) || !Number.isFinite(o.psi)) {
        throw new Error(`Observation ${i + 1} needs finite A, ω₀ and ψ.`);
      }
      if (o.A < 0 || o.w0 < 0) throw new Error(`Observation ${i + 1}: A and ω₀ must be ≥ 0.`);
      if (o.states.length !== expectedLen) {
        throw new Error(
          `Observation ${i + 1} has ${o.states.length} state values; the current simulation settings expect ${expectedLen} ` +
          `(${FIXED.N + 2}${sim.dynamic ? ` × N_T=${sim.N_T}` : ""}). Match the mode, N_T and T_max of the captured run.`,
        );
      }
    }
    target = {
      source: "observations",
      sim,
      base_internal: { ...cfg.baseInternal },
      true_internal: cfg.trueInternalKnown ? { ...cfg.trueInternal } : null,
      observations: cfg.observations.map((o, i) => ({
        label: o.label || `Observation ${i + 1}`, A: o.A, w0: o.w0, psi: o.psi, states: o.states,
      })),
    };
  }

  if (!cfg.passes.length) throw new Error("Add at least one inference pass.");
  if (cfg.passes.length > MAX_PASSES) throw new Error(`At most ${MAX_PASSES} passes are supported.`);
  const enabled = new Set(params.map((p) => p.key));
  const passes = cfg.passes.map((p, i) => {
    const name = (p.name || `Pass ${i + 1}`).trim().slice(0, 80);
    if (!p.params.length) throw new Error(`Pass ${name}: select at least one parameter.`);
    const pkeys = p.params.filter((k) => enabled.has(k));
    if (pkeys.length !== p.params.length) throw new Error(`Pass ${name}: references a parameter that is not enabled for inference.`);
    if (new Set(pkeys).size !== pkeys.length) throw new Error(`Pass ${name}: lists a parameter more than once.`);
    const fixed: Record<string, number> = {};
    for (const key of PARAM_KEYS) {
      const raw = p.fixed[key];
      if (raw == null) continue;
      if (pkeys.includes(key)) throw new Error(`Pass ${name}: cannot both infer and fix ${paramLabelText[key]}.`);
      const v = Number(raw);
      const err = validateInternal(key, v, `Pass ${name}`);
      if (err) throw new Error(err);
      fixed[key] = v;
    }
    return { name, params: pkeys, filter: p.filter, fixed };
  });

  const o = cfg.optimizer;
  if (!OPT_METHODS.includes(o.method)) throw new Error("Unknown optimizer method.");
  if (!(Number.isFinite(o.max_iter) && o.max_iter >= 1)) throw new Error("max_iter must be ≥ 1.");
  if (!(Number.isFinite(o.max_evals) && o.max_evals >= 1)) throw new Error("max_evals must be ≥ 1.");
  if (!(Number.isFinite(o.time_budget_s) && o.time_budget_s > 0)) throw new Error("Time budget must be > 0.");
  if (!(Number.isInteger(o.starts) && o.starts >= 1 && o.starts <= MAX_STARTS)) throw new Error(`Multistart count must be 1–${MAX_STARTS}.`);
  const optimizer: OptimizerConfig = {
    method: o.method,
    max_iter: Math.round(o.max_iter),
    max_evals: Math.round(o.max_evals),
    starts: Math.round(o.starts),
    seed: Math.round(o.seed),
    time_budget_s: o.time_budget_s,
  };
  return {
    target,
    params,
    passes,
    optimizer,
    compute_hessian: cfg.computeHessian,
  };
}

// ---------------------------------------------------------------------------
// CSV / JSON observation IO
// ---------------------------------------------------------------------------
export function parseCsv(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let field = "";
  let inQuotes = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') { field += '"'; i++; } else inQuotes = false;
      } else field += ch;
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(field); field = "";
    } else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && text[i + 1] === "\n") i++;
      row.push(field); field = "";
      if (row.some((v) => v.trim() !== "")) rows.push(row);
      row = [];
    } else field += ch;
  }
  row.push(field);
  if (row.some((v) => v.trim() !== "")) rows.push(row);
  return rows;
}

const csvCell = (v: string | number) => {
  const s = String(v);
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
};

export function importObservationsCsv(text: string): StoredObservation[] {
  const rows = parseCsv(text);
  if (rows.length < 2) throw new Error("CSV needs a header row and at least one observation row.");
  const header = rows[0].map((h) => h.trim().toLowerCase());
  const find = (...names: string[]) => header.findIndex((h) => names.includes(h));
  const idxLabel = find("label", "name");
  const idxA = find("a", "amplitude");
  const idxW0 = find("w0", "omega0", "omega_0");
  const idxPsi = find("psi", "angle");
  const idxStates = find("states", "state", "x");
  const known = new Set([idxLabel, idxA, idxW0, idxPsi, idxStates].filter((i) => i >= 0));
  const stateCols = header.map((_, i) => i).filter((i) => !known.has(i));
  if (idxStates < 0 && !stateCols.length) throw new Error("CSV needs state columns (s0, s1, …) or a 'states' column.");
  if (idxA < 0 || idxW0 < 0 || idxPsi < 0) {
    throw new Error("CSV header must include A, w0 and psi columns (optionally label).");
  }
  const obs: StoredObservation[] = [];
  for (let r = 1; r < rows.length; r++) {
    const row = rows[r];
    const parseAt = (idx: number, fallback: number, name: string) => {
      if (idx < 0 || row[idx] == null || row[idx].trim() === "") return fallback;
      const v = Number(row[idx]);
      if (!Number.isFinite(v)) throw new Error(`Row ${r}: invalid ${name} value ${row[idx]}.`);
      return v;
    };
    const A = parseAt(idxA, 0, "A");
    const w0 = parseAt(idxW0, 0, "w0");
    const psi = parseAt(idxPsi, PI / 2, "psi");
    let states: number[];
    if (stateCols.length) {
      states = stateCols.map((i) => {
        const v = Number(row[i]);
        if (!Number.isFinite(v)) throw new Error(`Row ${r}: invalid state value ${row[i] ?? ""}.`);
        return v;
      });
    } else {
      const tokens = String(row[idxStates] ?? "").trim().split(/[;\s]+/).filter(Boolean);
      states = tokens.map((t) => {
        const v = Number(t);
        if (!Number.isFinite(v)) throw new Error(`Row ${r}: invalid state value ${t}.`);
        return v;
      });
    }
    if (!states.length) throw new Error(`Row ${r}: no state values.`);
    obs.push({
      label: idxLabel >= 0 && row[idxLabel] ? row[idxLabel].trim() : `Observation ${r}`,
      A, w0, psi, states,
    });
  }
  if (!obs.length) throw new Error("CSV contains no observation rows.");
  const len = obs[0].states.length;
  if (obs.some((o) => o.states.length !== len)) {
    throw new Error("All observations in a CSV must have the same number of state values.");
  }
  if (len % (FIXED.N + 2) !== 0) {
    throw new Error(`State vector length ${len} is not a multiple of N+2 = ${FIXED.N + 2}.`);
  }
  return obs;
}

export function observationsToCsv(obs: { label: string; A: number; w0: number; psi: number; states: ArrayLike<number> }[]): string {
  if (!obs.length) throw new Error("No observations to export.");
  const len = obs[0].states.length;
  if (obs.some((o) => o.states.length !== len)) throw new Error("Observations have different state-vector lengths.");
  const head = ["label", "A", "w0", "psi", ...Array.from({ length: len }, (_, i) => `s${i}`)];
  const lines = [head.join(",")];
  for (const o of obs) {
    const row: (string | number)[] = [csvCell(o.label), o.A, o.w0, o.psi];
    for (let i = 0; i < len; i++) row.push(Number(o.states[i]).toPrecision(10));
    lines.push(row.join(","));
  }
  return lines.join("\n") + "\n";
}

// ---------------------------------------------------------------------------
// Result normalization + formatting
// ---------------------------------------------------------------------------
export function toF64(x: unknown): Float64Array {
  if (x instanceof Float64Array) return x;
  if (ArrayBuffer.isView(x)) {
    const view = x as ArrayBufferView;
    return new Float64Array(view.buffer.slice(view.byteOffset, view.byteOffset + view.byteLength));
  }
  if (Array.isArray(x)) return Float64Array.from(x, (v) => Number(v));
  if (x && typeof x === "object" && typeof (x as any).length === "number") {
    return Float64Array.from(Array.from(x as ArrayLike<unknown>), (v) => Number(v));
  }
  return new Float64Array();
}

export function hasPack(p: unknown): p is PackedWithLoss {
  return !!p && typeof p === "object" && (p as any).nodes instanceof Float64Array && (p as any).nodes.length > 0;
}

function normalizePacked(p: any): PackedStates & { loss?: number | null } {
  return {
    states: toF64(p.states),
    states_shape: Array.isArray(p.states_shape) ? p.states_shape.map(Number) : [],
    nodes: toF64(p.nodes),
    nodes_shape: Array.isArray(p.nodes_shape) ? p.nodes_shape.map(Number) : [],
    theta: toF64(p.theta),
    theta_shape: Array.isArray(p.theta_shape) ? p.theta_shape.map(Number) : [],
    loss: p.loss ?? null,
  };
}

export function normalizeInferenceResult(raw: any): InferenceResult {
  const observations: ObservationResult[] = (raw.observations ?? []).map((o: any) => {
    const base = normalizePacked(o);
    const obs: ObservationResult = {
      states: base.states,
      states_shape: base.states_shape,
      nodes: base.nodes,
      nodes_shape: base.nodes_shape,
      theta: base.theta,
      theta_shape: base.theta_shape,
      label: String(o.label ?? "Observation"),
      A: Number(o.A ?? 0),
      w0: Number(o.w0 ?? 0),
      psi: Number(o.psi ?? PI / 2),
      initial: { loss: null },
      inferred: { loss: null },
    };
    if (o.initial && o.initial.nodes != null) {
      obs.initial = normalizePacked(o.initial) as PackedWithLoss;
    }
    if (o.inferred && o.inferred.nodes != null) {
      obs.inferred = normalizePacked(o.inferred) as PackedWithLoss;
    }
    return obs;
  });
  const passes: PassOut[] = raw.passes ?? [];
  return { ...raw, observations, passes } as InferenceResult;
}

export function fmtNum(v: number | null | undefined, digits = 6): string {
  if (v == null || !Number.isFinite(v)) return "—";
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a < 1e-3 || a >= 1e5) return v.toExponential(3);
  return Number(v.toPrecision(digits)).toString();
}

export function fmtSci(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return "—";
  return v.toExponential(3);
}

export function jsonSafe(value: unknown): unknown {
  if (value == null) return value;
  if (typeof value === "number") return Number.isFinite(value) ? value : null;
  if (ArrayBuffer.isView(value)) return Array.from(value as unknown as ArrayLike<number>);
  if (Array.isArray(value)) return value.map(jsonSafe);
  if (typeof value === "object") {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) out[k] = jsonSafe(v);
    return out;
  }
  return value;
}

export function downloadText(name: string, text: string, mime: string) {
  const blob = new Blob([text], { type: mime });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}
