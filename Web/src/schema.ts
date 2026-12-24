import specData from "./paramSpec.generated.json";
import type { FixedParams, ParamSpec } from "./types";

interface SpecFile {
  fixed: FixedParams;
  maxN_T: number;
  params: ParamSpec[];
}

const file = specData as unknown as SpecFile;
export const FIXED: FixedParams = file.fixed;
export const SPECS: ParamSpec[] = file.params;

/** Display value = physical / display_scale (psi is shown in units of pi). */
export const toDisplay = (s: ParamSpec, physical: number) => physical / s.display_scale;
export const toPhysical = (s: ParamSpec, display: number) => display * s.display_scale;

const SLIDER_STEPS = 1000;

export function valueToSlider(s: ParamSpec, physical: number): number {
  const v = toDisplay(s, physical);
  if (s.log) {
    if (s.allow_zero && v <= 0) return 0;
    const f = (Math.log(Math.max(v, s.lo)) - Math.log(s.lo)) / (Math.log(s.hi) - Math.log(s.lo));
    const base = s.allow_zero ? 1 : 0;
    return Math.round(base + f * (SLIDER_STEPS - base));
  }
  const f = (v - s.lo) / (s.hi - s.lo || 1);
  return Math.round(Math.min(1, Math.max(0, f)) * SLIDER_STEPS);
}

export function sliderToValue(s: ParamSpec, slider: number): number {
  let display: number;
  if (s.log) {
    if (s.allow_zero && slider <= 0) {
      display = 0;
    } else {
      const base = s.allow_zero ? 1 : 0;
      const f = (slider - base) / Math.max(1, SLIDER_STEPS - base);
      display = Math.exp(Math.log(s.lo) + f * (Math.log(s.hi) - Math.log(s.lo)));
    }
  } else {
    display = s.lo + ((s.hi - s.lo) * slider) / SLIDER_STEPS;
  }
  let physical = toPhysical(s, display);
  if (s.integer) physical = Math.round(physical);
  return physical;
}

export function formatValue(s: ParamSpec, physical: number): string {
  const v = toDisplay(s, physical);
  if (s.integer) return String(Math.round(v));
  if (v !== 0 && (Math.abs(v) < 1e-3 || Math.abs(v) >= 1e6)) return v.toExponential(2);
  return Number(v.toFixed(s.decimals)).toString();
}

export function defaults(): Record<string, number> {
  const out: Record<string, number> = {};
  for (const s of SPECS) out[s.key] = s.default;
  return out;
}
