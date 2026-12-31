import katex from "katex";
import "katex/dist/katex.min.css";
import { EngineClient } from "../engineClient";
import type { SimParams } from "../types";
import showcaseDataRaw from "./forwardShowcase.generated.json";
import { renderSiteFooter, renderSiteHeader } from "./siteChrome";
import {
  FlowDial,
  TipChart,
  boundsEqual,
  chooseFlowLayout,
  computeWorldBounds,
  drawFilament,
  filamentCanvasSize,
  frameAt,
  scaleAxisAround,
  timeAt,
  traceFromPreset,
  traceFromResult,
  wheelZoomFactor,
  type FlowLayout,
  type TraceData,
  type WorldBounds,
} from "./charts";
import {
  FORWARD_PARAM_KEYS,
  PARAM_DEFS,
  clampParam,
  cloneParams,
  findMatchingPreset,
  formatInput,
  formatValue,
  initialShapeNodes,
  paramsEqual,
  parseNumeric,
  sliderBounds,
  sliderToValue,
  valueToSlider,
  type ForwardParams,
  type InitialKind,
  type ParamDef,
  type ParamKey,
  type PresetDef,
  type ShowcaseData,
  type TipScale,
} from "./params";

const DATA = showcaseDataRaw as unknown as ShowcaseData;
const PRESETS = DATA.presets;
const N_SEG = DATA.fixed.N;
const BENT_STATE = DATA.bent.state;
const PLAY_DURATION_MS = 6500;

type ActiveKind = "preset" | "custom-result" | "pending";

interface NumericControl {
  def: ParamDef;
  row: HTMLElement;
  range: HTMLInputElement;
  num: HTMLInputElement;
}

interface CustomResult {
  id: number;
  params: ForwardParams;
  trace: TraceData;
}

interface PreviousCustomDisplay {
  custom: CustomResult;
  frameF: number;
  viewBounds: WorldBounds | null;
  requestedScale: TipScale;
}

interface RunMessage {
  kind: "info" | "error";
  text: string;
}

function byId<T extends HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error(`Missing element #${id}`);
  return node as T;
}

function setText(node: HTMLElement, text: string): void {
  if (node.textContent !== text) node.textContent = text;
}

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function mountForwardShowcase(root: HTMLElement): void {
  root.innerHTML = `
    ${renderSiteHeader("forward")}

    <div class="showcase-app" id="showcaseApp">
      <section class="preset-rail" aria-label="Presets">
        <div class="preset-rail-head">
          <h2>Presets</h2>
          <span class="hint">Precomputed · instant switch</span>
        </div>
        <div class="preset-list" id="presetList"></div>
      </section>

      <main class="workbench">
        <aside class="workbench-setup">
          <section class="panel-card params-card">
            <div class="section-head">
              <h2>Parameters</h2>
              <span class="state-pill" id="modifiedBadge">Preset</span>
            </div>

            <div class="segmented-label">Simulation mode</div>
            <div class="segmented" id="modeToggle" role="group" aria-label="Simulation mode">
              <button type="button" class="seg-btn" data-mode="static" aria-pressed="false">Static</button>
              <button type="button" class="seg-btn" data-mode="dynamic" aria-pressed="false">Dynamic</button>
            </div>

            <div class="segmented-label">Initial shape</div>
            <div class="segmented" id="shapeToggle" role="group" aria-label="Initial shape">
              <button type="button" class="seg-btn" data-shape="Straight" aria-pressed="false">Straight</button>
              <button type="button" class="seg-btn" data-shape="Bent" aria-pressed="false">Bent</button>
            </div>

            <div class="params-list" id="paramControls"></div>

            <div class="static-note" id="staticNote">
              Static mode solves for equilibrium directly. The time grid is bypassed
              and ω₀ is fixed to 0.
            </div>

            <div class="time-grid" id="timeGrid">
              <div class="time-grid-title">Time grid</div>
              <div class="params-list" id="timeControls"></div>
            </div>

            <div class="run-actions">
              <button type="button" class="btn primary" id="runBtn">Run</button>
              <button type="button" class="btn danger" id="cancelBtn" hidden>Cancel</button>
            </div>
            <div class="run-status" id="runStatus" role="status" aria-live="polite"></div>
            <div class="engine-pill" id="enginePill" role="status" aria-live="polite">
              <span class="engine-dot" id="engineDot"></span>
              <span class="engine-copy">
                <strong id="engineTitle">Python engine</strong>
                <span id="engineDetail">Starting in the background…</span>
              </span>
            </div>
          </section>
        </aside>

        <section class="workbench-stage stage">
          <div class="panel-card result-head">
            <div class="result-copy">
              <div class="eyebrow" id="resultSource">Preset</div>
              <h2 id="resultTitle">—</h2>
              <p id="resultDescription"></p>
            </div>
            <div class="result-side">
              <span class="state-pill" id="resultBadge">Stored preset</span>
              <span class="meta" id="elapsedText"></span>
            </div>
          </div>

          <div class="panel-card plot-card">
            <div class="card-title-row">
              <div class="card-title">
                <h3>Filament</h3>
                <span class="meta">deformed shape</span>
              </div>
              <div class="card-tools">
                <span class="meta" id="frameMeta"></span>
                <button type="button" class="view-reset-btn" id="filamentResetBtn" hidden>Reset view</button>
              </div>
            </div>
            <div class="filament-wrap" id="filamentWrap">
              <canvas id="filamentCanvas" aria-label="Filament shape playback"></canvas>
              <div class="flow-dial-card" id="flowCard" title="Flow direction dial · orange: steady imposed flow; purple: instantaneous oscillatory flow">
                <canvas id="flowDial" aria-label="Flow direction dial"></canvas>
                <div class="flow-dial-caption">
                  <span id="flowNow">steady</span>
                </div>
              </div>
            </div>
            <div class="playback">
              <button type="button" class="btn small play-btn" id="playBtn">Play</button>
              <input type="range" id="timeSlider" class="time-slider" min="0" max="0" step="1" value="0" aria-label="Playback time" />
              <span class="playback-readout" id="playbackReadout">—</span>
            </div>
          </div>

          <div class="panel-card tip-card">
            <div class="card-title-row">
              <div class="card-title">
                <h3>Tip trajectory</h3>
                <span class="meta">y<sub>tip</sub>(t)</span>
              </div>
              <div class="card-tools">
                <button type="button" class="view-reset-btn" id="tipResetBtn" hidden>Reset view</button>
                <div class="segmented compact" id="scaleToggle" role="group" aria-label="Tip chart scale">
                  <button type="button" class="seg-btn" data-scale="linear" aria-pressed="false">Linear</button>
                  <button type="button" class="seg-btn" data-scale="log" aria-pressed="false">Log</button>
                </div>
              </div>
            </div>
            <p class="scale-note" id="scaleNote" hidden></p>
            <div class="tip-chart-area">
              <div class="tip-chart-host" id="tipChart"></div>
              <div class="chart-empty" id="tipEmpty">Select a preset or press Run.</div>
            </div>
          </div>

        </section>
      </main>

      <footer class="info-footer">
        <details class="info-disclosure">
          <summary>Model &amp; engine info</summary>
          <div class="info-grid">
            <p>
              <strong>Fixed model</strong><br>
              <span class="fixed-model-pill">
                N = ${DATA.fixed.N}, k₀ = 1e12, γ = 2, ψ = π/2,
                T<sub>sim,max</sub> = ${formatValue(DATA.fixed.T_sim_max)} s ·
                τ<sub>b</sub> = τ<sub>s</sub> = τ / 2 ·
                f₀ = ω₀ / (2π)
              </span>
            </p>
            <p>
              <strong>Browser engine</strong><br>
              Presets are served as static data. Custom runs use Pyodide + NumPy/SciPy
              locally in your browser, with no server compute.
            </p>
          </div>
        </details>
      </footer>
    </div>

    ${renderSiteFooter("forward")}
  `;

  const appEl = byId<HTMLDivElement>("showcaseApp");
  const presetListEl = byId<HTMLDivElement>("presetList");
  const paramControlsEl = byId<HTMLDivElement>("paramControls");
  const timeControlsEl = byId<HTMLDivElement>("timeControls");
  const timeGridEl = byId<HTMLDivElement>("timeGrid");
  const staticNoteEl = byId<HTMLDivElement>("staticNote");
  const modifiedBadgeEl = byId<HTMLSpanElement>("modifiedBadge");
  const runBtn = byId<HTMLButtonElement>("runBtn");
  const cancelBtn = byId<HTMLButtonElement>("cancelBtn");
  const runStatusEl = byId<HTMLDivElement>("runStatus");
  const engineDotEl = byId<HTMLSpanElement>("engineDot");
  const engineTitleEl = byId<HTMLElement>("engineTitle");
  const engineDetailEl = byId<HTMLSpanElement>("engineDetail");
  const resultSourceEl = byId<HTMLDivElement>("resultSource");
  const resultTitleEl = byId<HTMLHeadingElement>("resultTitle");
  const resultDescEl = byId<HTMLParagraphElement>("resultDescription");
  const resultBadgeEl = byId<HTMLSpanElement>("resultBadge");
  const elapsedTextEl = byId<HTMLSpanElement>("elapsedText");
  const frameMetaEl = byId<HTMLSpanElement>("frameMeta");
  const filamentWrapEl = byId<HTMLDivElement>("filamentWrap");
  const filamentResetBtn = byId<HTMLButtonElement>("filamentResetBtn");
  const filamentCanvas = byId<HTMLCanvasElement>("filamentCanvas");
  const flowCardEl = byId<HTMLDivElement>("flowCard");
  const flowDialCanvas = byId<HTMLCanvasElement>("flowDial");
  const flowNowEl = byId<HTMLSpanElement>("flowNow");
  const playBtn = byId<HTMLButtonElement>("playBtn");
  const timeSlider = byId<HTMLInputElement>("timeSlider");
  const playbackReadoutEl = byId<HTMLSpanElement>("playbackReadout");
  const scaleNoteEl = byId<HTMLParagraphElement>("scaleNote");
  const tipChartHost = byId<HTMLDivElement>("tipChart");
  const tipEmptyEl = byId<HTMLDivElement>("tipEmpty");
  const tipResetBtn = byId<HTMLButtonElement>("tipResetBtn");

  const flowDial = new FlowDial(flowDialCanvas, flowNowEl, DATA.fixed.psi);
  const tipChart = new TipChart(tipChartHost, (modified) => {
    tipResetBtn.hidden = !modified;
  });
  const engine = new EngineClient();

  let params: ForwardParams = cloneParams(PRESETS[0].params);
  let requestedScale: TipScale = PRESETS[0].defaultScale;
  let sourcePresetId: string = PRESETS[0].id;
  let lastMatchedPresetId: string | null = null;
  let activeKind: ActiveKind = "pending";
  let activePreset: PresetDef | null = null;
  let activeTrace: TraceData | null = null;
  let shownTrace: TraceData | null = null;
  let shownParams: ForwardParams | null = null;
  let customResult: CustomResult | null = null;
  let customSeq = 0;
  let displayBounds: WorldBounds | null = null;
  let viewBounds: WorldBounds | null = null;
  let filamentDrag: {
    pointerId: number;
    startX: number;
    startY: number;
    startBounds: WorldBounds;
  } | null = null;
  let displayInitialNodes: Float64Array | null = null;
  let pendingPreviewNodes = initialShapeNodes(params.initial_kind, N_SEG, BENT_STATE);
  let pendingBounds = computeWorldBounds(pendingPreviewNodes);
  let flowLayout: FlowLayout | null = null;
  let lastDisplayKey: string | null = null;
  let lastTipRenderKey: string | null = null;
  let frameF = 0;
  let playing = false;
  let rafId = 0;
  let lastTs = 0;
  let running = false;
  let runToken = 0;
  let runPreviousCustom: PreviousCustomDisplay | null = null;
  let runMessage: RunMessage | null = null;
  let engineState: "loading" | "ready" | "error" = "loading";
  let engineStage = "Starting Python engine in the background…";

  const controls = new Map<ParamKey, NumericControl>();
  let dtNum: HTMLInputElement | null = null;

  // --------------------------------------------------------------------- DOM
  presetListEl.innerHTML = PRESETS.map((preset, index) => `
    <button type="button" class="preset-card" data-preset="${escapeHtml(preset.id)}" aria-pressed="false">
      <span class="preset-index">${String(index + 1).padStart(2, "0")}</span>
      <span class="preset-body">
        <span class="preset-name">${escapeHtml(preset.name)}</span>
        <span class="preset-summary">${escapeHtml(preset.summary)}</span>
      </span>
    </button>
  `).join("");

  function createParamControl(def: ParamDef, parent: HTMLElement): NumericControl {
    const row = document.createElement("div");
    row.className = `param-row${def.zero ? " has-zero" : ""}`;
    row.dataset.param = def.key;
    const bounds = sliderBounds(def);
    row.innerHTML = `
      <div class="param-head">
        <label for="num-${def.key}">
          <span class="param-sym">${def.symbol}</span>
          <span class="param-label">${def.label}</span>
        </label>
        <input class="num-input" id="num-${def.key}" type="text" inputmode="decimal" autocomplete="off" spellcheck="false" />
      </div>
      <input class="range-input" id="range-${def.key}" type="range" min="${bounds.min}" max="${bounds.max}" step="${bounds.step}" aria-label="${def.label}" />
    `;
    parent.appendChild(row);
    if (def.symbolLatex) {
      const sym = row.querySelector<HTMLSpanElement>(".param-sym");
      if (sym) {
        sym.classList.add("is-latex");
        katex.render(def.symbolLatex, sym, { throwOnError: false });
      }
    }
    const range = row.querySelector<HTMLInputElement>(`#range-${def.key}`);
    const num = row.querySelector<HTMLInputElement>(`#num-${def.key}`);
    if (!range || !num) throw new Error(`Failed to create control ${def.key}`);
    const control: NumericControl = { def, row, range, num };
    controls.set(def.key, control);
    return control;
  }

  for (const key of FORWARD_PARAM_KEYS) {
    const def = PARAM_DEFS[key];
    createParamControl(def, paramControlsEl);
  }
  createParamControl(PARAM_DEFS.T_max, timeControlsEl);
  createParamControl(PARAM_DEFS.N_T, timeControlsEl);
  {
    const row = document.createElement("div");
    row.className = "param-row";
    row.dataset.param = "dT";
    row.innerHTML = `
      <div class="param-head">
        <label for="num-dT">
          <span class="param-sym">dT</span>
          <span class="param-label">Time step</span>
        </label>
        <input class="num-input" id="num-dT" type="text" inputmode="decimal" autocomplete="off" spellcheck="false" />
      </div>
      <div class="param-hint">Linked to T and N<sub>T</sub>: dT = T / (N<sub>T</sub> − 1)</div>
    `;
    timeControlsEl.appendChild(row);
    dtNum = row.querySelector<HTMLInputElement>("#num-dT");
  }

  const modeButtons = Array.from(document.querySelectorAll<HTMLButtonElement>("#modeToggle .seg-btn"));
  const shapeButtons = Array.from(document.querySelectorAll<HTMLButtonElement>("#shapeToggle .seg-btn"));
  const scaleButtons = Array.from(document.querySelectorAll<HTMLButtonElement>("#scaleToggle .seg-btn"));
  const presetButtons = Array.from(presetListEl.querySelectorAll<HTMLButtonElement>(".preset-card"));

  // ------------------------------------------------------------------ helpers
  function setNumericParam(key: ParamKey, value: number): void {
    (params as unknown as Record<ParamKey, number>)[key] = value;
  }

  function syncControls(exclude: HTMLElement | null = null): void {
    for (const [key, control] of controls) {
      const value = Number((params as unknown as Record<ParamKey, number>)[key]);
      control.range.value = String(valueToSlider(control.def, value));
      if (control.num !== exclude) control.num.value = formatInput(value);
      const disabled = running || (key === "w0" && !params.dynamic);
      control.range.disabled = disabled;
      control.num.disabled = disabled;
      control.row.classList.toggle("is-disabled", disabled);
    }
    if (dtNum) {
      const dt = params.T_max / Math.max(1, params.N_T - 1);
      if (dtNum !== exclude) dtNum.value = formatInput(dt);
      dtNum.disabled = running;
      const row = dtNum.closest(".param-row");
      row?.classList.toggle("is-disabled", running);
    }
    for (const btn of modeButtons) {
      const active = (btn.dataset.mode === "dynamic") === params.dynamic;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
      btn.disabled = running;
    }
    for (const btn of shapeButtons) {
      const active = btn.dataset.shape === params.initial_kind;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
      btn.disabled = running;
    }
    timeGridEl.hidden = !params.dynamic;
    staticNoteEl.hidden = params.dynamic;
  }

  function traceKey(): string | null {
    if (activeKind === "preset" && activePreset) return `preset:${activePreset.id}`;
    if (activeKind === "custom-result" && customResult) return `custom:${customResult.id}`;
    return null;
  }

  function usesNormalizedTime(): boolean {
    return !!shownTrace
      && !shownTrace.static
      && !!shownParams
      && shownParams.dynamic
      && shownParams.w0 > 0;
  }

  function normalizedFrequency(): number | null {
    if (!usesNormalizedTime() || !shownParams) return null;
    return shownParams.w0 / (2 * Math.PI);
  }

  function setEngineState(state: "loading" | "ready" | "error", detail: string): void {
    engineState = state;
    engineStage = detail;
    engineDotEl.className = `engine-dot ${state}`;
    if (state === "ready") {
      engineTitleEl.textContent = "Python engine ready";
      engineDetailEl.textContent = "Background warm-up complete · custom runs enabled.";
    } else if (state === "error") {
      engineTitleEl.textContent = "Python engine unavailable";
      engineDetailEl.textContent = detail;
    } else {
      engineTitleEl.textContent = "Python engine";
      engineDetailEl.textContent = detail;
    }
    updateRunStatus();
  }

  function updateRunStatus(): void {
    runStatusEl.className = "run-status";
    if (running) {
      const detail = engineState === "ready" ? "Simulating custom parameters…" : `Preparing engine: ${engineStage}`;
      runStatusEl.textContent = detail;
      return;
    }
    if (runMessage) {
      runStatusEl.classList.add(runMessage.kind === "error" ? "error" : "info");
      runStatusEl.textContent = runMessage.text;
      return;
    }
    if (activeKind === "preset") {
      runStatusEl.textContent = "Showing stored preset data. Edit a parameter to enable Run.";
    } else if (activeKind === "custom-result") {
      runStatusEl.textContent = "Custom run complete.";
    } else {
      runStatusEl.textContent = "Parameters changed. Press Run to simulate.";
    }
  }

  function updatePresetCards(): void {
    for (const btn of presetButtons) {
      const id = btn.dataset.preset ?? "";
      const isActive = activeKind === "preset" && activePreset?.id === id;
      const isSource = activeKind !== "preset" && sourcePresetId === id;
      btn.classList.toggle("active", isActive);
      btn.classList.toggle("source", isSource);
      btn.setAttribute("aria-pressed", String(isActive));
      btn.disabled = running;
    }
  }

  function updateChrome(): void {
    appEl.classList.toggle("is-running", running);
    updatePresetCards();
    const presetIndex = activePreset
      ? PRESETS.findIndex((p) => p.id === activePreset?.id)
      : -1;

    if (running) {
      resultSourceEl.textContent = "CUSTOM RUN";
      resultTitleEl.textContent = "Custom simulation";
      resultDescEl.textContent = "Solving with the browser Python engine…";
      resultBadgeEl.textContent = "Running";
      resultBadgeEl.className = "state-pill pill-running";
      elapsedTextEl.textContent = "";
      modifiedBadgeEl.textContent = "Running";
      modifiedBadgeEl.className = "state-pill pill-running";
    } else if (activeKind === "preset" && activePreset) {
      resultSourceEl.textContent = `PRESET ${String(presetIndex + 1).padStart(2, "0")} / ${String(PRESETS.length).padStart(2, "0")}`;
      resultTitleEl.textContent = activePreset.name;
      resultDescEl.textContent = activePreset.description;
      resultBadgeEl.textContent = "Stored preset";
      resultBadgeEl.className = "state-pill pill-preset";
      elapsedTextEl.textContent = "Precomputed trace";
      modifiedBadgeEl.textContent = "Preset";
      modifiedBadgeEl.className = "state-pill pill-preset";
    } else if (activeKind === "custom-result") {
      const base = PRESETS.find((p) => p.id === sourcePresetId);
      resultSourceEl.textContent = "CUSTOM RUN";
      resultTitleEl.textContent = "Custom simulation";
      resultDescEl.textContent = base
        ? `Modified from ${base.name} and computed in your browser with the current parameters.`
        : "Computed in your browser with the current parameters.";
      resultBadgeEl.textContent = "Custom result";
      resultBadgeEl.className = "state-pill pill-custom";
      elapsedTextEl.textContent = activeTrace?.elapsed_s != null
        ? `Computed in ${formatValue(activeTrace.elapsed_s)} s`
        : "";
      modifiedBadgeEl.textContent = "Custom result";
      modifiedBadgeEl.className = "state-pill pill-custom";
    } else {
      resultSourceEl.textContent = "CUSTOM PARAMETERS";
      resultTitleEl.textContent = "Custom simulation";
      resultDescEl.textContent = "This parameter set is not a stored preset. Press Run to simulate it in your browser.";
      resultBadgeEl.textContent = "Modified";
      resultBadgeEl.className = "state-pill pill-modified";
      elapsedTextEl.textContent = "";
      modifiedBadgeEl.textContent = "Modified";
      modifiedBadgeEl.className = "state-pill pill-modified";
    }

    runBtn.disabled = running || activeKind === "preset";
    runBtn.textContent = running ? "Running…" : "Run";
    cancelBtn.hidden = !running;
    cancelBtn.disabled = !running;
    updateRunStatus();
  }

  function updateScaleToggle(activeScale: TipScale): void {
    for (const btn of scaleButtons) {
      const active = btn.dataset.scale === activeScale;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    }
  }

  function updateTipChart(): void {
    if (!shownTrace) {
      lastTipRenderKey = null;
      tipChart.destroy();
      tipEmptyEl.hidden = false;
      tipEmptyEl.textContent = running
        ? "Running simulation…"
        : "Press Run to compute the tip trajectory for this custom case.";
      scaleNoteEl.hidden = true;
      scaleNoteEl.textContent = "";
      updateScaleToggle(requestedScale);
      return;
    }
    const normalized = usesNormalizedTime();
    const f0 = normalizedFrequency();
    const xLabel = shownTrace.static
      ? "Static equilibrium"
      : normalized && f0 !== null
        ? "Normalized time f₀t"
        : "Time t";
    const renderKey = `${lastDisplayKey ?? "shown"}:${requestedScale}:${xLabel}`;
    if (renderKey === lastTipRenderKey) return;
    lastTipRenderKey = renderKey;
    tipEmptyEl.hidden = true;
    const displayTrace: TraceData = normalized && f0 !== null
      ? {
          ...shownTrace,
          time: shownTrace.time.map((value) => value * f0),
        }
      : shownTrace;
    const { effectiveScale, fallback } = tipChart.render(displayTrace, requestedScale, xLabel);
    updateScaleToggle(effectiveScale);
    if (fallback) {
      scaleNoteEl.hidden = false;
      scaleNoteEl.textContent = "Log scale needs positive y_tip values; using linear scale for this trace.";
    } else {
      scaleNoteEl.hidden = true;
      scaleNoteEl.textContent = "";
    }
  }

  function updatePlaybackReadout(t: number): void {
    if (!shownTrace) return;
    const f0 = normalizedFrequency();
    if (shownTrace.static) {
      playbackReadoutEl.textContent = "Static equilibrium";
    } else if (f0 !== null) {
      playbackReadoutEl.textContent = `f₀t = ${formatValue(t * f0)}`;
    } else {
      playbackReadoutEl.textContent = `t = ${formatValue(t)}`;
    }
  }

  function updatePlaybackBar(): void {
    const dynamicTrace = !!shownTrace && !shownTrace.static && shownTrace.nT > 1;
    playBtn.disabled = !dynamicTrace;
    timeSlider.disabled = !dynamicTrace;
    timeSlider.setAttribute(
      "aria-label",
      usesNormalizedTime() ? "Playback normalized time f₀t" : "Playback time",
    );
    timeSlider.max = dynamicTrace && shownTrace ? String(shownTrace.nT - 1) : "0";
    timeSlider.value = dynamicTrace ? String(Math.round(frameF)) : "0";
    if (dynamicTrace) {
      playBtn.textContent = playing ? "Pause" : "Play";
    } else {
      playBtn.textContent = shownTrace?.static ? "Static" : "Play";
    }
    if (shownTrace) {
      const f = shownTrace.static ? 0 : frameF;
      const t = shownTrace.static ? 0 : timeAt(shownTrace, f);
      updatePlaybackReadout(t);
    } else {
      playbackReadoutEl.textContent = running ? "Simulating…" : "Preview only · press Run to simulate";
    }
  }

  function stopPlayback(): void {
    playing = false;
    lastTs = 0;
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
  }

  function baseFilamentBounds(): WorldBounds | null {
    return shownTrace && displayBounds ? displayBounds : pendingBounds;
  }

  function currentFilamentBounds(): WorldBounds | null {
    return viewBounds ?? baseFilamentBounds();
  }

  function updateFilamentResetButton(): void {
    const base = baseFilamentBounds();
    const modified = !!viewBounds && !!base && !boundsEqual(viewBounds, base);
    filamentResetBtn.hidden = !modified;
  }

  function resetFilamentView(): void {
    viewBounds = null;
    if (shownTrace) {
      renderFrame(frameF);
    } else {
      renderPendingPreview();
    }
    updateFilamentResetButton();
  }

  function handleFilamentWheel(event: WheelEvent): void {
    const bounds = currentFilamentBounds();
    const base = baseFilamentBounds();
    const plot = flowLayout?.plot;
    if (!bounds || !base || !plot) return;
    const rect = filamentCanvas.getBoundingClientRect();
    const px = event.clientX - rect.left;
    const py = event.clientY - rect.top;
    if (px < plot.x || px > plot.x + plot.w || py < plot.y || py > plot.y + plot.h) {
      return;
    }
    event.preventDefault();
    const fx = Math.max(0, Math.min(1, (px - plot.x) / plot.w));
    const fy = Math.max(0, Math.min(1, (py - plot.y) / plot.h));
    const factor = wheelZoomFactor(event.deltaY, event.deltaMode);
    const anchorX = bounds.minX + fx * (bounds.maxX - bounds.minX);
    const anchorY = bounds.minY + (1 - fy) * (bounds.maxY - bounds.minY);
    const baseSpanX = Math.max(base.maxX - base.minX, 1e-12);
    const baseSpanY = Math.max(base.maxY - base.minY, 1e-12);
    const [minX, maxX] = scaleAxisAround(
      bounds.minX,
      bounds.maxX,
      anchorX,
      factor,
      Math.max(baseSpanX * 1e-4, 1e-12),
      Math.max(baseSpanX * 1e4, 1),
    );
    const [minY, maxY] = scaleAxisAround(
      bounds.minY,
      bounds.maxY,
      anchorY,
      factor,
      Math.max(baseSpanY * 1e-4, 1e-12),
      Math.max(baseSpanY * 1e4, 1),
    );
    viewBounds = { minX, maxX, minY, maxY };
    if (shownTrace) {
      renderFrame(frameF);
    } else {
      renderPendingPreview();
    }
    updateFilamentResetButton();
  }

  function handleFilamentPointerDown(event: PointerEvent): void {
    const bounds = currentFilamentBounds();
    const plot = flowLayout?.plot;
    if (!bounds || !plot) return;
    if (event.pointerType === "touch" || event.button !== 0) return;
    event.preventDefault();
    filamentDrag = {
      pointerId: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      startBounds: { ...bounds },
    };
    filamentWrapEl.classList.add("is-dragging");
    try {
      filamentCanvas.setPointerCapture(event.pointerId);
    } catch {
      // Pointer capture is best-effort; dragging still works while over the canvas.
    }
  }

  function handleFilamentPointerMove(event: PointerEvent): void {
    const drag = filamentDrag;
    const plot = flowLayout?.plot;
    if (!drag || !plot || event.pointerId !== drag.pointerId) return;
    event.preventDefault();
    const fx = (event.clientX - drag.startX) / Math.max(1, plot.w);
    const fy = (event.clientY - drag.startY) / Math.max(1, plot.h);
    const spanX = drag.startBounds.maxX - drag.startBounds.minX;
    const spanY = drag.startBounds.maxY - drag.startBounds.minY;
    viewBounds = {
      minX: drag.startBounds.minX - fx * spanX,
      maxX: drag.startBounds.maxX - fx * spanX,
      minY: drag.startBounds.minY + fy * spanY,
      maxY: drag.startBounds.maxY + fy * spanY,
    };
    if (shownTrace) {
      renderFrame(frameF);
    } else {
      renderPendingPreview();
    }
    updateFilamentResetButton();
  }

  function handleFilamentPointerUp(event: PointerEvent): void {
    const drag = filamentDrag;
    if (!drag || event.pointerId !== drag.pointerId) return;
    filamentDrag = null;
    filamentWrapEl.classList.remove("is-dragging");
    try {
      if (filamentCanvas.hasPointerCapture(event.pointerId)) {
        filamentCanvas.releasePointerCapture(event.pointerId);
      }
    } catch {
      // Ignore cleanup errors from pointer capture.
    }
  }

  function handleFilamentDoubleClick(event: MouseEvent): void {
    event.preventDefault();
    resetFilamentView();
  }

  function updateFlowLayout(): void {
    const { width, height } = filamentCanvasSize(filamentCanvas);
    const cardRect = flowCardEl.getBoundingClientRect();
    const cardWidth = cardRect.width || 154;
    const cardHeight = cardRect.height || 178;
    let bounds: WorldBounds;
    let nodes: ArrayLike<number>;
    let nT: number;
    let nNodes: number;
    if (shownTrace && displayBounds) {
      bounds = displayBounds;
      nodes = shownTrace.nodes;
      nT = shownTrace.static ? 1 : shownTrace.nT;
      nNodes = shownTrace.nNodes;
    } else {
      bounds = pendingBounds;
      nodes = pendingPreviewNodes;
      nT = 1;
      nNodes = N_SEG + 1;
    }
    flowLayout = chooseFlowLayout({
      width,
      height,
      cardWidth,
      cardHeight,
      bounds,
      nodes,
      nT,
      nNodes,
    });
    flowCardEl.style.left = `${flowLayout.x}px`;
    flowCardEl.style.top = `${flowLayout.y}px`;
  }

  function renderPendingPreview(): void {
    drawFilament(filamentCanvas, pendingPreviewNodes, N_SEG, {
      bounds: viewBounds ?? pendingBounds,
      plot: flowLayout?.plot,
      pending: true,
    });
    flowDial.render({
      amplitude: params.A,
      w0: params.dynamic ? params.w0 : 0,
      time: 0,
      staticMode: !params.dynamic,
    });
    frameMetaEl.textContent = running
      ? "Initial shape preview · simulation running"
      : "Initial shape preview";
    updateFilamentResetButton();
  }

  function renderFrame(f: number): void {
    if (!shownTrace || !displayBounds) {
      renderPendingPreview();
      return;
    }
    const frame = frameAt(shownTrace, f);
    drawFilament(filamentCanvas, frame, N_SEG, {
      bounds: viewBounds ?? displayBounds,
      plot: flowLayout?.plot,
      initialNodes: displayInitialNodes,
      showReference: !!displayInitialNodes,
      pending: false,
    });
    const t = shownTrace.static ? 0 : timeAt(shownTrace, f);
    const flowParams = shownParams ?? params;
    flowDial.render({
      amplitude: flowParams.A,
      w0: flowParams.dynamic ? flowParams.w0 : 0,
      time: t,
      staticMode: shownTrace.static,
    });
    if (shownTrace.static) {
      frameMetaEl.textContent = "Static equilibrium";
      updatePlaybackReadout(0);
    } else {
      const frameIndex = Math.min(shownTrace.nT, Math.round(f) + 1);
      frameMetaEl.textContent = `Frame ${frameIndex} / ${shownTrace.nT}`;
      updatePlaybackReadout(t);
      if (timeSlider.max !== String(shownTrace.nT - 1)) {
        timeSlider.max = String(shownTrace.nT - 1);
      }
      timeSlider.value = String(Math.round(f));
    }
    updateFilamentResetButton();
  }

  function playTick(ts: number): void {
    if (!playing || !shownTrace) return;
    const maxF = shownTrace.nT - 1;
    if (maxF <= 0) {
      stopPlayback();
      updatePlaybackBar();
      return;
    }
    if (!lastTs) lastTs = ts;
    const dt = Math.min(100, ts - lastTs);
    lastTs = ts;
    frameF += (dt / PLAY_DURATION_MS) * maxF;
    if (frameF >= maxF) {
      frameF = maxF;
      playing = false;
      lastTs = 0;
      rafId = 0;
      renderFrame(frameF);
      updatePlaybackBar();
      return;
    }
    renderFrame(frameF);
    rafId = requestAnimationFrame(playTick);
  }

  function startPlayback(): void {
    if (!shownTrace || shownTrace.static || shownTrace.nT <= 1) return;
    if (frameF >= shownTrace.nT - 1) frameF = 0;
    playing = true;
    lastTs = 0;
    updatePlaybackBar();
    rafId = requestAnimationFrame(playTick);
  }

  function refreshFromParams(exclude: HTMLElement | null = null): void {
    const matched = findMatchingPreset(PRESETS, params);
    if (matched) {
      if (matched.id !== lastMatchedPresetId) {
        requestedScale = matched.defaultScale;
      }
      lastMatchedPresetId = matched.id;
      sourcePresetId = matched.id;
      activePreset = matched;
      activeKind = "preset";
      activeTrace = traceFromPreset(matched.result);
    } else {
      lastMatchedPresetId = null;
      activePreset = null;
      if (customResult && paramsEqual(customResult.params, params)) {
        activeKind = "custom-result";
        activeTrace = customResult.trace;
      } else {
        activeKind = "pending";
        activeTrace = null;
        pendingPreviewNodes = initialShapeNodes(params.initial_kind, N_SEG, BENT_STATE);
        pendingBounds = computeWorldBounds(pendingPreviewNodes);
      }
    }

    const key = traceKey();
    if (activeTrace && key && key !== lastDisplayKey) {
      lastDisplayKey = key;
      lastTipRenderKey = null;
      viewBounds = null;
      stopPlayback();
      frameF = 0;
      shownTrace = activeTrace;
      shownParams = cloneParams(params);
      displayBounds = computeWorldBounds(activeTrace.nodes);
      displayInitialNodes = initialShapeNodes(params.initial_kind, N_SEG, BENT_STATE);
    } else if (!activeTrace) {
      stopPlayback();
      frameF = 0;
      viewBounds = null;
      shownTrace = null;
      shownParams = null;
      displayBounds = null;
      displayInitialNodes = null;
      lastDisplayKey = null;
      lastTipRenderKey = null;
    }

    syncControls(exclude);
    updateChrome();
    updateFlowLayout();
    if (shownTrace) {
      renderFrame(frameF);
    } else {
      renderPendingPreview();
    }
    updatePlaybackBar();
    updateTipChart();
  }

  // ----------------------------------------------------------------- events
  for (const [key, control] of controls) {
    const def = control.def;
    control.range.addEventListener("input", () => {
      if (running) return;
      const value = sliderToValue(def, Number(control.range.value));
      setNumericParam(key, value);
      runMessage = null;
      refreshFromParams(null);
    });
    const applyNumeric = (finalize: boolean) => {
      if (running) return;
      const parsed = parseNumeric(control.num.value);
      if (parsed === null) {
        if (finalize) syncControls(null);
        return;
      }
      const value = clampParam(def, parsed);
      setNumericParam(key, value);
      runMessage = null;
      refreshFromParams(finalize ? null : control.num);
    };
    control.num.addEventListener("input", () => applyNumeric(false));
    control.num.addEventListener("change", () => applyNumeric(true));
    control.num.addEventListener("blur", () => {
      if (!running) syncControls(null);
    });
  }

  if (dtNum) {
    const dtInput = dtNum;
    const applyDt = (finalize: boolean) => {
      if (running) return;
      const parsed = parseNumeric(dtInput.value);
      if (parsed === null || parsed <= 0) {
        if (finalize) syncControls(null);
        return;
      }
      const desired = Math.round(params.T_max / parsed) + 1;
      const nT = Math.max(2, Math.min(1000, desired));
      params.N_T = nT;
      runMessage = null;
      refreshFromParams(finalize ? null : dtInput);
    };
    dtInput.addEventListener("input", () => applyDt(false));
    dtInput.addEventListener("change", () => applyDt(true));
    dtInput.addEventListener("blur", () => {
      if (!running) syncControls(null);
    });
  }

  for (const btn of modeButtons) {
    btn.addEventListener("click", () => {
      if (running) return;
      const next = btn.dataset.mode === "dynamic";
      if (next === params.dynamic) return;
      params.dynamic = next;
      if (!next) params.w0 = 0;
      runMessage = null;
      refreshFromParams(null);
    });
  }

  for (const btn of shapeButtons) {
    btn.addEventListener("click", () => {
      if (running) return;
      const next = btn.dataset.shape;
      if (next !== "Straight" && next !== "Bent") return;
      if (params.initial_kind === next) return;
      params.initial_kind = next as InitialKind;
      runMessage = null;
      refreshFromParams(null);
    });
  }

  for (const btn of presetButtons) {
    btn.addEventListener("click", () => {
      if (running) return;
      const id = btn.dataset.preset;
      const preset = PRESETS.find((p) => p.id === id);
      if (!preset) return;
      params = cloneParams(preset.params);
      sourcePresetId = preset.id;
      requestedScale = preset.defaultScale;
      lastMatchedPresetId = null;
      lastDisplayKey = null;
      runMessage = null;
      stopPlayback();
      frameF = 0;
      refreshFromParams(null);
    });
  }

  for (const btn of scaleButtons) {
    btn.addEventListener("click", () => {
      const next = btn.dataset.scale;
      if (next !== "log" && next !== "linear") return;
      requestedScale = next;
      updateTipChart();
    });
  }

  filamentCanvas.addEventListener("wheel", handleFilamentWheel, { passive: false });
  filamentCanvas.addEventListener("pointerdown", handleFilamentPointerDown);
  filamentCanvas.addEventListener("pointermove", handleFilamentPointerMove);
  filamentCanvas.addEventListener("pointerup", handleFilamentPointerUp);
  filamentCanvas.addEventListener("pointercancel", handleFilamentPointerUp);
  filamentCanvas.addEventListener("lostpointercapture", handleFilamentPointerUp);
  filamentCanvas.addEventListener("dblclick", handleFilamentDoubleClick);
  filamentResetBtn.addEventListener("click", resetFilamentView);
  tipResetBtn.addEventListener("click", () => tipChart.resetView());

  playBtn.addEventListener("click", () => {
    if (playing) {
      stopPlayback();
      updatePlaybackBar();
    } else {
      startPlayback();
    }
  });

  timeSlider.addEventListener("input", () => {
    if (!shownTrace || shownTrace.static) return;
    stopPlayback();
    frameF = Number(timeSlider.value);
    renderFrame(frameF);
    updatePlaybackBar();
  });

  function restorePreviousCustom(previous: PreviousCustomDisplay | null): void {
    if (!previous) return;
    if (!paramsEqual(previous.custom.params, params)) return;
    activeKind = "custom-result";
    activePreset = null;
    activeTrace = previous.custom.trace;
    shownTrace = previous.custom.trace;
    shownParams = cloneParams(params);
    displayBounds = computeWorldBounds(previous.custom.trace.nodes);
    displayInitialNodes = initialShapeNodes(params.initial_kind, N_SEG, BENT_STATE);
    viewBounds = previous.viewBounds ? { ...previous.viewBounds } : null;
    requestedScale = previous.requestedScale;
    const maxFrame = previous.custom.trace.static ? 0 : previous.custom.trace.nT - 1;
    frameF = Math.max(0, Math.min(previous.frameF, maxFrame));
    lastDisplayKey = `custom:${previous.custom.id}`;
    lastTipRenderKey = null;
  }

  async function runCustom(): Promise<void> {
    if (running) return;
    const matched = findMatchingPreset(PRESETS, params);
    if (matched) return;
    const snapshot = cloneParams(params);
    runPreviousCustom =
      activeKind === "custom-result" && customResult && paramsEqual(customResult.params, snapshot)
        ? {
            custom: customResult,
            frameF,
            viewBounds: viewBounds ? { ...viewBounds } : null,
            requestedScale,
          }
        : null;
    const token = ++runToken;
    stopPlayback();
    running = true;
    runMessage = null;
    activeKind = "pending";
    activePreset = null;
    activeTrace = null;
    shownTrace = null;
    shownParams = null;
    displayBounds = null;
    displayInitialNodes = null;
    viewBounds = null;
    lastDisplayKey = null;
    lastTipRenderKey = null;
    frameF = 0;
    pendingPreviewNodes = initialShapeNodes(snapshot.initial_kind, N_SEG, BENT_STATE);
    pendingBounds = computeWorldBounds(pendingPreviewNodes);
    syncControls();
    updateChrome();
    updateFlowLayout();
    renderPendingPreview();
    updatePlaybackBar();
    updateTipChart();

    try {
      const request: SimParams = {
        Sp4: snapshot.Sp4,
        Beta: snapshot.Beta,
        tau: snapshot.tau,
        A: snapshot.A,
        w0: snapshot.dynamic ? snapshot.w0 : 0,
        psi: DATA.fixed.psi,
        T_max: snapshot.T_max,
        N_T: snapshot.N_T,
        dynamic: snapshot.dynamic,
        initial_kind: snapshot.initial_kind,
      };
      if (snapshot.initial_kind === "Bent") {
        request.initial_state = [...BENT_STATE];
      }
      const result = await engine.run(request);
      if (token !== runToken) return;
      const trace = traceFromResult(result);
      customSeq += 1;
      customResult = { id: customSeq, params: snapshot, trace };
      runPreviousCustom = null;
      running = false;
      runMessage = {
        kind: "info",
        text: `Simulation complete in ${formatValue(result.elapsed_s)} s.`,
      };
      refreshFromParams(null);
    } catch (err) {
      if (token !== runToken) return;
      running = false;
      const message = err instanceof Error ? err.message : String(err);
      runMessage = { kind: "error", text: message };
      restorePreviousCustom(runPreviousCustom);
      runPreviousCustom = null;
      refreshFromParams(null);
    }
  }

  runBtn.addEventListener("click", () => {
    void runCustom();
  });

  cancelBtn.addEventListener("click", () => {
    if (!running) return;
    runToken += 1;
    running = false;
    runMessage = { kind: "info", text: "Run cancelled — press Run to retry." };
    engine.cancel("Run cancelled.");
    restorePreviousCustom(runPreviousCustom);
    runPreviousCustom = null;
    syncControls();
    refreshFromParams(null);
  });

  // ----------------------------------------------------------------- engine
  engine.onStage = (msg: string) => {
    setEngineState("loading", msg);
  };
  engine.onReady = () => {
    setEngineState("ready", "Ready for custom runs.");
  };
  engine.onError = (msg: string) => {
    setEngineState("error", msg);
  };

  // Clean up the flow dial when resizing changes canvas geometry.
  const canvasObserver = new ResizeObserver(() => {
    updateFlowLayout();
    if (shownTrace) {
      renderFrame(frameF);
      updatePlaybackBar();
    } else {
      renderPendingPreview();
    }
  });
  canvasObserver.observe(filamentCanvas);
  canvasObserver.observe(flowDialCanvas);

  // Initial paint: stored preset data is ready before the engine boots.
  refreshFromParams(null);
  setEngineState("loading", engineStage);
  void engine.warmUp().catch(() => undefined);
}
