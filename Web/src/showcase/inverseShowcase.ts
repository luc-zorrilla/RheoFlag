import { EngineClient } from "../engineClient";
import type { InferenceProgress, InferenceResult } from "../types";
import {
  PRESET_STATES,
  SHOWCASE_DATA,
  buildInferenceRequest,
  cloneSetup,
  createObservation,
  escapeHtml,
  findPresetMatch,
  formatLoss,
  gridInfo,
  hydrateResult,
  planNeedsSp4,
  planNeedsTau,
  planSteps,
  planTitle,
  setupsEqual,
  validateSetup,
  type ObservationSetup,
  type PlanKind,
  type SetupState,
} from "./inverseModel";
import {
  mountFilamentsView,
  renderResultsView,
  renderStepsView,
  type FilamentViewState,
} from "./inverseViews";
import { formatInput, formatValue, parseNumeric } from "./params";

type ViewKind = "results" | "steps" | "filaments";
type ResultOrigin = "preset" | "custom";

interface DisplayResult {
  origin: ResultOrigin;
  presetId: string | null;
  setup: SetupState;
  result: InferenceResult;
}

interface RunMessage {
  kind: "info" | "error";
  text: string;
}

interface ProgressState {
  passName?: string;
  iteration?: number;
  loss?: number | null;
  elapsed?: number;
  message?: string;
}

interface ObsRowRefs {
  row: HTMLDivElement;
  label: HTMLInputElement;
  aInput: HTMLInputElement;
  w0Input: HTMLInputElement;
  derived: HTMLDivElement;
  kind: HTMLSpanElement;
  removeBtn: HTMLButtonElement;
}

function byId<T extends HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error(`Missing element #${id}`);
  return node as T;
}

function setText(node: HTMLElement, text: string): void {
  if (node.textContent !== text) node.textContent = text;
}

export function mountInverseShowcase(root: HTMLElement): void {
  const fixed = SHOWCASE_DATA.fixed;
  root.innerHTML = `
    <div class="showcase-app" id="inverseApp">
      <header class="showcase-header">
        <div class="brand-block">
          <div class="brand-mark" aria-hidden="true">∿</div>
          <div>
            <h1>RheoFlag <span class="brand-tag">inverse showcase</span></h1>
            <p class="tagline">Parameter inference for the viscoelastic filament model · presets ready instantly</p>
          </div>
        </div>
      </header>

      <main class="showcase-layout">
        <aside class="sidebar">
          <section class="panel-card presets-card">
            <div class="section-head">
              <h2>Presets</h2>
              <span class="hint">Precomputed</span>
            </div>
            <div class="preset-list" id="inversePresetList"></div>
          </section>

          <section class="panel-card setup-card">
            <div class="section-head">
              <h2>Setup</h2>
              <span class="state-pill" id="setupBadge">Preset</span>
            </div>

            <div class="setup-subhead">Ground truth</div>
            <div class="inverse-field-list">
              <div class="inverse-field-row">
                <label for="trueSp4">
                  <span class="param-sym">Sp⁴</span>
                  <span class="param-label">Bending elasticity</span>
                </label>
                <input class="num-input" id="trueSp4" type="text" inputmode="decimal" autocomplete="off" spellcheck="false" />
              </div>
              <div class="inverse-field-row">
                <label for="trueTau">
                  <span class="param-sym">τ</span>
                  <span class="param-label">Bending viscosity</span>
                </label>
                <input class="num-input" id="trueTau" type="text" inputmode="decimal" autocomplete="off" spellcheck="false" />
              </div>
            </div>

            <div class="setup-subhead">
              Observations
              <span class="hint" id="obsCountHint"></span>
            </div>
            <div class="obs-list" id="obsList"></div>
            <div class="obs-actions">
              <button type="button" class="btn small" id="addStaticBtn">+ Static</button>
              <button type="button" class="btn small" id="addDynamicBtn">+ Dynamic</button>
            </div>

            <div class="setup-subhead">Initial guesses</div>
            <div class="inverse-field-list" id="guessFields">
              <div class="inverse-field-row" id="guessSp4Row">
                <label for="guessSp4">
                  <span class="param-sym">Sp⁴</span>
                  <span class="param-label">Elasticity guess</span>
                </label>
                <input class="num-input" id="guessSp4" type="text" inputmode="decimal" autocomplete="off" spellcheck="false" />
              </div>
              <div class="inverse-field-row" id="guessTauRow">
                <label for="guessTau">
                  <span class="param-sym">τ</span>
                  <span class="param-label">Viscosity guess</span>
                </label>
                <input class="num-input" id="guessTau" type="text" inputmode="decimal" autocomplete="off" spellcheck="false" />
              </div>
            </div>

            <div class="setup-subhead">Inference plan</div>
            <div class="plan-box" id="planBox"></div>
            <div class="bounds-pill" id="boundsPill"></div>
            <div class="setup-validation" id="setupValidation" role="alert"></div>

            <div class="run-actions">
              <button type="button" class="btn primary" id="runBtn">Run</button>
              <button type="button" class="btn danger" id="cancelBtn" hidden>Cancel</button>
            </div>
            <div class="run-progress" id="runProgress" hidden>
              <div class="run-progress-track"><span></span></div>
            </div>
            <div class="run-status" id="runStatus" role="status" aria-live="polite"></div>
          </section>

          <section class="panel-card engine-card">
            <div class="engine-row">
              <span class="engine-dot" id="engineDot"></span>
              <div class="engine-copy">
                <strong id="engineTitle">Python engine</strong>
                <span id="engineDetail">Starting in the background…</span>
              </div>
            </div>
            <p class="engine-footnote">
              Presets are served as static data. Custom inference uses Pyodide + NumPy/SciPy
              locally in your browser, with no server compute.
            </p>
          </section>
        </aside>

        <section class="stage">
          <div class="panel-card result-head">
            <div class="result-copy">
              <div class="eyebrow" id="resultSource">PRESET</div>
              <h2 id="resultTitle">—</h2>
              <p id="resultDescription"></p>
            </div>
            <div class="result-side">
              <span class="state-pill" id="resultBadge">Stored preset</span>
              <span class="meta" id="elapsedText"></span>
            </div>
          </div>

          <div class="stale-banner" id="stageBanner" hidden></div>

          <div class="panel-card view-toolbar-card">
            <div class="view-toolbar">
              <div class="card-title">
                <h3>Inspection</h3>
                <span class="meta" id="viewMeta"></span>
              </div>
              <div class="segmented compact inverse-view-tabs" id="viewTabs" role="group" aria-label="Result view">
                <button type="button" class="seg-btn" data-view="results" aria-pressed="true">Inference results</button>
                <button type="button" class="seg-btn" data-view="steps" aria-pressed="false">Inference steps</button>
                <button type="button" class="seg-btn" data-view="filaments" aria-pressed="false">Filaments</button>
              </div>
            </div>
          </div>

          <div class="inverse-view" id="inverseView"></div>

          <div class="fixed-model-footer" aria-label="Fixed model parameters">
            <span class="fixed-model-pill">
              Fixed model · τ<sub>s</sub> = 0, τ = τ<sub>b</sub>, N = ${fixed.N},
              k₀ = ${formatValue(fixed.k0)}, γ = ${formatValue(fixed.gamma)}, ψ = π/2,
              T<sub>sim,max</sub> = ${formatValue(fixed.T_sim_max)} s ·
              f₀ = ω₀ / (2π), T₀ = 1 / f₀
            </span>
          </div>
        </section>
      </main>
    </div>
  `;

  const appEl = byId<HTMLDivElement>("inverseApp");
  const presetListEl = byId<HTMLDivElement>("inversePresetList");
  const setupBadgeEl = byId<HTMLSpanElement>("setupBadge");
  const trueSp4Input = byId<HTMLInputElement>("trueSp4");
  const trueTauInput = byId<HTMLInputElement>("trueTau");
  const obsListEl = byId<HTMLDivElement>("obsList");
  const obsCountHintEl = byId<HTMLSpanElement>("obsCountHint");
  const addStaticBtn = byId<HTMLButtonElement>("addStaticBtn");
  const addDynamicBtn = byId<HTMLButtonElement>("addDynamicBtn");
  const guessSp4Row = byId<HTMLDivElement>("guessSp4Row");
  const guessTauRow = byId<HTMLDivElement>("guessTauRow");
  const guessSp4Input = byId<HTMLInputElement>("guessSp4");
  const guessTauInput = byId<HTMLInputElement>("guessTau");
  const planBoxEl = byId<HTMLDivElement>("planBox");
  const boundsPillEl = byId<HTMLDivElement>("boundsPill");
  const setupValidationEl = byId<HTMLDivElement>("setupValidation");
  const runBtn = byId<HTMLButtonElement>("runBtn");
  const cancelBtn = byId<HTMLButtonElement>("cancelBtn");
  const runProgressEl = byId<HTMLDivElement>("runProgress");
  const runStatusEl = byId<HTMLDivElement>("runStatus");
  const engineDotEl = byId<HTMLSpanElement>("engineDot");
  const engineTitleEl = byId<HTMLElement>("engineTitle");
  const engineDetailEl = byId<HTMLSpanElement>("engineDetail");
  const resultSourceEl = byId<HTMLDivElement>("resultSource");
  const resultTitleEl = byId<HTMLHeadingElement>("resultTitle");
  const resultDescEl = byId<HTMLParagraphElement>("resultDescription");
  const resultBadgeEl = byId<HTMLSpanElement>("resultBadge");
  const elapsedTextEl = byId<HTMLSpanElement>("elapsedText");
  const stageBannerEl = byId<HTMLDivElement>("stageBanner");
  const viewMetaEl = byId<HTMLSpanElement>("viewMeta");
  const viewTabs = Array.from(document.querySelectorAll<HTMLButtonElement>("#viewTabs .seg-btn"));
  const inverseViewEl = byId<HTMLDivElement>("inverseView");

  const engine = new EngineClient();
  let presetButtons: HTMLButtonElement[] = [];
  let obsRows = new Map<number, ObsRowRefs>();
  let currentSetup: SetupState = cloneSetup(PRESET_STATES[0].setup);
  let currentResult: DisplayResult = {
    origin: "preset",
    presetId: PRESET_STATES[0].preset.id,
    setup: PRESET_STATES[0].setup,
    result: PRESET_STATES[0].result,
  };
  let sourcePresetId = PRESET_STATES[0].preset.id;
  let running = false;
  let runToken = 0;
  let runMessage: RunMessage | null = null;
  let progress: ProgressState | null = null;
  let activeView: ViewKind = "results";
  let viewCleanup: (() => void) | null = null;
  const filamentState: FilamentViewState = { obsIndex: 0, frame: 0 };
  let engineState: "loading" | "ready" | "error" = "loading";
  let engineStage = "Starting Python engine in the background…";

  boundsPillEl.textContent =
    `Bounds · Sp⁴ ∈ [${formatValue(fixed.bounds.Sp4[0])}, ${formatValue(fixed.bounds.Sp4[1])}]` +
    ` · τ ∈ [${formatValue(fixed.bounds.tau_b[0])}, ${formatValue(fixed.bounds.tau_b[1])}]`;

  function renderPresetList(): void {
    presetListEl.innerHTML = PRESET_STATES.map((stored, index) => `
      <button type="button" class="preset-card" data-preset="${escapeHtml(stored.preset.id)}" aria-pressed="false">
        <span class="preset-index">${String(index + 1).padStart(2, "0")}</span>
        <span class="preset-body">
          <span class="preset-name">${escapeHtml(stored.preset.name)}</span>
          <span class="preset-summary">${escapeHtml(stored.preset.summary)}</span>
        </span>
      </button>
    `).join("");
    presetButtons = Array.from(presetListEl.querySelectorAll<HTMLButtonElement>(".preset-card"));
    for (const btn of presetButtons) {
      btn.addEventListener("click", () => {
        if (running) return;
        const id = btn.dataset.preset;
        const stored = PRESET_STATES.find((s) => s.preset.id === id);
        if (!stored) return;
        selectPreset(stored);
      });
    }
  }

  function selectPreset(stored: (typeof PRESET_STATES)[number]): void {
    currentSetup = cloneSetup(stored.setup);
    currentResult = {
      origin: "preset",
      presetId: stored.preset.id,
      setup: stored.setup,
      result: stored.result,
    };
    sourcePresetId = stored.preset.id;
    runMessage = null;
    progress = null;
    filamentState.obsIndex = 0;
    filamentState.frame = 0;
    applySetupToControls();
    renderActiveView();
  }

  function renderPlanBox(kind: PlanKind): void {
    planBoxEl.innerHTML = `
      <div class="plan-title">${escapeHtml(planTitle(kind))}</div>
      <ol class="plan-steps">
        ${planSteps(kind).map((step) => `<li>${escapeHtml(step)}</li>`).join("")}
      </ol>
      <div class="plan-note">
        Basin-hopping + L-BFGS-B fallback (fixed) · Hessian always computed ·
        ${formatValue(fixed.optimizer.time_budget_s)} s budget
      </div>
    `;
  }

  function makeObsRow(obs: ObservationSetup, index: number): ObsRowRefs {
    const row = document.createElement("div");
    row.className = "obs-row";
    row.dataset.obsId = String(obs.id);
    row.innerHTML = `
      <div class="obs-head">
        <span class="obs-index">${String(index + 1).padStart(2, "0")}</span>
        <input class="obs-label-input" type="text" aria-label="Observation label" autocomplete="off" spellcheck="false" />
        <span class="obs-kind"></span>
        <button type="button" class="obs-remove" aria-label="Remove observation" title="Remove observation">×</button>
      </div>
      <div class="obs-fields">
        <label class="obs-field">
          <span>A</span>
          <input class="num-input obs-num" data-field="A" type="text" inputmode="decimal" autocomplete="off" spellcheck="false" aria-label="Flow amplitude A" />
        </label>
        <label class="obs-field">
          <span>ω₀</span>
          <input class="num-input obs-num" data-field="w0" type="text" inputmode="decimal" autocomplete="off" spellcheck="false" aria-label="Flow frequency omega0" />
        </label>
      </div>
      <div class="obs-derived" title="${escapeHtml(gridInfo(obs.w0).detail)}"></div>
    `;
    const labelInput = row.querySelector<HTMLInputElement>(".obs-label-input");
    const aInput = row.querySelector<HTMLInputElement>('input[data-field="A"]');
    const w0Input = row.querySelector<HTMLInputElement>('input[data-field="w0"]');
    const derived = row.querySelector<HTMLDivElement>(".obs-derived");
    const kind = row.querySelector<HTMLSpanElement>(".obs-kind");
    const removeBtn = row.querySelector<HTMLButtonElement>(".obs-remove");
    if (!labelInput || !aInput || !w0Input || !derived || !kind || !removeBtn) {
      throw new Error("Failed to create observation row.");
    }
    labelInput.value = obs.label;
    aInput.value = formatInput(obs.A);
    w0Input.value = formatInput(obs.w0);
    const refs: ObsRowRefs = { row, label: labelInput, aInput, w0Input, derived, kind, removeBtn };
    obsRows.set(obs.id, refs);
    const updateDerived = (): void => {
      const info = gridInfo(obs.w0);
      setText(derived, info.text);
      derived.title = info.detail;
      setText(kind, info.dynamic ? "Dynamic" : "Static");
      kind.className = `obs-kind ${info.dynamic ? "is-dynamic" : "is-static"}`;
      row.classList.toggle("is-dynamic", info.dynamic);
    };
    updateDerived();

    labelInput.addEventListener("input", () => {
      if (running) return;
      obs.label = labelInput.value;
      runMessage = null;
      handleSetupEdit();
    });
    labelInput.addEventListener("change", () => {
      if (running) return;
      labelInput.value = obs.label;
      handleSetupEdit();
    });
    const applyA = (finalize: boolean): void => {
      if (running) return;
      const parsed = parseNumeric(aInput.value);
      if (parsed === null) {
        if (finalize) aInput.value = formatInput(obs.A);
        return;
      }
      obs.A = parsed;
      runMessage = null;
      if (finalize) aInput.value = formatInput(obs.A);
      handleSetupEdit();
    };
    aInput.addEventListener("input", () => applyA(false));
    aInput.addEventListener("change", () => applyA(true));
    aInput.addEventListener("blur", () => {
      if (!running) aInput.value = formatInput(obs.A);
    });
    const applyW0 = (finalize: boolean): void => {
      if (running) return;
      const parsed = parseNumeric(w0Input.value);
      if (parsed === null) {
        if (finalize) w0Input.value = formatInput(obs.w0);
        return;
      }
      obs.w0 = parsed;
      if (finalize) w0Input.value = formatInput(obs.w0);
      updateDerived();
      runMessage = null;
      handleSetupEdit();
    };
    w0Input.addEventListener("input", () => applyW0(false));
    w0Input.addEventListener("change", () => applyW0(true));
    w0Input.addEventListener("blur", () => {
      if (!running) w0Input.value = formatInput(obs.w0);
    });
    removeBtn.addEventListener("click", () => {
      if (running || currentSetup.observations.length <= 1) return;
      currentSetup.observations = currentSetup.observations.filter((o) => o.id !== obs.id);
      runMessage = null;
      renderObservationList();
      handleSetupEdit();
    });
    return refs;
  }

  function renderObservationList(): void {
    obsListEl.innerHTML = "";
    obsRows = new Map();
    currentSetup.observations.forEach((obs, index) => {
      const refs = makeObsRow(obs, index);
      obsListEl.appendChild(refs.row);
    });
    applyDisabledState();
  }

  function applyDisabledState(): void {
    const truthStaticOnly = currentSetup.trueTau === 0;
    trueSp4Input.disabled = running;
    trueTauInput.disabled = running;
    guessSp4Input.disabled = running;
    guessTauInput.disabled = running;
    guessSp4Row.hidden = !planNeedsSp4(currentSetup.planKind);
    guessTauRow.hidden = !planNeedsTau(currentSetup.planKind);
    for (const refs of obsRows.values()) {
      refs.label.disabled = running;
      refs.aInput.disabled = running;
      refs.w0Input.disabled = running || truthStaticOnly;
      refs.w0Input.title = truthStaticOnly
        ? "Ground-truth τ = 0 allows only static observations (ω₀ = 0)."
        : "";
      refs.removeBtn.disabled = running || currentSetup.observations.length <= 1;
      refs.row.classList.toggle("is-disabled", running);
    }
    addStaticBtn.disabled = running;
    addDynamicBtn.disabled = running || truthStaticOnly;
    addDynamicBtn.title = truthStaticOnly
      ? "Ground-truth τ = 0 allows only static observations."
      : "";
    obsCountHintEl.textContent = `${currentSetup.observations.length} observation${currentSetup.observations.length === 1 ? "" : "s"}${truthStaticOnly ? " · static only (τ = 0)" : ""}`;
  }

  function updateValidationAndRun(): void {
    const validation = validateSetup(currentSetup);
    const match = findPresetMatch(currentSetup);
    setupValidationEl.hidden = !validation;
    setupValidationEl.textContent = validation ?? "";
    runBtn.disabled = running || validation !== null || match !== null;
    runBtn.textContent = running ? "Running…" : "Run";
    cancelBtn.hidden = !running;
    cancelBtn.disabled = !running;
    runProgressEl.hidden = !running;
  }

  function handleSetupEdit(): void {
    const match = findPresetMatch(currentSetup);
    let resultChanged = false;
    if (match) {
      sourcePresetId = match.preset.id;
      if (!currentResult || currentResult.origin !== "preset" || currentResult.presetId !== match.preset.id) {
        currentResult = {
          origin: "preset",
          presetId: match.preset.id,
          setup: match.setup,
          result: match.result,
        };
        resultChanged = true;
      }
    }
    applyDisabledState();
    updateValidationAndRun();
    updateChrome();
    if (resultChanged) {
      filamentState.obsIndex = 0;
      filamentState.frame = 0;
      renderActiveView();
    }
  }

  function applySetupToControls(): void {
    trueSp4Input.value = formatInput(currentSetup.trueSp4);
    trueTauInput.value = formatInput(currentSetup.trueTau);
    guessSp4Input.value = formatInput(currentSetup.guessSp4);
    guessTauInput.value = formatInput(currentSetup.guessTau);
    renderPlanBox(currentSetup.planKind);
    renderObservationList();
    applyDisabledState();
    updateValidationAndRun();
    updateChrome();
  }

  function updateViewTabs(): void {
    for (const btn of viewTabs) {
      const active = btn.dataset.view === activeView;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    }
    viewMetaEl.textContent =
      activeView === "results"
        ? "estimates & diagnostics"
        : activeView === "steps"
          ? "optimizer trace"
          : "truth / initial / inferred";
  }

  function progressText(): string {
    if (!running) return "";
    if (!progress) {
      return engineState === "ready"
        ? "Running inference…"
        : `Preparing engine: ${engineStage}`;
    }
    if (progress.passName) {
      let text = progress.passName;
      if (progress.iteration != null) text += ` · iteration ${progress.iteration}`;
      if (progress.loss != null) text += ` · loss ${formatLoss(progress.loss)}`;
      if (progress.elapsed != null) text += ` · ${formatValue(progress.elapsed)} s`;
      return text;
    }
    if (progress.message) return progress.message;
    return "Running inference…";
  }

  function updateChrome(): void {
    const match = findPresetMatch(currentSetup);
    const validation = validateSetup(currentSetup);
    const stale = !!currentResult && !setupsEqual(currentSetup, currentResult.setup);
    appEl.classList.toggle("is-running", running);

    for (const btn of presetButtons) {
      const id = btn.dataset.preset ?? "";
      const active = !running && !!match && match.preset.id === id;
      const source = !active && sourcePresetId === id;
      btn.classList.toggle("active", active);
      btn.classList.toggle("source", source);
      btn.setAttribute("aria-pressed", String(active));
      btn.disabled = running;
    }

    if (running) {
      setupBadgeEl.textContent = "Running";
      setupBadgeEl.className = "state-pill pill-running";
    } else if (match) {
      setupBadgeEl.textContent = "Preset";
      setupBadgeEl.className = "state-pill pill-preset";
    } else if (currentResult?.origin === "custom" && !stale) {
      setupBadgeEl.textContent = "Custom result";
      setupBadgeEl.className = "state-pill pill-custom";
    } else {
      setupBadgeEl.textContent = "Modified";
      setupBadgeEl.className = "state-pill pill-modified";
    }

    if (running) {
      resultSourceEl.textContent = "CUSTOM RUN";
      resultTitleEl.textContent = "Custom inference";
      resultDescEl.textContent = "Running in your browser with the current setup…";
      resultBadgeEl.textContent = "Running";
      resultBadgeEl.className = "state-pill pill-running";
      elapsedTextEl.textContent =
        progress?.elapsed != null ? `${formatValue(progress.elapsed)} s elapsed` : "";
    } else if (match) {
      const index = PRESET_STATES.findIndex((s) => s.preset.id === match.preset.id);
      resultSourceEl.textContent =
        `PRESET ${String(index + 1).padStart(2, "0")} / ${String(PRESET_STATES.length).padStart(2, "0")}`;
      resultTitleEl.textContent = match.preset.name;
      resultDescEl.textContent = match.preset.description;
      resultBadgeEl.textContent = "Stored preset";
      resultBadgeEl.className = "state-pill pill-preset";
      elapsedTextEl.textContent = "Precomputed result";
    } else if (currentResult) {
      resultSourceEl.textContent = stale ? "CUSTOM SETUP" : "CUSTOM RUN";
      resultTitleEl.textContent = "Custom inference";
      const originName = currentResult.origin === "preset" && currentResult.presetId
        ? (PRESET_STATES.find((s) => s.preset.id === currentResult.presetId)?.preset.name ?? "preset")
        : "custom";
      resultDescEl.textContent = stale
        ? `Modified setup — showing the previous ${originName} result until you run again.`
        : "Computed in your browser with the current setup.";
      resultBadgeEl.textContent = stale ? "Stale result" : "Custom result";
      resultBadgeEl.className = stale ? "state-pill pill-modified" : "state-pill pill-custom";
      elapsedTextEl.textContent =
        `Computed in ${formatValue(currentResult.result.elapsed_s)} s`;
    } else {
      resultSourceEl.textContent = "CUSTOM SETUP";
      resultTitleEl.textContent = "Custom inference";
      resultDescEl.textContent = "Edit the setup and press Run to infer parameters in your browser.";
      resultBadgeEl.textContent = "Modified";
      resultBadgeEl.className = "state-pill pill-modified";
      elapsedTextEl.textContent = "";
    }

    if (running) {
      stageBannerEl.hidden = false;
      stageBannerEl.className = "stale-banner is-running";
      stageBannerEl.innerHTML = `
        <div class="banner-copy">
          <strong>Running inference</strong>
          <span>${escapeHtml(progressText())}</span>
        </div>
      `;
    } else if (stale) {
      stageBannerEl.hidden = false;
      stageBannerEl.className = "stale-banner";
      stageBannerEl.innerHTML = `
        <div class="banner-copy">
          <strong>Setup modified</strong>
          <span>Showing the previous result. Press Run to recompute for the current setup.</span>
        </div>
      `;
    } else {
      stageBannerEl.hidden = true;
      stageBannerEl.innerHTML = "";
    }

    runStatusEl.className = "run-status";
    if (running) {
      runStatusEl.textContent = progressText();
    } else if (runMessage) {
      runStatusEl.classList.add(runMessage.kind === "error" ? "error" : "info");
      runStatusEl.textContent = runMessage.text;
    } else if (validation) {
      runStatusEl.classList.add("error");
      runStatusEl.textContent = "Resolve the setup issue above to run.";
    } else if (match) {
      runStatusEl.textContent = "Showing stored preset data. Edit the setup to enable Run.";
    } else if (currentResult?.origin === "custom" && !stale) {
      runStatusEl.textContent =
        `Inference complete in ${formatValue(currentResult.result.elapsed_s)} s.`;
    } else if (stale) {
      runStatusEl.textContent = "Setup modified — press Run to recompute.";
    } else {
      runStatusEl.textContent = "Adjust the setup and press Run.";
    }
    updateViewTabs();
  }

  function renderActiveView(): void {
    if (viewCleanup) {
      viewCleanup();
      viewCleanup = null;
    }
    inverseViewEl.innerHTML = "";
    if (!currentResult) {
      inverseViewEl.innerHTML = `<div class="panel-card empty-view">Select a preset or press Run to see inference results.</div>`;
      return;
    }
    if (activeView === "results") {
      viewCleanup = renderResultsView(inverseViewEl, currentResult.result);
    } else if (activeView === "steps") {
      viewCleanup = renderStepsView(inverseViewEl, currentResult.result);
    } else {
      viewCleanup = mountFilamentsView(
        inverseViewEl,
        currentResult.result,
        fixed.N,
        filamentState,
      );
    }
  }

  function zeroDynamicObservations(): void {
    let changed = false;
    for (const obs of currentSetup.observations) {
      if (obs.w0 !== 0) {
        obs.w0 = 0;
        changed = true;
      }
    }
    if (!changed) return;
    for (const obs of currentSetup.observations) {
      const refs = obsRows.get(obs.id);
      if (!refs) continue;
      refs.w0Input.value = formatInput(obs.w0);
      const info = gridInfo(obs.w0);
      refs.derived.textContent = info.text;
      refs.derived.title = info.detail;
      refs.kind.textContent = "Static";
      refs.kind.className = "obs-kind is-static";
      refs.row.classList.remove("is-dynamic");
    }
  }

  const applyTrueSp4 = (finalize: boolean): void => {
    if (running) return;
    const parsed = parseNumeric(trueSp4Input.value);
    if (parsed === null) {
      if (finalize) trueSp4Input.value = formatInput(currentSetup.trueSp4);
      return;
    }
    currentSetup.trueSp4 = parsed;
    if (finalize) trueSp4Input.value = formatInput(parsed);
    runMessage = null;
    handleSetupEdit();
  };
  trueSp4Input.addEventListener("input", () => applyTrueSp4(false));
  trueSp4Input.addEventListener("change", () => applyTrueSp4(true));
  trueSp4Input.addEventListener("blur", () => {
    if (!running) trueSp4Input.value = formatInput(currentSetup.trueSp4);
  });

  const applyTrueTau = (finalize: boolean): void => {
    if (running) return;
    const parsed = parseNumeric(trueTauInput.value);
    if (parsed === null) {
      if (finalize) trueTauInput.value = formatInput(currentSetup.trueTau);
      return;
    }
    currentSetup.trueTau = parsed;
    if (finalize) {
      if (parsed === 0) zeroDynamicObservations();
      trueTauInput.value = formatInput(parsed);
    }
    runMessage = null;
    handleSetupEdit();
  };
  trueTauInput.addEventListener("input", () => applyTrueTau(false));
  trueTauInput.addEventListener("change", () => applyTrueTau(true));
  trueTauInput.addEventListener("blur", () => {
    if (!running) applyTrueTau(true);
  });

  const applyGuessSp4 = (finalize: boolean): void => {
    if (running) return;
    const parsed = parseNumeric(guessSp4Input.value);
    if (parsed === null) {
      if (finalize) guessSp4Input.value = formatInput(currentSetup.guessSp4);
      return;
    }
    currentSetup.guessSp4 = parsed;
    if (finalize) guessSp4Input.value = formatInput(parsed);
    runMessage = null;
    handleSetupEdit();
  };
  guessSp4Input.addEventListener("input", () => applyGuessSp4(false));
  guessSp4Input.addEventListener("change", () => applyGuessSp4(true));
  guessSp4Input.addEventListener("blur", () => {
    if (!running) guessSp4Input.value = formatInput(currentSetup.guessSp4);
  });

  const applyGuessTau = (finalize: boolean): void => {
    if (running) return;
    const parsed = parseNumeric(guessTauInput.value);
    if (parsed === null) {
      if (finalize) guessTauInput.value = formatInput(currentSetup.guessTau);
      return;
    }
    currentSetup.guessTau = parsed;
    if (finalize) guessTauInput.value = formatInput(parsed);
    runMessage = null;
    handleSetupEdit();
  };
  guessTauInput.addEventListener("input", () => applyGuessTau(false));
  guessTauInput.addEventListener("change", () => applyGuessTau(true));
  guessTauInput.addEventListener("blur", () => {
    if (!running) guessTauInput.value = formatInput(currentSetup.guessTau);
  });

  addStaticBtn.addEventListener("click", () => {
    if (running) return;
    currentSetup.observations.push(
      createObservation("Static observation", fixed.A_default, 0),
    );
    runMessage = null;
    renderObservationList();
    handleSetupEdit();
  });
  addDynamicBtn.addEventListener("click", () => {
    if (running || currentSetup.trueTau === 0) return;
    currentSetup.observations.push(
      createObservation("Dynamic observation", fixed.A_default, fixed.w0_default),
    );
    runMessage = null;
    renderObservationList();
    handleSetupEdit();
  });

  for (const btn of viewTabs) {
    btn.addEventListener("click", () => {
      const next = btn.dataset.view as ViewKind | undefined;
      if (!next || next === activeView) return;
      activeView = next;
      updateViewTabs();
      renderActiveView();
    });
  }

  function handleProgress(p: InferenceProgress): void {
    if (!running) return;
    if (p.event === "pass_start") {
      progress = { message: `${p.pass_name ?? "Pass"} started…` };
    } else if (p.event === "iter") {
      progress = {
        passName: p.pass_name,
        iteration: p.iteration,
        loss: p.loss,
        elapsed: p.elapsed_s,
      };
    } else if (p.event === "hessian") {
      progress = { message: `${p.pass_name ?? "Pass"} · computing Hessian…` };
    } else if (p.event === "pass_done") {
      const loss = p.result?.loss;
      progress = {
        message: `${p.pass_name ?? "Pass"} complete${loss != null ? ` · loss ${formatLoss(loss)}` : ""}`,
      };
    } else if (p.event === "note") {
      progress = { message: p.message ?? "Run note" };
    }
    updateChrome();
  }

  async function runCustom(): Promise<void> {
    if (running) return;
    if (findPresetMatch(currentSetup)) return;
    if (validateSetup(currentSetup) !== null) return;
    const snapshot = cloneSetup(currentSetup);
    const token = ++runToken;
    running = true;
    runMessage = null;
    progress = null;
    applyDisabledState();
    updateValidationAndRun();
    updateChrome();
    try {
      const request = buildInferenceRequest(snapshot);
      const raw = await engine.infer(request, (p) => {
        if (token !== runToken) return;
        handleProgress(p);
      });
      if (token !== runToken) return;
      const result = hydrateResult(raw);
      currentResult = {
        origin: "custom",
        presetId: null,
        setup: snapshot,
        result,
      };
      running = false;
      progress = null;
      runMessage = {
        kind: "info",
        text: `Inference complete in ${formatValue(result.elapsed_s)} s.`,
      };
      filamentState.obsIndex = 0;
      filamentState.frame = 0;
      applyDisabledState();
      updateValidationAndRun();
      updateChrome();
      renderActiveView();
    } catch (err) {
      if (token !== runToken) return;
      running = false;
      progress = null;
      const message = err instanceof Error ? err.message : String(err);
      runMessage = { kind: "error", text: message };
      applyDisabledState();
      updateValidationAndRun();
      updateChrome();
    }
  }

  runBtn.addEventListener("click", () => {
    void runCustom();
  });

  cancelBtn.addEventListener("click", () => {
    if (!running) return;
    runToken += 1;
    running = false;
    progress = null;
    runMessage = { kind: "info", text: "Inference cancelled — press Run to retry." };
    engine.cancel("Inference cancelled.");
    setEngineState("loading", "Restarting Python engine…");
    applyDisabledState();
    updateValidationAndRun();
    updateChrome();
  });

  function setEngineState(state: "loading" | "ready" | "error", detail: string): void {
    engineState = state;
    engineStage = detail;
    engineDotEl.className = `engine-dot ${state}`;
    if (state === "ready") {
      setText(engineTitleEl, "Python engine ready");
      setText(engineDetailEl, "Background warm-up complete · custom inference enabled.");
    } else if (state === "error") {
      setText(engineTitleEl, "Python engine unavailable");
      setText(engineDetailEl, detail);
    } else {
      setText(engineTitleEl, "Python engine");
      setText(engineDetailEl, detail);
    }
    if (running) updateChrome();
  }

  engine.onStage = (msg: string) => {
    setEngineState("loading", msg);
  };
  engine.onReady = () => {
    setEngineState("ready", "Ready for custom inference.");
  };
  engine.onError = (msg: string) => {
    setEngineState("error", msg);
  };

  renderPresetList();
  applySetupToControls();
  updateViewTabs();
  renderActiveView();
  setEngineState("loading", engineStage);
  void engine.warmUp().catch(() => undefined);
}
