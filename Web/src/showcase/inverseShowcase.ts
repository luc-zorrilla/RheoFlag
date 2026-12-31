import { EngineClient } from "../engineClient";
import type { InferenceProgress, InferenceResult, LossStep, PassResultData } from "../types";
import { renderSiteFooter, renderSiteHeader } from "./siteChrome";
import {
  PRESET_STATES,
  SHOWCASE_DATA,
  buildInferenceRequest,
  cloneSetup,
  createObservation,
  escapeHtml,
  findPresetMatch,
  formatEstimate,
  formatLoss,
  formatParamName,
  formatRelError,
  gridInfo,
  hydrateResult,
  planNeedsSp4,
  planNeedsTau,
  planPassKinds,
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
  mountLiveStepsView,
  renderResultsView,
  renderStepsView,
  type FilamentViewState,
  type LivePassView,
  type LiveStepsViewController,
  type LiveStepsViewState,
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

interface LiveRunState {
  setup: SetupState;
  steps: LossStep[];
  passes: LivePassView[];
}

function plannedPasses(setup: SetupState): LivePassView[] {
  return planPassKinds(setup.planKind).map((kind) => ({
    name: kind === "elastic" ? "Elastic" : kind === "viscous" ? "Viscous" : "Joint",
    params: kind === "elastic" ? ["Sp4"] : kind === "viscous" ? ["tau_b"] : ["Sp4", "tau_b"],
    status: "pending" as const,
    result: null,
  }));
}

function truthMapForSetup(setup: SetupState): Map<string, number | null> {
  return new Map<string, number | null>([
    ["Sp4", setup.trueSp4],
    ["tau_b", setup.trueTau],
  ]);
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

function preferredObservationIndex(result: InferenceResult): number {
  const observations = result.observations ?? [];
  const dynamicIndex = observations.findIndex((obs) => obs.dynamic || obs.w0 > 0);
  return dynamicIndex >= 0 ? dynamicIndex : 0;
}

export function mountInverseShowcase(root: HTMLElement): void {
  const fixed = SHOWCASE_DATA.fixed;
  root.innerHTML = `
    ${renderSiteHeader("inverse")}

    <div class="showcase-app" id="inverseApp">
      <section class="preset-rail" aria-label="Presets">
        <div class="preset-rail-head">
          <h2>Presets</h2>
          <span class="hint">Precomputed · instant switch</span>
        </div>
        <div class="preset-list" id="inversePresetList"></div>
      </section>

      <main class="workbench">
        <aside class="workbench-setup">
          <section class="panel-card setup-card">
            <div class="section-head">
              <h2>Setup</h2>
            </div>

            <div class="tg-grid">
              <div class="tg-field">
                <label for="trueSp4">
                  <span class="param-sym">Sp⁴</span>
                  <span class="tg-role">truth</span>
                </label>
                <input class="num-input" id="trueSp4" type="text" inputmode="decimal" autocomplete="off" spellcheck="false" />
              </div>
              <div class="tg-field">
                <label for="trueTau">
                  <span class="param-sym">τ</span>
                  <span class="tg-role">truth</span>
                </label>
                <input class="num-input" id="trueTau" type="text" inputmode="decimal" autocomplete="off" spellcheck="false" />
              </div>
              <div class="tg-field" id="guessSp4Row">
                <label for="guessSp4">
                  <span class="param-sym">Sp⁴</span>
                  <span class="tg-role">guess</span>
                </label>
                <input class="num-input" id="guessSp4" type="text" inputmode="decimal" autocomplete="off" spellcheck="false" />
              </div>
              <div class="tg-field" id="guessTauRow">
                <label for="guessTau">
                  <span class="param-sym">τ</span>
                  <span class="tg-role">guess</span>
                </label>
                <input class="num-input" id="guessTau" type="text" inputmode="decimal" autocomplete="off" spellcheck="false" />
              </div>
            </div>

            <div class="setup-subhead">
              <span>Observations</span>
              <span class="hint" id="obsCountHint"></span>
            </div>
            <div class="obs-list" id="obsList"></div>
            <div class="obs-actions">
              <button type="button" class="btn small" id="addStaticBtn">+ Static</button>
              <button type="button" class="btn small" id="addDynamicBtn">+ Dynamic</button>
            </div>

            <details class="setup-disclosure">
              <summary>Plan &amp; bounds</summary>
              <div class="plan-box" id="planBox"></div>
              <div class="bounds-pill" id="boundsPill"></div>
            </details>

            <div class="setup-validation" id="setupValidation" role="alert"></div>

            <div class="run-actions">
              <button type="button" class="btn primary" id="runBtn">Run</button>
              <button type="button" class="btn danger" id="cancelBtn" hidden>Cancel</button>
            </div>
            <div class="run-progress" id="runProgress" hidden>
              <div class="run-progress-track"><span></span></div>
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
          <div class="stage-header">
            <div class="stage-head">
              <div class="stage-title-wrap">
                <h2 id="resultTitle">—</h2>
                <span class="state-pill" id="resultBadge">Stored preset</span>
              </div>
              <div class="segmented compact inverse-view-tabs" id="viewTabs" role="group" aria-label="Result view">
                <button type="button" class="seg-btn" data-view="filaments" aria-pressed="true">Filaments</button>
                <button type="button" class="seg-btn" data-view="results" aria-pressed="false">Results</button>
                <button type="button" class="seg-btn" data-view="steps" aria-pressed="false">Steps</button>
              </div>
            </div>
            <div class="answer-strip" id="answerStrip" aria-live="polite"></div>
            <div class="stage-notice" id="stageNotice" hidden></div>
          </div>

          <div class="inverse-view" id="inverseView"></div>
        </section>
      </main>

      <footer class="info-footer">
        <details class="info-disclosure">
          <summary>Model &amp; engine info</summary>
          <div class="info-grid">
            <p>
              <strong>Fixed model</strong><br>
              <span class="fixed-model-pill">
                τ<sub>s</sub> = 0, τ = τ<sub>b</sub>, N = ${fixed.N},
                k₀ = ${formatValue(fixed.k0)}, γ = ${formatValue(fixed.gamma)}, ψ = π/2,
                T<sub>sim,max</sub> = ${formatValue(fixed.T_sim_max)} s ·
                f₀ = ω₀ / (2π), T₀ = 1 / f₀
              </span>
            </p>
            <p>
              <strong>Browser engine</strong><br>
              Presets are served as static data. Custom inference uses Pyodide + NumPy/SciPy
              locally in your browser, with no server compute.
            </p>
          </div>
        </details>
      </footer>
    </div>

    ${renderSiteFooter("inverse")}
  `;

  const appEl = byId<HTMLDivElement>("inverseApp");
  const presetListEl = byId<HTMLDivElement>("inversePresetList");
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
  const enginePillEl = byId<HTMLDivElement>("enginePill");
  const engineDotEl = byId<HTMLSpanElement>("engineDot");
  const engineTitleEl = byId<HTMLElement>("engineTitle");
  const engineDetailEl = byId<HTMLSpanElement>("engineDetail");
  const resultTitleEl = byId<HTMLHeadingElement>("resultTitle");
  const resultBadgeEl = byId<HTMLSpanElement>("resultBadge");
  const answerStripEl = byId<HTMLDivElement>("answerStrip");
  const stageNoticeEl = byId<HTMLDivElement>("stageNotice");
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
  let activeView: ViewKind = "filaments";
  let viewCleanup: (() => void) | null = null;
  let liveRun: LiveRunState | null = null;
  let liveController: LiveStepsViewController | null = null;
  let liveUpdateRaf = 0;
  let stepsLogOpen = false;
  const filamentState: FilamentViewState = {
    obsIndex: preferredObservationIndex(PRESET_STATES[0].result),
    frame: 0,
  };
  let engineState: "loading" | "ready" | "error" = "loading";
  let engineStage = "Starting Python engine in the background…";

  function resetFilamentState(result: InferenceResult): void {
    filamentState.obsIndex = preferredObservationIndex(result);
    filamentState.frame = 0;
  }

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
    stepsLogOpen = false;
    resetFilamentState(stored.result);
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
    if (resultChanged && currentResult) {
      resetFilamentState(currentResult.result);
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
  }

  function progressText(): string {
    if (!running) return "";
    if (!progress) {
      return engineState === "ready"
        ? "Preparing observations…"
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

  function renderAnswerStrip(): void {
    if (running) {
      answerStripEl.innerHTML = `<div class="answer-empty">Inference running — new estimates will appear when complete.</div>`;
      return;
    }
    if (!currentResult) {
      answerStripEl.innerHTML = `<div class="answer-empty">No result yet — adjust the setup and press Run.</div>`;
      return;
    }
    const result = currentResult.result;
    const paramItems = result.rows.map((row) => `
      <div class="answer-item answer-param">
        <span class="answer-label">${escapeHtml(formatParamName(row.param))} inferred</span>
        <strong class="answer-value">${formatEstimate(row.inferred)}</strong>
        <span class="answer-sub">error ${formatRelError(row.rel_error)}</span>
      </div>
    `).join("");
    answerStripEl.innerHTML = `
      ${paramItems}
      <div class="answer-item">
        <span class="answer-label">Loss · initial → final</span>
        <strong class="answer-value">${formatLoss(result.initial_loss)} → ${formatLoss(result.inferred_loss)}</strong>
      </div>
      <div class="answer-item">
        <span class="answer-label">Runtime</span>
        <strong class="answer-value">${formatValue(result.elapsed_s)} s</strong>
        <span class="answer-sub">${escapeHtml(result.optimizer_method)}</span>
      </div>
    `;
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
      resultTitleEl.textContent = "Custom inference";
      resultBadgeEl.textContent = "Running";
      resultBadgeEl.className = "state-pill pill-running";
    } else if (match) {
      resultTitleEl.textContent = match.preset.name;
      resultBadgeEl.textContent = "Stored preset";
      resultBadgeEl.className = "state-pill pill-preset";
    } else if (currentResult) {
      resultTitleEl.textContent = "Custom inference";
      resultBadgeEl.textContent = stale ? "Stale result" : "Custom result";
      resultBadgeEl.className = stale ? "state-pill pill-modified" : "state-pill pill-custom";
    } else {
      resultTitleEl.textContent = "Custom inference";
      resultBadgeEl.textContent = "Modified";
      resultBadgeEl.className = "state-pill pill-modified";
    }

    renderAnswerStrip();

    if (running) {
      stageNoticeEl.hidden = false;
      stageNoticeEl.className = "stage-notice is-running";
      stageNoticeEl.innerHTML = `<strong>Running</strong><span>${escapeHtml(progressText())}</span>`;
    } else if (stale) {
      const originName = currentResult.origin === "preset" && currentResult.presetId
        ? (PRESET_STATES.find((s) => s.preset.id === currentResult.presetId)?.preset.name ?? "preset")
        : "custom";
      stageNoticeEl.hidden = false;
      stageNoticeEl.className = "stage-notice";
      stageNoticeEl.innerHTML = `<strong>Setup modified</strong><span>Showing the previous ${escapeHtml(originName)} result. Press Run to recompute.</span>`;
    } else {
      stageNoticeEl.hidden = true;
      stageNoticeEl.innerHTML = "";
    }

    runStatusEl.className = "run-status";
    runStatusEl.textContent = "";
    if (!running && runMessage) {
      runStatusEl.classList.add(runMessage.kind === "error" ? "error" : "info");
      runStatusEl.textContent = runMessage.text;
    } else if (!running && validation) {
      runStatusEl.textContent = "";
    } else if (!running && match) {
      runStatusEl.textContent = "Stored preset — edit setup to enable Run.";
    } else if (!running && stale) {
      runStatusEl.textContent = "";
    } else if (!running) {
      runStatusEl.textContent = "Adjust the setup and press Run.";
    }
    updateViewTabs();
    if (running) scheduleLiveUpdate();
  }

  function buildLiveState(): LiveStepsViewState | null {
    if (!liveRun) return null;
    const paramKeys = Array.from(new Set([
      ...liveRun.passes.flatMap((pass) => pass.params),
      ...liveRun.steps.flatMap((step) => Object.keys(step.params ?? {})),
    ]));
    return {
      steps: liveRun.steps,
      paramKeys,
      truthByParam: truthMapForSetup(liveRun.setup),
      passes: liveRun.passes,
      statusText: progressText(),
    };
  }

  function scheduleLiveUpdate(): void {
    if (liveUpdateRaf) return;
    liveUpdateRaf = requestAnimationFrame(() => {
      liveUpdateRaf = 0;
      if (!running || activeView !== "steps" || !liveController) return;
      const state = buildLiveState();
      if (state) liveController.update(state);
    });
  }

  function stopLiveRun(): void {
    if (liveUpdateRaf) {
      cancelAnimationFrame(liveUpdateRaf);
      liveUpdateRaf = 0;
    }
    liveRun = null;
  }

  function renderActiveView(): void {
    if (viewCleanup) {
      viewCleanup();
      viewCleanup = null;
    }
    liveController = null;
    inverseViewEl.innerHTML = "";
    if (running) {
      if (activeView === "steps" && liveRun) {
        const state = buildLiveState();
        if (state) {
          const controller = mountLiveStepsView(inverseViewEl, state, {
            openLog: stepsLogOpen,
            onLogToggle: (open) => {
              stepsLogOpen = open;
            },
          });
          liveController = controller;
          viewCleanup = () => {
            controller.destroy();
            if (liveController === controller) liveController = null;
          };
        }
      } else {
        inverseViewEl.innerHTML = `<div class="panel-card empty-view is-running">Inference running — live progress is shown in the Steps tab.</div>`;
      }
      return;
    }
    if (!currentResult) {
      inverseViewEl.innerHTML = `<div class="panel-card empty-view">Select a preset or press Run to see inference results.</div>`;
      return;
    }
    if (activeView === "results") {
      viewCleanup = renderResultsView(inverseViewEl, currentResult.result);
    } else if (activeView === "steps") {
      viewCleanup = renderStepsView(inverseViewEl, currentResult.result, {
        openLog: currentResult.origin === "custom" ? stepsLogOpen : false,
      });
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

  function livePassNamed(name: string): LivePassView | null {
    if (!liveRun) return null;
    let pass = liveRun.passes.find((item) => item.name === name);
    if (!pass) {
      pass = { name, params: [], status: "pending", result: null };
      liveRun.passes.push(pass);
    }
    return pass;
  }

  function handleProgress(p: InferenceProgress): void {
    if (!running) return;
    const passName = p.pass_name ?? "Pass";
    const pass = p.event === "note" ? null : livePassNamed(passName);
    if (p.event === "pass_start") {
      progress = { message: `${passName} started…` };
      if (pass) {
        pass.status = "active";
        pass.result = null;
        if (p.param_keys?.length) pass.params = [...p.param_keys];
      }
    } else if (p.event === "iter") {
      progress = {
        passName: p.pass_name,
        iteration: p.iteration,
        loss: p.loss,
        elapsed: p.elapsed_s,
      };
      if (pass) pass.status = "active";
      if (liveRun) {
        liveRun.steps.push({
          pass_name: passName,
          start: p.start ?? null,
          iteration: p.iteration ?? liveRun.steps.length + 1,
          loss: p.loss ?? null,
          nfev: p.nfev ?? null,
          elapsed_s: p.elapsed_s ?? 0,
          params: { ...(p.params ?? {}) },
          phase: p.phase ?? "local",
        });
      }
    } else if (p.event === "hessian") {
      progress = { message: `${passName} · computing Hessian…` };
      if (pass) pass.status = "hessian";
    } else if (p.event === "pass_done") {
      const loss = p.result?.loss;
      progress = {
        message: `${passName} complete${loss != null ? ` · loss ${formatLoss(loss)}` : ""}`,
      };
      if (pass) {
        pass.status = "done";
        pass.result = (p.result as PassResultData | undefined) ?? null;
      }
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
    stepsLogOpen = true;
    liveRun = {
      setup: snapshot,
      steps: [],
      passes: plannedPasses(snapshot),
    };
    activeView = "steps";
    applyDisabledState();
    updateValidationAndRun();
    updateChrome();
    renderActiveView();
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
      stopLiveRun();
      running = false;
      progress = null;
      runMessage = {
        kind: "info",
        text: "Inference complete — result updated.",
      };
      resetFilamentState(result);
      applyDisabledState();
      updateValidationAndRun();
      updateChrome();
      renderActiveView();
    } catch (err) {
      if (token !== runToken) return;
      stopLiveRun();
      running = false;
      progress = null;
      const message = err instanceof Error ? err.message : String(err);
      runMessage = { kind: "error", text: message };
      applyDisabledState();
      updateValidationAndRun();
      updateChrome();
      renderActiveView();
    }
  }

  runBtn.addEventListener("click", () => {
    void runCustom();
  });

  cancelBtn.addEventListener("click", () => {
    if (!running) return;
    runToken += 1;
    stopLiveRun();
    running = false;
    progress = null;
    runMessage = { kind: "info", text: "Inference cancelled — press Run to retry." };
    engine.cancel("Inference cancelled.");
    setEngineState("loading", "Restarting Python engine…");
    applyDisabledState();
    updateValidationAndRun();
    updateChrome();
    renderActiveView();
  });

  function setEngineState(state: "loading" | "ready" | "error", detail: string): void {
    engineState = state;
    engineStage = detail;
    engineDotEl.className = `engine-dot ${state}`;
    if (state === "ready") {
      setText(engineTitleEl, "Python engine ready");
      setText(engineDetailEl, "Custom inference enabled");
    } else if (state === "error") {
      setText(engineTitleEl, "Python engine unavailable");
      setText(engineDetailEl, detail);
    } else {
      setText(engineTitleEl, "Python engine");
      setText(engineDetailEl, detail);
    }
    enginePillEl.title = `${engineTitleEl.textContent ?? "Python engine"} · ${detail}`;
    enginePillEl.classList.toggle("is-ready", state === "ready");
    enginePillEl.classList.toggle("is-error", state === "error");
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
