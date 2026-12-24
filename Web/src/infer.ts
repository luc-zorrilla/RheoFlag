import uPlot from "uplot";
import type { EngineClient } from "./engineClient";
import {
  attr, buildRequest, clamp, defaultConfig, downloadText, enabledParamKeys, expectedObservationLength,
  FILTER_LABELS, FILTERS, fin, fmtNum, fmtSci, hasPack, importObservationsCsv, INFER_PRESETS,
  INITIAL_KINDS, jsonSafe, loadConfigFromUrl, MAX_PASSES, MAX_STARTS, normalizeInferenceResult,
  num, observationsToCsv, OPT_METHOD_LABELS, OPT_METHODS, paramLabelHtml, paramLabelText,
  parseConfigImport, PI, PARAM_KEYS, sanitizeConfig, toF64, encodeInferUrl,
} from "./inferConfig";
import { drawShapeOverlay, makeChart, setChartData } from "./plots";
import { FIXED } from "./schema";
import type { SimSnapshot } from "./simulate";
import type {
  InferParamKey, InferUiConfig, InferenceProgress, InferenceRequest,
  InferenceResult, LandscapeResult, ObservationResult, PassOut, StoredObservation,
} from "./types";

export interface InferContext {
  engine: EngineClient;
  getSimSnapshot(): SimSnapshot | null;
  applyToSim(patch: Record<string, number | boolean | string>, opts?: { run?: boolean }): void;
}

export interface InferHandle {
  setVisible(visible: boolean): void;
  writeUrl(): void;
  setStage(msg: string): void;
}

export function mountInfer(root: HTMLElement, ctx: InferContext): InferHandle {
  const q = <T extends HTMLElement = HTMLElement>(sel: string) => root.querySelector<T>(sel)!;

  root.innerHTML = `
  <div class="layout infer-layout">
    <aside class="panel controls infer-controls" aria-label="inference setup">
      <div class="presets">
        <h2>Inference presets</h2>
        <div class="preset-row" id="inf-preset-row"></div>
        <p id="inf-preset-note" class="note"></p>
        <div class="actions import-actions">
          <label class="btn-file small-btn">Import JSON<input type="file" accept=".json,application/json" data-file="json" /></label>
          <label class="btn-file small-btn">Import observations CSV<input type="file" accept=".csv,text/csv" data-file="csv" /></label>
        </div>
      </div>
      <div id="inf-target"></div>
      <div id="inf-params"></div>
      <div id="inf-passes"></div>
      <div id="inf-optimizer"></div>
      <div class="actions">
        <button id="inf-run" class="primary" data-action="run">▶ Run inference</button>
        <button id="inf-cancel" data-action="cancel" disabled>Cancel</button>
      </div>
      <p id="inf-status" class="status" role="status">Runtime loads on first run (one-time, then cached).</p>
      <p class="note">Everything runs locally with the shared Python physics core in Pyodide. Synthetic configurations (without observation arrays) are encoded in the URL for sharing.</p>
    </aside>

    <section class="stage">
      <div class="card" id="inf-progress-card">
        <div class="card-head">
          <h2>Optimization progress</h2>
          <span id="inf-live-status" class="note">No run yet.</span>
        </div>
        <div id="inf-live-stats" class="live-stats"><span class="note">Run inference to stream loss iterations here.</span></div>
        <div id="inf-loss-chart"></div>
      </div>

      <div class="card" id="inf-results-card">
        <div class="card-head"><h2>Results</h2></div>
        <div id="inf-summary" class="summary-grid"><p class="note">Run an inference pass to see parameter estimates.</p></div>
        <div id="inf-result-actions" class="actions result-actions"></div>
        <div id="inf-table"></div>
        <div id="inf-messages"></div>
      </div>

      <div class="card" id="inf-details-card">
        <div class="tabs" role="tablist">
          <button class="tab active" data-action="tab" data-tab="fits">Fits &amp; trajectories</button>
          <button class="tab" data-action="tab" data-tab="hessian">Hessian &amp; uncertainty</button>
          <button class="tab" data-action="tab" data-tab="landscape">Cost landscape</button>
        </div>
        <div class="tab-panel active" data-panel="fits"><p class="note">Run inference to compare observed, initial and inferred filament shapes.</p></div>
        <div class="tab-panel" data-panel="hessian"><p class="note">Enable “Compute Hessian” to estimate parameter uncertainty at the optimum.</p></div>
        <div class="tab-panel" data-panel="landscape"></div>
      </div>
    </section>
  </div>`;

  let config: InferUiConfig = loadConfigFromUrl();
  const state = {
    task: null as "infer" | "landscape" | null,
    cancelled: false,
    result: null as InferenceResult | null,
    lastRequest: null as InferenceRequest | null,
    activeTab: "fits" as "fits" | "hessian" | "landscape",
    landscapeResult: null as LandscapeResult | null,
    landscapeParam: "Sp4" as string,
    landscapePoints: 21,
    lossPoints: [] as { step: number; loss: number }[],
    live: null as InferenceProgress | null,
    fitCharts: [] as uPlot[],
    fitCanvasData: [] as { canvas: HTMLCanvasElement; obs: ObservationResult }[],
    lossChart: null as uPlot | null,
    landscapeChart: null as uPlot | null,
    lastPresetNote: "",
    busy: false,
  };

  // ---- progress / loss chart ------------------------------------------------
  const lossHost = q("#inf-loss-chart");
  state.lossChart = makeChart(lossHost, [{ label: "log₁₀ objective", color: "#2563eb" }], "optimizer step");

  function updateLossChart() {
    if (!state.lossChart) return;
    const xs = state.lossPoints.map((p) => p.step);
    const ys = state.lossPoints.map((p) => Math.log10(Math.max(p.loss, 1e-300)));
    setChartData(state.lossChart, xs, [ys]);
  }

  function destroyChart(chart: uPlot | null) {
    if (chart) { try { chart.destroy(); } catch { /* ignore */ } }
  }

  function renderLive() {
    const host = q("#inf-live-stats");
    const live = state.live;
    const status = q("#inf-live-status");
    if (!live) {
      host.innerHTML = `<span class="note">Run inference to stream loss iterations here.</span>`;
      return;
    }
    status.textContent = live.event === "hessian"
      ? `Computing Hessian (${live.pass_name ?? ""})…`
      : live.event === "pass_done"
        ? `Pass ${live.pass_name ?? ""} done`
        : `Pass ${live.pass_name ?? ""}${live.start ? ` · start ${live.start}` : ""}`;
    const params = live.params && !Array.isArray(live.params)
      ? Object.entries(live.params).map(([k, v]) => `${paramLabelText[k as InferParamKey] ?? k}=${fmtNum(v, 5)}`).join(" · ")
      : "";
    const cells: [string, string][] = [
      ["Pass", live.pass_name ?? "—"],
      ["Iteration", live.iteration != null ? String(live.iteration) : "—"],
      ["Evaluations", live.nfev != null ? String(live.nfev) : "—"],
      ["Elapsed", live.elapsed_s != null ? `${live.elapsed_s.toFixed(1)} s` : "—"],
      ["Objective", fmtSci(live.loss)],
    ];
    host.innerHTML = cells.map(([label, value]) =>
      `<div class="live-stat"><span>${label}</span><strong>${attr(value)}</strong></div>`).join("") +
      (params ? `<div class="live-params mono">${attr(params)}</div>` : "");
  }

  function setStatus(msg: string, isError = false) {
    const el = q("#inf-status");
    el.textContent = msg;
    el.classList.toggle("error", isError);
  }

  function syncButtons() {
    const runBtn = q<HTMLButtonElement>("#inf-run");
    const cancelBtn = q<HTMLButtonElement>("#inf-cancel");
    if (runBtn) runBtn.toggleAttribute("disabled", state.task !== null);
    if (cancelBtn) cancelBtn.toggleAttribute("disabled", state.task === null);
    const landBtn = root.querySelector<HTMLButtonElement>("#inf-landscape-run");
    if (landBtn) landBtn.disabled = state.task !== null || !state.result;
  }

  function persistUrl() {
    history.replaceState(null, "", encodeInferUrl(config));
  }

  // ---- control rendering ----------------------------------------------------
  function renderPresets() {
    q("#inf-preset-row").innerHTML = INFER_PRESETS.map((p) =>
      `<button class="chip" data-action="preset" data-preset="${attr(p.id)}">${attr(p.name)}</button>`).join("");
    q("#inf-preset-note").textContent = state.lastPresetNote;
  }

  function renderTarget() {
    const snap = ctx.getSimSnapshot();
    const sim = config.sim;
    const sourceOpts = [
      ["synthetic", "Synthetic ground truth"],
      ["observations", "Captured / imported observations"],
    ].map(([v, l]) => `<option value="${v}" ${config.targetSource === v ? "selected" : ""}>${l}</option>`).join("");
    const icOpts = INITIAL_KINDS.map((k) => `<option value="${attr(k)}" ${sim.initial_kind === k ? "selected" : ""}>${attr(k)}</option>`).join("");
    const internalGrid = (kind: "true" | "base", values: Record<InferParamKey, number>, disabled = false) =>
      PARAM_KEYS.map((key) =>
        `<label class="mini-field"><span>${paramLabelHtml(key)}</span>
          <input type="number" step="any" data-bind="${kind}" data-key="${key}" value="${num(values[key])}" ${disabled ? "disabled" : ""} /></label>`).join("");

    let body = `
      <div class="inf-grid">
        <div class="mini-field"><span>Mode</span>
          <label class="check-inline"><input type="checkbox" data-bind="sim" data-field="dynamic" ${sim.dynamic ? "checked" : ""} /> Dynamic trajectory</label>
        </div>
        <label class="mini-field"><span>Initial shape</span>
          <select data-bind="sim" data-field="initial_kind">${icOpts}</select>
        </label>
        <label class="mini-field"><span>T<sub>max</sub></span>
          <input type="number" step="any" min="0.001" data-bind="sim" data-field="T_max" value="${num(sim.T_max)}" /></label>
        <label class="mini-field"><span>N<sub>T</sub> <span class="hint">${sim.dynamic ? "(2–500)" : "(static: ignored)"}</span></span>
          <input type="number" step="1" min="2" max="500" data-bind="sim" data-field="N_T" value="${num(sim.N_T)}" ${sim.dynamic ? "" : "disabled"} /></label>
      </div>
      <p class="note mode-note">${sim.dynamic
        ? "Dynamic BDF trajectories are much slower in the browser. Keep N<sub>T</sub> small and set a conservative time budget."
        : "Static equilibrium: one state vector per observation, solved by root find with a stability check (fast)."}</p>`;

    if (config.targetSource === "synthetic") {
      body += `
        <div class="inf-subhead">True internal parameters <span class="hint">(data generator)</span></div>
        <div class="mini-grid">${internalGrid("true", config.trueInternal)}</div>
        <div class="inf-subhead">Observation conditions</div>
        <div class="cond-list">
          ${config.conditions.map((c, i) => `
            <div class="cond-row">
              <input type="text" data-bind="cond" data-index="${i}" data-field="label" value="${attr(c.label)}" aria-label="condition label" placeholder="label" />
              <input type="number" step="any" min="0" data-bind="cond" data-index="${i}" data-field="A" value="${num(c.A)}" title="A" placeholder="A" />
              <input type="number" step="any" min="0" data-bind="cond" data-index="${i}" data-field="w0" value="${num(c.w0)}" title="ω₀" placeholder="ω₀" />
              <input type="number" step="any" data-bind="cond" data-index="${i}" data-field="psiPi" value="${num(c.psi / PI)}" title="ψ (×π)" placeholder="ψ/π" />
              <button class="icon-btn" title="Remove condition" data-action="remove-condition" data-index="${i}" ${config.conditions.length <= 1 ? "disabled" : ""}>✕</button>
            </div>`).join("")}
        </div>
        <div class="cond-head"><span class="note">label · A · ω₀ · ψ (×π)</span>
          <button class="small-btn" data-action="add-condition">+ Add condition</button></div>
        <p class="note">Pass filters select observations by ω₀: ω₀ = 0 for steady/elastic passes, ω₀ ≠ 0 for oscillatory/viscous passes (dynamic mode only).</p>`;
    } else {
      const observed = config.observations;
      const warn = obsShapeWarning();
      body += `
        <div class="inf-subhead">Background internal parameters <span class="hint">(assumed known when not inferred)</span></div>
        <div class="mini-grid">${internalGrid("base", config.baseInternal)}</div>
        <div class="inf-subhead">Observations</div>
        <div class="actions obs-actions">
          <button class="small-btn" data-action="capture" ${snap ? "" : "disabled"} title="${snap ? "Use the latest Simulate run" : "Run a simulation in the Simulate lab first"}">＋ Capture current simulation run</button>
          <button class="small-btn" data-action="clear-obs" ${observed.length ? "" : "disabled"}>Clear</button>
        </div>
        <p class="note">${snap ? `Latest forward run: ${attr(snap.label)} (${snap.result.static ? "static" : `${snap.result.nT} frames`}).` : "No forward run yet — run one in the Simulate lab to capture it."}
        JSON/CSV observations are stored locally in the page; only synthetic configs are put in the URL.</p>
        <label class="check-inline"><input type="checkbox" data-bind="trueKnown" ${config.trueInternalKnown ? "checked" : ""} /> Known true values for comparison</label>
        <div class="mini-grid">${internalGrid("true", config.trueInternal, !config.trueInternalKnown)}</div>
        <div class="obs-list">
          ${observed.length ? observed.map((o, i) => {
            const nSamples = o.states.length / (FIXED.N + 2);
            return `<div class="obs-item">
              <div><strong>${attr(o.label)}</strong>
                <span class="note">A=${fmtNum(o.A, 4)} · ω₀=${fmtNum(o.w0, 4)} · ψ=${fmtNum(o.psi / PI, 4)}π · ${Number.isInteger(nSamples) ? `${nSamples} sample${nSamples === 1 ? "" : "s"}` : `${o.states.length} values`}</span></div>
              <button class="icon-btn" title="Remove observation" data-action="remove-obs" data-index="${i}">✕</button>
            </div>`;
          }).join("") : `<p class="note">No observations loaded yet.</p>`}
        </div>
        <p id="inf-obs-warning" class="status error">${warn ? attr(warn) : ""}</p>`;
    }

    q("#inf-target").innerHTML = `
      <section class="inf-section">
        <h3>1 · Target data</h3>
        <label class="mini-field"><span>Target source</span>
          <select data-bind="source">${sourceOpts}</select></label>
        ${body}
      </section>`;
  }

  function obsShapeWarning(): string {
    if (config.targetSource !== "observations" || !config.observations.length) return "";
    const expected = expectedObservationLength(config.sim);
    const bad = config.observations.findIndex((o) => o.states.length !== expected);
    if (bad < 0) return "";
    return `Observation ${bad + 1} has ${config.observations[bad].states.length} state values, but the current mode/sampling expects ${expected}. Match the captured simulation settings (mode, N_T).`;
  }

  function updateObsWarning() {
    const el = root.querySelector<HTMLElement>("#inf-obs-warning");
    if (el) el.textContent = obsShapeWarning();
  }

  function renderParams() {
    const rows = PARAM_KEYS.map((key) => {
      const p = config.paramSettings[key];
      return `<div class="param-row ${p.enabled ? "enabled" : ""}">
        <label class="param-toggle"><input type="checkbox" data-bind="param-enabled" data-key="${key}" ${p.enabled ? "checked" : ""} />
          <span>${paramLabelHtml(key)}</span></label>
        <div class="param-bounds">
          <label><span>guess</span><input type="number" step="any" data-bind="param" data-key="${key}" data-field="guess" value="${num(p.guess)}" ${p.enabled ? "" : "disabled"} /></label>
          <label><span>lower</span><input type="number" step="any" data-bind="param" data-key="${key}" data-field="lower" value="${num(p.lower)}" ${p.enabled ? "" : "disabled"} /></label>
          <label><span>upper</span><input type="number" step="any" data-bind="param" data-key="${key}" data-field="upper" value="${num(p.upper)}" ${p.enabled ? "" : "disabled"} /></label>
        </div>
      </div>`;
    }).join("");
    q("#inf-params").innerHTML = `
      <section class="inf-section">
        <h3>2 · Parameters to infer</h3>
        <p class="note">Fixed browser parameters: N = ${FIXED.N}, k₀ = 1e12, γ = ${FIXED.gamma}. Sp⁴ lower bound must be positive; other bounds ≥ 0.</p>
        <div class="param-list">${rows}</div>
      </section>`;
  }

  function renderPasses() {
    const enabled = enabledParamKeys(config);
    const passCards = config.passes.map((p, i) => {
      const paramChecks = enabled.length ? enabled.map((key) =>
        `<label class="check-inline"><input type="checkbox" data-bind="pass-param" data-pass="${i}" data-key="${key}" ${p.params.includes(key) ? "checked" : ""} /> ${paramLabelText[key]}</label>`).join("")
        : `<span class="note">Enable a parameter above first.</span>`;
      const filterOpts = FILTERS.map((f) => `<option value="${f}" ${p.filter === f ? "selected" : ""}>${attr(FILTER_LABELS[f])}</option>`).join("");
      const fixedKeys = PARAM_KEYS.filter((k) => !p.params.includes(k));
      const fixedInputs = fixedKeys.length ? fixedKeys.map((key) => {
        const v = p.fixed[key];
        return `<label class="mini-field"><span>${paramLabelText[key]}</span>
          <input type="number" step="any" data-bind="pass-fixed" data-pass="${i}" data-key="${key}" value="${v == null ? "" : num(v)}" placeholder="background" /></label>`;
      }).join("") : `<span class="note">All parameters are inferred in this pass.</span>`;
      return `<div class="pass-card">
        <div class="pass-head">
          <input type="text" data-bind="pass-name" data-pass="${i}" value="${attr(p.name)}" aria-label="pass name" placeholder="Pass ${i + 1}" />
          <button class="icon-btn" title="Remove pass" data-action="remove-pass" data-pass="${i}" ${config.passes.length <= 1 ? "disabled" : ""}>✕</button>
        </div>
        <div class="pass-params">${paramChecks}</div>
        <label class="mini-field"><span>Data filter</span><select data-bind="pass-filter" data-pass="${i}">${filterOpts}</select></label>
        <details class="pass-fixed"><summary>Fixed overrides <span class="hint">(blank = background)</span></summary>
          <div class="mini-grid">${fixedInputs}</div></details>
      </div>`;
    }).join("");
    q("#inf-passes").innerHTML = `
      <section class="inf-section">
        <h3>3 · Passes</h3>
        <p class="note">Passes run sequentially; each later pass inherits parameters inferred by earlier passes unless overridden.</p>
        <div class="pass-list">${passCards}</div>
        <div class="actions">
          <button class="small-btn" data-action="add-pass" ${config.passes.length >= MAX_PASSES ? "disabled" : ""}>+ Add pass</button>
          <span class="note">${config.passes.length}/${MAX_PASSES} passes</span>
        </div>
      </section>`;
  }

  function renderOptimizer() {
    const o = config.optimizer;
    const methodOpts = OPT_METHODS.map((m) => `<option value="${m}" ${o.method === m ? "selected" : ""}>${attr(OPT_METHOD_LABELS[m])}</option>`).join("");
    const showStarts = o.method === "multistart-lbfgsb";
    q("#inf-optimizer").innerHTML = `
      <section class="inf-section">
        <h3>4 · Optimizer &amp; uncertainty</h3>
        <label class="mini-field"><span>Method</span><select data-bind="opt" data-field="method">${methodOpts}</select></label>
        <div class="inf-grid">
          <label class="mini-field"><span>Max iterations</span><input type="number" step="1" min="1" data-bind="opt" data-field="max_iter" value="${num(o.max_iter)}" /></label>
          <label class="mini-field"><span>Max evaluations</span><input type="number" step="1" min="1" data-bind="opt" data-field="max_evals" value="${num(o.max_evals)}" /></label>
          <label class="mini-field"><span>Time budget (s)</span><input type="number" step="any" min="1" data-bind="opt" data-field="time_budget_s" value="${num(o.time_budget_s)}" /></label>
          <label class="mini-field"><span>Seed</span><input type="number" step="1" data-bind="opt" data-field="seed" value="${num(o.seed)}" /></label>
          ${showStarts ? `<label class="mini-field"><span>Multistarts (1–${MAX_STARTS})</span><input type="number" step="1" min="1" max="${MAX_STARTS}" data-bind="opt" data-field="starts" value="${num(o.starts)}" /></label>` : ""}
        </div>
        <label class="check-inline"><input type="checkbox" data-bind="hessian" ${config.computeHessian ? "checked" : ""} /> Compute Hessian &amp; standard errors at the optimum</label>
        <p class="note">Dynamic mode uses a larger finite-difference step for L-BFGS-B; static runs are fast, dynamic runs are much slower in-browser.</p>
      </section>`;
  }

  function renderControls() {
    renderTarget();
    renderParams();
    renderPasses();
    renderOptimizer();
    syncButtons();
  }

  // ---- event handlers --------------------------------------------------------
  function handleProgress(ev: InferenceProgress) {
    if (ev.event === "note") {
      if (ev.message) setStatus(ev.message);
      return;
    }
    if (ev.event === "iter") {
      state.live = ev;
      if (typeof ev.loss === "number" && Number.isFinite(ev.loss)) {
        state.lossPoints.push({ step: state.lossPoints.length + 1, loss: ev.loss });
        updateLossChart();
      }
      renderLive();
    } else if (ev.event === "pass_start") {
      state.live = { ...ev, iteration: 0, nfev: 0, elapsed_s: 0, loss: null };
      renderLive();
      setStatus(`Running pass “${ev.pass_name ?? ""}”: ${(ev.param_keys ?? []).map((k) => paramLabelText[k as InferParamKey] ?? k).join(", ")}…`);
    } else if (ev.event === "hessian") {
      state.live = { ...ev, loss: state.live?.loss ?? null };
      renderLive();
      setStatus(`Computing Hessian for pass “${ev.pass_name ?? ""}”…`);
    } else if (ev.event === "pass_done") {
      state.live = {
        ...(state.live ?? { event: "pass_done" }),
        event: "pass_done",
        pass_name: ev.pass_name,
        iteration: ev.result?.n_iter,
        nfev: ev.result?.nfev,
        loss: ev.result?.loss ?? state.live?.loss,
      };
      renderLive();
    }
  }

  function setTask(task: "infer" | "landscape" | null) {
    state.task = task;
    syncButtons();
  }

  function cancelTask() {
    if (!state.task) return;
    state.cancelled = true;
    const reason = state.task === "infer" ? "Inference cancelled." : "Landscape cancelled.";
    ctx.engine.cancel(reason);
    setStatus(`${reason} Solver worker restarted.`);
    q("#inf-live-status").textContent = "Cancelled.";
  }

  async function runInference() {
    if (state.task) return;
    let request: InferenceRequest;
    try {
      request = buildRequest(config);
    } catch (e) {
      setStatus(e instanceof Error ? e.message : String(e), true);
      return;
    }
    state.lastRequest = request;
    state.cancelled = false;
    state.live = null;
    state.lossPoints = [];
    updateLossChart();
    renderLive();
    q("#inf-live-status").textContent = "Starting…";
    destroyChart(state.landscapeChart);
    state.landscapeChart = null;
    state.landscapeResult = null;
    setTask("infer");
    setStatus("Preparing inference run (in-browser)…");
    try {
      const raw = await ctx.engine.infer(request, handleProgress);
      const result = normalizeInferenceResult(raw);
      state.result = result;
      state.live = {
        event: "pass_done",
        pass_name: result.passes.map((p) => p.name).join(" → "),
        iteration: result.rows.reduce((a, r) => a + r.n_iter, 0),
        nfev: result.rows.reduce((a, r) => a + r.nfev, 0),
        elapsed_s: result.elapsed_s,
        loss: result.inferred_loss,
      };
      renderLive();
      q("#inf-live-status").textContent = `Finished in ${result.elapsed_s.toFixed(2)} s`;
      renderAllResults();
      setResultTab("fits");
      renderLandscapePanel();
      syncButtons();
      setStatus(`Inference done in ${result.elapsed_s.toFixed(2)} s (in-browser).`);
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      if (state.cancelled) {
        setStatus(msg || "Inference cancelled. Solver worker restarted.");
        q("#inf-live-status").textContent = "Cancelled.";
      } else {
        setStatus(msg, true);
        q("#inf-live-status").textContent = "Failed.";
      }
    } finally {
      setTask(null);
    }
  }

  function handleChange(e: Event) {
    const target = e.target as HTMLInputElement | HTMLSelectElement;
    if (!(target instanceof HTMLElement)) return;
    if (target instanceof HTMLInputElement && target.dataset.file) {
      void importFile(target);
      return;
    }
    const bind = target.dataset.bind;
    if (!bind) return;
    const value = target.value;
    const checked = target instanceof HTMLInputElement ? target.checked : false;
    const readNum = (fallback: number): number | null => {
      const v = Number(target.value);
      if (!Number.isFinite(v)) {
        target.value = num(fallback);
        setStatus("Please enter a finite number.", true);
        return null;
      }
      return v;
    };

    switch (bind) {
      case "source": {
        config.targetSource = value === "observations" ? "observations" : "synthetic";
        clearResult();
        renderTarget();
        persistUrl();
        setStatus(`Target source: ${config.targetSource}.`);
        break;
      }
      case "sim": {
        const field = target.dataset.field;
        if (field === "dynamic") {
          config.sim.dynamic = checked;
          if (config.sim.dynamic && config.sim.N_T < 2) config.sim.N_T = 50;
          clearResult();
          renderTarget();
        } else if (field === "initial_kind") {
          config.sim.initial_kind = INITIAL_KINDS.includes(value) ? value : "Straight";
          updateObsWarning();
        } else if (field === "T_max") {
          const v = readNum(config.sim.T_max);
          if (v == null) return;
          if (v <= 0) { target.value = num(config.sim.T_max); setStatus("T_max must be > 0.", true); return; }
          config.sim.T_max = v;
          updateObsWarning();
        } else if (field === "N_T") {
          const v = readNum(config.sim.N_T);
          if (v == null) return;
          config.sim.N_T = clamp(Math.round(v), 2, 500);
          target.value = String(config.sim.N_T);
          updateObsWarning();
        }
        persistUrl();
        break;
      }
      case "true":
      case "base": {
        const key = target.dataset.key as InferParamKey;
        if (!PARAM_KEYS.includes(key)) return;
        const store = bind === "true" ? config.trueInternal : config.baseInternal;
        const v = readNum(store[key]);
        if (v == null) return;
        store[key] = v;
        if (bind === "true" && config.targetSource === "synthetic") config.baseInternal[key] = v;
        persistUrl();
        break;
      }
      case "trueKnown": {
        config.trueInternalKnown = checked;
        renderTarget();
        break;
      }
      case "cond": {
        const idx = Number(target.dataset.index);
        const c = config.conditions[idx];
        if (!c) return;
        const field = target.dataset.field;
        if (field === "label") c.label = value.slice(0, 120);
        else {
          const prev = field === "psiPi" ? c.psi / PI : (c as any)[field ?? ""];
          const v = readNum(Number(prev));
          if (v == null) return;
          if (field === "psiPi") c.psi = v * PI;
          else if (field === "A" || field === "w0") (c as any)[field] = v;
        }
        persistUrl();
        break;
      }
      case "param-enabled": {
        const key = target.dataset.key as InferParamKey;
        if (!PARAM_KEYS.includes(key)) return;
        config.paramSettings[key].enabled = checked;
        if (!checked) {
          for (const pass of config.passes) {
            pass.params = pass.params.filter((k) => k !== key);
          }
        }
        renderParams();
        renderPasses();
        renderLandscapePanel();
        persistUrl();
        break;
      }
      case "param": {
        const key = target.dataset.key as InferParamKey;
        const field = target.dataset.field as "guess" | "lower" | "upper";
        if (!PARAM_KEYS.includes(key) || !["guess", "lower", "upper"].includes(field)) return;
        const v = readNum(config.paramSettings[key][field]);
        if (v == null) return;
        config.paramSettings[key][field] = v;
        persistUrl();
        break;
      }
      case "pass-name": {
        const idx = Number(target.dataset.pass);
        if (config.passes[idx]) config.passes[idx].name = value.slice(0, 80);
        persistUrl();
        break;
      }
      case "pass-param": {
        const idx = Number(target.dataset.pass);
        const key = target.dataset.key as InferParamKey;
        const pass = config.passes[idx];
        if (!pass) return;
        if (checked) {
          if (!pass.params.includes(key)) pass.params.push(key);
          delete pass.fixed[key];
        } else {
          pass.params = pass.params.filter((k) => k !== key);
        }
        renderPasses();
        persistUrl();
        break;
      }
      case "pass-filter": {
        const idx = Number(target.dataset.pass);
        const pass = config.passes[idx];
        if (pass && FILTERS.includes(value as any)) pass.filter = value as any;
        persistUrl();
        break;
      }
      case "pass-fixed": {
        const idx = Number(target.dataset.pass);
        const key = target.dataset.key as InferParamKey;
        const pass = config.passes[idx];
        if (!pass) return;
        if (value.trim() === "") {
          delete pass.fixed[key];
        } else {
          const v = Number(value);
          if (!Number.isFinite(v)) {
            target.value = pass.fixed[key] == null ? "" : num(pass.fixed[key]!);
            setStatus("Fixed override must be a finite number or blank.", true);
            return;
          }
          pass.fixed[key] = v;
        }
        persistUrl();
        break;
      }
      case "opt": {
        const field = target.dataset.field;
        const o = config.optimizer;
        if (field === "method") {
          if (OPT_METHODS.includes(value as any)) o.method = value as any;
          renderOptimizer();
          syncButtons();
        } else if (field === "max_iter" || field === "max_evals") {
          const v = readNum(o[field]);
          if (v == null) return;
          o[field] = clamp(Math.round(v), 1, 100000);
          target.value = String(o[field]);
        } else if (field === "time_budget_s") {
          const v = readNum(o.time_budget_s);
          if (v == null) return;
          if (v <= 0) { target.value = num(o.time_budget_s); setStatus("Time budget must be > 0.", true); return; }
          o.time_budget_s = clamp(v, 1, 3600);
          target.value = num(o.time_budget_s);
        } else if (field === "seed") {
          const v = readNum(o.seed);
          if (v == null) return;
          o.seed = Math.round(v);
          target.value = String(o.seed);
        } else if (field === "starts") {
          const v = readNum(o.starts);
          if (v == null) return;
          o.starts = clamp(Math.round(v), 1, MAX_STARTS);
          target.value = String(o.starts);
        }
        persistUrl();
        break;
      }
      case "hessian": {
        config.computeHessian = checked;
        persistUrl();
        break;
      }
      case "landscape-param": {
        state.landscapeParam = value;
        break;
      }
      case "landscape-points": {
        state.landscapePoints = clamp(Math.round(Number(value) || 21), 5, 81);
        break;
      }
      default:
        break;
    }
  }

  async function importFile(input: HTMLInputElement) {
    const file = input.files?.[0];
    input.value = "";
    if (!file) return;
    try {
      const text = await file.text();
      if (input.dataset.file === "json") {
        const parsed: unknown = JSON.parse(text);
        const { config: cfg, note } = parseConfigImport(parsed);
        config = cfg;
        state.lastPresetNote = "";
        state.activeTab = "fits";
        clearResult();
        renderControls();
        persistUrl();
        renderLandscapePanel();
        setStatus(note);
      } else {
        const obs = importObservationsCsv(text);
        const len = obs[0].states.length;
        const sampleSize = FIXED.N + 2;
        config.targetSource = "observations";
        config.observations = obs;
        config.trueInternalKnown = false;
        if (len === sampleSize) {
          config.sim.dynamic = false;
        } else {
          config.sim.dynamic = true;
          config.sim.N_T = len / sampleSize;
        }
        state.activeTab = "fits";
        clearResult();
        renderControls();
        persistUrl();
        renderLandscapePanel();
        setStatus(
          `Imported ${obs.length} observation(s) from CSV` +
          (config.sim.dynamic ? ` (dynamic N_T=${config.sim.N_T}; check T_max matches the capture horizon).` : "."),
        );
      }
    } catch (err) {
      setStatus(`Import failed: ${err instanceof Error ? err.message : String(err)}`, true);
    }
  }

  function captureCurrentRun() {
    const snap = ctx.getSimSnapshot();
    if (!snap) {
      setStatus("Run a simulation in the Simulate lab first, then capture it here.", true);
      return;
    }
    const p = snap.params as Record<string, unknown>;
    const dynamic = !snap.result.static;
    const initialKind = INITIAL_KINDS.includes(String(p.initial_kind)) ? String(p.initial_kind) : "Straight";
    const sim = {
      dynamic,
      initial_kind: initialKind,
      T_max: fin(p.T_max, 10),
      N_T: dynamic ? snap.result.nT : 50,
    };
    const states = Array.from(snap.result.states, Number);
    const expected = expectedObservationLength(sim);
    if (states.length !== expected) {
      setStatus(`Captured trace has ${states.length} state values; expected ${expected}.`, true);
      return;
    }
    const trueInternal = {
      Sp4: fin(p.Sp4, 1),
      Beta: fin(p.Beta, 0),
      tau_b: fin(p.tau_b, 0),
      tau_s: fin(p.tau_s, 0),
    };
    const obs: StoredObservation = {
      label: `Captured ${snap.label} (A=${fmtNum(fin(p.A, 0), 4)}, ω₀=${fmtNum(dynamic ? fin(p.w0, 0) : 0, 4)})`,
      A: fin(p.A, 0),
      w0: dynamic ? fin(p.w0, 0) : 0,
      psi: fin(p.psi, PI / 2),
      states,
      true_internal: { ...trueInternal },
    };
    const sameSettings = config.targetSource === "observations"
      && config.sim.dynamic === sim.dynamic
      && config.sim.initial_kind === sim.initial_kind
      && Math.abs(config.sim.T_max - sim.T_max) < 1e-9
      && (!dynamic || config.sim.N_T === sim.N_T)
      && config.observations.every((o) => o.states.length === states.length);
    if (sameSettings) {
      config.observations = [...config.observations, obs];
    } else {
      config.observations = [obs];
    }
    config.sim = sim;
    config.targetSource = "observations";
    config.baseInternal = { ...trueInternal };
    config.trueInternal = { ...trueInternal };
    config.trueInternalKnown = true;
    state.activeTab = "fits";
    clearResult();
    renderControls();
    persistUrl();
    renderLandscapePanel();
    setStatus(`Captured forward run as observation (${dynamic ? `${states.length / (FIXED.N + 2)} frames` : "equilibrium"}).`);
  }

  function handleClick(e: MouseEvent) {
    const el = (e.target as HTMLElement).closest<HTMLElement>("[data-action]");
    if (!el) return;
    const action = el.dataset.action;
    switch (action) {
      case "preset": {
        if (state.task) { setStatus("Cancel the current task before switching presets.", true); return; }
        const preset = INFER_PRESETS.find((p) => p.id === el.dataset.preset);
        if (!preset) return;
        config = preset.make();
        state.lastPresetNote = preset.note;
        state.landscapeResult = null;
        state.landscapeParam = enabledParamKeys(config)[0] ?? "Sp4";
        state.activeTab = "fits";
        clearResult();
        renderPresets();
        renderControls();
        renderLandscapePanel();
        persistUrl();
        setStatus(`Loaded preset: ${preset.name}.`);
        break;
      }
      case "add-condition": {
        config.conditions.push({ label: `Condition ${config.conditions.length + 1}`, A: 0.1, w0: 0, psi: PI / 2 });
        renderTarget();
        persistUrl();
        break;
      }
      case "remove-condition": {
        const idx = Number(el.dataset.index);
        if (config.conditions.length > 1) config.conditions.splice(idx, 1);
        renderTarget();
        persistUrl();
        break;
      }
      case "add-pass": {
        if (config.passes.length >= MAX_PASSES) return;
        const first = enabledParamKeys(config)[0] ?? "Sp4";
        config.passes.push({ name: `Pass ${config.passes.length + 1}`, params: [first], filter: "all", fixed: {} });
        renderPasses();
        persistUrl();
        break;
      }
      case "remove-pass": {
        const idx = Number(el.dataset.pass);
        if (config.passes.length > 1) config.passes.splice(idx, 1);
        renderPasses();
        persistUrl();
        break;
      }
      case "capture": captureCurrentRun(); break;
      case "remove-obs": {
        const idx = Number(el.dataset.index);
        config.observations.splice(idx, 1);
        clearResult();
        renderTarget();
        persistUrl();
        break;
      }
      case "clear-obs": {
        config.observations = [];
        clearResult();
        renderTarget();
        persistUrl();
        break;
      }
      case "run": void runInference(); break;
      case "cancel": cancelTask(); break;
      case "tab": {
        const tab = el.dataset.tab as "fits" | "hessian" | "landscape";
        if (tab) setResultTab(tab);
        break;
      }
      case "landscape": void computeLandscape(); break;
      case "export-results-json": exportResultsJson(); break;
      case "export-results-csv": exportResultsCsv(); break;
      case "export-config": exportConfigJson(); break;
      case "export-obs-csv": exportObservationsCsv(); break;
      case "share": shareLink(); break;
      case "apply-sim": applyResultToSimulation(); break;
      default: break;
    }
  }

  // ---- results rendering -----------------------------------------------------
  const fitChartHosts: HTMLElement[] = [];

  function renderResultActions() {
    const hasResult = !!state.result;
    const obsCount = state.result?.observations.length ?? config.observations.length;
    q("#inf-result-actions").innerHTML = `
      <button class="small-btn" data-action="apply-sim" ${hasResult ? "" : "disabled"}>Apply inferred parameters to Simulate lab →</button>
      <button class="small-btn" data-action="export-results-json" ${hasResult ? "" : "disabled"}>Export results JSON</button>
      <button class="small-btn" data-action="export-results-csv" ${hasResult ? "" : "disabled"}>Export results CSV</button>
      <button class="small-btn" data-action="export-config">Export config JSON</button>
      <button class="small-btn" data-action="export-obs-csv" ${obsCount ? "" : "disabled"}>Export observations CSV</button>
      <button class="small-btn" data-action="share" title="Synthetic configs only">Copy share link</button>`;
  }

  function renderSummaryTable() {
    const res = state.result;
    if (!res) {
      q("#inf-summary").innerHTML = `<p class="note">Run an inference pass to see parameter estimates.</p>`;
      q("#inf-table").innerHTML = "";
      q("#inf-messages").innerHTML = "";
      return;
    }
    const ran = res.passes.filter((p) => !p.skipped).length;
    const stats: [string, string][] = [
      ["Initial MSE", fmtSci(res.initial_loss)],
      ["Inferred MSE", fmtSci(res.inferred_loss)],
      ["Elapsed", `${res.elapsed_s.toFixed(2)} s`],
      ["Passes run", `${ran}/${res.passes.length}`],
      ["Target", res.target.source],
      ["Final params", Object.entries(res.merged).map(([k, v]) => `${paramLabelText[k as InferParamKey] ?? k}=${fmtNum(v, 6)}`).join(" · ") || "—"],
    ];
    q("#inf-summary").innerHTML = stats.map(([label, value]) =>
      `<div class="summary-stat${label === "Final params" ? " wide" : ""}"><span>${label}</span><strong title="${attr(value)}">${attr(value)}</strong></div>`).join("");
    if (!res.rows.length) {
      q("#inf-table").innerHTML = `<p class="note">No inferred rows (all passes skipped).</p>`;
    } else {
      const rowsHtml = res.rows.map((r) => `<tr>
        <td>${attr(r.pass_name)}</td>
        <td>${attr(paramLabelText[r.param as InferParamKey] ?? r.param)}</td>
        <td class="num">${fmtNum(r.true)}</td>
        <td class="num">${fmtNum(r.initial)}</td>
        <td class="num"><strong>${fmtNum(r.inferred)}</strong></td>
        <td class="num">${r.rel_error == null ? "—" : `${(r.rel_error * 100).toPrecision(3)}%`}</td>
        <td class="num">${fmtSci(r.loss)}</td>
        <td>${r.converged ? "yes" : "no"}</td>
        <td class="num">${r.n_iter}</td>
        <td class="num">${r.nfev}</td>
        <td class="num">${r.std_error == null ? "—" : fmtNum(r.std_error)}</td>
      </tr>`).join("");
      q("#inf-table").innerHTML = `
        <div class="table-wrap"><table class="results-table">
          <thead><tr><th>Pass</th><th>Parameter</th><th>True</th><th>Initial</th><th>Inferred</th>
            <th>Rel. error</th><th>Loss</th><th>Converged</th><th>Iter</th><th>NFE</th><th>Std. error</th></tr></thead>
          <tbody>${rowsHtml}</tbody></table></div>`;
    }
    q("#inf-messages").innerHTML = res.messages.length
      ? `<details class="messages"><summary>Messages (${res.messages.length})</summary><ul>${res.messages.map((m) => `<li>${attr(m)}</li>`).join("")}</ul></details>`
      : "";
  }

  function lastFrame(obs: ObservationResult, pack: { nodes: Float64Array; nodes_shape: number[] }, fallbackNodes: number): Float64Array {
    const nT = pack.nodes_shape[0] ?? 1;
    const nNodes = pack.nodes_shape[1] ?? fallbackNodes;
    const offset = (nT - 1) * nNodes * 2;
    return pack.nodes.slice(offset, offset + nNodes * 2);
  }

  function endToEndSeries(nodes: Float64Array, shape: number[]): number[] {
    const nT = shape[0] ?? 1;
    const nNodes = shape[1] ?? FIXED.N + 1;
    const out: number[] = [];
    for (let t = 0; t < nT; t++) {
      const base = t * nNodes * 2;
      const tip = base + (nNodes - 1) * 2;
      const dx = nodes[tip] - nodes[base];
      const dy = nodes[tip + 1] - nodes[base + 1];
      out.push(Math.hypot(dx, dy));
    }
    return out;
  }

  function drawFitCanvases() {
    for (const { canvas, obs } of state.fitCanvasData) {
      const shapes: { frame: Float64Array; color: string; width?: number; dash?: number[] }[] = [
        { frame: lastFrame(obs, obs, FIXED.N + 1), color: "#0f172a", width: 2.8 },
      ];
      if (hasPack(obs.initial)) {
        shapes.push({ frame: lastFrame(obs, obs.initial, FIXED.N + 1), color: "#d97706", width: 2.2, dash: [6, 4] });
      }
      if (hasPack(obs.inferred)) {
        shapes.push({ frame: lastFrame(obs, obs.inferred, FIXED.N + 1), color: "#059669", width: 2.4 });
      }
      const nSeg = (obs.nodes_shape[1] ?? FIXED.N + 1) - 1;
      drawShapeOverlay(canvas, shapes, nSeg);
    }
  }

  function resizeFitCharts() {
    for (let i = 0; i < state.fitCharts.length; i++) {
      const chart = state.fitCharts[i];
      const host = fitChartHosts[i];
      if (chart && host) {
        try { chart.setSize({ width: Math.max(240, host.clientWidth || 420), height: 190 }); } catch { /* ignore */ }
      }
    }
  }

  function renderFits() {
    const panel = root.querySelector<HTMLElement>('[data-panel="fits"]')!;
    for (const c of state.fitCharts) destroyChart(c);
    state.fitCharts = [];
    fitChartHosts.length = 0;
    state.fitCanvasData = [];
    const res = state.result;
    if (!res) {
      panel.innerHTML = `<p class="note">Run inference to compare observed, initial and inferred filament shapes.</p>`;
      return;
    }
    if (!res.observations.length) {
      panel.innerHTML = `<p class="note">No observation fits to display.</p>`;
      return;
    }
    panel.innerHTML = res.observations.map((obs, i) => {
      const nT = obs.nodes_shape[0] ?? 1;
      const initPack = hasPack(obs.initial) ? obs.initial : null;
      const infPack = hasPack(obs.inferred) ? obs.inferred : null;
      const lossText = `${fmtSci(initPack?.loss)} → ${fmtSci(infPack?.loss)}`;
      return `<div class="fit-card">
        <div class="fit-head">
          <div><strong>${attr(obs.label)}</strong>
            <span class="note">A=${fmtNum(obs.A, 4)} · ω₀=${fmtNum(obs.w0, 4)} · ψ=${fmtNum(obs.psi / PI, 4)}π · ${nT > 1 ? `${nT} frames` : "equilibrium"}</span></div>
          <span class="pill">MSE ${lossText}</span>
        </div>
        <div class="fit-grid ${nT > 1 ? "" : "single"}">
          <div class="fit-shape">
            <canvas class="fit-canvas" data-fit-index="${i}" aria-label="observed, initial and inferred filament shapes"></canvas>
            <div class="legend">
              <span><i style="background:#0f172a"></i>Observed</span>
              <span><i style="background:#d97706"></i>Initial guess</span>
              <span><i style="background:#059669"></i>Inferred</span>
            </div>
          </div>
          ${nT > 1 ? `<div class="fit-chart" data-fit-chart="${i}"></div>` : ""}
        </div>
      </div>`;
    }).join("");

    const canvases = panel.querySelectorAll<HTMLCanvasElement>(".fit-canvas");
    canvases.forEach((canvas) => {
      const idx = Number(canvas.dataset.fitIndex);
      const obs = res.observations[idx];
      if (obs) state.fitCanvasData.push({ canvas, obs });
    });
    drawFitCanvases();

    const T_max = res.target.sim.T_max;
    res.observations.forEach((obs, i) => {
      const host = panel.querySelector<HTMLElement>(`[data-fit-chart="${i}"]`);
      if (!host) return;
      const nT = obs.nodes_shape[0] ?? 1;
      if (nT <= 1) return;
      const x = Array.from({ length: nT }, (_, j) => (j / (nT - 1)) * T_max);
      const seriesDefs: { label: string; color: string; y: number[] }[] = [];
      const add = (label: string, color: string, pack: { nodes: Float64Array; nodes_shape: number[] } | null) => {
        if (!pack) return;
        seriesDefs.push({ label, color, y: endToEndSeries(pack.nodes, pack.nodes_shape) });
      };
      add("observed", "#0f172a", obs);
      if (hasPack(obs.initial)) add("initial", "#d97706", obs.initial);
      if (hasPack(obs.inferred)) add("inferred", "#059669", obs.inferred);
      if (!seriesDefs.length) return;
      const chart = makeChart(host, seriesDefs.map((s) => ({ label: s.label, color: s.color })), "time t");
      setChartData(chart, x, seriesDefs.map((s) => s.y));
      state.fitCharts.push(chart);
      fitChartHosts.push(host);
    });
  }

  function renderHessian() {
    const panel = root.querySelector<HTMLElement>('[data-panel="hessian"]')!;
    const res = state.result;
    if (!res) {
      panel.innerHTML = `<p class="note">Enable “Compute Hessian” and run inference to estimate parameter uncertainty.</p>`;
      return;
    }
    const parts: string[] = res.passes.map((pass: PassOut) => {
      if (pass.skipped) return `<div class="hessian-card"><strong>${attr(pass.name)}</strong><p class="note">Skipped: ${attr(pass.skip_reason ?? "no observations matched")}.</p></div>`;
      const r = pass.result;
      if (!r) return "";
      if (!r.hessian) {
        return `<div class="hessian-card"><strong>${attr(pass.name)}</strong><p class="note">No Hessian reported for this pass${r.converged ? "" : " (optimizer did not converge)"}. Enable “Compute Hessian” and re-run for uncertainty.</p></div>`;
      }
      const matrix = r.hessian.map((row) => `<tr>${row.map((v) => `<td class="num">${fmtNum(v)}</td>`).join("")}</tr>`).join("");
      const std = r.std_errors ? r.std_errors.map((s, i) => `${paramLabelText[pass.params[i] as InferParamKey] ?? pass.params[i]} = ${fmtSci(s)}`).join(" · ") : "—";
      const cov = r.covariance ? `<details><summary>Covariance matrix</summary><div class="table-wrap"><table class="matrix-table"><tbody>${r.covariance.map((row) => `<tr>${row.map((v) => `<td class="num">${fmtSci(v)}</td>`).join("")}</tr>`).join("")}</tbody></table></div></details>` : "";
      return `<div class="hessian-card">
        <div class="fit-head"><strong>${attr(pass.name)}</strong><span class="pill">Hessian at optimum</span></div>
        <p class="note">Parameters: ${pass.params.map((k) => paramLabelText[k as InferParamKey] ?? k).join(", ")} · loss ${fmtSci(r.loss)} · ${r.n_iter} iterations</p>
        <div class="table-wrap"><table class="matrix-table">
          <thead><tr><th></th>${pass.params.map((k) => `<th>${paramLabelText[k as InferParamKey] ?? k}</th>`).join("")}</tr></thead>
          <tbody>${matrix}</tbody></table></div>
        <p class="mono">Standard errors: ${attr(std)}</p>
        ${cov}
      </div>`;
    });
    panel.innerHTML = parts.join("") || `<p class="note">No passes to display.</p>`;
  }

  function renderAllResults() {
    renderResultActions();
    renderSummaryTable();
    renderFits();
    renderHessian();
    syncButtons();
  }

  function clearResult() {
    for (const c of state.fitCharts) destroyChart(c);
    state.fitCharts = [];
    fitChartHosts.length = 0;
    state.fitCanvasData = [];
    destroyChart(state.landscapeChart);
    state.landscapeChart = null;
    state.result = null;
    state.lastRequest = null;
    state.landscapeResult = null;
    renderAllResults();
    renderLandscapePanel();
    syncButtons();
    if (!state.task) {
      state.live = null;
      state.lossPoints = [];
      updateLossChart();
      renderLive();
      q("#inf-live-status").textContent = "No run yet.";
    }
  }

  function setResultTab(tab: "fits" | "hessian" | "landscape") {
    state.activeTab = tab;
    root.querySelectorAll<HTMLButtonElement>(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
    root.querySelectorAll<HTMLElement>(".tab-panel").forEach((p) => p.classList.toggle("active", p.dataset.panel === tab));
    if (tab === "fits") {
      if (state.result) {
        requestAnimationFrame(() => {
          if (state.activeTab !== "fits") return;
          drawFitCanvases();
          resizeFitCharts();
        });
      }
    } else if (tab === "landscape") {
      if (state.landscapeResult) drawLandscapeChart();
      else if (!root.querySelector("#inf-landscape-run")) renderLandscapePanel();
    }
  }

  // ---- cost landscape --------------------------------------------------------
  function renderLandscapePanel() {
    const panel = root.querySelector<HTMLElement>('[data-panel="landscape"]')!;
    const params = enabledParamKeys(config);
    if (!params.includes(state.landscapeParam as InferParamKey)) {
      state.landscapeParam = params[0] ?? "Sp4";
    }
    if (!params.length) {
      panel.innerHTML = `<p class="note">Enable at least one inference parameter to sweep a cost landscape.</p>`;
      return;
    }
    destroyChart(state.landscapeChart);
    state.landscapeChart = null;
    const paramOpts = params.map((k) => `<option value="${k}" ${state.landscapeParam === k ? "selected" : ""}>${paramLabelText[k]}</option>`).join("");
    const pointOpts = [11, 21, 31, 41].map((n) => `<option value="${n}" ${state.landscapePoints === n ? "selected" : ""}>${n}</option>`).join("");
    panel.innerHTML = `
      <div class="landscape-bar">
        <label class="mini-field"><span>Sweep parameter</span><select data-bind="landscape-param">${paramOpts}</select></label>
        <label class="mini-field"><span>Points</span><select data-bind="landscape-points">${pointOpts}</select></label>
        <button id="inf-landscape-run" class="primary small-btn" data-action="landscape" ${(!state.result || state.task) ? "disabled" : ""}>Compute landscape</button>
      </div>
      <p class="note">Sweeps one parameter across its inference bounds while holding the others at the inferred values. Run inference first to enable it.</p>
      <div id="inf-landscape-summary" class="note"></div>
      <div id="inf-landscape-chart-host"></div>`;
    if (state.landscapeResult) drawLandscapeChart();
  }

  function drawLandscapeChart() {
    const res = state.landscapeResult;
    const host = root.querySelector<HTMLElement>("#inf-landscape-chart-host");
    if (!host) return;
    destroyChart(state.landscapeChart);
    state.landscapeChart = null;
    if (!res) return;
    const points = res.values.map((v, i) => ({ x: v, y: res.losses[i] }))
      .filter((p): p is { x: number; y: number } => p.y != null && Number.isFinite(p.x) && Number.isFinite(p.y));
    const summary = root.querySelector<HTMLElement>("#inf-landscape-summary");
    if (!points.length) {
      host.innerHTML = `<p class="note">No finite cost evaluations in this sweep.</p>`;
      if (summary) summary.textContent = "";
      return;
    }
    const positiveX = points.every((p) => p.x > 0);
    const ratioX = positiveX ? Math.max(...points.map((p) => p.x)) / Math.min(...points.map((p) => p.x)) : 1;
    const useLogX = positiveX && ratioX >= 50;
    const positiveY = points.every((p) => p.y > 0);
    const ratioY = positiveY ? Math.max(...points.map((p) => p.y)) / Math.min(...points.map((p) => p.y)) : 1;
    const useLogY = positiveY && ratioY >= 100;
    const xs = points.map((p) => (useLogX ? Math.log10(p.x) : p.x));
    const ys = points.map((p) => (useLogY ? Math.log10(p.y) : p.y));
    const best = points.reduce((a, b) => (b.y < a.y ? b : a));
    if (summary) {
      summary.textContent = `Minimum loss ${fmtSci(best.y)} at ${paramLabelText[res.param as InferParamKey] ?? res.param} = ${fmtNum(best.x, 6)} ` +
        `(${points.length}/${res.values.length} finite evaluations${useLogX ? ", log-scaled x" : ""}${useLogY ? ", log-scaled loss" : ""}; ${res.elapsed_s.toFixed(2)} s).`;
    }
    host.innerHTML = `<h3 class="chart-title">${useLogY ? "log₁₀ cost" : "cost"} vs ${useLogX ? `log₁₀ ${paramLabelText[res.param as InferParamKey] ?? res.param}` : (paramLabelText[res.param as InferParamKey] ?? res.param)}</h3>`;
    const chartHost = document.createElement("div");
    host.appendChild(chartHost);
    const chart = makeChart(chartHost, [{ label: useLogY ? "log₁₀ loss" : "loss", color: "#7c3aed" }], useLogX ? `log₁₀ ${res.param}` : res.param);
    setChartData(chart, xs, [ys]);
    state.landscapeChart = chart;
  }

  async function computeLandscape() {
    if (state.task || !state.result) return;
    let request: InferenceRequest;
    try {
      request = buildRequest(config);
    } catch (e) {
      setStatus(e instanceof Error ? e.message : String(e), true);
      return;
    }
    const params = enabledParamKeys(config);
    const key = (params.includes(state.landscapeParam as InferParamKey) ? state.landscapeParam : params[0]) as InferParamKey;
    if (!key) { setStatus("Select an enabled parameter to sweep.", true); return; }
    state.landscapeParam = key;
    const base = config.targetSource === "synthetic" ? config.trueInternal : config.baseInternal;
    const reference = { ...base, ...state.result.merged };
    state.cancelled = false;
    setTask("landscape");
    setStatus(`Computing cost landscape over ${paramLabelText[key]} (${state.landscapePoints} points)…`);
    try {
      const raw = await ctx.engine.landscape(request, key, state.landscapePoints, reference);
      state.landscapeResult = raw as LandscapeResult;
      renderLandscapePanel();
      setStatus(`Cost landscape done in ${raw.elapsed_s.toFixed(2)} s.`);
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      if (state.cancelled) setStatus(msg || "Landscape cancelled. Solver worker restarted.");
      else setStatus(msg, true);
    } finally {
      setTask(null);
      syncButtons();
    }
  }

  // ---- exports & hand-off ----------------------------------------------------
  function exportResultsJson() {
    const res = state.result;
    if (!res) { setStatus("Run inference before exporting results.", true); return; }
    let request: InferenceRequest | null = state.lastRequest;
    if (!request) { try { request = buildRequest(config); } catch { request = null; } }
    const bundle = {
      type: "rheoflag-inference-result",
      version: 1,
      exportedAt: new Date().toISOString(),
      request,
      result: res,
    };
    downloadText("rheoflag-inference-results.json", JSON.stringify(jsonSafe(bundle), null, 2), "application/json");
    setStatus("Exported results JSON.");
  }

  function exportResultsCsv() {
    const res = state.result;
    if (!res) { setStatus("Run inference before exporting results.", true); return; }
    const head = ["pass", "param", "true", "initial", "inferred", "rel_error", "loss", "converged", "n_iter", "nfev", "std_error"];
    const lines = [head.join(",")];
    for (const r of res.rows) {
      lines.push([r.pass_name, r.param, r.true, r.initial, r.inferred, r.rel_error, r.loss, r.converged, r.n_iter, r.nfev, r.std_error]
        .map((v) => (v == null ? "" : String(v))).join(","));
    }
    downloadText("rheoflag-inference-results.csv", lines.join("\n") + "\n", "text/csv");
    setStatus("Exported results CSV.");
  }

  function exportConfigJson() {
    const bundle = {
      type: "rheoflag-inference-config",
      version: 1,
      exportedAt: new Date().toISOString(),
      config,
    };
    downloadText("rheoflag-inference-config.json", JSON.stringify(jsonSafe(bundle), null, 2), "application/json");
    setStatus("Exported inference configuration JSON (includes observations if loaded).");
  }

  function exportObservationsCsv() {
    const res = state.result;
    const obs = res && res.observations.length
      ? res.observations.map((o) => ({ label: o.label, A: o.A, w0: o.w0, psi: o.psi, states: o.states }))
      : config.observations;
    if (!obs.length) { setStatus("No observations available to export.", true); return; }
    try {
      downloadText("rheoflag-observations.csv", observationsToCsv(obs), "text/csv");
      setStatus(`Exported ${obs.length} observation(s) to CSV.`);
    } catch (e) {
      setStatus(e instanceof Error ? e.message : String(e), true);
    }
  }

  async function shareLink() {
    persistUrl();
    if (config.targetSource !== "synthetic") {
      setStatus("Only synthetic configurations are encoded in the URL. Use “Export config JSON” to share captured/imported observations.");
      return;
    }
    try {
      await navigator.clipboard.writeText(location.href);
      setStatus("Share link copied to clipboard.");
    } catch {
      window.prompt("Copy share link:", location.href);
    }
  }

  function applyResultToSimulation() {
    const res = state.result;
    if (!res) { setStatus("Run inference first.", true); return; }
    const patch: Record<string, number | boolean | string> = {
      ...(res.target.base_internal ?? {}),
      ...res.merged,
    };
    patch.dynamic = res.target.sim.dynamic;
    patch.initial_kind = res.target.sim.initial_kind;
    patch.T_max = res.target.sim.T_max;
    patch.N_T = res.target.sim.N_T;
    const obs = res.observations[0];
    if (obs) { patch.A = obs.A; patch.w0 = obs.w0; patch.psi = obs.psi; }
    ctx.applyToSim(patch, { run: true });
  }

  // ---- wiring ----------------------------------------------------------------
  function disposeLandscapeCharts() {
    for (const c of state.fitCharts) destroyChart(c);
    destroyChart(state.landscapeChart);
    state.fitCharts = [];
    state.landscapeChart = null;
  }

  root.addEventListener("click", handleClick);
  root.addEventListener("change", handleChange);
  window.addEventListener("resize", () => {
    if (lossHost.clientWidth > 0 && state.lossChart) {
      try { state.lossChart.setSize({ width: lossHost.clientWidth, height: 200 }); } catch { /* ignore */ }
    }
    if (state.activeTab === "fits" && state.result) {
      drawFitCanvases();
      resizeFitCharts();
    }
    const landHost = root.querySelector<HTMLElement>("#inf-landscape-chart-host");
    if (state.landscapeChart && landHost && landHost.clientWidth > 0) {
      try { state.landscapeChart.setSize({ width: landHost.clientWidth, height: 210 }); } catch { /* ignore */ }
    }
  });

  renderPresets();
  renderControls();
  renderLandscapePanel();
  renderAllResults();
  renderLive();
  syncButtons();
  void disposeLandscapeCharts; // kept referenced for potential teardown in future

  return {
    setVisible: (visible: boolean) => {
      if (!visible) return;
      renderTarget();
      renderLandscapePanel();
      syncButtons();
      requestAnimationFrame(() => {
        if (state.lossChart && lossHost.clientWidth > 0) {
          try { state.lossChart.setSize({ width: lossHost.clientWidth, height: 200 }); } catch { /* ignore */ }
        }
        if (state.activeTab === "fits" && state.result) {
          drawFitCanvases();
          resizeFitCharts();
        } else if (state.activeTab === "landscape" && state.landscapeResult) {
          drawLandscapeChart();
        }
      });
    },
    writeUrl: () => persistUrl(),
    setStage: (msg: string) => { if (state.task) setStatus(msg); },
  };
}
