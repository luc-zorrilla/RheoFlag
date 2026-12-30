import type { InferenceResult, LossStep, PassOut } from "../types";
import type { WorldBounds } from "./charts";
import {
  InverseLineChart,
  combinedNodeBounds,
  drawComparisonFilaments,
  type ComparisonFrame,
} from "./inverseCharts";
import {
  escapeHtml,
  formatEstimate,
  formatLoss,
  formatNum,
  formatParamName,
  formatRelError,
  packNodes,
  paramColor,
  relativeErrorText,
} from "./inverseModel";
import { formatValue } from "./params";

type Cleanup = (() => void) | null;

function renderMatrix(matrix: Array<Array<number | null>>): string {
  const rows = matrix.map((row) => `
    <tr>${row.map((v) => `<td>${typeof v === "number" && Number.isFinite(v) ? formatNum(v, 4) : "—"}</td>`).join("")}</tr>
  `).join("");
  return `<table class="matrix-table"><tbody>${rows}</tbody></table>`;
}

function renderPassDiag(pass: PassOut): string {
  if (pass.skipped) {
    return `
      <div class="diag-card is-skipped">
        <div class="diag-head">
          <strong>${escapeHtml(pass.name)}</strong>
          <span class="state-pill">Skipped</span>
        </div>
        <p class="diag-note">${escapeHtml(pass.skip_reason || "No matching observations.")}</p>
      </div>
    `;
  }
  const r = pass.result;
  if (!r) {
    return `
      <div class="diag-card is-skipped">
        <div class="diag-head"><strong>${escapeHtml(pass.name)}</strong></div>
        <p class="diag-note">No result was returned for this pass.</p>
      </div>
    `;
  }
  const fixed = Object.entries(pass.fixed)
    .filter(([key]) => key !== "Beta")
    .map(([key, value]) => `${formatParamName(key)} = ${formatNum(value, 4)}`)
    .join(" · ");
  const stdPresent = Array.isArray(r.std_errors) && r.std_errors.some((v) => v != null);
  const stdText = stdPresent
    ? pass.params.map((key, idx) => `${formatParamName(key)} = ${formatNum(r.std_errors?.[idx] ?? null, 4)}`).join(" · ")
    : "Standard errors unavailable";
  const hessian = r.hessian && r.hessian.length ? renderMatrix(r.hessian as Array<Array<number | null>>) : null;
  const covariance = r.covariance && r.covariance.length
    ? renderMatrix(r.covariance as Array<Array<number | null>>)
    : null;
  let hessianBody = "";
  if (hessian) {
    hessianBody = hessian;
  } else {
    hessianBody = `<div class="diag-note warning">Hessian unavailable (singular, indefinite, or non-finite); covariance and standard errors omitted.</div>`;
  }
  return `
    <div class="diag-card">
      <div class="diag-head">
        <strong>${escapeHtml(pass.name)}</strong>
        <span class="state-pill ${r.converged ? "pill-converged" : "pill-not-converged"}">
          ${r.converged ? "Converged" : "Not converged"}
        </span>
      </div>
      <div class="diag-meta">
        <span>${pass.params.map((k) => escapeHtml(formatParamName(k))).join(", ")}</span>
        <span>loss ${formatLoss(r.loss)}</span>
        <span>${r.n_iter} iters</span>
        <span>${r.nfev} evals</span>
        ${r.starts > 1 ? `<span>start ${r.best_start} / ${r.starts}</span>` : ""}
      </div>
      ${fixed ? `<div class="diag-fixed">Fixed: ${escapeHtml(fixed)}</div>` : ""}
      <div class="diag-grid">
        <div class="diag-stat">
          <div class="matrix-label">Standard errors</div>
          <div class="diag-value">${escapeHtml(stdText)}</div>
        </div>
        <div class="diag-stat">
          <div class="matrix-label">Hessian H</div>
          ${hessianBody}
        </div>
        ${covariance ? `<div class="diag-stat"><div class="matrix-label">Covariance Σ</div>${covariance}</div>` : ""}
      </div>
      ${hessian && !covariance ? `<p class="diag-note warning">Covariance unavailable (singular or indefinite Hessian); standard errors omitted.</p>` : ""}
      <p class="diag-message">${escapeHtml(r.message || "")}</p>
    </div>
  `;
}

export function renderResultsView(container: HTMLElement, result: InferenceResult): Cleanup {
  const activePasses = result.passes.filter((p) => !p.skipped).length;
  const recoveryCards = result.rows.map((row) => `
    <article class="recovery-card">
      <div class="recovery-head">
        <span class="param-chip">${escapeHtml(formatParamName(row.param))}</span>
        <span class="state-pill ${row.converged ? "pill-converged" : "pill-not-converged"}">
          ${row.converged ? "Converged" : "Not converged"}
        </span>
      </div>
      <div class="recovery-flow">
        <div class="recovery-value">
          <span class="recovery-label">Truth</span>
          <strong>${formatNum(row.true, 5)}</strong>
        </div>
        <span class="recovery-arrow" aria-hidden="true">→</span>
        <div class="recovery-value">
          <span class="recovery-label">Inferred</span>
          <strong class="recovery-inferred">${formatEstimate(row.inferred)}</strong>
        </div>
      </div>
      <div class="recovery-meta">
        <span class="recovery-meta-item"><span>Error</span><strong>${formatRelError(row.rel_error)}</strong></span>
        <span class="recovery-meta-item"><span>Uncertainty</span><strong>${row.std_error != null ? `± ${formatNum(row.std_error, 4)}` : "n/a"}</strong></span>
        <span class="recovery-meta-item"><span>Pass</span><strong>${escapeHtml(row.pass_name)}</strong></span>
      </div>
    </article>
  `).join("");

  const passPath = result.passes.map((pass, idx) => {
    if (pass.skipped) {
      return `
        <div class="pass-node is-skipped">
          <span class="pass-step">${idx + 1}</span>
          <span class="pass-info">
            <strong>${escapeHtml(pass.name)}</strong>
            <span>${escapeHtml(pass.skip_reason || "No matching observations.")}</span>
          </span>
          <span class="state-pill">Skipped</span>
        </div>
      `;
    }
    const r = pass.result;
    if (!r) {
      return `
        <div class="pass-node is-skipped">
          <span class="pass-step">${idx + 1}</span>
          <span class="pass-info">
            <strong>${escapeHtml(pass.name)}</strong>
            <span>No result was returned for this pass.</span>
          </span>
        </div>
      `;
    }
    const paramText = pass.params.map((key) => escapeHtml(formatParamName(key))).join(", ");
    return `
      <div class="pass-node ${r.converged ? "is-converged" : "is-not-converged"}">
        <span class="pass-step">${idx + 1}</span>
        <span class="pass-info">
          <strong>${escapeHtml(pass.name)}</strong>
          <span>${paramText || "—"} · loss ${formatLoss(r.loss)} · ${r.n_iter} iters</span>
        </span>
        <span class="state-pill ${r.converged ? "pill-converged" : "pill-not-converged"}">
          ${r.converged ? "Converged" : "Not converged"}
        </span>
      </div>
    `;
  }).join(`<span class="pass-arrow" aria-hidden="true">→</span>`);

  const rows = result.rows.map((row) => `
    <tr>
      <td><span class="param-chip">${escapeHtml(formatParamName(row.param))}</span></td>
      <td>${escapeHtml(row.pass_name)}</td>
      <td class="num">${formatNum(row.true, 5)}</td>
      <td class="num">${formatNum(row.initial, 5)}</td>
      <td class="num strong">${formatEstimate(row.inferred)}</td>
      <td class="num">${formatRelError(row.rel_error)}</td>
      <td class="num">${row.std_error != null ? formatNum(row.std_error, 4) : `<span class="muted-cell" title="Standard error unavailable">n/a</span>`}</td>
      <td class="num">${formatLoss(row.loss)}</td>
      <td>${row.converged
        ? `<span class="state-pill pill-converged">Converged</span>`
        : `<span class="state-pill pill-not-converged">Not converged</span>`}</td>
    </tr>
  `).join("");

  const messages = result.messages.length
    ? `
      <section class="diagnostics-block">
        <div class="card-title-row">
          <div class="card-title"><h3>Run notes</h3><span class="meta">solver &amp; Hessian diagnostics</span></div>
        </div>
        <ul class="note-list">
          ${result.messages.map((m) => `<li>${escapeHtml(m)}</li>`).join("")}
        </ul>
      </section>
    `
    : "";

  container.innerHTML = `
    <div class="results-view">
      <section class="view-section">
        <div class="card-title-row">
          <div class="card-title"><h3>Parameter recovery</h3><span class="meta">truth → inferred · uncertainty</span></div>
        </div>
        <div class="recovery-grid">
          ${recoveryCards || `<div class="empty-view">No parameter estimates.</div>`}
        </div>
      </section>
      <section class="view-section">
        <div class="card-title-row">
          <div class="card-title">
            <h3>Pass path</h3>
            <span class="meta">${activePasses} active pass${activePasses === 1 ? "" : "es"}</span>
          </div>
        </div>
        <div class="pass-path">
          ${passPath || `<p class="diag-note">No passes recorded.</p>`}
        </div>
      </section>
      <details class="technical-disclosure">
        <summary>
          Technical diagnostics
          <span class="meta">estimates table · Hessian · covariance${result.messages.length ? " · run notes" : ""}</span>
        </summary>
        <div class="technical-body">
          <section class="diagnostics-block">
            <div class="card-title-row">
              <div class="card-title"><h3>Parameter estimates</h3><span class="meta">truth · initial · inferred</span></div>
            </div>
            <div class="table-wrap">
              <table class="data-table">
                <thead>
                  <tr>
                    <th>Parameter</th>
                    <th>Pass</th>
                    <th class="num">Truth</th>
                    <th class="num">Initial</th>
                    <th class="num">Inferred</th>
                    <th class="num">Rel. error</th>
                    <th class="num">Std. error</th>
                    <th class="num">Loss</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>${rows || `<tr><td colspan="9">No parameter estimates.</td></tr>`}</tbody>
              </table>
            </div>
          </section>
          <section class="diagnostics-block">
            <div class="card-title-row">
              <div class="card-title"><h3>Pass diagnostics</h3><span class="meta">always-computed Hessian · uncertainty</span></div>
            </div>
            <div class="diag-stack">
              ${result.passes.map(renderPassDiag).join("") || `<p class="diag-note">No pass diagnostics.</p>`}
            </div>
          </section>
          ${messages}
        </div>
      </details>
    </div>
  `;
  return null;
}

export function renderStepsView(container: HTMLElement, result: InferenceResult): Cleanup {
  const steps: LossStep[] = result.loss_history || [];
  if (!steps.length) {
    container.innerHTML = `<div class="panel-card empty-view">No optimization steps were recorded for this result.</div>`;
    return null;
  }
  const paramKeys = Array.from(new Set(result.rows.map((row) => row.param)));
  const truthByParam = new Map(result.rows.map((row) => [row.param, row.true]));
  const x = steps.map((_, idx) => idx + 1);
  const lossValues = steps.map((step) =>
    step.loss != null && Number.isFinite(step.loss) ? step.loss : null,
  );
  const paramHosts = paramKeys.map((key, idx) => ({ key, id: `stepParamChart${idx}` }));
  const stepRows = steps.map((step, idx) => {
    const paramText = paramKeys
      .filter((key) => step.params && Object.prototype.hasOwnProperty.call(step.params, key))
      .map((key) => `${formatParamName(key)} = ${formatNum(step.params[key], 5)}`)
      .join(" · ") || "—";
    const errorText = paramKeys
      .filter((key) => step.params && Object.prototype.hasOwnProperty.call(step.params, key))
      .map((key) => `${formatParamName(key)} ${relativeErrorText(step.params[key], truthByParam.get(key))}`)
      .join(" · ") || "—";
    const passText = `${escapeHtml(step.pass_name)}${step.start != null ? ` · start ${step.start}` : ""}`;
    return `
      <tr>
        <td class="num">${idx + 1}</td>
        <td>${passText}</td>
        <td class="num">${formatLoss(step.loss)}</td>
        <td class="num">${escapeHtml(paramText)}</td>
        <td class="num">${escapeHtml(errorText)}</td>
        <td class="num">${step.nfev != null ? step.nfev : "—"}</td>
        <td class="num">${formatValue(step.elapsed_s)} s</td>
      </tr>
    `;
  }).join("");

  container.innerHTML = `
    <div class="steps-view">
      <div class="chart-grid">
        <section class="chart-card">
          <div class="card-title"><h3>Loss</h3><span class="meta">relative MSE vs optimizer step</span></div>
          <div class="inverse-chart-host" id="stepLossChart"></div>
        </section>
        ${paramHosts.map((host) => `
          <section class="chart-card">
            <div class="card-title"><h3>${escapeHtml(formatParamName(host.key))}</h3><span class="meta">value vs optimizer step</span></div>
            <div class="inverse-chart-host" id="${host.id}"></div>
          </section>
        `).join("")}
      </div>
      <details class="technical-disclosure">
        <summary>
          Step log
          <span class="meta">${steps.length} steps · loss, parameters &amp; relative error</span>
        </summary>
        <div class="table-wrap steps-table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th class="num">Step</th>
                <th>Pass</th>
                <th class="num">Loss</th>
                <th class="num">Parameters</th>
                <th class="num">Relative error</th>
                <th class="num">Evals</th>
                <th class="num">Elapsed</th>
              </tr>
            </thead>
            <tbody>${stepRows}</tbody>
          </table>
        </div>
      </details>
    </div>
  `;

  const charts: InverseLineChart[] = [];
  const lossHost = container.querySelector<HTMLElement>("#stepLossChart");
  if (lossHost) {
    const chart = new InverseLineChart(lossHost);
    chart.render({
      x,
      series: [{ label: "Loss", color: "#FF7A1A", values: lossValues }],
      xLabel: "Optimizer step",
      yLabel: "Relative MSE loss",
      logY: true,
    });
    charts.push(chart);
  }
  for (const host of paramHosts) {
    const el = container.querySelector<HTMLElement>(`#${host.id}`);
    if (!el) continue;
    const values = steps.map((step) =>
      step.params && Object.prototype.hasOwnProperty.call(step.params, host.key)
        ? step.params[host.key]
        : null,
    );
    const chart = new InverseLineChart(el);
    chart.render({
      x,
      series: [{ label: formatParamName(host.key), color: paramColor(host.key), values }],
      xLabel: "Optimizer step",
      yLabel: `${formatParamName(host.key)} value`,
      logY: true,
    });
    charts.push(chart);
  }
  return () => {
    for (const chart of charts) chart.destroy();
  };
}

export interface FilamentViewState {
  obsIndex: number;
  frame: number;
}

const TRUTH_COLOR = "#26B8FF";
const INITIAL_COLOR = "#7E8794";
const INFERRED_COLOR = "#FF7A1A";
const PLAY_DURATION_MS = 6500;

function nodesAtFrame(
  nodes: Float64Array,
  nT: number,
  nNodes: number,
  frame: number,
): Float64Array {
  const stride = nNodes * 2;
  const maxF = Math.max(0, nT - 1);
  const clamped = Math.max(0, Math.min(maxF, frame));
  const i0 = Math.floor(clamped);
  const i1 = Math.min(maxF, i0 + 1);
  const a = clamped - i0;
  const out = new Float64Array(stride);
  const base0 = i0 * stride;
  const base1 = i1 * stride;
  for (let i = 0; i < stride; i++) {
    const v0 = Number(nodes[base0 + i] ?? 0);
    if (a === 0) {
      out[i] = v0;
    } else {
      const v1 = Number(nodes[base1 + i] ?? v0);
      out[i] = v0 + (v1 - v0) * a;
    }
  }
  return out;
}

function timeAtFrame(time: ArrayLike<number>, frame: number): number {
  const nT = time.length;
  if (nT <= 0) return 0;
  const maxF = Math.max(0, nT - 1);
  const clamped = Math.max(0, Math.min(maxF, frame));
  const i0 = Math.floor(clamped);
  const i1 = Math.min(maxF, i0 + 1);
  const a = clamped - i0;
  const v0 = Number(time[i0] ?? 0);
  if (a === 0) return v0;
  const v1 = Number(time[i1] ?? v0);
  return v0 + (v1 - v0) * a;
}

export function mountFilamentsView(
  container: HTMLElement,
  result: InferenceResult,
  nSeg: number,
  state: FilamentViewState,
): Cleanup {
  const observations = result.observations;
  if (!observations.length) {
    container.innerHTML = `<div class="panel-card empty-view">No observations are available for this result.</div>`;
    return null;
  }
  if (state.obsIndex < 0 || state.obsIndex >= observations.length) state.obsIndex = 0;
  let activeCleanup: (() => void) | null = null;

  const mount = (): void => {
    if (activeCleanup) {
      activeCleanup();
      activeCleanup = null;
    }
    const obs = observations[state.obsIndex];
    const nNodes = nSeg + 1;
    const stride = nNodes * 2;
    const truthNodes = obs.nodes && obs.nodes.length ? obs.nodes : null;
    const initialNodes = packNodes(obs.initial);
    const inferredNodes = packNodes(obs.inferred);
    if (!truthNodes) {
      container.innerHTML = `<div class="panel-card empty-view">Observation data are unavailable.</div>`;
      return;
    }
    const nT = Math.max(1, Math.min(obs.time.length || 1, Math.floor(truthNodes.length / stride)));
    const packNT = (nodes: Float64Array | null): number => {
      if (!nodes) return 1;
      return Math.max(1, Math.floor(nodes.length / stride));
    };
    const truthNT = packNT(truthNodes);
    const initialNT = packNT(initialNodes);
    const inferredNT = packNT(inferredNodes);
    const frameCount = obs.dynamic ? Math.max(1, nT) : 1;
    if (state.frame < 0 || state.frame > frameCount - 1) state.frame = 0;
    const boundsInputs: ArrayLike<number>[] = [truthNodes];
    if (initialNodes) boundsInputs.push(initialNodes);
    if (inferredNodes) boundsInputs.push(inferredNodes);
    const bounds: WorldBounds = combinedNodeBounds(boundsInputs);

    const selectorButtons = observations.map((item, idx) => `
      <button type="button" class="obs-select-btn${idx === state.obsIndex ? " active" : ""}" data-obs-index="${idx}" aria-pressed="${idx === state.obsIndex}">
        <span>${escapeHtml(item.label)}</span>
        <small>${item.dynamic ? "dynamic" : "static"}</small>
      </button>
    `).join("");
    const gridMeta = obs.dynamic
      ? `T ∈ [${formatValue(obs.T_min)}, ${formatValue(obs.T_max)}] · N_T = ${obs.N_T}`
      : "Static equilibrium";
    const gridDetail = obs.dynamic
      ? `A = ${formatValue(obs.A)} · ω₀ = ${formatValue(obs.w0)} · ψ = π/2 · initial shape ${obs.initial_kind} · T ∈ [${formatValue(obs.T_min)}, ${formatValue(obs.T_max)}] · N_T = ${obs.N_T}`
      : `A = ${formatValue(obs.A)} · ω₀ = 0 · ψ = π/2 · initial shape ${obs.initial_kind} · static equilibrium`;
    const legendItem = (
      swatch: string,
      label: string,
      nodes: Float64Array | null,
    ): string => `
      <span class="legend-item${nodes ? "" : " is-unavailable"}">
        <span class="legend-swatch ${swatch}"></span>
        <span>${escapeHtml(label)}${nodes ? "" : " · unavailable"}</span>
      </span>
    `;
    container.innerHTML = `
      <section class="view-section filament-view">
        <div class="card-title-row">
          <div class="card-title">
            <h3>Filament comparison</h3>
            <span class="meta">${escapeHtml(obs.label)} · ${obs.dynamic ? "dynamic" : "static"}</span>
          </div>
          <span class="meta filament-grid-meta" title="${escapeHtml(gridDetail)}">${escapeHtml(gridMeta)}</span>
        </div>
        ${observations.length > 1 ? `<div class="obs-selector" role="group" aria-label="Observation">${selectorButtons}</div>` : ""}
        <div class="legend-row">
          ${legendItem("truth", "Ground truth", truthNodes)}
          ${legendItem("initial", "Initial guess", initialNodes)}
          ${legendItem("inferred", "Inferred", inferredNodes)}
        </div>
        <div class="inverse-filament-wrap">
          <canvas id="inverseFilamentCanvas" aria-label="Ground truth, initial, and inferred filament comparison"></canvas>
        </div>
        <div class="playback inverse-playback">
          <button type="button" class="btn small play-btn" id="inversePlayBtn">Play</button>
          <input type="range" id="inverseTimeSlider" class="time-slider" min="0" max="${Math.max(0, frameCount - 1)}" step="1" value="${Math.round(state.frame)}" aria-label="Playback frame" />
          <span class="playback-readout" id="inversePlaybackReadout"></span>
        </div>
      </section>
    `;

    const canvas = container.querySelector<HTMLCanvasElement>("#inverseFilamentCanvas");
    const wrap = container.querySelector<HTMLDivElement>(".inverse-filament-wrap");
    const playBtn = container.querySelector<HTMLButtonElement>("#inversePlayBtn");
    const slider = container.querySelector<HTMLInputElement>("#inverseTimeSlider");
    const readout = container.querySelector<HTMLSpanElement>("#inversePlaybackReadout");
    if (!canvas || !wrap || !playBtn || !slider || !readout) return;

    let playing = false;
    let raf = 0;
    let lastTs = 0;
    let observer: ResizeObserver | null = null;

    const draw = (): void => {
      const frames: ComparisonFrame[] = [];
      if (initialNodes) {
        frames.push({
          nodes: nodesAtFrame(initialNodes, initialNT, nNodes, state.frame),
          color: INITIAL_COLOR,
          width: 1.2,
          alpha: 0.5,
          dashed: true,
          nodeRadius: 0,
          name: "Initial guess",
        });
      }
      if (inferredNodes) {
        frames.push({
          nodes: nodesAtFrame(inferredNodes, inferredNT, nNodes, state.frame),
          color: INFERRED_COLOR,
          width: 2.2,
          alpha: 0.88,
          bandWidth: 6.5,
          bandAlpha: 0.4,
          nodeRadius: 1.2,
          name: "Inferred",
        });
      }
      // Truth is drawn last as a crisp centerline over the translucent inferred
      // band, so it stays visible when the recovery is nearly exact.
      frames.push({
        nodes: nodesAtFrame(truthNodes, truthNT, nNodes, state.frame),
        color: TRUTH_COLOR,
        width: 1.6,
        alpha: 1,
        nodeRadius: 1.4,
        name: "Ground truth",
      });
      drawComparisonFilaments(canvas, frames, nSeg, bounds);
    };

    const updatePlaybackUi = (): void => {
      const dynamicPlayback = obs.dynamic && frameCount > 1;
      playBtn.disabled = !dynamicPlayback;
      slider.disabled = !dynamicPlayback;
      playBtn.textContent = dynamicPlayback ? (playing ? "Pause" : "Play") : "Static";
      slider.value = String(Math.round(state.frame));
      if (dynamicPlayback) {
        const t = timeAtFrame(obs.time, state.frame);
        readout.textContent = `t = ${formatValue(t)} · frame ${Math.round(state.frame) + 1} / ${frameCount}`;
      } else {
        readout.textContent = "Static equilibrium";
      }
    };

    const stopPlayback = (): void => {
      playing = false;
      if (raf) {
        cancelAnimationFrame(raf);
        raf = 0;
      }
      lastTs = 0;
      updatePlaybackUi();
    };

    const tick = (ts: number): void => {
      if (!playing) return;
      if (!lastTs) lastTs = ts;
      const dt = Math.min(100, ts - lastTs);
      lastTs = ts;
      state.frame += (dt / PLAY_DURATION_MS) * (frameCount - 1);
      if (state.frame >= frameCount - 1) {
        state.frame = frameCount - 1;
        playing = false;
        lastTs = 0;
        raf = 0;
        draw();
        updatePlaybackUi();
        return;
      }
      draw();
      updatePlaybackUi();
      raf = requestAnimationFrame(tick);
    };

    const startPlayback = (): void => {
      if (!obs.dynamic || frameCount <= 1) return;
      if (state.frame >= frameCount - 1) state.frame = 0;
      playing = true;
      lastTs = 0;
      updatePlaybackUi();
      raf = requestAnimationFrame(tick);
    };

    playBtn.addEventListener("click", () => {
      if (playing) stopPlayback();
      else startPlayback();
    });
    slider.addEventListener("input", () => {
      if (!obs.dynamic || frameCount <= 1) return;
      // Capture the requested frame before stopPlayback() syncs the slider
      // back to the current state, which would otherwise discard this input.
      const nextFrame = Number(slider.value);
      stopPlayback();
      state.frame = nextFrame;
      draw();
      updatePlaybackUi();
    });
    container.querySelectorAll<HTMLButtonElement>(".obs-select-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.obsIndex);
        if (!Number.isInteger(idx) || idx === state.obsIndex) return;
        state.obsIndex = idx;
        state.frame = 0;
        mount();
      });
    });

    observer = new ResizeObserver(() => draw());
    observer.observe(wrap);
    activeCleanup = () => {
      playing = false;
      if (raf) cancelAnimationFrame(raf);
      raf = 0;
      observer?.disconnect();
      observer = null;
    };
    updatePlaybackUi();
    draw();
    requestAnimationFrame(() => {
      if (observer) draw();
    });
  };

  mount();
  return () => {
    if (activeCleanup) {
      activeCleanup();
      activeCleanup = null;
    }
    container.innerHTML = "";
  };
}
