import katex from "katex";
import uPlot from "uplot";
import { EngineClient } from "./engineClient";
import { computeBounds, drawFilament, frameAt, makeChart, setChartData } from "./plots";
import { defaults, FIXED, formatValue, sliderToValue, SPECS, valueToSlider } from "./schema";
import type { ParamSpec, Series, SimParams, SimResult } from "./types";

export interface SimSnapshot {
  params: SimParams;
  result: SimResult;
  label: string;
}

export interface SimulateHandle {
  applyParams(patch: Record<string, number | boolean | string>, opts?: { run?: boolean }): void;
  getSnapshot(): SimSnapshot | null;
  run(): Promise<void>;
  writeUrl(): void;
  setStage(msg: string): void;
  setVisible(visible: boolean): void;
}

function texify(text: string): string {
  return text.split("$").map((part, i) =>
    i % 2 === 1 ? katex.renderToString(part, { throwOnError: false }) : part).join("");
}

interface Preset { name: string; note: string; patch: Record<string, number | boolean | string> }
const PRESETS: Preset[] = [
  { name: "Relaxation", note: "Proximal bend relaxes with no imposed flow.", patch: { dynamic: true, initial_kind: "Proximal bend", A: 0, w0: 0, Sp4: 1, Beta: 0, tau_b: 0, tau_s: 0, T_max: 10, N_T: 200 } },
  { name: "Steady bend", note: "Straight filament reaches a steady bent equilibrium in steady flow.", patch: { dynamic: false, initial_kind: "Straight", A: 0.1, w0: 0, psi: Math.PI / 2, Sp4: 1, Beta: 0, tau_b: 0, tau_s: 0, T_max: 10 } },
  { name: "Oscillatory flow", note: "Time-periodic transverse flow acted on a proximal bend.", patch: { dynamic: true, initial_kind: "Proximal bend", A: 0.1, w0: 1, psi: Math.PI / 2, Sp4: 1, Beta: 0, tau_b: 0, tau_s: 0, T_max: 10, N_T: 200 } },
  { name: "Viscous filament", note: "Same forcing, but bending/shear viscosity resist rapid motion.", patch: { dynamic: true, initial_kind: "Proximal bend", A: 0.1, w0: 1, psi: Math.PI / 2, Sp4: 1, Beta: 0, tau_b: 1, tau_s: 1, T_max: 10, N_T: 200 } },
];

const DEFAULT_TRANSFORM = `// transform(trace) receives { time, nodes, theta, tip, tipAngle, endToEnd }
// nodes[t] is an array of [x, y] node positions. Return { series: [{label, x, y}] }.
function transform(trace) {
  return {
    series: [
      { label: "tip x", x: trace.time, y: trace.tip.map(p => p[0]) },
      { label: "tip y", x: trace.time, y: trace.tip.map(p => p[1]) },
      { label: "end-to-end", x: trace.time, y: trace.endToEnd },
    ],
  };
}`;

export function mountSimulate(root: HTMLElement, engine: EngineClient): SimulateHandle {
  const q = <T extends HTMLElement = HTMLElement>(sel: string) => root.querySelector<T>(sel)!;
  const EMBED_MODE = new URLSearchParams(location.search).get("embed") === "1";

  root.innerHTML = `
  <div class="simulate-shell">
    <aside class="panel controls" aria-label="parameters">
      <div class="presets"><h2>Presets</h2><div id="presetRow" class="preset-row"></div><p id="presetNote" class="note"></p></div>
      <div class="row2">
        <label>Mode
          <select id="modeSel"><option value="dynamic">Dynamic</option><option value="static">Static</option></select>
        </label>
        <label>Initial shape
          <select id="icSel"><option>Proximal bend</option><option>Straight</option><option>Second bend</option></select>
        </label>
      </div>
      <div id="specGroups"></div>
      <div class="actions">
        <button id="runBtn" class="primary">▶ Run simulation</button>
        <button id="cancelBtn" disabled>Cancel</button>
      </div>
      <p id="status" class="status" role="status">Runtime loads on first run (one-time, then cached).</p>
      <p class="note">Static mode ignores ω₀ and samples a single equilibrium; with the Proximal-bend guess the root often lands on an unstable equilibrium and is rejected — try “Straight”.</p>
      <p class="note">Run a case here, then use <a href="#" id="toInferLink">Inference lab →</a> to capture this run as observed data.</p>
    </aside>

    <section class="stage">
      <div class="card filament-card">
        <div class="card-head">
          <h2 id="shapeTitle">Filament shape</h2>
          <div class="mini-actions"><button id="csvBtn" disabled>Export CSV</button><button id="pngBtn">Export PNG</button></div>
        </div>
        <canvas id="filamentCanvas" height="360" aria-label="filament centerline animation"></canvas>
        <div class="playback">
          <button id="playBtn" disabled>▶</button>
          <input id="scrub" type="range" min="0" max="1" step="0.01" value="0" disabled aria-label="frame scrubber" />
          <span id="timeLabel" class="mono">no result</span>
        </div>
      </div>

      <div class="card"><h2>Tip &amp; end-to-end distance</h2><div id="tipChart"></div></div>

      <div class="card" id="transformCard">
        <h2>Custom transform (JavaScript, runs locally)</h2>
        <p class="note">Receives the trace in a disposable worker. Define <code>transform(trace)</code> returning <code>{series:[{label,x,y}]}</code>.</p>
        <textarea id="transformCode" rows="9" spellcheck="false"></textarea>
        <div class="actions"><button id="transformBtn" disabled>Apply transform</button><span id="transformStatus" class="note"></span></div>
        <div id="transformChart"></div>
      </div>

      <div class="card about" id="aboutCard">
        <h2>About &amp; validation</h2>
        <p>Same physics core and solver settings as the desktop application
        (<code>ViscoElasticFilament_Models</code>, BDF time integration / hybr equilibrium root with a
        stability check), executed with Pyodide (CPython + NumPy/SciPy in WebAssembly) inside a Web Worker.
        The static host only serves files; every run happens on your machine, results never leave the tab,
        and shareable links encode the parameters in the URL. Parameters are intentionally reduced for the web:
        fixed N=10, k₀=10¹², γ=2, T<sub>sim,max</sub>=60, at most 500 time samples.</p>
        <p class="note">First run downloads the Python/NumPy/SciPy runtime (~tens of MB) once; the browser caches it and the page then works offline.</p>
      </div>
    </section>
  </div>`;

  const state = {
    values: defaults() as Record<string, number>,
    dynamic: true,
    ic: "Proximal bend",
    result: null as SimResult | null,
    bounds: null as ReturnType<typeof computeBounds> | null,
    frame: 0,
    playing: false,
    raf: 0,
    lastTs: 0,
    tipChart: null as uPlot | null,
    transformChart: null as uPlot | null,
    transformWorker: null as Worker | null,
    presetLabel: "Custom run",
    lastSnapshot: null as SimSnapshot | null,
  };

  // ---- URL state ----
  function readUrl() {
    const params = new URLSearchParams(location.search);
    for (const s of SPECS) {
      const v = params.get(s.key);
      if (v != null && Number.isFinite(Number(v))) state.values[s.key] = Number(v);
    }
    state.dynamic = params.get("mode") !== "static";
    const ic = params.get("ic");
    if (ic && ["Straight", "Proximal bend", "Second bend"].includes(ic)) state.ic = ic;
  }
  function writeUrl() {
    const params = new URLSearchParams();
    params.set("view", "simulate");
    for (const s of SPECS) params.set(s.key, String(state.values[s.key]));
    params.set("mode", state.dynamic ? "dynamic" : "static");
    params.set("ic", state.ic);
    if (EMBED_MODE) params.set("embed", "1");
    history.replaceState(null, "", `?${params}`);
  }

  function clearPresetSelection() {
    root.querySelectorAll("#presetRow .chip.active").forEach((el) => el.classList.remove("active"));
    state.presetLabel = "Custom run";
  }

  // ---- controls ----
  const specInputs = new Map<string, { slider: HTMLInputElement; number: HTMLInputElement; spec: ParamSpec }>();

  function buildControls() {
    const host = q("#specGroups");
    const groups = ["Internal", "External", "Simulation"] as const;
    for (const g of groups) {
      const sec = document.createElement("section");
      sec.innerHTML = `<h3>${g}</h3>`;
      for (const s of SPECS.filter((x) => x.group === g)) {
        const row = document.createElement("div");
        row.className = "spec-row"; row.dataset.key = s.key;
        row.innerHTML = `
          <label class="spec-label" for="num-${s.key}"></label>
          <div class="spec-ctl">
            <input type="range" id="sl-${s.key}" min="0" max="1000" step="1" aria-label="${s.key} slider" />
            <input type="number" id="num-${s.key}" step="any" aria-label="${s.key} value" />
          </div>`;
        sec.appendChild(row);
        const slider = row.querySelector<HTMLInputElement>("input[type=range]")!;
        const number = row.querySelector<HTMLInputElement>("input[type=number]")!;
        row.querySelector<HTMLElement>(".spec-label")!.innerHTML = texify(s.label) + (s.log ? ' <span class="hint">(log)</span>' : "");
        specInputs.set(s.key, { slider, number, spec: s });
        slider.addEventListener("input", () => {
          state.values[s.key] = sliderToValue(s, Number(slider.value));
          number.value = formatValue(s, state.values[s.key]);
          clearPresetSelection(); writeUrl();
        });
        number.addEventListener("change", () => {
          const disp = Number(number.value);
          if (!Number.isFinite(disp)) { syncSpec(s.key); return; }
          let v = disp * s.display_scale;
          if (s.log && !s.allow_zero) v = Math.max(s.lo * s.display_scale, v);
          if (s.integer) v = Math.round(v);
          state.values[s.key] = v;
          clearPresetSelection(); syncSpec(s.key); writeUrl();
        });
      }
      host.appendChild(sec);
    }
  }

  function syncSpec(key: string) {
    const it = specInputs.get(key); if (!it) return;
    it.slider.value = String(valueToSlider(it.spec, state.values[key]));
    it.number.value = formatValue(it.spec, state.values[key]);
  }
  function syncAllSpecs() { for (const s of SPECS) syncSpec(s.key); applyModeVisibility(); }

  function applyModeVisibility() {
    for (const key of ["w0", "N_T"]) {
      const row = root.querySelector<HTMLElement>(`.spec-row[data-key="${key}"]`);
      if (row) row.style.display = state.dynamic ? "" : "none";
    }
  }

  // ---- presets ----
  function applyPatch(patch: Record<string, number | boolean | string>) {
    for (const [k, v] of Object.entries(patch)) {
      if (k === "dynamic") state.dynamic = Boolean(v);
      else if (k === "initial_kind") state.ic = String(v);
      else if (typeof v === "number" && k in state.values) state.values[k] = v;
    }
    (q("#modeSel") as HTMLSelectElement).value = state.dynamic ? "dynamic" : "static";
    (q("#icSel") as HTMLSelectElement).value = state.ic;
  }

  function buildPresets() {
    const row = q("#presetRow");
    for (const p of PRESETS) {
      const b = document.createElement("button");
      b.textContent = p.name; b.className = "chip";
      b.addEventListener("click", () => {
        applyPatch(p.patch);
        q("#presetNote").textContent = p.note;
        clearPresetSelection();
        state.presetLabel = p.name;
        b.classList.add("active");
        syncAllSpecs(); writeUrl();
        if (EMBED_MODE) void run();
      });
      row.appendChild(b);
    }
  }

  // ---- rendering ----
  const canvas = q<HTMLCanvasElement>("#filamentCanvas");
  function flowVector(r: SimResult, frameF: number): { angle: number; strength: number } | null {
    const A = Number(r.params.A), w0 = Number(r.params.w0), psi = Number(r.params.psi);
    if (!A) return null;
    const t = r.time[Math.min(r.nT - 1, Math.round(frameF))] ?? 0;
    return { angle: psi, strength: Math.abs(w0 > 0 ? Math.cos(w0 * t) : 1) };
  }
  function draw() {
    const r = state.result;
    if (!r || !state.bounds) return;
    drawFilament(canvas, frameAt(r, state.frame), state.bounds, flowVector(r, state.frame), r.nSeg);
    const idx = Math.min(r.nT - 1, Math.round(state.frame));
    q("#timeLabel").textContent = r.static ? `equilibrium · t = ${r.time[0]}` : `t = ${r.time[idx]?.toFixed(3)} / ${r.time[r.nT - 1]?.toFixed(3)} · frame ${idx + 1}/${r.nT}`;
    const scrub = q<HTMLInputElement>("#scrub");
    if (document.activeElement !== scrub) scrub.value = String(state.frame);
  }
  function tick(ts: number) {
    if (!state.playing || !state.result) return;
    const r = state.result;
    const dt = state.lastTs ? (ts - state.lastTs) / 1000 : 0;
    state.lastTs = ts;
    const fps = Math.max(12, r.nT / 8);
    state.frame += dt * fps;
    if (state.frame >= r.nT - 1) { state.frame = r.nT - 1; setPlaying(false); }
    draw();
    if (state.playing) state.raf = requestAnimationFrame(tick);
  }
  function setPlaying(p: boolean) {
    state.playing = p;
    q("#playBtn").textContent = p ? "❚❚" : "▶";
    if (p && state.result && state.frame >= state.result.nT - 1) state.frame = 0;
    state.lastTs = 0;
    cancelAnimationFrame(state.raf);
    if (p) state.raf = requestAnimationFrame(tick);
  }

  let busy = false;
  function setBusy(next: boolean) {
    busy = next;
    q("#runBtn").toggleAttribute("disabled", busy);
    q("#cancelBtn").toggleAttribute("disabled", !busy);
  }
  function setStatus(msg: string, isError = false) {
    const el = q("#status");
    el.textContent = msg;
    el.classList.toggle("error", isError);
  }

  function collectParams(): SimParams {
    return {
      ...state.values, N_T: Math.round(state.values.N_T),
      dynamic: state.dynamic, initial_kind: state.ic,
    } as unknown as SimParams;
  }

  async function run() {
    const params = collectParams();
    if (Number(params.T_max) <= 0) { setStatus("T_max must be > 0.", true); return; }
    setBusy(true); setPlaying(false);
    setStatus("Starting solver…");
    try {
      const result = await engine.run(params);
      state.result = result;
      state.bounds = computeBounds(result);
      state.frame = 0;
      const scrub = q<HTMLInputElement>("#scrub");
      scrub.max = String(Math.max(0, result.nT - 1)); scrub.disabled = result.nT < 2;
      q("#playBtn").toggleAttribute("disabled", result.nT < 2);
      q("#csvBtn").toggleAttribute("disabled", false);
      q("#transformBtn").toggleAttribute("disabled", false);
      q("#shapeTitle").textContent = result.static ? "Filament shape (equilibrium)" : "Filament shape";
      draw(); renderTipChart(result);
      state.lastSnapshot = { params, result, label: state.presetLabel };
      setStatus(`Done in ${result.elapsed_s.toFixed(2)} s (in-browser) · ${result.nT} frame(s)${result.static ? " · static equilibrium" : ""}.`);
      if (EMBED_MODE && result.nT > 1) setPlaying(true);
    } catch (e) {
      setStatus(e instanceof Error ? e.message : String(e), true);
    } finally { setBusy(false); }
  }

  function renderTipChart(r: SimResult) {
    const host = q("#tipChart"); host.innerHTML = "";
    const stride = Math.max(1, Math.floor(r.nT / 1000));
    const pick = (arr: Float64Array, off = 0, step = 2) => {
      const out: number[] = [];
      for (let t = 0; t < r.nT; t += stride) out.push(arr[t * step + off]);
      return out;
    };
    const x: number[] = [];
    for (let t = 0; t < r.nT; t += stride) x.push(r.time[t]);
    state.tipChart = makeChart(host, [
      { label: "tip x", color: "#2563eb" }, { label: "tip y", color: "#dc2626" }, { label: "end-to-end", color: "#059669" },
    ]);
    setChartData(state.tipChart, x, [pick(r.tip, 0), pick(r.tip, 1), pick(r.end_to_end, 0, 1)]);
  }

  function runTransform() {
    const r = state.result; if (!r) return;
    state.transformWorker?.terminate();
    const w = new Worker(new URL("./transform.worker.ts", import.meta.url), { type: "module" });
    state.transformWorker = w;
    const statusEl = q("#transformStatus");
    const timer = window.setTimeout(() => {
      w.terminate();
      statusEl.textContent = "Transform timed out (5 s) and was terminated.";
    }, 5000);
    w.onmessage = (ev) => {
      window.clearTimeout(timer);
      const d = ev.data as { ok: boolean; series?: Series[]; error?: string };
      if (!d.ok || !d.series) { statusEl.textContent = d.error ?? "Transform failed."; statusEl.classList.add("error"); return; }
      statusEl.classList.remove("error");
      statusEl.textContent = `Applied · ${d.series.length} series`;
      const host = q("#transformChart"); host.innerHTML = "";
      state.transformChart = makeChart(host, d.series.map((s) => ({ label: s.label, color: s.color })));
      setChartData(state.transformChart, d.series[0].x, d.series.map((s) => s.y));
    };
    const trace = {
      time: r.time.slice(), nodes: r.nodes.slice(), theta: r.theta.slice(),
      tip: r.tip.slice(), endToEnd: r.end_to_end.slice(),
      nT: r.nT, nNodes: r.nNodes, nSeg: r.nSeg,
    };
    w.postMessage(
      { code: q<HTMLTextAreaElement>("#transformCode").value, trace },
      [trace.time.buffer, trace.nodes.buffer, trace.theta.buffer, trace.tip.buffer, trace.endToEnd.buffer] as ArrayBuffer[],
    );
  }

  // ---- exports ----
  function download(name: string, blob: Blob) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = name; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  }
  function exportCsv() {
    const r = state.result; if (!r) return;
    const head = ["t", "tip_x", "tip_y", "tip_angle", "end_to_end",
      ...Array.from({ length: r.nNodes }, (_, j) => [`x${j}`, `y${j}`]).flat()];
    const lines = [head.join(",")];
    for (let t = 0; t < r.nT; t++) {
      const row = [r.time[t], r.tip[t * 2], r.tip[t * 2 + 1], r.tip_angle[t], r.end_to_end[t]];
      for (let j = 0; j < r.nNodes; j++) row.push(r.nodes[(t * r.nNodes + j) * 2], r.nodes[(t * r.nNodes + j) * 2 + 1]);
      lines.push(row.map((v) => Number(v).toPrecision(8)).join(","));
    }
    download("rheoflag-trace.csv", new Blob([lines.join("\n")], { type: "text/csv" }));
  }

  // ---- handle API ----
  function applyParams(patch: Record<string, number | boolean | string>) {
    applyPatch(patch);
    clearPresetSelection();
    syncAllSpecs(); writeUrl();
  }

  function wire() {
    buildControls(); buildPresets();
    q("#modeSel").addEventListener("change", (e) => {
      state.dynamic = (e.target as HTMLSelectElement).value === "dynamic";
      clearPresetSelection(); applyModeVisibility(); writeUrl();
    });
    q("#icSel").addEventListener("change", (e) => { state.ic = (e.target as HTMLSelectElement).value; clearPresetSelection(); writeUrl(); });
    q("#runBtn").addEventListener("click", () => { void run(); });
    q("#cancelBtn").addEventListener("click", () => { engine.kill("Simulation cancelled."); setBusy(false); setStatus("Cancelled. Solver worker restarted."); });
    q("#playBtn").addEventListener("click", () => setPlaying(!state.playing));
    q<HTMLInputElement>("#scrub").addEventListener("input", (e) => {
      setPlaying(false); state.frame = Number((e.target as HTMLInputElement).value); draw();
    });
    q("#csvBtn").addEventListener("click", exportCsv);
    q("#pngBtn").addEventListener("click", () => canvas.toBlob((b) => b && download("rheoflag-filament.png", b), "image/png"));
    q("#transformBtn").addEventListener("click", runTransform);
    q("#toInferLink").addEventListener("click", (e) => {
      e.preventDefault();
      window.dispatchEvent(new CustomEvent("rheoflag:navigate", { detail: "infer" }));
    });
    const ro = new ResizeObserver(() => { draw(); });
    ro.observe(canvas);
    window.addEventListener("resize", () => {
      if (state.tipChart && state.result) renderTipChart(state.result);
    });
  }

  readUrl();
  wire();
  (q("#modeSel") as HTMLSelectElement).value = state.dynamic ? "dynamic" : "static";
  (q("#icSel") as HTMLSelectElement).value = state.ic;
  syncAllSpecs();
  (q("#transformCode") as HTMLTextAreaElement).value = DEFAULT_TRANSFORM;
  if (EMBED_MODE) setStatus("Pick a preset to run the simulation.");

  return {
    applyParams,
    getSnapshot: () => state.lastSnapshot,
    run,
    writeUrl,
    setStage: (m: string) => { if (busy) setStatus(m); },
    setVisible: (visible: boolean) => {
      if (visible) {
        if (state.result) { draw(); if (state.tipChart) renderTipChart(state.result); }
      }
    },
  };
}
