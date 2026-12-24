import katex from "katex";
import "katex/dist/katex.min.css";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
import "./style.css";
import { EngineClient } from "./engineClient";
import { mountInfer, type InferHandle } from "./infer";
import { mountSimulate, type SimulateHandle } from "./simulate";
import { renderOverview } from "./overview";
import { SPECS } from "./schema";

void katex;
void uPlot;

const app = document.getElementById("app")!;
const query = new URLSearchParams(location.search);
const EMBED_MODE = query.get("embed") === "1";
if (EMBED_MODE) document.body.classList.add("embed-mode");

const hasLegacyForward = SPECS.some((s) => query.has(s.key)) || query.has("mode") || query.has("ic");
const requestedView = query.get("view");
const initialView: "overview" | "simulate" | "infer" = EMBED_MODE
  ? "simulate"
  : requestedView === "infer"
    ? "infer"
    : requestedView === "simulate"
      ? "simulate"
      : hasLegacyForward
        ? "simulate"
        : "overview";

function registerServiceWorker() {
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("./sw.js").catch(() => undefined);
  }
}

if (initialView === "overview") {
  document.title = "RheoFlag Lab — Viscoelastic filament walkthrough & browser lab";
  renderOverview(app);
  registerServiceWorker();
} else {
  mountLab(initialView);
}

function mountLab(view: "simulate" | "infer") {
  const MODE_SUBTITLE: Record<"simulate" | "infer", string> = {
    simulate: "Viscoelastic filament in imposed flow — computed entirely in your browser. No server simulation.",
    infer: "Viscoelastic filament parameter inference — shared Python inference core in a Pyodide Web Worker. No server compute.",
  };
  app.innerHTML = `
    <header class="topbar lab-topbar">
      <div class="brand-wrap">
        <h1><a class="brand-link" href="./" title="Project walkthrough">RheoFlag <span class="accent">Lab</span></a></h1>
        <p class="sub" id="labSub">${MODE_SUBTITLE[view]}</p>
      </div>
      <nav class="mode-tabs" aria-label="lab modes">
        <button class="mode-tab" data-mode="simulate" role="tab">Simulate</button>
        <button class="mode-tab" data-mode="infer" role="tab">Inference</button>
        <a class="mode-link" href="./">Walkthrough ↗</a>
      </nav>
      <div class="badges" aria-label="fixed parameters">
        <span class="badge">N = 10 segments</span><span class="badge">k₀ = 1e12</span>
        <span class="badge">γ = 2</span><span class="badge">T<sub>sim,max</sub> = 60</span>
      </div>
    </header>
    <div id="simulate-view" class="lab-view"></div>
    <div id="infer-view" class="lab-view view-hidden"></div>
    <footer class="lab-footer">RheoFlag Lab · client-side computation only · Pyodide + NumPy/SciPy in a Web Worker</footer>`;

  const simulateRoot = document.getElementById("simulate-view")!;
  const inferRoot = document.getElementById("infer-view")!;
  const engine = new EngineClient();
  let mode: "simulate" | "infer" = view;

  const simHandle: SimulateHandle = mountSimulate(simulateRoot, engine);
  const inferHandle: InferHandle = mountInfer(inferRoot, {
    engine,
    getSimSnapshot: () => simHandle.getSnapshot(),
    applyToSim: (patch, opts) => {
      simHandle.applyParams(patch);
      setMode("simulate");
      if (opts?.run) void simHandle.run();
    },
  });

  engine.onStage = (msg: string) => {
    if (mode === "simulate") simHandle.setStage(msg);
    else inferHandle.setStage(msg);
  };

  function setMode(next: "simulate" | "infer", writeUrl = true) {
    mode = next;
    simulateRoot.classList.toggle("view-hidden", mode !== "simulate");
    inferRoot.classList.toggle("view-hidden", mode !== "infer");
    document.querySelectorAll<HTMLButtonElement>(".mode-tab").forEach((b) => {
      const active = b.dataset.mode === mode;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });
    const sub = document.getElementById("labSub");
    if (sub) sub.textContent = MODE_SUBTITLE[mode];
    if (mode === "simulate") {
      simHandle.setVisible(true);
      if (writeUrl) simHandle.writeUrl();
    } else {
      inferHandle.setVisible(true);
      if (writeUrl) inferHandle.writeUrl();
    }
  }

  document.querySelectorAll<HTMLButtonElement>(".mode-tab").forEach((b) => {
    b.addEventListener("click", () => {
      const next = b.dataset.mode;
      if (next === "simulate" || next === "infer") setMode(next);
    });
  });
  window.addEventListener("rheoflag:navigate", (ev) => {
    const detail = (ev as CustomEvent).detail;
    if (detail === "infer") setMode("infer");
  });

  setMode(view, true);
  registerServiceWorker();
}
