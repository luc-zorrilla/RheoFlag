import katex from "katex";
import "./overview.css";

const tex = (expr: string, display = false) => katex.renderToString(expr, { displayMode: display, throwOnError: false });

export function renderOverview(root: HTMLElement) {
  root.innerHTML = `
  <div class="ov-page">
    <header class="ov-hero">
      <div class="ov-shell">
        <nav class="ov-topnav" aria-label="site links">
          <a href="https://luc-zorrilla.github.io/" class="ov-brand">← Portfolio</a>
          <a href="https://github.com/luc-zorrilla/RheoFlag" target="_blank" rel="noopener">Source code ↗</a>
        </nav>
        <p class="ov-eyebrow">FLAGSHIP · SIMULATION &amp; INFERENCE</p>
        <h1>RheoFlag Lab</h1>
        <p class="ov-lede">A guided tour of the viscoelastic filament model — from four forward presets to reduced parameter inference — with every computation running client-side in your browser.</p>
        <div class="ov-tags" aria-label="technologies">
          <span>Python / NumPy / SciPy</span>
          <span>Pyodide · WebAssembly</span>
          <span>TypeScript · Vite</span>
        </div>
        <div class="ov-actions">
          <a class="ov-btn ov-btn-primary" href="?view=simulate">Launch simulation lab →</a>
          <a class="ov-btn" href="?view=infer">Launch inference lab →</a>
          <a class="ov-btn" href="https://github.com/luc-zorrilla/RheoFlag" target="_blank" rel="noopener">Source code ↗</a>
        </div>
        <div class="ov-stats">
          <div><strong>4</strong><span>forward presets</span></div>
          <div><strong>3</strong><span>simulation clips</span></div>
          <div><strong>1</strong><span>inverse recovery</span></div>
          <div><strong>0</strong><span>server compute</span></div>
        </div>
      </div>
    </header>

    <main class="ov-shell ov-body">
      <section class="ov-section" id="system">
        <h2>The physical system</h2>
        <p>A slender viscoelastic filament is clamped at one end and placed in an imposed flow. The flow bends it,
        while elastic and viscous bending and shear stresses resist the motion. The balance between forcing and internal
        relaxation produces steady bent shapes, relaxation transients, and oscillatory flag-like motion.</p>
      </section>

      <section class="ov-section" id="forward">
        <h2>Forward model</h2>
        <p>The filament is discretised into ${tex("N")} segments. Its state is fixed by internal material parameters</p>
        <div class="ov-equation">${tex(String.raw`\mathbf{P}_{\text{int}} = \left(S_p^4,\ k_0,\ \beta,\ \tau_b,\ \tau_s,\ \gamma,\ N\right)`, true)}</div>
        <p>and external flow conditions</p>
        <div class="ov-equation">${tex(String.raw`\mathbf{P}_{\text{ext}} = \left(A,\ \omega_0,\ \psi\right).`, true)}</div>
        <p>The forward problem maps these parameters to an observable filament trajectory:</p>
        <div class="ov-equation">${tex(String.raw`\mathbf{O} = \mathcal{F}\!\left(\mathbf{P}_{\text{int}}, \mathbf{P}_{\text{ext}}\right).`, true)}</div>
        <p>Static equilibria are found from the equilibrium equations together with a stability check. Dynamic trajectories
        are obtained by integrating the equations of motion with a BDF solver; all media below are generated directly from
        the Python solver used by the browser lab.</p>

        <div class="ov-media-grid">
          <figure class="ov-media-card">
            <video controls loop muted playsinline preload="metadata" poster="./walkthrough/relaxation.webp">
              <source src="./walkthrough/relaxation.mp4" type="video/mp4" />
            </video>
            <figcaption><strong>Relaxation.</strong> No imposed flow. Shared parameters:
            Sp<sup>4</sup> = 1, τ<sub>b</sub> = τ<sub>s</sub> = 0, N = 10.</figcaption>
          </figure>
          <figure class="ov-media-card">
            <img src="./walkthrough/steady-bend.webp" alt="Steady bent equilibrium shape under transverse flow." loading="lazy" />
            <figcaption><strong>Steady bend.</strong> Static equilibrium under steady transverse flow
            (A = 0.1, ω<sub>0</sub> = 0, ψ = π/2), found by root solve with a stability check; tip at (1.97, 8.79).</figcaption>
          </figure>
          <figure class="ov-media-card">
            <video controls loop muted playsinline preload="metadata" poster="./walkthrough/oscillatory-flow.webp">
              <source src="./walkthrough/oscillatory-flow.mp4" type="video/mp4" />
            </video>
            <figcaption><strong>Oscillatory flow.</strong> Time-periodic transverse flow
            (A = 0.1, ω<sub>0</sub> = 1, ψ = π/2). Arrows show the instantaneous flow; tip coordinates oscillate in response.</figcaption>
          </figure>
          <figure class="ov-media-card">
            <video controls loop muted playsinline preload="metadata" poster="./walkthrough/viscous-filament.webp">
              <source src="./walkthrough/viscous-filament.mp4" type="video/mp4" />
            </video>
            <figcaption><strong>Viscous filament.</strong> Same forcing as oscillatory flow, with bending and shear viscosity
            τ<sub>b</sub> = τ<sub>s</sub> = 1; the viscous terms shift the tip phase and slightly reshape the oscillation.</figcaption>
          </figure>
        </div>
        <p class="ov-note">Tip x is green and tip y is orange in the right-hand chart of each clip.
        <a href="?view=simulate">Open the interactive simulation lab →</a> to change all parameters in your browser.</p>
        <div class="ov-cta">
          <div>
            <strong>Try the forward model</strong>
            <span>Pick a preset, adjust parameters and initial shape, scrub the animation, and export CSV/PNG traces.</span>
          </div>
          <a class="ov-btn ov-btn-primary" href="?view=simulate">Launch simulation lab →</a>
        </div>
      </section>

      <section class="ov-section" id="inverse">
        <h2>Inverse problem</h2>
        <p>Given an observed trajectory ${tex(String.raw`\mathbf{O}_{\text{obs}}`)}, inference looks for the unknown parameters that best reproduce the observation:</p>
        <div class="ov-equation">${tex(String.raw`\mathbf{P}^{*} = \arg\min_{\mathbf{P}} C(\mathbf{P}), \qquad C(\mathbf{P}) = \left\| \mathcal{F}(\mathbf{P}) - \mathbf{O}_{\text{obs}} \right\|^{2}.`, true)}</div>
        <figure class="ov-media-card ov-figure-wide">
          <img src="./walkthrough/inverse-recovery.webp" alt="Two-panel figure showing equilibrium shapes and a cost landscape for observed, initial and inferred Sp4 values." loading="lazy" />
          <figcaption><strong>Reduced inference on the steady-bend equilibrium.</strong> Observed data at Sp<sup>4</sup> = 1
          (white/dark) versus the initial guess Sp<sup>4</sup> = 0.25 (amber) and the inferred fit Sp<sup>4</sup> = 0.99985
          (green), with the cost landscape over a log-spaced grid. L-BFGS-B recovers the true value in 8 iterations and 26
          model evaluations (relative error 0.015%).</figcaption>
        </figure>
        <p>The workflow pre-computes model libraries across parameter grids, then runs multi-pass optimisation with checkpointing
        and parallel execution for the desktop application. A reduced tip model is used to test focused hypotheses before
        full-system inference. The figure above is a fresh one-parameter reduced run; the desktop PySide6 application remains
        available for large grid workloads.</p>
        <p>The <strong>browser inference lab</strong> now runs the same shared Python inference core in a Pyodide Web Worker.
        Configure synthetic ground truth or capture/import observed data, select parameters with guesses and bounds, define
        multiple passes with data filters, choose an optimizer and time budget, optionally compute the Hessian and standard
        errors, watch live loss iterations, and inspect fits, trajectories, and a 1D cost landscape. Applied parameters can be
        sent directly back to the simulation lab.</p>
        <div class="ov-cta">
          <div>
            <strong>Run inference in your browser</strong>
            <span>Static equilibrium recovery is fast; dynamic trajectory inference is budgeted and cancellable. Nothing leaves your tab.</span>
          </div>
          <a class="ov-btn ov-btn-primary" href="?view=infer">Launch inference lab →</a>
        </div>
      </section>

      <section class="ov-section" id="under-the-hood">
        <h2>Under the hood</h2>
        <p>The web version runs the Python physics core with NumPy/SciPy inside a Pyodide Web Worker. All computation and
        plotting happen client-side — no server simulation — and the URL encodes the parameters so runs can be shared.
        The forward and inference labs share one model assembly (<code>model.py</code>), and the browser inference runner
        imports the desktop <code>InferenceEngine</code>, pass specifications, and transforms (synced from
        <code>Python/inference</code> with a staleness check in CI).</p>
        <ul class="ov-list">
          <li><strong>Forward lab:</strong> fixed browser parameters N = 10, k₀ = 1e12, γ = 2, T<sub>sim,max</sub> = 60;
          static root solve with stability check or BDF dynamics; custom JavaScript transform worker; CSV/PNG export.</li>
          <li><strong>Inference lab:</strong> synthetic, captured, or imported (JSON/CSV) observations; multi-pass filters and
          fixed overrides; L-BFGS-B, multistart, Nelder-Mead, and Powell; cooperative time budget limits; worker-termination cancel;
          optional finite-difference Hessian; export results/config/observations and share synthetic links.</li>
          <li><strong>Offline-ready:</strong> the first visit downloads the Pyodide/NumPy/SciPy runtime once; the service worker
          caches the app and pinned runtime for repeat visits.</li>
        </ul>
        <p class="ov-note">Walkthrough media are regenerated from the solver by <code>Web/Walkthrough/generate_media.py</code>.
        Source and issues: <a href="https://github.com/luc-zorrilla/RheoFlag" target="_blank" rel="noopener">luc-zorrilla/RheoFlag ↗</a>.</p>
      </section>
    </main>
    <footer class="ov-footer"><div class="ov-shell">RheoFlag Lab · client-side computation only · Pyodide + NumPy/SciPy in a Web Worker</div></footer>
  </div>`;
}
