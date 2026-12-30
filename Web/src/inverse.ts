import "./showcase/showcase.css";

function registerServiceWorker() {
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("../sw.js").catch(() => undefined);
  }
}

const app = document.getElementById("app");
if (!app) throw new Error("Missing #app");
document.title = "RheoFlag — Inverse showcase";
app.innerHTML = `
  <div class="showcase-app">
    <header class="showcase-header">
      <div class="brand-block">
        <div class="brand-mark" aria-hidden="true">∿</div>
        <div>
          <h1>RheoFlag <span class="brand-tag">inverse showcase</span></h1>
          <p class="tagline">Parameter inference for the viscoelastic filament model</p>
        </div>
      </div>
    </header>
    <main class="placeholder-shell">
      <section class="panel-card placeholder-card">
        <div class="eyebrow">Inverse showcase</div>
        <h1>Coming next</h1>
        <p>
          This dedicated page will host the inverse showcase GUI. The forward
          showcase is available at its own page; the inverse workflow will be
          added here in a later step.
        </p>
      </section>
    </main>
  </div>
`;
registerServiceWorker();
