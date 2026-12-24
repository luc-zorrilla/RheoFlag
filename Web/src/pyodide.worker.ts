/// <reference lib="webworker" />
import physicsSrc from "../python/rheoflag_web/physics.py?raw";
import modelsSrc from "../python/rheoflag_web/models.py?raw";
import modelSrc from "../python/rheoflag_web/model.py?raw";
import engineSrc from "../python/rheoflag_web/engine.py?raw";
import inferenceRunnerSrc from "../python/rheoflag_web/inference_runner.py?raw";
import initSrc from "../python/rheoflag_web/__init__.py?raw";
import infInitSrc from "../python/rheoflag_web/desktop_inference/inference/__init__.py?raw";
import infEngineSrc from "../python/rheoflag_web/desktop_inference/inference/engine.py?raw";
import infPassesSrc from "../python/rheoflag_web/desktop_inference/inference/passes.py?raw";
import infTransformsSrc from "../python/rheoflag_web/desktop_inference/inference/transforms.py?raw";

// Pinned Pyodide runtime (CPython 3.12 + NumPy/SciPy wheels), loaded from CDN.
// GitHub Pages cannot set COOP/COEP headers, so this is single-threaded
// Pyodide (no SharedArrayBuffer) — cancellation = terminate + respawn.
const PYODIDE_VERSION = "0.27.7";
const INDEX_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

const ctx = self as unknown as Worker & {
  loadPyodide: (opts: { indexURL: string }) => Promise<PyodideLike>;
};

interface PyProxyLike {
  toJs: (opts?: { dict_converter?: unknown }) => unknown;
  destroy: () => void;
}
interface PyProxyFunction extends PyProxyLike {
  (...args: unknown[]): PyProxyLike;
}
interface PyodideLike {
  loadPackage: (names: string[]) => Promise<void>;
  runPythonAsync: (code: string) => Promise<unknown>;
  toPy: (obj: unknown) => PyProxyLike;
  globals: {
    get: (name: string) => PyProxyFunction & { destroy?: () => void };
    set?: (name: string, value: unknown) => void;
  };
  FS: { mkdirTree: (p: string) => void; writeFile: (p: string, data: string) => void };
}

let runSim: PyProxyFunction | null = null;
let runInfer: PyProxyFunction | null = null;
let runLandscape: PyProxyFunction | null = null;

async function bootstrap() {
  ctx.postMessage({ type: "stage", stage: "Loading Python runtime (Pyodide)…" });
  // Module workers disallow importScripts (Firefox), so load the ESM entry.
  const mod = (await import(/* @vite-ignore */ `${INDEX_URL}pyodide.mjs`)) as {
    loadPyodide: (opts: { indexURL: string }) => Promise<PyodideLike>;
  };
  const py = await mod.loadPyodide({ indexURL: INDEX_URL });

  ctx.postMessage({ type: "stage", stage: "Loading NumPy / SciPy…" });
  await py.loadPackage(["numpy", "scipy"]);

  ctx.postMessage({ type: "stage", stage: "Preparing filament solver…" });
  const root = "/rheoflag_web";
  py.FS.mkdirTree(`${root}/desktop_inference/inference`);
  py.FS.writeFile(`${root}/__init__.py`, initSrc);
  py.FS.writeFile(`${root}/models.py`, modelsSrc);
  py.FS.writeFile(`${root}/physics.py`, physicsSrc);
  py.FS.writeFile(`${root}/model.py`, modelSrc);
  py.FS.writeFile(`${root}/engine.py`, engineSrc);
  py.FS.writeFile(`${root}/inference_runner.py`, inferenceRunnerSrc);
  py.FS.writeFile(`${root}/desktop_inference/inference/__init__.py`, infInitSrc);
  py.FS.writeFile(`${root}/desktop_inference/inference/engine.py`, infEngineSrc);
  py.FS.writeFile(`${root}/desktop_inference/inference/passes.py`, infPassesSrc);
  py.FS.writeFile(`${root}/desktop_inference/inference/transforms.py`, infTransformsSrc);
  await py.runPythonAsync(
    [
      "import sys",
      "sys.path.insert(0, '/')",
      "from rheoflag_web.engine import run as _run_sim",
      "from rheoflag_web.inference_runner import run_inference as _run_infer",
      "from rheoflag_web.inference_runner import run_landscape as _run_landscape",
      "from rheoflag_web.model import states_to_geometry as _states_to_geometry",
    ].join("\n") + "\n",
  );
  runSim = py.globals.get("_run_sim") as PyProxyFunction;
  runInfer = py.globals.get("_run_infer") as PyProxyFunction;
  runLandscape = py.globals.get("_run_landscape") as PyProxyFunction;
  (self as unknown as { __py: PyodideLike }).__py = py;
  ctx.postMessage({ type: "ready" });
}

const bootPromise = bootstrap().catch((e) => {
  ctx.postMessage({ type: "fatal", message: `Runtime failed to load: ${String(e)}` });
});

function collectBuffers(value: unknown, into: ArrayBuffer[], seen = new Set<unknown>()): void {
  if (ArrayBuffer.isView(value)) {
    const buf = (value as ArrayBufferView).buffer as ArrayBuffer;
    if (!into.includes(buf)) into.push(buf);
    return;
  }
  if (!value || typeof value !== "object" || seen.has(value)) return;
  seen.add(value);
  if (Array.isArray(value)) {
    for (const item of value) collectBuffers(item, into, seen);
  } else {
    for (const item of Object.values(value as Record<string, unknown>)) collectBuffers(item, into, seen);
  }
}

function errorMessage(e: unknown): string {
  const raw = e instanceof Error ? e.message : String(e);
  const lines = raw.trim().split("\n").filter(Boolean);
  return lines.length ? lines[lines.length - 1].replace(/^\w*Error:\s*/, "") : "Python execution failed.";
}

type Incoming =
  | { type: "run"; id: number; params?: unknown }
  | { type: "infer"; id: number; config?: unknown }
  | { type: "landscape"; id: number; config?: unknown; paramKey?: string; nPoints?: number; referenceInternal?: unknown };

ctx.onmessage = async (ev: MessageEvent<Incoming>) => {
  const msg = ev.data;
  if (!msg || !("type" in msg)) return;
  if (!["run", "infer", "landscape"].includes(msg.type)) return;
  await bootPromise;
  const py = (self as unknown as { __py?: PyodideLike }).__py;
  if (!py) return; // fatal already reported
  const { id } = msg;
  try {
    if (msg.type === "run") {
      if (!runSim) return;
      const proxy = runSim(py.toPy(msg.params));
      const data = proxy.toJs({ dict_converter: Object.fromEntries }) as Record<string, unknown>;
      proxy.destroy();
      const buffers: ArrayBuffer[] = [];
      collectBuffers(data, buffers);
      ctx.postMessage({ type: "result", id, data }, buffers);
    } else if (msg.type === "infer") {
      if (!runInfer) return;
      const progress = (payload: string) => {
        try {
          ctx.postMessage({ type: "progress", id, data: JSON.parse(String(payload)) });
        } catch {
          // ignore malformed progress payloads
        }
      };
      const configPy = py.toPy(msg.config);
      const progressPy = py.toPy(progress);
      try {
        const proxy = runInfer(configPy, progressPy);
        const data = proxy.toJs({ dict_converter: Object.fromEntries }) as Record<string, unknown>;
        proxy.destroy();
        const buffers: ArrayBuffer[] = [];
        collectBuffers(data, buffers);
        ctx.postMessage({ type: "result", id, data }, buffers);
      } finally {
        progressPy?.destroy?.();
        configPy?.destroy?.();
      }
    } else if (msg.type === "landscape") {
      if (!runLandscape) return;
      const configPy = py.toPy(msg.config);
      const refPy = msg.referenceInternal == null ? null : py.toPy(msg.referenceInternal);
      try {
        const proxy = runLandscape(
          configPy,
          msg.paramKey ?? "Sp4",
          msg.nPoints ?? 31,
          refPy,
        );
        const data = proxy.toJs({ dict_converter: Object.fromEntries }) as Record<string, unknown>;
        proxy.destroy();
        const buffers: ArrayBuffer[] = [];
        collectBuffers(data, buffers);
        ctx.postMessage({ type: "result", id, data }, buffers);
      } finally {
        refPy?.destroy?.();
        configPy?.destroy?.();
      }
    }
  } catch (e) {
    ctx.postMessage({ type: "error", id, message: errorMessage(e) });
  }
};
