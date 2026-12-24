import type {
  InferParamKey,
  InferenceProgress,
  InferenceRequest,
  InferenceResult,
  LandscapeResult,
  SimParams,
  SimResult,
} from "./types";

const TIMEOUT_MS = 20_000;

interface RawData {
  time: Float64Array;
  nodes: Float64Array;
  theta: Float64Array;
  states: Float64Array;
  states_shape: number[];
  tip: Float64Array;
  tip_angle: Float64Array;
  end_to_end: Float64Array;
  static: boolean;
  elapsed_s: number;
  params: Record<string, unknown>;
}

interface Pending {
  id: number;
  kind: "run" | "infer" | "landscape";
  resolve: (data: unknown) => void;
  reject: (e: Error) => void;
  timer: number | null;
  onProgress?: (p: InferenceProgress) => void;
}

interface WorkerMessage {
  type: string;
  id?: number;
  stage?: string;
  message?: string;
  data?: Record<string, unknown>;
}

/** Owns the Pyodide worker. Cancellation = terminate + respawn (Pages has no COOP/COEP). */
export class EngineClient {
  private worker: Worker | null = null;
  private readyPromise: Promise<void> | null = null;
  private seq = 0;
  private pending = new Map<number, Pending>();
  onStage: ((msg: string) => void) | null = null;

  private spawn(): Worker {
    const w = new Worker(new URL("./pyodide.worker.ts", import.meta.url), { type: "module" });
    w.onmessage = (ev) => this.handle(ev.data as WorkerMessage);
    w.onerror = (ev) => this.failAll(new Error(ev.message || "Solver worker crashed."));
    this.readyPromise = new Promise<void>((resolve, reject) => {
      this.readyResolve = resolve;
      this.readyReject = reject;
    });
    this.readyPromise.catch(() => undefined);
    return w;
  }

  private readyResolve: (() => void) | null = null;
  private readyReject: ((e: Error) => void) | null = null;

  private handle(data: WorkerMessage) {
    if (data.type === "stage" && data.stage) {
      this.onStage?.(data.stage);
      return;
    }
    if (data.type === "ready") {
      this.readyResolve?.();
      return;
    }
    if (data.type === "fatal") {
      this.readyReject?.(new Error(data.message ?? "Runtime error"));
      this.failAll(new Error(data.message ?? "Runtime error"));
      return;
    }
    if (data.id == null) return;
    const p = this.pending.get(data.id);
    if (!p) return; // stale (cancelled) — ignore
    if (data.type === "progress" && p.kind === "infer") {
      p.onProgress?.(data.data as unknown as InferenceProgress);
      return;
    }
    if (data.type === "result" && data.data) {
      this.pending.delete(data.id);
      if (p.timer != null) window.clearTimeout(p.timer);
      if (p.kind === "run") p.resolve(this.toSimResult(data.data as unknown as RawData));
      else p.resolve(data.data);
      return;
    }
    if (data.type === "error") {
      this.pending.delete(data.id);
      if (p.timer != null) window.clearTimeout(p.timer);
      p.reject(new Error(data.message ?? "Python job failed."));
    }
  }

  private toSimResult(d: RawData): SimResult {
    const nT = d.time.length;
    const nSeg = Number(d.params?.N ?? 10);
    return {
      time: d.time,
      nodes: d.nodes,
      theta: d.theta,
      states: d.states,
      states_shape: d.states_shape ?? [nSeg + 2, nT],
      tip: d.tip,
      tip_angle: d.tip_angle,
      end_to_end: d.end_to_end,
      nT,
      nNodes: nSeg + 1,
      nSeg,
      static: d.static,
      elapsed_s: d.elapsed_s,
      params: d.params,
    };
  }

  private failAll(err: Error) {
    for (const p of this.pending.values()) {
      if (p.timer != null) window.clearTimeout(p.timer);
      p.reject(err);
    }
    this.pending.clear();
    this.readyReject?.(err);
  }

  async ensureReady(): Promise<void> {
    if (!this.worker) this.worker = this.spawn();
    await this.readyPromise;
  }

  /** Hard cancel: kills the worker (a running solve cannot be interrupted cooperatively). */
  kill(reason = "Simulation cancelled.") {
    this.worker?.terminate();
    this.worker = null;
    this.readyPromise = null;
    this.failAll(new Error(reason));
    this.worker = this.spawn();
  }

  cancel(reason = "Cancelled.") {
    this.kill(reason);
  }

  private request<T>(
    kind: Pending["kind"],
    payload: Record<string, unknown>,
    opts: { timeoutMs?: number; onProgress?: (p: InferenceProgress) => void } = {},
  ): Promise<T> {
    return this.ensureReady().then(() => {
      const id = ++this.seq;
      const worker = this.worker!;
      return new Promise<T>((resolve, reject) => {
        const timer = opts.timeoutMs
          ? window.setTimeout(() => {
              this.pending.delete(id);
              this.kill("Job timed out and was cancelled.");
              reject(new Error("Job timed out and was cancelled."));
            }, opts.timeoutMs)
          : null;
        const entry: Pending = {
          id, kind, resolve: resolve as (data: unknown) => void, reject, timer,
          onProgress: opts.onProgress,
        };
        this.pending.set(id, entry);
        worker.postMessage({ type: kind, id, ...payload });
      });
    });
  }

  async run(params: SimParams): Promise<SimResult> {
    return this.request<SimResult>("run", { params }, { timeoutMs: TIMEOUT_MS });
  }

  async infer(config: InferenceRequest, onProgress?: (p: InferenceProgress) => void): Promise<InferenceResult> {
    return this.request<InferenceResult>("infer", { config }, { onProgress });
  }

  async landscape(
    config: InferenceRequest,
    paramKey: InferParamKey,
    nPoints: number,
    referenceInternal: Record<InferParamKey, number>,
  ): Promise<LandscapeResult> {
    return this.request<LandscapeResult>("landscape", {
      config, paramKey, nPoints, referenceInternal,
    });
  }
}
