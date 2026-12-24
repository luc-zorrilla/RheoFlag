/// <reference lib="webworker" />

interface TraceIn {
  time: Float64Array;
  nodes: Float64Array;
  theta: Float64Array;
  tip: Float64Array;
  endToEnd: Float64Array;
  nT: number;
  nNodes: number;
  nSeg: number;
}

const PALETTE = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#db2777", "#0891b2", "#65a30d"];

self.onmessage = (ev: MessageEvent<{ code: string; trace: TraceIn }>) => {
  const { code, trace } = ev.data;
  const nodes: number[][][] = [];
  for (let t = 0; t < trace.nT; t++) {
    const frame: number[][] = [];
    for (let j = 0; j < trace.nNodes; j++) {
      const i = (t * trace.nNodes + j) * 2;
      frame.push([trace.nodes[i], trace.nodes[i + 1]]);
    }
    nodes.push(frame);
  }
  const theta: number[][] = [];
  for (let t = 0; t < trace.nT; t++) theta.push(Array.from(trace.theta.slice(t * trace.nSeg, (t + 1) * trace.nSeg)));

  const api = {
    time: Array.from(trace.time),
    nodes,
    theta,
    tip: nodes.map((f) => f[f.length - 1]),
    tipAngle: Array.from(trace.theta.slice(trace.nSeg - 1).filter((_, i) => i % trace.nSeg === 0)),
    endToEnd: Array.from(trace.endToEnd),
  };

  let fn: (t: typeof api) => unknown;
  try {
    // Visitor-authored JS, executed only in this disposable worker in their own tab.
    fn = new Function(`${code}\nreturn transform;`)() as typeof fn;
    if (typeof fn !== "function") throw new Error("Script must define function transform(trace).");
  } catch (e) {
    self.postMessage({ ok: false, error: e instanceof Error ? e.message : String(e) });
    return;
  }
  try {
    interface RawSeries { label?: string; x?: number[]; y?: number[] }
    const raw = fn(api) as { series?: RawSeries[] } | Record<string, number[]>;
    const list: RawSeries[] = Array.isArray((raw as { series?: unknown }).series)
      ? ((raw as { series: RawSeries[] }).series)
      : Object.entries(raw as Record<string, number[]>).map(([label, y]) => ({ label, y }));
    const series = list.map((s, i) => ({
      label: String(s.label ?? `series ${i + 1}`),
      x: (Array.isArray(s.x) ? s.x : api.time).map(Number),
      y: (s.y ?? []).map(Number),
      color: PALETTE[i % PALETTE.length],
    }));
    for (const s of series) {
      if (s.x.length !== s.y.length || s.y.length === 0) throw new Error(`Series "${s.label}" has mismatched/empty data.`);
      if (!s.x.every(Number.isFinite) || !s.y.every(Number.isFinite)) throw new Error(`Series "${s.label}" contains non-finite values.`);
    }
    if (series.length === 0) throw new Error("Transform returned no series.");
    self.postMessage({ ok: true, series });
  } catch (e) {
    self.postMessage({ ok: false, error: e instanceof Error ? e.message : String(e) });
  }
};
