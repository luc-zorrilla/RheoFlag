import uPlot from "uplot";
import type { SimResult } from "./types";

export function frameAt(r: SimResult, f: number): Float64Array {
  const t0 = Math.max(0, Math.min(r.nT - 1, Math.floor(f)));
  const t1 = Math.min(r.nT - 1, t0 + 1);
  const a = f - t0;
  const out = new Float64Array(r.nNodes * 2);
  for (let i = 0; i < out.length; i++) {
    const v0 = r.nodes[t0 * r.nNodes * 2 + i];
    const v1 = r.nodes[t1 * r.nNodes * 2 + i];
    out[i] = a === 0 ? v0 : v0 + a * (v1 - v0);
  }
  return out;
}

export function computeBounds(r: SimResult): { minX: number; maxX: number; minY: number; maxY: number } {
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (let i = 0; i < r.nodes.length; i += 2) {
    minX = Math.min(minX, r.nodes[i]); maxX = Math.max(maxX, r.nodes[i]);
    minY = Math.min(minY, r.nodes[i + 1]); maxY = Math.max(maxY, r.nodes[i + 1]);
  }
  const span = Math.max(maxX - minX, maxY - minY, 1) * 1.15;
  const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2;
  // Include origin so the clamped base stays in view.
  minX = Math.min(minX, 0); minY = Math.min(minY, 0);
  maxX = Math.max(maxX, 0); maxY = Math.max(maxY, 0);
  const w = Math.max(maxX - minX, span), h = Math.max(maxY - minY, span);
  return { minX: cx - w / 2, maxX: cx + w / 2, minY: cy - h / 2, maxY: cy + h / 2 };
}

export function drawFilament(
  canvas: HTMLCanvasElement, frame: Float64Array,
  bounds: { minX: number; maxX: number; minY: number; maxY: number },
  flow: { angle: number; strength: number } | null, n: number,
) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const W = Math.max(1, Math.round(rect.width * dpr)), H = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  const g = canvas.getContext("2d");
  if (!g) return;
  g.clearRect(0, 0, W, H);
  const sx = W / (bounds.maxX - bounds.minX), sy = H / (bounds.maxY - bounds.minY);
  const s = Math.min(sx, sy);
  const map = (x: number, y: number): [number, number] => [
    (x - bounds.minX) * s + (W - (bounds.maxX - bounds.minX) * s) / 2,
    H - ((y - bounds.minY) * s + (H - (bounds.maxY - bounds.minY) * s) / 2),
  ];

  // grid
  g.strokeStyle = "rgba(100,116,139,.18)"; g.lineWidth = 1;
  g.fillStyle = "#64748b"; g.font = `${11 * dpr}px system-ui`;
  const step = Math.pow(10, Math.floor(Math.log10(Math.max(bounds.maxX - bounds.minX, 1e-9))));
  for (let x = Math.ceil(bounds.minX / step) * step; x <= bounds.maxX; x += step) {
    const [px] = map(x, 0);
    g.beginPath(); g.moveTo(px, 0); g.lineTo(px, H); g.stroke();
    g.fillText(x.toFixed(step < 0.1 ? 1 : 0), px + 3 * dpr, H - 4 * dpr);
  }
  for (let y = Math.ceil(bounds.minY / step) * step; y <= bounds.maxY; y += step) {
    const [, py] = map(0, y);
    g.beginPath(); g.moveTo(0, py); g.lineTo(W, py); g.stroke();
    g.fillText(y.toFixed(step < 0.1 ? 1 : 0), 4 * dpr, py - 3 * dpr);
  }

  // flow arrows
  if (flow && flow.strength > 0) {
    const dx = Math.cos(flow.angle), dy = Math.sin(flow.angle);
    g.strokeStyle = "rgba(37,99,235,.55)"; g.lineWidth = 1.4 * dpr;
    const cols = 6, rows = 5, len = 0.55 * step * 2;
    for (let i = 0; i < cols; i++) for (let j = 0; j < rows; j++) {
      const wx = bounds.minX + ((i + 0.5) / cols) * (bounds.maxX - bounds.minX);
      const wy = bounds.minY + ((j + 0.5) / rows) * (bounds.maxY - bounds.minY);
      const [px, py] = map(wx, wy);
      const [qx, qy] = map(wx + dx * len, wy + dy * len);
      g.beginPath(); g.moveTo(px, py); g.lineTo(qx, qy); g.stroke();
      const ang = Math.atan2(qy - py, qx - px), ah = 6 * dpr;
      g.beginPath();
      g.moveTo(qx, qy); g.lineTo(qx - ah * Math.cos(ang - 0.45), qy - ah * Math.sin(ang - 0.45));
      g.moveTo(qx, qy); g.lineTo(qx - ah * Math.cos(ang + 0.45), qy - ah * Math.sin(ang + 0.45));
      g.stroke();
    }
  }

  // filament
  const grad = g.createLinearGradient(...map(frame[0], frame[1]), ...map(frame[(n) * 2], frame[(n) * 2 + 1]));
  grad.addColorStop(0, "#2563eb"); grad.addColorStop(1, "#dc2626");
  g.lineCap = "round"; g.lineJoin = "round";
  g.strokeStyle = grad; g.lineWidth = 3.2 * dpr;
  g.beginPath();
  for (let j = 0; j <= n; j++) {
    const [px, py] = map(frame[j * 2], frame[j * 2 + 1]);
    if (j === 0) g.moveTo(px, py); else g.lineTo(px, py);
  }
  g.stroke();
  g.fillStyle = "#0f172a";
  for (let j = 0; j <= n; j += Math.max(1, Math.floor(n / 5))) {
    const [px, py] = map(frame[j * 2], frame[j * 2 + 1]);
    g.beginPath(); g.arc(px, py, 2.6 * dpr, 0, Math.PI * 2); g.fill();
  }
  const [tx, ty] = map(frame[n * 2], frame[n * 2 + 1]);
  g.fillStyle = "#dc2626"; g.beginPath(); g.arc(tx, ty, 4.5 * dpr, 0, Math.PI * 2); g.fill();
}

export function makeChart(el: HTMLElement, series: { label: string; color: string }[], xLabel = "t"): uPlot {
  const opts: uPlot.Options = {
    width: el.clientWidth || 560, height: 200,
    legend: { show: true },
    cursor: { show: true },
    scales: { x: { time: false }, y: { auto: true } },
    axes: [
      { label: xLabel, grid: { stroke: "rgba(100,116,139,.2)" } },
      { grid: { stroke: "rgba(100,116,139,.2)" } },
    ],
    series: [{}, ...series.map((s) => ({ label: s.label, stroke: s.color, width: 1.6 }))],
  };
  return new uPlot(opts, [[], ...series.map(() => [])], el);
}

export function setChartData(chart: uPlot, x: number[], columns: number[][]) {
  chart.setData([x, ...columns] as uPlot.AlignedData);
}

/** Draw one or more filament shapes (fixed frame, node coords) on shared axes. */
export function drawShapeOverlay(
  canvas: HTMLCanvasElement,
  shapes: { frame: Float64Array; color: string; width?: number; dash?: number[] }[],
  nSeg: number,
) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const W = Math.max(1, Math.round((rect.width || 360) * dpr));
  const H = Math.max(1, Math.round((rect.height || 260) * dpr));
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  const g = canvas.getContext("2d");
  if (!g) return;
  g.clearRect(0, 0, W, H);
  let minX = 0, maxX = 0, minY = 0, maxY = 0;
  for (const s of shapes) {
    for (let i = 0; i < s.frame.length; i += 2) {
      minX = Math.min(minX, s.frame[i]); maxX = Math.max(maxX, s.frame[i]);
      minY = Math.min(minY, s.frame[i + 1]); maxY = Math.max(maxY, s.frame[i + 1]);
    }
  }
  const padX = Math.max((maxX - minX) * 0.12, 0.25), padY = Math.max((maxY - minY) * 0.12, 0.25);
  minX -= padX; maxX += padX; minY -= padY; maxY += padY;
  const s = Math.min(W / (maxX - minX), H / (maxY - minY));
  const offX = (W - (maxX - minX) * s) / 2, offY = (H - (maxY - minY) * s) / 2;
  const map = (x: number, y: number): [number, number] => [
    offX + (x - minX) * s, H - (offY + (y - minY) * s),
  ];
  // grid
  g.strokeStyle = "rgba(100,116,139,.18)"; g.lineWidth = 1;
  const span = Math.max(maxX - minX, maxY - minY);
  const step = Math.pow(10, Math.floor(Math.log10(Math.max(span, 1e-9))));
  for (let x = Math.ceil(minX / step) * step; x <= maxX; x += step) {
    const [px] = map(x, 0);
    g.beginPath(); g.moveTo(px, 0); g.lineTo(px, H); g.stroke();
  }
  for (let y = Math.ceil(minY / step) * step; y <= maxY; y += step) {
    const [, py] = map(0, y);
    g.beginPath(); g.moveTo(0, py); g.lineTo(W, py); g.stroke();
  }
  // origin
  const [ox, oy] = map(0, 0);
  g.fillStyle = "#94a3b8";
  g.beginPath(); g.arc(ox, oy, 3 * dpr, 0, Math.PI * 2); g.fill();
  for (const sh of shapes) {
    g.save();
    g.strokeStyle = sh.color; g.lineWidth = (sh.width ?? 2.4) * dpr;
    g.lineCap = "round"; g.lineJoin = "round";
    if (sh.dash) g.setLineDash(sh.dash.map((v) => v * dpr));
    g.beginPath();
    for (let j = 0; j <= nSeg; j++) {
      const [px, py] = map(sh.frame[j * 2], sh.frame[j * 2 + 1]);
      if (j === 0) g.moveTo(px, py); else g.lineTo(px, py);
    }
    g.stroke();
    g.restore();
    const [tx, ty] = map(sh.frame[nSeg * 2], sh.frame[nSeg * 2 + 1]);
    g.fillStyle = sh.color;
    g.beginPath(); g.arc(tx, ty, 3.5 * dpr, 0, Math.PI * 2); g.fill();
  }
}
