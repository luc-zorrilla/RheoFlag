import uPlot from "uplot";
import type { TipScale } from "./params";

export interface TraceData {
  time: number[];
  nodes: ArrayLike<number>;
  nT: number;
  nNodes: number;
  tipY: number[];
  static: boolean;
  elapsed_s?: number;
}

export interface WorldBounds {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
}

export function wheelZoomFactor(deltaY: number, deltaMode = 0): number {
  const unit = deltaMode === 1 ? 16 : deltaMode === 2 ? 100 : 1;
  const delta = Math.max(-120, Math.min(120, deltaY * unit));
  return Math.exp(delta * 0.0015);
}

export function scaleAxisAround(
  min: number,
  max: number,
  anchor: number,
  factor: number,
  minSpan: number,
  maxSpan: number,
): [number, number] {
  const span = max - min;
  const safeSpan = span > 1e-15 ? span : Math.max(minSpan, 1e-12);
  const ratio = Math.max(0, Math.min(1, (anchor - min) / safeSpan));
  const nextSpan = Math.max(minSpan, Math.min(maxSpan, safeSpan * factor));
  return [anchor - ratio * nextSpan, anchor + (1 - ratio) * nextSpan];
}

export function boundsEqual(a: WorldBounds, b: WorldBounds): boolean {
  const tolX = Math.max(Math.abs(b.maxX - b.minX) * 1e-6, 1e-12);
  const tolY = Math.max(Math.abs(b.maxY - b.minY) * 1e-6, 1e-12);
  return (
    Math.abs(a.minX - b.minX) <= tolX &&
    Math.abs(a.maxX - b.maxX) <= tolX &&
    Math.abs(a.minY - b.minY) <= tolY &&
    Math.abs(a.maxY - b.maxY) <= tolY
  );
}

export function frameAt(trace: TraceData, f: number): Float64Array {
  const last = trace.nT - 1;
  const fClamped = Math.max(0, Math.min(last, f));
  const t0 = Math.floor(fClamped);
  const t1 = Math.min(last, t0 + 1);
  const a = fClamped - t0;
  const out = new Float64Array(trace.nNodes * 2);
  const stride = trace.nNodes * 2;
  for (let i = 0; i < out.length; i++) {
    const v0 = Number(trace.nodes[t0 * stride + i]);
    if (a === 0) {
      out[i] = v0;
    } else {
      const v1 = Number(trace.nodes[t1 * stride + i]);
      out[i] = v0 + a * (v1 - v0);
    }
  }
  return out;
}

export function timeAt(trace: TraceData, f: number): number {
  const last = trace.nT - 1;
  const fClamped = Math.max(0, Math.min(last, f));
  const t0 = Math.floor(fClamped);
  const t1 = Math.min(last, t0 + 1);
  const a = fClamped - t0;
  const v0 = trace.time[t0] ?? 0;
  if (a === 0) return v0;
  const v1 = trace.time[t1] ?? v0;
  return v0 + a * (v1 - v0);
}

export function tipYAt(trace: TraceData, f: number): number {
  const last = trace.nT - 1;
  const fClamped = Math.max(0, Math.min(last, f));
  const t0 = Math.floor(fClamped);
  const t1 = Math.min(last, t0 + 1);
  const a = fClamped - t0;
  const v0 = trace.tipY[t0] ?? 0;
  if (a === 0) return v0;
  const v1 = trace.tipY[t1] ?? v0;
  return v0 + a * (v1 - v0);
}

export function computeWorldBounds(nodes: ArrayLike<number>): WorldBounds {
  let minX = 0, maxX = 0, minY = 0, maxY = 0;
  for (let i = 0; i < nodes.length; i += 2) {
    const x = Number(nodes[i]);
    const y = Number(nodes[i + 1]);
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    minX = Math.min(minX, x);
    maxX = Math.max(maxX, x);
    minY = Math.min(minY, y);
    maxY = Math.max(maxY, y);
  }
  const spanX = maxX - minX;
  const spanY = maxY - minY;
  // Pad each axis independently so a small deflection is not flattened by the
  // filament's much larger streamwise extent.
  const fallbackPad = Math.max(spanX, spanY, 1) * 0.05;
  const padX = spanX > 1e-12 ? spanX * 0.12 : fallbackPad;
  const padY = spanY > 1e-12 ? spanY * 0.12 : fallbackPad;
  return {
    minX: minX - padX,
    maxX: maxX + padX,
    minY: minY - padY,
    maxY: maxY + padY,
  };
}

export interface PlotRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export type FlowReserve = "none" | "left" | "right" | "top" | "bottom";
export type FlowCorner = "top-right" | "top-left" | "bottom-right" | "bottom-left";

export interface FlowLayout {
  x: number;
  y: number;
  plot: PlotRect;
  reserve: FlowReserve;
  corner: FlowCorner;
}

export interface FlowLayoutOptions {
  width: number;
  height: number;
  cardWidth: number;
  cardHeight: number;
  bounds: WorldBounds;
  nodes: ArrayLike<number>;
  nT: number;
  nNodes: number;
}

const PAD_LEFT = 56;
const PAD_RIGHT = 18;
const PAD_TOP = 14;
const PAD_BOTTOM = 34;
const FLOW_CARD_MARGIN = 8;
const FLOW_CARD_CLEARANCE = 4;

export function filamentCanvasSize(canvas: HTMLCanvasElement): { width: number; height: number } {
  const rect = canvas.getBoundingClientRect();
  return {
    width: Math.max(240, rect.width || 600),
    height: Math.max(240, rect.height || 360),
  };
}

function basePlotRect(width: number, height: number): PlotRect {
  return {
    x: PAD_LEFT,
    y: PAD_TOP,
    w: Math.max(40, width - PAD_LEFT - PAD_RIGHT),
    h: Math.max(40, height - PAD_TOP - PAD_BOTTOM),
  };
}

function makeMapper(bounds: WorldBounds, plot: PlotRect) {
  const worldW = Math.max(bounds.maxX - bounds.minX, 1e-12);
  const worldH = Math.max(bounds.maxY - bounds.minY, 1e-12);
  const sx = plot.w / worldW;
  const sy = plot.h / worldH;
  return {
    x: (value: number) => plot.x + (value - bounds.minX) * sx,
    y: (value: number) => plot.y + plot.h - (value - bounds.minY) * sy,
  };
}

function segmentHitsRect(
  x1: number, y1: number, x2: number, y2: number, r: PlotRect,
): boolean {
  if (Math.max(x1, x2) < r.x || Math.min(x1, x2) > r.x + r.w ||
      Math.max(y1, y2) < r.y || Math.min(y1, y2) > r.y + r.h) {
    return false;
  }
  const inside = (x: number, y: number) =>
    x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h;
  if (inside(x1, y1) || inside(x2, y2)) return true;
  const dx = x2 - x1;
  const dy = y2 - y1;
  const p = [-dx, dx, -dy, dy];
  const q = [x1 - r.x, r.x + r.w - x1, y1 - r.y, r.y + r.h - y1];
  let t0 = 0;
  let t1 = 1;
  for (let i = 0; i < 4; i++) {
    if (p[i] === 0) {
      if (q[i] < 0) return false;
    } else {
      const t = q[i] / p[i];
      if (p[i] < 0) {
        if (t > t1) return false;
        if (t > t0) t0 = t;
      } else {
        if (t < t0) return false;
        if (t < t1) t1 = t;
      }
    }
  }
  return t0 <= t1;
}

export function chooseFlowLayout(opts: FlowLayoutOptions): FlowLayout {
  const plot = basePlotRect(opts.width, opts.height);
  const margin = FLOW_CARD_MARGIN;
  const cw = Math.min(opts.cardWidth, Math.max(40, plot.w - margin * 2));
  const ch = Math.min(opts.cardHeight, Math.max(40, plot.h - margin * 2));
  const left = plot.x + margin;
  const right = plot.x + plot.w - margin - cw;
  const top = plot.y + margin;
  const bottom = plot.y + plot.h - margin - ch;

  const map = makeMapper(opts.bounds, plot);
  const stride = opts.nNodes * 2;
  const frameStep = Math.max(1, Math.floor(opts.nT / 56));
  const frames: number[] = [];
  for (let t = 0; t < opts.nT; t += frameStep) frames.push(t);
  if (opts.nT > 0 && frames[frames.length - 1] !== opts.nT - 1) frames.push(opts.nT - 1);

  const overlaps = (rect: PlotRect): boolean => {
    const hitRect: PlotRect = {
      x: rect.x - FLOW_CARD_CLEARANCE,
      y: rect.y - FLOW_CARD_CLEARANCE,
      w: rect.w + FLOW_CARD_CLEARANCE * 2,
      h: rect.h + FLOW_CARD_CLEARANCE * 2,
    };
    for (const t of frames) {
      const base = t * stride;
      for (let j = 0; j < opts.nNodes - 1; j++) {
        const i = base + j * 2;
        const x1 = map.x(Number(opts.nodes[i]));
        const y1 = map.y(Number(opts.nodes[i + 1]));
        const x2 = map.x(Number(opts.nodes[i + 2]));
        const y2 = map.y(Number(opts.nodes[i + 3]));
        if (segmentHitsRect(x1, y1, x2, y2, hitRect)) return true;
      }
    }
    return false;
  };

  const corners: Array<{ corner: FlowCorner; x: number; y: number }> = [
    { corner: "top-right", x: right, y: top },
    { corner: "top-left", x: left, y: top },
    { corner: "bottom-right", x: right, y: bottom },
    { corner: "bottom-left", x: left, y: bottom },
  ];
  for (const candidate of corners) {
    const rect: PlotRect = { x: candidate.x, y: candidate.y, w: cw, h: ch };
    if (!overlaps(rect)) {
      return { x: candidate.x, y: candidate.y, plot, reserve: "none", corner: candidate.corner };
    }
  }

  // No free corner: reserve a strip for the panel and fit the filament in the
  // remaining plot area. Pick the orientation that keeps the largest plot area.
  const minPlot = 80;
  const verticalW = plot.w - cw - margin * 2;
  const horizontalH = plot.h - ch - margin * 2;
  const verticalArea = verticalW >= minPlot ? verticalW * plot.h : 0;
  const horizontalArea = horizontalH >= minPlot ? plot.w * horizontalH : 0;
  if (verticalArea >= horizontalArea && verticalArea > 0) {
    return {
      x: right,
      y: top,
      plot: { ...plot, w: verticalW },
      reserve: "right",
      corner: "top-right",
    };
  }
  if (horizontalArea > 0) {
    return {
      x: right,
      y: top,
      plot: { ...plot, y: plot.y + ch + margin * 2, h: horizontalH },
      reserve: "top",
      corner: "top-right",
    };
  }
  return { x: left, y: top, plot, reserve: "none", corner: "top-left" };
}

function niceStep(span: number, target = 5): number {
  const rough = Math.max(span, 1e-12) / target;
  const pow = Math.pow(10, Math.floor(Math.log10(rough)));
  const n = rough / pow;
  const factor = n < 1.5 ? 1 : n < 3 ? 2 : n < 7 ? 5 : 10;
  return factor * pow;
}

function formatTick(value: number, step: number): string {
  if (Math.abs(value) < 1e-12) return "0";
  const abs = Math.abs(value);
  if (abs >= 1e4 || abs < 1e-3) {
    return value.toExponential(1).replace(/\.?0+e/, "e").replace("e+", "e");
  }
  const decimals = Math.max(0, Math.min(4, -Math.floor(Math.log10(step))));
  return Number(value.toFixed(decimals)).toString();
}

export interface FilamentRenderOptions {
  bounds: WorldBounds;
  plot?: PlotRect;
  initialNodes?: ArrayLike<number> | null;
  showReference?: boolean;
  pending?: boolean;
}

export function drawFilament(
  canvas: HTMLCanvasElement,
  frame: ArrayLike<number>,
  nSeg: number,
  opts: FilamentRenderOptions,
): void {
  const dpr = window.devicePixelRatio || 1;
  const { width: cssW, height: cssH } = filamentCanvasSize(canvas);
  const plot = opts.plot ?? basePlotRect(cssW, cssH);
  const W = Math.round(cssW * dpr);
  const H = Math.round(cssH * dpr);
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }
  const g = canvas.getContext("2d");
  if (!g) return;
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, cssW, cssH);
  g.fillStyle = "#07080A";
  g.fillRect(0, 0, cssW, cssH);

  const { bounds } = opts;
  const mapper = makeMapper(bounds, plot);
  const mapX = mapper.x;
  const mapY = mapper.y;
  const visMinX = bounds.minX;
  const visMaxX = bounds.maxX;
  const visMinY = bounds.minY;
  const visMaxY = bounds.maxY;

  // Fixed plot spines and tick marks stay visible while panning/zooming.
  const axisStroke = "rgba(70,77,89,0.85)";
  g.strokeStyle = axisStroke;
  g.lineWidth = 1;
  g.beginPath();
  g.moveTo(plot.x + 0.5, plot.y);
  g.lineTo(plot.x + 0.5, plot.y + plot.h + 0.5);
  g.lineTo(plot.x + plot.w, plot.y + plot.h + 0.5);
  g.stroke();

  // Axis tick labels (no grid lines).
  g.fillStyle = "#8E97A6";
  g.font = "10px system-ui, -apple-system, 'Segoe UI', sans-serif";

  const stepX = niceStep(visMaxX - visMinX, Math.max(2, Math.round(plot.w / 88)));
  const startX = Math.ceil(visMinX / stepX) * stepX;
  for (let x = startX; x <= visMaxX + stepX * 0.001; x += stepX) {
    const px = mapX(x);
    if (px < plot.x - 0.5 || px > plot.x + plot.w + 0.5) continue;
    g.strokeStyle = axisStroke;
    g.beginPath();
    g.moveTo(px, plot.y + plot.h);
    g.lineTo(px, plot.y + plot.h + 4);
    g.stroke();
    if (Math.abs(x) > stepX * 1e-6) {
      g.textAlign = "center";
      g.textBaseline = "top";
      g.fillText(formatTick(x, stepX), px, plot.y + plot.h + 7);
    }
  }

  const stepY = niceStep(visMaxY - visMinY, Math.max(2, Math.round(plot.h / 68)));
  const startY = Math.ceil(visMinY / stepY) * stepY;
  for (let y = startY; y <= visMaxY + stepY * 0.001; y += stepY) {
    const py = mapY(y);
    if (py < plot.y - 0.5 || py > plot.y + plot.h + 0.5) continue;
    g.strokeStyle = axisStroke;
    g.beginPath();
    g.moveTo(plot.x - 4, py);
    g.lineTo(plot.x, py);
    g.stroke();
    if (Math.abs(y) > stepY * 1e-6) {
      g.textAlign = "right";
      g.textBaseline = "middle";
      g.fillText(formatTick(y, stepY), plot.x - 8, py);
    }
  }

  // Axis labels.
  g.fillStyle = "#8E97A6";
  g.font = "10px system-ui, -apple-system, 'Segoe UI', sans-serif";
  g.textAlign = "right";
  g.textBaseline = "bottom";
  g.fillText("x", Math.min(cssW - 4, plot.x + plot.w), Math.min(cssH - 3, plot.y + plot.h + 26));
  g.textAlign = "left";
  g.textBaseline = "top";
  g.fillText("y", 6, Math.max(2, plot.y - 2));

  // Clip the trace and markers to the axes so off-axis parts stay hidden.
  g.save();
  g.beginPath();
  g.rect(plot.x, plot.y, plot.w, plot.h);
  g.clip();

  // Initial shape reference.
  if (opts.showReference && opts.initialNodes) {
    g.save();
    g.strokeStyle = "rgba(166,92,255,0.55)";
    g.lineWidth = 1.6;
    g.setLineDash([5, 5]);
    g.lineCap = "round";
    g.beginPath();
    for (let j = 0; j <= nSeg; j++) {
      const px = mapX(Number(opts.initialNodes[j * 2]));
      const py = mapY(Number(opts.initialNodes[j * 2 + 1]));
      if (j === 0) g.moveTo(px, py);
      else g.lineTo(px, py);
    }
    g.stroke();
    g.restore();
  }

  // Current filament.
  const x0 = mapX(Number(frame[0]));
  const y0 = mapY(Number(frame[1]));
  const x1 = mapX(Number(frame[nSeg * 2]));
  const y1 = mapY(Number(frame[nSeg * 2 + 1]));
  const grad = g.createLinearGradient(x0, y0, x1, y1);
  grad.addColorStop(0, opts.pending ? "#FF9E52" : "#FFB347");
  grad.addColorStop(1, opts.pending ? "rgba(255,122,26,0.72)" : "#FF7A1A");

  g.save();
  g.lineCap = "round";
  g.lineJoin = "round";
  g.strokeStyle = grad;
  g.lineWidth = 4.1;
  if (!opts.pending) {
    g.shadowColor = "rgba(255,122,26,0.55)";
    g.shadowBlur = 12;
  }
  g.beginPath();
  for (let j = 0; j <= nSeg; j++) {
    const px = mapX(Number(frame[j * 2]));
    const py = mapY(Number(frame[j * 2 + 1]));
    if (j === 0) g.moveTo(px, py);
    else g.lineTo(px, py);
  }
  g.stroke();
  g.restore();

  // Nodes, base clamp and tip marker.
  g.fillStyle = "rgba(255,179,71,0.75)";
  for (let j = 0; j <= nSeg; j++) {
    const px = mapX(Number(frame[j * 2]));
    const py = mapY(Number(frame[j * 2 + 1]));
    g.beginPath();
    g.arc(px, py, 1.7, 0, Math.PI * 2);
    g.fill();
  }
  g.fillStyle = "#F2F4F7";
  g.beginPath();
  g.arc(x0, y0, 3.4, 0, Math.PI * 2);
  g.fill();
  g.fillStyle = "#FF7A1A";
  g.strokeStyle = "#FFE0BD";
  g.lineWidth = 1.5;
  g.beginPath();
  g.arc(x1, y1, 5.2, 0, Math.PI * 2);
  g.fill();
  g.stroke();
  g.restore();
}

export class FlowDial {
  private readonly psi: number;

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly nowEl: HTMLElement,
    psi: number,
  ) {
    this.psi = psi;
  }

  private drawArrow(
    g: CanvasRenderingContext2D,
    cx: number,
    cy: number,
    angle: number,
    length: number,
    color: string,
    width: number,
  ): [number, number] {
    const ux = Math.cos(angle);
    const uy = -Math.sin(angle);
    const ex = cx + length * ux;
    const ey = cy + length * uy;
    g.strokeStyle = color;
    g.fillStyle = color;
    g.lineWidth = width;
    g.lineCap = "round";
    g.beginPath();
    g.moveTo(cx, cy);
    g.lineTo(ex, ey);
    g.stroke();
    const headLen = Math.min(11, 0.24 * Math.max(0, length));
    if (headLen >= 0.8) {
      const headAngle = (28 * Math.PI) / 180;
      const left = angle + Math.PI - headAngle;
      const right = angle + Math.PI + headAngle;
      g.beginPath();
      g.moveTo(ex, ey);
      g.lineTo(ex + headLen * Math.cos(left), ey - headLen * Math.sin(left));
      g.moveTo(ex, ey);
      g.lineTo(ex + headLen * Math.cos(right), ey - headLen * Math.sin(right));
      g.stroke();
    }
    return [ex, ey];
  }

  render(opts: {
    amplitude: number;
    w0: number;
    time: number;
    staticMode: boolean;
  }): void {
    const dpr = window.devicePixelRatio || 1;
    const rect = this.canvas.getBoundingClientRect();
    const cssW = Math.max(80, rect.width || 132);
    const cssH = Math.max(80, rect.height || 132);
    const W = Math.round(cssW * dpr);
    const H = Math.round(cssH * dpr);
    if (this.canvas.width !== W || this.canvas.height !== H) {
      this.canvas.width = W;
      this.canvas.height = H;
    }
    const g = this.canvas.getContext("2d");
    if (!g) return;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, cssW, cssH);

    const cx = cssW / 2;
    const cy = cssH / 2;
    const radius = Math.max(16, Math.min(cssW, cssH) / 2 - 23);

    g.strokeStyle = "#2B3038";
    g.lineWidth = 2;
    g.beginPath();
    g.arc(cx, cy, radius, 0, Math.PI * 2);
    g.stroke();

    g.strokeStyle = "#464D59";
    g.lineWidth = 3;
    g.beginPath();
    g.arc(cx, cy, radius, 0, Math.PI * 2);
    g.stroke();

    g.strokeStyle = "#B4BCC8";
    g.lineWidth = 1;
    for (const angle of [-Math.PI, -Math.PI / 2, 0, Math.PI / 2]) {
      const x1 = cx + (radius - 6) * Math.cos(angle);
      const y1 = cy - (radius - 6) * Math.sin(angle);
      const x2 = cx + (radius + 3) * Math.cos(angle);
      const y2 = cy - (radius + 3) * Math.sin(angle);
      g.beginPath();
      g.moveTo(x1, y1);
      g.lineTo(x2, y2);
      g.stroke();
    }

    const amplitude = Math.max(0, opts.amplitude);
    const hasFlow = amplitude > 1e-15;
    const component = (opts.staticMode || opts.w0 <= 0)
      ? amplitude
      : amplitude * Math.sin(opts.w0 * opts.time);

    if (opts.staticMode) {
      // Static equilibrium: show only the fixed flow direction (orange), and
      // only when a flow is actually imposed.
      if (hasFlow) {
        this.drawArrow(g, cx, cy, this.psi, radius * 0.82, "#FF7A1A", 3);
      }
    } else if (hasFlow && Math.abs(component) > 1e-15) {
      // Dynamic mode: show the instantaneous imposed flow (purple), including
      // its sign and amplitude; the fixed static orientation is omitted.
      const liveAngle = component >= 0 ? this.psi : this.psi + Math.PI;
      const scale = Math.max(0, Math.min(1, Math.abs(component) / amplitude));
      if (scale > 1e-4) {
        const [lx, ly] = this.drawArrow(
          g, cx, cy, liveAngle, radius * 0.98 * scale, "#A65CFF", 2.6,
        );
        g.fillStyle = "#A65CFF";
        g.beginPath();
        g.arc(lx, ly, Math.max(1.5, 4 * scale), 0, Math.PI * 2);
        g.fill();
      }
    }

    g.fillStyle = "#F2F4F7";
    g.beginPath();
    g.arc(cx, cy, 4, 0, Math.PI * 2);
    g.fill();

    // Cardinal labels.
    g.fillStyle = "#A2A9B4";
    g.font = "9px system-ui, -apple-system, 'Segoe UI', sans-serif";
    g.textAlign = "left";
    g.textBaseline = "middle";
    g.fillText("0", cx + radius + 4, cy);
    g.textAlign = "center";
    g.textBaseline = "bottom";
    g.fillText("+π/2", cx, cy - radius - 4);
    g.textBaseline = "top";
    g.fillText("-π/2", cx, cy + radius + 4);
    g.textAlign = "right";
    g.textBaseline = "middle";
    g.fillText("±π", cx - radius - 4, cy);

    if (amplitude <= 1e-15) {
      this.nowEl.textContent = "no flow";
    } else if (opts.staticMode || opts.w0 <= 0) {
      this.nowEl.textContent = "steady";
    } else {
      this.nowEl.textContent = component >= 0 ? "oscillating +" : "oscillating −";
    }
  }
}

function formatAxisValue(value: number): string {
  if (Math.abs(value) < 1e-12) return "0";
  const a = Math.abs(value);
  if (a >= 1e4 || a < 1e-3) {
    return value.toExponential(1).replace(/\.?0+e/, "e").replace("e+", "e");
  }
  return String(Number(value.toPrecision(3)));
}

export interface TipChartResult {
  effectiveScale: TipScale;
  fallback: boolean;
}

interface TipView {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
}

function computeTipBaseView(trace: TraceData, scale: TipScale): TipView {
  let minX: number;
  let maxX: number;
  if (trace.static) {
    minX = -1;
    maxX = 1;
  } else {
    minX = Infinity;
    maxX = -Infinity;
    for (const value of trace.time) {
      if (!Number.isFinite(value)) continue;
      minX = Math.min(minX, value);
      maxX = Math.max(maxX, value);
    }
    if (!Number.isFinite(minX) || !Number.isFinite(maxX)) {
      minX = 0;
      maxX = 1;
    } else if (minX === maxX) {
      minX -= 0.5;
      maxX += 0.5;
    }
  }

  let minY = Infinity;
  let maxY = -Infinity;
  const ys = trace.static ? [trace.tipY[0] ?? 0] : trace.tipY;
  for (const value of ys) {
    if (!Number.isFinite(value)) continue;
    minY = Math.min(minY, value);
    maxY = Math.max(maxY, value);
  }
  if (!Number.isFinite(minY) || !Number.isFinite(maxY)) {
    minY = 0;
    maxY = 1;
  }

  if (scale === "log") {
    const safeMin = Math.max(minY, 1e-300);
    const safeMax = Math.max(maxY, safeMin);
    const [lo, hi] = uPlot.rangeLog(safeMin, safeMax, 10, false);
    return {
      minX,
      maxX,
      minY: lo ?? safeMin / 10,
      maxY: hi ?? safeMax * 10,
    };
  }
  const [lo, hi] = uPlot.rangeNum(minY, maxY, 0.1, true);
  return {
    minX,
    maxX,
    minY: lo ?? minY - 0.5,
    maxY: hi ?? maxY + 0.5,
  };
}

interface TipDragState {
  pointerId: number;
  startX: number;
  startY: number;
  startView: TipView;
}

export class TipChart {
  private plot: uPlot | null = null;
  private currentScale: TipScale | null = null;
  private currentStatic: boolean | null = null;
  private currentXLabel: string | null = null;
  private observer: ResizeObserver;
  private baseView: TipView | null = null;
  private view: TipView | null = null;
  private interactionController: AbortController | null = null;
  private drag: TipDragState | null = null;

  constructor(
    private readonly host: HTMLElement,
    private readonly onViewChange: (modified: boolean) => void = () => undefined,
  ) {
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(this.host);
  }

  private resize(): void {
    if (!this.plot) return;
    const width = this.host.clientWidth;
    if (width > 0) {
      this.plot.setSize({ width, height: this.host.clientHeight || 240 });
      // Re-apply the tracked view after the resize commit.
      this.applyView();
    }
  }

  private emitViewChange(): void {
    const modified = !!this.view && !!this.baseView && !this.currentStatic
      && !boundsEqual(this.view, this.baseView);
    this.onViewChange(modified);
  }

  private applyView(): void {
    const plot = this.plot;
    const view = this.view;
    if (!plot || !view) return;
    plot.batch(() => {
      plot.setScale("x", { min: view.minX, max: view.maxX });
      plot.setScale("y", { min: view.minY, max: view.maxY });
    });
  }

  private applyData(xData: number[], yData: number[]): void {
    const plot = this.plot;
    const view = this.view;
    if (!plot || !view) return;
    plot.batch(() => {
      plot.setData([xData, yData] as uPlot.AlignedData);
      plot.setScale("x", { min: view.minX, max: view.maxX });
      plot.setScale("y", { min: view.minY, max: view.maxY });
    });
  }

  private attachInteractions(): void {
    const plot = this.plot;
    if (!plot || this.currentStatic) return;
    const controller = new AbortController();
    this.interactionController = controller;
    const { signal } = controller;

    plot.over.addEventListener("wheel", (event) => this.handleWheel(event), {
      passive: false,
      signal,
    });
    plot.over.addEventListener("pointerdown", (event) => this.handlePointerDown(event), { signal });
    plot.over.addEventListener("pointermove", (event) => this.handlePointerMove(event), { signal });
    plot.over.addEventListener("pointerup", (event) => this.handlePointerUp(event), { signal });
    plot.over.addEventListener("pointercancel", (event) => this.handlePointerUp(event), { signal });
    plot.over.addEventListener("lostpointercapture", (event) => this.handlePointerUp(event), { signal });
    plot.over.addEventListener("dblclick", (event) => {
      event.preventDefault();
      event.stopPropagation();
      this.resetView();
    }, { capture: true, signal });
  }

  private handleWheel(event: WheelEvent): void {
    if (!this.plot || !this.view || !this.baseView || this.currentStatic) return;
    event.preventDefault();
    const rect = this.plot.over.getBoundingClientRect();
    const width = rect.width || 1;
    const height = rect.height || 1;
    const fx = Math.max(0, Math.min(1, (event.clientX - rect.left) / width));
    const fy = Math.max(0, Math.min(1, (event.clientY - rect.top) / height));
    const factor = wheelZoomFactor(event.deltaY, event.deltaMode);
    const view = this.view;
    const base = this.baseView;

    const baseSpanX = Math.max(base.maxX - base.minX, 1e-12);
    const anchorX = view.minX + fx * (view.maxX - view.minX);
    const [minX, maxX] = scaleAxisAround(
      view.minX,
      view.maxX,
      anchorX,
      factor,
      Math.max(baseSpanX * 1e-4, 1e-12),
      Math.max(baseSpanX * 1e4, 1),
    );

    let minY: number;
    let maxY: number;
    if (this.currentScale === "log") {
      const lo = Math.log10(view.minY);
      const hi = Math.log10(view.maxY);
      const baseLo = Math.log10(base.minY);
      const baseHi = Math.log10(base.maxY);
      const baseSpan = Math.max(baseHi - baseLo, 1e-3);
      const anchor = lo + (1 - fy) * (hi - lo);
      const [rawLo, rawHi] = scaleAxisAround(
        lo,
        hi,
        anchor,
        factor,
        Math.max(baseSpan * 1e-4, 1e-4),
        Math.min(250, baseSpan * 100),
      );
      const clampedLo = Math.max(-250, Math.min(250, rawLo));
      const clampedHi = Math.max(clampedLo + 1e-6, Math.min(250, rawHi));
      minY = Math.pow(10, clampedLo);
      maxY = Math.pow(10, clampedHi);
    } else {
      const baseSpanY = Math.max(base.maxY - base.minY, 1e-12);
      const anchorY = view.minY + (1 - fy) * (view.maxY - view.minY);
      [minY, maxY] = scaleAxisAround(
        view.minY,
        view.maxY,
        anchorY,
        factor,
        Math.max(baseSpanY * 1e-4, 1e-12),
        Math.max(baseSpanY * 1e4, 1),
      );
    }

    this.view = { minX, maxX, minY, maxY };
    this.applyView();
    this.emitViewChange();
  }

  private handlePointerDown(event: PointerEvent): void {
    if (!this.plot || !this.view || !this.baseView || this.currentStatic) return;
    if (event.pointerType === "touch" || event.button !== 0) return;
    event.preventDefault();
    this.drag = {
      pointerId: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      startView: { ...this.view },
    };
    this.host.classList.add("is-dragging");
    try {
      this.plot.over.setPointerCapture(event.pointerId);
    } catch {
      // Pointer capture is best-effort; dragging still works while over the plot.
    }
  }

  private handlePointerMove(event: PointerEvent): void {
    const drag = this.drag;
    const plot = this.plot;
    if (!drag || !plot || !this.currentScale || event.pointerId !== drag.pointerId) return;
    event.preventDefault();
    const rect = plot.over.getBoundingClientRect();
    const width = rect.width || 1;
    const height = rect.height || 1;
    const fx = (event.clientX - drag.startX) / width;
    const fy = (event.clientY - drag.startY) / height;
    const start = drag.startView;
    const spanX = start.maxX - start.minX;
    const minX = start.minX - fx * spanX;
    const maxX = start.maxX - fx * spanX;

    let minY: number;
    let maxY: number;
    if (this.currentScale === "log") {
      const lo = Math.log10(start.minY);
      const hi = Math.log10(start.maxY);
      const span = Math.min(hi - lo, 250);
      const shifted = Math.max(-250, Math.min(250 - span, lo + fy * span));
      minY = Math.pow(10, shifted);
      maxY = Math.pow(10, shifted + span);
    } else {
      const spanY = start.maxY - start.minY;
      minY = start.minY + fy * spanY;
      maxY = start.maxY + fy * spanY;
    }

    this.view = { minX, maxX, minY, maxY };
    this.applyView();
    this.emitViewChange();
  }

  private handlePointerUp(event: PointerEvent): void {
    const drag = this.drag;
    if (!drag || event.pointerId !== drag.pointerId) return;
    this.drag = null;
    this.host.classList.remove("is-dragging");
    const over = this.plot?.over;
    if (over) {
      try {
        if (over.hasPointerCapture(event.pointerId)) {
          over.releasePointerCapture(event.pointerId);
        }
      } catch {
        // Ignore cleanup errors from pointer capture.
      }
    }
  }

  resetView(): void {
    if (!this.plot || !this.baseView || this.currentStatic) return;
    this.view = { ...this.baseView };
    this.applyView();
    this.emitViewChange();
  }

  destroy(): void {
    this.interactionController?.abort();
    this.interactionController = null;
    this.drag = null;
    this.plot?.destroy();
    this.plot = null;
    this.baseView = null;
    this.view = null;
    this.currentScale = null;
    this.currentStatic = null;
    this.currentXLabel = null;
    this.host.classList.remove("is-dragging", "is-static");
    this.host.innerHTML = "";
    this.onViewChange(false);
  }

  render(
    trace: TraceData,
    requestedScale: TipScale,
    xLabel = trace.static ? "Static equilibrium" : "Time t",
  ): TipChartResult {
    const canLog = trace.tipY.length > 0
      && trace.tipY.every((v) => Number.isFinite(v) && v > 0);
    const effectiveScale: TipScale = requestedScale === "log" && canLog ? "log" : "linear";
    const fallback = requestedScale === "log" && !canLog;

    if (
      this.plot
      && (
        this.currentScale !== effectiveScale
        || this.currentStatic !== trace.static
        || this.currentXLabel !== xLabel
      )
    ) {
      this.destroy();
    }

    const baseView = computeTipBaseView(trace, effectiveScale);
    this.baseView = baseView;
    this.view = { ...baseView };

    if (!this.plot) {
      const width = Math.max(260, this.host.clientWidth || 560);
      const height = Math.max(200, this.host.clientHeight || 240);
      const font = "11px system-ui, -apple-system, 'Segoe UI', sans-serif";
      const opts: uPlot.Options = {
        width,
        height,
        legend: { show: false },
        cursor: {
          show: true,
          drag: { x: false, y: false, setScale: false },
          points: { show: false },
        },
        scales: {
          x: {
            time: false,
            range: () => {
              const view = this.view;
              return view ? [view.minX, view.maxX] : [0, 1];
            },
          },
          y: {
            distr: effectiveScale === "log" ? 3 : 1,
            log: 10,
            range: () => {
              const view = this.view;
              return view ? [view.minY, view.maxY] : [0, 1];
            },
          },
        },
        axes: [
          {
            stroke: "#B4BCC8",
            font,
            labelFont: font,
            labelSize: 24,
            label: xLabel,
            grid: { stroke: "rgba(43,48,56,0.72)", width: 1 },
            ticks: { stroke: "#2B3038", width: 1 },
            values: trace.static ? () => [""] : undefined,
          },
          {
            stroke: "#B4BCC8",
            font,
            labelFont: font,
            labelSize: 24,
            label: "Tip height y_tip",
            grid: { stroke: "rgba(43,48,56,0.72)", width: 1 },
            ticks: { stroke: "#2B3038", width: 1 },
            values: (_u, splits) => splits.map((value) => (
              value == null ? "" : formatAxisValue(value)
            )),
          },
        ],
        series: [
          {},
          {
            label: "y_tip",
            stroke: "#FF7A1A",
            width: 2.5,
            points: {
              show: trace.static,
              size: 9,
              width: 0,
              fill: "#FF7A1A",
              stroke: "#FF7A1A",
            },
          },
        ],
      };
      this.plot = new uPlot(opts, [[], []], this.host);
      this.currentScale = effectiveScale;
      this.currentStatic = trace.static;
      this.currentXLabel = xLabel;
      this.host.classList.toggle("is-static", trace.static);
      this.attachInteractions();
    }

    const xData = trace.static ? [0] : trace.time;
    const yData = trace.static ? [trace.tipY[0] ?? 0] : trace.tipY;
    this.applyData(xData, yData);
    this.emitViewChange();
    return { effectiveScale, fallback };
  }
}

export function traceFromResult(result: {
  time: ArrayLike<number>;
  nodes: ArrayLike<number>;
  tip: ArrayLike<number>;
  nT: number;
  nNodes: number;
  static: boolean;
  elapsed_s?: number;
}): TraceData {
  const time = Array.from(result.time, Number);
  const tipY: number[] = [];
  for (let i = 0; i < result.nT; i++) tipY.push(Number(result.tip[i * 2 + 1] ?? 0));
  return {
    time,
    nodes: result.nodes,
    nT: result.nT,
    nNodes: result.nNodes,
    tipY,
    static: result.static,
    elapsed_s: result.elapsed_s,
  };
}

export function traceFromPreset(result: {
  time: number[];
  nodes: number[];
  nodesShape: number[];
  tipY: number[];
  static: boolean;
}): TraceData {
  return {
    time: result.time,
    nodes: result.nodes,
    nT: result.nodesShape[0],
    nNodes: result.nodesShape[1],
    tipY: result.tipY,
    static: result.static,
  };
}
