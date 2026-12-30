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

const PAD_LEFT = 48;
const PAD_RIGHT = 18;
const PAD_TOP = 14;
const PAD_BOTTOM = 32;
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

  // Axis tick labels (no grid lines).
  g.fillStyle = "#8E97A6";
  g.font = "10px system-ui, -apple-system, 'Segoe UI', sans-serif";

  const stepX = niceStep(visMaxX - visMinX, Math.max(2, Math.round(plot.w / 88)));
  const startX = Math.ceil(visMinX / stepX) * stepX;
  for (let x = startX; x <= visMaxX + stepX * 0.001; x += stepX) {
    const px = mapX(x);
    if (px < plot.x - 0.5 || px > plot.x + plot.w + 0.5) continue;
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
  g.fillText("x", Math.min(cssW - 4, plot.x + plot.w), Math.min(cssH - 3, plot.y + plot.h + 24));
  g.textAlign = "left";
  g.textBaseline = "top";
  g.fillText("y", 6, Math.max(2, plot.y - 2));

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

export class TipChart {
  private plot: uPlot | null = null;
  private currentScale: TipScale | null = null;
  private currentStatic: boolean | null = null;
  private observer: ResizeObserver;

  constructor(private readonly host: HTMLElement) {
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(this.host);
  }

  private resize(): void {
    if (!this.plot) return;
    const width = this.host.clientWidth;
    if (width > 0) {
      this.plot.setSize({ width, height: this.host.clientHeight || 240 });
    }
  }

  destroy(): void {
    this.plot?.destroy();
    this.plot = null;
    this.currentScale = null;
    this.currentStatic = null;
    this.host.innerHTML = "";
  }

  render(trace: TraceData, requestedScale: TipScale): TipChartResult {
    const canLog = trace.tipY.length > 0
      && trace.tipY.every((v) => Number.isFinite(v) && v > 0);
    const effectiveScale: TipScale = requestedScale === "log" && canLog ? "log" : "linear";
    const fallback = requestedScale === "log" && !canLog;

    if (this.plot && (this.currentScale !== effectiveScale || this.currentStatic !== trace.static)) {
      this.destroy();
    }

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
            range: (_u, min, max) => {
              if (trace.static) return [-1, 1];
              if (!Number.isFinite(min) || !Number.isFinite(max)) return [0, 1];
              if (min === max) return [min - 0.5, max + 0.5];
              return [min, max];
            },
          },
          y: {
            auto: true,
            distr: effectiveScale === "log" ? 3 : 1,
            log: 10,
          },
        },
        axes: [
          {
            stroke: "#B4BCC8",
            font,
            labelFont: font,
            labelSize: 24,
            label: trace.static ? "Static equilibrium" : "Time t (s)",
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
            values: (_u, splits) => splits.map(formatAxisValue),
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
    }

    const xData = trace.static ? [0] : trace.time;
    const yData = trace.static ? [trace.tipY[0] ?? 0] : trace.tipY;
    this.plot.setData([xData, yData] as uPlot.AlignedData);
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
