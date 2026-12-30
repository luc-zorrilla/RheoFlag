import uPlot from "uplot";
import type { WorldBounds } from "./charts";

export interface LineSeries {
  label: string;
  color: string;
  values: Array<number | null>;
}

export interface LineChartSpec {
  x: number[];
  series: LineSeries[];
  xLabel: string;
  yLabel: string;
  logY?: boolean;
}

function formatAxisTick(value: number): string {
  if (!Number.isFinite(value)) return "";
  if (Math.abs(value) < 1e-12) return "0";
  const a = Math.abs(value);
  if (a >= 1e4 || a < 1e-3) {
    return value.toExponential(1).replace(/\.?0+e/, "e").replace("e+", "e");
  }
  return String(Number(value.toPrecision(3)));
}

/** Compact uPlot line chart reused by the inference-steps view. */
export class InverseLineChart {
  private plot: uPlot | null = null;
  private spec: LineChartSpec | null = null;
  private observer: ResizeObserver;
  private lastWidth = 0;

  constructor(private readonly host: HTMLElement) {
    this.observer = new ResizeObserver(() => {
      const width = Math.round(this.host.clientWidth);
      if (this.spec && width > 0 && Math.abs(width - this.lastWidth) > 1) {
        this.render(this.spec);
      }
    });
    this.observer.observe(this.host);
  }

  private destroyPlot(): void {
    this.plot?.destroy();
    this.plot = null;
    this.host.innerHTML = "";
  }

  render(spec: LineChartSpec): void {
    this.spec = spec;
    this.destroyPlot();
    const width = Math.max(260, Math.round(this.host.clientWidth || 420));
    const height = Math.max(190, Math.round(this.host.clientHeight || 220));
    this.lastWidth = width;
    const font = "11px system-ui, -apple-system, 'Segoe UI', sans-serif";

    const finitePositive = spec.series.every((s) =>
      s.values.every((v) => v == null || !Number.isFinite(v) || v > 0),
    );
    let minValue = Infinity;
    let maxValue = -Infinity;
    for (const s of spec.series) {
      for (const v of s.values) {
        if (v != null && Number.isFinite(v) && v > 0) {
          if (v < minValue) minValue = v;
          if (v > maxValue) maxValue = v;
        }
      }
    }
    // Use a log axis only when values span at least two decades; otherwise a
    // linear axis gives clearer ticks (e.g. a parameter varying around 1-6).
    const useLog =
      !!spec.logY &&
      finitePositive &&
      minValue > 0 &&
      maxValue / minValue >= 100;
    // Transform log data explicitly so uPlot uses its linear scale. Its
    // built-in log splits can generate millions of ticks for wide ranges
    // (e.g. loss dropping from 6 to 1e-23), freezing the page.
    const transformValue = (value: number | null | undefined): number | null => {
      if (value == null || !Number.isFinite(value)) return null;
      if (!useLog) return value;
      return value > 0 ? Math.log10(value) : null;
    };

    const data: uPlot.AlignedData = [
      spec.x,
      ...spec.series.map((s) => s.values.map(transformValue)),
    ];
    const formatLogTick = (value: number): string => {
      if (!Number.isFinite(value)) return "";
      const original = Math.pow(10, value);
      if (!Number.isFinite(original) || original <= 0) return "";
      if (original >= 1e4 || original < 1e-3) {
        return original.toExponential(1).replace(/\.?0+e/, "e").replace("e+", "e");
      }
      return String(Number(original.toPrecision(3)));
    };
    const formatYTick = (value: number): string => {
      if (value == null || !Number.isFinite(value)) return "";
      return useLog ? formatLogTick(value) : formatAxisTick(value);
    };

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
        x: { time: false },
        y: { distr: 1 },
      },
      axes: [
        {
          stroke: "#B4BCC8",
          font,
          labelFont: font,
          labelSize: 22,
          label: spec.xLabel,
          grid: { stroke: "rgba(43,48,56,0.62)", width: 1 },
          ticks: { stroke: "#2B3038", width: 1 },
          values: (_u, splits) => splits.map((value) => (
            value == null ? "" : formatAxisTick(value)
          )),
        },
        {
          stroke: "#B4BCC8",
          font,
          labelFont: font,
          labelSize: 22,
          label: spec.yLabel,
          grid: { stroke: "rgba(43,48,56,0.62)", width: 1 },
          ticks: { stroke: "#2B3038", width: 1 },
          values: (_u, splits) => splits.map((value) => formatYTick(value)),
        },
      ],
      series: [
        {},
        ...spec.series.map((s) => ({
          label: s.label,
          stroke: s.color,
          width: 2,
          spanGaps: false,
          points: {
            show: true,
            size: 4,
            width: 0,
            fill: s.color,
            stroke: s.color,
          },
        })),
      ],
    };
    this.plot = new uPlot(opts, data, this.host);
  }

  destroy(): void {
    this.spec = null;
    this.observer.disconnect();
    this.destroyPlot();
  }
}

export function combinedNodeBounds(nodesList: ArrayLike<number>[]): WorldBounds {
  let minX = 0;
  let maxX = 0;
  let minY = 0;
  let maxY = 0;
  for (const nodes of nodesList) {
    for (let i = 0; i + 1 < nodes.length; i += 2) {
      const x = Number(nodes[i]);
      const y = Number(nodes[i + 1]);
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      minX = Math.min(minX, x);
      maxX = Math.max(maxX, x);
      minY = Math.min(minY, y);
      maxY = Math.max(maxY, y);
    }
  }
  const spanX = maxX - minX;
  const spanY = maxY - minY;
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

export interface ComparisonFrame {
  nodes: ArrayLike<number>;
  color: string;
  width: number;
  dashed?: boolean;
  /** Optional wider translucent under-stroke (e.g. inferred error band). */
  bandWidth?: number;
  bandAlpha?: number;
  alpha?: number;
  nodeRadius?: number;
  glow?: boolean;
  name: string;
}

function niceStep(span: number, target = 5): number {
  const rough = Math.max(span, 1e-12) / target;
  const pow = Math.pow(10, Math.floor(Math.log10(rough)));
  const n = rough / pow;
  const factor = n < 1.5 ? 1 : n < 3 ? 2 : n < 7 ? 5 : 10;
  return factor * pow;
}

function tickLabel(value: number, step: number): string {
  if (Math.abs(value) < 1e-12) return "0";
  const abs = Math.abs(value);
  if (abs >= 1e4 || abs < 1e-3) {
    return value.toExponential(1).replace(/\.?0+e/, "e").replace("e+", "e");
  }
  const decimals = Math.max(0, Math.min(4, -Math.floor(Math.log10(step))));
  return Number(value.toFixed(decimals)).toString();
}

/** Draw truth / initial / inferred filament frames on shared axes. */
export function drawComparisonFilaments(
  canvas: HTMLCanvasElement,
  frames: ComparisonFrame[],
  nSeg: number,
  bounds: WorldBounds,
): void {
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(260, rect.width || 620);
  const cssH = Math.max(260, rect.height || 390);
  const dpr = window.devicePixelRatio || 1;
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

  const plot = {
    x: 56,
    y: 14,
    w: Math.max(40, cssW - 56 - 18),
    h: Math.max(40, cssH - 14 - 34),
  };
  const worldW = Math.max(bounds.maxX - bounds.minX, 1e-12);
  const worldH = Math.max(bounds.maxY - bounds.minY, 1e-12);
  const sx = plot.w / worldW;
  const sy = plot.h / worldH;
  const mapX = (v: number) => plot.x + (v - bounds.minX) * sx;
  const mapY = (v: number) => plot.y + plot.h - (v - bounds.minY) * sy;

  const axisStroke = "rgba(70,77,89,0.85)";
  g.strokeStyle = axisStroke;
  g.lineWidth = 1;
  g.beginPath();
  g.moveTo(plot.x + 0.5, plot.y);
  g.lineTo(plot.x + 0.5, plot.y + plot.h + 0.5);
  g.lineTo(plot.x + plot.w, plot.y + plot.h + 0.5);
  g.stroke();

  g.fillStyle = "#8E97A6";
  g.font = "10px system-ui, -apple-system, 'Segoe UI', sans-serif";
  const stepX = niceStep(bounds.maxX - bounds.minX, Math.max(2, Math.round(plot.w / 88)));
  const startX = Math.ceil(bounds.minX / stepX) * stepX;
  for (let x = startX; x <= bounds.maxX + stepX * 0.001; x += stepX) {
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
      g.fillText(tickLabel(x, stepX), px, plot.y + plot.h + 7);
    }
  }
  const stepY = niceStep(bounds.maxY - bounds.minY, Math.max(2, Math.round(plot.h / 68)));
  const startY = Math.ceil(bounds.minY / stepY) * stepY;
  for (let y = startY; y <= bounds.maxY + stepY * 0.001; y += stepY) {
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
      g.fillText(tickLabel(y, stepY), plot.x - 8, py);
    }
  }
  g.fillStyle = "#8E97A6";
  g.textAlign = "right";
  g.textBaseline = "bottom";
  g.fillText("x", Math.min(cssW - 4, plot.x + plot.w), Math.min(cssH - 3, plot.y + plot.h + 26));
  g.textAlign = "left";
  g.textBaseline = "top";
  g.fillText("y", 6, Math.max(2, plot.y - 2));

  g.save();
  g.beginPath();
  g.rect(plot.x, plot.y, plot.w, plot.h);
  g.clip();

  const tracePath = (frame: ComparisonFrame): void => {
    g.beginPath();
    for (let j = 0; j <= nSeg; j++) {
      const px = mapX(Number(frame.nodes[j * 2]));
      const py = mapY(Number(frame.nodes[j * 2 + 1]));
      if (j === 0) g.moveTo(px, py);
      else g.lineTo(px, py);
    }
  };

  for (const frame of frames) {
    g.save();
    g.strokeStyle = frame.color;
    g.lineCap = "round";
    g.lineJoin = "round";
    if (frame.bandWidth) {
      // Wide soft under-stroke used as an error band; the crisp trace and
      // later frames (such as truth) stay readable on top of it.
      g.save();
      g.globalAlpha = frame.bandAlpha ?? 0.3;
      g.lineWidth = frame.bandWidth;
      if (frame.glow) {
        g.shadowColor = frame.color;
        g.shadowBlur = 10;
      }
      tracePath(frame);
      g.stroke();
      g.restore();
    }
    g.globalAlpha = frame.alpha ?? 1;
    g.lineWidth = frame.width;
    if (frame.dashed) g.setLineDash([4, 5]);
    if (frame.glow && !frame.bandWidth) {
      g.shadowColor = frame.color;
      g.shadowBlur = 10;
    }
    tracePath(frame);
    g.stroke();
    g.restore();
  }

  // Node markers and base anchor. Markers follow the same frame order, so a
  // final truth frame keeps its cyan nodes visible over the inferred trace.
  for (const frame of frames) {
    if (frame.nodeRadius === 0) continue;
    g.save();
    g.globalAlpha = frame.alpha ?? 1;
    g.fillStyle = frame.color;
    const radius = frame.nodeRadius ?? 1.4;
    for (let j = 0; j <= nSeg; j++) {
      const px = mapX(Number(frame.nodes[j * 2]));
      const py = mapY(Number(frame.nodes[j * 2 + 1]));
      g.beginPath();
      g.arc(px, py, radius, 0, Math.PI * 2);
      g.fill();
    }
    g.restore();
  }
  g.fillStyle = "#F2F4F7";
  g.beginPath();
  g.arc(mapX(0), mapY(0), 3.4, 0, Math.PI * 2);
  g.fill();
  g.restore();
}
