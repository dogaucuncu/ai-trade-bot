// Small dependency-free SVG charts for the dashboard.
// Replaces Chart.js + Lightweight Charts from CDNs: no third-party requests,
// works under a strict CSP, and colours come from the CSS tokens.

const NS = "http://www.w3.org/2000/svg";

function el(name, attrs = {}, parent) {
  const n = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (parent) parent.appendChild(n);
  return n;
}

function niceTicks(min, max, count = 5) {
  if (!isFinite(min) || !isFinite(max)) return [];
  if (min === max) { const d = Math.abs(min) * 0.01 || 1; min -= d; max += d; }
  const span = max - min;
  const step0 = span / count;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0) || step0;
  const out = [];
  for (let v = Math.ceil(min / step) * step; v <= max + 1e-12; v += step) out.push(v);
  return out;
}

export function formatPrice(v) {
  if (!isFinite(v)) return "–";
  const a = Math.abs(v);
  const digits = a >= 1000 ? 0 : a >= 100 ? 2 : a >= 1 ? 3 : a >= 0.01 ? 5 : 7;
  return v.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

class BaseChart {
  constructor(container, { label = "Chart" } = {}) {
    this.container = container;
    this.svg = el("svg", { role: "img", "aria-label": label });
    container.appendChild(this.svg);
    this.tip = document.createElement("div");
    this.tip.className = "chart-tip";
    this.tip.setAttribute("aria-hidden", "true");
    container.appendChild(this.tip);
    this.empty = document.createElement("div");
    this.empty.className = "chart-empty";
    this.empty.hidden = true;
    container.appendChild(this.empty);
    this.pad = { t: 12, r: 64, b: 26, l: 8 };
    new ResizeObserver(() => this.render()).observe(container);
    this.svg.addEventListener("pointermove", (e) => this.hover(e));
    this.svg.addEventListener("pointerleave", () => this.unhover());
  }
  size() {
    const r = this.container.getBoundingClientRect();
    return { w: Math.max(200, r.width), h: Math.max(140, r.height) };
  }
  showEmpty(text) {
    this.svg.replaceChildren();
    this.empty.textContent = text;
    this.empty.hidden = false;
  }
  axisY(g, min, max, y, w, fmt) {
    const grid = el("g", { class: "grid" }, g);
    const axis = el("g", { class: "axis" }, g);
    for (const v of niceTicks(min, max, 5)) {
      const yy = y(v);
      el("line", { x1: this.pad.l, x2: w - this.pad.r, y1: yy, y2: yy }, grid);
      const t = el("text", { x: w - this.pad.r + 8, y: yy + 4 }, axis);
      t.textContent = fmt(v);
    }
  }
  axisX(g, times, x, h) {
    const axis = el("g", { class: "axis" }, g);
    const n = times.length;
    if (!n) return;
    const span = times[n - 1] - times[0];
    const opts = span > 3 * 86400 ? { month: "short", day: "numeric" } : { hour: "2-digit", minute: "2-digit", hour12: false };
    const count = Math.min(6, n);
    for (let k = 0; k < count; k++) {
      const i = Math.round((k / Math.max(1, count - 1)) * (n - 1));
      const t = el("text", { x: x(i), y: h - 6, "text-anchor": "middle" }, axis);
      t.textContent = new Date(times[i] * 1000).toLocaleString(undefined, opts);
    }
  }
  placeTip(px, py, html) {
    this.tip.innerHTML = html;
    this.tip.style.left = `${px}px`;
    this.tip.style.top = `${py}px`;
    this.tip.dataset.show = "true";
  }
  unhover() {
    this.tip.dataset.show = "false";
    this.svg.querySelector(".cross")?.remove();
  }
  crosshair(xp, yp, w, h) {
    this.svg.querySelector(".cross")?.remove();
    const g = el("g", { class: "cross" }, this.svg);
    el("line", { x1: xp, x2: xp, y1: this.pad.t, y2: h - this.pad.b }, g);
    el("line", { x1: this.pad.l, x2: w - this.pad.r, y1: yp, y2: yp }, g);
  }
}

export class CandleChart extends BaseChart {
  setData(bars) {
    this.bars = bars || [];
    this.render();
  }
  render() {
    const bars = this.bars || [];
    if (!bars.length) return this.showEmpty(this.emptyText || "No market data yet");
    this.empty.hidden = true;
    const { w, h } = this.size();
    this.svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    this.svg.replaceChildren();
    const lo = Math.min(...bars.map((b) => b.low));
    const hi = Math.max(...bars.map((b) => b.high));
    const pad = (hi - lo) * 0.06 || hi * 0.01;
    const min = lo - pad, max = hi + pad;
    const iw = w - this.pad.l - this.pad.r;
    const ih = h - this.pad.t - this.pad.b;
    const step = iw / bars.length;
    const x = (i) => this.pad.l + step * (i + 0.5);
    const y = (v) => this.pad.t + (1 - (v - min) / (max - min)) * ih;
    this.geo = { x, y, step, min, max, w, h };
    const g = el("g", {}, this.svg);
    this.axisY(g, min, max, y, w, formatPrice);
    this.axisX(g, bars.map((b) => b.time), x, h);
    const body = Math.max(1, Math.min(10, step * 0.62));
    const series = el("g", {}, this.svg);
    bars.forEach((b, i) => {
      const cls = b.close >= b.open ? "up" : "down";
      el("line", { class: `wick ${cls}`, x1: x(i), x2: x(i), y1: y(b.high), y2: y(b.low) }, series);
      const top = y(Math.max(b.open, b.close));
      const hgt = Math.max(1, Math.abs(y(b.open) - y(b.close)));
      el("rect", { class: cls, x: x(i) - body / 2, y: top, width: body, height: hgt, rx: Math.min(2, body / 4) }, series);
    });
    // Live price line on the right axis.
    const last = bars[bars.length - 1];
    el("line", { class: "baseline", x1: this.pad.l, x2: w - this.pad.r, y1: y(last.close), y2: y(last.close) }, this.svg);
  }
  hover(e) {
    if (!this.bars?.length || !this.geo) return;
    const r = this.svg.getBoundingClientRect();
    const px = e.clientX - r.left;
    const { step, x, y, w, h } = this.geo;
    const i = Math.max(0, Math.min(this.bars.length - 1, Math.floor((px - this.pad.l) / step)));
    const b = this.bars[i];
    this.crosshair(x(i), y(b.close), w, h);
    const t = new Date(b.time * 1000).toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false });
    const chg = ((b.close - b.open) / b.open) * 100;
    this.placeTip(x(i), y(b.high), `<strong>${t}</strong><br>O ${formatPrice(b.open)} · H ${formatPrice(b.high)}<br>L ${formatPrice(b.low)} · C ${formatPrice(b.close)} <span class="${chg >= 0 ? "gain" : "loss"}">${chg >= 0 ? "+" : ""}${chg.toFixed(2)}%</span>`);
  }
}

export class AreaChart extends BaseChart {
  setData(points, baseline) {
    this.points = points || [];
    this.baselineValue = baseline;
    this.render();
  }
  render() {
    const pts = this.points || [];
    if (pts.length < 2) return this.showEmpty(this.emptyText || "The equity curve appears once the bot has run for a few minutes.");
    this.empty.hidden = true;
    const { w, h } = this.size();
    this.svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    this.svg.replaceChildren();
    const vals = pts.map((p) => p.value);
    if (isFinite(this.baselineValue)) vals.push(this.baselineValue);
    let min = Math.min(...vals), max = Math.max(...vals);
    const pad = (max - min) * 0.12 || Math.abs(max) * 0.002 || 1;
    min -= pad; max += pad;
    const iw = w - this.pad.l - this.pad.r;
    const ih = h - this.pad.t - this.pad.b;
    const x = (i) => this.pad.l + (i / (pts.length - 1)) * iw;
    const y = (v) => this.pad.t + (1 - (v - min) / (max - min)) * ih;
    this.geo = { x, y, w, h };
    const defs = el("defs", {}, this.svg);
    const lg = el("linearGradient", { id: "areaFill", x1: 0, x2: 0, y1: 0, y2: 1 }, defs);
    // CSS variables only resolve in style, not in presentation attributes.
    el("stop", { offset: "0%", style: "stop-color: var(--accent); stop-opacity: .28" }, lg);
    el("stop", { offset: "100%", style: "stop-color: var(--accent); stop-opacity: 0" }, lg);
    const g = el("g", {}, this.svg);
    this.axisY(g, min, max, y, w, (v) => "$" + v.toLocaleString("en-US", { maximumFractionDigits: 0 }));
    this.axisX(g, pts.map((p) => p.time), x, h);
    if (isFinite(this.baselineValue)) {
      el("line", { class: "baseline", x1: this.pad.l, x2: w - this.pad.r, y1: y(this.baselineValue), y2: y(this.baselineValue) }, this.svg);
    }
    let d = "";
    pts.forEach((p, i) => { d += `${i ? "L" : "M"}${x(i).toFixed(1)},${y(p.value).toFixed(1)}`; });
    el("path", { class: "area", d: `${d}L${x(pts.length - 1)},${h - this.pad.b}L${x(0)},${h - this.pad.b}Z` }, this.svg);
    el("path", { class: "line", d }, this.svg);
  }
  hover(e) {
    if (!this.points?.length || !this.geo) return;
    const r = this.svg.getBoundingClientRect();
    const px = e.clientX - r.left;
    const { x, y, w, h } = this.geo;
    const n = this.points.length;
    const i = Math.max(0, Math.min(n - 1, Math.round(((px - this.pad.l) / (w - this.pad.l - this.pad.r)) * (n - 1))));
    const p = this.points[i];
    this.crosshair(x(i), y(p.value), w, h);
    const t = new Date(p.time * 1000).toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false });
    this.placeTip(x(i), y(p.value), `<strong>$${p.value.toFixed(2)}</strong><br>${t}`);
  }
}
