// A line chart over the time of the day, with a time cursor.

import { element, number, svg, timeOfTick } from "./format.js";

const LEFT = 46;
const TOP = 8;
const MINUTES = [1, 2, 5, 10, 15, 30, 60, 120, 180, 240, 360, 720];

/** Round steps for a scale: about `count` lines between low and high. */
function niceScale(low, high, count) {
  const span = high - low || 1;
  const power = 10 ** Math.floor(Math.log10(span / count));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => span / s <= count) ?? 10 * power;
  return { step, low: Math.floor(low / step + 1e-9) * step, high: Math.ceil(high / step - 1e-9) * step };
}

export class LineChart {
  /** onHover(tick or null) is called when the pointer moves. onPick(tick) on a click. */
  constructor({ label, height = 120, onHover = null, onPick = null, timeAxis = true }) {
    this.height = height;
    this.timeAxis = timeAxis;
    this.plot = svg("svg", { class: "plot", height: height + (timeAxis ? 20 : 2), role: "img", "aria-label": label });
    this.root = element("div", { class: "line-chart" }, this.plot);
    if (onHover) {
      this.root.addEventListener("pointermove", (event) => onHover(this.tickAt(event)));
      this.root.addEventListener("pointerleave", () => onHover(null));
    }
    if (onPick) this.root.addEventListener("click", (event) => onPick(this.tickAt(event)));
  }

  tickAt(event) {
    const x = event.clientX - this.plot.getBoundingClientRect().left - LEFT;
    return Math.min(Math.max(this.from + (x / this.inner) * (this.to - this.from), this.from), this.to);
  }

  /**
   * series: [{ points: [[tick, value or null]], style, step }], drawn in this order.
   * lines: about how many horizontal lines. 0 = only the limit, for a very small chart.
   * limit: { value, text }. low, high: part of the scale that is always visible.
   * marks: [{ tick, text, before }] = vertical lines, with the text after or before the line. cursor: tick or null.
   */
  draw({ series, from, to, secondsPerTick, low = Infinity, high = -Infinity, limit = null, marks = [], cursor = null, lines = 4, decimals = null }) {
    const width = this.plot.clientWidth;
    if (!width) return; // the page is not visible
    Object.assign(this, { from, to, inner: width - LEFT - 8 });
    const values = series.flatMap((s) => s.points.map(([, value]) => value)).filter((value) => value !== null);
    if (limit) values.push(limit.value);
    const range = { low: Math.min(low, ...values), high: Math.max(high, ...values) };
    const scale = lines ? niceScale(range.low, range.high, lines) : range;
    const x = (tick) => LEFT + (this.inner * (tick - from)) / (to - from || 1);
    const y = (value) => TOP + ((this.height - TOP - 1) * (scale.high - value)) / (scale.high - scale.low);

    const nodes = [];
    const axisText = (value, text) => svg("text", { x: LEFT - 7, y: y(value) + 4, "text-anchor": "end" }, text);
    const digits = decimals ?? Math.max(0, -Math.floor(Math.log10(scale.step) + 1e-9) + (scale.step?.toString().includes("25") ? 1 : 0));
    for (let value = scale.low; lines && value <= scale.high + scale.step / 2; value += scale.step) {
      nodes.push(
        svg("line", { class: value === scale.low ? "base" : "grid", x1: LEFT, x2: width - 8, y1: y(value), y2: y(value) }),
        axisText(value, number(Math.abs(value) < 1e-9 ? 0 : value, digits)));
    }
    if (this.timeAxis) nodes.push(...this.hours(x, secondsPerTick));
    for (const mark of marks) {
      if (mark.tick < from || mark.tick > to) continue;
      nodes.push(svg("line", { class: "mark", x1: x(mark.tick), x2: x(mark.tick), y1: 0, y2: this.height }));
      if (mark.text) nodes.push(svg("text", {
        class: "mark-text", x: x(mark.tick) + (mark.before ? -4 : 4), y: 9, "text-anchor": mark.before ? "end" : null,
      }, mark.text));
    }
    for (const { points, style, step } of series) {
      nodes.push(svg("path", { class: `line ${style}`, d: path(points, x, y, step) }));
    }
    if (limit) {
      nodes.push(
        svg("line", { class: "limit", x1: LEFT, x2: width - 8, y1: y(limit.value), y2: y(limit.value) }),
        lines ? svg("text", { class: "over-line", x: LEFT + 4, y: y(limit.value) - 5 }, limit.text) : axisText(limit.value, number(limit.value)));
    }
    if (cursor !== null && cursor >= from && cursor <= to) {
      nodes.push(svg("line", { class: "cursor-line", x1: x(cursor), x2: x(cursor), y1: 0, y2: this.height }));
    }
    this.plot.replaceChildren(...nodes);
  }

  hours(x, secondsPerTick) {
    const minutes = ((this.to - this.from) * secondsPerTick) / 60;
    const step = MINUTES.find((m) => (this.inner * m) / minutes >= 62) ?? 720;
    const ticks = (step * 60) / secondsPerTick;
    const nodes = [];
    for (let tick = Math.ceil(this.from / ticks) * ticks; tick <= this.to; tick += ticks) {
      const near = x(tick) > LEFT + this.inner - 14;
      nodes.push(
        svg("line", { class: "base", x1: x(tick), x2: x(tick), y1: this.height - 1, y2: this.height + 3 }),
        svg("text", { x: near ? x(tick) + 8 : x(tick), y: this.height + 16, "text-anchor": near ? "end" : "middle" },
          timeOfTick(tick, secondsPerTick)));
    }
    return nodes;
  }
}

/** A line with a gap where the value does not exist. step = constant until the next point. */
function path(points, x, y, step) {
  let d = "";
  let open = false;
  for (const [tick, value] of points) {
    if (value === null) {
      if (open && step) d += `H${x(tick).toFixed(1)}`;
      open = false;
      continue;
    }
    if (!open) d += `M${x(tick).toFixed(1)} ${y(value).toFixed(1)}`;
    else d += step ? `H${x(tick).toFixed(1)}V${y(value).toFixed(1)}` : `L${x(tick).toFixed(1)} ${y(value).toFixed(1)}`;
    open = true;
  }
  return d;
}
