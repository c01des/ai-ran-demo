// Three charts on one time axis: power, PRB load, sleep modes.
// One cursor crosses them. The column on the right gives the values at the cursor.

import { element, kilowatt, number, svg, timeOfTick } from "./format.js";

const POWER_HEIGHT = 126;
const PRB_HEIGHT = 104;
const BAR_HEIGHT = 16;
const ROW_HEIGHT = 22;

export class DayChart {
  /** onPin(index) is called when the reader chooses a time. index = number of the interval. */
  constructor(config, { onPin, onSelectGnb }) {
    this.config = config;
    this.onPin = onPin;
    this.hovered = null; // index of the interval under the pointer
    this.build(onSelectGnb);
  }

  // -------------------------------------------------------------- elements

  build(onSelectGnb) {
    const { config } = this;
    this.power = svg("svg", { class: "plot", height: POWER_HEIGHT, role: "img",
      "aria-label": "Power of the network and of its twin over the day" });
    this.prb = svg("svg", { class: "plot", height: PRB_HEIGHT, role: "img",
      "aria-label": "PRB load of each gNB over the day" });
    this.hours = svg("svg", { class: "plot hours", "aria-hidden": "true" });
    this.readoutTime = element("p", { class: "readout head" });
    this.powerReadout = element("div", { class: "readout" });
    this.prbReadout = element("div", { class: "readout" });
    this.chosenKey = element("span", { class: "key chosen" });

    this.rows = config.gnbs.map((gnb) => ({
      id: gnb.id,
      button: element("button", { type: "button", class: "row-name", onclick: () => onSelectGnb(gnb.id) }, `gNB ${gnb.id}`),
      bar: svg("svg", { class: "plot bar", role: "img", "aria-label": `Sleep modes of gNB ${gnb.id} over the day` }),
      mode: element("div", { class: "readout row-mode" }),
    }));

    this.cursor = element("div", { class: "cursor" }, element("span"));
    this.pointerArea = element("div", {
      class: "pointer-area", tabindex: 0, role: "slider", "aria-label": "Time of the decision",
      onpointermove: (event) => this.hover(this.indexAt(event)),
      onpointerleave: () => this.hover(null),
      onclick: (event) => this.onPin(this.indexAt(event)),
      onkeydown: (event) => this.moveByKey(event),
    });

    const modeKeys = [...config.modes, { id: "failed", name: "Failed" }].map((mode) =>
      element("span", { class: `mode ${mode.id}` },
        mode.power_w ? `${mode.name}, ${number(mode.power_w)} W` : mode.name));

    const title = (text, ...keys) => element("div", { class: "title" }, element("h2", {}, text), ...keys);
    this.root = element("section", { class: "block day", "aria-label": "The day" },
      title("Power of the 6 gNBs, kW, mean of 5 min",
        element("span", { class: "key" }, "This network"),
        element("span", { class: "key twin" }, "Twin, no gNB asleep"),
        element("span", { class: "key area" }, "Saved")),
      this.readoutTime,
      this.power, this.powerReadout,
      title("PRB load per gNB, %, mean of 5 min",
        this.chosenKey, element("span", { class: "key others" }, "Other gNBs")),
      element("span"),
      this.prb, this.prbReadout,
      title("Sleep mode per gNB", ...modeKeys),
      element("span"),
      ...this.rows.flatMap((row) => [row.button, row.bar, row.mode]),
      this.hours,
      this.cursor, this.pointerArea);
  }

  // -------------------------------------------------------------- drawing

  /** shown = index of the interval of the decision under the charts. */
  draw(day, selected, shown) {
    this.day = day;
    this.selected = selected;
    this.shown = shown;
    this.width = this.power.clientWidth;
    if (!this.width) return; // the page is not visible

    this.drawPower();
    this.drawPrb();
    this.rows.forEach((row) => this.drawBar(row));
    this.drawHours();
    this.drawCursor();
  }

  x(tick) {
    return (this.width * tick) / this.config.ticks_per_day;
  }

  /** Path through [tick, value] points. */
  path(points, y) {
    return points.map(([tick, value], i) => `${i ? "L" : "M"}${this.x(tick).toFixed(1)} ${y(value).toFixed(1)}`).join("");
  }

  /** Horizontal lines and their numbers. Returns the function value -> y. */
  scale(plot, height, largest, step) {
    const top = Math.max(step, Math.ceil(largest / step) * step);
    const y = (value) => height - 1 - ((height - 8) * value) / top;
    const lines = [];
    for (let value = 0; value <= top; value += step) {
      lines.push(
        svg("line", { class: value ? "grid" : "base", x1: 0, x2: this.width, y1: y(value), y2: y(value) }),
        svg("text", { x: -8, y: y(value) + 4, "text-anchor": "end" }, String(value)));
    }
    plot.replaceChildren(...lines);
    return y;
  }

  drawPower() {
    const used = this.day.intervals.map((i) => [i.tick, i.power_w / 1000]);
    const twin = this.day.intervals.map((i) => [i.tick, i.all_active_w / 1000]);
    const y = this.scale(this.power, POWER_HEIGHT, Math.max(0, ...twin.map(([, kw]) => kw)), 5);
    if (!used.length) return;
    this.power.append(
      svg("path", { class: "saved", d: `${this.path(twin, y)}${this.path([...used].reverse(), y).replace("M", "L")}Z` }),
      svg("path", { class: "line twin", d: this.path(twin, y) }),
      svg("path", { class: "line used", d: this.path(used, y) }));
  }

  drawPrb() {
    const { intervals } = this.day;
    const limit = this.config.limits.sleep_load_pct;
    const y = this.scale(this.prb, PRB_HEIGHT, Math.max(0, ...intervals.flatMap((i) => i.prb_pct)), 20);
    const gnbs = this.config.gnbs.map((gnb, column) => ({ id: gnb.id, column }));
    gnbs.sort((a, b) => (a.id === this.selected) - (b.id === this.selected)); // selected on top
    for (const { id, column } of gnbs) {
      this.prb.append(svg("path", {
        class: `line ${id === this.selected ? "chosen" : "other"}`,
        d: this.path(intervals.map((i) => [i.tick, i.prb_pct[column]]), y),
      }));
    }
    this.prb.append(
      svg("line", { class: "limit", x1: 0, x2: this.width, y1: y(limit), y2: y(limit) }),
      svg("text", { x: 4, y: y(limit) - 5 }, `Sleep is allowed below ${number(limit)}%`));
    this.chosenKey.textContent = `gNB ${this.selected}`;
  }

  drawBar({ id, button, bar }) {
    button.setAttribute("aria-pressed", String(id === this.selected));
    const top = (ROW_HEIGHT - BAR_HEIGHT) / 2;
    bar.replaceChildren(svg("line", { class: "grid", x1: 0, x2: this.width, y1: ROW_HEIGHT / 2, y2: ROW_HEIGHT / 2 }));
    for (const { mode, from, to } of this.day.periods(id)) {
      const smallest = mode === "failed" ? 3 : 0; // a short failure must stay visible
      const width = Math.max(smallest, this.x(to) - this.x(from));
      if (!width) continue;
      const name = this.day.modeName(mode);
      bar.append(svg("rect", { class: `segment ${mode}`, x: this.x(from), y: top, width, height: BAR_HEIGHT },
        svg("title", {}, `${name}, ${this.time(from)} to ${this.time(to)}`)));
      if (width > name.length * 6 + 10) {
        const dark = ["deep_sleep", "extreme_deep_sleep", "failed"].includes(mode);
        bar.append(svg("text", { class: dark ? "on-dark" : null, x: this.x(from) + 5, y: top + 12 }, name));
      }
    }
  }

  drawHours() {
    const ticksPerHour = 3600 / this.config.seconds_per_tick;
    const step = this.width < 480 ? 6 : 2;
    this.hours.replaceChildren();
    for (let hour = 0; hour <= 24; hour += step) {
      const x = this.x(hour * ticksPerHour);
      this.hours.append(
        svg("line", { class: "base", x1: x, x2: x, y1: 0, y2: 4 }),
        svg("text", { x, y: 16, "text-anchor": hour === 24 && this.width < 480 ? "end" : "middle" },
          `${String(hour).padStart(2, "0")}:00`));
    }
  }

  // -------------------------------------------------------------- cursor

  drawCursor() {
    const index = this.hovered ?? this.shown;
    const top = this.power.getBoundingClientRect().top - this.root.getBoundingClientRect().top;
    const axis = this.hours.getBoundingClientRect().top - this.root.getBoundingClientRect().top;
    const left = this.power.getBoundingClientRect().left - this.root.getBoundingClientRect().left - 1;
    Object.assign(this.pointerArea.style, {
      left: `${left}px`, top: `${top}px`, width: `${this.width}px`, height: `${axis - top + 20}px`,
    });

    const interval = this.day.intervals[index];
    this.cursor.hidden = !interval;
    if (!interval) {
      this.readoutTime.textContent = "No decision yet";
      return;
    }
    const time = this.time(interval.tick);
    this.cursor.className = this.hovered === null ? "cursor" : "cursor hover";
    this.cursor.firstChild.textContent = time;
    for (const label of this.hours.querySelectorAll("text")) { // the cursor has its own label
      const distance = Math.abs(label.getAttribute("x") - this.x(interval.tick));
      label.setAttribute("visibility", distance < 36 ? "hidden" : "visible");
    }
    Object.assign(this.cursor.style, {
      left: `${left + this.x(interval.tick)}px`, top: `${top}px`, height: `${axis - top}px`,
    });
    this.pointerArea.setAttribute("aria-valuemin", 0);
    this.pointerArea.setAttribute("aria-valuemax", this.day.intervals.length - 1);
    this.pointerArea.setAttribute("aria-valuenow", index);
    this.pointerArea.setAttribute("aria-valuetext", time);
    this.drawReadout(interval, time);
  }

  drawReadout(interval, time) {
    const row = (name, value, chosen) =>
      [element("dt", { class: chosen ? "chosen" : null }, name), element("dd", { class: chosen ? "chosen" : null }, value)];
    this.readoutTime.textContent = `At ${time}`;
    this.powerReadout.replaceChildren(element("dl", {},
      ...row("This network", `${kilowatt(interval.power_w)} kW`),
      ...row("Twin", `${kilowatt(interval.all_active_w)} kW`),
      ...row("Saved", `${number(interval.saved_pct, 1)} %`)));
    this.prbReadout.replaceChildren(element("dl", {},
      ...this.config.gnbs.flatMap((gnb, column) =>
        row(`gNB ${gnb.id}`, `${number(interval.prb_pct[column], 1)} %`, gnb.id === this.selected))));
    for (const { id, mode } of this.rows) {
      mode.textContent = this.day.modeName(this.day.modeAt(id, interval.tick));
    }
  }

  time(tick) {
    return timeOfTick(tick, this.config.seconds_per_tick);
  }

  // -------------------------------------------------------------- pointer and keyboard

  indexAt(event) {
    const x = event.clientX - this.pointerArea.getBoundingClientRect().left;
    const tick = (x / this.width) * this.config.ticks_per_day;
    return this.limitIndex(Math.round(tick / this.day.ticksPerInterval) - 1);
  }

  limitIndex(index) {
    return Math.min(Math.max(index, 0), this.day.intervals.length - 1);
  }

  hover(index) {
    this.hovered = index;
    if (this.day) this.drawCursor();
  }

  moveByKey(event) {
    const steps = { ArrowLeft: -1, ArrowRight: 1, PageDown: -12, PageUp: 12, Home: -Infinity, End: Infinity };
    if (!(event.key in steps) || !this.day.intervals.length) return;
    event.preventDefault();
    this.onPin(this.limitIndex(this.shown + steps[event.key]));
  }
}
