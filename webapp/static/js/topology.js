// The six gNBs at their positions, with the links between neighbours.

import { element, number, svg } from "./format.js";

const MARK = 26;

export class Topology {
  constructor(config, onSelect) {
    this.config = config;
    this.links = [];
    for (const gnb of config.gnbs) {
      for (const other of gnb.neighbours) {
        if (other > gnb.id) this.links.push({ from: gnb, to: config.gnbs.find((g) => g.id === other), line: svg("path", { class: "link" }) });
      }
    }
    this.nodes = config.gnbs.map((gnb) => {
      const node = { gnb, mark: svg("rect", { width: MARK, height: MARK }), ring: svg("rect", { class: "ring", width: MARK + 8, height: MARK + 8 }) };
      node.texts = ["name", "", ""].map((name) => svg("text", { class: name || null, "text-anchor": "middle" }));
      node.root = svg("g", {
        class: "gnb", tabindex: 0, role: "button",
        onclick: () => onSelect(gnb.id),
        onkeydown: (event) => {
          if (event.key !== "Enter" && event.key !== " ") return;
          event.preventDefault();
          onSelect(gnb.id);
        },
      }, node.ring, node.mark, ...node.texts);
      return node;
    });
    this.scale = svg("g", { class: "scale" }, svg("path"), svg("text", { "text-anchor": "middle" }, "500 m"));
    this.plot = svg("svg", { class: "map", "aria-label": "Map of the gNBs and their neighbours" },
      ...this.links.map((link) => link.line), ...this.nodes.map((node) => node.root), this.scale);
    this.root = element("div", { class: "topology" }, this.plot);
  }

  place() {
    const width = this.root.clientWidth;
    if (!width) return false;
    if (width === this.width) return true;
    this.width = width;
    const height = Math.round(Math.min(width * 0.98, 406));
    this.plot.setAttribute("height", height);
    const xs = this.config.gnbs.map((gnb) => gnb.x_m);
    const ys = this.config.gnbs.map((gnb) => gnb.y_m);
    const metre = Math.min((width - 150) / (Math.max(...xs) - Math.min(...xs)), (height - 130) / (Math.max(...ys) - Math.min(...ys)));
    const middle = (Math.max(...xs) + Math.min(...xs)) / 2;
    this.x = (gnb) => width / 2 + (gnb.x_m - middle) * metre;
    this.y = (gnb) => 30 + (Math.max(...ys) - gnb.y_m) * metre;
    for (const { from, to, line } of this.links) line.setAttribute("d", this.link(from, to));
    for (const { gnb, mark, ring, texts } of this.nodes) {
      mark.setAttribute("x", this.x(gnb) - MARK / 2);
      mark.setAttribute("y", this.y(gnb) - MARK / 2);
      ring.setAttribute("x", this.x(gnb) - MARK / 2 - 4);
      ring.setAttribute("y", this.y(gnb) - MARK / 2 - 4);
      texts.forEach((text, i) => {
        text.setAttribute("x", this.x(gnb));
        text.setAttribute("y", this.y(gnb) + MARK / 2 + 18 + 16 * i);
      });
    }
    const half = (500 * metre) / 2;
    const [line, text] = this.scale.children;
    line.setAttribute("d", `M12 ${height - 12}v5h${(2 * half).toFixed(1)}v-5`);
    text.setAttribute("x", 12 + half);
    text.setAttribute("y", height - 13);
    return true;
  }

  /** A straight line, or a curve if another gNB is in the middle of it. */
  link(from, to) {
    const [x1, y1, x2, y2] = [this.x(from), this.y(from), this.x(to), this.y(to)];
    const between = this.config.gnbs.some((gnb) => gnb !== from && gnb !== to
      && gnb.x_m === (from.x_m + to.x_m) / 2 && gnb.y_m === (from.y_m + to.y_m) / 2);
    return between ? `M${x1} ${y1}Q${(x1 + x2) / 2} ${(y1 + y2) / 2 - 62} ${x2} ${y2}` : `M${x1} ${y1}L${x2} ${y2}`;
  }

  draw(day, selected) {
    if (!this.place()) return;
    const failed = new Set(day.now.cells.filter((cell) => cell.mode === "failed").map((cell) => cell.id));
    for (const { from, to, line } of this.links) {
      line.setAttribute("class", failed.has(from.id) || failed.has(to.id) ? "link cut" : "link");
    }
    for (const { gnb, root, mark, texts } of this.nodes) {
      const cell = day.gnb(gnb.id);
      const boost = cell.mode === "active" ? cell.tx_power_dbm - gnb.nominal_tx_power_dbm : 0;
      const lines = [`gNB ${gnb.id}`, day.modeName(cell.mode),
        boost > 0 ? `Tx power +${number(boost)} dB` : cell.mode === "failed" ? "No signal" : `${number(cell.prb_pct)}% PRB`];
      mark.setAttribute("class", `mark ${cell.mode}`);
      root.setAttribute("class", gnb.id === selected ? "gnb chosen" : "gnb");
      root.setAttribute("aria-label", lines.join(", "));
      texts.forEach((text, i) => { if (text.textContent !== lines[i]) text.textContent = lines[i]; });
      texts[1].setAttribute("class", cell.mode === "failed" ? "failed" : "");
    }
  }
}
