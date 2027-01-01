// SS-RSRP at the 150 points of the simulator. Three maps use the same colours.

import { element, number, svg, timeOfTick } from "./format.js";

// Weak to strong. Under the 3GPP limit a point is not covered.
const CLASSES = [-95, -90, -85, -80, -70];
const SPACING_M = 125; // distance between two points of the simulator

const classOf = (dbm) => CLASSES.filter((limit) => dbm >= limit).length;

export class SignalMaps {
  constructor(config) {
    this.config = config;
    const limits = config.limits.ss_rsrp_dbm;
    const names = [`${limits} to ${CLASSES[0]}`, ...CLASSES.map((low, i) =>
      (i + 1 < CLASSES.length ? `${low} to ${CLASSES[i + 1]}` : `over ${low}`))];
    this.legend = element("p", { class: "map-legend" }, "SS-RSRP, dBm",
      ...names.map((name, i) => element("span", { class: `sample signal-${i}` }, name)),
      element("span", { class: "sample uncovered" }, `under ${limits}, not covered`));
    this.figures = element("div", { class: "signal-maps" });
    this.root = element("div", {}, this.figures, this.legend);
  }

  /** maps = { before, during, after } of the server. gnb = the gNB that failed. */
  draw(maps, gnb) {
    const key = JSON.stringify([gnb, Object.values(maps).map((map) => map?.tick)]);
    if (key === this.drawn) return;
    this.drawn = key;
    const titles = { before: "Before the failure", during: "During the failure", after: "After the power boost" };
    this.figures.replaceChildren(...Object.entries(titles).map(([name, title]) => this.figure(maps[name], title, gnb)));
  }

  figure(map, title, gnb) {
    if (!map) return element("figure", {}, element("figcaption", {}, element("b", {}, title), " No boost was sent."));
    const { coverage_points: points, gnbs, seconds_per_tick: seconds, limits } = this.config;
    const xs = points.map((p) => p.x_m);
    const ys = points.map((p) => p.y_m);
    const [left, top] = [Math.min(...xs) - SPACING_M / 2, Math.max(...ys) + SPACING_M / 2];
    const [width, height] = [Math.max(...xs) + SPACING_M / 2 - left, top - Math.min(...ys) + SPACING_M / 2];
    const x = (metres) => metres - left;
    const y = (metres) => top - metres;
    const site = gnbs.find((g) => g.id === gnb);
    const atSite = map.signal_dbm[points.findIndex((p) => p.x_m === site.x_m && p.y_m === site.y_m)];
    return element("figure", {},
      element("figcaption", {}, element("b", {}, title), `, ${timeOfTick(map.tick, seconds, true)}`),
      svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img",
        "aria-label": `${title}: ${number(atSite, 1)} dBm at the site of gNB ${gnb}` },
      ...points.map((point, i) => svg("rect", {
        class: map.signal_dbm[i] < limits.ss_rsrp_dbm ? "uncovered" : `signal-${classOf(map.signal_dbm[i])}`,
        x: x(point.x_m) - SPACING_M / 2, y: y(point.y_m) - SPACING_M / 2, width: SPACING_M, height: SPACING_M,
      }, svg("title", {}, `x ${point.x_m} m, y ${point.y_m} m: ${number(map.signal_dbm[i], 1)} dBm`))),
      ...gnbs.flatMap((g, i) => [
        svg("rect", { class: `mark ${map.modes[i]}`, x: x(g.x_m) - 52, y: y(g.y_m) - 52, width: 104, height: 104 }),
        svg("text", { class: ["active", "shallow_sleep"].includes(map.modes[i]) ? null : "on-dark", x: x(g.x_m), y: y(g.y_m) + 28, "text-anchor": "middle" }, String(g.id)),
      ])),
      element("p", {}, `Site of gNB ${gnb}: `, element("b", {}, `${number(atSite, 1)} dBm`), `. Coverage ${number(map.coverage_pct, 1)}%.`));
  }
}
