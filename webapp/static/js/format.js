// Text, numbers and HTML elements. Every value comes from the server; only units
// (W to kW) and rounding are made here.

const SECONDS_PER_HOUR = 3600;

/** 0.5 -> "0.5". A value that does not exist is written "not measured". */
export function number(value, decimals = 0) {
  if (value === null || value === undefined) return "not measured";
  return value.toFixed(decimals);
}

export function kilowatt(watt) {
  return number(watt === null || watt === undefined ? watt : watt / 1000, 1);
}

/** Tick -> "06:15" or "06:15:30". The last tick of the day is "24:00". */
export function timeOfTick(tick, secondsPerTick, withSeconds = false) {
  const seconds = tick * secondsPerTick;
  const parts = [Math.floor(seconds / SECONDS_PER_HOUR), Math.floor(seconds / 60) % 60];
  if (withSeconds) parts.push(seconds % 60);
  return parts.map((part) => String(part).padStart(2, "0")).join(":");
}

/** 720 -> "12 min", 90 -> "1 min 30 s", 20 -> "20 s". */
export function duration(seconds) {
  if (seconds === null || seconds === undefined) return "";
  const minutes = Math.floor(seconds / 60);
  const rest = seconds % 60;
  return [minutes ? `${minutes} min` : "", rest || !minutes ? `${rest} s` : ""].filter(Boolean).join(" ");
}

/** [22, 23, 0, 1] -> "22:00 to 01:59". null or 24 hours -> "every hour". */
export function hours(list) {
  if (!list || list.length === 24) return "every hour";
  const two = (hour) => String(hour).padStart(2, "0");
  const first = list.find((hour) => !list.includes((hour + 23) % 24));
  return `${two(first)}:00 to ${two((first + list.length - 1) % 24)}:59`;
}

/** [0, 1, 5] -> "gNB 0, 1, 5". */
export const gnbList = (ids) => (ids.length ? `gNB ${ids.join(", ")}` : "none");

/** The colour sample of a state with its name. */
export const modeLabel = (day, mode) => element("span", { class: `mode ${mode}` }, day.modeName(mode));

/** Create an HTML element: element("p", { class: "x" }, "text", child). */
export function element(tag, attributes = {}, ...children) {
  return fill(document.createElement(tag), attributes, children);
}

/** Same for SVG. */
export function svg(tag, attributes = {}, ...children) {
  return fill(document.createElementNS("http://www.w3.org/2000/svg", tag), attributes, children);
}

function fill(node, attributes, children) {
  for (const [name, value] of Object.entries(attributes)) {
    if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (value === true) node.setAttribute(name, "");
    else if (value !== false && value !== null && value !== undefined) node.setAttribute(name, value);
  }
  node.append(...children.filter((child) => child !== null && child !== undefined));
  return node;
}

/** Replace the children only if they are different, so a click or a focus is never lost. */
export function update(node, ...children) {
  const fresh = element("div", {}, ...children);
  if (fresh.innerHTML !== node.innerHTML) node.replaceChildren(...fresh.childNodes);
}
