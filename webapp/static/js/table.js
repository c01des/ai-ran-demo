// One table for all pages. Only the cells that changed are written again.

import { element } from "./format.js";

export class DataTable {
  /**
   * columns: [{ name, unit, kind: "number" | undefined, start, cell(row), sort(row) }]
   *   cell(row) returns a text or an element. sort(row) makes the header a button.
   * key(row) names a row. label describes the table for a screen reader.
   */
  constructor({ columns, key, label, empty }) {
    this.columns = columns;
    this.key = key;
    this.sorting = null; // { column, direction }
    this.lines = new Map();
    this.body = element("tbody");
    this.heads = columns.map((column) => this.head(column));
    this.empty = element("p", { class: "empty-table" }, empty);
    this.table = element("table", {}, element("thead", {}, element("tr", {}, ...this.heads)), this.body);
    this.root = element("div", { class: "table-scroll", tabindex: 0, role: "region", "aria-label": label },
      this.table, this.empty);
  }

  head(column) {
    const unit = column.unit ? element("small", {}, column.unit) : null;
    const content = column.sort
      ? [element("button", { type: "button", onclick: () => this.sortBy(column) }, column.name), unit]
      : [column.name, unit];
    return element("th", { scope: "col", class: classes(column) }, ...content);
  }

  sortBy(column) {
    const again = this.sorting?.column === column;
    this.sorting = { column, direction: again ? -this.sorting.direction : 1 };
    this.heads.forEach((head, i) => {
      if (this.columns[i] === column) head.setAttribute("aria-sort", this.sorting.direction > 0 ? "ascending" : "descending");
      else head.removeAttribute("aria-sort");
    });
    this.draw(this.rows, this.options);
  }

  sorted(rows) {
    if (!this.sorting) return rows;
    const { column, direction } = this.sorting;
    const order = (a, b) => (a === b ? 0 : a === null ? 1 : b === null ? -1 : (a < b ? -1 : 1) * direction);
    return [...rows].sort((a, b) => order(column.sort(a), column.sort(b))); // no value = last
  }

  /** chosen = key of the marked row. detail = element shown under it. */
  draw(rows, { chosen = null, detail = null } = {}) {
    this.rows = rows;
    this.options = { chosen, detail };
    const wanted = [];
    const used = new Set();
    for (const row of this.sorted(rows)) {
      const key = this.key(row);
      used.add(key);
      const line = this.line(key);
      line.className = key === chosen ? "chosen" : "";
      this.columns.forEach((column, i) => this.write(line.children[i], column, row));
      wanted.push(line);
      if (detail && key === chosen) wanted.push(this.detailLine(detail));
    }
    for (const key of this.lines.keys()) if (!used.has(key)) this.lines.delete(key);
    const now = [...this.body.children];
    if (now.length !== wanted.length || now.some((line, i) => line !== wanted[i])) this.body.replaceChildren(...wanted);
    this.table.hidden = !rows.length;
    this.empty.hidden = rows.length > 0;
  }

  line(key) {
    if (!this.lines.has(key)) {
      this.lines.set(key, element("tr", {}, ...this.columns.map((column) => element("td", { class: classes(column) }))));
    }
    return this.lines.get(key);
  }

  write(cell, column, row) {
    const content = column.cell(row);
    const text = content instanceof Node ? content.outerHTML : String(content);
    if (cell.written === text) return;
    cell.written = text;
    cell.replaceChildren(content instanceof Node ? content : document.createTextNode(text));
  }

  detailLine(detail) {
    this.detailRow ??= element("tr", { class: "detail" }, element("td", { colspan: this.columns.length }));
    const cell = this.detailRow.firstChild;
    if (cell.firstChild !== detail) cell.replaceChildren(detail);
    return this.detailRow;
  }
}

const classes = (column) => [column.kind, column.start ? "start" : null].filter(Boolean).join(" ") || null;

/** A table that never changes. rows = [[text or element, ...]], numbers = columns aligned right. */
export function fixedTable(heads, rows, { numbers = [], caption = null } = {}) {
  const kind = (i) => (numbers.includes(i) ? "number" : null);
  return element("div", { class: "table-scroll", tabindex: 0, role: "region", "aria-label": caption ?? heads[0] },
    element("table", {},
      element("thead", {}, element("tr", {}, ...heads.map((head, i) =>
        element("th", { scope: "col", class: kind(i) }, ...(Array.isArray(head) ? [head[0], element("small", {}, head[1])] : [head]))))),
      element("tbody", {}, ...rows.map((row) => element("tr", {}, ...row.map((cell, i) =>
        (i === 0 ? element("th", { scope: "row" }, cell) : element("td", { class: kind(i) }, cell))))))));
}
