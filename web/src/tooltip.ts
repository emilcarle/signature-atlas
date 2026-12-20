import { type App, getLabelClass, getSetName, type Inspection } from "./app";
import {
  createElement,
  createMarquee,
  getElement,
  needsRebuild,
  scrollMarquee,
  showPanel,
  toUiPixels,
} from "./feedback";
import { listTooltipClasses } from "./inspect";
import { TOOLTIP_GROW_MS } from "./settings";
import { drawSignature } from "./signature";
import {
  formatPercent,
  partFacts,
  polygonName,
  signatureFacts,
  TEXT,
  tooltipSimilarity,
} from "./text";

const LINE_SIZE: [number, number] = [276, 30];

/** Return a tooltip's set name (for a class) and title. */
function getTitle(app: App, inspection: Inspection): [string, string] {
  const { target } = inspection;
  if (target.kind === "class") {
    const labelClass = getLabelClass(app, target.key);
    return [getSetName(app, labelClass), labelClass.name];
  }
  if (target.kind === "polygon") {
    return ["", polygonName(target.index)];
  }
  if (target.kind === "cells") {
    return ["", TEXT.tooltipCells];
  }
  return [
    "",
    inspection.similarity === null
      ? TEXT.tooltipNothingSelected
      : tooltipSimilarity(formatPercent(inspection.similarity)),
  ];
}

/** Describe a part's pixels and weight in the current search, if the search has it. */
function getFacts(app: App, inspection: Inspection): string {
  const { target } = inspection;
  const parts = app.search?.parts;
  if (target.kind === "class") {
    const index = app.classes.findIndex(({ key }) => key === target.key);
    const weight = parts?.classes[index]?.weight ?? null;
    return signatureFacts(getLabelClass(app, target.key).best_f1, weight);
  }
  const part =
    target.kind === "polygon"
      ? parts?.polygons[target.index]
      : target.kind === "cells"
        ? parts?.cells[0]
        : undefined;
  return part ? partFacts(part.pixels, part.weight) : "";
}

function buildClassRows(app: App, inspection: Inspection): HTMLElement[] {
  if (!inspection.loaded) {
    return [createElement("li", "tooltip-loading")];
  }
  const classes = listTooltipClasses(app);
  if (inspection.target.kind === "class") {
    return [];
  }
  if (classes.length === 0) {
    return [createElement("li", "tooltip-note", TEXT.tooltipNoSignatures)];
  }
  return classes.map(({ key, value }) => {
    const labelClass = getLabelClass(app, key);
    const row = createElement("li");
    const names = createElement("span", "tooltip-names");
    names.append(
      createElement("span", "label-set", getSetName(app, labelClass)),
      createMarquee("tooltip-name", labelClass.name),
    );
    row.append(
      names,
      createElement(
        "span",
        "tooltip-value mono",
        formatPercent(value * 100, 0),
      ),
      createElement(
        "span",
        "tooltip-value mono",
        `${TEXT.f1} ${labelClass.best_f1.toFixed(2)}`,
      ),
    );
    return row;
  });
}

/**
 * Replace the tooltip's content, growing or shrinking its box smoothly from the old
 * height to the new one.
 */
function replaceContent(body: HTMLElement, children: HTMLElement[]): void {
  const panel = getElement("tooltip");
  const from = panel.hidden ? 0 : body.offsetHeight;
  body.style.height = "";
  body.replaceChildren(...children);
  const to = body.offsetHeight;
  if (from > 0 && Math.abs(to - from) > 1) {
    body.animate([{ height: `${from}px` }, { height: `${to}px` }], {
      duration: TOOLTIP_GROW_MS,
      easing: "cubic-bezier(0.15, 0.7, 0.3, 1)",
    });
  }
  // Long class names scroll on their own, since nobody can hover the tooltip
  for (const marquee of body.querySelectorAll<HTMLElement>(".marquee")) {
    scrollMarquee(marquee, true);
  }
}

/** Close the tooltip from its close button. */
export function initTooltip(app: App): void {
  getElement("tooltip-close").addEventListener("click", () => {
    app.inspection = null;
    app.onChange();
  });
}

export function showTooltip(app: App): void {
  const panel = getElement("tooltip");
  const { inspection } = app;
  // A closed tooltip vanishes at once, without fading out
  if (!inspection) {
    panel.hidden = true;
    panel.classList.remove("leaving");
    return;
  }
  showPanel(panel, true);
  const [setName, title] = getTitle(app, inspection);
  const facts = getFacts(app, inspection);
  const classes = listTooltipClasses(app);
  const body = getElement("tooltip-body");
  const content = [
    app.latestInspection,
    inspection.signature,
    inspection.loaded,
    title,
    facts,
    classes,
  ];
  if (!needsRebuild(body, content)) {
    return;
  }
  // A new tooltip grows out of its anchor, and an updated one stays in place
  const inspectionNumber = String(app.latestInspection);
  if (panel.dataset.inspection !== inspectionNumber) {
    panel.dataset.inspection = inspectionNumber;
    panel.classList.remove("opening");
    void panel.offsetWidth;
    panel.classList.add("opening");
  }
  const signature = createElement("div", "tooltip-signature");
  signature.append(drawSignature(inspection.signature, ...LINE_SIZE));
  const head = createElement("div", "tooltip-head");
  if (setName) {
    head.append(createElement("span", "label-set", setName));
  }
  head.append(createElement("span", "tooltip-title mono", title));
  const children: HTMLElement[] = [signature, head];
  if (facts) {
    children.push(createElement("div", "tooltip-facts mono", facts));
  }
  const list = createElement("ol", "tooltip-classes");
  list.append(...buildClassRows(app, inspection));
  if (list.childElementCount > 0) {
    children.push(list);
  }
  replaceContent(body, children);
}

export function placeTooltip(app: App): void {
  const { inspection } = app;
  const panel = getElement("tooltip");
  if (!inspection) {
    return;
  }
  // A tooltip on a panel row sits to its right, one in the scene above its place
  if (inspection.screen) {
    panel.dataset.side = "right";
    panel.style.left = `${toUiPixels(inspection.screen[0])}px`;
    panel.style.top = `${toUiPixels(inspection.screen[1])}px`;
    return;
  }
  const viewport = app.scene.makeViewport(app.scene.getCamera());
  if (!inspection.place || !viewport) {
    return;
  }
  const [x, y] = viewport.project(inspection.place);
  panel.dataset.side = "top";
  panel.style.left = `${toUiPixels(x)}px`;
  panel.style.top = `${toUiPixels(y)}px`;
}
