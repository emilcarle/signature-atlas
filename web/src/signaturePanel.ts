import type { PartWeight } from "./api";
import {
  type App,
  getLabelClass,
  getSetName,
  hasSelection,
  type InspectTarget,
} from "./app";
import {
  blink,
  buildIconButton,
  createElement,
  createMarquee,
  getElement,
  initPanelButton,
  needsRebuild,
  scrollOnHover,
  spanPanel,
} from "./feedback";
import {
  SELECTION_MAX_CELLS,
  SELECTION_MAX_CLASSES,
  SELECTION_MAX_POLYGONS,
} from "./settings";
import { drawSignature } from "./signature";
import { groupCount, partWeight, pixelCount, polygonName, TEXT } from "./text";

export type SignatureHandlers = {
  onZoomPolygon: (index: number) => void;
  onRemovePolygon: (index: number) => void;
  onClearPolygons: () => void;
  onZoomCells: () => void;
  onClearCells: () => void;
  onRemoveClass: (key: string) => void;
  onClearClasses: () => void;
  onInspect: (target: InspectTarget, screen: [number, number]) => void;
};

type Item = {
  setName: string | null;
  name: string;
  weight: PartWeight | null;
  target: InspectTarget;
  onZoom: (() => void) | null;
  onRemove: () => void;
};

const REMOVE_ICON =
  '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 7l10 10M17 7L7 17" /></svg>';
export const INSPECT_ICON =
  '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="10.5" cy="10.5" r="5.5" /><path d="M15 15l4.5 4.5" /></svg>';
const PREVIEW_SIZE: [number, number] = [116, 24];
const CHART_SIZE: [number, number] = [380, 64];

let shownCount = 0;

/** Return each part's weight from the search, if the search matches the selection. */
function getPartWeights(app: App): {
  polygons: (PartWeight | null)[];
  cells: PartWeight | null;
  classes: (PartWeight | null)[];
} {
  const parts = app.search?.parts;
  // A search still on its way has the parts of the previous selection
  const matches =
    parts !== undefined &&
    parts.polygons.length === app.polygons.length &&
    parts.cells.length === (app.cells.length > 0 ? 1 : 0) &&
    parts.classes.length === app.classes.length;
  return {
    polygons: app.polygons.map((_, i) => (matches ? parts.polygons[i] : null)),
    cells: matches ? (parts.cells[0] ?? null) : null,
    classes: app.classes.map((_, i) => (matches ? parts.classes[i] : null)),
  };
}

function buildItem(item: Item, handlers: SignatureHandlers): HTMLElement {
  const row = createElement("li", "item");
  // A part that the map can fly to names itself on a button
  const zoom = createElement(item.onZoom ? "button" : "span", "item-name");
  if (zoom instanceof HTMLButtonElement) {
    zoom.type = "button";
  }
  const names = createElement("span", "item-names");
  if (item.setName) {
    names.append(createElement("span", "label-set", item.setName));
  }
  const text = createMarquee("item-text mono", item.name);
  names.append(text);
  scrollOnHover(row, text);
  zoom.append(names);
  if (item.onZoom) {
    zoom.addEventListener("click", item.onZoom);
  }
  const weight = createElement(
    "span",
    "item-weight mono",
    item.weight ? partWeight(item.weight.weight) : "…",
  );
  const inspect = buildIconButton(
    "item-inspect small-button",
    TEXT.inspectItem,
    INSPECT_ICON,
  );
  inspect.addEventListener("click", () => {
    // Point the tooltip at the panel's right edge, level with the row
    const panel = getElement("signature-panel").getBoundingClientRect();
    const box = row.getBoundingClientRect();
    handlers.onInspect(item.target, [panel.right, box.top + box.height / 2]);
  });
  const remove = buildIconButton(
    "item-remove small-button",
    TEXT.clearItem,
    REMOVE_ICON,
  );
  remove.addEventListener("click", item.onRemove);
  row.append(zoom, weight, inspect, remove);
  return row;
}

function buildGroup(
  title: string,
  count: string,
  items: Item[],
  onClear: () => void,
  handlers: SignatureHandlers,
): HTMLElement {
  const group = createElement("section", "group");
  const header = createElement("header", "group-head");
  const clear = createElement("button", "group-clear mono", TEXT.clearGroup);
  clear.type = "button";
  clear.addEventListener("click", onClear);
  header.append(
    createElement("span", "group-title", title),
    createElement("span", "group-count mono", count),
    clear,
  );
  const list = createElement("ul");
  list.append(...items.map((item) => buildItem(item, handlers)));
  group.append(header, list);
  return group;
}

/** List the selection's polygons, clicked pixels and classes, each kind as a group. */
function listGroups(app: App, handlers: SignatureHandlers): HTMLElement[] {
  const weights = getPartWeights(app);
  const groups: HTMLElement[] = [];
  if (app.polygons.length > 0) {
    groups.push(
      buildGroup(
        TEXT.polygons,
        groupCount(app.polygons.length, SELECTION_MAX_POLYGONS),
        app.polygons.map((_, index) => ({
          setName: null,
          name: polygonName(index),
          weight: weights.polygons[index],
          target: { kind: "polygon", index },
          onZoom: () => handlers.onZoomPolygon(index),
          onRemove: () => handlers.onRemovePolygon(index),
        })),
        handlers.onClearPolygons,
        handlers,
      ),
    );
  }
  if (app.cells.length > 0) {
    groups.push(
      buildGroup(
        TEXT.cells,
        groupCount(app.cells.length, SELECTION_MAX_CELLS),
        [
          {
            setName: null,
            name: pixelCount(app.cells.length),
            weight: weights.cells,
            target: { kind: "cells" },
            onZoom: handlers.onZoomCells,
            onRemove: handlers.onClearCells,
          },
        ],
        handlers.onClearCells,
        handlers,
      ),
    );
  }
  if (app.classes.length > 0) {
    groups.push(
      buildGroup(
        TEXT.signatures,
        groupCount(app.classes.length, SELECTION_MAX_CLASSES),
        app.classes.map(({ key }, index) => {
          const labelClass = getLabelClass(app, key);
          return {
            setName: getSetName(app, labelClass),
            name: labelClass.name,
            weight: weights.classes[index],
            target: { kind: "class", key },
            onZoom: null,
            onRemove: () => handlers.onRemoveClass(key),
          };
        }),
        handlers.onClearClasses,
        handlers,
      ),
    );
  }
  return groups;
}

/** Draw the search's signature on the toolbar's button and in the panel. */
function showPreview(app: App): void {
  const query = app.search?.query ?? null;
  const preview = getElement("signature-preview");
  if (!needsRebuild(preview, query)) {
    return;
  }
  preview.replaceChildren(drawSignature(query, ...PREVIEW_SIZE));
  // The panel's chart stretches to the panel's width, which follows the toolbar
  const chart = drawSignature(query, ...CHART_SIZE);
  chart.setAttribute("preserveAspectRatio", "none");
  getElement("signature-chart").replaceChildren(chart);
}

/** Open the signature panel from its toolbar button, as wide as the button and slider. */
export function initSignaturePanel(): void {
  const button = getElement<HTMLButtonElement>("signature-button");
  const panel = getElement("signature-panel");
  const place = () =>
    spanPanel(
      panel,
      button.getBoundingClientRect().left,
      getElement("threshold").getBoundingClientRect().right,
    );
  initPanelButton(button, panel, place);
  window.addEventListener("resize", place);
}

export function showSignature(app: App, handlers: SignatureHandlers): void {
  showPreview(app);
  getElement("signature-button").dataset.searched = String(app.search !== null);
  // Blink the button when a part joins the selection
  const count = app.polygons.length + app.cells.length + app.classes.length;
  if (count > shownCount) {
    blink(getElement("signature-button"));
  }
  shownCount = count;
  const parts = getElement("signature-parts");
  const content = [
    app.polygons.length,
    app.cells.length,
    app.classes.map(({ key }) => key),
    app.search?.parts ?? null,
  ];
  if (!needsRebuild(parts, content)) {
    return;
  }
  parts.replaceChildren(
    ...(hasSelection(app)
      ? listGroups(app, handlers)
      : [createElement("p", "empty", TEXT.emptySelection)]),
  );
}
