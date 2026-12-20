import type { App } from "./app";
import {
  buildIconButton,
  createElement,
  createMarquee,
  getElement,
  initPanelButton,
  scrollOnHover,
  spanPanel,
  toCssColor,
} from "./feedback";
import { CLASS_COLORS, SELECTION_MAX_CLASSES } from "./settings";
import { INSPECT_ICON } from "./signaturePanel";
import { groupCount, TEXT } from "./text";

export type AtlasHandlers = {
  onToggleSignature: (key: string) => void;
  onToggleDataset: (datasetId: string) => void;
  onAddSignature: (key: string) => void;
  onInspectSignature: (key: string, screen: [number, number]) => void;
};

const ADD_ICON =
  '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 6v12M6 12h12" /></svg>';
const ADDED_ICON =
  '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 12.5l4 4 8-9" /></svg>';

/** Unfold one dataset and fold all others, or fold every dataset for null. */
function openAtlasDataset(datasetId: string | null): void {
  for (const dataset of document.querySelectorAll<HTMLElement>(".dataset")) {
    const open = dataset.dataset.set === datasetId;
    dataset.dataset.open = String(open);
    dataset
      .querySelector(".dataset-open")
      ?.setAttribute("aria-expanded", String(open));
  }
}

/** Build a signature's row, with its toggle, inspect and add buttons. */
function buildSignatureRow(
  key: string,
  name: string,
  f1: number,
  handlers: AtlasHandlers,
): HTMLElement {
  const row = createElement("li", "signature-row");
  row.dataset.key = key;
  const toggle = createElement("button", "signature-toggle");
  toggle.type = "button";
  const text = createMarquee("signature-name mono", name);
  scrollOnHover(row, text);
  toggle.append(
    createElement("span", "swatch"),
    text,
    createElement("span", "signature-f1 mono", `${TEXT.f1} ${f1.toFixed(2)}`),
  );
  toggle.addEventListener("click", () => handlers.onToggleSignature(key));
  const inspect = buildIconButton(
    "signature-inspect small-button",
    TEXT.inspectItem,
    INSPECT_ICON,
  );
  inspect.addEventListener("click", () => {
    // Point the tooltip at the panel's right edge, level with the row
    const panel = getElement("atlas-panel").getBoundingClientRect();
    const box = row.getBoundingClientRect();
    handlers.onInspectSignature(key, [panel.right, box.top + box.height / 2]);
  });
  const add = buildIconButton(
    "signature-add small-button",
    TEXT.addSignature,
    ADD_ICON,
  );
  add.addEventListener("click", () => handlers.onAddSignature(key));
  row.append(toggle, inspect, add);
  return row;
}

/** Fill the atlas with one fold per dataset, and open it from the title. */
export function initAtlasPanel(app: App, handlers: AtlasHandlers): void {
  getElement("atlas-list").replaceChildren(
    ...app.labels.label_sets.map((set) => {
      const section = createElement("section", "dataset");
      section.dataset.set = set.id;
      const head = createElement("header", "dataset-head");
      const open = createElement("button", "dataset-open");
      open.type = "button";
      open.append(
        createElement("span", "chevron"),
        createElement("span", "dataset-name mono", set.name),
        createElement("span", "dataset-count mono"),
      );
      // A click folds an unfolded dataset and unfolds a folded one
      open.addEventListener("click", () =>
        openAtlasDataset(section.dataset.open === "true" ? null : set.id),
      );
      // A swatch that is empty, half lit or lit as none, some or all signatures are active
      const toggle = createElement("button", "dataset-toggle small-button");
      toggle.type = "button";
      toggle.append(createElement("span", "dataset-swatch"));
      toggle.addEventListener("click", () => handlers.onToggleDataset(set.id));
      head.append(open, toggle);
      // The list sits in a box whose height unfolds smoothly
      const body = createElement("div", "dataset-body");
      const list = createElement("ul");
      list.append(
        ...app.labels.classes
          .filter((labelClass) => labelClass.label_set === set.id)
          .map(({ key, name, best_f1 }) =>
            buildSignatureRow(key, name, best_f1, handlers),
          ),
      );
      body.append(list);
      section.append(head, body);
      return section;
    }),
  );
  openAtlasDataset(null);
  // The atlas spans the toolbar from its left end to the line after the tools
  const panel = getElement("atlas-panel");
  const place = () =>
    spanPanel(
      panel,
      getElement("dock").getBoundingClientRect().left,
      document.querySelector("#tools + .divider")?.getBoundingClientRect()
        .left ?? 0,
    );
  initPanelButton(getElement<HTMLButtonElement>("atlas-button"), panel, place);
  window.addEventListener("resize", place);
}

/** Show which signatures are active and which are in the search. */
export function showAtlasPanel(app: App): void {
  const full = app.classes.length >= SELECTION_MAX_CLASSES;
  for (const row of document.querySelectorAll<HTMLElement>(".signature-row")) {
    const key = row.dataset.key ?? "";
    const active = app.activeClasses.has(key);
    const selected = app.classes.some(
      (selectedClass) => selectedClass.key === key,
    );
    row.dataset.active = String(active);
    row
      .querySelector(".signature-toggle")
      ?.setAttribute("aria-pressed", String(active));
    // An active signature shows its colour in the Signatures overlay, if it has a slot
    const slot = app.classSlots.get(key);
    row
      .querySelector<HTMLElement>(".swatch")
      ?.style.setProperty(
        "--swatch",
        active && slot !== undefined ? toCssColor(CLASS_COLORS[slot]) : "",
      );
    const add = row.querySelector<HTMLButtonElement>(".signature-add");
    if (add && add.dataset.selected !== String(selected)) {
      add.dataset.selected = String(selected);
      add.innerHTML = selected ? ADDED_ICON : ADD_ICON;
      add.title = selected ? TEXT.signatureAdded : TEXT.addSignature;
      add.setAttribute("aria-label", add.title);
    }
    if (add) {
      add.disabled = selected || full;
    }
  }
  for (const dataset of document.querySelectorAll<HTMLElement>(".dataset")) {
    const keys = app.labels.classes
      .filter(({ label_set }) => label_set === dataset.dataset.set)
      .map(({ key }) => key);
    const activeCount = keys.filter((key) => app.activeClasses.has(key)).length;
    const count = dataset.querySelector(".dataset-count");
    if (count) {
      count.textContent = groupCount(activeCount, keys.length);
    }
    dataset.dataset.active =
      activeCount === 0 ? "none" : activeCount === keys.length ? "all" : "some";
    const toggle = dataset.querySelector<HTMLElement>(".dataset-toggle");
    if (toggle) {
      const label =
        activeCount === keys.length ? TEXT.datasetNone : TEXT.datasetAll;
      toggle.title = label;
      toggle.setAttribute("aria-label", label);
    }
  }
}
