import {
  drawBestF1,
  drawClassSignature,
  drawCodebookF1,
  drawEmbedding,
  drawFeatures,
  drawQuantization,
  drawSearchSteps,
  drawWhatCharacterizesIt,
  drawWhereItIs,
} from "./aboutFigures";
import { createElement, getElement, initPanelButton } from "./feedback";
import type { LabelSet } from "./release";
import { ABOUT_CHART_MAX_F1, ABOUT_CHART_TICKS } from "./settings";
import { drawSignature } from "./signature";
import { ABOUT, labelSetNames } from "./text";

/** A line between two parts of a page, drawn over the page once it is laid out. */
type Link = {
  from: string;
  to: string;
  kind: "flow" | "detail" | "serving" | "deploy";
  label?: string;
  // Where a vertical line runs across the parts' shared width, from 0 (left) to 1 (right)
  at?: number;
  // A corner line leaves the first part sideways and enters the second from below or above
  corner?: boolean;
};

// The pipeline's stages run into each other, four stages lead to their results and the
// release leads into the serving
const DESIGN_LINKS: Link[] = [
  ...ABOUT.pipelineStages.slice(1).map(
    (_, i): Link => ({
      from: `number-${i}`,
      to: `number-${i + 1}`,
      kind: "flow",
    }),
  ),
  { from: "stage-1", to: "embeddings", kind: "detail" },
  { from: "stage-3", to: "quantization", kind: "detail" },
  { from: "stage-5", to: "evaluation", kind: "detail" },
  { from: "stage-6", to: "evaluation", kind: "detail" },
  { from: "stage-7", to: "s3", kind: "flow", label: ABOUT.publish },
  {
    from: "s3",
    to: "cloudfront",
    kind: "serving",
    label: ABOUT.servingLabels.codeTiles,
  },
  { from: "s3", to: "lambda", kind: "serving", corner: true },
  { from: "lambda", to: "cloudfront", kind: "serving" },
  {
    from: "cloudfront",
    to: "browser",
    kind: "serving",
    label: ABOUT.servingLabels.tilesAndScores,
  },
  { from: "eox", to: "browser", kind: "serving" },
  {
    from: "pages",
    to: "browser",
    kind: "serving",
    label: ABOUT.servingLabels.page,
  },
  { from: "actions", to: "pages", kind: "deploy" },
  { from: "actions", to: "lambda", kind: "deploy", at: 0.93 },
  { from: "killswitch", to: "lambda", kind: "deploy" },
];

/** Build the About panel's pages and let the arrows, buttons and keys turn them. */
export function initAbout(labelSets: LabelSet[]): void {
  const panel = getElement("about");
  const aboutButton = getElement<HTMLButtonElement>("about-button");
  let pages: HTMLElement[] = [];
  let currentPage = 0;
  const showPage = (index: number) => {
    currentPage = Math.min(Math.max(index, 0), pages.length - 1);
    pages.forEach((page, pageIndex) => {
      page.hidden = pageIndex !== currentPage;
    });
    getElement("about-name").textContent = ABOUT.pages[currentPage];
    getElement("about-counter").textContent =
      `${currentPage + 1} / ${pages.length}`;
    getElement<HTMLButtonElement>("about-previous").disabled =
      currentPage === 0;
    getElement<HTMLButtonElement>("about-next").disabled =
      currentPage === pages.length - 1;
  };
  // Build the pages when About first opens, so the app starts without their figures
  const buildPages = () => {
    if (pages.length > 0) {
      return;
    }
    pages = [
      buildAtlasPage(),
      buildDesignPage(),
      buildAttributionPage(labelSets),
    ];
    getElement("about-pages").replaceChildren(...pages);
    linkParts(pages[1], DESIGN_LINKS);
    showPage(0);
  };
  onClick("about-previous", () => showPage(currentPage - 1));
  onClick("about-next", () => showPage(currentPage + 1));
  // Closing goes through the toolbar's button, which keeps its pressed state
  onClick("about-close", () => aboutButton.click());
  onClick("about-backdrop", () => aboutButton.click());
  // Arrow keys turn the pages and Escape closes the panel, before the map sees the keys
  document.addEventListener(
    "keydown",
    (event) => {
      if (panel.hidden || panel.classList.contains("leaving")) {
        return;
      }
      if (event.key === "ArrowRight") {
        showPage(currentPage + 1);
      } else if (event.key === "ArrowLeft") {
        showPage(currentPage - 1);
      } else if (event.key === "Escape") {
        aboutButton.click();
      } else {
        return;
      }
      event.preventDefault();
      event.stopPropagation();
    },
    { capture: true },
  );
  initPanelButton(aboutButton, panel, buildPages);
}

// PAGES

/** Build the page on what the atlas is, how it differs and what it does. */
function buildAtlasPage(): HTMLElement {
  const terms = ABOUT.terms
    .map(
      ([name, text]) =>
        `<div class="about-term"><dt>${name}</dt><dd>${text}</dd></div>`,
    )
    .join("");
  // The comparison shows each column's idea in a figure above its rows
  const comparison = buildTable(
    ABOUT.whyColumns,
    [
      [drawWhereItIs(), drawWhatCharacterizesIt()].map(
        (figure, i) =>
          `<figure class="about-figure">${figure}<figcaption>${ABOUT.whyCaptions[i]}</figcaption></figure>`,
      ),
      ...ABOUT.whyRows,
    ],
    "about-why",
  );
  // The words stand on the left, a search and the features fill the right
  const page = buildPage(
    "about-atlas",
    `
    <div class="about-column">
      <p class="about-description">${ABOUT.description}</p>
      ${comparison}
      ${buildSection(ABOUT.termsHeading, `<dl class="about-terms">${terms}</dl>`)}
    </div>
    <div class="about-column">
      ${buildSection(ABOUT.searchHeading, `<div class="about-features about-search">${drawSearchSteps()}</div>`, "about-search-section")}
      ${buildSection(ABOUT.featuresHeading, `<div class="about-features">${drawFeatures()}</div>`, "about-features-section")}
    </div>`,
  );
  fillSignatures(page);
  return page;
}

/** Build the page on the offline pipeline, what it produces and how it is served. */
function buildDesignPage(): HTMLElement {
  // Each stage takes one row of the page, numbered from zero
  const stages = ABOUT.pipelineStages
    .map(
      ([name, text], index) =>
        `<li class="about-stage" data-node="stage-${index}" style="grid-row: ${index + 2}"><span class="about-stage-number mono" data-node="number-${index}">${index}</span><div><b class="about-stage-name">${name}</b><span class="about-stage-text">${text}</span></div></li>`,
    )
    .join("");
  const quantizationFacts = ABOUT.quantizationStats
    .map(([value, label]) => buildFact(value, label))
    .join("");
  const evaluationFigures = [
    drawClassSignature(),
    drawBestF1(),
    drawCodebookF1(
      ABOUT.chartRows,
      ABOUT.chartSeries,
      ABOUT_CHART_MAX_F1,
      ABOUT_CHART_TICKS,
    ),
  ];
  const evaluationSteps = ABOUT.evaluationSteps
    .map(
      ([heading, text], i) =>
        `<div class="about-step"><h5 class="mono">${heading}</h5><figure class="about-figure">${evaluationFigures[i]}</figure><p>${text}</p></div>`,
    )
    .join("");
  // Serving's parts sit in the stages' rows, in two columns
  const servingNodes = ABOUT.servingNodes
    .map(
      ([node, name, text, row, column, style]) =>
        `<div class="about-node ${style}" data-node="${node}" style="grid-area: ${row} / ${column}"><b class="about-node-name">${name}</b><span class="about-node-text">${text}</span></div>`,
    )
    .join("");
  // Three columns read left to right, from the pipeline to its results to the browser
  const page = buildPage(
    "about-design",
    `
    <p class="about-column-head about-pipeline-head"><b>${ABOUT.offline[0]}</b> ${ABOUT.offline[1]}</p>
    <ol class="about-stages">${stages}</ol>
    <div class="about-results">
    <section class="about-result about-embeddings" data-node="embeddings">
      <h4>${ABOUT.embeddingsHeading}</h4>
      <figure class="about-figure">${drawEmbedding()}</figure>
    </section>
    <section class="about-result about-quantization" data-node="quantization">
      <h4>${ABOUT.quantizationHeading}</h4>
      <p>${ABOUT.quantizationLead}</p>
      <figure class="about-figure">${drawQuantization()}</figure>
      <ul class="about-facts">${quantizationFacts}</ul>
    </section>
    <section class="about-result about-evaluation" data-node="evaluation">
      <h4>${ABOUT.evaluationHeading}</h4>
      <div class="about-steps">${evaluationSteps}</div>
    </section>
    </div>
    <p class="about-column-head about-serving-head"><b>${ABOUT.online[0]}</b> ${ABOUT.online[1]}</p>
    <div class="about-serving">${servingNodes}</div>`,
  );
  fillSignatures(page);
  return page;
}

/** Build the page that lists the code and every data source with license and attribution. */
function buildAttributionPage(labelSets: LabelSet[]): HTMLElement {
  const page = buildPage(
    "about-attribution",
    buildTable(ABOUT.sourcesColumns, ABOUT.sources, "about-sources-table"),
  );
  // Label sets that share a source, attribution and changes share one row
  const groups = new Map<string, LabelSet[]>();
  for (const set of labelSets) {
    const key = `${set.url} ${set.attribution} ${set.changes}`;
    groups.set(key, [...(groups.get(key) ?? []), set]);
  }
  page.querySelector("tbody")?.append(
    ...[...groups.values()].map((sets) => {
      const [first] = sets;
      const link = createElement("a", "", first.source);
      link.href = first.url;
      const dataCell = createElement(
        "td",
        "",
        labelSetNames(sets.map((set) => set.name)),
      );
      dataCell.append(link);
      const row = createElement("tr");
      row.append(
        dataCell,
        createElement("td", "", first.license),
        createElement("td", "", first.attribution),
        createElement("td", "", first.changes),
      );
      return row;
    }),
  );
  return page;
}

// BUILDING BLOCKS

/** Make one page from its markup, hidden until it is turned to. */
function buildPage(id: string, html: string): HTMLElement {
  const page = createElement("article", "about-page");
  page.id = id;
  page.innerHTML = html;
  return page;
}

/** Put content under a small heading. */
function buildSection(heading: string, html: string, className = ""): string {
  return `<section class="about-section ${className}"><h3 class="mono">${heading}</h3>${html}</section>`;
}

/** Lay out rows of cells under column headings. */
function buildTable(
  columns: readonly string[],
  rows: readonly (readonly string[])[],
  className: string,
): string {
  const head = columns.map((column) => `<th>${column}</th>`).join("");
  const body = rows
    .map((row) => `<tr>${row.map((cell) => `<td>${cell}</td>`).join("")}</tr>`)
    .join("");
  return `<table class="${className}"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}

/** Show a number in front of what it counts. */
function buildFact(value: string, label: string): string {
  return `<li class="about-fact"><b class="about-fact-value">${value}</b>${label}</li>`;
}

/**
 * Draw an illustrative signature into each figure slot for one.
 *
 * A slot gives its place and size as x y width height, then the phase of its wave, and
 * may give the line's colour.
 */
function fillSignatures(page: HTMLElement): void {
  for (const slot of page.querySelectorAll<SVGGElement>("[data-signature]")) {
    const [x, y, width, height, phase] = (slot.dataset.signature ?? "")
      .split(" ")
      .map(Number);
    // A smooth wave over the 64 dimensions, shifted by the phase
    const values = Array.from(
      { length: 64 },
      (_, dimension) =>
        Math.sin(dimension / 5 + phase) +
        0.6 * Math.sin(dimension / 2.2 + 1 + 2 * phase),
    );
    const signature = drawSignature(values, width, height);
    signature.setAttribute("x", String(x));
    signature.setAttribute("y", String(y));
    signature.setAttribute("width", String(width));
    signature.setAttribute("height", String(height));
    if (slot.dataset.color) {
      signature.style.setProperty("--accent", slot.dataset.color);
    }
    slot.append(signature);
  }
}

// LINES BETWEEN PARTS

/** Draw the lines between a page's parts, and redraw them whenever the parts move. */
function linkParts(page: HTMLElement, links: Link[]): void {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.classList.add("about-links");
  svg.setAttribute("aria-hidden", "true");
  page.append(svg);
  // An arrowhead for each kind of line, in its colour
  const markers = ["flow", "detail", "serving", "deploy"]
    .map(
      (kind) =>
        `<marker id="link-${kind}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto"><path class="link-head-${kind}" d="M0 0L10 5L0 10z"/></marker>`,
    )
    .join("");
  const draw = () => {
    // The page is scaled with the interface, and the lines are drawn in its own pixels
    const pageBox = page.getBoundingClientRect();
    const scale = pageBox.width / page.offsetWidth;
    if (!scale) {
      return;
    }
    const find = (node: string) => {
      const box = page
        .querySelector(`[data-node="${node}"]`)
        ?.getBoundingClientRect();
      if (!box) {
        throw new Error(node);
      }
      const [left, top] = [
        (box.left - pageBox.left) / scale,
        (box.top - pageBox.top) / scale,
      ];
      const [width, height] = [box.width / scale, box.height / scale];
      return {
        left,
        top,
        right: left + width,
        bottom: top + height,
        x: left + width / 2,
        y: top + height / 2,
      };
    };
    const lines = links.map((link) => {
      const [from, to] = [find(link.from), find(link.to)];
      const [points, labelAt] = getLinkPoints(from, to, link);
      const path = `<path class="link link-${link.kind}" d="M${points.map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`).join("L")}" marker-end="url(#link-${link.kind})"/>`;
      const label = link.label
        ? `<text class="link-label link-label-${labelAt[2]}" x="${labelAt[0].toFixed(1)}" y="${labelAt[1].toFixed(1)}">${link.label}</text>`
        : "";
      return path + label;
    });
    svg.setAttribute("viewBox", `0 0 ${page.offsetWidth} ${page.offsetHeight}`);
    svg.innerHTML = `<defs>${markers}</defs>${lines.join("")}`;
  };
  // The parts move when the page is shown, the window is resized or the fonts arrive
  const observer = new ResizeObserver(draw);
  observer.observe(page);
  for (const node of page.querySelectorAll("[data-node]")) {
    observer.observe(node);
  }
  // The parts that lead to a result stand out like the lines
  for (const link of links.filter((link) => link.kind === "detail")) {
    page.querySelector(`[data-node="${link.from}"]`)?.classList.add("linked");
  }
}

/** The edges and centre of a part, in the page's own pixels. */
type Box = Record<"left" | "top" | "right" | "bottom" | "x" | "y", number>;

/**
 * Find the corners of a line from one part to another and where its label goes.
 *
 * Parts side by side are joined across, parts above each other up or down, and parts in
 * different rows and columns through the gap between the columns. A corner
 * line goes across first, then up or down.
 *
 * Returns:
 *   points: The line's corners, from the first part to the second (x and y in pixels).
 *   labelAt: The label's place and whether it sits above a line across or beside one up or down.
 */
function getLinkPoints(
  from: Box,
  to: Box,
  link: Link,
): [[number, number][], [number, number, "across" | "beside"]] {
  // Arrowheads stop just short of the part they point to
  const gap = 3;
  const verticalEnd = (x: number) =>
    to.top > from.y ? [x, to.top - gap] : [x, to.bottom + gap];
  if (link.corner) {
    const start: [number, number] = [
      to.x > from.x ? from.right : from.left,
      from.y,
    ];
    const end = verticalEnd(to.x) as [number, number];
    return [
      [start, [to.x, from.y], end],
      [(start[0] + to.x) / 2, from.y - 6, "across"],
    ];
  }
  // Parts that share some height are joined across, at the first part's centre if it can
  const sideBySide = from.bottom > to.top && from.top < to.bottom;
  if (sideBySide) {
    const y = Math.min(Math.max(from.y, to.top + 8), to.bottom - 8);
    const [startX, endX] =
      to.left >= from.right
        ? [from.right, to.left - gap]
        : [from.left, to.right + gap];
    return [
      [
        [startX, y],
        [endX, y],
      ],
      [(startX + endX) / 2, y - 6, "across"],
    ];
  }
  const [left, right] = [
    Math.max(from.left, to.left),
    Math.min(from.right, to.right),
  ];
  // Parts in different rows and columns are joined through the gap between the columns
  if (right <= left) {
    const [startX, endX] =
      to.left >= from.right
        ? [from.right, to.left - gap]
        : [from.left, to.right + gap];
    const middle = (startX + endX) / 2;
    const y = to.top > from.y ? to.top + 16 : to.bottom - 16;
    return [
      [
        [startX, from.y],
        [middle, from.y],
        [middle, y],
        [endX, y],
      ],
      [middle + 6, (from.y + y) / 2, "beside"],
    ];
  }
  // Parts above each other are joined at a place in their shared width
  const x = left + (right - left) * (link.at ?? 0.5);
  const start = to.top > from.y ? from.bottom : from.top;
  const end = verticalEnd(x);
  return [
    [[x, start], end as [number, number]],
    [x + 6, (start + end[1]) / 2, "beside"],
  ];
}

/** Run an action when an element is clicked. */
function onClick(id: string, action: () => void): void {
  getElement(id).addEventListener("click", action);
}
