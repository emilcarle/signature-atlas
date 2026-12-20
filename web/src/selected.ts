import { type App, animate, type Cell, flyTo } from "./app";
import { loadClassScores } from "./classes";
import { changeActiveClasses } from "./classOverlay";
import { flyToCloudPoints } from "./cloudView";
import { type Bounds, frameViewState } from "./scene";
import { runSearch } from "./search";
import { findPolygonProblem, getCellRing, getRingBounds } from "./selection";
import {
  AREA_ID,
  CELLS_BIT,
  FLIGHT_FILL_SHARE,
  FLIGHT_S,
  SELECTION_MAX_CELLS,
  SELECTION_MAX_CLASSES,
} from "./settings";
import { cellLimit, signatureLimit, TEXT } from "./text";
import { refreshCloud, updateCloudMarks } from "./transition";

async function changeSelection(app: App): Promise<void> {
  // A tooltip on a part of the selection may describe a part that changed
  if (app.inspection && app.inspection.target.kind !== "pixel") {
    app.inspection = null;
  }
  updateCloudMarks(app).catch(app.onError);
  app.onChange();
  animate(app);
  await runSearch(app).catch(app.onError);
  refreshCloud(app);
}

export function closeDraft(app: App): void {
  const finished = app.draft;
  if (!finished) {
    return;
  }
  const problem = findPolygonProblem(app.polygons, finished);
  if (problem) {
    app.onError(problem);
    return;
  }
  app.draft = null;
  app.polygons = [...app.polygons, finished];
  changeSelection(app);
}

/** Add a clicked cell to the selection, or remove it if it is selected already. */
export function toggleCell(app: App, cell: Cell): void {
  const isSame = (other: Cell) =>
    other.level === cell.level &&
    other.col === cell.col &&
    other.row === cell.row;
  if (app.cells.some(isSame)) {
    app.cells = app.cells.filter((other) => !isSame(other));
  } else if (app.cells.length >= SELECTION_MAX_CELLS) {
    app.onError(cellLimit(SELECTION_MAX_CELLS));
    return;
  } else {
    app.cells = [...app.cells, cell];
  }
  changeSelection(app);
}

export function clearCells(app: App): void {
  app.cells = [];
  changeSelection(app);
}

export function removePolygon(app: App, index: number): void {
  app.polygons = app.polygons.filter((_, i) => i !== index);
  changeSelection(app);
}

export function clearPolygons(app: App): void {
  app.polygons = [];
  changeSelection(app);
}

export async function addClass(app: App, key: string): Promise<void> {
  if (app.classes.some((selected) => selected.key === key)) {
    return;
  }
  if (app.classes.length >= SELECTION_MAX_CLASSES) {
    app.onError(signatureLimit(SELECTION_MAX_CLASSES));
    return;
  }
  try {
    const scores = await loadClassScores(AREA_ID, key, app.metadata);
    if (
      app.classes.length < SELECTION_MAX_CLASSES &&
      !app.classes.some((selected) => selected.key === key)
    ) {
      app.classes = [...app.classes, { key, scores }];
      await changeSelection(app);
    }
  } catch (error) {
    app.onError(
      `${TEXT.signatureFailed} ${error instanceof Error ? error.message : error}`,
    );
  }
}

export function removeClass(app: App, key: string): void {
  app.classes = app.classes.filter((selected) => selected.key !== key);
  changeSelection(app);
}

export function clearClasses(app: App): void {
  app.classes = [];
  changeSelection(app);
}

export function clearSelection(app: App): void {
  app.draft = null;
  app.polygons = [];
  app.cells = [];
  app.classes = [];
  app.inspection = null;
  changeSelection(app);
}

/** Switch a class on or off for the class overlays, tooltips and cloud labels. */
export function toggleActiveClass(app: App, key: string): void {
  if (app.activeClasses.has(key)) {
    app.activeClasses.delete(key);
  } else {
    app.activeClasses.add(key);
  }
  changeActiveClasses(app);
}

/** Switch off every class of a label set if all are on, and otherwise switch all on. */
export function toggleLabelSet(app: App, setId: string): void {
  const keys = app.labels.classes
    .filter(({ label_set }) => label_set === setId)
    .map(({ key }) => key);
  const allActive = keys.every((key) => app.activeClasses.has(key));
  for (const key of keys) {
    if (allActive) {
      app.activeClasses.delete(key);
    } else {
      app.activeClasses.add(key);
    }
  }
  changeActiveClasses(app);
}

function flyToBounds(app: App, [left, bottom, right, top]: Bounds): void {
  flyTo(
    app,
    frameViewState(
      [(left + right) / 2, (bottom + top) / 2, 0],
      Math.max(right - left, app.metadata.pixel_size_m * 20),
      Math.max(top - bottom, app.metadata.pixel_size_m * 20),
      FLIGHT_FILL_SHARE,
      { rotationX: 90, minRotationX: 90 },
    ),
    FLIGHT_S,
  );
}

export function zoomToPolygon(app: App, index: number): void {
  if (app.cloud) {
    flyToCloudPoints(app, index);
  } else if (!app.transition) {
    flyToBounds(app, getRingBounds([app.polygons[index]]));
  }
}

export function zoomToCells(app: App): void {
  if (app.cloud) {
    flyToCloudPoints(app, CELLS_BIT);
  } else if (!app.transition && app.cells.length > 0) {
    flyToBounds(
      app,
      getRingBounds(app.cells.map((cell) => getCellRing(app.metadata, cell))),
    );
  }
}
