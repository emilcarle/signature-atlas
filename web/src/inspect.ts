import { fetchPixelInfo, fetchSelectionSearch } from "./api";
import {
  type App,
  animate,
  type ClassValue,
  type Inspection,
  type InspectTarget,
} from "./app";
import { loadClassScores } from "./classes";
import { getPointPlace } from "./cloudView";
import { findClassMakeup } from "./makeup";
import { findLoadedTile } from "./map";
import type { Place } from "./scene";
import {
  buildSelectionPolygons,
  getRingBounds,
  isInsideRing,
} from "./selection";
import { AREA_ID, SLIDER_STEPS, TOOLTIP_CLASS_COUNT } from "./settings";
import { getSimilarityPosition } from "./slider";
import { TEXT } from "./text";
import {
  getInverseLength,
  getInverseLengthByte,
  getSimilarity,
  readTilePixel,
  splitPackedId,
} from "./tiles";

/** Where a tooltip points: a place in the scene or a point on the screen. */
export type TooltipAnchor =
  | { place: Place; screen?: never }
  | { screen: [number, number]; place?: never };

// The signature of each polygon or set of clicked pixels searched on its own, by its body
const partSignatures = new Map<string, Promise<number[]>>();

/** Search a polygon or the clicked pixels on their own, once, for their signature. */
function loadPartSignature(app: App, target: InspectTarget): Promise<number[]> {
  const polygons =
    target.kind === "polygon"
      ? buildSelectionPolygons([app.polygons[target.index]], app.metadata)
      : null;
  const cells =
    target.kind === "cells"
      ? app.cells.map(({ level, col, row }): [number, number, number] => [
          level,
          col,
          row,
        ])
      : [];
  const key = JSON.stringify([polygons, cells]);
  const cached = partSignatures.get(key);
  if (cached) {
    return cached;
  }
  const load = fetchSelectionSearch(
    AREA_ID,
    polygons,
    cells,
    [],
    app.metadata,
  ).then(({ query }) => query);
  // Forget a failed search, so the next inspection tries again
  load.catch(() => partSignatures.delete(key));
  partSignatures.set(key, load);
  return load;
}

/** Open a tooltip on a target, with what is known at once, and return its number. */
function openInspection(
  app: App,
  target: InspectTarget,
  anchor: TooltipAnchor,
  known: Partial<Inspection> = {},
): number {
  const number = ++app.latestInspection;
  app.inspection = {
    target,
    place: anchor.place ?? null,
    screen: anchor.screen ?? null,
    similarity: null,
    signature: null,
    classes: null,
    loaded: false,
    ...known,
  };
  app.onChange();
  animate(app);
  return number;
}

/** Fill in an open tooltip once its details arrive, unless another one replaced it. */
function fillInspection(
  app: App,
  number: number,
  details: Promise<Partial<Inspection>>,
): void {
  details
    .then((found) => {
      if (number === app.latestInspection && app.inspection) {
        Object.assign(app.inspection, found, { loaded: true });
        app.onChange();
      }
    })
    .catch((error: unknown) => {
      if (number === app.latestInspection) {
        app.inspection = null;
        app.onError(
          `${TEXT.inspectFailed} ${error instanceof Error ? error.message : error}`,
        );
      }
    });
}

/** Return a pixel's place on the slider in percent, or null without a search. */
function getPixelSimilarity(
  app: App,
  id: number,
  inverseLengthByte: number,
): number | null {
  const { search } = app;
  if (!search) {
    return null;
  }
  const [stage1Code, stage2Code] = splitPackedId(id, app.metadata);
  const position = getSimilarityPosition(
    getSimilarity(
      search.scores,
      app.metadata,
      stage1Code,
      stage2Code,
      getInverseLength(inverseLengthByte, app.metadata),
    ),
    search.table,
  );
  return Math.min(Math.max((position / SLIDER_STEPS) * 100, 0), 100);
}

function inspectPixel(
  app: App,
  place: Place,
  id: number,
  inverseLengthByte: number,
): void {
  const number = openInspection(
    app,
    { kind: "pixel" },
    { place },
    {
      similarity: getPixelSimilarity(app, id, inverseLengthByte),
    },
  );
  fillInspection(
    app,
    number,
    fetchPixelInfo(AREA_ID, id, inverseLengthByte).then((info) => ({
      signature: info.signature,
      classes: info.classes.map(({ key, similarity }) => ({
        key,
        value: similarity,
      })),
    })),
  );
}

/**
 * Open the tooltip of a polygon, the clicked pixels or a class.
 *
 * A polygon and the clicked pixels show their own signature and the classes that their
 * ground mostly belongs to. A class shows its own signature.
 */
export function inspectPart(
  app: App,
  target: InspectTarget,
  anchor: TooltipAnchor,
): void {
  if (target.kind === "class") {
    const classNumber = openInspection(app, target, anchor, { classes: [] });
    fillInspection(
      app,
      classNumber,
      loadClassScores(AREA_ID, target.key, app.metadata).then(
        ({ signature }) => ({ signature }),
      ),
    );
    return;
  }
  const number = openInspection(app, target, anchor);
  const ring = target.kind === "polygon" ? app.polygons[target.index] : null;
  fillInspection(
    app,
    number,
    Promise.all([
      loadPartSignature(app, target),
      findClassMakeup(app, ring),
    ]).then(([signature, classes]) => ({ signature, classes })),
  );
}

/**
 * Inspect the map at a point: the last drawn polygon that holds it, or else its pixel.
 *
 * Returns whether the point lies on a polygon or a loaded pixel of the area.
 */
export function inspectMapPoint(app: App, point: [number, number]): boolean {
  const index = app.polygons.findLastIndex((ring) => {
    const [left, bottom, right, top] = getRingBounds([ring]);
    return (
      point[0] >= left &&
      point[0] <= right &&
      point[1] >= bottom &&
      point[1] <= top &&
      isInsideRing(point, ring)
    );
  });
  if (index >= 0) {
    inspectPart(
      app,
      { kind: "polygon", index },
      { place: [point[0], point[1], 0] },
    );
    return true;
  }
  const found = findLoadedTile(app, point);
  if (!found?.tile) {
    return false;
  }
  const { id, inverseLengthByte } = readTilePixel(
    found.tile,
    found.pixel[0],
    found.pixel[1],
  );
  inspectPixel(app, [point[0], point[1], 0], id, inverseLengthByte);
  return true;
}

export function inspectCloudPoint(app: App, point: number): void {
  const { cloud } = app;
  const place = getPointPlace(app, point);
  if (!cloud || !place) {
    return;
  }
  inspectPixel(
    app,
    place,
    (cloud.points.codes[2 * point] << app.metadata.stage2_bits) |
      cloud.points.codes[2 * point + 1],
    getInverseLengthByte(cloud.points.inverseLengths[point], app.metadata),
  );
}

/**
 * List the classes that a tooltip names: a pixel's active classes by similarity, or the
 * shown classes that a part's ground mostly belongs to.
 */
export function listTooltipClasses(app: App): ClassValue[] {
  return (app.inspection?.classes ?? [])
    .filter(({ key }) => app.activeClasses.has(key))
    .slice(0, TOOLTIP_CLASS_COUNT);
}
