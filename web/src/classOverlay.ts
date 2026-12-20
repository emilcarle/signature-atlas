import {
  type App,
  animate,
  type ClassTables,
  getLabelClass,
  retire,
  type ShownClass,
  type TileClasses,
} from "./app";
import {
  assignClassSlots,
  buildClassTable,
  getClassShares,
  loadClassScores,
} from "./classes";
import { replaceCloudAttribute } from "./cloudLayers";
import { createClassTexture } from "./codes";
import { blink } from "./feedback";
import type { LabelClass } from "./release";
import {
  AREA_ID,
  CLASS_OVERLAYS,
  MAX_SHOWN_CLASSES,
  NO_CLASS,
} from "./settings";
import { type CodeTile, getTileKey } from "./tiles";
import { runInWorker, setWorkerClassTables } from "./workers";

/** Return the active classes, in the order of the release's classes. */
function listActiveClasses(app: App): LabelClass[] {
  return app.labels.classes.filter(({ key }) => app.activeClasses.has(key));
}

/** Tell whether few enough classes are active to colour each with its own colour. */
export function areClassOverlaysAvailable(app: App): boolean {
  const count = app.activeClasses.size;
  return count > 0 && count <= MAX_SHOWN_CLASSES;
}

/**
 * List the classes that the class overlays and the cloud labels show, with their slots.
 *
 * With at most MAX_SHOWN_CLASSES active classes, these are the active classes in their
 * colour slots. With more, they are the active classes with the largest shares of the
 * cloud's pixels, numbered by share, since then no class overlay is available.
 */
export function listShownClasses(app: App): ShownClass[] {
  const activeKeys = listActiveClasses(app).map(({ key }) => key);
  if (activeKeys.length <= MAX_SHOWN_CLASSES) {
    return activeKeys.map((key) => ({
      key,
      slot: app.classSlots.get(key) ?? NO_CLASS,
    }));
  }
  // The API lists the classes with the largest share first
  return (app.cloud?.positions?.classes ?? [])
    .filter(({ key, share }) => share > 0 && app.activeClasses.has(key))
    .slice(0, MAX_SHOWN_CLASSES)
    .map(({ key }, rank) => ({ key, slot: rank }));
}

/** Tell whether the page shows anything that needs the shown classes' scores. */
function needsClassTables(app: App): boolean {
  return CLASS_OVERLAYS.includes(app.overlay) || app.cloud !== null;
}

/**
 * Load the shown classes' scores when the page needs them, then recolour the map and
 * the cloud.
 */
export function refreshClasses(app: App): void {
  const shown = listShownClasses(app);
  const key = JSON.stringify(shown);
  if (!needsClassTables(app) || app.classTables?.key === key) {
    updatePointClasses(app);
    return;
  }
  const request = ++app.latestClassTables;
  loadShownClassTables(app)
    .then((classTables) => {
      if (request !== app.latestClassTables) {
        return;
      }
      app.classTables = classTables;
      setWorkerClassTables(classTables.tables);
      // The map recomputes the tiles it draws, the cloud its points
      updatePointClasses(app);
      app.onChange();
      animate(app);
    })
    .catch(app.onError);
}

/** Load the shown classes' scores and build their tables, or reuse the loaded ones. */
export async function loadShownClassTables(app: App): Promise<ClassTables> {
  const shown = listShownClasses(app);
  const key = JSON.stringify(shown);
  if (app.classTables?.key === key) {
    return app.classTables;
  }
  const scores = await Promise.all(
    shown.map((shownClass) =>
      loadClassScores(AREA_ID, shownClass.key, app.metadata),
    ),
  );
  return {
    key,
    shown,
    tables: shown.map((shownClass, i) =>
      buildClassTable(
        getLabelClass(app, shownClass.key),
        scores[i],
        shownClass.slot,
        app.metadata,
      ),
    ),
  };
}

/**
 * Update the colour slots after the active classes changed, and leave a class overlay
 * that is no longer available.
 */
export function changeActiveClasses(app: App): void {
  app.classSlots = assignClassSlots(app.classSlots, listActiveClasses(app));
  if (CLASS_OVERLAYS.includes(app.overlay) && !areClassOverlaysAvailable(app)) {
    blink(document.querySelector(`#overlays [data-overlay="${app.overlay}"]`));
    app.overlay = app.fallbackOverlay;
  }
  refreshClasses(app);
  app.onChange();
  animate(app);
}

// TILE CLASSES

/**
 * Ask a worker for a tile's most probable shown classes, and upload them.
 *
 * The worker uses the class tables that it holds, which are app.classTables.
 */
function requestTileClasses(
  app: App,
  tileClasses: TileClasses,
  onArrival: () => void,
): void {
  const { classTables } = app;
  if (!classTables) {
    return;
  }
  const request = ++app.latestTileClasses;
  tileClasses.requested = request;
  tileClasses.tablesKey = classTables.key;
  const { tile } = tileClasses;
  runInWorker("findTileClasses", { rgba: tile.rgba, metadata: app.metadata })
    .then((pixelClasses) => {
      const key = getTileKey(tile.level, tile.col, tile.row);
      if (
        app.tileClasses.get(key) !== tileClasses ||
        tileClasses.requested !== request ||
        !app.gpu
      ) {
        return;
      }
      tileClasses.drawn = request;
      if (tileClasses.texture) {
        tileClasses.texture.writeData(pixelClasses);
      } else {
        const size = app.metadata.tile_size_px;
        tileClasses.texture = createClassTexture(
          app.gpu.device,
          pixelClasses,
          size,
          size,
        );
      }
      onArrival();
      animate(app);
    })
    .catch(() => {});
}

/** Tell whether a tile's classes are not computed yet for any set of shown classes. */
export function areTileClassesPending(app: App, tile: CodeTile): boolean {
  const key = getTileKey(tile.level, tile.col, tile.row);
  return !app.tileClasses.get(key)?.texture;
}

/**
 * Return a tile's classes, and compute them when the map first needs the tile or when
 * the shown classes have changed since. The page calls onArrival when newly computed
 * classes have arrived.
 */
export function getTileClasses(
  app: App,
  tile: CodeTile,
  onArrival: () => void,
): TileClasses | null {
  const { classTables } = app;
  if (!classTables) {
    return null;
  }
  const key = getTileKey(tile.level, tile.col, tile.row);
  const existing = app.tileClasses.get(key);
  if (existing) {
    // Keep the old classes on show until the new ones arrive
    if (existing.tablesKey !== classTables.key) {
      requestTileClasses(app, existing, onArrival);
    }
    return existing;
  }
  const tileClasses: TileClasses = {
    tile,
    tablesKey: classTables.key,
    texture: null,
    requested: 0,
    drawn: 0,
  };
  app.tileClasses.set(key, tileClasses);
  requestTileClasses(app, tileClasses, onArrival);
  return tileClasses;
}

/** Free a tile's classes when the tile itself leaves the cache. */
export function freeTileClasses(app: App, tile: CodeTile): void {
  const key = getTileKey(tile.level, tile.col, tile.row);
  retire(app, app.tileClasses.get(key)?.texture);
  app.tileClasses.delete(key);
}

// CLOUD CLASSES

/** Find the most probable shown class of each cloud point, unless already found. */
function updatePointClasses(app: App): void {
  const { cloud, classTables } = app;
  if (!cloud || !classTables || cloud.classKey === classTables.key) {
    return;
  }
  const { key, shown } = classTables;
  cloud.classKey = key;
  runInWorker("findPointClasses", {
    codes: cloud.points.codes,
    inverseLengths: cloud.points.inverseLengths,
    tables: classTables.tables,
    metadata: app.metadata,
  })
    .then((pointClasses) => {
      if (app.cloud !== cloud || cloud.classKey !== key) {
        return;
      }
      cloud.pointClasses = pointClasses;
      cloud.classShares = getClassShares(pointClasses);
      cloud.shownClasses = shown;
      cloud.classPlaces = null;
      cloud.data = replaceCloudAttribute(cloud.data, "getClasses", {
        value: pointClasses,
        size: 2,
        normalized: true,
      });
      app.onChange();
      animate(app);
    })
    .catch(app.onError);
}
