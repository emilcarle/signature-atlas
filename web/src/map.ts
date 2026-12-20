import type { Layer, Viewport } from "@deck.gl/core";
import {
  type App,
  animate,
  type Cell,
  clamp01,
  clock,
  easeInOut,
  isOnMap,
} from "./app";
import { areTileClassesPending, getTileClasses } from "./classOverlay";
import type { CodeExtensionProps } from "./codes";
import {
  chooseImageryZoom,
  findImageryTiles,
  getImageryAncestorKeys,
  getImageryKey,
  type ImageryTile,
  loadImageryTile,
} from "./imagery";
import {
  backgroundLayer,
  codeTileLayer,
  draftLayers,
  getFrameAround,
  hoverCellLayers,
  imageryTileLayer,
  selectionLayers,
} from "./mapLayers";
import { type Bounds, visibleBounds } from "./scene";
import { getSearchProps } from "./search";
import {
  findPixel,
  getCellRing,
  getPixelBounds,
  getRingArea,
  getRingTop,
} from "./selection";
import {
  AREA_ID,
  CLASS_OVERLAYS,
  MAP_LABEL_HEIGHT_PX,
  MAP_LABEL_MAX,
  MAP_LABEL_WIDTH_PX,
  NO_CODE_ID,
  POLYGON_CLOSE_PX,
  STAND_IN_LEVEL_STEP,
  STAND_IN_MARGIN_SHARE,
  TILE_FADE_S,
  TILE_LOAD_DELAY_MS,
  TILE_REVEAL_WAIT_MS,
} from "./settings";
import { polygonName } from "./text";
import {
  type CodeTile,
  chooseLevel,
  findEmptyTiles,
  findVisibleTiles,
  getAncestorKeys,
  getChildTiles,
  getInverseLength,
  getTileBounds,
  getTileKey,
  loadCodeTile,
  readTilePixel,
  splitPackedId,
} from "./tiles";

export type MapLabel = {
  x: number;
  y: number;
  text: string;
};

function getTileFade(shownAt: number, now: number): number {
  return easeInOut(clamp01((now - shownAt) / TILE_FADE_S));
}

export function isDesaturated(app: App): boolean {
  return app.overlay !== "trueColour";
}

/** Tell whether the overlay shows classes, which each code tile needs to be shown. */
function paintsClasses(app: App): boolean {
  return CLASS_OVERLAYS.includes(app.overlay);
}

/** Reveal a view that waited for its tiles' classes once the last of them arrive. */
function showTileClasses(app: App): void {
  if (!app.map.viewShown && isViewLoaded(app)) {
    revealTiles(app);
  }
}

/**
 * Find the classes of every loaded tile that the view or its stand-ins need, unless
 * they are found already.
 */
function requestNeededTileClasses(app: App): void {
  if (!paintsClasses(app)) {
    return;
  }
  for (const tile of app.codeTiles.listNeeded()) {
    getTileClasses(app, tile, () => showTileClasses(app));
  }
}

export function showTile(app: App, tile: CodeTile | ImageryTile): void {
  // A code tile's classes are found as soon as the tile loads
  if ("png" in tile) {
    requestNeededTileClasses(app);
  }
  app.map.waitingTiles.add(tile);
  if (app.map.viewShown || isViewLoaded(app)) {
    revealTiles(app);
  }
}

function isCoarsestLoaded(app: App): boolean {
  return app.metadata.tiles[app.coarsestLevel].every(([col, row]) =>
    app.codeTiles.get(getTileKey(app.coarsestLevel, col, row)),
  );
}

function isViewLoaded(app: App): boolean {
  const { map } = app;
  // Under a class overlay a code tile also waits for its classes
  return (
    map.neededCodeTiles.every(([col, row]) => {
      const tile = app.codeTiles.get(getTileKey(map.level, col, row));
      return (
        tile !== undefined &&
        !(paintsClasses(app) && areTileClassesPending(app, tile))
      );
    }) &&
    isCoarsestLoaded(app) &&
    map.neededImageryTiles.every(([x, y]) =>
      app.imageryTiles.get(getImageryKey(map.imageryZoom, x, y)),
    ) &&
    app.backdropTiles.every(([x, y]) =>
      app.imageryTiles.get(getImageryKey(app.backdropZoom, x, y)),
    )
  );
}

function revealTiles(app: App): void {
  const now = clock();
  for (const tile of app.map.waitingTiles) {
    tile.shownAt = now;
  }
  app.map.waitingTiles.clear();
  app.map.viewShown = true;
  window.clearTimeout(app.map.revealTimer);
  app.map.fadesUntil = Math.max(app.map.fadesUntil, now + TILE_FADE_S);
  animate(app);
}

function imageryLayers(app: App, opacity: number, now: number): Layer[] {
  if (!isCoarsestLoaded(app)) {
    return [];
  }
  const { map } = app;
  const needed: ImageryTile[] = [];
  const standIns = new Map<string, ImageryTile>();
  for (const [x, y] of map.neededImageryTiles) {
    const tile = app.imageryTiles.get(getImageryKey(map.imageryZoom, x, y));
    if (tile) {
      needed.push(tile);
      if (getTileFade(tile.shownAt, now) >= 1) {
        continue;
      }
    }
    const standIn = getImageryAncestorKeys(map.imageryZoom, x, y)
      .map((key) => app.imageryTiles.get(key))
      .find((ancestor) => ancestor && ancestor.shownAt <= now);
    if (standIn) {
      standIns.set(getImageryKey(standIn.z, standIn.x, standIn.y), standIn);
    }
  }
  // The view's own tiles cover the view once all of them have faded in, and then the
  // backdrop under them is left out
  const isViewCovered =
    needed.length === map.neededImageryTiles.length &&
    needed.every((tile) => getTileFade(tile.shownAt, now) >= 1);
  const backdrop = isViewCovered
    ? []
    : app.backdropTiles
        .map(([x, y]) =>
          app.imageryTiles.get(getImageryKey(app.backdropZoom, x, y)),
        )
        .filter((tile) => tile !== undefined);
  const layers = new Map<string, Layer>();
  for (const tile of [
    ...backdrop,
    ...[...standIns.values()].sort((a, b) => a.z - b.z),
    ...needed,
  ]) {
    const key = getImageryKey(tile.z, tile.x, tile.y);
    if (!layers.has(key)) {
      layers.set(
        key,
        imageryTileLayer(
          tile,
          isDesaturated(app),
          opacity * getTileFade(tile.shownAt, now),
        ),
      );
    }
  }
  return [...layers.values()];
}

function codeLayers(app: App, opacity: number, now: number): Layer[] {
  const { map, metadata, gpu } = app;
  const props = getSearchProps(app, now);
  // Classes of the view's tiles and their stand-ins are found before the tiles are
  // drawn, for example after the shown classes changed
  requestNeededTileClasses(app);
  const resolutionShare = app.scene.getResolutionShare();
  const getTileProps = (
    tile: CodeTile,
    fade: number,
    coverFade: number,
  ): CodeExtensionProps => {
    // Only the class overlays need the tile's classes
    const tileClasses = paintsClasses(app)
      ? getTileClasses(app, tile, () => showTileClasses(app))
      : null;
    return {
      ...props,
      classTexture: tileClasses?.texture ?? gpu?.emptyClasses ?? null,
      contentOpacity: opacity * fade,
      resolutionShare,
      coverFade,
    };
  };
  const loadedLayer = (tile: CodeTile, fade = 1, coverFade = 0) =>
    codeTileLayer(tile, getTileProps(tile, fade, coverFade));
  // Stand-ins for a tile of the view, which fade out while that tile fades in by
  // coverFade
  const standInLayers = (col: number, row: number, coverFade = 0): Layer[] => {
    const children = map.level > 0 ? getChildTiles(col, row) : [];
    const loadedChildren = children
      .map(([childCol, childRow]) =>
        app.codeTiles.get(getTileKey(map.level - 1, childCol, childRow)),
      )
      .filter(
        (child): child is CodeTile =>
          child !== undefined && child.shownAt <= now,
      );
    const childLayers = loadedChildren.map((child) =>
      loadedLayer(child, getTileFade(child.shownAt, now), coverFade),
    );
    if (children.length > 0 && loadedChildren.length === children.length) {
      return childLayers;
    }
    const standIn = getAncestorKeys(metadata, map.level, col, row)
      .map((key) => app.codeTiles.get(key))
      .find((ancestor) => ancestor && ancestor.shownAt <= now);
    const coarser = standIn
      ? [
          codeTileLayer(standIn, getTileProps(standIn, 1, coverFade), {
            level: map.level,
            col,
            row,
            bounds: getTileBounds(metadata, map.level, col, row),
          }),
        ]
      : [];
    return [...coarser, ...childLayers];
  };
  const layers = map.neededCodeTiles.flatMap(([col, row]): Layer[] => {
    const tile = app.codeTiles.get(getTileKey(map.level, col, row));
    if (!tile) {
      return standInLayers(col, row);
    }
    const fade = getTileFade(tile.shownAt, now);
    // A coarser tile shows its classes underneath until the tile has its own. Its
    // classes are asked for first, since stand-ins are drawn first.
    const waitsForClasses =
      paintsClasses(app) && areTileClassesPending(app, tile);
    // Stand-ins fade out under the tile only while it shows the same as them, not while
    // it still waits for its classes
    const under =
      fade < 1 || waitsForClasses
        ? standInLayers(col, row, waitsForClasses ? 0 : fade)
        : [];
    return [...under, loadedLayer(tile, under.length > 0 ? fade : 1)];
  });
  return layers;
}

export function mapLayers(app: App, opacity: number, now: number): Layer[] {
  const emptySquares = app.map.emptyTiles.map(([col, row]) =>
    getTileBounds(app.metadata, app.map.level, col, row),
  );
  return [
    ...imageryLayers(app, opacity, now),
    backgroundLayer([...getFrameAround(app.rasterBounds), ...emptySquares]),
    ...codeLayers(app, opacity, now),
    ...selectionLayers(
      [
        ...app.polygons,
        ...app.cells.map((cell) => getCellRing(app.metadata, cell)),
      ],
      opacity,
    ),
  ];
}

/** Draw the polygon being drawn and the hovered pixel, which follow the pointer. */
export function pointerLayers(app: App): Layer[] {
  if (!isOnMap(app)) {
    return [];
  }
  const layers: Layer[] = [];
  if (app.draft) {
    layers.push(...draftLayers(app.draft, app.pointer, isNearFirstVertex(app)));
  }
  if (app.pointer && app.tool !== "polygon") {
    const cell = findHoveredPixel(app, app.pointer);
    if (cell) {
      layers.push(...hoverCellLayers(cell));
    }
  }
  return layers;
}

export function listPolygonLabels(app: App): MapLabel[] {
  const viewport = app.map.viewport;
  if (!isOnMap(app) || !viewport) {
    return [];
  }
  const candidates = app.polygons.map((ring, i) => {
    const top = getRingTop(ring);
    const [x, y] = viewport.project([top[0], top[1], 0]);
    return { x, y, text: polygonName(i), area: Math.abs(getRingArea(ring)), i };
  });
  const placed: typeof candidates = [];
  for (const candidate of candidates.sort((a, b) => b.area - a.area)) {
    const covers = placed.some(
      (label) =>
        Math.abs(label.x - candidate.x) < MAP_LABEL_WIDTH_PX &&
        Math.abs(label.y - candidate.y) < MAP_LABEL_HEIGHT_PX,
    );
    if (!covers && placed.length < MAP_LABEL_MAX) {
      placed.push(candidate);
    }
  }
  return placed
    .sort((a, b) => a.i - b.i)
    .map(({ x, y, text }) => ({ x, y, text }));
}

export function setMapViewport(app: App, viewport: Viewport): void {
  const { map, metadata } = app;
  map.viewport = viewport;
  map.view = visibleBounds(viewport);
  map.level = chooseLevel(metadata, viewport.zoom);
  map.neededCodeTiles = findVisibleTiles(metadata, map.level, map.view);
  map.emptyTiles = findEmptyTiles(
    metadata,
    app.releaseTiles,
    map.level,
    map.view,
  );
  map.imageryZoom = chooseImageryZoom(app.projection, viewport.zoom);
  map.neededImageryTiles = findImageryTiles(
    app.projection,
    app.rasterBounds,
    map.view,
    map.imageryZoom,
  );
}

export function showViewport(app: App, viewport: Viewport): void {
  if (!isOnMap(app)) {
    return;
  }
  setMapViewport(app, viewport);
  app.draw();
  window.clearTimeout(app.map.loadTimer);
  app.map.loadTimer = window.setTimeout(
    () => loadTiles(app),
    TILE_LOAD_DELAY_MS,
  );
}

export function loadTiles(app: App): void {
  const { gpu, map, metadata } = app;
  if (!gpu) {
    return;
  }
  // The view grown by a margin on each side, where coarser tiles stand in for tiles that
  // a pan brings into view before they load
  const [left, bottom, right, top] = map.view;
  const marginX = STAND_IN_MARGIN_SHARE * (right - left);
  const marginY = STAND_IN_MARGIN_SHARE * (top - bottom);
  const surroundings: Bounds = [
    left - marginX,
    bottom - marginY,
    right + marginX,
    top + marginY,
  ];
  const standInLevel = Math.min(
    map.level + STAND_IN_LEVEL_STEP,
    app.coarsestLevel,
  );
  const standInZoom = Math.max(
    map.imageryZoom - STAND_IN_LEVEL_STEP,
    app.backdropZoom,
  );
  const requestCodeTile = (level: number, col: number, row: number) => ({
    key: getTileKey(level, col, row),
    load: (signal: AbortSignal) =>
      loadCodeTile(gpu.device, metadata, AREA_ID, level, col, row, signal),
  });
  app.codeTiles.need([
    ...map.neededCodeTiles.map(([col, row]) =>
      requestCodeTile(map.level, col, row),
    ),
    ...findVisibleTiles(metadata, standInLevel, surroundings).map(
      ([col, row]) => requestCodeTile(standInLevel, col, row),
    ),
    ...metadata.tiles[app.coarsestLevel].map(([col, row]) =>
      requestCodeTile(app.coarsestLevel, col, row),
    ),
  ]);
  const requestImageryTile = (z: number, x: number, y: number) => ({
    key: getImageryKey(z, x, y),
    load: (signal: AbortSignal) =>
      loadImageryTile(gpu.device, app.projection, z, x, y, signal),
  });
  app.imageryTiles.need([
    ...map.neededImageryTiles.map(([x, y]) =>
      requestImageryTile(map.imageryZoom, x, y),
    ),
    ...findImageryTiles(
      app.projection,
      app.rasterBounds,
      surroundings,
      standInZoom,
    ).map(([x, y]) => requestImageryTile(standInZoom, x, y)),
    ...app.backdropTiles.map(([x, y]) =>
      requestImageryTile(app.backdropZoom, x, y),
    ),
  ]);
  map.viewShown = false;
  window.clearTimeout(map.revealTimer);
  map.revealTimer = window.setTimeout(
    () => revealTiles(app),
    TILE_REVEAL_WAIT_MS,
  );
  if (isViewLoaded(app)) {
    revealTiles(app);
  }
}

export function findLoadedTile(
  app: App,
  point: [number, number],
): { tile: CodeTile | null; pixel: [number, number] } | null {
  const { metadata } = app;
  const size = metadata.tile_size_px;
  for (let level = app.map.level; level <= app.coarsestLevel; level++) {
    const pixel = findPixel(metadata, level, point);
    if (!pixel) {
      return null;
    }
    const key = getTileKey(
      level,
      Math.floor(pixel[0] / size),
      Math.floor(pixel[1] / size),
    );
    if (!app.releaseTiles.has(key)) {
      return null;
    }
    const tile = app.codeTiles.get(key);
    if (tile) {
      const inside: [number, number] = [pixel[0] % size, pixel[1] % size];
      return readTilePixel(tile, inside[0], inside[1]).id !== NO_CODE_ID
        ? { tile, pixel: inside }
        : null;
    }
  }
  return { tile: null, pixel: [0, 0] };
}

/** Find the pixel of the drawn level under a point as a cell, or null off the area. */
export function findMapCell(app: App, point: [number, number]): Cell | null {
  const found = findLoadedTile(app, point);
  if (!found?.tile) {
    return null;
  }
  const { tile, pixel } = found;
  const { metadata } = app;
  const { id, inverseLengthByte } = readTilePixel(tile, pixel[0], pixel[1]);
  const [stage1Code, stage2Code] = splitPackedId(id, metadata);
  // A tile's pixel counts its column and row from the tile's own corner
  return {
    level: tile.level,
    col: tile.col * metadata.tile_size_px + pixel[0],
    row: tile.row * metadata.tile_size_px + pixel[1],
    stage1Code,
    stage2Code,
    inverseLength: getInverseLength(inverseLengthByte, metadata),
  };
}

/**
 * Find the square under the pointer: a full-resolution pixel for Inspect, and the
 * pixel of the drawn level that a click would select for the Pixel tool.
 */
function findHoveredPixel(app: App, point: [number, number]): Bounds | null {
  const found = findLoadedTile(app, point);
  const level = app.tool === "pixel" && found?.tile ? found.tile.level : 0;
  const pixel = findPixel(app.metadata, level, point);
  return pixel && found ? getPixelBounds(app.metadata, level, pixel) : null;
}

export function isNearFirstVertex(app: App): boolean {
  const { draft, pointerScreen } = app;
  const viewport = app.map.viewport;
  if (!draft || draft.length < 3 || !pointerScreen || !viewport) {
    return false;
  }
  const [x, y] = viewport.project([draft[0][0], draft[0][1], 0]);
  return (
    Math.hypot(x - pointerScreen[0], y - pointerScreen[1]) < POLYGON_CLOSE_PX
  );
}
