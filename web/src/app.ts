import type { Layer, OrbitViewState, Viewport } from "@deck.gl/core";
import type { Device, Texture } from "@luma.gl/core";
import type {
  ClassScores,
  CloudResult,
  Scores,
  SelectionParts,
  SliderTable,
} from "./api";
import type { TileCache } from "./cache";
import type { ClassTable } from "./classes";
import type { CloudData } from "./cloudLayers";
import type { ScreenGrid } from "./cloudPicking";
import type { ImageryTile, Projection } from "./imagery";
import type { CloudPoints } from "./points";
import type { LabelClass, ReleaseLabels, ReleaseMetadata } from "./release";
import type { Bounds, Place, Scene } from "./scene";
import type { Ring, SelectionPolygons } from "./selection";
import type { Overlay } from "./settings";
import type { CodeTile } from "./tiles";

export type Tool = "inspect" | "pixel" | "polygon";
export type ViewMode = "map" | "cloud";

export type Search = {
  stage1Texture: Texture;
  stage2Texture: Texture;
  scores: Scores;
  table: SliderTable;
  query: number[];
  parts: SelectionParts;
};

export type PreviousSearch = {
  stage1Texture: Texture;
  stage2Texture: Texture;
  threshold: number;
  ramp: [number, number];
};

export type SelectedClass = {
  key: string;
  scores: ClassScores;
};

/** A clicked cell with the codes and inverse length of its pixel. */
export type Cell = {
  level: number;
  col: number;
  row: number;
  stage1Code: number;
  stage2Code: number;
  inverseLength: number;
};

export type ShownClass = {
  key: string;
  slot: number;
};

export type ClassTables = {
  key: string;
  shown: ShownClass[];
  tables: ClassTable[];
};

export type TileClasses = {
  tile: CodeTile;
  tablesKey: string;
  texture: Texture | null;
  requested: number;
  drawn: number;
};

export type Cloud = {
  data: CloudData;
  haloData: CloudData | null;
  points: CloudPoints;
  pixelSize: number;
  view: SelectionPolygons;
  viewRing: Ring;
  query: number[] | null;
  positions: CloudResult | null;
  positionTexture: Texture | null;
  selectionBits: Uint16Array;
  selected: Float32Array;
  pointClasses: Uint8Array;
  classShares: Float64Array;
  classKey: string | null;
  shownClasses: ShownClass[];
  classPlaces: { key: string; places: Place[] } | null;
  // The points' squares on the screen, for the camera and positions they were placed for
  screenGrid: {
    camera: OrbitViewState;
    positions: CloudResult;
    grid: ScreenGrid;
  } | null;
};

export type Transition = {
  kind: "toCloud" | "reverse" | "return" | "replace";
  start: number;
  cameraStart: number;
  cameraDuration: number;
  fromCamera: OrbitViewState;
  toCamera: OrbitViewState;
  // When the points began to lift off the map, and when they began to fly
  liftStart: number | null;
  flightStart: number | null;
  startCloud: boolean;
  endCloud: boolean;
  startTexture: Texture | null;
  endTexture: Texture | null;
  startCentre: Place;
  endCentre: Place;
};

export type Flight = {
  from: OrbitViewState;
  to: OrbitViewState;
  start: number;
  duration: number;
};

/** What a tooltip describes: a pixel, a polygon, the clicked pixels or a class. */
export type InspectTarget =
  | { kind: "pixel" }
  | { kind: "polygon"; index: number }
  | { kind: "cells" }
  | { kind: "class"; key: string };

/** A class with a value between 0 and 1 that a tooltip lists. */
export type ClassValue = {
  key: string;
  value: number;
};

export type Inspection = {
  target: InspectTarget;
  // A tooltip points at a place in the scene or at a point on the screen
  place: Place | null;
  screen: [number, number] | null;
  similarity: number | null;
  signature: number[] | null;
  // The pixel's class similarities, or the share of a part's pixels per class
  classes: ClassValue[] | null;
  loaded: boolean;
};

export type MapState = {
  level: number;
  neededCodeTiles: [number, number][];
  emptyTiles: [number, number][];
  imageryZoom: number;
  neededImageryTiles: [number, number][];
  view: Bounds;
  viewport: Viewport | null;
  loadTimer: number | undefined;
  revealTimer: number | undefined;
  fadesUntil: number;
  waitingTiles: Set<CodeTile | ImageryTile>;
  viewShown: boolean;
};

export type Gpu = {
  device: Device;
  neutralStage1: Texture;
  neutralStage2: Texture;
  emptyClasses: Texture;
  emptyPositions: Texture;
};

export type App = {
  metadata: ReleaseMetadata;
  labels: ReleaseLabels;
  classesByKey: Map<string, LabelClass>;
  setNames: Map<string, string>;
  projection: Projection;
  rasterBounds: Bounds;
  coarsestLevel: number;
  releaseTiles: Set<string>;
  backdropZoom: number;
  backdropTiles: [number, number][];
  cloudHalfWidth: number;
  scene: Scene;
  gpu: Gpu | null;
  codeTiles: TileCache<CodeTile>;
  imageryTiles: TileCache<ImageryTile>;
  map: MapState;
  overlay: Overlay;
  fallbackOverlay: Overlay;
  view: ViewMode;
  tool: Tool;
  polygons: Ring[];
  cells: Cell[];
  classes: SelectedClass[];
  activeClasses: Set<string>;
  classSlots: Map<string, number>;
  classTables: ClassTables | null;
  latestClassTables: number;
  tileClasses: Map<string, TileClasses>;
  latestTileClasses: number;
  draft: Ring | null;
  pointer: [number, number] | null;
  pointerScreen: [number, number] | null;
  press: { screen: [number, number]; point: [number, number] } | null;
  // Where a press on the cloud began, to tell a click from a turn of the cloud
  cloudPress: [number, number] | null;
  search: Search | null;
  previous: PreviousSearch | null;
  fadeStart: number;
  latestSearch: number;
  loading: "search" | "cloud" | null;
  sliderPosition: number;
  cloud: Cloud | null;
  transition: Transition | null;
  pendingView: ViewMode | null;
  mapCamera: OrbitViewState | null;
  latestCloud: number;
  preparedPoints: { key: string; points: Promise<CloudPoints> } | null;
  hoveredPoint: number;
  hoveredClass: string | null;
  flight: Flight | null;
  inspection: Inspection | null;
  latestInspection: number;
  retired: Texture[];
  // The scene's layers from the last full draw, and whether more than the pointer moved
  sceneLayers: Layer[];
  sceneChanged: boolean;
  frame: number;
  onFrame: () => void;
  draw: () => void;
  onChange: () => void;
  onError: (error: unknown) => void;
};

export function clock(): number {
  return performance.now() / 1000;
}

export function easeInOut(t: number): number {
  return t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2;
}

export function clamp01(t: number): number {
  return Math.min(Math.max(t, 0), 1);
}

export function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / (edge1 - edge0));
  return t * t * (3 - 2 * t);
}

/** Ask for a frame that redraws the whole scene. */
export function animate(app: App): void {
  app.sceneChanged = true;
  animatePointer(app);
}

/** Ask for a frame that redraws only what follows the pointer, unless more changed. */
export function animatePointer(app: App): void {
  if (app.frame === 0) {
    app.frame = requestAnimationFrame(() => {
      app.frame = 0;
      app.onFrame();
    });
  }
}

export function retire(app: App, texture: Texture | null | undefined): void {
  if (texture) {
    app.retired.push(texture);
    animate(app);
  }
}

export function hasSelection(app: App): boolean {
  return hasGround(app) || app.classes.length > 0;
}

/** Tell whether the selection has drawn polygons or clicked pixels, which the map shows. */
export function hasGround(app: App): boolean {
  return app.polygons.length > 0 || app.cells.length > 0;
}

export function isSettledCloud(app: App): boolean {
  return app.cloud !== null && app.transition === null;
}

export function isOnMap(app: App): boolean {
  return app.cloud === null && app.transition === null;
}

export function flyTo(app: App, to: OrbitViewState, duration: number): void {
  app.flight = { from: app.scene.getCamera(), to, start: clock(), duration };
  animate(app);
}

export function getLabelClass(app: App, key: string): LabelClass {
  const labelClass = app.classesByKey.get(key);
  if (!labelClass) {
    throw new Error(key);
  }
  return labelClass;
}

export function getSetName(app: App, labelClass: LabelClass): string {
  return app.setNames.get(labelClass.label_set) ?? labelClass.label_set;
}
