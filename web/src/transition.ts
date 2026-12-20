import { type CloudResult, fetchCloud } from "./api";
import {
  type App,
  animate,
  clamp01,
  clock,
  easeInOut,
  retire,
  smoothstep,
  type Transition,
  type ViewMode,
} from "./app";
import { refreshClasses } from "./classOverlay";
import { createPositionTexture, stretchSimilarityAxis } from "./cloud";
import {
  buildCloudData,
  buildHaloData,
  replaceCloudAttribute,
} from "./cloudLayers";
import { loadTiles, setMapViewport } from "./map";
import { buildCloudPoints, type CloudPoints, chooseCloudLevel } from "./points";
import { areaViewState, getViewCorners } from "./scene";
import { buildSelectionPolygons, getViewRing, type Ring } from "./selection";
import {
  AREA_ID,
  CLOUD_ROTATION_X,
  MAP_FADE_S,
  MAX_SHOWN_CLASSES,
  NO_CLASS,
  TRANSITION_FLIGHT_S,
  TRANSITION_MIN_FLOAT_S,
  TRANSITION_REVEAL_FROM,
} from "./settings";
import { getRamp } from "./slider";
import { TEXT } from "./text";
import { runInWorker } from "./workers";

export type TransitionState = {
  // Seconds since the points began to lift off the map, and since they began to fly
  liftTime: number;
  flightTime: number;
  // 1 if the points lift off the map while they wait, and if they fly on arcs
  lift: number;
  arc: number;
  mapOpacity: number;
  // Opacity of the background over the map beyond the cloud's view
  coverOpacity: number;
  pointOpacity: number;
  axesOpacity: number;
};

function getCloudView(app: App): { ring: Ring; key: string } | null {
  const viewport = app.map.viewport;
  const ring = viewport
    ? getViewRing(getViewCorners(viewport), app.rasterBounds)
    : null;
  return ring ? { ring, key: JSON.stringify(ring) } : null;
}

export function prepareCloudPoints(app: App): Promise<CloudPoints> | null {
  const view = getCloudView(app);
  if (!view) {
    return null;
  }
  if (app.preparedPoints?.key !== view.key) {
    const points = buildCloudPoints(
      app.metadata,
      app.projection,
      AREA_ID,
      view.ring,
      chooseCloudLevel(app.metadata, view.ring),
    );
    points.catch(() => {
      if (app.preparedPoints?.points === points) {
        app.preparedPoints = null;
      }
    });
    app.preparedPoints = { key: view.key, points };
  }
  return app.preparedPoints.points;
}

/** Find in a worker which parts of the selection hold each of the cloud's points. */
function findCloudSelection(
  app: App,
  points: CloudPoints,
): Promise<Uint16Array> {
  return runInWorker("findSelectionBits", {
    positions: points.positions,
    polygons: app.polygons,
    cells: app.cells,
    metadata: app.metadata,
  });
}

/** Mark the points that polygons or clicked pixels hold, which glow white. */
function findSelectedPoints(selectionBits: Uint16Array): Float32Array {
  return Float32Array.from(selectionBits, (bits) => (bits > 0 ? 1 : 0));
}

/** Mark the cloud's points that the selection holds, once a worker has found them. */
export async function updateCloudMarks(app: App): Promise<void> {
  const { cloud, polygons, cells } = app;
  if (!cloud) {
    return;
  }
  const selectionBits = await findCloudSelection(app, cloud.points);
  // A later change of the cloud or the selection marks the points itself
  if (app.cloud !== cloud || app.polygons !== polygons || app.cells !== cells) {
    return;
  }
  cloud.selectionBits = selectionBits;
  cloud.selected = findSelectedPoints(cloud.selectionBits);
  cloud.data = replaceCloudAttribute(cloud.data, "getSelected", {
    value: cloud.selected,
    size: 1,
  });
  cloud.haloData = buildHaloData(cloud.data, cloud.selected);
  animate(app);
}

function getQuery(app: App): number[] | null {
  return app.search?.query ?? null;
}

/** Stretch a cloud's similarity axis over the range of the search it follows. */
function stretchToSearch(
  app: App,
  result: CloudResult,
  query: number[] | null,
): CloudResult {
  return app.search && app.search.query === query
    ? stretchSimilarityAxis(result, getRamp(app.search.table))
    : result;
}

function showCloud(app: App): void {
  const { gpu } = app;
  if (!gpu || app.cloud || app.transition) {
    return;
  }
  const points = prepareCloudPoints(app);
  const view = getCloudView(app);
  if (!points || !view) {
    app.onError(TEXT.outsideView);
    return;
  }
  const query = getQuery(app);
  const viewPolygons = buildSelectionPolygons([view.ring], app.metadata);
  const positionsRequest = fetchCloud(
    AREA_ID,
    viewPolygons,
    query,
    app.metadata,
  );
  const request = ++app.latestCloud;
  const now = clock();
  app.mapCamera = app.scene.getCamera();
  const started: Transition = {
    kind: "toCloud",
    start: now,
    cameraStart: Number.POSITIVE_INFINITY,
    cameraDuration: TRANSITION_FLIGHT_S,
    fromCamera: app.mapCamera,
    toCamera: areaViewState(app.rasterBounds, CLOUD_ROTATION_X),
    liftStart: null,
    flightStart: null,
    startCloud: false,
    endCloud: true,
    startTexture: null,
    endTexture: null,
    startCentre: [0, 0, 0],
    endCentre: [0, 0, 0],
  };
  app.transition = started;
  app.hoveredPoint = -1;
  app.view = "cloud";
  app.inspection = null;
  app.loading = "cloud";
  if (app.tool === "polygon") {
    app.tool = "inspect";
    app.draft = null;
  }
  app.onChange();
  animate(app);
  let positions: CloudResult | null = null;
  const settleWhenReady = () => {
    const { cloud } = app;
    if (app.transition !== started || !positions || !cloud) {
      return;
    }
    const texture = createPositionTexture(gpu.device, positions.positions);
    cloud.positions = positions;
    cloud.positionTexture = texture;
    started.endTexture = texture;
    started.endCentre = positions.centre;
    started.flightStart = Math.max(
      clock(),
      (started.liftStart ?? clock()) + TRANSITION_MIN_FLOAT_S,
    );
    started.cameraStart = started.flightStart;
    app.loading = null;
    refreshClasses(app);
    app.onChange();
  };
  points
    .then(async (result) => {
      const { polygons, cells } = app;
      const selectionBits = await findCloudSelection(app, result);
      if (request !== app.latestCloud || app.transition !== started) {
        return;
      }
      const selected = findSelectedPoints(selectionBits);
      const pointClasses = new Uint8Array(2 * result.count).fill(NO_CLASS);
      const data = buildCloudData(result, selected, pointClasses);
      app.cloud = {
        data,
        haloData: buildHaloData(data, selected),
        points: result,
        pixelSize:
          app.metadata.pixel_size_m *
          2 ** chooseCloudLevel(app.metadata, view.ring),
        view: viewPolygons,
        viewRing: view.ring,
        query,
        positions: null,
        positionTexture: null,
        selectionBits,
        selected,
        pointClasses,
        classShares: new Float64Array(MAX_SHOWN_CLASSES),
        classKey: null,
        shownClasses: [],
        classPlaces: null,
        screenGrid: null,
      };
      // The selection may have changed while the worker marked the points
      if (app.polygons !== polygons || app.cells !== cells) {
        updateCloudMarks(app).catch(app.onError);
      }
      started.liftStart = clock();
      refreshClasses(app);
      settleWhenReady();
      app.onChange();
      animate(app);
    })
    .catch((error: unknown) => failCloud(app, request, started, error));
  positionsRequest
    .then((result) => {
      if (request === app.latestCloud) {
        positions = stretchToSearch(app, result, query);
        settleWhenReady();
      }
    })
    .catch((error: unknown) => failCloud(app, request, started, error));
}

function failCloud(
  app: App,
  request: number,
  failed: Transition,
  error: unknown,
): void {
  if (request !== app.latestCloud || app.transition !== failed) {
    return;
  }
  app.onError(
    `${TEXT.cloudFailed} ${error instanceof Error ? error.message : error}`,
  );
  app.loading = null;
  reverseToMap(app);
}

function reverseToMap(app: App): void {
  const { transition, mapCamera } = app;
  if (!transition || !mapCamera) {
    return;
  }
  const now = clock();
  app.latestCloud++;
  transition.kind = "reverse";
  transition.endCloud = false;
  transition.endTexture = null;
  transition.flightStart =
    transition.liftStart === null
      ? now
      : Math.max(now, transition.liftStart + TRANSITION_MIN_FLOAT_S);
  transition.fromCamera = app.scene.getCamera();
  transition.toCamera = mapCamera;
  transition.cameraStart = transition.flightStart;
  leaveCloud(app);
}

function leaveCloud(app: App): void {
  app.view = "map";
  app.inspection = null;
  app.onChange();
  animate(app);
}

function showMap(app: App): void {
  const { cloud, mapCamera } = app;
  if (!cloud || !mapCamera) {
    leaveCloud(app);
    return;
  }
  const now = clock();
  app.latestCloud++;
  app.loading = null;
  app.transition = {
    kind: "return",
    start: now,
    cameraStart: now,
    cameraDuration: TRANSITION_FLIGHT_S,
    fromCamera: app.scene.getCamera(),
    toCamera: mapCamera,
    liftStart: null,
    flightStart: now,
    startCloud: true,
    endCloud: false,
    startTexture: cloud.positionTexture,
    endTexture: null,
    startCentre: cloud.positions?.centre ?? [0, 0, 0],
    endCentre: [0, 0, 0],
  };
  app.hoveredPoint = -1;
  app.hoveredClass = null;
  const mapViewport = app.scene.makeViewport(mapCamera);
  if (mapViewport) {
    setMapViewport(app, mapViewport);
    loadTiles(app);
  }
  leaveCloud(app);
}

export function finishTransition(app: App): void {
  const finished = app.transition;
  if (!finished) {
    return;
  }
  app.transition = null;
  if (finished.kind === "replace") {
    retire(app, finished.startTexture);
  } else {
    app.scene.setCamera(finished.toCamera);
  }
  if (!finished.endCloud) {
    retire(app, app.cloud?.positionTexture);
    app.cloud = null;
    if (app.mapCamera) {
      app.scene.setCamera(app.mapCamera);
    }
  }
  app.onChange();
  app.draw();
  const next = app.pendingView;
  app.pendingView = null;
  if (next && next !== app.view) {
    pickView(app, next);
  } else if (app.cloud && app.cloud.query !== getQuery(app)) {
    refreshCloud(app);
  }
}

export function pickView(app: App, view: ViewMode): void {
  const { transition } = app;
  if (view === app.view && !transition) {
    return;
  }
  if (transition) {
    if (
      transition.kind === "toCloud" &&
      transition.flightStart === null &&
      view === "map"
    ) {
      reverseToMap(app);
    } else {
      app.pendingView = view;
    }
    return;
  }
  if (view === "cloud") {
    showCloud(app);
  } else {
    showMap(app);
  }
}

export function refreshCloud(app: App): void {
  const { cloud, gpu } = app;
  if (!cloud || !gpu || app.transition) {
    return;
  }
  const query = getQuery(app);
  const request = ++app.latestCloud;
  app.loading = "cloud";
  app.onChange();
  fetchCloud(AREA_ID, cloud.view, query, app.metadata)
    .then((response) => {
      if (request !== app.latestCloud || app.cloud !== cloud) {
        return;
      }
      const result = stretchToSearch(app, response, query);
      app.loading = null;
      if (query !== cloud.query && !app.transition) {
        const texture = createPositionTexture(gpu.device, result.positions);
        const now = clock();
        const camera = app.scene.getCamera();
        app.transition = {
          kind: "replace",
          start: now,
          cameraStart: now,
          cameraDuration: TRANSITION_FLIGHT_S,
          fromCamera: camera,
          toCamera: camera,
          liftStart: null,
          flightStart: now,
          startCloud: true,
          endCloud: true,
          startTexture: cloud.positionTexture,
          endTexture: texture,
          startCentre: cloud.positions?.centre ?? result.centre,
          endCentre: result.centre,
        };
        cloud.positionTexture = texture;
        cloud.query = query;
        app.hoveredPoint = -1;
      }
      cloud.positions = result;
      refreshClasses(app);
      app.onChange();
      animate(app);
    })
    .catch((error: unknown) => {
      if (request === app.latestCloud) {
        app.loading = null;
        app.onError(
          `${TEXT.cloudFailed} ${error instanceof Error ? error.message : error}`,
        );
      }
    });
}

/**
 * Describe what the transition shows at a moment: how long the points have lifted and
 * flown, and the opacities of the map, the cloud's cover, the points and the axes.
 *
 * Each point flies on its own schedule in the shader. The opacities follow the share of
 * TRANSITION_FLIGHT_S that has passed since the flights began.
 */
export function describeTransition(app: App, now: number): TransitionState {
  const transition = app.transition;
  if (!transition) {
    return {
      liftTime: 0,
      flightTime: TRANSITION_FLIGHT_S,
      lift: 0,
      arc: 0,
      mapOpacity: app.cloud ? 0 : 1,
      coverOpacity: 0,
      pointOpacity: 1,
      axesOpacity: 1,
    };
  }
  const flightTime =
    transition.flightStart === null
      ? 0
      : Math.max(now - transition.flightStart, 0);
  const flown = clamp01(flightTime / TRANSITION_FLIGHT_S);
  const moving = {
    liftTime: transition.liftStart === null ? 0 : now - transition.liftStart,
    flightTime,
    // Only points leaving the map lift, and points sinking back to it fly straight
    lift: Number(!transition.startCloud),
    arc: Number(transition.kind !== "reverse"),
  };
  if (transition.kind === "replace") {
    return {
      ...moving,
      mapOpacity: 0,
      coverOpacity: 0,
      pointOpacity: 1,
      axesOpacity: 1,
    };
  }
  if (transition.kind === "return") {
    return {
      ...moving,
      mapOpacity: smoothstep(0.35, 0.8, flown),
      // The map beyond the cloud's view appears once the camera sees only the view
      coverOpacity: 1 - smoothstep(TRANSITION_REVEAL_FROM, 1, flown),
      pointOpacity: 1 - smoothstep(0.85, 1, flown),
      axesOpacity: 1 - smoothstep(0, 0.25, flown),
    };
  }
  // The map fades out as the points lift, and back in if they return to it
  const fadingOut =
    transition.liftStart === null
      ? 1
      : 1 - clamp01((now - transition.liftStart) / MAP_FADE_S);
  const fadingIn =
    transition.kind === "toCloud" ? 0 : smoothstep(0.45, 0.9, flown);
  return {
    ...moving,
    mapOpacity: Math.max(fadingOut, fadingIn),
    coverOpacity: 0,
    pointOpacity: transition.endCloud ? 1 : 1 - smoothstep(0.82, 1, flown),
    axesOpacity: transition.endCloud ? easeInOut(flown) : 1 - easeInOut(flown),
  };
}
