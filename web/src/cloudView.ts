import type { Layer, OrbitViewState } from "@deck.gl/core";
import {
  type App,
  type Cell,
  type Cloud,
  flyTo,
  getLabelClass,
  getSetName,
} from "./app";
import { getCloudPlace, getCloudPlaces } from "./cloud";
import {
  classHazeLayer,
  cloudAxesLayers,
  cloudHoverLayer,
  cloudLayers,
  cloudPlaneLayers,
  cloudTickLayers,
  coverLayer,
} from "./cloudLayers";
import { buildScreenGrid, findPointAt } from "./cloudPicking";
import { frameViewState, type Place } from "./scene";
import { getSearchProps } from "./search";
import { findPixel } from "./selection";
import {
  CLASS_COLORS,
  CLOUD_AXIS_LABEL_COLOR,
  CLOUD_CLASS_MIN_EXTENT_SHARE,
  CLOUD_HAZE_INLIER_SHARE,
  CLOUD_HAZE_MAX_POINTS,
  CLOUD_HAZE_RADIUS_SHARE,
  CLOUD_LABEL_MAX_SIZE_PX,
  CLOUD_LABEL_MIN_SIZE_PX,
  CLOUD_TICK_PERCENT_STEP,
  FLIGHT_FILL_SHARE,
  FLIGHT_S,
  type Rgb,
} from "./settings";
import { getRamp, getThreshold } from "./slider";
import { formatPercent } from "./text";
import type { TransitionState } from "./transition";

function getAxisX(app: App, similarity: number): number | null {
  const positions = app.cloud?.positions;
  if (!positions || positions.similarityUnit === null) {
    return null;
  }
  // A stretched axis runs from the slider's 100 % at -1 to its 0 % at 1
  if (positions.axisRamp) {
    const [bottom, top] = positions.axisRamp;
    return 1 - (2 * (similarity - bottom)) / (top - bottom);
  }
  return similarity / positions.similarityUnit - positions.centre[0];
}

function followsSearch(app: App): boolean {
  return (
    app.search !== null &&
    app.cloud?.query === app.search.query &&
    app.cloud.positions?.similarityUnit !== null
  );
}

function listAxisTicks(app: App) {
  if (!app.search || !followsSearch(app)) {
    return [];
  }
  const [bottom, top] = getRamp(app.search.table);
  const ticks = [];
  for (let percent = 0; percent <= 100; percent += CLOUD_TICK_PERCENT_STEP) {
    const x = getAxisX(app, bottom + (percent / 100) * (top - bottom));
    if (x !== null && Math.abs(x) <= 1) {
      ticks.push({
        x: x * app.cloudHalfWidth,
        label: formatPercent(percent, 0),
      });
    }
  }
  return ticks;
}

export type CloudLabel = {
  key: string;
  x: number;
  y: number;
  setName: string;
  text: string;
  color: Rgb;
  size: number;
  layer: number;
  dimmed: boolean;
};

/** Return the colour of a class slot, which only the Classes overlay shows. */
function getClassColor(app: App, slot: number): Rgb {
  return app.overlay === "classes"
    ? CLASS_COLORS[slot]
    : CLOUD_AXIS_LABEL_COLOR;
}

/**
 * List a label for each shown class, at the class's mean.
 *
 * A label grows with the share of the points that favour its class, and a label of a
 * smaller share lies on top. The label of a class that no point favours is dimmed.
 */
export function listCloudLabels(app: App): CloudLabel[] {
  const { cloud } = app;
  const viewport = app.scene.makeViewport(app.scene.getCamera());
  if (!cloud?.positions || app.transition || !viewport) {
    return [];
  }
  const { classShares } = cloud;
  const largestShare = Math.max(...classShares);
  const places = new Map(
    cloud.positions.classes.map(({ key, position }) => [key, position]),
  );
  // Label every shown class, the largest share first
  const labelled = [...cloud.shownClasses].sort(
    (a, b) => classShares[b.slot] - classShares[a.slot],
  );
  return labelled.flatMap(({ key, slot }, rank) => {
    const place = places.get(key);
    if (!place) {
      return [];
    }
    const labelClass = getLabelClass(app, key);
    const [x, y] = viewport.project(
      place.map((value) => value * app.cloudHalfWidth),
    );
    // Grow the label's area with its class's share, up to the largest share
    const growth =
      largestShare > 0 ? Math.sqrt(classShares[slot] / largestShare) : 0;
    return [
      {
        key,
        x,
        y,
        setName: getSetName(app, labelClass),
        text: labelClass.name,
        color: getClassColor(app, slot),
        size:
          CLOUD_LABEL_MIN_SIZE_PX +
          growth * (CLOUD_LABEL_MAX_SIZE_PX - CLOUD_LABEL_MIN_SIZE_PX),
        layer: rank + 1,
        dimmed: classShares[slot] === 0,
      },
    ];
  });
}

function getQuantile(values: number[], share: number): number {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor(share * (sorted.length - 1))];
}

function findClassPlaces(app: App, cloud: Cloud, key: string): Place[] {
  if (cloud.classPlaces?.key === key) {
    return cloud.classPlaces.places;
  }
  const slot = cloud.shownClasses.find((shown) => shown.key === key)?.slot;
  const points: number[] = [];
  for (let point = 0; point < cloud.points.count; point++) {
    if (cloud.pointClasses[2 * point] === slot) {
      points.push(point);
    }
  }
  const step = Math.ceil(points.length / CLOUD_HAZE_MAX_POINTS);
  const places = points
    .filter((_, i) => i % step === 0)
    .map((point) => getPointPlace(app, point))
    .filter((place) => place !== null);
  const centre = [0, 1, 2].map((axis) =>
    getQuantile(
      places.map((place) => place[axis]),
      0.5,
    ),
  );
  const distances = places.map((place) =>
    Math.hypot(...place.map((value, axis) => value - centre[axis])),
  );
  const limit = getQuantile(distances, CLOUD_HAZE_INLIER_SHARE);
  const inliers = places.filter((_, i) => distances[i] <= limit);
  cloud.classPlaces = { key, places: inliers };
  return inliers;
}

export function cloudSceneLayers(
  app: App,
  state: TransitionState,
  now: number,
): Layer[] {
  const { cloud, transition } = app;
  const cover =
    cloud && state.coverOpacity > 0
      ? [coverLayer(cloud.viewRing, app.rasterBounds, state.coverOpacity)]
      : [];
  if (
    !cloud ||
    (transition &&
      transition.liftStart === null &&
      transition.flightStart === null)
  ) {
    return cover;
  }
  const camera = app.scene.getCamera();
  const fallback = cloud.positionTexture ?? app.gpu?.emptyPositions ?? null;
  const centre = cloud.positions?.centre ?? [0, 0, 0];
  const layers: Layer[] = [...cover];
  layers.push(
    ...cloudLayers(
      cloud.data,
      cloud.haloData,
      {
        ...getSearchProps(app, now),
        startPositionTexture: transition?.startTexture ?? fallback,
        endPositionTexture: transition?.endTexture ?? fallback,
        startCentre: transition?.startCentre ?? centre,
        endCentre: transition?.endCentre ?? centre,
        startCloud: transition ? transition.startCloud : true,
        endCloud: transition ? transition.endCloud : true,
        liftTime: state.liftTime,
        flightTime: state.flightTime,
        lift: state.lift,
        arc: state.arc,
        screenPixelLength: 2 ** -(camera.zoom as number),
        time: transition ? now - transition.start : 0,
        halfWidth: app.cloudHalfWidth,
        pixelSize: cloud.pixelSize,
        halo: false,
        flying: transition !== null,
      },
      state.pointOpacity,
    ),
  );
  const { positions } = cloud;
  if (!positions) {
    return layers;
  }
  layers.push(
    ...cloudAxesLayers(
      app.cloudHalfWidth,
      positions.explainedVariance,
      positions.similarityUnit !== null,
      state.axesOpacity,
    ),
  );
  if (followsSearch(app) && app.search) {
    layers.push(
      ...cloudTickLayers(
        listAxisTicks(app),
        app.cloudHalfWidth,
        state.axesOpacity,
      ),
    );
    const x = getAxisX(app, getThreshold(app.sliderPosition, app.search.table));
    if (x !== null) {
      layers.push(
        ...cloudPlaneLayers(
          x * app.cloudHalfWidth,
          app.cloudHalfWidth,
          getSearchProps(app, now).accentColor,
          state.axesOpacity,
        ),
      );
    }
  }
  if (!transition) {
    const hovered = cloud.shownClasses.find(
      (shown) => shown.key === app.hoveredClass,
    );
    if (hovered) {
      layers.push(
        classHazeLayer(
          findClassPlaces(app, cloud, hovered.key),
          getClassColor(app, hovered.slot),
          CLOUD_HAZE_RADIUS_SHARE * app.cloudHalfWidth,
        ),
      );
    }
    if (app.hoveredPoint >= 0) {
      layers.push(
        cloudHoverLayer(
          getCloudPlace(
            positions.positions,
            app.metadata.stage1_codes,
            cloud.points,
            app.hoveredPoint,
            positions.centre,
            app.cloudHalfWidth,
          ),
        ),
      );
    }
  }
  return layers;
}

/** Return the pixel that a cloud point stands for as a cell, at the cloud's level. */
export function findPointCell(app: App, point: number): Cell | null {
  const { cloud } = app;
  if (!cloud) {
    return null;
  }
  const { points } = cloud;
  const level = Math.round(
    Math.log2(cloud.pixelSize / app.metadata.pixel_size_m),
  );
  const cell = findPixel(app.metadata, level, [
    points.positions[3 * point],
    points.positions[3 * point + 1],
  ]);
  return cell
    ? {
        level,
        col: cell[0],
        row: cell[1],
        stage1Code: points.codes[2 * point],
        stage2Code: points.codes[2 * point + 1],
        inverseLength: points.inverseLengths[point],
      }
    : null;
}

/**
 * Find the cloud point drawn on top at a place on the screen, or -1 if no point covers
 * it.
 *
 * The points' squares on the screen are placed again only after the camera, the cloud's
 * positions or the screen's size changed.
 *
 * Args:
 *   app: The app, with a cloud on the screen.
 *   x: The place's distance from the scene's left edge, in screen pixels.
 *   y: The place's distance from the scene's top edge, in screen pixels.
 */
export function findCloudPointAt(app: App, x: number, y: number): number {
  const { cloud, scene } = app;
  const positions = cloud?.positions;
  if (!cloud || !positions) {
    return -1;
  }
  const camera = scene.getCamera();
  let kept = cloud.screenGrid;
  if (
    !kept ||
    kept.camera !== camera ||
    kept.positions !== positions ||
    kept.grid.width !== scene.deck.width ||
    kept.grid.height !== scene.deck.height
  ) {
    const viewport = scene.makeViewport(camera);
    if (!viewport) {
      return -1;
    }
    const places = getCloudPlaces(
      positions.positions,
      app.metadata.stage1_codes,
      cloud.points,
      positions.centre,
      app.cloudHalfWidth,
    );
    kept = {
      camera,
      positions,
      grid: buildScreenGrid(places, cloud.pixelSize, viewport),
    };
    cloud.screenGrid = kept;
  }
  return findPointAt(kept.grid, x, y);
}

export function getPointPlace(app: App, point: number): Place | null {
  const { cloud } = app;
  const positions = cloud?.positions;
  return cloud && positions
    ? getCloudPlace(
        positions.positions,
        app.metadata.stage1_codes,
        cloud.points,
        point,
        positions.centre,
        app.cloudHalfWidth,
      )
    : null;
}

function flyToCloudPlaces(app: App, places: Place[]): void {
  if (places.length === 0) {
    return;
  }
  // Find the lowest and highest place along each axis with a loop, since spreading
  // hundreds of thousands of places into Math.min overflows the call stack
  const low = [0, 1, 2].map((axis) =>
    places.reduce((lowest, place) => Math.min(lowest, place[axis]), Infinity),
  );
  const high = [0, 1, 2].map((axis) =>
    places.reduce(
      (highest, place) => Math.max(highest, place[axis]),
      -Infinity,
    ),
  );
  const extent = Math.max(
    ...high.map((value, axis) => value - low[axis]),
    app.cloudHalfWidth * CLOUD_CLASS_MIN_EXTENT_SHARE,
  );
  const camera = app.scene.getCamera();
  const target: OrbitViewState = frameViewState(
    high.map((value, axis) => (value + low[axis]) / 2) as Place,
    extent,
    extent,
    FLIGHT_FILL_SHARE,
    { rotationX: camera.rotationX, rotationOrbit: camera.rotationOrbit },
  );
  flyTo(app, target, FLIGHT_S);
}

export function flyToCloudPoints(app: App, bit: number): void {
  const places: Place[] = [];
  app.cloud?.selectionBits.forEach((bits, point) => {
    const place = (bits & (1 << bit)) !== 0 ? getPointPlace(app, point) : null;
    if (place) {
      places.push(place);
    }
  });
  flyToCloudPlaces(app, places);
}

export function flyToCloudClass(app: App, key: string): void {
  const { cloud } = app;
  if (cloud && !app.transition) {
    flyToCloudPlaces(app, findClassPlaces(app, cloud, key));
  }
}
