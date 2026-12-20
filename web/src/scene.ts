import type { OrbitViewState, PickingInfo, Viewport } from "@deck.gl/core";
import { Deck, OrbitView } from "@deck.gl/core";
import type { Device } from "@luma.gl/core";
import type { ReleaseMetadata } from "./release";
import type { Ring } from "./selection";
import { MOVING_RESOLUTION_SHARE, MOVING_REST_MS } from "./settings";

export type Bounds = [number, number, number, number];
export type Place = [number, number, number];

export function sceneBounds(metadata: ReleaseMetadata): Bounds {
  const halfWidth = (metadata.width * metadata.pixel_size_m) / 2;
  const halfHeight = (metadata.height * metadata.pixel_size_m) / 2;
  return [-halfWidth, -halfHeight, halfWidth, halfHeight];
}

export function frameViewState(
  target: Place,
  width: number,
  height: number,
  fill: number,
  camera: Partial<OrbitViewState>,
): OrbitViewState {
  const zoom = Math.log2(
    fill * Math.min(window.innerWidth / width, window.innerHeight / height),
  );
  return {
    rotationX: 90,
    rotationOrbit: 0,
    minRotationX: -90,
    maxRotationX: 90,
    ...camera,
    target,
    zoom,
  };
}

export function areaViewState(
  bounds: Bounds,
  rotationX: number,
  minRotationX = -90,
): OrbitViewState {
  const [left, bottom, right, top] = bounds;
  return frameViewState([0, 0, 0], right - left, top - bottom, 0.9, {
    rotationX,
    minRotationX,
  });
}

export function mapViewState(bounds: Bounds): OrbitViewState {
  return areaViewState(bounds, 90, 90);
}

export function interpolateCamera(
  from: OrbitViewState,
  to: OrbitViewState,
  t: number,
): OrbitViewState {
  const mix = (a: number, b: number) => a + (b - a) * t;
  const [fromX, fromY, fromZ] = from.target as number[];
  const [toX, toY, toZ] = to.target as number[];
  const fromOrbit = from.rotationOrbit ?? 0;
  const turn =
    (((((to.rotationOrbit ?? 0) - fromOrbit) % 360) + 540) % 360) - 180;
  return {
    ...to,
    target: [mix(fromX, toX), mix(fromY, toY), mix(fromZ ?? 0, toZ ?? 0)],
    rotationX: mix(from.rotationX ?? 0, to.rotationX ?? 0),
    rotationOrbit: fromOrbit + turn * t,
    zoom: mix(from.zoom as number, to.zoom as number),
    minRotationX: -90,
  };
}

export type PointerHandlers = {
  onClick: (info: PickingInfo) => void;
  onHover: (info: PickingInfo) => void;
};

export type Scene = {
  deck: Deck<OrbitView>;
  getCamera: () => OrbitViewState;
  setCamera: (viewState: OrbitViewState) => void;
  makeViewport: (viewState: OrbitViewState) => Viewport | null;
  markMoving: () => void;
  getResolutionShare: () => number;
};

export function createScene(
  bounds: Bounds,
  onDeviceInitialized: (device: Device) => void,
  pointerHandlers: PointerHandlers,
  onViewportChange: (viewport: Viewport) => void,
  onFullResolution: () => void,
): Scene {
  const view = new OrbitView({ orbitAxis: "Z", fovy: 30 });
  let viewState = mapViewState(bounds);
  const reportViewport = (width: number, height: number) => {
    const viewport = view.makeViewport({ width, height, viewState });
    if (viewport) {
      onViewportChange(viewport);
    }
  };
  // Draw at a lower resolution while the view moves, and at full resolution once the
  // view has rested
  let moving = false;
  let restTimer: number | undefined;
  const markMoving = () => {
    window.clearTimeout(restTimer);
    if (!moving) {
      moving = true;
      deck.setProps({
        useDevicePixels: window.devicePixelRatio * MOVING_RESOLUTION_SHARE,
      });
    }
    restTimer = window.setTimeout(() => {
      moving = false;
      deck.setProps({ useDevicePixels: true });
      // The canvas takes its new size only when the scene is drawn again
      onFullResolution();
    }, MOVING_REST_MS);
  };
  const deck: Deck<OrbitView> = new Deck({
    views: view,
    initialViewState: viewState,
    controller: getController("pan"),
    // Multisampling smooths edges at a cost that slow GPUs feel in every frame
    deviceProps: { webgl: { antialias: false } },
    onDeviceInitialized,
    ...pointerHandlers,
    onLoad: () => reportViewport(deck.width, deck.height),
    onResize: ({ width, height }) => reportViewport(width, height),
    onViewStateChange: ({ viewState: newViewState }) => {
      viewState = newViewState;
      markMoving();
      reportViewport(deck.width, deck.height);
    },
  });
  return {
    deck,
    getCamera: () => viewState,
    setCamera: (newViewState) => {
      viewState = newViewState;
      deck.setProps({ initialViewState: newViewState });
      reportViewport(deck.width, deck.height);
    },
    makeViewport: (cameraViewState) =>
      view.makeViewport({
        width: deck.width,
        height: deck.height,
        viewState: cameraViewState,
      }),
    markMoving,
    getResolutionShare: () => (moving ? MOVING_RESOLUTION_SHARE : 1),
  };
}

export type DragMode = "pan" | "orbit" | "off";

function getController(mode: DragMode) {
  if (mode === "off") {
    return false;
  }
  return mode === "orbit"
    ? { dragMode: "rotate" as const, doubleClickZoom: false }
    : {
        dragMode: "pan" as const,
        dragRotate: false,
        touchRotate: false,
        keyboard: false,
        doubleClickZoom: false,
      };
}

export function setDragMode(
  deck: Deck<OrbitView>,
  mode: DragMode,
  cursor: string,
): void {
  deck.setProps({
    controller: getController(mode),
    getCursor: ({ isDragging }) => (isDragging ? "grabbing" : cursor),
  });
}

export function getMapPoint(
  viewport: Viewport,
  x: number,
  y: number,
): [number, number] {
  const [nearX, nearY, nearZ] = viewport.unproject([x, y, -1]);
  const [farX, farY, farZ] = viewport.unproject([x, y, 1]);
  const t = nearZ / (nearZ - farZ);
  return [nearX + t * (farX - nearX), nearY + t * (farY - nearY)];
}

export function getViewCorners(viewport: Viewport): Ring {
  return [
    [0, 0],
    [viewport.width, 0],
    [viewport.width, viewport.height],
    [0, viewport.height],
  ].map(([x, y]) => getMapPoint(viewport, x, y));
}

export function visibleBounds(viewport: Viewport): Bounds {
  const corners = getViewCorners(viewport);
  const xs = corners.map(([x]) => x);
  const ys = corners.map(([, y]) => y);
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
}
