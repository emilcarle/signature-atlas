import type {
  Layer,
  OrbitViewState,
  PickingInfo,
  Viewport,
} from "@deck.gl/core";
import { Deck, LayerExtension, OrbitView } from "@deck.gl/core";
import {
  BitmapLayer,
  LineLayer,
  PathLayer,
  PolygonLayer,
  ScatterplotLayer,
  SolidPolygonLayer,
  TextLayer,
} from "@deck.gl/layers";
import type { Device } from "@luma.gl/core";
import {
  CloudExtension,
  type CloudExtensionProps,
  SquarePointCloudLayer,
} from "./cloud";
import { CodeExtension, type CodeExtensionProps } from "./codes";
import {
  getImageryCorners,
  getImageryKey,
  type ImageryTile,
  type Projection,
} from "./imagery";
import type { CloudPoints } from "./points";
import type { ReleaseMetadata } from "./release";
import type { Ring } from "./selection";
import {
  BACKGROUND_COLOR,
  CLOUD_AXIS_COLOR,
  CLOUD_AXIS_FONT,
  CLOUD_AXIS_LABEL_COLOR,
  CLOUD_AXIS_LABEL_SIZE_PX,
  CLOUD_AXIS_WIDTH_PX,
  CLOUD_HALO_OPACITY,
  CLOUD_HAZE_ALPHA,
  CLOUD_PLANE_FILL_ALPHA,
  CLOUD_PLANE_LINE_ALPHA,
  CLOUD_TICK_LABEL_SIZE_PX,
  CLOUD_TICK_LENGTH_SHARE,
  DESATURATED_BRIGHTNESS,
  HOVER_OPACITY,
  HOVER_RING_PX,
  MERCATOR_WORLD_WIDTH_M,
  MOVING_RESOLUTION_SHARE,
  MOVING_REST_MS,
  type Rgb,
  SELECTED_FILL_OPACITY,
  SELECTED_GLOW,
  SELECTED_LINE_PX,
  SELECTION_COLOR,
  SELECTOR_COLOR,
  SELECTOR_WIDTH_PX,
} from "./settings";
import { principalAxis, TEXT } from "./text";
import { type CodeTile, getTileKey } from "./tiles";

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

const onTop = { depthCompare: "always" } as const;

export function codeTileLayer(
  tile: CodeTile,
  bounds: Bounds,
  props: CodeExtensionProps,
): BitmapLayer<CodeExtensionProps> {
  return new BitmapLayer<CodeExtensionProps>({
    id: `codes-${getTileKey(tile.level, tile.col, tile.row)}`,
    image: tile.texture,
    bounds,
    parameters: onTop,
    extensions: [new CodeExtension()],
    ...props,
    insideArea: tile.insideArea,
  });
}

export function standInLayer(
  tile: CodeTile,
  level: number,
  col: number,
  row: number,
  bounds: Bounds,
  props: CodeExtensionProps,
): BitmapLayer<CodeExtensionProps> {
  const share = 2 ** (level - tile.level);
  return new BitmapLayer<CodeExtensionProps>({
    id: `stand-in-${getTileKey(level, col, row)}`,
    image: tile.texture,
    bounds,
    parameters: onTop,
    extensions: [new CodeExtension()],
    ...props,
    insideArea: tile.insideArea,
    textureOffset: [col * share - tile.col, row * share - tile.row],
    textureScale: share,
  });
}

export function imageryTileLayer(
  tile: ImageryTile,
  projection: Projection,
  desaturated: boolean,
  opacity: number,
): BitmapLayer {
  const brightness = Math.round(
    255 * (desaturated ? DESATURATED_BRIGHTNESS : 1),
  );
  return new BitmapLayer({
    id: `imagery-${getImageryKey(tile.z, tile.x, tile.y)}`,
    image: tile.texture,
    bounds: getImageryCorners(projection, tile.z, tile.x, tile.y),
    desaturate: desaturated ? 1 : 0,
    tintColor: [brightness, brightness, brightness],
    opacity,
    parameters: onTop,
  });
}

export function getFrameAround(raster: Bounds): Bounds[] {
  const [left, bottom, right, top] = raster;
  const width = MERCATOR_WORLD_WIDTH_M;
  return [
    [left - width, bottom - width, left, top + width],
    [right, bottom - width, right + width, top + width],
    [left, bottom - width, right, bottom],
    [left, top, right, top + width],
  ];
}

export function backgroundLayer(
  rectangles: Bounds[],
): SolidPolygonLayer<Bounds> {
  return new SolidPolygonLayer<Bounds>({
    id: "background",
    data: rectangles,
    getPolygon: ([left, bottom, right, top]) => [
      [left, bottom],
      [left, top],
      [right, top],
      [right, bottom],
    ],
    getFillColor: BACKGROUND_COLOR,
    parameters: onTop,
  });
}

/**
 * Draw the selected polygons and pixels as white shapes with a soft glow around them.
 *
 * Each shape is a ring in the scene's metres, so the outline stays smooth at any zoom.
 */
export function selectionLayers(rings: Ring[], opacity: number): Layer[] {
  const closed = rings.map((ring) => [...ring, ring[0]]);
  return [
    ...SELECTED_GLOW.map(
      ([width, glowOpacity], i) =>
        new PathLayer<Ring>({
          id: `selection-glow-${i}`,
          data: closed,
          opacity,
          getPath: (ring) => ring,
          getColor: [...SELECTION_COLOR, Math.round(255 * glowOpacity)],
          widthUnits: "pixels",
          getWidth: width,
          jointRounded: true,
          parameters: onTop,
        }),
    ),
    new PolygonLayer<Ring>({
      id: "selection",
      data: rings,
      opacity,
      getPolygon: (ring) => ring,
      getFillColor: [
        ...SELECTION_COLOR,
        Math.round(255 * SELECTED_FILL_OPACITY),
      ],
      getLineColor: SELECTION_COLOR,
      lineWidthUnits: "pixels",
      getLineWidth: SELECTED_LINE_PX,
      lineJointRounded: true,
      parameters: onTop,
    }),
  ];
}

/** Cover the map beyond a ring with the background, as a frame with the ring as its hole. */
export function coverLayer(
  ring: Ring,
  raster: Bounds,
  opacity: number,
): SolidPolygonLayer<Ring[]> {
  const [left, bottom, right, top] = raster;
  const width = MERCATOR_WORLD_WIDTH_M;
  const outer: Ring = [
    [left - width, bottom - width],
    [right + width, bottom - width],
    [right + width, top + width],
    [left - width, top + width],
  ];
  return new SolidPolygonLayer<Ring[]>({
    id: "cover",
    data: [[outer, ring]],
    opacity,
    getPolygon: (rings) => rings,
    getFillColor: BACKGROUND_COLOR,
    parameters: onTop,
  });
}

export function draftLayers(
  draft: Ring,
  pointer: [number, number] | null,
  closable: boolean,
): Layer[] {
  const path = pointer ? [...draft, pointer] : draft;
  return [
    new PathLayer<Ring>({
      id: "draft-sides",
      data: [path],
      getPath: (ring) => ring,
      getColor: SELECTOR_COLOR,
      widthUnits: "pixels",
      getWidth: SELECTOR_WIDTH_PX,
      parameters: onTop,
    }),
    new ScatterplotLayer<[number, number]>({
      id: "draft-vertices",
      data: draft,
      getPosition: (vertex) => vertex,
      getRadius: (_, { index }) => (index === 0 && closable ? 7 : 4),
      radiusUnits: "pixels",
      getFillColor: (_, { index }) =>
        index === 0 && closable ? [...SELECTOR_COLOR, 255] : [12, 16, 22, 255],
      getLineColor: SELECTOR_COLOR,
      lineWidthUnits: "pixels",
      getLineWidth: 1.5,
      stroked: true,
      updateTriggers: { getRadius: closable, getFillColor: closable },
      parameters: onTop,
    }),
  ];
}

export function hoverCellLayers(cell: Bounds): Layer[] {
  const [left, bottom, right, top] = cell;
  const square = [
    [left, bottom],
    [left, top],
    [right, top],
    [right, bottom],
  ];
  const alpha = Math.round(255 * HOVER_OPACITY);
  return [
    new PolygonLayer<number[][]>({
      id: "hover-glow",
      data: [square],
      getPolygon: (polygon) => polygon,
      filled: false,
      getLineColor: [255, 255, 255, Math.round(alpha / 2)],
      lineWidthUnits: "pixels",
      getLineWidth: 6,
      parameters: onTop,
    }),
    new PolygonLayer<number[][]>({
      id: "hover-cell",
      data: [square],
      getPolygon: (polygon) => polygon,
      getFillColor: [255, 255, 255, alpha],
      getLineColor: [255, 255, 255, 200],
      lineWidthUnits: "pixels",
      getLineWidth: 1,
      parameters: onTop,
    }),
  ];
}

export function cloudHoverLayer(place: Place): ScatterplotLayer<Place> {
  return new ScatterplotLayer<Place>({
    id: "cloud-hover",
    data: [place],
    getPosition: (point) => point,
    getRadius: HOVER_RING_PX,
    radiusUnits: "pixels",
    filled: true,
    getFillColor: [255, 255, 255, Math.round(255 * HOVER_OPACITY)],
    stroked: true,
    getLineColor: [255, 255, 255, 230],
    lineWidthUnits: "pixels",
    getLineWidth: 1.5,
    parameters: onTop,
  });
}

export type CloudAttribute = {
  value: Float32Array | Uint8Array;
  size: number;
  normalized?: boolean;
};

export type CloudData = {
  length: number;
  attributes: Record<string, CloudAttribute>;
};

export function buildCloudData(
  points: CloudPoints,
  selected: Float32Array,
  pointClasses: Uint8Array,
): CloudData {
  return {
    length: points.count,
    attributes: {
      getPosition: { value: points.positions, size: 3 },
      getColor: { value: points.colors, size: 4, normalized: true },
      getCodes: { value: points.codes, size: 2 },
      getInverseLength: { value: points.inverseLengths, size: 1 },
      getStackOffset: { value: points.stackOffsets, size: 3 },
      getSelected: { value: selected, size: 1 },
      getClasses: { value: pointClasses, size: 2, normalized: true },
      getPointIndex: {
        value: Float32Array.from({ length: points.count }, (_, point) => point),
        size: 1,
      },
    },
  };
}

/**
 * Return the cloud's data with one attribute replaced.
 *
 * The other attributes stay the same objects, so deck.gl uploads only the new one.
 */
export function replaceCloudAttribute(
  data: CloudData,
  accessor: string,
  attribute: CloudAttribute,
): CloudData {
  return { ...data, attributes: { ...data.attributes, [accessor]: attribute } };
}

/** Build the data of the halo from the selected points, or null if none is selected. */
export function buildHaloData(
  data: CloudData,
  selected: Float32Array,
): CloudData | null {
  const selectedPoints: number[] = [];
  selected.forEach((mark, point) => {
    if (mark > 0) {
      selectedPoints.push(point);
    }
  });
  if (selectedPoints.length === 0) {
    return null;
  }
  // Copy the values of the selected points from every attribute
  const attributes = Object.fromEntries(
    Object.entries(data.attributes).map(([accessor, attribute]) => {
      const { value, size } = attribute;
      const length = selectedPoints.length * size;
      const picked =
        value instanceof Float32Array
          ? new Float32Array(length)
          : new Uint8Array(length);
      selectedPoints.forEach((point, i) => {
        picked.set(value.subarray(point * size, (point + 1) * size), i * size);
      });
      return [accessor, { ...attribute, value: picked }];
    }),
  );
  return { length: selectedPoints.length, attributes };
}

/** Draw the cloud's points, with a halo around the selected points if there are any. */
export function cloudLayers(
  data: CloudData,
  haloData: CloudData | null,
  props: CloudExtensionProps,
  opacity: number,
  pickable: boolean,
): Layer[] {
  const halo = haloData
    ? [
        new SquarePointCloudLayer<CloudExtensionProps>({
          id: "cloud-halo",
          data: haloData,
          opacity: opacity * CLOUD_HALO_OPACITY,
          extensions: [new CloudExtension()],
          parameters: { depthWriteEnabled: false },
          ...props,
          halo: true,
        }),
      ]
    : [];
  return [
    ...halo,
    new SquarePointCloudLayer<CloudExtensionProps>({
      id: "cloud",
      data,
      opacity,
      pickable,
      extensions: [new CloudExtension()],
      ...props,
      halo: false,
    }),
  ];
}

type CloudAxis = {
  from: Place;
  to: Place;
  label: string;
};

export function cloudAxesLayers(
  halfWidth: number,
  explainedVariance: number[],
  hasSimilarityAxis: boolean,
  opacity: number,
): Layer[] {
  const firstPrincipal = hasSimilarityAxis ? 1 : 0;
  const axes: CloudAxis[] = explainedVariance.map((share, i) => {
    const end: Place = [0, 0, 0];
    end[i] = halfWidth;
    return {
      from: [-end[0], -end[1], -end[2]],
      to: end,
      label:
        i < firstPrincipal
          ? TEXT.similarityAxis
          : principalAxis(i + 1 - firstPrincipal, share),
    };
  });
  return [
    new LineLayer<CloudAxis>({
      id: "cloud-axes",
      data: axes,
      opacity,
      getSourcePosition: (axis) => axis.from,
      getTargetPosition: (axis) => axis.to,
      getColor: CLOUD_AXIS_COLOR,
      widthUnits: "pixels",
      getWidth: CLOUD_AXIS_WIDTH_PX,
      parameters: onTop,
    }),
    new TextLayer<CloudAxis>({
      id: "cloud-axis-labels",
      data: axes,
      opacity,
      getPosition: (axis) => axis.to,
      getText: (axis) => axis.label,
      getColor: CLOUD_AXIS_LABEL_COLOR,
      getSize: CLOUD_AXIS_LABEL_SIZE_PX,
      getTextAnchor: "start",
      getAlignmentBaseline: "center",
      getPixelOffset: [8, 0],
      fontFamily: CLOUD_AXIS_FONT,
      fontWeight: 600,
      characterSet: "auto",
      background: true,
      getBackgroundColor: [...BACKGROUND_COLOR, 220],
      backgroundPadding: [5, 3],
      parameters: onTop,
    }),
  ];
}

export type AxisTick = {
  x: number;
  label: string;
};

export function cloudTickLayers(
  ticks: AxisTick[],
  halfWidth: number,
  opacity: number,
): Layer[] {
  const length = halfWidth * CLOUD_TICK_LENGTH_SHARE;
  return [
    new LineLayer<AxisTick>({
      id: "cloud-ticks",
      data: ticks,
      opacity,
      getSourcePosition: (tick) => [tick.x, -length, 0],
      getTargetPosition: (tick) => [tick.x, length, 0],
      getColor: CLOUD_AXIS_LABEL_COLOR,
      widthUnits: "pixels",
      getWidth: CLOUD_AXIS_WIDTH_PX,
      parameters: onTop,
    }),
    new TextLayer<AxisTick>({
      id: "cloud-tick-labels",
      data: ticks,
      opacity,
      getPosition: (tick) => [tick.x, -length, 0],
      getText: (tick) => tick.label,
      getColor: CLOUD_AXIS_LABEL_COLOR,
      getSize: CLOUD_TICK_LABEL_SIZE_PX,
      getTextAnchor: "middle",
      getAlignmentBaseline: "top",
      getPixelOffset: [0, 4],
      fontFamily: CLOUD_AXIS_FONT,
      characterSet: "auto",
      background: true,
      getBackgroundColor: [5, 7, 10, 200],
      backgroundPadding: [3, 1],
      parameters: onTop,
    }),
  ];
}

export function cloudPlaneLayers(
  x: number,
  halfWidth: number,
  color: Rgb,
  opacity: number,
): Layer[] {
  const corners: Place[] = [
    [x, -halfWidth, -halfWidth],
    [x, halfWidth, -halfWidth],
    [x, halfWidth, halfWidth],
    [x, -halfWidth, halfWidth],
  ];
  const parameters = { depthWriteEnabled: false };
  return [
    new SolidPolygonLayer<Place[]>({
      id: "cloud-plane",
      data: [corners],
      opacity,
      getPolygon: (polygon) => polygon,
      getFillColor: [...color, CLOUD_PLANE_FILL_ALPHA],
      _full3d: true,
      parameters,
    }),
    new PathLayer<Place[]>({
      id: "cloud-plane-outline",
      data: [[...corners, corners[0]]],
      opacity,
      getPath: (path) => path,
      getColor: [...color, CLOUD_PLANE_LINE_ALPHA],
      widthUnits: "pixels",
      getWidth: 1,
      parameters,
    }),
  ];
}

class SoftEdgeExtension extends LayerExtension {
  static extensionName = "SoftEdgeExtension";

  getShaders() {
    return {
      inject: {
        "fs:DECKGL_FILTER_COLOR": `
          float fall = 1.0 - length(geometry.uv);
          color.a *= fall * fall;
        `,
      },
    };
  }
}

export function classHazeLayer(
  places: Place[],
  color: Rgb,
  radius: number,
): ScatterplotLayer<Place> {
  return new ScatterplotLayer<Place>({
    id: "cloud-class-haze",
    data: places,
    getPosition: (place) => place,
    getRadius: radius,
    billboard: true,
    getFillColor: [...color, CLOUD_HAZE_ALPHA],
    extensions: [new SoftEdgeExtension()],
    updateTriggers: { getFillColor: color },
    parameters: { depthWriteEnabled: false, depthCompare: "always" },
  });
}
