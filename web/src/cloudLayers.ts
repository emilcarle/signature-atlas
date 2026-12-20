import type { Layer } from "@deck.gl/core";
import { LayerExtension } from "@deck.gl/core";
import {
  LineLayer,
  PathLayer,
  ScatterplotLayer,
  SolidPolygonLayer,
  TextLayer,
} from "@deck.gl/layers";
import {
  CloudExtension,
  type CloudExtensionProps,
  SquarePointCloudLayer,
} from "./cloud";
import type { CloudPoints } from "./points";
import type { Bounds, Place } from "./scene";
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
  DRAWN_ON_TOP,
  HOVER_OPACITY,
  HOVER_RING_PX,
  MERCATOR_WORLD_WIDTH_M,
  type Rgb,
} from "./settings";
import { principalAxis, TEXT } from "./text";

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
    parameters: DRAWN_ON_TOP,
  });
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
    parameters: DRAWN_ON_TOP,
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
      parameters: DRAWN_ON_TOP,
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
      parameters: DRAWN_ON_TOP,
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
      parameters: DRAWN_ON_TOP,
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
      parameters: DRAWN_ON_TOP,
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
