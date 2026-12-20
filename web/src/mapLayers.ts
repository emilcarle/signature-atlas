import type { Layer } from "@deck.gl/core";
import {
  BitmapLayer,
  PathLayer,
  PolygonLayer,
  ScatterplotLayer,
  SolidPolygonLayer,
} from "@deck.gl/layers";
import { CodeExtension, type CodeExtensionProps } from "./codes";
import { getImageryKey, type ImageryTile } from "./imagery";
import type { Bounds } from "./scene";
import type { Ring } from "./selection";
import {
  BACKGROUND_COLOR,
  DESATURATED_BRIGHTNESS,
  DRAWN_ON_TOP,
  HOVER_OPACITY,
  MERCATOR_WORLD_WIDTH_M,
  SELECTED_FILL_OPACITY,
  SELECTED_GLOW,
  SELECTED_LINE_PX,
  SELECTION_COLOR,
  SELECTOR_COLOR,
  SELECTOR_WIDTH_PX,
} from "./settings";
import { type CodeTile, getTileKey } from "./tiles";

/**
 * Draw a code tile over a cell of the tile grid, which is the tile's own cell or a finer
 * cell that a part of the coarser tile stands in for.
 */
export function codeTileLayer(
  tile: CodeTile,
  props: CodeExtensionProps,
  cell: { level: number; col: number; row: number; bounds: Bounds } = tile,
): BitmapLayer<CodeExtensionProps> {
  // A stand-in shows the part of its tile that covers the cell
  const share = 2 ** (cell.level - tile.level);
  const kind = cell === tile ? "codes" : "stand-in";
  return new BitmapLayer<CodeExtensionProps>({
    id: `${kind}-${getTileKey(cell.level, cell.col, cell.row)}`,
    image: tile.texture,
    bounds: cell.bounds,
    parameters: DRAWN_ON_TOP,
    extensions: [new CodeExtension()],
    ...props,
    insideArea: tile.insideArea,
    textureOffset: [cell.col * share - tile.col, cell.row * share - tile.row],
    textureScale: share,
  });
}

export function imageryTileLayer(
  tile: ImageryTile,
  desaturated: boolean,
  opacity: number,
): BitmapLayer {
  const brightness = Math.round(
    255 * (desaturated ? DESATURATED_BRIGHTNESS : 1),
  );
  return new BitmapLayer({
    id: `imagery-${getImageryKey(tile.z, tile.x, tile.y)}`,
    image: tile.texture,
    bounds: tile.corners,
    desaturate: desaturated ? 1 : 0,
    tintColor: [brightness, brightness, brightness],
    opacity,
    parameters: DRAWN_ON_TOP,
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
    parameters: DRAWN_ON_TOP,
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
          parameters: DRAWN_ON_TOP,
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
      parameters: DRAWN_ON_TOP,
    }),
  ];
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
      parameters: DRAWN_ON_TOP,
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
      parameters: DRAWN_ON_TOP,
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
      parameters: DRAWN_ON_TOP,
    }),
    new PolygonLayer<number[][]>({
      id: "hover-cell",
      data: [square],
      getPolygon: (polygon) => polygon,
      getFillColor: [255, 255, 255, alpha],
      getLineColor: [255, 255, 255, 200],
      lineWidthUnits: "pixels",
      getLineWidth: 1,
      parameters: DRAWN_ON_TOP,
    }),
  ];
}
