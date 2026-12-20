import type { ReleaseMetadata } from "./release";
import type { Bounds } from "./scene";
import {
  CELLS_BIT,
  SELECTION_MAX_POLYGONS,
  SELECTION_MAX_VERTICES,
} from "./settings";
import { polygonLimit, TEXT, TOO_FEW_VERTICES, vertexLimit } from "./text";

export type Ring = [number, number][];

export type SelectionPolygons = {
  type: "MultiPolygon";
  coordinates: [number, number][][][];
};

export function findPixel(
  metadata: ReleaseMetadata,
  level: number,
  point: [number, number],
): [number, number] | null {
  const size = metadata.pixel_size_m * 2 ** level;
  const col = Math.floor(
    (point[0] + (metadata.width * metadata.pixel_size_m) / 2) / size,
  );
  const row = Math.floor(
    ((metadata.height * metadata.pixel_size_m) / 2 - point[1]) / size,
  );
  if (
    col < 0 ||
    row < 0 ||
    col >= Math.ceil(metadata.width / 2 ** level) ||
    row >= Math.ceil(metadata.height / 2 ** level)
  ) {
    return null;
  }
  return [col, row];
}

export function getPixelBounds(
  metadata: ReleaseMetadata,
  level: number,
  [col, row]: [number, number],
): Bounds {
  const size = metadata.pixel_size_m * 2 ** level;
  const left = -(metadata.width * metadata.pixel_size_m) / 2 + col * size;
  const top = (metadata.height * metadata.pixel_size_m) / 2 - row * size;
  return [left, top - size, left + size, top];
}

/** Return the corners of a bounding box as a ring. */
export function getBoundsRing([left, bottom, right, top]: Bounds): Ring {
  return [
    [left, bottom],
    [right, bottom],
    [right, top],
    [left, top],
  ];
}

/** Return a clicked cell's square as a ring in the scene's metres. */
export function getCellRing(
  metadata: ReleaseMetadata,
  cell: { level: number; col: number; row: number },
): Ring {
  return getBoundsRing(
    getPixelBounds(metadata, cell.level, [cell.col, cell.row]),
  );
}

export function getRingArea(ring: Ring): number {
  let twiceArea = 0;
  ring.forEach(([x, y], i) => {
    const [nextX, nextY] = ring[(i + 1) % ring.length];
    twiceArea += x * nextY - nextX * y;
  });
  return twiceArea / 2;
}

export function isInsideRing([x, y]: [number, number], ring: Ring): boolean {
  let inside = false;
  ring.forEach(([x0, y0], i) => {
    const [x1, y1] = ring[(i + 1) % ring.length];
    if (y0 > y !== y1 > y && x < x0 + ((y - y0) / (y1 - y0)) * (x1 - x0)) {
      inside = !inside;
    }
  });
  return inside;
}

export function getRingBounds(rings: Ring[]): Bounds {
  const xs = rings.flatMap((ring) => ring.map(([x]) => x));
  const ys = rings.flatMap((ring) => ring.map(([, y]) => y));
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
}

export function getRingTop(ring: Ring): [number, number] {
  return ring.reduce((top, vertex) => (vertex[1] > top[1] ? vertex : top));
}

export function buildSelectionPolygons(
  rings: Ring[],
  metadata: ReleaseMetadata,
): SelectionPolygons {
  const centreX = metadata.west + (metadata.width * metadata.pixel_size_m) / 2;
  const centreY =
    metadata.north - (metadata.height * metadata.pixel_size_m) / 2;
  return {
    type: "MultiPolygon",
    coordinates: rings.map((ring) => [
      [...ring, ring[0]].map(([x, y]): [number, number] => [
        x + centreX,
        y + centreY,
      ]),
    ]),
  };
}

export function findPolygonProblem(rings: Ring[], draft: Ring): string | null {
  if (draft.length < 3) {
    return TOO_FEW_VERTICES;
  }
  if (rings.length >= SELECTION_MAX_POLYGONS) {
    return polygonLimit(SELECTION_MAX_POLYGONS);
  }
  const vertexCount = [...rings, draft].reduce(
    (sum, ring) => sum + ring.length + 1,
    0,
  );
  if (vertexCount > SELECTION_MAX_VERTICES) {
    return vertexLimit(SELECTION_MAX_VERTICES);
  }
  return null;
}

export function getViewRing(corners: Ring, raster: Bounds): Ring | null {
  const [left, bottom, right, top] = raster;
  const edges: ((point: [number, number]) => number)[] = [
    ([x]) => x - left,
    ([x]) => right - x,
    ([, y]) => y - bottom,
    ([, y]) => top - y,
  ];
  let ring = corners;
  for (const distance of edges) {
    const clipped: Ring = [];
    ring.forEach((point, i) => {
      const next = ring[(i + 1) % ring.length];
      const [d0, d1] = [distance(point), distance(next)];
      if (d0 >= 0) {
        clipped.push(point);
      }
      if (d0 >= 0 !== d1 >= 0) {
        const share = d0 / (d0 - d1);
        clipped.push([
          point[0] + (next[0] - point[0]) * share,
          point[1] + (next[1] - point[1]) * share,
        ]);
      }
    });
    ring = clipped;
  }
  return ring.length >= 3 && Math.abs(getRingArea(ring)) > 0 ? ring : null;
}

export function drawPolygonMask(
  rings: Ring[],
  bounds: Bounds,
  width: number,
  height: number,
): Uint8Array {
  const selected = new Uint8Array(width * height);
  if (rings.length === 0) {
    return selected;
  }
  const [left, bottom, right, top] = bounds;
  const pixelSize = (right - left) / width;
  const context = new OffscreenCanvas(width, height).getContext("2d", {
    willReadFrequently: true,
  });
  if (!context) {
    throw new Error(TEXT.noCanvas);
  }
  context.setTransform(
    1 / pixelSize,
    0,
    0,
    -1 / pixelSize,
    -left / pixelSize,
    top / pixelSize,
  );
  for (const ring of rings) {
    context.clearRect(left, bottom, right - left, top - bottom);
    context.beginPath();
    for (const [x, y] of ring) {
      context.lineTo(x, y);
    }
    context.fill();
    const coverage = context.getImageData(0, 0, width, height).data;
    for (let pixel = 0; pixel < width * height; pixel++) {
      if (coverage[4 * pixel + 3] >= 128) {
        selected[pixel] = 1;
      }
    }
  }
  return selected;
}

/**
 * Mark each point with a bit for every part of the selection that holds it.
 *
 * Polygon i sets bit i and the clicked pixels set CELLS_BIT.
 *
 * Args:
 *   positions: Places of the points in the scene (x, y and z per point).
 *   polygons: Rings of the selected polygons.
 *   cells: Clicked pixels by level, column and row.
 *   metadata: The release's metadata.
 */
export function findSelectionBits(
  positions: Float32Array,
  polygons: Ring[],
  cells: { level: number; col: number; row: number }[],
  metadata: ReleaseMetadata,
): Uint16Array {
  const bits = new Uint16Array(positions.length / 3);
  const ringBounds = polygons.map((ring) => getRingBounds([ring]));
  // Look the clicked cells up by level, column and row
  const cellKeys = new Set(
    cells.map(({ level, col, row }) => `${level}/${col}/${row}`),
  );
  const cellLevels = [...new Set(cells.map(({ level }) => level))];
  for (let point = 0; point < bits.length; point++) {
    const place: [number, number] = [
      positions[3 * point],
      positions[3 * point + 1],
    ];
    polygons.forEach((ring, i) => {
      const [left, bottom, right, top] = ringBounds[i];
      if (
        place[0] >= left &&
        place[0] <= right &&
        place[1] >= bottom &&
        place[1] <= top &&
        isInsideRing(place, ring)
      ) {
        bits[point] |= 1 << i;
      }
    });
    // A point lies in a clicked cell when the cell of its level holds its centre
    const isInCell = cellLevels.some((level) => {
      const cell = findPixel(metadata, level, place);
      return cell !== null && cellKeys.has(`${level}/${cell[0]}/${cell[1]}`);
    });
    if (isInCell) {
      bits[point] |= 1 << CELLS_BIT;
    }
  }
  return bits;
}
