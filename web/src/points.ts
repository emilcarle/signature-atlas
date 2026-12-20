import { randomLcg, randomNormal } from "d3-random";
import { decode } from "fast-png";
import {
  chooseImageryZoom,
  getImageryKey,
  loadImageryPixels,
  type Projection,
} from "./imagery";
import type { ReleaseMetadata } from "./release";
import type { Bounds } from "./scene";
import {
  drawPolygonMask,
  getRingArea,
  getRingBounds,
  type Ring,
} from "./selection";
import {
  CLOUD_MAX_POINTS,
  CLOUD_MAX_TILES,
  CLOUD_STACK_SEED,
  CLOUD_STACK_SPREAD,
  CLOUD_STACK_SPREAD_MAX,
  MERCATOR_WORLD_WIDTH_M,
  NO_CODE_ID,
  NO_IMAGERY_COLOR,
} from "./settings";
import {
  fetchCodeTile,
  findVisibleTiles,
  getInverseLength,
  getTileBounds,
  readPackedId,
  splitPackedId,
} from "./tiles";
import { runInWorker } from "./workers";

export type CloudPoints = {
  count: number;
  positions: Float32Array;
  codes: Float32Array;
  inverseLengths: Float32Array;
  colors: Uint8Array;
  stackOffsets: Float32Array;
};

export type SelectedPixels = Omit<CloudPoints, "colors" | "stackOffsets">;

export function findSelectedPixels(
  png: ArrayBuffer,
  view: Ring,
  bounds: Bounds,
  metadata: ReleaseMetadata,
): SelectedPixels {
  const image = decode(png);
  const { width, height } = image;
  const [left, , right, top] = bounds;
  const pixelSize = (right - left) / width;
  const inside = drawPolygonMask([view], bounds, width, height);
  const positions = new Float32Array(3 * width * height);
  const codes = new Float32Array(2 * width * height);
  const inverseLengths = new Float32Array(width * height);
  let count = 0;
  for (let row = 0; row < height; row++) {
    for (let col = 0; col < width; col++) {
      const pixel = row * width + col;
      const i = pixel * image.channels;
      const id = readPackedId(image.data, i);
      if (inside[pixel] === 0 || id === NO_CODE_ID) {
        continue;
      }
      positions.set(
        [left + (col + 0.5) * pixelSize, top - (row + 0.5) * pixelSize, 0],
        3 * count,
      );
      codes.set(splitPackedId(id, metadata), 2 * count);
      inverseLengths[count] = getInverseLength(image.data[i + 3], metadata);
      count++;
    }
  }
  return {
    count,
    positions: positions.subarray(0, 3 * count),
    codes: codes.subarray(0, 2 * count),
    inverseLengths: inverseLengths.subarray(0, count),
  };
}

export function chooseCloudLevel(
  metadata: ReleaseMetadata,
  view: Ring,
): number {
  const coarsest = metadata.tiles.length - 1;
  const area = Math.abs(getRingArea(view));
  const bounds = getRingBounds([view]);
  for (let level = 0; level < coarsest; level++) {
    const pixelCount = area / (metadata.pixel_size_m * 2 ** level) ** 2;
    const tileCount = findVisibleTiles(metadata, level, bounds).length;
    if (pixelCount <= CLOUD_MAX_POINTS && tileCount <= CLOUD_MAX_TILES) {
      return level;
    }
  }
  return coarsest;
}

function findImageryPlace(
  positions: Float32Array,
  point: number,
  projection: Projection,
  z: number,
): [number, number] {
  const tileSpan = MERCATOR_WORLD_WIDTH_M / 2 ** z;
  const [x, y] = projection.toMercator([
    positions[3 * point],
    positions[3 * point + 1],
  ]);
  return [
    (x + MERCATOR_WORLD_WIDTH_M / 2) / tileSpan,
    (MERCATOR_WORLD_WIDTH_M / 2 - y) / tileSpan,
  ];
}

export function findPointImageryTiles(
  positions: Float32Array,
  projection: Projection,
  z: number,
): [number, number][] {
  const tiles = new Map<string, [number, number]>();
  for (let point = 0; point < positions.length / 3; point++) {
    const [tileX, tileY] = findImageryPlace(positions, point, projection, z);
    const tile: [number, number] = [Math.floor(tileX), Math.floor(tileY)];
    tiles.set(getImageryKey(z, ...tile), tile);
  }
  return [...tiles.values()];
}

export function colorPoints(
  positions: Float32Array,
  projection: Projection,
  imagery: Map<string, ImageData>,
  z: number,
): Uint8Array {
  const colors = new Uint8Array((positions.length / 3) * 4);
  for (let point = 0; point < positions.length / 3; point++) {
    const [tileX, tileY] = findImageryPlace(positions, point, projection, z);
    const tile = imagery.get(
      getImageryKey(z, Math.floor(tileX), Math.floor(tileY)),
    );
    if (!tile) {
      colors.set([...NO_IMAGERY_COLOR, 255], 4 * point);
      continue;
    }
    const col = Math.floor((tileX % 1) * tile.width);
    const row = Math.floor((tileY % 1) * tile.height);
    const i = 4 * (row * tile.width + col);
    colors.set(
      [tile.data[i], tile.data[i + 1], tile.data[i + 2], 255],
      4 * point,
    );
  }
  return colors;
}

export function drawStackOffsets(
  codes: Float32Array,
  stage2Count: number,
): Float32Array {
  const count = codes.length / 2;
  const pairKeys = new Float64Array(count);
  const pairPoints = new Map<number, number>();
  for (let point = 0; point < count; point++) {
    pairKeys[point] = codes[2 * point] * stage2Count + codes[2 * point + 1];
    pairPoints.set(pairKeys[point], (pairPoints.get(pairKeys[point]) ?? 0) + 1);
  }
  const normal = randomNormal.source(randomLcg(CLOUD_STACK_SEED))();
  const offsets = new Float32Array(3 * count);
  for (let point = 0; point < count; point++) {
    const spread = Math.min(
      CLOUD_STACK_SPREAD * Math.sqrt(pairPoints.get(pairKeys[point]) ?? 1),
      CLOUD_STACK_SPREAD_MAX,
    );
    offsets.set(
      [spread * normal(), spread * normal(), spread * normal()],
      3 * point,
    );
  }
  return offsets;
}

/** Read the pixels of the area whose centres lie inside a ring from one code tile. */
export async function selectTilePixels(
  metadata: ReleaseMetadata,
  area: string,
  ring: Ring,
  level: number,
  col: number,
  row: number,
): Promise<SelectedPixels> {
  const png = await fetchCodeTile(area, level, col, row);
  const bounds = getTileBounds(metadata, level, col, row);
  return runInWorker("selectPixels", { png, view: ring, bounds, metadata }, [
    png,
  ]);
}

/** Join the pixels read from several tiles, in the order of the tiles. */
export function joinPixels(parts: SelectedPixels[]): SelectedPixels {
  const count = parts.reduce((sum, part) => sum + part.count, 0);
  const positions = new Float32Array(3 * count);
  const codes = new Float32Array(2 * count);
  const inverseLengths = new Float32Array(count);
  let offset = 0;
  for (const part of parts) {
    positions.set(part.positions, 3 * offset);
    codes.set(part.codes, 2 * offset);
    inverseLengths.set(part.inverseLengths, offset);
    offset += part.count;
  }
  return { count, positions, codes, inverseLengths };
}

export async function buildCloudPoints(
  metadata: ReleaseMetadata,
  projection: Projection,
  area: string,
  view: Ring,
  level: number,
): Promise<CloudPoints> {
  const z = chooseImageryZoom(
    projection,
    -Math.log2(metadata.pixel_size_m * 2 ** level),
  );
  const imageryLoads = new Map<string, Promise<ImageData>>();
  const tiles = findVisibleTiles(metadata, level, getRingBounds([view]));
  const parts = await Promise.all(
    tiles.map(async ([col, row]) => {
      const part = await selectTilePixels(
        metadata,
        area,
        view,
        level,
        col,
        row,
      );
      // Start loading the imagery under the tile's points while other tiles are read
      const imageryTiles = await runInWorker("findPointImageryTiles", {
        positions: part.positions,
        metadata,
        z,
      });
      for (const [x, y] of imageryTiles) {
        const key = getImageryKey(z, x, y);
        if (!imageryLoads.has(key)) {
          const load = loadImageryPixels(z, x, y);
          load.catch(() => {});
          imageryLoads.set(key, load);
        }
      }
      return part;
    }),
  );
  const { count, positions, codes, inverseLengths } = joinPixels(parts);
  const imageryKeys = [...imageryLoads.keys()];
  const loaded = await Promise.allSettled(imageryLoads.values());
  const imagery = new Map<string, ImageData>();
  loaded.forEach((result, i) => {
    if (result.status === "fulfilled") {
      imagery.set(imageryKeys[i], result.value);
    }
  });
  // Colour the points and spread their stacks in workers, each in its own. The workers
  // receive copies of the positions and codes, and the imagery itself.
  const [colors, stackOffsets] = await Promise.all([
    runInWorker(
      "colorPoints",
      { positions, metadata, imagery, z },
      [...imagery.values()].map(({ data }) => data.buffer),
    ),
    runInWorker("drawStackOffsets", {
      codes,
      stage2Count: metadata.stage2_codes,
    }),
  ]);
  return { count, positions, codes, inverseLengths, colors, stackOffsets };
}
