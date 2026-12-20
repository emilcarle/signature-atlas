import type { Device, Texture } from "@luma.gl/core";
import { decode } from "fast-png";
import type { Scores } from "./api";
import { getReleaseUrl, type ReleaseMetadata } from "./release";
import type { Bounds } from "./scene";
import {
  MAX_TILE_PIXEL_WIDTH_PX,
  NO_CODE_ID,
  SCORE_LEVEL_MAX,
} from "./settings";
import { answered } from "./text";
import { runInWorker } from "./workers";

export type CodeTile = {
  level: number;
  col: number;
  row: number;
  bounds: Bounds;
  texture: Texture;
  png: ArrayBuffer;
  area: Uint8Array;
  // True when every pixel of the tile lies inside the area, so the tile has no edge
  insideArea: boolean;
  shownAt: number;
};

export type DecodedTile = {
  width: number;
  height: number;
  rgba: Uint8Array;
  area: Uint8Array;
};

export function getTileKey(level: number, col: number, row: number): string {
  return `${level}/${col}_${row}`;
}

export function chooseLevel(metadata: ReleaseMetadata, zoom: number): number {
  const level = Math.floor(
    Math.log2((MAX_TILE_PIXEL_WIDTH_PX * 2 ** -zoom) / metadata.pixel_size_m),
  );
  return Math.min(Math.max(level, 0), metadata.tiles.length - 1);
}

export function getTileBounds(
  metadata: ReleaseMetadata,
  level: number,
  col: number,
  row: number,
): Bounds {
  const span = metadata.tile_size_px * 2 ** level * metadata.pixel_size_m;
  const left = -(metadata.width * metadata.pixel_size_m) / 2 + col * span;
  const top = (metadata.height * metadata.pixel_size_m) / 2 - row * span;
  return [left, top - span, left + span, top];
}

export function getAncestorKeys(
  metadata: ReleaseMetadata,
  level: number,
  col: number,
  row: number,
): string[] {
  return Array.from({ length: metadata.tiles.length - 1 - level }, (_, i) => {
    const k = i + 1;
    return getTileKey(
      level + k,
      Math.floor(col / 2 ** k),
      Math.floor(row / 2 ** k),
    );
  });
}

export function getChildTiles(col: number, row: number): [number, number][] {
  return [
    [2 * col, 2 * row],
    [2 * col + 1, 2 * row],
    [2 * col, 2 * row + 1],
    [2 * col + 1, 2 * row + 1],
  ];
}

export function overlaps(a: Bounds, b: Bounds): boolean {
  return a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1];
}

export function findVisibleTiles(
  metadata: ReleaseMetadata,
  level: number,
  view: Bounds,
): [number, number][] {
  return metadata.tiles[level].filter(([col, row]) =>
    overlaps(getTileBounds(metadata, level, col, row), view),
  );
}

/**
 * List the squares of a level's tile grid in view that the release has no tile for,
 * since the area does not reach them.
 *
 * Args:
 *   metadata: The release's metadata.
 *   releaseTiles: Keys of the release's tiles at every level.
 *   level: Level of the tile grid.
 *   view: The view's bounds in the scene.
 */
export function findEmptyTiles(
  metadata: ReleaseMetadata,
  releaseTiles: Set<string>,
  level: number,
  view: Bounds,
): [number, number][] {
  const tileSpanPx = metadata.tile_size_px * 2 ** level;
  const empty: [number, number][] = [];
  for (let row = 0; row < Math.ceil(metadata.height / tileSpanPx); row++) {
    for (let col = 0; col < Math.ceil(metadata.width / tileSpanPx); col++) {
      if (
        !releaseTiles.has(getTileKey(level, col, row)) &&
        overlaps(getTileBounds(metadata, level, col, row), view)
      ) {
        empty.push([col, row]);
      }
    }
  }
  return empty;
}

export async function fetchCodeTile(
  area: string,
  level: number,
  col: number,
  row: number,
  signal?: AbortSignal,
): Promise<ArrayBuffer> {
  const key = getTileKey(level, col, row);
  const response = await fetch(`${getReleaseUrl(area)}/codes/${key}.png`, {
    signal,
  });
  if (!response.ok) {
    throw new Error(answered(key, response.status));
  }
  return response.arrayBuffer();
}

export async function loadCodeTile(
  device: Device,
  metadata: ReleaseMetadata,
  area: string,
  level: number,
  col: number,
  row: number,
  signal: AbortSignal,
): Promise<CodeTile> {
  const png = await fetchCodeTile(area, level, col, row, signal);
  const copy = png.slice(0);
  const decoded = await runInWorker("decodeTile", { png: copy }, [copy]);
  return {
    level,
    col,
    row,
    bounds: getTileBounds(metadata, level, col, row),
    texture: createTileTexture(device, decoded),
    png,
    area: decoded.area,
    insideArea: !decoded.area.includes(0),
    shownAt: Number.POSITIVE_INFINITY,
  };
}

export function readPackedId(data: ArrayLike<number>, i: number): number {
  return (data[i] << 16) | (data[i + 1] << 8) | data[i + 2];
}

export function decodeCodeTile(png: ArrayBuffer): DecodedTile {
  const image = decode(png);
  const rgba = new Uint8Array(image.data);
  const area = new Uint8Array(image.width * image.height);
  for (let pixel = 0; pixel < area.length; pixel++) {
    area[pixel] = readPackedId(rgba, 4 * pixel) === NO_CODE_ID ? 0 : 1;
  }
  return { width: image.width, height: image.height, rgba, area };
}

export function createTileTexture(device: Device, tile: DecodedTile): Texture {
  const texture = device.createTexture({
    format: "rgba8unorm",
    width: tile.width,
    height: tile.height,
    mipLevels: 1,
    sampler: { minFilter: "nearest", magFilter: "nearest" },
  });
  texture.writeData(tile.rgba);
  return texture;
}

export function getInverseLength(
  inverseLengthByte: number,
  metadata: ReleaseMetadata,
): number {
  return (
    metadata.inverse_length_min +
    (inverseLengthByte / 255) *
      (metadata.inverse_length_max - metadata.inverse_length_min)
  );
}

export function getInverseLengthByte(
  inverseLength: number,
  metadata: ReleaseMetadata,
): number {
  return Math.round(
    ((inverseLength - metadata.inverse_length_min) /
      (metadata.inverse_length_max - metadata.inverse_length_min)) *
      255,
  );
}

export function splitPackedId(
  id: number,
  metadata: ReleaseMetadata,
): [number, number] {
  return [id >> metadata.stage2_bits, id & ((1 << metadata.stage2_bits) - 1)];
}

export function getSimilarity(
  scores: Scores,
  metadata: ReleaseMetadata,
  stage1Code: number,
  stage2Code: number,
  inverseLength: number,
): number {
  const decodeScore = (level: number, bound: number) =>
    (level / SCORE_LEVEL_MAX) * 2 * bound - bound;
  return (
    (decodeScore(scores.stage1[stage1Code], metadata.stage1_score_bound) +
      decodeScore(scores.stage2[stage2Code], metadata.stage2_score_bound)) *
    inverseLength
  );
}

export function readTilePixel(
  png: ArrayBuffer,
  col: number,
  row: number,
): { id: number; inverseLengthByte: number } {
  const image = decode(png);
  const i = (row * image.width + col) * image.channels;
  return {
    id: readPackedId(image.data, i),
    inverseLengthByte: image.data[i + 3],
  };
}
