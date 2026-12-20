import type { Device, Texture } from "@luma.gl/core";
import pLimit from "p-limit";
import pRetry from "p-retry";
import proj4 from "proj4";
import type { ReleaseMetadata } from "./release";
import type { Bounds } from "./scene";
import {
  EOX_FIRST_RETRY_DELAY_MS,
  EOX_MAX_PARALLEL_REQUESTS,
  EOX_MAX_ZOOM,
  EOX_RETRIES,
  EOX_TILE_SIZE_PX,
  EOX_TILE_URL,
  MAX_BACKDROP_TILES,
  MERCATOR_WORLD_WIDTH_M,
} from "./settings";
import { answered, TEXT } from "./text";

type Point = [number, number];

export type Projection = {
  toMercator: (point: Point) => Point;
  toScene: (point: Point) => Point;
};

export type ImageryTile = {
  z: number;
  x: number;
  y: number;
  // The tile's corners in the scene, found once since projecting them is slow
  corners: [Point, Point, Point, Point];
  texture: Texture;
  shownAt: number;
};

const imageryRequests = pLimit(EOX_MAX_PARALLEL_REQUESTS);

export function createProjection(metadata: ReleaseMetadata): Projection {
  const utmToMercator = proj4(`EPSG:${metadata.epsg}`, "EPSG:3857");
  const centreX = metadata.west + (metadata.width * metadata.pixel_size_m) / 2;
  const centreY =
    metadata.north - (metadata.height * metadata.pixel_size_m) / 2;
  return {
    toMercator: ([x, y]) => utmToMercator.forward([x + centreX, y + centreY]),
    toScene: (point) => {
      const [x, y] = utmToMercator.inverse(point);
      return [x - centreX, y - centreY];
    },
  };
}

export function getImageryKey(z: number, x: number, y: number): string {
  return `${z}/${x}/${y}`;
}

export function chooseImageryZoom(
  projection: Projection,
  zoom: number,
): number {
  const [x0, y0] = projection.toMercator([0, 0]);
  const [x1, y1] = projection.toMercator([1, 0]);
  const mercatorMetresPerScreenPixel =
    Math.hypot(x1 - x0, y1 - y0) * 2 ** -zoom;
  const z = Math.ceil(
    Math.log2(
      MERCATOR_WORLD_WIDTH_M /
        (EOX_TILE_SIZE_PX * mercatorMetresPerScreenPixel),
    ),
  );
  return Math.min(Math.max(z, 0), EOX_MAX_ZOOM);
}

export function chooseBackdropZoom(
  projection: Projection,
  area: Bounds,
): number {
  let z = 0;
  while (
    z < EOX_MAX_ZOOM &&
    findImageryTiles(projection, area, area, z + 1).length <= MAX_BACKDROP_TILES
  ) {
    z++;
  }
  return z;
}

export function findImageryTiles(
  projection: Projection,
  area: Bounds,
  view: Bounds,
  z: number,
): [number, number][] {
  const left = Math.max(area[0], view[0]);
  const bottom = Math.max(area[1], view[1]);
  const right = Math.min(area[2], view[2]);
  const top = Math.min(area[3], view[3]);
  if (left >= right || bottom >= top) {
    return [];
  }
  const points = [left, (left + right) / 2, right].flatMap((x) =>
    [bottom, (bottom + top) / 2, top].map((y) => projection.toMercator([x, y])),
  );
  const tileSpan = MERCATOR_WORLD_WIDTH_M / 2 ** z;
  const cols = points.map(([x]) =>
    Math.floor((x + MERCATOR_WORLD_WIDTH_M / 2) / tileSpan),
  );
  const rows = points.map(([, y]) =>
    Math.floor((MERCATOR_WORLD_WIDTH_M / 2 - y) / tileSpan),
  );
  const tiles: [number, number][] = [];
  for (let row = Math.min(...rows); row <= Math.max(...rows); row++) {
    for (let col = Math.min(...cols); col <= Math.max(...cols); col++) {
      tiles.push([col, row]);
    }
  }
  return tiles;
}

export function getImageryAncestorKeys(
  z: number,
  x: number,
  y: number,
): string[] {
  return Array.from({ length: z }, (_, i) => {
    const k = i + 1;
    return getImageryKey(z - k, Math.floor(x / 2 ** k), Math.floor(y / 2 ** k));
  });
}

export function getImageryCorners(
  projection: Projection,
  z: number,
  x: number,
  y: number,
): [Point, Point, Point, Point] {
  const tileSpan = MERCATOR_WORLD_WIDTH_M / 2 ** z;
  const left = -MERCATOR_WORLD_WIDTH_M / 2 + x * tileSpan;
  const top = MERCATOR_WORLD_WIDTH_M / 2 - y * tileSpan;
  return [
    projection.toScene([left, top - tileSpan]),
    projection.toScene([left, top]),
    projection.toScene([left + tileSpan, top]),
    projection.toScene([left + tileSpan, top - tileSpan]),
  ];
}

function downloadImageryTile(
  z: number,
  x: number,
  y: number,
  signal?: AbortSignal,
): Promise<Blob> {
  const url = EOX_TILE_URL.replace("{z}", `${z}`)
    .replace("{x}", `${x}`)
    .replace("{y}", `${y}`);
  return imageryRequests(() =>
    pRetry(
      async () => {
        const response = await fetch(url, { signal });
        if (!response.ok) {
          throw new Error(answered(getImageryKey(z, x, y), response.status));
        }
        return response.blob();
      },
      {
        retries: EOX_RETRIES,
        minTimeout: EOX_FIRST_RETRY_DELAY_MS,
        factor: 2,
        signal,
      },
    ),
  );
}

export async function loadImageryTile(
  device: Device,
  projection: Projection,
  z: number,
  x: number,
  y: number,
  signal: AbortSignal,
): Promise<ImageryTile> {
  const bitmap = await createImageBitmap(
    await downloadImageryTile(z, x, y, signal),
  );
  const texture = device.createTexture({
    format: "rgba8unorm",
    width: bitmap.width,
    height: bitmap.height,
    mipLevels: 1,
    sampler: { minFilter: "linear", magFilter: "linear" },
  });
  texture.copyExternalImage({ image: bitmap });
  bitmap.close();
  return {
    z,
    x,
    y,
    corners: getImageryCorners(projection, z, x, y),
    texture,
    shownAt: Number.POSITIVE_INFINITY,
  };
}

export async function loadImageryPixels(
  z: number,
  x: number,
  y: number,
): Promise<ImageData> {
  const bitmap = await createImageBitmap(await downloadImageryTile(z, x, y));
  // A canvas that is read keeps its pixels in memory, instead of reading them back from
  // the GPU
  const context = new OffscreenCanvas(bitmap.width, bitmap.height).getContext(
    "2d",
    { willReadFrequently: true },
  );
  if (!context) {
    throw new Error(TEXT.noCanvas);
  }
  context.drawImage(bitmap, 0, 0);
  bitmap.close();
  return context.getImageData(
    0,
    0,
    context.canvas.width,
    context.canvas.height,
  );
}
