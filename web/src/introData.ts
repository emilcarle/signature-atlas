import type { Viewport } from "@deck.gl/core";
import { type App, getLabelClass, getSetName } from "./app";
import { buildClassTable, type ClassTable, loadClassScores } from "./classes";
import { getCloudPlaces } from "./cloud";
import { buildCloudPoints, type CloudPoints, chooseCloudLevel } from "./points";
import { fetchAreaCloud } from "./release";
import { getBoundsRing } from "./selection";
import { AREA_ID, INTRO_SIGNATURES } from "./settings";

/** A signature that the intro cycles through, with what its label shows. */
export type IntroSignature = {
  key: string;
  datasetName: string;
  name: string;
  // The signature's 64 values, scaled so the largest reaches 1 or −1
  line: number[];
  litShare: number;
};

/** The pixels of the intro's ball, one entry per pixel in the same order everywhere. */
export type IntroPixels = {
  count: number;
  // Place on the map in the scene's metres (x, y and 0 per pixel)
  positions: Float32Array;
  // Place in a ball of radius 1 (across, up and depth per pixel)
  ballPlaces: Float32Array;
  // EOX colour of the pixel (RGBA per pixel)
  colors: Uint8Array;
  // Bit i is set if the intro's signature i lights the pixel
  litBits: Float32Array;
  // Ground size of a pixel in metres
  pixelSize: number;
  signatures: IntroSignature[];
};

/** Return each value's rank as a share of the values, from 0 to 1 in the order of the values. */
export function getRankShares(values: Float32Array): Float32Array {
  const order = Uint32Array.from(values.keys()).sort(
    (a, b) => values[a] - values[b],
  );
  const shares = new Float32Array(values.length);
  // The middle of each rank's slot keeps the shares off 0 and 1
  order.forEach((pixel, rank) => {
    shares[pixel] = (rank + 0.5) / values.length;
  });
  return shares;
}

/**
 * Place each pixel in a ball of radius 1 by its place in the cloud.
 *
 * The ball fills evenly while neighbours in the cloud stay neighbours. The cloud's first
 * axis points up. A pixel's height follows the rank of its upward direction, its angle
 * around the vertical follows the rank of its direction around it, and its distance from
 * the centre follows the rank of its distance in the cloud.
 *
 * Args:
 *   cloudPlaces: Place of each pixel along the cloud's three axes.
 */
export function placeInBall(cloudPlaces: Float32Array): Float32Array {
  const count = cloudPlaces.length / 3;
  const upShares = new Float32Array(count);
  const angles = new Float32Array(count);
  const distances = new Float32Array(count);
  // Describe each pixel's place by its direction and its distance from the centre
  for (let pixel = 0; pixel < count; pixel++) {
    const [up, across, depth] = cloudPlaces.subarray(3 * pixel, 3 * pixel + 3);
    distances[pixel] = Math.hypot(up, across, depth);
    upShares[pixel] = up / distances[pixel];
    angles[pixel] = Math.atan2(depth, across);
  }
  const heightRanks = getRankShares(upShares);
  const angleRanks = getRankShares(angles);
  const distanceRanks = getRankShares(distances);
  const ballPlaces = new Float32Array(3 * count);
  for (let pixel = 0; pixel < count; pixel++) {
    // Even heights and angles spread the directions evenly over the sphere
    const height = 2 * heightRanks[pixel] - 1;
    const angle = 2 * Math.PI * angleRanks[pixel];
    const ringRadius = Math.sqrt(1 - height * height);
    // The cube root fills the ball evenly, since the volume inside a radius grows with its cube
    const radius = Math.cbrt(distanceRanks[pixel]);
    ballPlaces.set(
      [
        ringRadius * Math.cos(angle) * radius,
        height * radius,
        ringRadius * Math.sin(angle) * radius,
      ],
      3 * pixel,
    );
  }
  return ballPlaces;
}

/** Tell for each pixel whether its score in a class's own search reaches the threshold. */
export function findLitPixels(
  points: Pick<CloudPoints, "count" | "codes" | "inverseLengths">,
  table: Pick<ClassTable, "stage1" | "stage2">,
  threshold: number,
): Uint8Array {
  const lit = new Uint8Array(points.count);
  for (let pixel = 0; pixel < points.count; pixel++) {
    const score =
      (table.stage1[points.codes[2 * pixel]] +
        table.stage2[points.codes[2 * pixel + 1]]) *
      points.inverseLengths[pixel];
    lit[pixel] = score >= threshold ? 1 : 0;
  }
  return lit;
}

/** Return where each pixel lies on the screen (x and y in CSS pixels per pixel). */
export function findMapPlaces(
  positions: Float32Array,
  viewport: Viewport,
): Float32Array {
  const places = new Float32Array((2 * positions.length) / 3);
  for (let pixel = 0; pixel < positions.length / 3; pixel++) {
    const [x, y] = viewport.project([
      positions[3 * pixel],
      positions[3 * pixel + 1],
      0,
    ]);
    places.set([x, y], 2 * pixel);
  }
  return places;
}

/** Return how many CSS pixels a distance on the map spans on the screen. */
export function getScreenSize(viewport: Viewport, metres: number): number {
  const [x0, y0] = viewport.project([0, 0, 0]);
  const [x1, y1] = viewport.project([metres, 0, 0]);
  return Math.hypot(x1 - x0, y1 - y0);
}

/**
 * Load the intro's pixels: every pixel of the area at the finest level of the cloud's budgets.
 *
 * Their places come from the cloud of the whole area, and their colours from EOX imagery.
 * The intro's signatures light them by their class's own search at its best-F1 threshold.
 * A signature that fails to load is left out.
 */
export async function loadIntroPixels(app: App): Promise<IntroPixels> {
  const { metadata } = app;
  const ring = getBoundsRing(app.rasterBounds);
  const level = chooseCloudLevel(metadata, ring);
  // Load the pixels, the codes' places in the area's cloud and the signatures'
  // searches at once, all from the release
  const [points, cloudPositions, loads] = await Promise.all([
    buildCloudPoints(metadata, app.projection, AREA_ID, ring, level),
    fetchAreaCloud(AREA_ID),
    Promise.allSettled(
      INTRO_SIGNATURES.map((key) => loadClassScores(app, key)),
    ),
  ]);
  // Place each pixel along the cloud's axes, in units of the cloud's half width
  const cloudPlaces = getCloudPlaces(
    cloudPositions,
    metadata.stage1_codes,
    points,
    metadata.cloud_centre,
    1,
  );
  // Keep the signatures whose searches loaded
  const loaded = INTRO_SIGNATURES.flatMap((key, i) => {
    const load = loads[i];
    return load.status === "fulfilled" ? [{ key, scores: load.value }] : [];
  });
  // Set each signature's bit on the pixels that its search lights
  const litBits = new Float32Array(points.count);
  const signatures = loaded.map(({ key, scores }, bit) => {
    const labelClass = getLabelClass(app, key);
    const { signature } = labelClass;
    const lit = findLitPixels(
      points,
      buildClassTable(labelClass, scores, 0, metadata),
      labelClass.threshold,
    );
    let litCount = 0;
    for (let pixel = 0; pixel < points.count; pixel++) {
      litBits[pixel] += lit[pixel] * 2 ** bit;
      litCount += lit[pixel];
    }
    const largest = Math.max(...signature.map(Math.abs));
    return {
      key,
      datasetName: getSetName(app, labelClass),
      name: labelClass.name,
      line: signature.map((value) => value / largest),
      litShare: litCount / points.count,
    };
  });
  return {
    count: points.count,
    positions: points.positions,
    ballPlaces: placeInBall(cloudPlaces),
    colors: points.colors,
    litBits,
    pixelSize: metadata.pixel_size_m * 2 ** level,
    signatures,
  };
}
