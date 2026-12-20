import { decode } from "fast-png";
import pLimit from "p-limit";
import { type ClassScores, fetchClassScores } from "./api";
import type { LabelClass, ReleaseMetadata } from "./release";
import {
  CLASS_CURVE_STEPS,
  CLASS_LOADS_AT_ONCE,
  MAX_SHOWN_CLASSES,
  NO_CLASS,
  NO_CODE_ID,
  SCORE_LEVEL_MAX,
} from "./settings";
import { getInverseLength, readPackedId, splitPackedId } from "./tiles";

/** A shown class's decoded scores and probability curve, as the workers read them. */
export type ClassTable = {
  slot: number;
  stage1: Float32Array;
  stage2: Float32Array;
  curveBottom: number;
  curveTop: number;
  curve: Float32Array;
};

const loads = new Map<string, Promise<ClassScores>>();
const classLoads = pLimit(CLASS_LOADS_AT_ONCE);

/** Load a class's own search once, at most CLASS_LOADS_AT_ONCE classes at a time. */
export function loadClassScores(
  area: string,
  key: string,
  metadata: ReleaseMetadata,
): Promise<ClassScores> {
  const cached = loads.get(key);
  if (cached) {
    return cached;
  }
  const load = classLoads(() => fetchClassScores(area, key, metadata));
  // Forget a failed load, so the next request tries again
  load.catch(() => loads.delete(key));
  loads.set(key, load);
  return load;
}

/** Return a class's probability at a score, read from the class's curve. */
export function getClassProbability(
  labelClass: LabelClass,
  score: number,
): number {
  const scores = labelClass.curve_scores;
  const probabilities = labelClass.curve_probabilities;
  if (score <= scores[0]) {
    return probabilities[0];
  }
  if (score >= scores[scores.length - 1]) {
    return probabilities[probabilities.length - 1];
  }
  let low = 0;
  let high = scores.length - 1;
  while (high - low > 1) {
    const middle = (low + high) >> 1;
    if (scores[middle] <= score) {
      low = middle;
    } else {
      high = middle;
    }
  }
  const span = scores[high] - scores[low];
  const t = span > 0 ? (score - scores[low]) / span : 0;
  return probabilities[low] + t * (probabilities[high] - probabilities[low]);
}

/** Decode a class's score levels and divide them by the class's score scale. */
function decodeClassScores(
  levels: Uint16Array,
  bound: number,
  scale: number,
): Float32Array {
  const scores = new Float32Array(levels.length);
  // A plain loop, since Float32Array.from with a callback takes several times as long
  for (let code = 0; code < levels.length; code++) {
    scores[code] =
      ((levels[code] / SCORE_LEVEL_MAX) * 2 * bound - bound) / scale;
  }
  return scores;
}

/** Build a shown class's table, with its decoded scores and its curve at even steps. */
export function buildClassTable(
  labelClass: LabelClass,
  scores: ClassScores,
  slot: number,
  metadata: ReleaseMetadata,
): ClassTable {
  const curveBottom = labelClass.curve_scores[0];
  const curveTop = labelClass.curve_scores[labelClass.curve_scores.length - 1];
  // Read the curve at CLASS_CURVE_STEPS scores from its first point to its last
  const curve = Float32Array.from({ length: CLASS_CURVE_STEPS }, (_, step) =>
    getClassProbability(
      labelClass,
      curveBottom + (step / (CLASS_CURVE_STEPS - 1)) * (curveTop - curveBottom),
    ),
  );
  return {
    slot,
    stage1: decodeClassScores(
      scores.scores.stage1,
      metadata.stage1_score_bound,
      scores.scale,
    ),
    stage2: decodeClassScores(
      scores.scores.stage2,
      metadata.stage2_score_bound,
      scores.scale,
    ),
    curveBottom,
    curveTop,
    curve,
  };
}

/** Read a class's probability at a score from the class's evenly spaced curve. */
function readCurve(table: ClassTable, score: number): number {
  const span = table.curveTop - table.curveBottom;
  // Place the score on the curve's steps, flat beyond its ends
  const share =
    span > 0 ? Math.min(Math.max((score - table.curveBottom) / span, 0), 1) : 0;
  const step = share * (CLASS_CURVE_STEPS - 1);
  const low = Math.min(Math.floor(step), CLASS_CURVE_STEPS - 2);
  // Interpolate linearly between the two steps around the score
  return (
    table.curve[low] + (step - low) * (table.curve[low + 1] - table.curve[low])
  );
}

/**
 * Write a pixel's most probable shown class and its probability into pixelClasses.
 *
 * Pixels of the same code pair share their class, since a pair's inverse length depends
 * only on its codes. A pixel takes the class of its pair's first pixel, which
 * firstPixels holds by packed ID. Among equally probable classes the first one wins.
 */
function writePixelClass(
  tables: ClassTable[],
  firstPixels: Map<number, number>,
  packedId: number,
  inverseLength: number,
  pixelClasses: Uint8Array,
  pixel: number,
  metadata: ReleaseMetadata,
): void {
  // Copy the class of an earlier pixel of the same pair
  const first = firstPixels.get(packedId);
  if (first !== undefined) {
    pixelClasses[2 * pixel] = pixelClasses[2 * first];
    pixelClasses[2 * pixel + 1] = pixelClasses[2 * first + 1];
    return;
  }
  firstPixels.set(packedId, pixel);
  const [stage1Code, stage2Code] = splitPackedId(packedId, metadata);
  let bestSlot = NO_CLASS;
  let bestProbability = 0;
  // Keep the class that is more probable than every class before it
  for (const table of tables) {
    const probability = readCurve(
      table,
      (table.stage1[stage1Code] + table.stage2[stage2Code]) * inverseLength,
    );
    if (bestSlot === NO_CLASS || probability > bestProbability) {
      bestSlot = table.slot;
      bestProbability = probability;
    }
  }
  pixelClasses[2 * pixel] = bestSlot;
  pixelClasses[2 * pixel + 1] = Math.round(bestProbability * 255);
}

/**
 * Find each pixel's most probable shown class and that class's probability.
 *
 * Returns two bytes per pixel, the class's slot and its probability times 255.
 */
export function findPixelClasses(
  tables: ClassTable[],
  codes: Float32Array,
  inverseLengths: Float32Array,
  metadata: ReleaseMetadata,
): Uint8Array {
  const pixelClasses = new Uint8Array(2 * inverseLengths.length);
  const firstPixels = new Map<number, number>();
  for (let pixel = 0; pixel < inverseLengths.length; pixel++) {
    const packedId =
      (codes[2 * pixel] << metadata.stage2_bits) | codes[2 * pixel + 1];
    writePixelClass(
      tables,
      firstPixels,
      packedId,
      inverseLengths[pixel],
      pixelClasses,
      pixel,
      metadata,
    );
  }
  return pixelClasses;
}

/** Find the most probable shown class of each pixel of a code tile, in pixel order. */
export function findTileClasses(
  png: ArrayBuffer,
  tables: ClassTable[],
  metadata: ReleaseMetadata,
): Uint8Array {
  const image = decode(png);
  const pixelCount = image.width * image.height;
  const pixelClasses = new Uint8Array(2 * pixelCount);
  const firstPixels = new Map<number, number>();
  for (let pixel = 0; pixel < pixelCount; pixel++) {
    const i = pixel * image.channels;
    const packedId = readPackedId(image.data, i);
    // Pixels outside the area have no class
    if (packedId === NO_CODE_ID) {
      pixelClasses[2 * pixel] = NO_CLASS;
      continue;
    }
    writePixelClass(
      tables,
      firstPixels,
      packedId,
      getInverseLength(image.data[i + 3], metadata),
      pixelClasses,
      pixel,
      metadata,
    );
  }
  return pixelClasses;
}

/** Return the share of the pixels whose most probable class has each slot. */
export function getClassShares(pixelClasses: Uint8Array): Float64Array {
  const shares = new Float64Array(MAX_SHOWN_CLASSES);
  const pixelCount = pixelClasses.length / 2;
  for (let pixel = 0; pixel < pixelCount; pixel++) {
    const slot = pixelClasses[2 * pixel];
    if (slot !== NO_CLASS) {
      shares[slot] += 1 / pixelCount;
    }
  }
  return shares;
}

/**
 * Give each active class a colour slot.
 *
 * A class that stays active keeps its slot. The newly active classes take the first
 * free slots, the largest class first, while slots are left.
 */
export function assignClassSlots(
  previous: Map<string, number>,
  activeClasses: LabelClass[],
): Map<string, number> {
  const slots = new Map<string, number>();
  // Keep the slot of each class that stays active
  for (const { key } of activeClasses) {
    const slot = previous.get(key);
    if (slot !== undefined) {
      slots.set(key, slot);
    }
  }
  // Give the newly active classes the first free slots, the largest class first, so
  // the most common classes get the palette's most distinct colours
  const used = new Set(slots.values());
  const bySize = [...activeClasses].sort((a, b) => b.pixels - a.pixels);
  for (const { key } of bySize) {
    if (slots.has(key)) {
      continue;
    }
    const free = Array.from(
      { length: MAX_SHOWN_CLASSES },
      (_, slot) => slot,
    ).find((slot) => !used.has(slot));
    if (free === undefined) {
      break;
    }
    slots.set(key, free);
    used.add(free);
  }
  return slots;
}
