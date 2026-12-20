import type { App, ClassValue } from "./app";
import { loadShownClassTables } from "./classOverlay";
import { chooseCloudLevel, joinPixels, selectTilePixels } from "./points";
import { getRingBounds, type Ring } from "./selection";
import { AREA_ID, NO_CLASS, TOOLTIP_CLASS_COUNT } from "./settings";
import { findVisibleTiles } from "./tiles";
import { runInWorker } from "./workers";

/** Pixels of a selection part with their codes, inverse lengths and weights. */
type PartPixels = {
  codes: Float32Array;
  inverseLengths: Float32Array;
  weights: Float32Array;
};

/** Read the pixels of the area inside a polygon, at the level the cloud would read. */
async function readPolygonPixels(app: App, ring: Ring): Promise<PartPixels> {
  const { metadata } = app;
  const level = chooseCloudLevel(metadata, ring);
  const tiles = findVisibleTiles(metadata, level, getRingBounds([ring]));
  const { count, codes, inverseLengths } = joinPixels(
    await Promise.all(
      tiles.map(([col, row]) =>
        selectTilePixels(metadata, AREA_ID, ring, level, col, row),
      ),
    ),
  );
  // Every pixel of one level stands for the same ground
  return { codes, inverseLengths, weights: new Float32Array(count).fill(1) };
}

/** Collect the clicked cells' pixels, each weighed by the ground that it covers. */
function readCellPixels(app: App): PartPixels {
  return {
    codes: Float32Array.from(
      app.cells.flatMap(({ stage1Code, stage2Code }) => [
        stage1Code,
        stage2Code,
      ]),
    ),
    inverseLengths: Float32Array.from(
      app.cells,
      ({ inverseLength }) => inverseLength,
    ),
    // A cell at level L covers 4^L full-resolution pixels
    weights: Float32Array.from(app.cells, ({ level }) => 4 ** level),
  };
}

/**
 * Find the share of a polygon's or the clicked pixels' ground that each shown class is
 * most probable for, the largest share first.
 *
 * Only the shown classes take part, as in the Classes overlay. Ground where no shown
 * class is most probable counts towards the whole but towards no class.
 */
export async function findClassMakeup(
  app: App,
  ring: Ring | null,
): Promise<ClassValue[]> {
  const [classTables, pixels] = await Promise.all([
    loadShownClassTables(app),
    ring ? readPolygonPixels(app, ring) : readCellPixels(app),
  ]);
  const pixelClasses = await runInWorker("findPointClasses", {
    codes: pixels.codes,
    inverseLengths: pixels.inverseLengths,
    tables: classTables.tables,
    metadata: app.metadata,
  });
  // Sum the weight of the pixels that each slot's class is most probable for
  const slotWeights = new Map<number, number>();
  let totalWeight = 0;
  pixels.weights.forEach((weight, pixel) => {
    const slot = pixelClasses[2 * pixel];
    totalWeight += weight;
    if (slot !== NO_CLASS) {
      slotWeights.set(slot, (slotWeights.get(slot) ?? 0) + weight);
    }
  });
  return classTables.shown
    .map(({ key, slot }) => ({
      key,
      value: totalWeight > 0 ? (slotWeights.get(slot) ?? 0) / totalWeight : 0,
    }))
    .filter(({ value }) => value > 0)
    .sort((a, b) => b.value - a.value)
    .slice(0, TOOLTIP_CLASS_COUNT);
}
