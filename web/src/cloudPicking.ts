import type { Viewport } from "@deck.gl/core";
import { CLOUD_MIN_POINT_PX, SCREEN_GRID_CELL_PX } from "./settings";

/**
 * The squares of a cloud's points on the screen, sorted into square cells by their
 * centres, so the points near a place on the screen are found without the GPU.
 */
export type ScreenGrid = {
  // The screen that the grid covers, in screen pixels
  width: number;
  height: number;
  // Centre of each point's square on the screen, in screen pixels
  x: Float32Array;
  y: Float32Array;
  // Half the side of each point's square in screen pixels, and the largest of them
  halfSides: Float32Array;
  largestHalfSide: number;
  // How far each point lies in front of the camera, as the GPU measures it for depth
  depths: Float32Array;
  columns: number;
  rows: number;
  // The points of cell c are cellPoints[cellStarts[c]] up to cellPoints[cellStarts[c + 1]]
  cellStarts: Int32Array;
  cellPoints: Int32Array;
};

/**
 * Place a cloud's points on the screen as the GPU draws them, and sort the points on the
 * screen into cells of SCREEN_GRID_CELL_PX pixels.
 *
 * Args:
 *   places: Places of the points in the scene (x, y and z per point).
 *   pointSize: Ground size of each point's pixel, in the scene's metres.
 *   viewport: The camera's view of the scene.
 */
export function buildScreenGrid(
  places: Float32Array,
  pointSize: number,
  viewport: Viewport,
): ScreenGrid {
  const count = places.length / 3;
  const { width, height } = viewport;
  const m = viewport.pixelProjectionMatrix;
  // The GPU draws a point's square at its ground size over its depth, scaled as at the
  // camera's focal distance, and at least CLOUD_MIN_POINT_PX wide
  const p = viewport.projectionMatrix;
  const focalDepth = -viewport.focalDistance * p[11] + p[15] || 1;
  const sizeTimesDepth =
    pointSize *
    viewport.distanceScales.unitsPerMeter[2] *
    viewport.scale *
    focalDepth;
  const x = new Float32Array(count);
  const y = new Float32Array(count);
  const halfSides = new Float32Array(count);
  const depths = new Float32Array(count);
  const columns = Math.ceil(width / SCREEN_GRID_CELL_PX);
  const rows = Math.ceil(height / SCREEN_GRID_CELL_PX);
  // Each point's cell, or -1 for a point whose square lies off the screen
  const cells = new Int32Array(count).fill(-1);
  const cellStarts = new Int32Array(columns * rows + 1);
  let largestHalfSide = 0;
  for (let point = 0; point < count; point++) {
    const px = places[3 * point];
    const py = places[3 * point + 1];
    const pz = places[3 * point + 2];
    // Project the place with the camera's matrix, as deck.gl's viewport.project does
    const depth = m[3] * px + m[7] * py + m[11] * pz + m[15];
    if (depth <= 0) {
      continue;
    }
    x[point] = (m[0] * px + m[4] * py + m[8] * pz + m[12]) / depth;
    y[point] = (m[1] * px + m[5] * py + m[9] * pz + m[13]) / depth;
    halfSides[point] = Math.max(sizeTimesDepth / depth, CLOUD_MIN_POINT_PX) / 2;
    depths[point] = depth;
    // Keep the points whose squares reach onto the screen, in the cell of their centre
    // or the nearest cell on the screen
    const half = halfSides[point];
    if (
      x[point] + half < 0 ||
      x[point] - half > width ||
      y[point] + half < 0 ||
      y[point] - half > height
    ) {
      continue;
    }
    const column = Math.min(
      Math.max(Math.floor(x[point] / SCREEN_GRID_CELL_PX), 0),
      columns - 1,
    );
    const row = Math.min(
      Math.max(Math.floor(y[point] / SCREEN_GRID_CELL_PX), 0),
      rows - 1,
    );
    cells[point] = row * columns + column;
    cellStarts[cells[point] + 1]++;
    largestHalfSide = Math.max(largestHalfSide, half);
  }
  // Turn the number of points per cell into where each cell's points start
  for (let cell = 0; cell < columns * rows; cell++) {
    cellStarts[cell + 1] += cellStarts[cell];
  }
  // Write each point after the points of its cell written before it
  const cellPoints = new Int32Array(cellStarts[columns * rows]);
  const written = cellStarts.slice(0, columns * rows);
  for (let point = 0; point < count; point++) {
    if (cells[point] >= 0) {
      cellPoints[written[cells[point]]++] = point;
    }
  }
  return {
    width,
    height,
    x,
    y,
    halfSides,
    largestHalfSide,
    depths,
    columns,
    rows,
    cellStarts,
    cellPoints,
  };
}

/**
 * Find the point drawn on top at a place on the screen, or -1 if no point covers it.
 *
 * Of the points whose squares cover the place, the GPU draws the one nearest to the
 * camera on top, and of equally near points the one drawn last.
 */
export function findPointAt(grid: ScreenGrid, x: number, y: number): number {
  // Look through the cells within reach of the largest square around the place
  const reach = Math.ceil(grid.largestHalfSide / SCREEN_GRID_CELL_PX);
  const column = Math.floor(x / SCREEN_GRID_CELL_PX);
  const row = Math.floor(y / SCREEN_GRID_CELL_PX);
  let found = -1;
  for (
    let cellRow = Math.max(row - reach, 0);
    cellRow <= Math.min(row + reach, grid.rows - 1);
    cellRow++
  ) {
    for (
      let cellColumn = Math.max(column - reach, 0);
      cellColumn <= Math.min(column + reach, grid.columns - 1);
      cellColumn++
    ) {
      const cell = cellRow * grid.columns + cellColumn;
      for (let i = grid.cellStarts[cell]; i < grid.cellStarts[cell + 1]; i++) {
        const point = grid.cellPoints[i];
        const half = grid.halfSides[point];
        const covers =
          Math.abs(x - grid.x[point]) <= half &&
          Math.abs(y - grid.y[point]) <= half;
        // Keep the nearest point, and of equally near points the later one
        const onTop =
          found < 0 ||
          grid.depths[point] < grid.depths[found] ||
          (grid.depths[point] === grid.depths[found] && point > found);
        if (covers && onTop) {
          found = point;
        }
      }
    }
  }
  return found;
}
