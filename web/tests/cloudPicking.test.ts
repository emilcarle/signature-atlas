import { OrbitView } from "@deck.gl/core";
import { expect, test } from "vitest";
import { buildScreenGrid, findPointAt } from "../src/cloudPicking";

/**
 * Build a camera that looks at the scene's origin from above and to the side.
 *
 * Returns:
 *   viewport: The camera's view of a screen of 800 × 600 pixels.
 */
function buildViewport() {
  const viewport = new OrbitView({ orbitAxis: "Z", fovy: 30 }).makeViewport({
    width: 800,
    height: 600,
    viewState: { target: [0, 0, 0], zoom: 0, rotationX: 40, rotationOrbit: 30 },
  });
  if (!viewport) {
    throw new Error("viewport");
  }
  return viewport;
}

test("a point's square is centred where deck.gl projects the point's place", () => {
  const viewport = buildViewport();
  const places = Float32Array.from([0, 0, 0, 120, -80, 40, -200, 150, -60]);

  const grid = buildScreenGrid(places, 10, viewport);

  for (let point = 0; point < 3; point++) {
    const [x, y] = viewport.project([
      ...places.subarray(3 * point, 3 * point + 3),
    ]);
    expect(grid.x[point]).toBeCloseTo(x, 2);
    expect(grid.y[point]).toBeCloseTo(y, 2);
  }
});

test("the point found at a place is the nearest of the points whose squares cover it, and the later of equally near ones", () => {
  const viewport = buildViewport();
  // Point 0 lies halfway from point 1 to the camera, so both cover the same place.
  // Points 2 and 3 share a place elsewhere.
  const camera = viewport.cameraPosition;
  const places = Float32Array.from([
    ...camera.map((value) => value / 2),
    ...[0, 0, 0],
    ...[150, 100, 0],
    ...[150, 100, 0],
  ]);

  const grid = buildScreenGrid(places, 10, viewport);

  const [originX, originY] = viewport.project([0, 0, 0]);
  const [pairX, pairY] = viewport.project([150, 100, 0]);
  expect(findPointAt(grid, originX, originY)).toBe(0);
  expect(findPointAt(grid, pairX, pairY)).toBe(3);
  expect(findPointAt(grid, 5, 5)).toBe(-1);
});
