import { expect, test } from "vitest";
import type { ReleaseMetadata } from "../src/release";
import {
  buildSelectionPolygons,
  findPolygonProblem,
  findSelectionBits,
  getViewRing,
  type Ring,
} from "../src/selection";
import {
  CELLS_BIT,
  SELECTION_MAX_POLYGONS,
  SELECTION_MAX_VERTICES,
} from "../src/settings";
import { polygonLimit, TOO_FEW_VERTICES, vertexLimit } from "../src/text";

test("drawn polygons reach the API closed and in UTM metres", () => {
  const metadata = {
    west: 600_000,
    north: 5_300_000,
    pixel_size_m: 10,
    width: 200,
    height: 100,
  } as ReleaseMetadata;
  const rings: Ring[] = [
    [
      [0, 0],
      [100, 0],
      [100, 50],
    ],
    [
      [-500, -200],
      [-400, -200],
      [-400, -100],
    ],
  ];

  expect(buildSelectionPolygons(rings, metadata)).toEqual({
    type: "MultiPolygon",
    coordinates: [
      [
        [
          [601_000, 5_299_500],
          [601_100, 5_299_500],
          [601_100, 5_299_550],
          [601_000, 5_299_500],
        ],
      ],
      [
        [
          [600_500, 5_299_300],
          [600_600, 5_299_300],
          [600_600, 5_299_400],
          [600_500, 5_299_300],
        ],
      ],
    ],
  });
});

const triangle: Ring = [
  [0, 0],
  [1, 0],
  [0, 1],
];

test.each([
  { rings: [], draft: triangle.slice(0, 2), problem: TOO_FEW_VERTICES },
  {
    rings: Array(SELECTION_MAX_POLYGONS - 1).fill(triangle),
    draft: triangle,
    problem: null,
  },
  {
    rings: [Array(SELECTION_MAX_VERTICES - 5).fill([0, 0])],
    draft: triangle,
    problem: null,
  },
  {
    rings: Array(SELECTION_MAX_POLYGONS).fill(triangle),
    draft: triangle,
    problem: polygonLimit(SELECTION_MAX_POLYGONS),
  },
  {
    rings: [Array(SELECTION_MAX_VERTICES - 4).fill([0, 0])],
    draft: triangle,
    problem: vertexLimit(SELECTION_MAX_VERTICES),
  },
] as { rings: Ring[]; draft: Ring; problem: string | null }[])(
  "a polygon joins the drawn polygons only with 3 vertices and within the API's caps ($problem)",
  ({ rings, draft, problem }) => {
    expect(findPolygonProblem(rings, draft)).toBe(problem);
  },
);

test.each([
  {
    corners: [
      [50, 50],
      [300, 50],
      [300, 300],
      [50, 300],
    ],
    expected: [
      [50, 50],
      [100, 50],
      [100, 100],
      [50, 100],
    ],
  },
  {
    corners: [
      [200, 0],
      [300, 0],
      [300, 100],
      [200, 100],
    ],
    expected: null,
  },
])(
  "the cloud of the view selects the part of the raster in view",
  ({ corners, expected }) => {
    expect(getViewRing(corners as Ring, [-100, -100, 100, 100])).toEqual(
      expected,
    );
  },
);

test("a point carries bit i for each polygon i that holds it and CELLS_BIT inside a clicked pixel", () => {
  // A raster of 4 × 4 pixels of 10 m, centred on the scene's origin
  const metadata = {
    pixel_size_m: 10,
    width: 4,
    height: 4,
  } as ReleaseMetadata;
  const polygons: Ring[] = [
    [
      [-20, -20],
      [0, -20],
      [0, 20],
      [-20, 20],
    ],
    [
      [-10, -10],
      [20, -10],
      [20, 10],
      [-10, 10],
    ],
  ];
  // The pixel at level 0, column 3 and row 0 covers x from 10 to 20 and y from 10 to 20
  const cells = [{ level: 0, col: 3, row: 0 }];
  const positions = Float32Array.from([
    ...[-15, 15, 0],
    ...[-5, 5, 0],
    ...[15, 5, 0],
    ...[15, 15, 0],
  ]);

  const bits = findSelectionBits(positions, polygons, cells, metadata);

  expect([...bits]).toEqual([0b01, 0b11, 0b10, 1 << CELLS_BIT]);
});
