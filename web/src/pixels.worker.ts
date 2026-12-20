import { type ClassTable, findPixelClasses, findTileClasses } from "./classes";
import { createProjection } from "./imagery";
import {
  colorPoints,
  drawStackOffsets,
  findPointImageryTiles,
  findSelectedPixels,
} from "./points";
import { findSelectionBits } from "./selection";
import { decodeCodeTile } from "./tiles";
import type {
  ClassTablesMessage,
  WorkerRequest,
  WorkerResponse,
  WorkerTasks,
} from "./workers";

// The class tables that findTileClasses uses, as the page last sent them
let classTables: ClassTable[] = [];

// Each task's work, from its input to its output
const tasks: {
  [Task in keyof WorkerTasks]: (
    input: WorkerTasks[Task]["input"],
  ) => WorkerTasks[Task]["output"];
} = {
  decodeTile: ({ png }) => decodeCodeTile(png),
  selectPixels: ({ png, view, bounds, metadata }) =>
    findSelectedPixels(png, view, bounds, metadata),
  findPointImageryTiles: ({ positions, metadata, z }) =>
    findPointImageryTiles(positions, createProjection(metadata), z),
  colorPoints: ({ positions, metadata, imagery, z }) =>
    colorPoints(positions, createProjection(metadata), imagery, z),
  drawStackOffsets: ({ codes, stage2Count }) =>
    drawStackOffsets(codes, stage2Count),
  findTileClasses: ({ rgba, metadata }) =>
    findTileClasses(rgba, classTables, metadata),
  findPointClasses: ({ codes, inverseLengths, tables, metadata }) =>
    findPixelClasses(tables, codes, inverseLengths, metadata),
  findSelectionBits: ({ positions, polygons, cells, metadata }) =>
    findSelectionBits(positions, polygons, cells, metadata),
};

/**
 * List the memory of an output's arrays, which moves to the page instead of being
 * copied.
 *
 * An output is an array of numbers or an object of such arrays. Arrays that share
 * their memory list it once.
 */
function listBuffers(output: unknown): ArrayBuffer[] {
  const values = ArrayBuffer.isView(output)
    ? [output]
    : Object.values(output ?? {});
  const buffers = values
    .filter((value) => ArrayBuffer.isView(value))
    .map((view) => view.buffer as ArrayBuffer);
  return [...new Set(buffers)];
}

self.addEventListener(
  "message",
  (event: MessageEvent<WorkerRequest | ClassTablesMessage>) => {
    if ("classTables" in event.data) {
      classTables = event.data.classTables;
      return;
    }
    handleRequest(event.data);
  },
);

/** Run a task and send its output back, or the error it raised. */
function handleRequest(request: WorkerRequest): void {
  const { id } = request;
  try {
    // The request's task and input belong together, which TypeScript cannot follow
    const run = tasks[request.task] as (input: unknown) => unknown;
    const output = run(request.input);
    self.postMessage({ id, output } satisfies WorkerResponse, {
      transfer: listBuffers(output),
    });
  } catch (error) {
    self.postMessage({ id, error: String(error) } satisfies WorkerResponse);
  }
}
