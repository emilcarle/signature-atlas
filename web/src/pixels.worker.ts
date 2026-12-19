import { findPixelClasses, findTileClasses } from "./classes";
import { createProjection } from "./imagery";
import {
  colorPoints,
  drawStackOffsets,
  findPointImageryTiles,
  findSelectedPixels,
} from "./points";
import { decodeCodeTile } from "./tiles";
import type { WorkerRequest, WorkerResponse } from "./workers";

function runTask(request: WorkerRequest): {
  output: unknown;
  transfer: Transferable[];
} {
  if (request.task === "decodeTile") {
    const output = decodeCodeTile(request.input.png);
    return {
      output,
      transfer: [output.rgba.buffer, output.area.buffer] as ArrayBuffer[],
    };
  }
  if (request.task === "findTileClasses") {
    const { png, tables, metadata } = request.input;
    const output = findTileClasses(png, tables, metadata);
    return { output, transfer: [output.buffer as ArrayBuffer] };
  }
  if (request.task === "findPointClasses") {
    const { codes, inverseLengths, tables, metadata } = request.input;
    const output = findPixelClasses(tables, codes, inverseLengths, metadata);
    return { output, transfer: [output.buffer as ArrayBuffer] };
  }
  if (request.task === "colorPoints") {
    const { positions, metadata, imagery, z } = request.input;
    const output = colorPoints(
      positions,
      createProjection(metadata),
      imagery,
      z,
    );
    return { output, transfer: [output.buffer as ArrayBuffer] };
  }
  if (request.task === "drawStackOffsets") {
    const { codes, stage2Count } = request.input;
    const output = drawStackOffsets(codes, stage2Count);
    return { output, transfer: [output.buffer as ArrayBuffer] };
  }
  if (request.task === "findPointImageryTiles") {
    const { positions, metadata, z } = request.input;
    const output = findPointImageryTiles(
      positions,
      createProjection(metadata),
      z,
    );
    return { output, transfer: [] };
  }
  const { png, view, bounds, metadata } = request.input;
  const output = findSelectedPixels(png, view, bounds, metadata);
  return {
    output,
    transfer: [
      output.positions.buffer,
      output.codes.buffer,
      output.inverseLengths.buffer,
    ] as ArrayBuffer[],
  };
}

self.addEventListener("message", (event: MessageEvent<WorkerRequest>) => {
  const { id } = event.data;
  try {
    const { output, transfer } = runTask(event.data);
    self.postMessage({ id, output } satisfies WorkerResponse, { transfer });
  } catch (error) {
    self.postMessage({ id, error: String(error) } satisfies WorkerResponse);
  }
});
