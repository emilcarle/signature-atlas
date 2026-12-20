import type { ClassTable } from "./classes";
import type { SelectedPixels } from "./points";
import type { ReleaseMetadata } from "./release";
import type { Bounds } from "./scene";
import type { Ring } from "./selection";
import { MAX_WORKERS } from "./settings";
import type { DecodedTile } from "./tiles";

export type WorkerTasks = {
  decodeTile: { input: { png: ArrayBuffer }; output: DecodedTile };
  selectPixels: {
    input: {
      png: ArrayBuffer;
      view: Ring;
      bounds: Bounds;
      metadata: ReleaseMetadata;
    };
    output: SelectedPixels;
  };
  findPointImageryTiles: {
    input: { positions: Float32Array; metadata: ReleaseMetadata; z: number };
    output: [number, number][];
  };
  colorPoints: {
    input: {
      positions: Float32Array;
      metadata: ReleaseMetadata;
      imagery: Map<string, ImageData>;
      z: number;
    };
    output: Uint8Array;
  };
  drawStackOffsets: {
    input: { codes: Float32Array; stage2Count: number };
    output: Float32Array;
  };
  // Uses the class tables that the workers hold, as setWorkerClassTables sent them
  findTileClasses: {
    input: { png: ArrayBuffer; metadata: ReleaseMetadata };
    output: Uint8Array;
  };
  findPointClasses: {
    input: {
      codes: Float32Array;
      inverseLengths: Float32Array;
      tables: ClassTable[];
      metadata: ReleaseMetadata;
    };
    output: Uint8Array;
  };
  findSelectionBits: {
    input: {
      positions: Float32Array;
      polygons: Ring[];
      cells: { level: number; col: number; row: number }[];
      metadata: ReleaseMetadata;
    };
    output: Uint16Array;
  };
};

export type WorkerRequest = {
  [Task in keyof WorkerTasks]: {
    id: number;
    task: Task;
    input: WorkerTasks[Task]["input"];
  };
}[keyof WorkerTasks];

/** New class tables for findTileClasses, which each worker keeps until the next ones. */
export type ClassTablesMessage = { classTables: ClassTable[] };

export type WorkerResponse = { id: number; output?: unknown; error?: string };

type PoolWorker = { worker: Worker; busy: number };

const pool: PoolWorker[] = [];
const waiting = new Map<
  number,
  {
    resolve: (output: unknown) => void;
    reject: (error: Error) => void;
    poolWorker: PoolWorker;
  }
>();
let nextId = 0;
let latestClassTables: ClassTable[] | null = null;

function getIdlestWorker(): PoolWorker {
  const idlest = pool.reduce<PoolWorker | null>(
    (best, candidate) =>
      best === null || candidate.busy < best.busy ? candidate : best,
    null,
  );
  const poolSize = Math.min(
    MAX_WORKERS,
    Math.max(navigator.hardwareConcurrency - 1, 1),
  );
  if (idlest && (idlest.busy === 0 || pool.length >= poolSize)) {
    return idlest;
  }
  const poolWorker: PoolWorker = {
    worker: new Worker(new URL("./pixels.worker.ts", import.meta.url), {
      type: "module",
    }),
    busy: 0,
  };
  // A new worker receives the current class tables before any task
  if (latestClassTables) {
    poolWorker.worker.postMessage({
      classTables: latestClassTables,
    } satisfies ClassTablesMessage);
  }
  poolWorker.worker.addEventListener(
    "message",
    (event: MessageEvent<WorkerResponse>) => {
      const { id, output, error } = event.data;
      const task = waiting.get(id);
      if (!task) {
        return;
      }
      waiting.delete(id);
      poolWorker.busy--;
      if (error === undefined) {
        task.resolve(output);
      } else {
        task.reject(new Error(error));
      }
    },
  );
  pool.push(poolWorker);
  return poolWorker;
}

/**
 * Send new class tables to every worker, once instead of with each tile.
 *
 * A worker handles its messages in order, so each tile's classes are found with the
 * tables that were current when the tile was sent.
 */
export function setWorkerClassTables(tables: ClassTable[]): void {
  latestClassTables = tables;
  for (const { worker } of pool) {
    worker.postMessage({ classTables: tables } satisfies ClassTablesMessage);
  }
}

export function runInWorker<Task extends keyof WorkerTasks>(
  task: Task,
  input: WorkerTasks[Task]["input"],
  transfer: Transferable[] = [],
): Promise<WorkerTasks[Task]["output"]> {
  const poolWorker = getIdlestWorker();
  poolWorker.busy++;
  const id = nextId++;
  return new Promise((resolve, reject) => {
    waiting.set(id, {
      resolve: (output) => resolve(output as WorkerTasks[Task]["output"]),
      reject,
      poolWorker,
    });
    poolWorker.worker.postMessage({ id, task, input }, transfer);
  });
}
