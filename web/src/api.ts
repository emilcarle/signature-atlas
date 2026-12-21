import type { ReleaseMetadata } from "./release";
import type { SelectionPolygons } from "./selection";
import {
  API_URL,
  BODY_HASH_HEADER,
  CLOUD_CENTRE_HEADER,
  CLOUD_EXPLAINED_VARIANCE_HEADER,
  CLOUD_SIMILARITY_UNIT_HEADER,
  PINNED_RELEASES,
  QUERY_HEADER,
  SELECTION_PARTS_HEADER,
  SLIDER_MARKS_HEADER,
  SLIDER_POSITIONS,
} from "./settings";
import { answered, TEXT } from "./text";

export type Scores = {
  stage1: Uint16Array;
  stage2: Uint16Array;
};

export type ClassMark = {
  key: string;
  position: number;
  f1: number;
};

export type SliderTable = {
  thresholds: Float32Array;
  shares: Float32Array;
  marks: ClassMark[];
};

/** A selection part's full-resolution pixels and its share of the search's weight. */
export type PartWeight = {
  pixels: number;
  weight: number;
};

/** The parts of a search's selection by kind, each kind in the selection's order. */
export type SelectionParts = {
  polygons: PartWeight[];
  cells: PartWeight[];
  classes: PartWeight[];
};

export type SearchResult = {
  scores: Scores;
  table: SliderTable;
  query: number[];
  parts: SelectionParts;
};

/** A clicked cell as the API takes it: pyramid level, column and row. */
export type CellKey = [number, number, number];

export type CloudClass = {
  key: string;
  share: number;
  position: [number, number, number];
};

export type CloudResult = {
  positions: Float32Array;
  centre: [number, number, number];
  explainedVariance: number[];
  similarityUnit: number | null;
  // The slider's 0 % and 100 % similarity once the first axis is stretched to them
  axisRamp: [number, number] | null;
  classes: CloudClass[];
};

export type PixelClass = {
  key: string;
  probability: number;
  similarity: number;
};

export type PixelInfo = {
  classes: PixelClass[];
  signature: number[] | null;
};

function readNumbers(response: Response, header: string): number[] {
  return (response.headers.get(header) ?? "").split(",").map(Number);
}

async function hashBody(body: string): Promise<string> {
  const digest = await crypto.subtle.digest(
    "SHA-256",
    new TextEncoder().encode(body),
  );
  return Array.from(new Uint8Array(digest), (byte) =>
    byte.toString(16).padStart(2, "0"),
  ).join("");
}

export function wakeApi(): void {
  fetch(`${API_URL}/health`).catch(() => {});
}

async function request(
  path: string,
  init: RequestInit = {},
): Promise<Response> {
  const headers = new Headers(init.headers);
  if (typeof init.body === "string") {
    headers.set(BODY_HASH_HEADER, await hashBody(init.body));
  }
  const response = await fetch(`${API_URL}${path}`, { ...init, headers }).catch(
    () => {
      throw new Error(TEXT.unreachable);
    },
  );
  if (response.status === 429) {
    throw new Error(TEXT.busy);
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(
      typeof body.detail === "string"
        ? body.detail
        : answered(path, response.status),
    );
  }
  return response;
}

function post(path: string, body: unknown): Promise<Response> {
  return request(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

/** Split the score levels at the start of a buffer into the two stages' codes. */
export function readScores(
  buffer: ArrayBuffer,
  release: ReleaseMetadata,
): Scores {
  const levels = new Uint16Array(
    buffer,
    0,
    release.stage1_codes + release.stage2_codes,
  );
  return {
    stage1: levels.subarray(0, release.stage1_codes),
    stage2: levels.subarray(release.stage1_codes),
  };
}

export async function readSearchResult(
  response: Response,
  release: ReleaseMetadata,
): Promise<SearchResult> {
  const buffer = await response.arrayBuffer();
  const scoreBytes = 2 * (release.stage1_codes + release.stage2_codes);
  if (buffer.byteLength !== scoreBytes + 2 * 4 * SLIDER_POSITIONS) {
    throw new Error(TEXT.searchMismatch);
  }
  const table = new Float32Array(buffer.slice(scoreBytes));
  return {
    scores: readScores(buffer, release),
    table: {
      thresholds: table.subarray(0, SLIDER_POSITIONS),
      shares: table.subarray(SLIDER_POSITIONS),
      marks: JSON.parse(response.headers.get(SLIDER_MARKS_HEADER) ?? "[]"),
    },
    query: readNumbers(response, QUERY_HEADER),
    parts: {
      polygons: [],
      cells: [],
      classes: [],
      ...JSON.parse(response.headers.get(SELECTION_PARTS_HEADER) ?? "{}"),
    },
  };
}

export async function fetchSelectionSearch(
  area: string,
  polygons: SelectionPolygons | null,
  cells: CellKey[],
  classes: string[],
  release: ReleaseMetadata,
): Promise<SearchResult> {
  const response = await post(`/areas/${area}/similar`, {
    polygons,
    cells,
    classes,
  });
  return readSearchResult(response, release);
}

export async function readCloudResult(
  response: Response,
  release: ReleaseMetadata,
): Promise<CloudResult> {
  const buffer = await response.arrayBuffer();
  // Three float32 values per code come first, then the cloud classes as JSON
  const positionBytes = 3 * 4 * (release.stage1_codes + release.stage2_codes);
  if (buffer.byteLength < positionBytes) {
    throw new Error(TEXT.cloudMismatch);
  }
  const [x, y, z] = readNumbers(response, CLOUD_CENTRE_HEADER);
  const similarityUnit = response.headers.get(CLOUD_SIMILARITY_UNIT_HEADER);
  return {
    positions: new Float32Array(buffer.slice(0, positionBytes)),
    centre: [x, y, z],
    explainedVariance: readNumbers(response, CLOUD_EXPLAINED_VARIANCE_HEADER),
    similarityUnit: similarityUnit === null ? null : Number(similarityUnit),
    axisRamp: null,
    classes: JSON.parse(
      new TextDecoder().decode(new Uint8Array(buffer, positionBytes)),
    ),
  };
}

export async function fetchCloud(
  area: string,
  view: SelectionPolygons,
  query: number[] | null,
  release: ReleaseMetadata,
): Promise<CloudResult> {
  const response = await post(`/areas/${area}/cloud`, { view, query });
  return readCloudResult(response, release);
}

export async function fetchPixelInfo(
  area: string,
  packedId: number,
  inverseLengthByte: number,
): Promise<PixelInfo> {
  const query = new URLSearchParams({
    release: PINNED_RELEASES[area],
    packed_id: String(packedId),
    inverse_length_byte: String(inverseLengthByte),
  });
  const response = await request(`/areas/${area}/pixel-info?${query}`);
  const info = await response.json();
  // An answer cached before pixels had signatures has none
  return { classes: info.classes, signature: info.signature ?? null };
}
