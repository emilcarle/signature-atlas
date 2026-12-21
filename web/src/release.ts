import { readScores, type Scores } from "./api";
import {
  AREA_CLOUD_FILE,
  CLASS_SCORES_DIR,
  PINNED_RELEASES,
  RELEASE_URL,
} from "./settings";
import { answered, noRelease } from "./text";

export type ReleaseMetadata = {
  epsg: number;
  west: number;
  north: number;
  pixel_size_m: number;
  width: number;
  height: number;
  stage1_codes: number;
  stage2_codes: number;
  stage2_bits: number;
  tile_size_px: number;
  tiles: [number, number][][];
  inverse_length_min: number;
  inverse_length_max: number;
  stage1_score_bound: number;
  stage2_score_bound: number;
  class_signature_alpha: number;
  ground_signature_alpha: number;
  code_pixel_counts_level: number;
  size_bytes: number;
  cloud_centre: [number, number, number];
};

export type LabelSet = {
  id: string;
  name: string;
  source: string;
  producer: string;
  url: string;
  license: string;
  attribution: string;
  changes: string;
};

export type LabelClass = {
  key: string;
  label_set: string;
  name: string;
  pixels: number;
  best_f1: number;
  threshold: number;
  curve_scores: number[];
  curve_probabilities: number[];
  signature: number[];
  score_scale: number;
};

export type ReleaseLabels = {
  label_sets: LabelSet[];
  classes: LabelClass[];
};

export function getReleaseUrl(area: string): string {
  const release = PINNED_RELEASES[area];
  if (release === undefined) {
    throw new Error(noRelease(area));
  }
  return RELEASE_URL.replaceAll("{area}", area).replaceAll(
    "{release}",
    release,
  );
}

/** Fetch one file of an area's pinned release. */
async function fetchReleaseFile(area: string, file: string): Promise<Response> {
  const response = await fetch(`${getReleaseUrl(area)}/${file}`);
  if (!response.ok) {
    throw new Error(answered(file, response.status));
  }
  return response;
}

async function fetchReleaseJson<T>(area: string, file: string): Promise<T> {
  return (await fetchReleaseFile(area, file)).json();
}

/** Fetch the score levels of a class's own search, named by the class's ID. */
export async function fetchClassScores(
  area: string,
  classId: number,
  metadata: ReleaseMetadata,
): Promise<Scores> {
  const response = await fetchReleaseFile(
    area,
    `${CLASS_SCORES_DIR}/${classId}.bin`,
  );
  return readScores(await response.arrayBuffer(), metadata);
}

/** Fetch every code's position in the cloud of the whole area (x, y and z per code). */
export async function fetchAreaCloud(area: string): Promise<Float32Array> {
  const response = await fetchReleaseFile(area, AREA_CLOUD_FILE);
  return new Float32Array(await response.arrayBuffer());
}

export function fetchReleaseMetadata(area: string): Promise<ReleaseMetadata> {
  return fetchReleaseJson(area, "metadata.json");
}

export function fetchReleaseLabels(area: string): Promise<ReleaseLabels> {
  return fetchReleaseJson(area, "labels.json");
}

export function getClassesByKey(
  labels: ReleaseLabels,
): Map<string, LabelClass> {
  return new Map(
    labels.classes.map((labelClass) => [labelClass.key, labelClass]),
  );
}

export function getSetNames(labels: ReleaseLabels): Map<string, string> {
  return new Map(labels.label_sets.map((set) => [set.id, set.name]));
}
