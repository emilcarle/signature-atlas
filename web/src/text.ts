import type { Overlay } from "./settings";

export const TEXT = {
  pageTitle: "The Signature Atlas",
  title: "The Signature Atlas",
  subtitle: "Upper Bavaria, 2024",
  atlasTip: "Open the Signature Atlas",
  atlasHeading: "Signature Atlas",
  atlasIntro:
    "Signatures of land cover and crop types, derived from official maps. Activate a signature to show it in the overlays, inspect it, or add it to the search.",
  polygons: "Polygons",
  cells: "Pixels",
  signatures: "Signatures",
  clearGroup: "Clear",
  clearItem: "Remove",
  inspectItem: "Inspect",
  tooltipClose: "Close",
  emptySelection:
    "Nothing selected yet. Click pixels, draw polygons, or add signatures from the Signature Atlas, which opens from the title.",
  signature: "Search signature",
  signatureTip: "Show the search signature",
  signatureHeading: "Search signature",
  signatureIntro:
    "The search ranks every pixel by this signature. Polygons, pixels and signatures weigh the same, and so does each part of a kind.",
  addSignature: "Add to search",
  signatureAdded: "In the search",
  datasetAll: "Activate every signature of this dataset",
  datasetNone: "Deactivate every signature of this dataset",
  f1: "F1",
  viewToggle: "View",
  mapView: "Map View",
  cloudView: "Cloud View",
  overlayPanel: "Overlay",
  inspect: "Inspect",
  pixel: "Pixel",
  polygon: "Polygon",
  clear: "Clear",
  clearTip: "Clear the selection",
  about: "About",
  similarityScore: "similarity score",
  slider: "Similarity threshold",
  legend: "Legend",
  legendScale: "Similarity score",
  legendAssociation: "Probability of the most probable signature",
  legendThreshold: "Above the similarity threshold",
  legendSelection: "Selection",
  smallScreenHeading: "Made for desktop browsers",
  smallScreenBody:
    "This map needs a large screen and a mouse or trackpad to inspect places, draw polygons and turn the point cloud. On this device, parts of it may not fit or respond.",
  smallScreenContinue: "Continue anyway",
  unavailableHeading: "Not available right now",
  unavailableBody:
    "The atlas can't be reached. It may be paused after unusual traffic, so please try again later.",
  aboutHeading: "About the Signature Atlas",
  aboutClose: "Close",
  aboutPrevious: "Previous page",
  aboutNext: "Next page",
  tooltipNothingSelected: "Similarity: nothing selected",
  tooltipCells: "Clicked pixels",
  tooltipNoSignatures: "No active signature",
  outsideView: "Move the area into view to see its cloud",
  searchFailed: "Search failed.",
  cloudFailed: "No cloud.",
  inspectFailed: "Could not read the pixel.",
  signatureFailed: "Could not load the signature.",
  loadFailed: "Could not load the area.",
  unreachable:
    "The atlas can't be reached. It may be paused after unusual traffic, so please try again later.",
  busy: "The atlas is busy. Please try again in a moment.",
  searchMismatch: "The search answer doesn't match the page's slider settings",
  cloudMismatch: "The cloud answer doesn't match the page's release",
  emptyView: "The view is empty",
  noCanvas: "The browser has no 2D canvas",
  similarityAxis: "Similarity",
  introSubtitle: "Representing land cover by what it is instead of where it is",
  introEnter: "Enter the atlas with this signature",
} as const;

export const OVERLAY_NAMES: Record<Overlay, string> = {
  trueColour: "True Colour",
  desaturated: "Desaturated",
  similarity: "Similarity",
  classes: "Signatures",
  association: "Association",
};

export function formatPercent(value: number, digits = 1): string {
  return `${value.toFixed(digits)} %`;
}

/** Write the share of the intro's pixels that a signature lights. */
export function introShare(share: number): string {
  return `${formatPercent(100 * share)} of the pixels`;
}

export function polygonName(index: number): string {
  return `Polygon ${index + 1}`;
}

export function signatureName(setName: string, className: string): string {
  return `${setName}, ${className}`;
}

export function groupCount(count: number, max: number): string {
  return `${count.toLocaleString("en")} / ${max.toLocaleString("en")}`;
}

export function polygonLimit(max: number): string {
  return `At most ${max} polygons. Remove one to draw a new one`;
}

export function vertexLimit(max: number): string {
  return `At most ${max} vertices. Remove a polygon or draw a simpler one`;
}

export function cellLimit(max: number): string {
  return `At most ${max.toLocaleString("en")} pixels. Remove some to click new ones`;
}

export function signatureLimit(max: number): string {
  return `At most ${max} signatures in the search. Remove one to add another`;
}

export const TOO_FEW_VERTICES = "Place at least 3 vertices";

export function pixelCount(count: number): string {
  return `${count.toLocaleString("en")} ${count === 1 ? "pixel" : "pixels"}`;
}

/** Describe a part's full-resolution pixels and its weight in the search. */
export function partFacts(pixels: number, weight: number): string {
  return `${pixels.toLocaleString("en")} px · weight ${formatPercent(weight * 100, 0)}`;
}

export function signatureFacts(f1: number, weight: number | null): string {
  return weight === null
    ? `F1 ${f1.toFixed(2)}`
    : `F1 ${f1.toFixed(2)} · weight ${formatPercent(weight * 100, 0)}`;
}

export function partWeight(weight: number): string {
  return `${formatPercent(weight * 100, 0)} weight`;
}

export function tooltipSimilarity(percent: string): string {
  return `Similarity: ${percent}`;
}

export function principalAxis(rank: number, share: number): string {
  return `PC${rank} · ${Math.round(share * 100)} %`;
}

export function markText(classes: string[], percent: string): string {
  return `${classes.join(", ")} at ${percent}`;
}

export function markSignature(name: string, f1: number): string {
  return `${name} (F1 ${f1.toFixed(2)})`;
}

export function noRelease(area: string): string {
  return `No release of ${area} is pinned`;
}

export function answered(what: string, status: number): string {
  return `${what} answered ${status}`;
}

/** Join the names of label sets that share a source into one data cell's prefix. */
export function labelSetNames(names: string[]): string {
  return `${names.join(" and ")} signatures, from `;
}

export const ABOUT = {
  pages: [
    "What is the Signature Atlas?",
    "How is the Signature Atlas built?",
    "Attribution",
  ],
  description:
    '<span class="about-name">The Signature Atlas</span> turns land-cover classes into signatures in an embedding space instead of areas on a map. Query them for similar pixels, combine them into new land-cover maps, or search for land cover no existing signature captures.',
  whyColumns: ["Land-cover products", "The Signature Atlas"],
  whyCaptions: [
    "Arable land class assigned per pixel",
    "Arable land signature associated with every pixel on a scale",
  ],
  productClasses: ["Arable land", "Grassland", "Forest"],
  whyRows: [
    [
      "A class is <b>where it is</b>",
      "A signature is <b>what characterizes it</b>",
    ],
    [
      "One fixed set of classes each",
      "All signatures unified, combined freely",
    ],
    ["One class per pixel", "A probability for every signature"],
    ["Fixed boundaries", "Boundaries set on-the-fly"],
    ["Spatial distribution only", "Spatial distribution and relationships"],
  ],
  // The example signatures of the figures, in the order of their colour slots
  exampleSignatures: ["Arable land", "Maize", "Grassland"],
  searchHeading: "How a search works",
  searchSteps: [
    "Make a selection",
    "Derive signature",
    "Score pixels",
    "Highlight matches",
  ],
  featuresHeading: "Features",
  features: [
    "Blend signatures",
    "Compose maps",
    "Understand association",
    "Inspect pixels",
    "Assess quality",
    "Delimit classes",
    "Explore similarity",
    "View relationships",
  ],
  associationCard: ["low", "high"],
  termsHeading: "Terms",
  terms: [
    [
      "Embedding space",
      "Google's AlphaEarth embeddings contain 64-dimensional vectors in a 10 m spatial resolution learned from a year of satellite observations. Pixels with similar land cover have similar vectors.",
    ],
    [
      "Signature",
      "A direction in embedding space that points to what sets the selection apart from the area.",
    ],
    [
      "Similarity score",
      "A pixel's position along the signature from 100 % (most similar) to 0 % (least similar).",
    ],
    [
      "Similarity threshold",
      "Cut-off for similarity scores with markers above the slider identifying thresholds where the highlight best matches an active signature.",
    ],
    [
      "Association",
      "A pixel's probability for its most probable signature among the active signatures.",
    ],
    [
      "F1",
      "The best harmonic mean under a precision-recall curve against the signature's class in the source dataset from 0 (weak) to 1 (strong).",
    ],
  ],
  offline: ["Offline", "a DVC pipeline prepares files for release."],
  online: [
    "Online",
    "the app is served via an API on AWS Lambda and deck.gl in the browser.",
  ],
  pipelineStages: [
    ["Inputs", "A config file, a boundary (GeoJSON) and source datasets."],
    ["Export", "Download embeddings as int8 GeoTIFFs in 20 km tiles."],
    ["Sampling", "Sets of training samples drawn by weight based on rarity."],
    [
      "Training",
      "Train 15 two-stage k-means codebooks with 5 bit splits and 3 sample weightings.",
    ],
    [
      "Assignment",
      "Assign each pixel two codes based on the winning codebook.",
    ],
    [
      "Labels",
      "Derive signatures from source datasets and assess their quality.",
    ],
    [
      "Evaluation",
      "Calculate evaluation metrics for the best codebook based on an evaluation sample.",
    ],
    ["Release", "Writes the files the API and page serve."],
  ],
  publish: "publish",
  embeddingsHeading: "Google AlphaEarth embeddings",
  embeddingsLabels: {
    pixel: "1 pixel, 10 m",
    first: "A00",
    last: "A63",
    dimensions: "64-dimensional vector",
    bytes: "64 bytes (int8)",
  },
  quantizationHeading: "Residual vector quantization",
  quantizationLead:
    "The raw embeddings are too large to be hostable and instantly queryable at scale. Each pixel's 64 bytes (int8) become 4: two codes and an inverse length.",
  quantizationSteps: [
    "Calculate K₁ = 65,535 means",
    "Calculate K₂ = 256 offsets",
    "Approximate the pixels",
    "Store the approximation",
  ],
  quantizationLabels: {
    pixel: "pixel",
    mean: "mean #4,172",
    leftover: "leftover",
    offset: "offset #37",
    meanAlone: "mean",
    offsetAlone: "offset",
    rescale: "× inverse length",
    rebuilt: "≈ pixel",
    unit: "length 1",
    origin: "0",
  },
  quantizationBytes: ["mean #4,172", "offset #37", "inverse length"],
  quantizationStats: [
    ["65,791", "vectors approximate 175 M pixels"],
    ["−99.4 %", "in memory, 11.2 GB → 66 MB"],
    ["−88.7 %", "in storage, 6.23 GB → 703 MB"],
  ],
  evaluationHeading: "Signatures and evaluation",
  evaluationSteps: [
    [
      "Create signatures",
      "Each signature determines what sets it apart from the mean of all pixels.",
    ],
    [
      "Calculate the best F1",
      "A precision-recall curve identifies the best F1 for each signature.",
    ],
    [
      "Codebook fidelity",
      "The codebook search reaches 96–98&nbsp;% of the raw search's F1.",
    ],
  ],
  signatureLabels: {
    map: "source map",
    space: "class vs area",
    signature: "signature",
  },
  f1Labels: { retrieved: "retrieved", best: "best F1", legend: "similarity" },
  chartSeries: ["Raw search", "Codebook"],
  chartRows: [
    ["LBM-DE", [0.524, 0.514]],
    ["CORINE", [0.504, 0.493]],
    ["Crop types", [0.351, 0.355]],
  ] as [string, number[]][],
  servingNodes: [
    ["pages", "GitHub Pages", "hosts the page", 1, 1, ""],
    ["actions", "GitHub Actions", "tests and deploys", 1, 2, "dashed"],
    [
      "browser",
      "Browser · deck.gl",
      "the GPU renders the visuals",
      3,
      1,
      "accent",
    ],
    ["eox", "EOX", "Sentinel-2 imagery", 3, 2, "narrow"],
    ["killswitch", "Kill switch", "stops a usage spike", 4, 2, "dashed narrow"],
    ["cloudfront", "CloudFront", "delivers the release files", 5, 1, ""],
    ["lambda", "Lambda · FastAPI", "calculates the scores", 5, 2, "accent"],
    ["s3", "S3", "release files", 8, 1, ""],
  ] as [string, string, string, number, number, string][],
  servingLabels: {
    codeTiles: "code tiles",
    tilesAndScores: "tiles and scores",
    page: "the page",
  },
  sourcesColumns: ["Data", "License", "Attribution", "Changes"],
  sources: [
    [
      'The Signature Atlas, <a href="https://github.com/emilcarle/signature-atlas">its code</a>',
      '<a href="https://github.com/emilcarle/signature-atlas/blob/main/LICENSE">MIT License</a>',
      "Copyright (c) 2026 Emil Dietrich",
      "None",
    ],
    [
      "AlphaEarth Foundations Satellite Embedding, 2024, read through Earth Engine",
      '<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>',
      "The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind.",
      "Compressed into a codebook",
    ],
    [
      '<a href="https://cloudless.eox.at">EOxCloudless</a> Sentinel-2 cloudless 2024, EOX\'s tile service',
      '<a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>, <a href="https://cloudless.eox.at/license-non-commercial">noncommercial use</a>',
      'EOxCloudless <a href="https://cloudless.eox.at">https://cloudless.eox.at</a> by EOX IT Services GmbH (Contains modified Copernicus Sentinel data 2024)',
      "None",
    ],
    [
      "OpenStreetMap administrative boundaries",
      '<a href="https://opendatacommons.org/licenses/odbl/1-0/">ODbL 1.0</a>',
      '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
      "None",
    ],
  ],
} as const;
