import sharedSettings from "../../src/earth_similarity_explorer/shared_settings.json";

export type Rgb = [number, number, number];

export const API_URL = import.meta.env.VITE_API_URL ?? "/api";
export const RELEASE_URL =
  import.meta.env.VITE_RELEASE_URL ?? "/release/{area}";
export const AREA_ID = "upper-bavaria";
export const DEFAULT_LABEL_SET = "lbm-de-2024-land-cover";

export const NO_CODE_ID = 2 ** sharedSettings.CODE_ID_BITS - 1;
export const SCORE_LEVEL_MAX = sharedSettings.SCORE_LEVEL_MAX;
export const SELECTION_MAX_POLYGONS = sharedSettings.SELECTION_MAX_POLYGONS;
export const SELECTION_MAX_VERTICES = sharedSettings.SELECTION_MAX_VERTICES;
export const SELECTION_MAX_CLASSES = sharedSettings.SELECTION_MAX_CLASSES;
export const SELECTION_MAX_CELLS = sharedSettings.SELECTION_MAX_CELLS;
export const SLIDER_STEPS = sharedSettings.SLIDER_STEPS;
export const SELECTION_LEVEL_HEADER = sharedSettings.SELECTION_LEVEL_HEADER;
export const SELECTION_PARTS_HEADER = sharedSettings.SELECTION_PARTS_HEADER;
export const SLIDER_MARKS_HEADER = sharedSettings.SLIDER_MARKS_HEADER;
export const QUERY_HEADER = sharedSettings.QUERY_HEADER;
export const CLASS_SCALE_HEADER = sharedSettings.CLASS_SCALE_HEADER;
export const CLASS_SIGNATURE_HEADER = sharedSettings.CLASS_SIGNATURE_HEADER;
export const CLOUD_EXPLAINED_VARIANCE_HEADER =
  sharedSettings.CLOUD_EXPLAINED_VARIANCE_HEADER;
export const CLOUD_CENTRE_HEADER = sharedSettings.CLOUD_CENTRE_HEADER;
export const CLOUD_SIMILARITY_UNIT_HEADER =
  sharedSettings.CLOUD_SIMILARITY_UNIT_HEADER;
export const BODY_HASH_HEADER = sharedSettings.BODY_HASH_HEADER;
export const PINNED_RELEASES: Record<string, string> =
  sharedSettings.PINNED_RELEASES;

export const MAX_TILE_PIXEL_WIDTH_PX = 0.5;
export const MAX_TILE_PIXELS_PER_AXIS = 4;
export const MAX_CACHED_TILES = 48;
export const TILE_LOAD_DELAY_MS = 300;
export const TILE_REVEAL_WAIT_MS = 1000;
export const TILE_FADE_S = 0.4;
// While the view moves the scene is drawn at this share of the screen's resolution, and
// at full resolution once the view has rested for MOVING_REST_MS
export const MOVING_RESOLUTION_SHARE = 0.5;
export const MOVING_REST_MS = 200;
// Tiles this many levels coarser are loaded for the view and a margin around it (a share
// of the view's size on each side), to stand in for tiles that a pan brings into view
export const STAND_IN_LEVEL_STEP = 2;
export const STAND_IN_MARGIN_SHARE = 0.5;
export const CODE_TEXTURE_WIDTH = 4096;
// Layers that lie flat in the scene are drawn in their order, whatever their depth
export const DRAWN_ON_TOP = { depthCompare: "always" } as const;

export const EOX_TILE_URL =
  "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2024_3857/default/GoogleMapsCompatible/{z}/{y}/{x}.jpg";
export const EOX_TILE_SIZE_PX = 256;
export const EOX_MAX_ZOOM = 14;
export const MERCATOR_WORLD_WIDTH_M = 2 * Math.PI * 6378137;
export const EOX_MAX_PARALLEL_REQUESTS = 12;
export const EOX_RETRIES = 3;
export const EOX_FIRST_RETRY_DELAY_MS = 300;
export const MAX_CACHED_IMAGERY_TILES = 96;
export const MAX_BACKDROP_TILES = 32;

export const SLIDER_POSITIONS = SLIDER_STEPS + 1;
export const DEFAULT_SLIDER_POSITION = 0.8 * SLIDER_STEPS;
export const SLIDER_GLIDE_MS = 300;
export const BREAK_FLASH_STAGGER_MS = 90;
export const SLIDER_MARK_MERGE_POSITIONS = 10;
export const SLIDER_TICK_PERCENTS = [100, 80, 60, 40, 20, 0];
export const SLIDER_COARSE_STEP = 10;

export const CLICK_MAX_MOVE_PX = 5;
export const POLYGON_CLOSE_PX = 12;
export const MAP_LABEL_MAX = 12;
export const MAP_LABEL_WIDTH_PX = 200;
export const MAP_LABEL_HEIGHT_PX = 28;
export const TOOLTIP_CLASS_COUNT = 5;
export const TOOLTIP_GROW_MS = 280;

export const HIGHLIGHT_FADE_S = 0.45;
// While the cloud loads, the points lift off the map toward the viewer in a wave and
// breathe, for at least TRANSITION_MIN_FLOAT_S
export const TRANSITION_LIFT_PX = 24;
export const TRANSITION_LIFT_S = 0.5;
export const TRANSITION_LIFT_SPREAD_S = 0.3;
export const TRANSITION_BREATHING_PX = 3;
export const TRANSITION_MIN_FLOAT_S = 0.35;
// Each point flies after a delay of up to the first value (highlighted points) or the
// second (the rest), for between the two durations, on an arc that bulges outward from the
// scene's centre by between the two distances
export const TRANSITION_DELAYS_S: [number, number] = [0.2, 0.5];
export const TRANSITION_DURATIONS_S: [number, number] = [0.9, 1.2];
export const TRANSITION_ARC_PX: [number, number] = [30, 90];
// The last point lands after the longest delay and the longest flight
export const TRANSITION_FLIGHT_S =
  Math.max(...TRANSITION_DELAYS_S) + TRANSITION_DURATIONS_S[1];
export const MAP_FADE_S = 0.45;
// Share of the way back to the map after which the map beyond the cloud's view fades in
export const TRANSITION_REVEAL_FROM = 0.82;
export const FLIGHT_S = 0.9;
export const FLIGHT_FILL_SHARE = 0.6;

export const CLOUD_ROTATION_X = 30;
export const CLOUD_HALF_WIDTH_SHARE = 0.8;
export const CLOUD_MIN_POINT_PX = 2;
// The cloud's points are looked up on the screen in square cells of this many pixels
export const SCREEN_GRID_CELL_PX = 8;
export const CLOUD_HALO_PX = 7;
export const CLOUD_HALO_OPACITY = 0.2;
export const CLOUD_STACK_SPREAD = 0.002;
export const CLOUD_STACK_SPREAD_MAX = 0.05;
export const CLOUD_STACK_SEED = 0;
export const CLOUD_MIN_BRIGHTNESS = 0.15;
export const CLOUD_SATURATION = 1.2;
export const CLOUD_MAX_POINTS = 500_000;
export const CLOUD_MAX_TILES = 24;
export const MAX_WORKERS = 4;
export const CLOUD_AXIS_COLOR: Rgb = [196, 204, 212];
export const CLOUD_AXIS_WIDTH_PX = 2;
export const CLOUD_AXIS_LABEL_COLOR: Rgb = [236, 240, 244];
export const CLOUD_AXIS_LABEL_SIZE_PX = 13;
export const CLOUD_TICK_LABEL_SIZE_PX = 11;
export const CLOUD_TICK_PERCENT_STEP = 10;
export const CLOUD_TICK_LENGTH_SHARE = 0.025;
export const CLOUD_HAZE_MAX_POINTS = 4000;
export const CLOUD_HAZE_INLIER_SHARE = 0.85;
export const CLOUD_HAZE_RADIUS_SHARE = 0.06;
export const CLOUD_HAZE_ALPHA = 22;
export const CLOUD_CLASS_MIN_EXTENT_SHARE = 0.1;
export const CLOUD_LABEL_MIN_SIZE_PX = 10;
export const CLOUD_LABEL_MAX_SIZE_PX = 18;
export const CLOUD_AXIS_FONT = '"JetBrains Mono", monospace';
export const CLOUD_PLANE_FILL_ALPHA = 40;
export const CLOUD_PLANE_LINE_ALPHA = 170;

export type Overlay =
  | "trueColour"
  | "desaturated"
  | "similarity"
  | "classes"
  | "association";
export const OVERLAYS: Overlay[] = [
  "trueColour",
  "desaturated",
  "similarity",
  "classes",
  "association",
];
export const CLASS_OVERLAYS: Overlay[] = ["classes", "association"];
export const OVERLAY_ACCENTS: Record<Overlay, Rgb> = {
  trueColour: [255, 95, 162],
  desaturated: [255, 194, 74],
  similarity: [70, 217, 255],
  classes: [96, 226, 128],
  association: [255, 112, 84],
};
// Made with the glasbey package, kept apart from the background, white, a dark grey
// and the Classes accent. A colour slot takes the first free colour.
export const CLASS_COLORS: Rgb[] = [
  [255, 73, 0],
  [202, 40, 255],
  [12, 138, 255],
  [158, 134, 0],
  [255, 166, 182],
  [255, 215, 0],
  [0, 243, 255],
  [49, 154, 134],
  [194, 174, 255],
  [239, 0, 130],
  [0, 162, 0],
  [150, 105, 255],
  [255, 154, 97],
  [186, 109, 101],
  [174, 125, 182],
  [154, 194, 0],
  [150, 255, 0],
  [247, 130, 255],
  [0, 178, 215],
  [121, 170, 105],
  [210, 231, 150],
  [198, 105, 0],
  [162, 243, 210],
  [255, 101, 117],
  [0, 206, 174],
  [162, 210, 255],
  [134, 146, 198],
  [255, 194, 255],
  [251, 16, 219],
  [198, 174, 97],
];
export const MAX_SHOWN_CLASSES = CLASS_COLORS.length;
export const NO_CLASS = 255;
export const CLASS_CURVE_STEPS = 256;
export const CLASS_LOADS_AT_ONCE = 3;
export const CLASS_OPACITY = 0.75;
export const HIGHLIGHT_OPACITY = 0.5;
export const SELECTION_COLOR: Rgb = [255, 255, 255];
export const SELECTED_FILL_OPACITY = 0.32;
export const SELECTED_LINE_PX = 1.5;
// Widths and opacities of the soft glow around selected polygons and pixels
export const SELECTED_GLOW: [number, number][] = [
  [12, 0.08],
  [6, 0.16],
];
// Bit of a cloud point that marks the clicked pixels, after one bit per polygon
export const CELLS_BIT = SELECTION_MAX_POLYGONS;
// Width of the soft area edge in screen pixels, and its least width in tile pixels
export const EDGE_SOFTNESS_PX = 1.5;
export const EDGE_MIN_SOFTNESS = 0.3;
export const CLOUD_SELECTED_MIX = 0.5;
export const CLOUD_HIGHLIGHT_MIX = 0.7;
export const HEATMAP_RAMP: Rgb[] = [
  [59, 15, 112],
  [140, 41, 129],
  [222, 73, 104],
  [254, 159, 109],
  [252, 253, 191],
];
export const HEATMAP_OPACITY = 0.95;
export const ASSOCIATION_RAMP: Rgb[] = [
  [0, 34, 78],
  [59, 73, 108],
  [125, 124, 120],
  [188, 175, 111],
  [254, 232, 56],
];
export const DESATURATED_BRIGHTNESS = 0.55;
export const SELECTOR_COLOR: Rgb = [255, 255, 255];
export const SELECTOR_WIDTH_PX = 1.5;
export const HOVER_OPACITY = 0.22;
export const HOVER_RING_PX = 7;
export const NO_IMAGERY_COLOR: Rgb = [62, 68, 74];
export const BACKGROUND_COLOR: Rgb = [5, 7, 10];

const toCursor = (svg: string, fallback: string) =>
  `url("data:image/svg+xml,${encodeURIComponent(svg)}") 12 12, ${fallback}`;
export const INSPECT_CURSOR = toCursor(
  '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24"><circle cx="12" cy="12" r="7" fill="none" stroke="#000" stroke-opacity=".5" stroke-width="3"/><circle cx="12" cy="12" r="7" fill="#fff" fill-opacity=".12" stroke="#fff" stroke-width="1.5"/><circle cx="12" cy="12" r="1.4" fill="#fff"/></svg>',
  "crosshair",
);
export const PIXEL_CURSOR = toCursor(
  '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24"><rect x="7" y="7" width="10" height="10" fill="none" stroke="#000" stroke-opacity=".5" stroke-width="3"/><rect x="7" y="7" width="10" height="10" fill="#fff" fill-opacity=".18" stroke="#fff" stroke-width="1.5"/><circle cx="12" cy="12" r="1.3" fill="#fff"/></svg>',
  "crosshair",
);
export const POLYGON_CURSOR = toCursor(
  '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24"><path d="M12 2v7M12 15v7M2 12h7M15 12h7" stroke="#000" stroke-opacity=".5" stroke-width="3"/><path d="M12 2v7M12 15v7M2 12h7M15 12h7" stroke="#fff" stroke-width="1.5"/><rect x="10.5" y="10.5" width="3" height="3" fill="#fff"/></svg>',
  "crosshair",
);

// The interface is laid out for a window of this size and scaled to fit any other
export const UI_REFERENCE_WIDTH_PX = 1630;
export const UI_REFERENCE_HEIGHT_PX = 940;
// Below this scale the interface stops shrinking, so text stays readable on small screens
export const UI_MIN_SCALE = 0.85;
export const SMALL_SCREEN_WIDTH_PX = 900;
export const TOAST_DURATION_MS = 5000;
export const MARQUEE_SPEED_PX_S = 40;
export const MARQUEE_PAUSE_S = 1.2;

// The intro cycles through large signatures with short names, each lighting at least 1 %
// of the pixels, so every one draws a full line
export const INTRO_SIGNATURES = [
  "crop-types-2024:1300",
  "lbm-de-2024-land-cover:B110",
  "lbm-de-2024-land-cover:B312",
  "lbm-de-2024-clc:231",
  "crop-types-2024:1101",
  "lbm-de-2024-land-cover:B512",
  "crop-types-2024:1501",
  "lbm-de-2024-clc:313",
  "lbm-de-2024-land-cover:B311",
  "crop-types-2024:1102",
];
export const INTRO_ACCENT: Rgb = OVERLAY_ACCENTS.trueColour;
export const INTRO_CYCLE_S = 3;
export const INTRO_MORPH_S = 1;
// Each pixel eases onto the line or back into the ball at its own rate between these two
export const INTRO_EASE_RATES: [number, number] = [1.4, 4];
export const INTRO_TURNS_PER_S = 0.03;
export const INTRO_TILT = 0.32;
export const INTRO_PERSPECTIVE = 3.2;
export const INTRO_BREATHING = 0.025;
// The ball grows from this share of its size while its pixels fade in
export const INTRO_GROW_FROM = 0.6;
export const INTRO_GROW_S = 2.2;
export const INTRO_FADE_IN_S = 0.8;
export const INTRO_FADE_IN_SPREAD_S = 1.2;
// The ball's centre sits at this share of the window's height. Its radius is the smaller of
// the two shares of the window's width and height.
export const INTRO_BALL_HEIGHT_SHARE = 0.4;
export const INTRO_BALL_RADIUS_SHARES: [number, number] = [0.22, 0.3];
// Pixels at the front of the ball are larger and brighter than those at the back. Their
// sizes are for a ball of INTRO_REFERENCE_RADIUS_PX and grow with its radius.
export const INTRO_REFERENCE_RADIUS_PX = 250;
export const INTRO_BACK_SIZE_PX = 1.2;
export const INTRO_FRONT_SIZE_PX = 2.6;
export const INTRO_BACK_ALPHA = 0.32;
export const INTRO_FRONT_ALPHA = 0.92;
// EOX colours are lifted for the black page by a power and a gain
export const INTRO_LIFT_POWER = 0.62;
export const INTRO_LIFT_GAIN = 1.25;
// The line's width and amplitude are shares of the ball's radius
export const INTRO_LINE_WIDTH_SHARE = 2.5;
export const INTRO_LINE_AMPLITUDE_SHARE = 0.42;
export const INTRO_LINE_DELAY_S = 0.6;
export const INTRO_LINE_FADE_IN_S = 1;
export const INTRO_LINE_POINT_PX = 3.6;
export const INTRO_LINE_GAIN = 1.25;
export const INTRO_LINE_SPREAD_PX = 9;
export const INTRO_HOVER_TINT = 0.7;
export const INTRO_HOVER_EASE_RATE = 8;
export const INTRO_HIT_MARGIN_PX = 18;
export const INTRO_LABEL_GAP_PX = 36;
export const INTRO_LABEL_RISE_PX = 52;
export const INTRO_LABEL_MARGIN_PX = 24;
export const INTRO_NAME_SIZES_PX: [number, number] = [28, 44];
export const INTRO_TITLE_GAP_SHARE = 0.05;
// Seconds after the click at which each part of the entry starts, and how long it takes
export const INTRO_SPIN_STOP_S = 1.5;
export const INTRO_TITLE_START_S = 0.25;
export const INTRO_TITLE_S = 1.7;
export const INTRO_TITLE_FADE_S = 0.25;
export const INTRO_LINE_FADE_OUT_S = 0.4;
export const INTRO_PANELS_START_S = 1.1;
export const INTRO_LINE_DOCK_START_S = 1.9;
export const INTRO_LINE_DOCK_S = 0.5;
export const INTRO_MAP_START_S = 2.2;
export const INTRO_UNLIT_FADE_START_S = 2.6;
export const INTRO_UNLIT_FADE_S = 0.7;
// The intro leaves once the app's own highlight has had time to fade in
export const INTRO_LEAVE_START_S = 3.4;
export const INTRO_LEAVE_S = 0.6;
// Each pixel leaves for the map after a delay of up to the first value (pixels on the line)
// or the second (pixels in the ball), and flies for between the two durations
export const INTRO_FLIGHT_START_S = 0.2;
export const INTRO_FLIGHT_DELAYS_S: [number, number] = [0.25, 0.95];
export const INTRO_FLIGHT_DURATIONS_S: [number, number] = [1.3, 1.6];
// The arc bulges outward from the ball's centre by between these two distances
export const INTRO_ARC_PX: [number, number] = [40, 120];
// Pixels land slightly larger than their ground size, so the map shows no gaps between them
export const INTRO_LANDING_GROWTH = 1.08;
// The lit pixels stay on the map as a highlight, stronger than the app's own
export const INTRO_LIT_OPACITY = 0.75;

// The About figures draw only with the overlays' accents and the colours of the land.
// Three accents colour the example signatures, the Association accent its probability.
export const ABOUT_SIGNATURE_COLORS: Rgb[] = [
  OVERLAY_ACCENTS.desaturated,
  OVERLAY_ACCENTS.similarity,
  OVERLAY_ACCENTS.classes,
];
export const ABOUT_ASSOCIATION_COLOR = OVERLAY_ACCENTS.association;
export const ABOUT_BEST_F1_COLOR = OVERLAY_ACCENTS.association;
// Each part of a pixel's codes keeps one accent through the quantization figure, and the
// pixel itself stays grey
export const ABOUT_QUANTIZATION_COLORS: Record<
  "mean" | "offset" | "leftover" | "inverseLength",
  Rgb
> = {
  mean: OVERLAY_ACCENTS.desaturated,
  offset: OVERLAY_ACCENTS.similarity,
  leftover: OVERLAY_ACCENTS.association,
  inverseLength: OVERLAY_ACCENTS.classes,
};
export const ABOUT_CHART_MAX_F1 = 0.6;
export const ABOUT_CHART_TICKS = [0, 0.2, 0.4, 0.6];
