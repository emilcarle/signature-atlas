import type { Layer } from "@deck.gl/core";
import { LayerExtension } from "@deck.gl/core";
import type { Device, Texture } from "@luma.gl/core";
import type { ShaderModule } from "@luma.gl/shadertools";
import type { ReleaseMetadata } from "./release";
import {
  ASSOCIATION_RAMP,
  BACKGROUND_COLOR,
  CLASS_COLORS,
  CLASS_OPACITY,
  CODE_TEXTURE_WIDTH,
  EDGE_MIN_SOFTNESS,
  EDGE_SOFTNESS_PX,
  HEATMAP_OPACITY,
  HEATMAP_RAMP,
  HIGHLIGHT_OPACITY,
  MAX_TILE_PIXELS_PER_AXIS,
  NO_CLASS,
  NO_CODE_ID,
  OVERLAYS,
  type Overlay,
  type Rgb,
  SCORE_LEVEL_MAX,
} from "./settings";

export type SearchProps = {
  release: ReleaseMetadata | null;
  stage1ScoreTexture: Texture | null;
  stage2ScoreTexture: Texture | null;
  previousStage1ScoreTexture: Texture | null;
  previousStage2ScoreTexture: Texture | null;
  threshold: number;
  previousThreshold: number;
  ramp: [number, number];
  previousRamp: [number, number];
  searched: boolean;
  previousSearched: boolean;
  fade: number;
  accentColor: Rgb;
  overlay: Overlay;
};

export type CodeExtensionProps = SearchProps & {
  classTexture: Texture | null;
  contentOpacity: number;
  resolutionShare: number;
  // Fade of the tile drawn over a stand-in tile, 0 when no tile fades in over it
  coverFade?: number;
  insideArea?: boolean;
  textureOffset?: [number, number];
  textureScale?: number;
};

type Vec4 = [number, number, number, number];
type CodeUniforms = {
  backgroundColor: Vec4;
  accentColor: Vec4;
  textureOffset: [number, number];
  textureScale: number;
  threshold: number;
  previousThreshold: number;
  rampBottom: number;
  rampTop: number;
  previousRampBottom: number;
  previousRampTop: number;
  fade: number;
  stage1ScoreBound: number;
  stage2ScoreBound: number;
  inverseLengthMin: number;
  inverseLengthMax: number;
  stage2Bits: number;
  searched: number;
  previousSearched: number;
  overlay: number;
  contentOpacity: number;
  resolutionShare: number;
  coverFade: number;
  insideArea: number;
};
type CodeBindings = {
  codes_tileTexture: Texture;
  codes_classTexture: Texture;
  codes_stage1Scores: Texture;
  codes_stage2Scores: Texture;
  codes_previousStage1Scores: Texture;
  codes_previousStage2Scores: Texture;
};

/** Write a number as a GLSL float. */
export function toGlslFloat(value: number): string {
  return value.toFixed(4);
}

export function toGlslColor(rgb: Rgb): string {
  return `vec3(${rgb.map((channel) => (channel / 255).toFixed(4)).join(", ")})`;
}

/** Write a GLSL function that reads a colour ramp at a share between 0 and 1. */
function rampFunctionGlsl(name: string, stops: Rgb[]): string {
  return `\
vec3 ${name}(float t) {
  const vec3 stops[${stops.length}] = vec3[${stops.length}](${stops.map(toGlslColor).join(", ")});
  float scaled = clamp(t, 0.0, 1.0) * float(${stops.length - 1});
  int below = min(int(floor(scaled)), ${stops.length - 2});
  return mix(stops[below], stops[below + 1], scaled - float(below));
}
`;
}

/** Write a GLSL constant for each overlay's number, as the shaders receive it. */
function overlayConstantsGlsl(): string {
  return OVERLAYS.map(
    (overlay, i) =>
      `const int OVERLAY_${overlay.replace(/[A-Z]/g, (letter) => `_${letter}`).toUpperCase()} = ${i};`,
  ).join("\n");
}

export const sharedGlsl = `\
${overlayConstantsGlsl()}
const int NO_CLASS = ${NO_CLASS};
const vec3 CLASS_COLORS[${CLASS_COLORS.length}] = vec3[${CLASS_COLORS.length}](${CLASS_COLORS.map(toGlslColor).join(", ")});

${rampFunctionGlsl("heatmapRamp", HEATMAP_RAMP)}
${rampFunctionGlsl("associationRamp", ASSOCIATION_RAMP)}

float scoreAt(highp usampler2D scores, int code, float bound) {
  uint level = texelFetch(scores, ivec2(code % ${CODE_TEXTURE_WIDTH}, code / ${CODE_TEXTURE_WIDTH}), 0).r;
  return float(level) / ${SCORE_LEVEL_MAX}.0 * 2.0 * bound - bound;
}

// Add the scores of a pixel's two codes and scale the sum by the pixel's inverse length
float similarityAt(
  highp usampler2D stage1Scores, highp usampler2D stage2Scores,
  int stage1Code, int stage2Code, float inverseLength, float stage1Bound, float stage2Bound
) {
  return (scoreAt(stage1Scores, stage1Code, stage1Bound) + scoreAt(stage2Scores, stage2Code, stage2Bound))
    * inverseLength;
}
`;

const fs = `\
layout(std140) uniform codesUniforms {
  vec4 backgroundColor;
  vec4 accentColor;
  vec2 textureOffset;
  float textureScale;
  float threshold;
  float previousThreshold;
  float rampBottom;
  float rampTop;
  float previousRampBottom;
  float previousRampTop;
  float fade;
  float stage1ScoreBound;
  float stage2ScoreBound;
  float inverseLengthMin;
  float inverseLengthMax;
  int stage2Bits;
  int searched;
  int previousSearched;
  int overlay;
  float contentOpacity;
  float resolutionShare;
  float coverFade;
  int insideArea;
} codes;

uniform sampler2D codes_tileTexture;
uniform highp usampler2D codes_classTexture;
uniform highp usampler2D codes_stage1Scores;
uniform highp usampler2D codes_stage2Scores;
uniform highp usampler2D codes_previousStage1Scores;
uniform highp usampler2D codes_previousStage2Scores;

${sharedGlsl}

const int codes_OUTSIDE = 0;
const int codes_AREA = 1;
const int codes_HIGHLIGHTED = 2;

// Read a tile pixel's packed ID from its colour
int codes_id(vec4 texel) {
  ivec3 rgb = ivec3(round(texel.rgb * 255.0));
  return (rgb.r << 16) | (rgb.g << 8) | rgb.b;
}

float codes_similarity(int id, float inverseLength, highp usampler2D stage1Scores, highp usampler2D stage2Scores) {
  return similarityAt(
    stage1Scores, stage2Scores, id >> codes.stage2Bits, id & ((1 << codes.stage2Bits) - 1),
    inverseLength, codes.stage1ScoreBound, codes.stage2ScoreBound
  );
}

// Tell whether a tile pixel belongs to the area, reading the nearest pixel at the edge
float codes_inArea(ivec2 pixel, ivec2 size) {
  return codes_id(texelFetch(codes_tileTexture, clamp(pixel, ivec2(0), size - 1), 0)) == ${NO_CODE_ID} ? 0.0 : 1.0;
}

// Read the area's share at a tile position, blended between the four nearest pixel centres
float codes_areaShare(vec2 position, ivec2 size) {
  vec2 corner = position - 0.5;
  ivec2 base = ivec2(floor(corner));
  vec2 t = corner - vec2(base);
  return mix(
    mix(codes_inArea(base, size), codes_inArea(base + ivec2(1, 0), size), t.x),
    mix(codes_inArea(base + ivec2(0, 1), size), codes_inArea(base + ivec2(1, 1), size), t.x),
    t.y
  );
}

// Read the most probable shown class and its probability byte at a tile position
uvec2 codes_classAt(vec2 position) {
  ivec2 size = textureSize(codes_classTexture, 0);
  return texelFetch(codes_classTexture, clamp(ivec2(floor(position)), ivec2(0), size - 1), 0).rg;
}

vec4 codes_color(int shown, bool scored, float similarity, float bottom, float top, uvec2 pixelClass) {
  if (shown == codes_OUTSIDE) {
    return codes.backgroundColor;
  }
  // Imagery overlays tint the highlight, the others fill it with the accent
  if (shown == codes_HIGHLIGHTED) {
    bool imagery = codes.overlay == OVERLAY_TRUE_COLOUR || codes.overlay == OVERLAY_DESATURATED;
    return vec4(codes.accentColor.rgb, imagery ? ${HIGHLIGHT_OPACITY.toFixed(3)} : ${HEATMAP_OPACITY.toFixed(3)});
  }
  if (codes.overlay == OVERLAY_SIMILARITY && scored) {
    return vec4(heatmapRamp((similarity - bottom) / (top - bottom)), ${HEATMAP_OPACITY.toFixed(3)});
  }
  if (pixelClass.r != uint(NO_CLASS) && codes.overlay == OVERLAY_CLASSES) {
    return vec4(CLASS_COLORS[pixelClass.r], ${CLASS_OPACITY.toFixed(3)});
  }
  if (pixelClass.r != uint(NO_CLASS) && codes.overlay == OVERLAY_ASSOCIATION) {
    return vec4(associationRamp(float(pixelClass.g) / 255.0), ${HEATMAP_OPACITY.toFixed(3)});
  }
  return vec4(0.0);
}

vec4 codes_mix(vec4 a, vec4 b, float t) {
  vec4 mixed = mix(vec4(a.rgb * a.a, a.a), vec4(b.rgb * b.a, b.a), t);
  return mixed.a > 0.0 ? vec4(mixed.rgb / mixed.a, mixed.a) : vec4(0.0);
}

vec4 codes_over(vec4 top, vec4 bottom) {
  float alpha = top.a + bottom.a * (1.0 - top.a);
  vec3 rgb = top.rgb * top.a + bottom.rgb * bottom.a * (1.0 - top.a);
  return alpha > 0.0 ? vec4(rgb / alpha, alpha) : vec4(0.0);
}
`;

const codesModule = {
  name: "codes",
  fs,
  inject: {
    "fs:DECKGL_FILTER_COLOR": `
      ivec2 size = textureSize(codes_tileTexture, 0);
      vec2 position = (codes.textureOffset + geometry.uv * codes.textureScale) * vec2(size);
      // Measure the screen pixel's footprint at full resolution, so that the scene drawn
      // at a lower resolution lights as many pixels as at full resolution
      vec2 footprint = fwidth(position) * codes.resolutionShare;
      ivec2 first = ivec2(ceil(position - 0.5 * footprint - 0.5));
      ivec2 last = ivec2(floor(position + 0.5 * footprint - 0.5));
      ivec2 under = ivec2(floor(position));
      if (last.x < first.x) {
        first.x = under.x;
        last.x = under.x;
      }
      if (last.y < first.y) {
        first.y = under.y;
        last.y = under.y;
      }
      first = clamp(first, ivec2(0), size - 1);
      // Read at most MAX_TILE_PIXELS_PER_AXIS tile pixels along each axis
      last = clamp(last, first, min(first + ${MAX_TILE_PIXELS_PER_AXIS - 1}, size - 1));
      int shown = codes_OUTSIDE;
      int previousShown = codes_OUTSIDE;
      float similarity = -1e9;
      float previousSimilarity = -1e9;
      // Loop over only the tile pixels under the screen pixel, since a loop of fixed
      // length costs its full length on many GPUs
      for (int y = first.y; y <= last.y; y++) {
        for (int x = first.x; x <= last.x; x++) {
          vec4 texel = texelFetch(codes_tileTexture, ivec2(x, y), 0);
          int id = codes_id(texel);
          if (id == ${NO_CODE_ID}) {
            continue;
          }
          float inverseLength = mix(codes.inverseLengthMin, codes.inverseLengthMax, texel.a);
          shown = max(shown, codes_AREA);
          previousShown = max(previousShown, codes_AREA);
          if (codes.searched == 1) {
            float pixelSimilarity = codes_similarity(id, inverseLength, codes_stage1Scores, codes_stage2Scores);
            similarity = max(similarity, pixelSimilarity);
            if (pixelSimilarity >= codes.threshold) {
              shown = codes_HIGHLIGHTED;
            }
          }
          if (codes.previousSearched == 1 && codes.fade < 1.0) {
            float pixelSimilarity = codes_similarity(id, inverseLength, codes_previousStage1Scores, codes_previousStage2Scores);
            previousSimilarity = max(previousSimilarity, pixelSimilarity);
            if (pixelSimilarity >= codes.previousThreshold) {
              previousShown = codes_HIGHLIGHTED;
            }
          }
        }
      }
      uvec2 pixelClass = codes_classAt(position);
      vec4 shownColor = codes_mix(
        codes_color(previousShown, codes.previousSearched == 1, previousSimilarity, codes.previousRampBottom, codes.previousRampTop, pixelClass),
        codes_color(shown, codes.searched == 1, similarity, codes.rampBottom, codes.rampTop, pixelClass),
        codes.fade
      );
      // Pixels outside the area add no colour of their own
      vec4 content = shown == codes_OUTSIDE ? vec4(0.0) : shownColor;
      content.a *= codes.contentOpacity;
      // Soften the area's edge where a tile pixel covers several screen pixels. The
      // area's share is averaged at four points half a pixel around the position, which
      // rounds the steps of the pixel grid. A tile that lies entirely inside the area
      // has no edge to soften.
      float inside = shown == codes_OUTSIDE ? 0.0 : 1.0;
      if (codes.insideArea == 0 && max(footprint.x, footprint.y) < 1.0) {
        float areaShare = 0.25 * (
          codes_areaShare(position + vec2(-0.5, -0.5), size)
          + codes_areaShare(position + vec2(0.5, -0.5), size)
          + codes_areaShare(position + vec2(-0.5, 0.5), size)
          + codes_areaShare(position + vec2(0.5, 0.5), size)
        );
        // The edge is EDGE_SOFTNESS_PX screen pixels wide, at least EDGE_MIN_SOFTNESS tile
        // pixels and at most half a tile pixel, so pixels beyond the edge stay covered
        float softness = clamp(max(footprint.x, footprint.y) * ${EDGE_SOFTNESS_PX.toFixed(2)}, ${EDGE_MIN_SOFTNESS.toFixed(2)}, 0.5);
        inside = smoothstep(0.5 - softness, 0.5 + softness, areaShare);
      }
      color = codes_over(vec4(codes.backgroundColor.rgb, 1.0 - inside), content);
      // A stand-in fades out while a tile fades in over it with the same alpha. Together
      // the two keep that alpha, where two translucent layers would add up to more.
      if (codes.coverFade > 0.0 && color.a < 1.0) {
        color.a *= (1.0 - codes.coverFade) / (1.0 - color.a * codes.coverFade);
      }
    `,
  },
  uniformTypes: {
    backgroundColor: "vec4<f32>",
    accentColor: "vec4<f32>",
    textureOffset: "vec2<f32>",
    textureScale: "f32",
    threshold: "f32",
    previousThreshold: "f32",
    rampBottom: "f32",
    rampTop: "f32",
    previousRampBottom: "f32",
    previousRampTop: "f32",
    fade: "f32",
    stage1ScoreBound: "f32",
    stage2ScoreBound: "f32",
    inverseLengthMin: "f32",
    inverseLengthMax: "f32",
    stage2Bits: "i32",
    searched: "i32",
    previousSearched: "i32",
    overlay: "i32",
    contentOpacity: "f32",
    resolutionShare: "f32",
    coverFade: "f32",
    insideArea: "i32",
  },
  getUniforms: (props?: Partial<CodeUniforms & CodeBindings>) => props ?? {},
} as const satisfies ShaderModule<
  CodeUniforms & CodeBindings,
  CodeUniforms,
  CodeBindings
>;

export function toVec4([red, green, blue]: Rgb): Vec4 {
  return [red / 255, green / 255, blue / 255, 1];
}

/**
 * Default values of the search's props, for the extensions of the map and the cloud.
 *
 * Arrays count as changed only when their values change. A layer whose props are all
 * unchanged skips its update, although its arrays are new in every frame.
 */
export const searchDefaultProps = {
  release: null,
  stage1ScoreTexture: null,
  stage2ScoreTexture: null,
  previousStage1ScoreTexture: null,
  previousStage2ScoreTexture: null,
  threshold: Number.POSITIVE_INFINITY,
  previousThreshold: Number.POSITIVE_INFINITY,
  ramp: { type: "array", value: [0, 1], compare: true },
  previousRamp: { type: "array", value: [0, 1], compare: true },
  searched: false,
  previousSearched: false,
  fade: 1,
  accentColor: { type: "array", value: [255, 255, 255], compare: true },
  overlay: "trueColour",
} as const;

export class CodeExtension extends LayerExtension {
  static extensionName = "CodeExtension";
  static defaultProps = {
    ...searchDefaultProps,
    classTexture: null,
    contentOpacity: 1,
    resolutionShare: 1,
    coverFade: 0,
    insideArea: false,
    textureOffset: { type: "array", value: [0, 0], compare: true },
    textureScale: 1,
  };

  getShaders() {
    return { modules: [codesModule] };
  }

  draw(this: Layer<CodeExtensionProps & { image: Texture }>) {
    const props = this.props;
    const { release, stage1ScoreTexture, stage2ScoreTexture, classTexture } =
      props;
    if (
      !release ||
      !stage1ScoreTexture ||
      !stage2ScoreTexture ||
      !classTexture
    ) {
      return;
    }
    this.setShaderModuleProps({
      codes: {
        codes_tileTexture: props.image,
        codes_classTexture: classTexture,
        codes_stage1Scores: stage1ScoreTexture,
        codes_stage2Scores: stage2ScoreTexture,
        codes_previousStage1Scores:
          props.previousStage1ScoreTexture ?? stage1ScoreTexture,
        codes_previousStage2Scores:
          props.previousStage2ScoreTexture ?? stage2ScoreTexture,
        threshold: props.threshold,
        previousThreshold: props.previousThreshold,
        rampBottom: props.ramp[0],
        rampTop: props.ramp[1],
        previousRampBottom: props.previousRamp[0],
        previousRampTop: props.previousRamp[1],
        fade: props.fade,
        stage1ScoreBound: release.stage1_score_bound,
        stage2ScoreBound: release.stage2_score_bound,
        inverseLengthMin: release.inverse_length_min,
        inverseLengthMax: release.inverse_length_max,
        stage2Bits: release.stage2_bits,
        searched: props.searched ? 1 : 0,
        previousSearched: props.previousSearched ? 1 : 0,
        overlay: OVERLAYS.indexOf(props.overlay),
        contentOpacity: props.contentOpacity,
        resolutionShare: props.resolutionShare,
        coverFade: props.coverFade ?? 0,
        insideArea: props.insideArea ? 1 : 0,
        backgroundColor: toVec4(BACKGROUND_COLOR),
        accentColor: toVec4(props.accentColor),
        textureOffset: props.textureOffset ?? [0, 0],
        textureScale: props.textureScale ?? 1,
      },
    });
  }
}

export function createScoreTexture(
  device: Device,
  levels: Uint16Array,
): Texture {
  const height = Math.ceil(levels.length / CODE_TEXTURE_WIDTH);
  const data = new Uint16Array(CODE_TEXTURE_WIDTH * height);
  data.set(levels);
  const texture = device.createTexture({
    format: "r16uint",
    width: CODE_TEXTURE_WIDTH,
    height,
    mipLevels: 1,
    sampler: { minFilter: "nearest", magFilter: "nearest" },
  });
  texture.writeData(data);
  return texture;
}

/** Upload a tile's most probable shown classes, two bytes per pixel. */
export function createClassTexture(
  device: Device,
  pixelClasses: Uint8Array,
  width: number,
  height: number,
): Texture {
  const texture = device.createTexture({
    format: "rg8uint",
    width,
    height,
    mipLevels: 1,
    sampler: { minFilter: "nearest", magFilter: "nearest" },
  });
  texture.writeData(pixelClasses);
  return texture;
}
