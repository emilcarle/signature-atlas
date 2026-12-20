import type { Layer } from "@deck.gl/core";
import { LayerExtension } from "@deck.gl/core";
import { PointCloudLayer } from "@deck.gl/layers";
import type { Device, Texture } from "@luma.gl/core";
import { Geometry, Model } from "@luma.gl/engine";
import type { ShaderModule } from "@luma.gl/shadertools";
import type { CloudResult } from "./api";
import {
  type SearchProps,
  searchDefaultProps,
  sharedGlsl,
  toGlslColor,
  toGlslFloat,
  toVec4,
} from "./codes";
import type { CloudPoints } from "./points";
import {
  CLOUD_HALO_PX,
  CLOUD_HIGHLIGHT_MIX,
  CLOUD_MIN_BRIGHTNESS,
  CLOUD_MIN_POINT_PX,
  CLOUD_SATURATION,
  CLOUD_SELECTED_MIX,
  CODE_TEXTURE_WIDTH,
  OVERLAYS,
  SELECTION_COLOR,
  TRANSITION_ARC_PX,
  TRANSITION_BREATHING_PX,
  TRANSITION_DELAYS_S,
  TRANSITION_DURATIONS_S,
  TRANSITION_FLIGHT_S,
  TRANSITION_LIFT_PX,
  TRANSITION_LIFT_S,
  TRANSITION_LIFT_SPREAD_S,
} from "./settings";

export type CloudExtensionProps = SearchProps & {
  startPositionTexture: Texture | null;
  endPositionTexture: Texture | null;
  startCentre: [number, number, number];
  endCentre: [number, number, number];
  startCloud: boolean;
  endCloud: boolean;
  // Seconds since the points began to lift off the map, and since they began to fly
  liftTime: number;
  flightTime: number;
  // 1 if the points lift off the map while they wait, and if they fly on arcs
  lift: number;
  arc: number;
  screenPixelLength: number;
  time: number;
  halfWidth: number;
  pixelSize: number;
  halo: boolean;
  // True while the points fly between the map and the cloud, or between two clouds
  flying: boolean;
};

type Vec4 = [number, number, number, number];
type CloudUniforms = {
  accentColor: Vec4;
  startCentre: Vec4;
  endCentre: Vec4;
  threshold: number;
  previousThreshold: number;
  rampBottom: number;
  rampTop: number;
  fade: number;
  liftTime: number;
  flightTime: number;
  lift: number;
  arc: number;
  screenPixelLength: number;
  time: number;
  halfWidth: number;
  pixelSize: number;
  stage1ScoreBound: number;
  stage2ScoreBound: number;
  stage1Count: number;
  searched: number;
  previousSearched: number;
  startCloud: number;
  endCloud: number;
  overlay: number;
  halo: number;
  flying: number;
};
type CloudBindings = {
  cloud_startPositions: Texture;
  cloud_endPositions: Texture;
  cloud_stage1Scores: Texture;
  cloud_stage2Scores: Texture;
  cloud_previousStage1Scores: Texture;
  cloud_previousStage2Scores: Texture;
};

const uniformBlock = `\
layout(std140) uniform cloudUniforms {
  vec4 accentColor;
  vec4 startCentre;
  vec4 endCentre;
  float threshold;
  float previousThreshold;
  float rampBottom;
  float rampTop;
  float fade;
  float liftTime;
  float flightTime;
  float lift;
  float arc;
  float screenPixelLength;
  float time;
  float halfWidth;
  float pixelSize;
  float stage1ScoreBound;
  float stage2ScoreBound;
  int stage1Count;
  int searched;
  int previousSearched;
  int startCloud;
  int endCloud;
  int overlay;
  int halo;
  int flying;
} cloud;
`;

const vs = `\
${uniformBlock}
uniform sampler2D cloud_startPositions;
uniform sampler2D cloud_endPositions;
uniform highp usampler2D cloud_stage1Scores;
uniform highp usampler2D cloud_stage2Scores;
uniform highp usampler2D cloud_previousStage1Scores;
uniform highp usampler2D cloud_previousStage2Scores;

in vec2 instanceCodes;
in float instanceInverseLengths;
in vec3 instanceStackOffsets;
in float instanceSelected;
in vec2 instanceClasses;
in float instancePointIndices;

${sharedGlsl}

ivec2 cloud_texel(int index) {
  return ivec2(index % ${CODE_TEXTURE_WIDTH}, index / ${CODE_TEXTURE_WIDTH});
}

vec3 cloud_place(sampler2D positions, vec3 centre) {
  vec3 codeSum = texelFetch(positions, cloud_texel(int(instanceCodes.x)), 0).xyz
    + texelFetch(positions, cloud_texel(cloud.stage1Count + int(instanceCodes.y)), 0).xyz;
  return (instanceInverseLengths * codeSum - centre + instanceStackOffsets) * cloud.halfWidth;
}

// A point's random numbers follow from its index in the cloud, so its halo flies with it
float cloud_random(uint salt) {
  uint x = uint(instancePointIndices) * 4u + salt;
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return float(x & 0xffffffu) / 16777215.0;
}

float cloud_similarity(highp usampler2D stage1Scores, highp usampler2D stage2Scores) {
  return similarityAt(
    stage1Scores, stage2Scores, int(instanceCodes.x), int(instanceCodes.y),
    instanceInverseLengths, cloud.stage1ScoreBound, cloud.stage2ScoreBound
  );
}

float cloud_easeInOut(float t) {
  return t < 0.5 ? 4.0 * t * t * t : 1.0 - pow(2.0 - 2.0 * t, 3.0) / 2.0;
}

// How far the point has flown from its start to its end, set by the position for the colour
float cloud_flown;

vec3 cloud_fly(vec3 startPlace, vec3 endPlace) {
  vec4 random = vec4(cloud_random(0u), cloud_random(1u), cloud_random(2u), cloud_random(3u));
  // Highlighted points leave first and the rest follow, each on its own schedule
  bool leads = cloud.searched == 1
    && cloud_similarity(cloud_stage1Scores, cloud_stage2Scores) >= cloud.threshold;
  float delay = random.x * (leads ? ${toGlslFloat(TRANSITION_DELAYS_S[0])} : ${toGlslFloat(TRANSITION_DELAYS_S[1])});
  float duration = mix(${toGlslFloat(TRANSITION_DURATIONS_S[0])}, ${toGlslFloat(TRANSITION_DURATIONS_S[1])}, random.y);
  cloud_flown = cloud_easeInOut(clamp((cloud.flightTime - delay) / duration, 0.0, 1.0));
  // Lift off the map in a wave while the cloud loads, breathing gently
  float lifted = 1.0 - pow(1.0 - clamp(
    (cloud.liftTime - random.x * ${toGlslFloat(TRANSITION_LIFT_SPREAD_S)}) / ${toGlslFloat(TRANSITION_LIFT_S)}, 0.0, 1.0
  ), 3.0);
  float rise = cloud.lift * lifted * (
    ${toGlslFloat(TRANSITION_LIFT_PX)} + ${toGlslFloat(TRANSITION_BREATHING_PX)} * sin(cloud.time * 1.3 + random.z * 6.2832)
  );
  vec3 placed = mix(startPlace + vec3(0.0, 0.0, rise * cloud.screenPixelLength), endPlace, cloud_flown);
  // Bulge outward from the scene's centre on the way, each point by its own amount
  vec3 outward = length(placed) > 0.0 ? normalize(placed) : vec3(0.0);
  float arc = cloud.arc * sin(3.1416 * cloud_flown)
    * mix(${toGlslFloat(TRANSITION_ARC_PX[0])}, ${toGlslFloat(TRANSITION_ARC_PX[1])}, random.w);
  return placed + outward * arc * cloud.screenPixelLength;
}
`;

const fs = `\
${uniformBlock}
`;

const cloudModule = {
  name: "cloud",
  vs,
  fs,
  inject: {
    "vs:DECKGL_FILTER_SIZE": `
      size = vec3(0.0);
    `,
    "vs:DECKGL_FILTER_GL_POSITION": `
      vec3 placed;
      // A point flies only during a transition, and otherwise sits at its end place
      if (cloud.flying == 1) {
        vec3 startPlace = cloud.startCloud == 1 ? cloud_place(cloud_startPositions, cloud.startCentre.xyz) : geometry.worldPosition;
        vec3 endPlace = cloud.endCloud == 1 ? cloud_place(cloud_endPositions, cloud.endCentre.xyz) : geometry.worldPosition;
        placed = cloud_fly(startPlace, endPlace);
      } else {
        placed = cloud_place(cloud_endPositions, cloud.endCentre.xyz);
        cloud_flown = 1.0;
      }
      vec4 centre = project_position_to_clipspace(placed, vec3(0.0), vec3(0.0));
      float sidePixels = max(
        project_size_to_pixel(cloud.pixelSize) * project.focalDistance / centre.w,
        ${CLOUD_MIN_POINT_PX.toFixed(1)}
      );
      if (cloud.halo == 1) {
        sidePixels += ${(2 * CLOUD_HALO_PX).toFixed(1)};
      }
      position = centre;
      position.xy += project_pixel_size_to_clipspace(geometry.uv * sidePixels / 2.0)
        * centre.w / project.focalDistance;
    `,
    "vs:#main-end": `
      if (cloud.halo == 0) {
        unitPosition = vec2(0.0);
      }
    `,
    "vs:DECKGL_FILTER_COLOR": `
      float minBrightness = ${CLOUD_MIN_BRIGHTNESS.toFixed(3)};
      float brightness = max(max(color.r, color.g), color.b);
      float liftedBrightness = minBrightness + (1.0 - minBrightness) * brightness;
      vec3 cloudColor = brightness > 0.0
        ? color.rgb * (liftedBrightness / brightness)
        : vec3(minBrightness);
      float luminance = dot(cloudColor, vec3(0.2126, 0.7152, 0.0722));
      cloudColor = clamp(mix(vec3(luminance), cloudColor, ${CLOUD_SATURATION.toFixed(3)}), 0.0, 1.0);
      // Each point takes on the cloud's colours, or the map's, along its own flight
      vec3 base = mix(color.rgb, cloudColor, mix(float(cloud.startCloud), float(cloud.endCloud), cloud_flown));
      vec3 grey = vec3(dot(base, vec3(0.2126, 0.7152, 0.0722)));
      float similarity = cloud.searched == 1 ? cloud_similarity(cloud_stage1Scores, cloud_stage2Scores) : 0.0;
      int pointSlot = int(round(instanceClasses.x * 255.0));
      if (cloud.overlay == OVERLAY_DESATURATED) {
        base = grey;
      } else if (cloud.overlay == OVERLAY_SIMILARITY) {
        base = cloud.searched == 1 ? heatmapRamp((similarity - cloud.rampBottom) / (cloud.rampTop - cloud.rampBottom)) : grey;
      } else if (cloud.overlay == OVERLAY_CLASSES) {
        base = pointSlot != NO_CLASS ? CLASS_COLORS[pointSlot] : grey * 0.6;
      } else if (cloud.overlay == OVERLAY_ASSOCIATION) {
        base = pointSlot != NO_CLASS ? associationRamp(instanceClasses.y) : grey * 0.6;
      }
      // Imagery overlays tint the highlight, the others show it in the accent
      bool imagery = cloud.overlay == OVERLAY_TRUE_COLOUR || cloud.overlay == OVERLAY_DESATURATED;
      vec3 tinted = imagery ? mix(base, cloud.accentColor.rgb, ${CLOUD_HIGHLIGHT_MIX.toFixed(3)}) : cloud.accentColor.rgb;
      bool highlighted = cloud.searched == 1 && similarity >= cloud.threshold;
      bool previousHighlighted = cloud.previousSearched == 1 && cloud.fade < 1.0
        && cloud_similarity(cloud_previousStage1Scores, cloud_previousStage2Scores) >= cloud.previousThreshold;
      color.rgb = mix(
        previousHighlighted ? tinted : base,
        highlighted ? tinted : base,
        cloud.fade
      );
      if (cloud.halo == 1) {
        color.rgb = ${toGlslColor(SELECTION_COLOR)};
      } else if (instanceSelected > 0.5) {
        color.rgb = mix(color.rgb, ${toGlslColor(SELECTION_COLOR)}, ${CLOUD_SELECTED_MIX.toFixed(3)});
      }
    `,
    "fs:DECKGL_FILTER_COLOR": `
      if (cloud.halo == 1) {
        float fall = 1.0 - length(geometry.uv);
        color.a *= fall * fall;
      }
    `,
  },
  uniformTypes: {
    accentColor: "vec4<f32>",
    startCentre: "vec4<f32>",
    endCentre: "vec4<f32>",
    threshold: "f32",
    previousThreshold: "f32",
    rampBottom: "f32",
    rampTop: "f32",
    fade: "f32",
    liftTime: "f32",
    flightTime: "f32",
    lift: "f32",
    arc: "f32",
    screenPixelLength: "f32",
    time: "f32",
    halfWidth: "f32",
    pixelSize: "f32",
    stage1ScoreBound: "f32",
    stage2ScoreBound: "f32",
    stage1Count: "i32",
    searched: "i32",
    previousSearched: "i32",
    startCloud: "i32",
    endCloud: "i32",
    overlay: "i32",
    halo: "i32",
    flying: "i32",
  },
  getUniforms: (props?: Partial<CloudUniforms & CloudBindings>) => props ?? {},
} as const satisfies ShaderModule<
  CloudUniforms & CloudBindings,
  CloudUniforms,
  CloudBindings
>;

export class CloudExtension extends LayerExtension {
  static extensionName = "CloudExtension";
  static defaultProps = {
    ...searchDefaultProps,
    startPositionTexture: null,
    endPositionTexture: null,
    startCentre: { type: "array", value: [0, 0, 0], compare: true },
    endCentre: { type: "array", value: [0, 0, 0], compare: true },
    startCloud: false,
    endCloud: true,
    liftTime: 0,
    flightTime: TRANSITION_FLIGHT_S,
    lift: 0,
    arc: 0,
    screenPixelLength: 1,
    time: 0,
    halfWidth: 1,
    pixelSize: 1,
    halo: false,
    flying: false,
  };

  getShaders() {
    return { modules: [cloudModule] };
  }

  initializeState(this: Layer<CloudExtensionProps>) {
    this.getAttributeManager()?.addInstanced({
      instanceCodes: { size: 2, accessor: "getCodes" },
      instanceInverseLengths: { size: 1, accessor: "getInverseLength" },
      instanceStackOffsets: { size: 3, accessor: "getStackOffset" },
      instanceSelected: { size: 1, accessor: "getSelected" },
      instanceClasses: {
        size: 2,
        type: "unorm8",
        accessor: "getClasses",
      },
      instancePointIndices: { size: 1, accessor: "getPointIndex" },
    });
  }

  draw(this: Layer<CloudExtensionProps>) {
    const props = this.props;
    const { release, stage1ScoreTexture, stage2ScoreTexture } = props;
    const anyPositions = props.startPositionTexture ?? props.endPositionTexture;
    if (
      !release ||
      !anyPositions ||
      !stage1ScoreTexture ||
      !stage2ScoreTexture
    ) {
      return;
    }
    this.setShaderModuleProps({
      gouraudMaterial: { unlit: true },
      cloud: {
        cloud_startPositions: props.startPositionTexture ?? anyPositions,
        cloud_endPositions: props.endPositionTexture ?? anyPositions,
        cloud_stage1Scores: stage1ScoreTexture,
        cloud_stage2Scores: stage2ScoreTexture,
        cloud_previousStage1Scores:
          props.previousStage1ScoreTexture ?? stage1ScoreTexture,
        cloud_previousStage2Scores:
          props.previousStage2ScoreTexture ?? stage2ScoreTexture,
        threshold: props.threshold,
        previousThreshold: props.previousThreshold,
        rampBottom: props.ramp[0],
        rampTop: props.ramp[1],
        fade: props.fade,
        liftTime: props.liftTime,
        flightTime: props.flightTime,
        lift: props.lift,
        arc: props.arc,
        screenPixelLength: props.screenPixelLength,
        time: props.time,
        halfWidth: props.halfWidth,
        pixelSize: props.pixelSize,
        stage1ScoreBound: release.stage1_score_bound,
        stage2ScoreBound: release.stage2_score_bound,
        stage1Count: release.stage1_codes,
        searched: props.searched ? 1 : 0,
        previousSearched: props.previousSearched ? 1 : 0,
        startCloud: props.startCloud ? 1 : 0,
        endCloud: props.endCloud ? 1 : 0,
        overlay: OVERLAYS.indexOf(props.overlay),
        halo: props.halo ? 1 : 0,
        flying: props.flying ? 1 : 0,
        accentColor: toVec4(props.accentColor),
        startCentre: [...props.startCentre, 0],
        endCentre: [...props.endCentre, 0],
      },
    });
  }
}

/**
 * Stretch a cloud's first axis over the slider's range, 100 % at its left end and 0 % at
 * its right end, like the slider.
 *
 * The axis holds each code's similarity in units of similarityUnit. A point's place on
 * it is its inverse length times the sum of its codes' places, minus the centre. The
 * stretch scales the codes' places and moves the centre, so every point and class
 * moves along the axis alike.
 */
export function stretchSimilarityAxis(
  result: CloudResult,
  ramp: [number, number],
): CloudResult {
  const { similarityUnit, centre } = result;
  if (similarityUnit === null) {
    return result;
  }
  const [bottom, top] = ramp;
  // A place x on the axis stands for the similarity (x + centre) · similarityUnit,
  // which the stretch takes to 1 − 2 · (similarity − bottom) / (top − bottom)
  const scale = (-2 * similarityUnit) / (top - bottom);
  const offset =
    1 - (2 * (centre[0] * similarityUnit - bottom)) / (top - bottom);
  const positions = result.positions.slice();
  for (let code = 0; code < positions.length / 3; code++) {
    positions[3 * code] *= scale;
  }
  return {
    ...result,
    positions,
    centre: [scale * centre[0] - offset, centre[1], centre[2]],
    axisRamp: ramp,
    classes: result.classes.map((cloudClass) => ({
      ...cloudClass,
      position: [
        scale * cloudClass.position[0] + offset,
        cloudClass.position[1],
        cloudClass.position[2],
      ],
    })),
  };
}

/** Return a cloud point's place along the x (0), y (1) or z (2) axis of the scene. */
function getPlaceOnAxis(
  positions: Float32Array,
  stage1Count: number,
  points: CloudPoints,
  point: number,
  centre: [number, number, number],
  halfWidth: number,
  axis: number,
): number {
  const stage1Code = points.codes[2 * point];
  const stage2Code = points.codes[2 * point + 1];
  return (
    (points.inverseLengths[point] *
      (positions[3 * stage1Code + axis] +
        positions[3 * (stage1Count + stage2Code) + axis]) -
      centre[axis] +
      points.stackOffsets[3 * point + axis]) *
    halfWidth
  );
}

export function getCloudPlace(
  positions: Float32Array,
  stage1Count: number,
  points: CloudPoints,
  point: number,
  centre: [number, number, number],
  halfWidth: number,
): [number, number, number] {
  return [0, 1, 2].map((axis) =>
    getPlaceOnAxis(
      positions,
      stage1Count,
      points,
      point,
      centre,
      halfWidth,
      axis,
    ),
  ) as [number, number, number];
}

/** Return the places of a cloud's points in the scene (x, y and z per point). */
export function getCloudPlaces(
  positions: Float32Array,
  stage1Count: number,
  points: CloudPoints,
  centre: [number, number, number],
  halfWidth: number,
): Float32Array {
  const places = new Float32Array(3 * points.count);
  for (let point = 0; point < points.count; point++) {
    for (let axis = 0; axis < 3; axis++) {
      places[3 * point + axis] = getPlaceOnAxis(
        positions,
        stage1Count,
        points,
        point,
        centre,
        halfWidth,
        axis,
      );
    }
  }
  return places;
}

export function createPositionTexture(
  device: Device,
  positions: Float32Array,
): Texture {
  const codeCount = positions.length / 3;
  const height = Math.ceil(codeCount / CODE_TEXTURE_WIDTH);
  const data = new Float32Array(CODE_TEXTURE_WIDTH * height * 4);
  for (let code = 0; code < codeCount; code++) {
    data.set(positions.subarray(3 * code, 3 * code + 3), 4 * code);
  }
  const texture = device.createTexture({
    format: "rgba32float",
    width: CODE_TEXTURE_WIDTH,
    height,
    mipLevels: 1,
    sampler: { minFilter: "nearest", magFilter: "nearest" },
  });
  texture.writeData(data);
  return texture;
}

export class SquarePointCloudLayer<
  ExtraProps extends object = object,
> extends PointCloudLayer<unknown, ExtraProps> {
  static layerName = "SquarePointCloudLayer";

  protected _getModel(): Model {
    // Four corners in the order of a triangle strip
    const corners = [-1, -1, 0, 1, -1, 0, -1, 1, 0, 1, 1, 0];
    return new Model(this.context.device, {
      ...this.getShaders(),
      shaderAssembler: this.context.shaderAssembler,
      id: this.props.id,
      bufferLayout: this.getAttributeManager()?.getBufferLayouts(),
      geometry: new Geometry({
        topology: "triangle-strip",
        attributes: { positions: new Float32Array(corners) },
      }),
      isInstanced: true,
    });
  }
}
