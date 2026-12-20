import type { Layer } from "@deck.gl/core";
import { LayerExtension } from "@deck.gl/core";
import type { ShaderModule } from "@luma.gl/shadertools";
import { SquarePointCloudLayer } from "./cloud";
import type { CloudData } from "./cloudLayers";
import { toGlslFloat, toVec4 } from "./codes";
import type { IntroPixels } from "./introData";
import {
  INTRO_ACCENT,
  INTRO_ARC_PX,
  INTRO_BACK_ALPHA,
  INTRO_BACK_SIZE_PX,
  INTRO_BREATHING,
  INTRO_EASE_RATES,
  INTRO_FADE_IN_S,
  INTRO_FADE_IN_SPREAD_S,
  INTRO_FLIGHT_DELAYS_S,
  INTRO_FLIGHT_DURATIONS_S,
  INTRO_FLIGHT_START_S,
  INTRO_FRONT_ALPHA,
  INTRO_FRONT_SIZE_PX,
  INTRO_HOVER_TINT,
  INTRO_LANDING_GROWTH,
  INTRO_LIFT_GAIN,
  INTRO_LIFT_POWER,
  INTRO_LINE_GAIN,
  INTRO_LINE_POINT_PX,
  INTRO_LINE_SPREAD_PX,
  INTRO_LIT_OPACITY,
  INTRO_PERSPECTIVE,
  INTRO_REFERENCE_RADIUS_PX,
  INTRO_TILT,
  INTRO_UNLIT_FADE_S,
  INTRO_UNLIT_FADE_START_S,
} from "./settings";

/** What the intro's pixels show in one frame, all lengths in CSS pixels and times in seconds. */
export type IntroFrame = {
  // Centre of the ball, its radius and how far it has grown
  ball: [number, number, number, number];
  // Left end of the line, its height on the screen, its width and its amplitude
  lineBox: [number, number, number, number];
  // The line's 64 values in this frame, four per vector
  line: [number, number, number, number][];
  time: number;
  yaw: number;
  switchTime: number;
  hover: number;
  // Seconds since the visitor entered, negative before
  entered: number;
  mapPixelSize: number;
  leave: number;
  current: number;
  previous: number;
};

type IntroExtensionProps = IntroFrame & { litPass: boolean };

type Vec4 = [number, number, number, number];
type IntroUniforms = Omit<IntroFrame, "ball" | "lineBox"> & {
  ball: Vec4;
  lineBox: Vec4;
  accentColor: Vec4;
  litPass: number;
};

const uniformBlock = `\
layout(std140) uniform introUniforms {
  vec4 ball;
  vec4 lineBox;
  vec4 accentColor;
  float time;
  float yaw;
  float switchTime;
  float hover;
  float entered;
  float mapPixelSize;
  float leave;
  int current;
  int previous;
  int litPass;
  vec4 line[16];
} intro;
`;

const vs = `\
${uniformBlock}
in vec2 instanceMapPlaces;
in float instanceLitBits;

struct IntroPixel {
  vec2 place;
  float size;
  float alpha;
  float tint;
  float gain;
  float colorMix;
};
IntroPixel intro_pixel;

float intro_random(uint salt) {
  uint x = uint(gl_InstanceID) * 4u + salt;
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return float(x & 0xffffffu) / 16777215.0;
}

float intro_easeInOut(float t) {
  return t < 0.5 ? 4.0 * t * t * t : 1.0 - pow(2.0 - 2.0 * t, 3.0) / 2.0;
}

float intro_easeOut(float t) {
  return 1.0 - pow(1.0 - t, 3.0);
}

bool intro_isLit(int signature) {
  return ((int(instanceLitBits) >> signature) & 1) == 1;
}

// Read the line between its 64 values, at a place from 0 to 63
float intro_lineValue(float along) {
  int low = min(int(along), 62);
  float lowValue = intro.line[low / 4][low % 4];
  float highValue = intro.line[(low + 1) / 4][(low + 1) % 4];
  return mix(lowValue, highValue, along - float(low));
}

void intro_place(vec3 ballPlace) {
  vec4 random = vec4(intro_random(0u), intro_random(1u), intro_random(2u), intro_random(3u));
  bool lit = intro_isLit(intro.current);
  // Ease onto the line or back into the ball at the pixel's own rate since the last switch
  float rate = mix(${toGlslFloat(INTRO_EASE_RATES[0])}, ${toGlslFloat(INTRO_EASE_RATES[1])}, random.y);
  float onLine = mix(
    float(lit),
    float(intro_isLit(intro.previous)),
    exp(-rate * max(intro.time - intro.switchTime, 0.0))
  );
  // Breathe and grow the ball, turn it around its vertical axis and tilt it toward the viewer
  vec3 place = ballPlace * intro.ball.w
    * (1.0 + ${toGlslFloat(INTRO_BREATHING)} * sin(intro.time * 0.9 + random.x * 6.2832));
  vec2 turned = vec2(
    place.x * cos(intro.yaw) + place.z * sin(intro.yaw),
    place.z * cos(intro.yaw) - place.x * sin(intro.yaw)
  );
  float height = place.y * cos(${toGlslFloat(INTRO_TILT)}) - turned.y * sin(${toGlslFloat(INTRO_TILT)});
  float depth = place.y * sin(${toGlslFloat(INTRO_TILT)}) + turned.y * cos(${toGlslFloat(INTRO_TILT)});
  // Project with a little perspective, the screen's y pointing down
  float perspective = ${toGlslFloat(INTRO_PERSPECTIVE)} / (${toGlslFloat(INTRO_PERSPECTIVE)} - depth);
  vec2 screen = intro.ball.xy + vec2(turned.x, -height) * intro.ball.z * perspective;
  // Draw pixels at the front larger and brighter, each fading in at its own time
  float front = (depth + 1.0) / 2.0;
  float size = mix(${toGlslFloat(INTRO_BACK_SIZE_PX)}, ${toGlslFloat(INTRO_FRONT_SIZE_PX)}, front)
    * intro.ball.z / ${toGlslFloat(INTRO_REFERENCE_RADIUS_PX)};
  float alpha = mix(${toGlslFloat(INTRO_BACK_ALPHA)}, ${toGlslFloat(INTRO_FRONT_ALPHA)}, front) * intro_easeOut(
    clamp((intro.time - random.x * ${toGlslFloat(INTRO_FADE_IN_SPREAD_S)}) / ${toGlslFloat(INTRO_FADE_IN_S)}, 0.0, 1.0)
  );
  // Swarm onto the line, each pixel at its own place along it and a little across it
  float settled = intro_easeInOut(onLine);
  float along = random.w * 63.0;
  vec2 linePlace = vec2(
    intro.lineBox.x + along / 63.0 * intro.lineBox.z,
    intro.lineBox.y - intro_lineValue(along) * intro.lineBox.w
      + (random.z - 0.5) * ${toGlslFloat(INTRO_LINE_SPREAD_PX)}
      + sin(intro.time * 2.0 + float(gl_InstanceID)) * 0.8
  );
  screen = mix(screen, linePlace, settled);
  size = mix(size, ${toGlslFloat(INTRO_LINE_POINT_PX)}, settled);
  alpha = mix(alpha, 1.0, settled);
  float gain = mix(1.0, ${toGlslFloat(INTRO_LINE_GAIN)}, settled);
  // Tint the line's pixels toward the accent while the visitor hovers over the line
  float tint = ${toGlslFloat(INTRO_HOVER_TINT)} * intro.hover * settled;
  float colorMix = 0.0;
  // Fly to the map once the visitor has entered, on an arc outward from the ball's centre
  if (intro.entered > 0.0) {
    float delay = ${toGlslFloat(INTRO_FLIGHT_START_S)} + random.x
      * (onLine > 0.5 ? ${toGlslFloat(INTRO_FLIGHT_DELAYS_S[0])} : ${toGlslFloat(INTRO_FLIGHT_DELAYS_S[1])});
    float duration = mix(${toGlslFloat(INTRO_FLIGHT_DURATIONS_S[0])}, ${toGlslFloat(INTRO_FLIGHT_DURATIONS_S[1])}, random.z);
    float flown = intro_easeInOut(clamp((intro.entered - delay) / duration, 0.0, 1.0));
    vec2 outward = screen - intro.ball.xy;
    // A pixel at the very centre has no outward direction and flies straight
    vec2 direction = length(outward) > 0.0 ? normalize(outward) : vec2(0.0);
    float arc = sin(3.1416 * flown) * mix(${toGlslFloat(INTRO_ARC_PX[0])}, ${toGlslFloat(INTRO_ARC_PX[1])}, random.y);
    screen = mix(screen, instanceMapPlaces, flown) + direction * arc;
    size = mix(size, intro.mapPixelSize * ${toGlslFloat(INTRO_LANDING_GROWTH)}, flown);
    alpha = mix(alpha, 1.0, flown);
    gain = mix(gain, 1.0, flown);
    colorMix = flown;
    tint = mix(tint, float(lit), flown);
    // Once the map is in, only the lit pixels stay, as the highlight
    alpha = mix(alpha, lit ? ${toGlslFloat(INTRO_LIT_OPACITY)} : 0.0, clamp(
      (intro.entered - ${toGlslFloat(INTRO_UNLIT_FADE_START_S)}) / ${toGlslFloat(INTRO_UNLIT_FADE_S)}, 0.0, 1.0
    ));
  }
  intro_pixel = IntroPixel(screen, size, alpha * (1.0 - intro.leave), tint, gain, colorMix);
}
`;

const introModule = {
  name: "intro",
  vs,
  fs: uniformBlock,
  inject: {
    "vs:DECKGL_FILTER_SIZE": `
      size = vec3(0.0);
    `,
    "vs:DECKGL_FILTER_GL_POSITION": `
      intro_place(geometry.worldPosition);
      position = project_position_to_clipspace(vec3(intro_pixel.place, 0.0), vec3(0.0), vec3(0.0));
      position.xy += project_pixel_size_to_clipspace(geometry.uv * intro_pixel.size / 2.0);
      // Each pass draws only its own pixels, so the lit ones lie on top
      if (intro_isLit(intro.current) != (intro.litPass == 1)) {
        position = vec4(2.0, 2.0, 2.0, 1.0);
      }
    `,
    "vs:DECKGL_FILTER_COLOR": `
      // Lift the EOX colours for the black page, back to the true colours on the map
      vec3 lifted = min(pow(color.rgb, vec3(${toGlslFloat(INTRO_LIFT_POWER)})) * ${toGlslFloat(INTRO_LIFT_GAIN)}, 1.0);
      vec3 shown = min(mix(lifted, color.rgb, intro_pixel.colorMix) * intro_pixel.gain, 1.0);
      color = vec4(mix(shown, intro.accentColor.rgb, intro_pixel.tint), intro_pixel.alpha);
    `,
  },
  uniformTypes: {
    ball: "vec4<f32>",
    lineBox: "vec4<f32>",
    accentColor: "vec4<f32>",
    time: "f32",
    yaw: "f32",
    switchTime: "f32",
    hover: "f32",
    entered: "f32",
    mapPixelSize: "f32",
    leave: "f32",
    current: "i32",
    previous: "i32",
    litPass: "i32",
    line: ["vec4<f32>", 16],
  },
  getUniforms: (props?: Partial<IntroUniforms>) => props ?? {},
} as const satisfies ShaderModule<IntroUniforms, IntroUniforms>;

/** Move the intro's pixels between the ball, the line and the map on the GPU. */
class IntroExtension extends LayerExtension {
  static extensionName = "IntroExtension";

  getShaders() {
    return { modules: [introModule] };
  }

  initializeState(this: Layer<IntroExtensionProps>) {
    this.getAttributeManager()?.addInstanced({
      instanceMapPlaces: { size: 2, accessor: "getMapPlace" },
      instanceLitBits: { size: 1, accessor: "getLitBits" },
    });
  }

  draw(this: Layer<IntroExtensionProps>) {
    const { litPass, ball, lineBox, ...frame } = this.props;
    this.setShaderModuleProps({
      gouraudMaterial: { unlit: true },
      intro: {
        time: frame.time,
        yaw: frame.yaw,
        switchTime: frame.switchTime,
        hover: frame.hover,
        entered: frame.entered,
        mapPixelSize: frame.mapPixelSize,
        leave: frame.leave,
        current: frame.current,
        previous: frame.previous,
        line: frame.line,
        ball,
        lineBox,
        accentColor: toVec4(INTRO_ACCENT),
        litPass: litPass ? 1 : 0,
      },
    });
  }
}

/** Build the intro layers' data from the pixels and their places on the map's screen. */
export function buildIntroData(
  pixels: IntroPixels,
  mapPlaces: Float32Array,
): CloudData {
  return {
    length: pixels.count,
    attributes: {
      getPosition: { value: pixels.ballPlaces, size: 3 },
      getColor: { value: pixels.colors, size: 4, normalized: true },
      getMapPlace: { value: mapPlaces, size: 2 },
      getLitBits: { value: pixels.litBits, size: 1 },
    },
  };
}

/** Draw the intro's pixels in two passes, the current signature's lit pixels last. */
export function introLayers(data: CloudData, frame: IntroFrame): Layer[] {
  return [false, true].map(
    (litPass) =>
      new SquarePointCloudLayer<IntroExtensionProps>({
        id: litPass ? "intro-lit" : "intro-unlit",
        data,
        extensions: [new IntroExtension()],
        parameters: { depthCompare: "always", depthWriteEnabled: false },
        ...frame,
        litPass,
      }),
  );
}
