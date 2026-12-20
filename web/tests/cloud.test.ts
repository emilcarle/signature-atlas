import { luma } from "@luma.gl/core";
import {
  type WEBGLTexture,
  type WebGLDevice,
  webgl2Adapter,
} from "@luma.gl/webgl";
import { expect, test } from "vitest";
import type { CloudResult } from "../src/api";
import { createPositionTexture, stretchSimilarityAxis } from "../src/cloud";
import { buildHaloData, type CloudData } from "../src/cloudLayers";

test("each code's three float32 positions reach the GPU in a texel of their own, in code order", async () => {
  const positions = Float32Array.from([1, -1, 0.5, 0.5, 0, 1.25]);
  const device = (await luma.createDevice({
    type: "webgl",
    adapters: [webgl2Adapter],
    createCanvasContext: true,
  })) as WebGLDevice;

  const texture = createPositionTexture(device, positions) as WEBGLTexture;

  const gl = device.gl;
  gl.bindFramebuffer(gl.FRAMEBUFFER, gl.createFramebuffer());
  gl.framebufferTexture2D(
    gl.FRAMEBUFFER,
    gl.COLOR_ATTACHMENT0,
    gl.TEXTURE_2D,
    texture.handle,
    0,
  );
  const texels = new Float32Array(8);
  gl.readPixels(0, 0, 2, 1, gl.RGBA, gl.FLOAT, texels);
  expect([...texels]).toEqual([1, -1, 0.5, 0, 0.5, 0, 1.25, 0]);
  device.destroy();
});

test("a stretched similarity axis puts the slider's 100 % at its left end and 0 % at its right end, for points and classes alike", () => {
  // Two codes at 1 and 3 on the first axis, in units of 0.5 similarity, centred at 1
  const result: CloudResult = {
    positions: Float32Array.from([1, 7, 8, 3, 9, 10]),
    centre: [1, 0, 0],
    explainedVariance: [0, 0.3, 0.2],
    similarityUnit: 0.5,
    axisRamp: null,
    classes: [{ key: "set:1", share: 1, position: [1, 0, 0] }],
  };
  // A point of code 0 alone (inverse length 1) has the similarity 1 · 0.5 = 0.5, one
  // of code 1 alone 3 · 0.5 = 1.5, and the class (1 + 1) · 0.5 = 1
  const stretched = stretchSimilarityAxis(result, [0.5, 1.5]);
  const placeOf = (code: number) =>
    stretched.positions[3 * code] - stretched.centre[0];

  expect(placeOf(0)).toBeCloseTo(1);
  expect(placeOf(1)).toBeCloseTo(-1);
  expect(stretched.classes[0].position[0]).toBeCloseTo(0);
  // The other axes keep their places
  expect([...stretched.positions.subarray(1, 3)]).toEqual([7, 8]);
  expect(stretched.axisRamp).toEqual([0.5, 1.5]);
});

test("the halo holds the selected points alone, each with its values and its index in the cloud", () => {
  // Three points, of which the first and the third are selected
  const data: CloudData = {
    length: 3,
    attributes: {
      getPosition: {
        value: Float32Array.from([0, 0, 0, 1, 1, 1, 2, 2, 2]),
        size: 3,
      },
      getClasses: {
        value: Uint8Array.from([5, 50, 6, 60, 7, 70]),
        size: 2,
        normalized: true,
      },
      getPointIndex: { value: Float32Array.from([0, 1, 2]), size: 1 },
    },
  };

  const halo = buildHaloData(data, Float32Array.from([1, 0, 1]));

  expect(halo?.length).toBe(2);
  expect([...(halo?.attributes.getPosition.value ?? [])]).toEqual([
    0, 0, 0, 2, 2, 2,
  ]);
  expect(halo?.attributes.getClasses.value).toEqual(
    Uint8Array.from([5, 50, 7, 70]),
  );
  expect(halo?.attributes.getClasses.normalized).toBe(true);
  expect([...(halo?.attributes.getPointIndex.value ?? [])]).toEqual([0, 2]);
});
