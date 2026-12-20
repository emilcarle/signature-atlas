import { luma } from "@luma.gl/core";
import { webgl2Adapter } from "@luma.gl/webgl";
import { encode } from "fast-png";
import { expect, test } from "vitest";
import { createTileTexture, decodeCodeTile } from "../src/tiles";

function encodeTile(
  width: number,
  height: number,
  rgba: Uint8Array,
): ArrayBuffer {
  const png = encode({ width, height, data: rgba, channels: 4, depth: 8 });
  return png.slice().buffer;
}

test("a code tile reaches the GPU byte for byte, whatever its alpha byte", async () => {
  const width = 256;
  const height = 16;
  const rgba = new Uint8Array(width * height * 4);
  for (let pixel = 0; pixel < width * height; pixel++) {
    const column = pixel % width;
    rgba.set(
      column === 0
        ? [255, 255, 255, 0]
        : [(pixel * 7) % 256, (pixel * 13) % 256, (pixel * 29) % 256, column],
      pixel * 4,
    );
  }
  const device = await luma.createDevice({
    type: "webgl",
    adapters: [webgl2Adapter],
    createCanvasContext: true,
  });

  const texture = createTileTexture(
    device,
    decodeCodeTile(encodeTile(width, height, rgba)),
  );

  const read = texture.readDataSyncWebGL();
  const onGpu = ArrayBuffer.isView(read)
    ? new Uint8Array(read.buffer, read.byteOffset, read.byteLength)
    : new Uint8Array(read);
  expect(onGpu).toEqual(rgba);
  device.destroy();
});

test("a decoded code tile lies inside the area only when none of its pixels is outside, whatever their alpha byte", () => {
  const encode = (packedIds: number[]) =>
    encodeTile(
      2,
      2,
      new Uint8Array(
        packedIds.flatMap((id, i) => [
          id >> 16,
          (id >> 8) & 255,
          id & 255,
          i === 3 ? 0 : 10,
        ]),
      ),
    );

  const inside = decodeCodeTile(encode([0, 293 * 32 + 21, 2 ** 24 - 2, 7]));
  const atEdge = decodeCodeTile(
    encode([0, 293 * 32 + 21, 2 ** 24 - 2, 2 ** 24 - 1]),
  );

  expect([inside.insideArea, atEdge.insideArea]).toEqual([true, false]);
});
