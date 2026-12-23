import { describe, expect, it } from "vitest";
import { DB_MAX, DB_MIN, buildPalette, parseColor, quantize } from "./palette";
import { encodeWav, mixToMono } from "./wav";

describe("palette", () => {
  it("quantizes the dB range onto 0..255 and clamps", () => {
    expect(quantize(DB_MIN - 50)).toBe(0);
    expect(quantize(DB_MAX + 50)).toBe(255);
    expect(quantize((DB_MIN + DB_MAX) / 2)).toBe(128);
  });

  it("parses hex colours and rejects anything else", () => {
    expect(parseColor("#F2A7C3")).toEqual([242, 167, 195]);
    expect(() => parseColor("rose")).toThrow();
  });

  it("interpolates between stops and gets brighter along the ramp", () => {
    const lut = buildPalette([
      [0, 0, 0],
      [200, 100, 150],
      [255, 255, 255],
    ]);
    expect([lut[0], lut[1], lut[2]]).toEqual([0, 0, 0]);
    expect([lut[255 * 4], lut[255 * 4 + 1], lut[255 * 4 + 2]]).toEqual([255, 255, 255]);
    let prev = -1;
    for (let i = 0; i < 256; i++) {
      const lum = (lut[i * 4] as number) + (lut[i * 4 + 1] as number) + (lut[i * 4 + 2] as number);
      expect(lum).toBeGreaterThanOrEqual(prev);
      prev = lum;
    }
  });
});

describe("wav", () => {
  it("writes a valid 16-bit mono header and clips", () => {
    const bytes = encodeWav(Float32Array.from([0, 0.5, -0.5, 2, -2]), 48000);
    const v = new DataView(bytes.buffer);
    expect(String.fromCharCode(...bytes.slice(0, 4))).toBe("RIFF");
    expect(v.getUint32(24, true)).toBe(48000);
    expect(v.getUint32(40, true)).toBe(10);
    expect(v.getInt16(44 + 6, true)).toBe(32767);
    expect(v.getInt16(44 + 8, true)).toBe(-32768);
  });

  it("mixes channels by averaging", () => {
    const m = mixToMono([Float32Array.from([1, 0]), Float32Array.from([0, 1])]);
    expect(Array.from(m)).toEqual([0.5, 0.5]);
  });
});
