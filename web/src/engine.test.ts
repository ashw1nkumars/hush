import { existsSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { HushEngine, simdSupported } from "./engine";
import { processSignal } from "./process";

const root = new URL("../../", import.meta.url).pathname;
const wasmFile = `${root}web/public/wasm/hush.simd.wasm`;
const hasWasm = existsSync(wasmFile) && existsSync(`${root}web/public/wasm/hush.wasm`);

function readWavPcm16(path: string): Float32Array {
  const b = readFileSync(path);
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  let pos = 12;
  while (pos < b.length) {
    const id = b.toString("ascii", pos, pos + 4);
    const size = dv.getUint32(pos + 4, true);
    if (id === "data") {
      const out = new Float32Array(size / 2);
      for (let i = 0; i < out.length; i++) out[i] = dv.getInt16(pos + 8 + 2 * i, true) / 32768;
      return out;
    }
    pos += 8 + size + (size % 2);
  }
  throw new Error("no data chunk");
}

function expected(name: string): Float32Array {
  const b = readFileSync(`${root}fixtures/parity/${name}`);
  return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
}

describe.skipIf(!hasWasm)("wasm engine parity with the Python streaming reference", () => {
  const weights = readFileSync(`${root}fixtures/parity/weights.bin`);
  const weightBuf = weights.buffer.slice(weights.byteOffset, weights.byteOffset + weights.byteLength);
  const x = readWavPcm16(`${root}fixtures/parity/input.wav`);

  for (const file of ["hush.simd.wasm", "hush.wasm"]) {
    it(`matches within 1e-4 per sample (${file})`, async () => {
      if (file.includes("simd") && !simdSupported()) return;
      const module = new WebAssembly.Module(readFileSync(`${root}web/public/wasm/${file}`));
      const engine = new HushEngine(module, weightBuf);
      const got = processSignal(engine, x).output;
      const want = expected("expected_full.f32");
      expect(got.length).toBe(want.length);
      let worst = 0;
      for (let i = 0; i < got.length; i++) worst = Math.max(worst, Math.abs((got[i] as number) - (want[i] as number)));
      expect(worst).toBeLessThan(1e-4);

      const stage1 = new HushEngine(module, weightBuf);
      stage1.setStage2(false);
      const got1 = processSignal(stage1, x).output;
      const want1 = expected("expected_stage1.f32");
      let worst1 = 0;
      for (let i = 0; i < got1.length; i++) worst1 = Math.max(worst1, Math.abs((got1[i] as number) - (want1[i] as number)));
      expect(worst1).toBeLessThan(1e-4);
    });
  }

  it("rejects a corrupt weight file", () => {
    const module = new WebAssembly.Module(readFileSync(wasmFile));
    expect(() => new HushEngine(module, new ArrayBuffer(16))).toThrow(/rejected/);
  });
});
