// Per-frame cost of the wasm engine in Node (same V8 wasm compiler as Chrome), SIMD vs baseline.
//   node scripts/bench-wasm.mjs [weights.bin] [seconds]
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const weightsPath = process.argv[2] ?? join(here, "..", "public", "model", "weights.bin");
const seconds = Number(process.argv[3] ?? 20);
const weights = readFileSync(weightsPath);

for (const file of ["hush.simd.wasm", "hush.wasm"]) {
  const module = new WebAssembly.Module(readFileSync(join(here, "..", "public", "wasm", file)));
  const ex = new WebAssembly.Instance(module, {}).exports;
  const ptr = ex.hush_alloc(weights.length);
  new Uint8Array(ex.memory.buffer, ptr, weights.length).set(weights);
  const h = ex.hush_create(ptr, weights.length);
  const input = new Float32Array(ex.memory.buffer, ex.hush_input(h), 480);
  const frames = Math.round((seconds * 48000) / 480);
  const times = new Float64Array(frames);
  let seed = 1;
  for (let i = 0; i < frames + 200; i++) {
    for (let k = 0; k < 480; k++) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      input[k] = (seed / 2 ** 32 - 0.5) * 0.2;
    }
    const t = performance.now();
    ex.hush_process(h);
    if (i >= 200) times[i - 200] = performance.now() - t;
  }
  times.sort();
  const mean = times.reduce((a, b) => a + b, 0) / frames;
  const pct = (p) => times[Math.floor((frames - 1) * p)];
  console.log(
    `${file.padEnd(16)} mean ${(mean * 1000).toFixed(1)} us  median ${(pct(0.5) * 1000).toFixed(1)}  p99 ${(pct(0.99) * 1000).toFixed(1)}  max ${(times[frames - 1] * 1000).toFixed(1)} us  (${frames} frames, budget 10000 us)`,
  );
}
