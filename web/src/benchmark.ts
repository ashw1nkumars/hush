import { HOP, HushEngine } from "./engine";

export interface FrameCost {
  meanUs: number;
  p99Us: number;
  frames: number;
}

/// Times the engine on this thread with performance.now. The worklet cannot do this itself,
/// because AudioWorkletGlobalScope has no high resolution clock.
export function benchmarkEngine(module: WebAssembly.Module, weights: ArrayBuffer, frames = 300): FrameCost {
  const engine = new HushEngine(module, weights);
  const times = new Float64Array(frames);
  let seed = 1;
  for (let i = 0; i < frames + 60; i++) {
    const input = engine.input;
    for (let k = 0; k < HOP; k++) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      input[k] = (seed / 2 ** 32 - 0.5) * 0.2;
    }
    const t0 = performance.now();
    engine.process();
    if (i >= 60) times[i - 60] = performance.now() - t0;
  }
  engine.destroy();
  const sorted = Float64Array.from(times).sort();
  const mean = times.reduce((a, b) => a + b, 0) / frames;
  return { meanUs: mean * 1000, p99Us: (sorted[Math.floor((frames - 1) * 0.99)] as number) * 1000, frames };
}
