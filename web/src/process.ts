// Offline processing of a whole signal with an engine; shared by the file worker and tests.

import { HOP, type HopEngine } from "./engine";
import { quantize } from "./palette";

export interface Processed {
  output: Float32Array;
  /// Quantized spectrogram rows, `rows` bytes per hop, for the input and the output.
  rowsIn: Uint8Array;
  rowsOut: Uint8Array;
  hops: number;
}

/// Returns the cleaned signal at the input length (the engine's one-hop delay removed).
export function processSignal(
  engine: HopEngine,
  x: Float32Array,
  onProgress?: (fraction: number) => void,
): Processed {
  const nHops = Math.ceil(x.length / HOP);
  const total = nHops + 1;
  const rows = engine.displayIn.length;
  const out = new Float32Array(total * HOP);
  const rowsIn = new Uint8Array(total * rows);
  const rowsOut = new Uint8Array(total * rows);
  for (let k = 0; k < total; k++) {
    const chunk = x.subarray(Math.min(k * HOP, x.length), Math.min((k + 1) * HOP, x.length));
    engine.input.fill(0);
    engine.input.set(chunk);
    engine.process();
    out.set(engine.output, k * HOP);
    for (let r = 0; r < rows; r++) {
      rowsIn[k * rows + r] = quantize(engine.displayIn[r] as number);
      rowsOut[k * rows + r] = quantize(engine.displayOut[r] as number);
    }
    if (onProgress && k % 50 === 0) onProgress(k / total);
  }
  return { output: out.slice(HOP, HOP + x.length), rowsIn, rowsOut, hops: total };
}
