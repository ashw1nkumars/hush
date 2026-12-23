import { HushEngine } from "./engine";
import { processSignal } from "./process";

interface Job {
  module: WebAssembly.Module;
  weights: ArrayBuffer;
  samples: Float32Array;
  stage2: boolean;
}

self.onmessage = (ev: MessageEvent<Job>) => {
  try {
    const { module, weights, samples, stage2 } = ev.data;
    const engine = new HushEngine(module, weights);
    engine.setStage2(stage2);
    const t0 = performance.now();
    const res = processSignal(engine, samples, (fraction) => self.postMessage({ type: "progress", fraction }));
    const seconds = (performance.now() - t0) / 1000;
    self.postMessage(
      { type: "done", seconds, rows: engine.rows, ...res },
      { transfer: [res.output.buffer, res.rowsIn.buffer, res.rowsOut.buffer] },
    );
  } catch (e) {
    self.postMessage({ type: "error", message: String(e) });
  }
};
