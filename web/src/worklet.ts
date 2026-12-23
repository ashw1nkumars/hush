// AudioWorklet processor: runs the wasm denoiser synchronously inside process(). The module is
// compiled on the main thread and arrives through processorOptions.

import { HushEngine } from "./engine";
import { Streamer } from "./streamer";

declare class AudioWorkletProcessor {
  readonly port: MessagePort;
  constructor(options?: unknown);
}
declare function registerProcessor(name: string, ctor: new (options: unknown) => AudioWorkletProcessor): void;

const BATCH_HOPS = 10;
const POOL = 4;
const STATS_EVERY_HOPS = 100;

interface Options {
  processorOptions: { module: WebAssembly.Module; weights: ArrayBuffer; stage2: boolean };
}

class HushProcessor extends AudioWorkletProcessor {
  private streamer: Streamer | null = null;
  private engine: HushEngine | null = null;
  private free: Uint8Array[] = [];
  private batch: Uint8Array | null = null;
  private batchHops = 0;
  private rowBytes = 0;
  private sinceStats = 0;

  constructor(options: unknown) {
    super(options);
    const { module, weights, stage2 } = (options as Options).processorOptions;
    try {
      const engine = new HushEngine(module, weights);
      this.engine = engine;
      engine.setStage2(stage2);
      this.streamer = new Streamer(engine, 128);
      this.rowBytes = 2 * engine.rows;
      for (let i = 0; i < POOL; i++) this.free.push(new Uint8Array(BATCH_HOPS * this.rowBytes));
      this.streamer.onRows = (rows) => this.collect(rows);
      this.port.postMessage({ type: "ready" });
    } catch (e) {
      this.port.postMessage({ type: "error", message: String(e) });
    }
    this.port.onmessage = (ev: MessageEvent) => {
      const m = ev.data as { type: string; wet?: boolean; on?: boolean; buf?: ArrayBuffer };
      if (m.type === "wet" && this.streamer) this.streamer.setWet(Boolean(m.wet));
      else if (m.type === "stage2" && this.engine) this.engine.setStage2(Boolean(m.on));
      else if (m.type === "recycle" && m.buf) this.free.push(new Uint8Array(m.buf));
    };
  }

  private collect(rows: Uint8Array): void {
    if (!this.batch) this.batch = this.free.pop() ?? null;
    if (this.batch) {
      this.batch.set(rows, this.batchHops * this.rowBytes);
      if (++this.batchHops === BATCH_HOPS) {
        this.port.postMessage({ type: "rows", buf: this.batch.buffer, hops: this.batchHops }, [this.batch.buffer]);
        this.batch = null;
        this.batchHops = 0;
      }
    }
    if (++this.sinceStats === STATS_EVERY_HOPS && this.streamer) {
      this.sinceStats = 0;
      this.port.postMessage({ type: "stats", ...this.streamer.stats() });
    }
  }

  process(inputs: Float32Array[][], outputs: Float32Array[][]): boolean {
    const out = outputs[0]?.[0];
    if (!out || !this.streamer) return true;
    this.streamer.process(inputs[0]?.[0], out);
    const channels = outputs[0] as Float32Array[];
    for (let c = 1; c < channels.length; c++) (channels[c] as Float32Array).set(out);
    return true;
  }
}

registerProcessor("hush", HushProcessor as unknown as new (options: unknown) => AudioWorkletProcessor);
