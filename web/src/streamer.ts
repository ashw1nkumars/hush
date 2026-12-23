// Block-size adapter between the 128-sample render quanta of Web Audio and the 480-sample hops of
// the engine, with a dry path and a click-free crossfade. Allocation-free after construction.

import { HOP, type HopEngine } from "./engine";
import { quantize } from "./palette";

const RING = 2048; // power of two, larger than the longest delay plus a hop
const MASK = RING - 1;
export const FADE_SAMPLES = HOP; // 10 ms crossfade

function gcd(a: number, b: number): number {
  return b === 0 ? a : gcd(b, a % b);
}

export interface StreamStats {
  hops: number;
  underruns: number;
}

export class Streamer {
  /// Samples of silence queued ahead of the first enhanced hop so the output never starves.
  readonly prefill: number;
  /// Delay of the dry path, so that wet and dry are time aligned when crossfading.
  readonly dryDelay: number;
  mix = 1;
  target = 1;
  onRows: ((rows: Uint8Array) => void) | null = null;

  private inHop = new Float32Array(HOP);
  private inFill = 0;
  private wet = new Float32Array(RING);
  private wetW = 0;
  private wetR = 0;
  private wetCount = 0;
  private dry = new Float32Array(RING);
  private dryW = 0;
  private rows: Uint8Array;
  private hops = 0;
  private underruns = 0;

  constructor(
    private engine: HopEngine,
    blockSize = 128,
  ) {
    this.prefill = HOP - gcd(blockSize, HOP);
    this.dryDelay = this.prefill + HOP;
    this.wetW = this.prefill;
    this.wetCount = this.prefill;
    this.rows = new Uint8Array(engine.displayIn.length + engine.displayOut.length);
  }

  setWet(on: boolean): void {
    this.target = on ? 1 : 0;
  }

  /// Consumes a whole block before producing the output for it, which is what makes the
  /// prefill of `HOP - gcd(block, HOP)` samples enough to never run dry.
  process(input: Float32Array | undefined, output: Float32Array): void {
    const n = output.length;
    for (let i = 0; i < n; i++) {
      const x = input ? (input[i] as number) : 0;
      this.dry[this.dryW & MASK] = x;
      this.dryW++;
      this.inHop[this.inFill++] = x;
      if (this.inFill === HOP) this.runHop();
    }
    const step = 1 / FADE_SAMPLES;
    const dryStart = this.dryW - n - this.dryDelay;
    for (let i = 0; i < n; i++) {
      let w = 0;
      if (this.wetCount > 0) {
        w = this.wet[this.wetR & MASK] as number;
        this.wetR++;
        this.wetCount--;
      } else {
        this.underruns++;
      }
      const at = dryStart + i;
      const d = at >= 0 ? (this.dry[at & MASK] as number) : 0;
      if (this.mix < this.target) this.mix = Math.min(this.target, this.mix + step);
      else if (this.mix > this.target) this.mix = Math.max(this.target, this.mix - step);
      output[i] = this.mix * w + (1 - this.mix) * d;
    }
  }

  private runHop(): void {
    this.inFill = 0;
    this.engine.input.set(this.inHop);
    this.engine.process();
    this.hops++;
    const out = this.engine.output;
    for (let i = 0; i < HOP; i++) {
      this.wet[this.wetW & MASK] = out[i] as number;
      this.wetW++;
    }
    this.wetCount += HOP;
    if (this.onRows) {
      // with hush off the lower spectrogram shows what is actually heard, which is the input
      const din = this.engine.displayIn;
      const dout = this.target > 0.5 ? this.engine.displayOut : din;
      for (let r = 0; r < din.length; r++) this.rows[r] = quantize(din[r] as number);
      for (let r = 0; r < dout.length; r++) this.rows[din.length + r] = quantize(dout[r] as number);
      this.onRows(this.rows);
    }
  }

  /// Hops processed and underruns so far. Timing is not measured here: AudioWorkletGlobalScope
  /// has no performance.now, and Date.now is too coarse and phase locked to the render quanta.
  stats(): StreamStats {
    return { hops: this.hops, underruns: this.underruns };
  }
}
