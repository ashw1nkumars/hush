import { describe, expect, it } from "vitest";
import { HOP, type HopEngine } from "./engine";
import { FADE_SAMPLES, Streamer } from "./streamer";

/// Engine that returns each hop unchanged, one hop late like the real one, with a flat spectrum.
class Delay implements HopEngine {
  input = new Float32Array(HOP);
  output = new Float32Array(HOP);
  displayIn = new Float32Array(4).fill(-20);
  displayOut = new Float32Array(4).fill(-40);
  private prev = new Float32Array(HOP);
  process(): void {
    this.output.set(this.prev);
    this.prev.set(this.input);
  }
}

class Halve extends Delay {
  override process(): void {
    super.process();
    for (let i = 0; i < HOP; i++) this.output[i] = (this.output[i] as number) * 0.5;
  }
}

function run(streamer: Streamer, x: Float32Array, block = 128): Float32Array {
  const out = new Float32Array(x.length);
  for (let i = 0; i + block <= x.length; i += block) streamer.process(x.subarray(i, i + block), out.subarray(i, i + block));
  return out;
}

const ramp = (n: number) => Float32Array.from({ length: n }, (_, i) => Math.sin(i * 0.01) * 0.5 + 0.0001 * (i % 7));

describe("Streamer", () => {
  it("delays the signal by prefill + one hop and never starves the output", () => {
    const s = new Streamer(new Delay(), 128);
    expect(s.prefill).toBe(448);
    const x = ramp(128 * 200);
    const y = run(s, x);
    const d = s.prefill + HOP;
    for (let i = d; i < x.length; i++) expect(y[i]).toBeCloseTo(x[i - d] as number, 6);
    expect(s.stats().underruns).toBe(0);
  });

  it("keeps wet and dry time aligned so bypass has the same delay", () => {
    const wet = new Streamer(new Delay(), 128);
    const dry = new Streamer(new Delay(), 128);
    dry.mix = 0;
    dry.target = 0;
    const x = ramp(128 * 100);
    const a = run(wet, x);
    const b = run(dry, x);
    for (let i = 1500; i < x.length; i++) expect(b[i]).toBeCloseTo(a[i] as number, 6);
  });

  it("crossfades over about 10 ms without a jump", () => {
    const s = new Streamer(new Halve(), 128);
    const x = new Float32Array(128 * 100).fill(0.5);
    run(s, x.subarray(0, 128 * 50));
    s.setWet(false);
    const out = new Float32Array(128 * 50);
    for (let i = 0; i < 50; i++) s.process(x.subarray(0, 128), out.subarray(i * 128, (i + 1) * 128));
    const diffs = out.slice(1).map((v, i) => Math.abs(v - (out[i] as number)));
    expect(Math.max(...diffs)).toBeLessThan(0.5 / FADE_SAMPLES + 1e-6);
    expect(out[out.length - 1]).toBeCloseTo(0.5, 6);
    expect(s.mix).toBe(0);
  });

  it("reports quantized spectrogram rows once per hop", () => {
    const s = new Streamer(new Delay(), 128);
    const rows: Uint8Array[] = [];
    s.onRows = (r) => rows.push(r.slice());
    run(s, ramp(128 * 30));
    expect(rows.length).toBe(Math.floor((128 * 30) / HOP));
    expect(rows[0]).toHaveLength(8);
    expect((rows[0] as Uint8Array)[0]).toBeGreaterThan((rows[0] as Uint8Array)[4] as number);
    expect(s.stats().hops).toBe(rows.length);
  });

  it("shows the input spectrum in the lower view while bypassed", () => {
    const s = new Streamer(new Delay(), 128);
    const rows: Uint8Array[] = [];
    s.onRows = (r) => rows.push(r.slice());
    run(s, ramp(128 * 8));
    s.setWet(false);
    run(s, ramp(128 * 8));
    const first = rows[0] as Uint8Array;
    const last = rows[rows.length - 1] as Uint8Array;
    expect(first[0]).not.toBe(first[4]);
    expect(Array.from(last.slice(0, 4))).toEqual(Array.from(last.slice(4)));
  });

  it("handles missing input as silence", () => {
    const s = new Streamer(new Delay(), 128);
    const out = new Float32Array(128);
    s.process(undefined, out);
    expect(out.every((v) => v === 0)).toBe(true);
  });
});
