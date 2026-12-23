// Loads the wasm engine and wraps its C ABI. No DOM and no TextDecoder, so it runs in the
// AudioWorklet, in the file Worker and on the main thread alike.

export const HOP = 480;
export const SAMPLE_RATE = 48000;

// Smallest module with a v128 instruction; validates only where SIMD is supported.
const SIMD_PROBE = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253,
  15, 253, 98, 11,
]);

export function simdSupported(): boolean {
  return WebAssembly.validate(SIMD_PROBE);
}

interface Exports {
  memory: WebAssembly.Memory;
  hush_alloc(len: number): number;
  hush_free(ptr: number, len: number): void;
  hush_create(ptr: number, len: number): number;
  hush_destroy(handle: number): void;
  hush_input(handle: number): number;
  hush_output(handle: number): number;
  hush_display(handle: number): number;
  hush_display_edges(handle: number): number;
  hush_rows(): number;
  hush_process(handle: number): void;
  hush_set_stage2(handle: number, on: number): void;
  hush_reset(handle: number): void;
}

/// What the streaming code needs from an engine; tests substitute a fake.
export interface HopEngine {
  readonly input: Float32Array;
  readonly output: Float32Array;
  readonly displayIn: Float32Array;
  readonly displayOut: Float32Array;
  process(): void;
}

export class HushEngine implements HopEngine {
  readonly rows: number;
  readonly edges: Uint32Array;
  private ex: Exports;
  private handle: number;
  private buf: ArrayBuffer;
  private views!: { input: Float32Array; output: Float32Array; din: Float32Array; dout: Float32Array };

  constructor(module: WebAssembly.Module, weights: ArrayBuffer) {
    this.ex = new WebAssembly.Instance(module, {}).exports as unknown as Exports;
    const bytes = new Uint8Array(weights);
    const ptr = this.ex.hush_alloc(bytes.length);
    new Uint8Array(this.ex.memory.buffer, ptr, bytes.length).set(bytes);
    this.handle = this.ex.hush_create(ptr, bytes.length);
    this.ex.hush_free(ptr, bytes.length);
    if (this.handle === 0) throw new Error("weight file rejected by the engine");
    this.rows = this.ex.hush_rows();
    this.edges = new Uint32Array(
      this.ex.memory.buffer.slice(
        this.ex.hush_display_edges(this.handle),
        this.ex.hush_display_edges(this.handle) + 4 * (this.rows + 1),
      ),
    );
    this.buf = this.ex.memory.buffer;
    this.bind();
  }

  private bind(): void {
    const b = this.ex.memory.buffer;
    const h = this.handle;
    const disp = this.ex.hush_display(h);
    this.buf = b;
    this.views = {
      input: new Float32Array(b, this.ex.hush_input(h), HOP),
      output: new Float32Array(b, this.ex.hush_output(h), HOP),
      din: new Float32Array(b, disp, this.rows),
      dout: new Float32Array(b, disp + 4 * this.rows, this.rows),
    };
  }

  private fresh(): void {
    if (this.ex.memory.buffer !== this.buf) this.bind();
  }

  get input(): Float32Array {
    this.fresh();
    return this.views.input;
  }
  get output(): Float32Array {
    this.fresh();
    return this.views.output;
  }
  get displayIn(): Float32Array {
    this.fresh();
    return this.views.din;
  }
  get displayOut(): Float32Array {
    this.fresh();
    return this.views.dout;
  }

  process(): void {
    this.ex.hush_process(this.handle);
  }
  setStage2(on: boolean): void {
    this.ex.hush_set_stage2(this.handle, on ? 1 : 0);
  }
  reset(): void {
    this.ex.hush_reset(this.handle);
  }
  destroy(): void {
    this.ex.hush_destroy(this.handle);
  }
}

/// Compile on the main thread, then hand the module to the worklet or worker.
export async function compileEngine(baseUrl: string): Promise<{ module: WebAssembly.Module; simd: boolean }> {
  const simd = simdSupported();
  const file = simd ? "hush.simd.wasm" : "hush.wasm";
  const url = `${baseUrl}wasm/${file}`;
  try {
    return { module: await WebAssembly.compileStreaming(fetch(url)), simd };
  } catch {
    // hosts that do not serve application/wasm still work through the byte path
    const bytes = await (await fetch(url)).arrayBuffer();
    return { module: await WebAssembly.compile(bytes), simd };
  }
}
