// Scrolling spectrogram on a 2D canvas. Columns are queued and drawn once per animation frame.

export class Waterfall {
  private ctx: CanvasRenderingContext2D;
  private queue: Uint8Array[] = [];
  readonly columns: number;
  private strip: ImageData;
  empty = true;

  constructor(
    private canvas: HTMLCanvasElement,
    private lut: Uint8ClampedArray,
    readonly rows: number,
    columns: number,
  ) {
    this.columns = columns;
    canvas.width = columns;
    canvas.height = rows;
    const ctx = canvas.getContext("2d", { alpha: false });
    if (!ctx) throw new Error("2D canvas is not available");
    this.ctx = ctx;
    this.strip = new ImageData(1, rows);
    this.clear();
  }

  clear(): void {
    this.queue.length = 0;
    this.ctx.fillStyle = `rgb(${this.lut[0]} ${this.lut[1]} ${this.lut[2]})`;
    this.ctx.fillRect(0, 0, this.columns, this.rows);
    this.empty = true;
  }

  /// Queue one column of quantized dB values (lowest frequency first). Copies the data.
  push(values: Uint8Array, offset = 0): void {
    this.queue.push(values.slice(offset, offset + this.rows));
    if (this.queue.length > this.columns) this.queue.splice(0, this.queue.length - this.columns);
  }

  pending(): number {
    return this.queue.length;
  }

  /// Draw all queued columns: shift the image left, then paint the new ones at the right edge.
  flush(): void {
    const n = this.queue.length;
    if (n === 0) return;
    this.empty = false;
    const w = this.columns;
    const lut = this.lut;
    if (n < w) this.ctx.drawImage(this.canvas, -n, 0);
    const img = n === 1 ? this.strip : new ImageData(n, this.rows);
    const px = img.data;
    for (let c = 0; c < n; c++) {
      const col = this.queue[c] as Uint8Array;
      for (let r = 0; r < this.rows; r++) {
        const o = ((this.rows - 1 - r) * n + c) * 4;
        const k = (col[r] as number) * 4;
        px[o] = lut[k] as number;
        px[o + 1] = lut[k + 1] as number;
        px[o + 2] = lut[k + 2] as number;
        px[o + 3] = 255;
      }
    }
    this.ctx.putImageData(img, w - n, 0);
    this.queue.length = 0;
  }
}

/// Frequency tick labels for the rows' bin edges (50 Hz per bin).
export function axisTicks(edges: Uint32Array, freqsHz: number[]): { label: string; fromBottom: number }[] {
  const rows = edges.length - 1;
  return freqsHz.map((f) => {
    const bin = f / 50;
    let r = 0;
    while (r < rows && (edges[r + 1] as number) <= bin) r++;
    const label = f >= 1000 ? `${f / 1000}k` : `${f}`;
    return { label, fromBottom: Math.min(1, (r + 0.5) / rows) };
  });
}
