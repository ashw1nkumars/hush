// Spectrogram dB range and the colour ramp (dark, rose, white) built from CSS tokens.

export const DB_MIN = -50;
export const DB_MAX = 30;

export function quantize(db: number): number {
  const t = (db - DB_MIN) / (DB_MAX - DB_MIN);
  return t <= 0 ? 0 : t >= 1 ? 255 : Math.round(t * 255);
}

export type Rgb = [number, number, number];

export function parseColor(css: string): Rgb {
  const m = /^#([0-9a-f]{6})$/i.exec(css.trim());
  if (!m || !m[1]) throw new Error(`expected a #rrggbb colour, got "${css}"`);
  const n = parseInt(m[1], 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/// 256 RGBA entries interpolated linearly between evenly spaced stops.
export function buildPalette(stops: Rgb[]): Uint8ClampedArray {
  if (stops.length < 2) throw new Error("need at least two colour stops");
  const lut = new Uint8ClampedArray(256 * 4);
  for (let i = 0; i < 256; i++) {
    const pos = (i / 255) * (stops.length - 1);
    const k = Math.min(Math.floor(pos), stops.length - 2);
    const f = pos - k;
    const a = stops[k] as Rgb;
    const b = stops[k + 1] as Rgb;
    for (let c = 0; c < 3; c++) lut[i * 4 + c] = Math.round((a[c] as number) * (1 - f) + (b[c] as number) * f);
    lut[i * 4 + 3] = 255;
  }
  return lut;
}

export function paletteFromTokens(style: CSSStyleDeclaration): Uint8ClampedArray {
  const names = ["--wf-0", "--wf-1", "--wf-2", "--wf-3", "--wf-4"];
  return buildPalette(names.map((n) => parseColor(style.getPropertyValue(n))));
}
