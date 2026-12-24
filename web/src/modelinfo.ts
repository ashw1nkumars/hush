export interface Manifest {
  label?: string;
  parameters?: number;
  train?: { steps?: number; hours?: number; limit?: number | null };
}

/** Describe the bundled model from its manifest; a LIMIT run keeps the exporter's own label. */
export function describeModel(m: Manifest): string {
  const t = m.train;
  if (t && t.limit == null && t.hours && t.steps) {
    return `trained ${t.hours.toFixed(1)} h on noisy VCTK, ${t.steps.toLocaleString("en-US")} steps`;
  }
  return m.label || "model loaded";
}
