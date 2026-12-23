import { describe, expect, it } from "vitest";
import { axisTicks } from "./waterfall";

describe("axisTicks", () => {
  // 4 rows covering bins [0,1) [1,3) [3,7) [7,481): 50 Hz per bin
  const edges = Uint32Array.from([0, 1, 3, 7, 481]);

  it("places a tick in the row that contains the frequency", () => {
    const ticks = axisTicks(edges, [100, 250, 1000, 16000]);
    expect(ticks.map((t) => t.label)).toEqual(["100", "250", "1k", "16k"]);
    expect(ticks[0]?.fromBottom).toBeCloseTo(1.5 / 4);
    expect(ticks[1]?.fromBottom).toBeCloseTo(2.5 / 4);
    expect(ticks[2]?.fromBottom).toBeCloseTo(3.5 / 4);
  });

  it("never leaves the plot", () => {
    for (const t of axisTicks(edges, [24000, 90000])) expect(t.fromBottom).toBeLessThanOrEqual(1);
  });
});
