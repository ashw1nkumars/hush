import { describe, expect, it } from "vitest";
import { describeModel } from "./modelinfo";

describe("describeModel", () => {
  it("describes a full run from the training fields", () => {
    expect(describeModel({ label: "x", train: { steps: 26372, hours: 4.0, limit: null } })).toBe(
      "trained 4.0 h on noisy VCTK, 26,372 steps",
    );
  });

  it("keeps the exporter label for a limited run", () => {
    const m = { label: "smoke-test model, not fully trained", train: { steps: 440, hours: 0.15, limit: 3000 } };
    expect(describeModel(m)).toBe("smoke-test model, not fully trained");
  });

  it("falls back when the manifest has nothing useful", () => {
    expect(describeModel({})).toBe("model loaded");
  });
});
