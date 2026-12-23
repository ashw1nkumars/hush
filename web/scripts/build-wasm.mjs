// Builds the engine twice (SIMD and baseline) and copies both into public/wasm.
import { execFileSync } from "node:child_process";
import { copyFileSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const out = join(root, "web", "public", "wasm");
mkdirSync(out, { recursive: true });

const variants = [
  { name: "hush.simd.wasm", flags: "-C target-feature=+simd128", dir: "wasm-simd" },
  { name: "hush.wasm", flags: "", dir: "wasm-base" },
];

for (const v of variants) {
  const targetDir = join(root, "target", v.dir);
  execFileSync(
    "cargo",
    ["build", "-p", "hush-wasm", "--release", "--target", "wasm32-unknown-unknown", "--target-dir", targetDir],
    { cwd: root, stdio: "inherit", env: { ...process.env, RUSTFLAGS: v.flags } },
  );
  copyFileSync(join(targetDir, "wasm32-unknown-unknown", "release", "hush_wasm.wasm"), join(out, v.name));
}
