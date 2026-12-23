import { defineConfig } from "vite";

export default defineConfig({
  server: { port: 5183, strictPort: true },
  preview: { port: 5183, strictPort: true },
  worker: { format: "es" },
  build: { target: "es2022" },
  test: { environment: "node", include: ["src/**/*.test.ts"] },
} as Parameters<typeof defineConfig>[0]);
