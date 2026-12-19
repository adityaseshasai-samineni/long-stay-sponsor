import { defineConfig } from "vite";

// Static build: every model runs in the visitor's browser, so `dist/` can go on any
// static host. base "./" lets the site live under a sub-path (e.g. GitHub Pages).
export default defineConfig({
  base: "./",
  build: {
    target: "es2022",
    chunkSizeWarningLimit: 1500,
    // Two pages: the donor app (index.html) and the rescuers' listing assistant.
    rollupOptions: { input: { donor: "index.html", assistant: "assistant.html" } },
  },
  optimizeDeps: { exclude: ["onnxruntime-web"] },
  server: { port: 5173 },
});
