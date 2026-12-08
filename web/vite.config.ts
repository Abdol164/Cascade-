import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    // In development the engine runs as a local FastAPI process and Vite
    // proxies to it, so the front end talks to the same URLs in development
    // and in production.
    proxy: { "/api": { target: "http://127.0.0.1:8000", changeOrigin: true } },
  },
  // Relative asset paths, so a build works from a subpath or straight off disk.
  base: "./",
  build: { outDir: "dist", sourcemap: false, chunkSizeWarningLimit: 900 },
});
