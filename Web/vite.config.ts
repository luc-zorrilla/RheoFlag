import { defineConfig } from "vite";

// Relative base so the built site works from any GitHub Pages
// project path (https://<user>.github.io/<repo>/) without rewrites.
export default defineConfig({
  base: "./",
  build: { target: "es2022" },
  worker: { format: "es" },
});
