import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  base: "./", // lets the site work at username.github.io/HDR-Merge/
  plugins: [react()],
  worker: { format: "es" },
  optimizeDeps: { exclude: ["pyodide"] },
  server: { fs: { allow: [".."] } }, // the Python code lives outside web/
});
