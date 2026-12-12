import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // tesseract.js spawns its own worker thread and loads a wasm core from node_modules,
  // so it must be required at runtime rather than bundled.
  serverExternalPackages: ["tesseract.js"],
};

export default nextConfig;
