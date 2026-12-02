import { execSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import * as esbuild from "esbuild";

const root = process.cwd();
const dist = path.join(root, "dist");

fs.rmSync(dist, { recursive: true, force: true });
fs.mkdirSync(path.join(dist, "icons"), { recursive: true });

// 1. Copy static manifest, popup HTML, and icons
fs.copyFileSync(path.join(root, "manifest.json"), path.join(dist, "manifest.json"));
fs.copyFileSync(path.join(root, "popup.html"), path.join(dist, "popup.html"));
const iconsSrc = path.join(root, "icons");
if (fs.existsSync(iconsSrc)) {
  for (const file of fs.readdirSync(iconsSrc)) {
    fs.copyFileSync(path.join(iconsSrc, file), path.join(dist, "icons", file));
  }
}

// 2. Compile Tailwind CSS
execSync(
  `npx tailwindcss -i "${path.join(root, "src/styles/panel.css")}" -o "${path.join(dist, "panel.css")}" --minify`,
  { stdio: "inherit" }
);

// 3. Bundle Manifest V3 scripts (IIFE for content/popup/background so zero dynamic chunk errors occur)
const common = {
  bundle: true,
  minify: true,
  sourcemap: false,
  target: ["chrome116"],
  define: { "process.env.NODE_ENV": '"production"' },
};

await esbuild.build({
  ...common,
  entryPoints: [path.join(root, "src/background.ts")],
  outfile: path.join(dist, "background.js"),
  format: "iife",
});

await esbuild.build({
  ...common,
  entryPoints: [path.join(root, "src/content.tsx")],
  outfile: path.join(dist, "content.js"),
  format: "iife",
});

await esbuild.build({
  ...common,
  entryPoints: [path.join(root, "src/popup.tsx")],
  outfile: path.join(dist, "popup.js"),
  format: "iife",
});

console.log("[joblens-ext] Built Manifest V3 extension -> extension/dist/");
