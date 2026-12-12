// Server-only loader: reads the trained model bundle from disk once and exposes analyze().
import fs from "node:fs";
import path from "node:path";
import { analyzeWith, type Analysis, type ModelBundle } from "./explain";

let bundle: ModelBundle | null = null;

function load(): ModelBundle {
  if (!bundle) {
    const file = path.join(process.cwd(), "model", "verihire-model.json");
    bundle = JSON.parse(fs.readFileSync(file, "utf8")) as ModelBundle;
  }
  return bundle;
}

export function analyze(raw: string): Analysis {
  return analyzeWith(load(), raw);
}

export const CORS_HEADERS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type",
  "Access-Control-Max-Age": "86400",
};

export function validClientId(v: unknown): v is string {
  return typeof v === "string" && /^[A-Za-z0-9_-]{8,64}$/.test(v);
}

export function titleOf(text: string): string {
  const line = text.split("\n").find((l) => l.trim().length > 0) ?? "Untitled posting";
  const t = line.trim().replace(/\s+/g, " ");
  return t.length > 96 ? `${t.slice(0, 95)}…` : t;
}
