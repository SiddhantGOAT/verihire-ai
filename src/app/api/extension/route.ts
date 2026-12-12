import fs from "node:fs";
import path from "node:path";
import { strToU8, zipSync } from "fflate";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const FILES = ["manifest.json", "config.js", "background.js", "content.js", "content.css", "popup.html", "popup.js"];

/** Zips the Chrome extension with this deployment's address baked into config.js. */
export async function GET(req: Request) {
  const url = new URL(req.url);
  const h = req.headers;
  const host = (h.get("x-forwarded-host") ?? h.get("host") ?? url.host).split(",")[0].trim();
  const proto = (h.get("x-forwarded-proto") ?? url.protocol.replace(":", "")).split(",")[0].trim();
  const safeHost = /^[a-z0-9.-]+(:\d{1,5})?$/i.test(host) ? host : url.host;
  const origin = `${proto === "http" ? "http" : "https"}://${safeHost}`;

  try {
    const dir = path.join(process.cwd(), "extension");
    const entries: Record<string, Uint8Array> = {};
    for (const name of FILES) {
      let body = fs.readFileSync(path.join(dir, name), "utf8");
      if (name === "config.js") body = body.replace("__API_BASE__", origin);
      entries[`verihire-extension/${name}`] = strToU8(body);
    }
    const zip = zipSync(entries, { level: 6 });
    return new Response(Buffer.from(zip), {
      headers: {
        "Content-Type": "application/zip",
        "Content-Disposition": 'attachment; filename="verihire-extension.zip"',
        "Cache-Control": "no-store",
      },
    });
  } catch (err) {
    console.error("extension zip failed", err);
    return Response.json({ error: "The extension package could not be built." }, { status: 500 });
  }
}
