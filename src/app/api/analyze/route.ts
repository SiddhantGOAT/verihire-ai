import { NextResponse } from "next/server";
import { db } from "@/db";
import { scans } from "@/db/schema";
import { analyze, CORS_HEADERS, titleOf, validClientId } from "@/lib/verihire/engine";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const SOURCES = new Set(["text", "screenshot", "extension"]);
const json = (body: unknown, status = 200) => NextResponse.json(body, { status, headers: CORS_HEADERS });

export async function OPTIONS() {
  return new Response(null, { status: 204, headers: CORS_HEADERS });
}

export async function POST(req: Request) {
  let body: Record<string, unknown>;
  try {
    body = (await req.json()) as Record<string, unknown>;
  } catch {
    return json({ error: "Send a JSON body with a \"text\" field." }, 400);
  }
  const text = typeof body?.text === "string" ? body.text : "";
  if (text.trim().length < 40) {
    return json({ error: "That's too short to judge. Paste at least a couple of sentences from the posting." }, 400);
  }
  if (text.length > 20_000) {
    return json({ error: "That's too long. Paste just the posting itself (up to 20,000 characters)." }, 413);
  }

  let result;
  try {
    result = analyze(text);
  } catch (err) {
    console.error("analysis failed", err);
    return json({ error: "The analysis engine failed on this text. Please try again." }, 500);
  }

  const source = typeof body.source === "string" && SOURCES.has(body.source) ? body.source : "text";
  const sourceUrl = typeof body.sourceUrl === "string" && /^https?:\/\//.test(body.sourceUrl) ? body.sourceUrl.slice(0, 500) : null;
  let id: number | null = null;
  if (db && validClientId(body.clientId) && body.save !== false) {
    try {
      const [row] = await db
        .insert(scans)
        .values({
          clientId: body.clientId,
          source,
          sourceUrl,
          title: titleOf(result.text),
          text: result.text,
          score: result.score,
          band: result.band,
          pText: result.pText,
          pMeta: result.pMeta,
          modelVersion: result.model.version,
        })
        .returning({ id: scans.id });
      id = row.id;
    } catch (err) {
      // The verdict is still valid without history, so report it rather than failing the scan.
      console.error("could not save scan", err);
    }
  }
  return json({ id, saved: id !== null, result });
}
