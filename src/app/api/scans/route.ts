import { NextResponse } from "next/server";
import { desc, eq } from "drizzle-orm";
import { db } from "@/db";
import { scans } from "@/db/schema";
import { validClientId } from "@/lib/verihire/engine";

export const dynamic = "force-dynamic";

export async function GET(req: Request) {
  if (!db) return NextResponse.json({ error: "Scan history is unavailable until a database is configured." }, { status: 503 });
  const clientId = new URL(req.url).searchParams.get("clientId");
  if (!validClientId(clientId)) return NextResponse.json({ error: "Missing or invalid clientId." }, { status: 400 });
  try {
    const rows = await db
      .select({
        id: scans.id,
        title: scans.title,
        score: scans.score,
        band: scans.band,
        source: scans.source,
        feedback: scans.feedback,
        createdAt: scans.createdAt,
      })
      .from(scans)
      .where(eq(scans.clientId, clientId))
      .orderBy(desc(scans.createdAt))
      .limit(25);
    return NextResponse.json({ scans: rows });
  } catch (err) {
    console.error("could not list scans", err);
    return NextResponse.json({ error: "Scan history is unavailable right now." }, { status: 500 });
  }
}
