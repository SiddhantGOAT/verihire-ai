import { NextResponse } from "next/server";
import { and, eq } from "drizzle-orm";
import { db } from "@/db";
import { scans } from "@/db/schema";
import { analyze, validClientId } from "@/lib/verihire/engine";

export const dynamic = "force-dynamic";

type Ctx = { params: Promise<{ id: string }> };

function parse(req: Request, rawId: string) {
  const id = Number(rawId);
  const clientId = new URL(req.url).searchParams.get("clientId");
  if (!Number.isInteger(id) || id <= 0 || !validClientId(clientId)) return null;
  return { id, where: and(eq(scans.id, id), eq(scans.clientId, clientId)) };
}
const bad = () => NextResponse.json({ error: "Invalid scan id or clientId." }, { status: 400 });
const missing = () => NextResponse.json({ error: "That scan no longer exists." }, { status: 404 });
const failed = (err: unknown) => {
  console.error("scan route failed", err);
  return NextResponse.json({ error: "Scan history is unavailable right now." }, { status: 500 });
};

/** Re-opens a saved scan: the stored text is re-run through the current model. */
export async function GET(req: Request, { params }: Ctx) {
  if (!db) return NextResponse.json({ error: "Scan history is unavailable until a database is configured." }, { status: 503 });
  const q = parse(req, (await params).id);
  if (!q) return bad();
  try {
    const [row] = await db.select().from(scans).where(q.where).limit(1);
    if (!row) return missing();
    return NextResponse.json({ id: row.id, source: row.source, feedback: row.feedback, result: analyze(row.text) });
  } catch (err) {
    return failed(err);
  }
}

/** Stores the user's own verdict ("scam" | "legit" | null) as a label for future retraining. */
export async function PATCH(req: Request, { params }: Ctx) {
  if (!db) return NextResponse.json({ error: "Scan history is unavailable until a database is configured." }, { status: 503 });
  const q = parse(req, (await params).id);
  if (!q) return bad();
  const body = (await req.json().catch(() => null)) as { feedback?: unknown } | null;
  const feedback = body?.feedback;
  if (feedback !== "scam" && feedback !== "legit" && feedback !== null) {
    return NextResponse.json({ error: "feedback must be \"scam\", \"legit\" or null." }, { status: 400 });
  }
  try {
    const rows = await db.update(scans).set({ feedback }).where(q.where).returning({ id: scans.id });
    return rows.length ? NextResponse.json({ id: q.id, feedback }) : missing();
  } catch (err) {
    return failed(err);
  }
}

export async function DELETE(req: Request, { params }: Ctx) {
  if (!db) return NextResponse.json({ error: "Scan history is unavailable until a database is configured." }, { status: 503 });
  const q = parse(req, (await params).id);
  if (!q) return bad();
  try {
    const rows = await db.delete(scans).where(q.where).returning({ id: scans.id });
    return rows.length ? NextResponse.json({ id: q.id }) : missing();
  } catch (err) {
    return failed(err);
  }
}
