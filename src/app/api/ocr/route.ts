import { NextResponse } from "next/server";
import type { Worker } from "tesseract.js";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 60;

const MAX_BYTES = 8 * 1024 * 1024;

// One Tesseract worker is kept warm and jobs are queued through it one at a time.
let workerPromise: Promise<Worker> | null = null;
let queue: Promise<unknown> = Promise.resolve();

async function getWorker(): Promise<Worker> {
  if (!workerPromise) {
    workerPromise = (async () => {
      const { createWorker } = await import("tesseract.js");
      return createWorker("eng", 1, { gzip: true });
    })();
    workerPromise.catch(() => {
      workerPromise = null;
    });
  }
  return workerPromise;
}

async function resetWorker() {
  const stale = workerPromise;
  workerPromise = null;
  try {
    await (await stale)?.terminate();
  } catch {
    /* already gone */
  }
}

function sniff(b: Buffer): "png" | "jpeg" | "webp" | null {
  if (b.length > 8 && b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47) return "png";
  if (b.length > 3 && b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff) return "jpeg";
  if (b.length > 12 && b.toString("ascii", 0, 4) === "RIFF" && b.toString("ascii", 8, 12) === "WEBP") return "webp";
  return null;
}

function withTimeout<T>(p: Promise<T>, ms: number): Promise<T> {
  return new Promise((resolve, reject) => {
    const t = setTimeout(() => reject(new Error("OCR timed out")), ms);
    p.then(
      (v) => { clearTimeout(t); resolve(v); },
      (e) => { clearTimeout(t); reject(e); },
    );
  });
}

export async function POST(req: Request) {
  let file: FormDataEntryValue | null = null;
  try {
    file = (await req.formData()).get("image");
  } catch {
    return NextResponse.json({ error: "Upload the screenshot as form data in an \"image\" field." }, { status: 400 });
  }
  if (!(file instanceof File)) return NextResponse.json({ error: "No screenshot was attached." }, { status: 400 });
  if (file.size > MAX_BYTES) return NextResponse.json({ error: "That image is larger than 8 MB. Crop it to the posting and try again." }, { status: 413 });

  const buffer = Buffer.from(await file.arrayBuffer());
  if (!sniff(buffer)) return NextResponse.json({ error: "Only PNG, JPEG or WebP screenshots can be read." }, { status: 415 });

  const started = performance.now();
  const job = queue.then(async () => {
    const worker = await getWorker();
    return withTimeout(worker.recognize(buffer), 45_000);
  });
  queue = job.catch(() => undefined);

  try {
    const { data } = await job;
    const text = data.text.replace(/[ \t]+\n/g, "\n").replace(/\n{3,}/g, "\n\n").trim();
    if (text.replace(/\s/g, "").length < 40) {
      return NextResponse.json(
        { error: "Hardly any text could be read from that image. Try a sharper or larger screenshot, or paste the text instead." },
        { status: 422 },
      );
    }
    return NextResponse.json({ text, confidence: Math.round(data.confidence), ms: Math.round(performance.now() - started) });
  } catch (err) {
    console.error("ocr failed", err);
    await resetWorker();
    return NextResponse.json({ error: "The screenshot could not be read. Try another image or paste the text instead." }, { status: 500 });
  }
}
