"use client";

import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore, type CSSProperties, type ReactNode } from "react";
import type { Analysis, PhraseSpan, RuleItem } from "@/lib/verihire/explain";
import type { Band } from "@/lib/verihire/model";
import { analyzeInBrowser } from "@/lib/verihire/browser";
import { SAMPLES } from "@/lib/verihire/samples";
import { BAND_META, RiskGauge } from "./RiskGauge";

type Tab = "text" | "screenshot";
type Busy = null | "ocr" | "analyzing" | "opening";
type Feedback = "scam" | "legit" | null;

interface HistoryRow {
  id: string;
  title: string;
  score: number;
  band: Band;
  source: string;
  feedback: Feedback;
  createdAt: string;
  text: string;
}

interface Outcome {
  analysis: Analysis;
  id: string | null;
  saved: boolean;
  source: string;
  feedback: Feedback;
  elapsedMs: number | null;
  ocr?: { confidence: number; ms: number };
  sample?: boolean;
}

const HISTORY_KEY = "verihire.history";
const TABS: { id: Tab; label: string }[] = [
  { id: "text", label: "Paste text" },
  { id: "screenshot", label: "Screenshot" },
];
const SOURCE_LABEL: Record<string, string> = { text: "Pasted text", screenshot: "Screenshot" };

function getStorageSnapshot(): boolean {
  try {
    localStorage.getItem(HISTORY_KEY);
    return true;
  } catch {
    return false;
  }
}

function isHistoryRow(value: unknown): value is HistoryRow {
  if (!value || typeof value !== "object") return false;
  const row = value as Partial<HistoryRow>;
  return (
    typeof row.id === "string" &&
    typeof row.title === "string" &&
    typeof row.score === "number" &&
    (row.band === "low" || row.band === "caution" || row.band === "high") &&
    typeof row.source === "string" &&
    (row.feedback === null || row.feedback === "scam" || row.feedback === "legit") &&
    typeof row.createdAt === "string" &&
    typeof row.text === "string"
  );
}

function readHistory(): HistoryRow[] {
  const raw = localStorage.getItem(HISTORY_KEY);
  if (!raw) return [];
  return parseHistory(raw);
}

function parseHistory(raw: string): HistoryRow[] {
  if (!raw) return [];
  const parsed: unknown = JSON.parse(raw);
  if (!Array.isArray(parsed) || !parsed.every(isHistoryRow)) throw new Error("Saved scan history is invalid.");
  return parsed.slice(0, 25);
}

function saveHistory(rows: HistoryRow[]): void {
  localStorage.setItem(HISTORY_KEY, JSON.stringify(rows));
  historyListeners.forEach((listener) => listener());
}

function getHistorySnapshot(): string | null {
  try {
    return localStorage.getItem(HISTORY_KEY) ?? "";
  } catch {
    return null;
  }
}

const historyListeners = new Set<() => void>();
const subscribeHistory = (listener: () => void) => {
  historyListeners.add(listener);
  return () => historyListeners.delete(listener);
};
const subscribeStorage = () => () => {};

function newId(): string {
  return typeof crypto.randomUUID === "function" ? crypto.randomUUID() : `${Date.now()}-${Math.random().toString(36).slice(2)}`;
}

function titleOf(text: string): string {
  const line = text.split("\n").find((value) => value.trim().length > 0) ?? "Untitled posting";
  const title = line.trim().replace(/\s+/g, " ");
  return title.length > 96 ? `${title.slice(0, 95)}…` : title;
}

async function recognizeScreenshot(file: File): Promise<{ text: string; confidence: number }> {
  const { createWorker } = await import("tesseract.js");
  const worker = await createWorker("eng");
  try {
    const { data } = await worker.recognize(file);
    return {
      text: data.text.replace(/[ \t]+\n/g, "\n").replace(/\n{3,}/g, "\n\n").trim(),
      confidence: Math.round(data.confidence),
    };
  } finally {
    await worker.terminate();
  }
}

const signed = (v: number) => `${v > 0 ? "+" : v < 0 ? "\u2212" : ""}${Math.abs(v).toFixed(1)}`;

function ago(iso: string): string {
  const mins = Math.round((Date.now() - new Date(iso).getTime()) / 60000);
  if (mins < 1) return "just now";
  if (mins < 60) return `${mins} min ago`;
  if (mins < 1440) return `${Math.round(mins / 60)} h ago`;
  return new Date(iso).toLocaleDateString(undefined, { day: "numeric", month: "short" });
}

function Panel({ title, caption, children, className = "" }: { title?: string; caption?: string; children: ReactNode; className?: string }) {
  return (
    <section className={`glass p-5 sm:p-6 ${className}`}>
      {title && <h2 className="font-display text-lg font-semibold tracking-tight">{title}</h2>}
      {caption && <p className="mt-1 text-sm text-muted">{caption}</p>}
      {children}
    </section>
  );
}

function Highlighted({ text, spans }: { text: string; spans: PhraseSpan[] }) {
  const parts: ReactNode[] = [];
  let pos = 0;
  [...spans]
    .sort((a, b) => a.s - b.s)
    .forEach((sp, i) => {
      if (sp.s < pos) return;
      if (sp.s > pos) parts.push(text.slice(pos, sp.s));
      parts.push(
        <mark key={i} className="hl" data-level={sp.intensity >= 0.6 ? "red" : "amber"} style={{ "--i": sp.intensity } as CSSProperties} title={`${signed(sp.pts)} points`}>
          {text.slice(sp.s, sp.e)}
        </mark>,
      );
      pos = sp.e;
    });
  if (pos < text.length) parts.push(text.slice(pos));
  return <p className="whitespace-pre-wrap text-[0.9375rem] leading-7 [overflow-wrap:anywhere]">{parts}</p>;
}

function RuleRow({ rule }: { rule: RuleItem }) {
  const risky = rule.pts > 0;
  return (
    <li className="flex items-start gap-3 py-3">
      <span
        aria-hidden="true"
        className={`mt-0.5 grid size-6 shrink-0 place-items-center rounded-full text-xs font-bold ${risky ? "bg-risk/15 text-risk" : "bg-safe/15 text-safe"}`}
      >
        {risky ? "!" : "\u2713"}
      </span>
      <div className="min-w-0 flex-1">
        <p className="text-sm leading-snug">{rule.label}</p>
        {rule.evidence.length > 0 && (
          <p className="mt-1.5 flex flex-wrap gap-1.5">
            {rule.evidence.map((e) => (
              <span key={e} className="rounded-md bg-white/[0.06] px-1.5 py-0.5 font-mono text-xs text-muted [overflow-wrap:anywhere]">
                {e}
              </span>
            ))}
          </p>
        )}
      </div>
      <span className={`shrink-0 font-mono text-sm font-medium tabular-nums ${risky ? "text-risk" : "text-safe"}`}>
        <span className="sr-only">{risky ? "raised the score by" : "lowered the score by"} </span>
        {signed(rule.pts)}
      </span>
    </li>
  );
}

function Chips({ label, items }: { label: string; items: string[] }) {
  return (
    <div className="min-w-0">
      <dt className="eyebrow">{label}</dt>
      <dd className="mt-2 flex flex-wrap gap-1.5">
        {items.length ? (
          items.map((it) => (
            <span key={it} className="rounded-md border border-line bg-white/[0.04] px-2 py-1 font-mono text-xs [overflow-wrap:anywhere]">
              {it}
            </span>
          ))
        ) : (
          <span className="text-sm text-muted">None found</span>
        )}
      </dd>
    </div>
  );
}

function Meter({ label, sub, p }: { label: string; sub: string; p: number }) {
  return (
    <div>
      <div className="flex items-baseline justify-between gap-3">
        <span className="text-sm font-medium">{label}</span>
        <span className="font-mono text-sm tabular-nums">{(p * 100).toFixed(1)}%</span>
      </div>
      <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-white/10" aria-hidden="true">
        <div className="h-full rounded-full bg-uv transition-[width] duration-700" style={{ width: `${Math.max(1.5, p * 100)}%` }} />
      </div>
      <p className="mt-1.5 text-xs text-muted">{sub}</p>
    </div>
  );
}

export function Scanner() {
  const [tab, setTab] = useState<Tab>("text");
  const [text, setText] = useState("");
  const [busy, setBusy] = useState<Busy>(null);
  const [error, setError] = useState<string | null>(null);
  const [outcome, setOutcome] = useState<Outcome | null>(null);
  const storageAvailable = useSyncExternalStore(subscribeStorage, getStorageSnapshot, () => false);
  const historySnapshot = useSyncExternalStore(subscribeHistory, getHistorySnapshot, () => null);
  const historyState = useMemo(() => {
    if (historySnapshot === null) return { rows: null, error: null };
    try {
      return { rows: parseHistory(historySnapshot), error: null };
    } catch {
      return { rows: null, error: "Your scan history couldn't be loaded. New scans still work." };
    }
  }, [historySnapshot]);
  const history = historyState.rows;
  const [historyWriteError, setHistoryWriteError] = useState<string | null>(null);
  const historyError = historyWriteError ?? historyState.error;
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const resultRef = useRef<HTMLDivElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const previewRef = useRef<string | null>(null);

  const reveal = () => {
    requestAnimationFrame(() => {
      const el = resultRef.current;
      if (!el) return;
      if (el.getBoundingClientRect().top > window.innerHeight * 0.6 || el.getBoundingClientRect().top < 0) {
        const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        el.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
      }
    });
  };

  const analyze = useCallback(
    async (input: string, source: "text" | "screenshot", opts: { sample?: boolean; ocr?: Outcome["ocr"] } = {}) => {
      setBusy("analyzing");
      setError(null);
      const started = performance.now();
      try {
        const analysis = await analyzeInBrowser(input);
        let id: string | null = null;
        let saved = false;
        if (!opts.sample && storageAvailable) {
          const row: HistoryRow = {
            id: newId(),
            title: titleOf(analysis.text),
            score: analysis.score,
            band: analysis.band,
            source,
            feedback: null,
            createdAt: new Date().toISOString(),
            text: analysis.text,
          };
          try {
            const rows = [row, ...readHistory()].slice(0, 25);
            saveHistory(rows);
            setHistoryWriteError(null);
            id = row.id;
            saved = true;
          } catch {
            setHistoryWriteError("This scan is ready, but couldn't be saved in this browser.");
          }
        }
        setOutcome({
          analysis,
          id,
          saved,
          source,
          feedback: null,
          elapsedMs: Math.round(performance.now() - started),
          ocr: opts.ocr,
          sample: opts.sample,
        });
        reveal();
      } catch (err) {
        setError(err instanceof Error ? err.message : "The scan could not be completed.");
      } finally {
        setBusy(null);
      }
    },
    [storageAvailable],
  );

  const pickFile = (f: File | undefined | null) => {
    if (!f) return;
    if (!["image/png", "image/jpeg", "image/webp"].includes(f.type)) {
      setError("Only PNG, JPEG or WebP screenshots can be read.");
      return;
    }
    if (f.size > 8 * 1024 * 1024) {
      setError("That image is larger than 8 MB. Crop it to the posting and try again.");
      return;
    }
    if (previewRef.current) URL.revokeObjectURL(previewRef.current);
    const url = URL.createObjectURL(f);
    previewRef.current = url;
    setPreview(url);
    setError(null);
    setFile(f);
  };

  useEffect(() => () => {
    if (previewRef.current) URL.revokeObjectURL(previewRef.current);
  }, []);

  useEffect(() => {
    if (tab !== "screenshot") return;
    const onPaste = (e: ClipboardEvent) => {
      const img = Array.from(e.clipboardData?.files ?? []).find((f) => f.type.startsWith("image/"));
      if (img) {
        e.preventDefault();
        pickFile(img);
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [tab]);

  const runOcr = async () => {
    if (!file) return;
    setBusy("ocr");
    setError(null);
    const started = performance.now();
    try {
      const result = await recognizeScreenshot(file);
      if (result.text.replace(/\s/g, "").length < 40) {
        setError("Hardly any text could be read from that image. Try a sharper or larger screenshot, or paste the text instead.");
        return;
      }
      setText(result.text);
      await analyze(result.text, "screenshot", {
        ocr: { confidence: result.confidence, ms: Math.round(performance.now() - started) },
      });
    } catch (err) {
      setError(err instanceof Error ? `Screenshot OCR failed: ${err.message}` : "The screenshot could not be read.");
    } finally {
      setBusy(null);
    }
  };

  const openScan = async (id: string) => {
    if (!storageAvailable) return;
    setBusy("opening");
    setError(null);
    try {
      const row = readHistory().find((scan) => scan.id === id);
      if (!row) {
        setError("That scan is no longer in this browser's history.");
        return;
      }
      const analysis = await analyzeInBrowser(row.text);
      setOutcome({ analysis, id: row.id, saved: true, source: row.source, feedback: row.feedback, elapsedMs: null });
      setText(row.text);
      setTab("text");
      reveal();
    } catch (err) {
      setError(err instanceof Error ? err.message : "That scan couldn't be opened.");
    } finally {
      setBusy(null);
    }
  };

  const deleteScan = async (id: string) => {
    if (!storageAvailable) return;
    try {
      const rows = readHistory().filter((row) => row.id !== id);
      saveHistory(rows);
      setHistoryWriteError(null);
      setOutcome((o) => (o && o.id === id ? { ...o, id: null, saved: false } : o));
    } catch {
      setHistoryWriteError("That scan couldn't be deleted. Please try again.");
    }
  };

  const sendFeedback = async (value: Exclude<Feedback, null>) => {
    if (!outcome?.id || !storageAvailable) return;
    const next: Feedback = outcome.feedback === value ? null : value;
    const id = outcome.id;
    try {
      const rows = readHistory().map((row) => (row.id === id ? { ...row, feedback: next } : row));
      saveHistory(rows);
      setHistoryWriteError(null);
      setOutcome((o) => (o && o.id === id ? { ...o, feedback: next } : o));
    } catch {
      setError("Your feedback couldn't be saved. Please try again.");
    }
  };

  const trimmed = text.trim().length;
  const canScan = trimmed >= 40 && !busy;
  const a = outcome?.analysis;
  const flags = a?.rules.filter((r) => r.pts >= 0.5) ?? [];
  const reassuring = a?.rules.filter((r) => r.pts <= -0.5).reverse() ?? [];
  const neutral = a?.rules.filter((r) => Math.abs(r.pts) < 0.5) ?? [];
  const primaryBtn =
    "inline-flex min-h-12 items-center justify-center gap-2 rounded-xl bg-uv px-5 font-semibold text-ink transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-45";

  return (
    <div className="grid items-start gap-6 lg:grid-cols-[minmax(0,5fr)_minmax(0,6fr)]">
      {/* ------------------------------------------------ input column */}
      <div className="grid min-w-0 gap-6">
        <Panel>
          <div role="tablist" aria-label="Input type" className="grid grid-cols-2 gap-1 rounded-xl bg-black/30 p-1">
            {TABS.map((t) => (
              <button
                key={t.id}
                role="tab"
                id={`tab-${t.id}`}
                aria-selected={tab === t.id}
                aria-controls={`panel-${t.id}`}
                onClick={() => setTab(t.id)}
                className={`min-h-11 rounded-lg px-2 text-sm font-medium transition-colors ${tab === t.id ? "bg-white/10 text-fg shadow-[inset_0_1px_0_rgba(255,255,255,0.08)]" : "text-muted hover:text-fg"}`}
              >
                {t.label}
              </button>
            ))}
          </div>

          {tab === "text" && (
            <div role="tabpanel" id="panel-text" aria-labelledby="tab-text" className="mt-5">
              <label htmlFor="posting" className="text-sm font-medium">
                Job description, email or WhatsApp forward
              </label>
              <textarea
                id="posting"
                value={text}
                onChange={(e) => setText(e.target.value)}
                onKeyDown={(e) => {
                  if ((e.metaKey || e.ctrlKey) && e.key === "Enter" && canScan) void analyze(text, "text");
                }}
                maxLength={20000}
                rows={11}
                placeholder="Paste the full posting here, including contact details and any links."
                className="mt-2 block w-full resize-y rounded-xl border border-line bg-black/30 p-4 text-sm leading-relaxed placeholder:text-muted/70"
              />
              <div className="mt-2 flex items-center justify-between gap-3 text-xs text-muted">
                <span>{trimmed > 0 && trimmed < 40 ? "Add a little more text so there is something to judge." : "Your text stays in this browser."}</span>
                <span className="font-mono tabular-nums">{text.length.toLocaleString()} / 20,000</span>
              </div>
              <button type="button" className={`${primaryBtn} mt-4 w-full`} disabled={!canScan} onClick={() => void analyze(text, "text")}>
                {busy === "analyzing" ? "Scanning…" : "Scan posting"}
              </button>
            </div>
          )}

          {tab === "screenshot" && (
            <div role="tabpanel" id="panel-screenshot" aria-labelledby="tab-screenshot" className="mt-5">
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragging(true);
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragging(false);
                  pickFile(e.dataTransfer.files[0]);
                }}
                className={`rounded-xl border border-dashed p-5 text-center transition-colors ${dragging ? "border-uv bg-uv/10" : "border-white/20 bg-black/25"}`}
              >
                {preview ? (
                  // eslint-disable-next-line @next/next/no-img-element
                  <img src={preview} alt="Screenshot selected for scanning" className="mx-auto max-h-56 rounded-lg border border-line object-contain" />
                ) : (
                  <p className="py-6 text-sm text-muted">Drop a screenshot here, paste one from your clipboard, or choose a file.</p>
                )}
                <input ref={fileRef} type="file" accept="image/png,image/jpeg,image/webp" className="peer sr-only" id="shot" onChange={(e) => pickFile(e.target.files?.[0])} />
                <label
                  htmlFor="shot"
                  className="mt-4 inline-flex min-h-11 cursor-pointer items-center rounded-lg border border-line bg-white/5 px-4 text-sm font-medium hover:bg-white/10 peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2 peer-focus-visible:outline-uv"
                >
                  {file ? "Choose a different image" : "Choose image"}
                </label>
                {file && <p className="mt-2 font-mono text-xs text-muted [overflow-wrap:anywhere]">{file.name}</p>}
              </div>
              <p className="mt-2 text-xs text-muted">PNG, JPEG or WebP up to 8 MB. OCR and scoring run in this browser; the image is not uploaded.</p>
              <button type="button" className={`${primaryBtn} mt-4 w-full`} disabled={!file || !!busy} onClick={() => void runOcr()}>
                {busy === "ocr" ? "Reading screenshot…" : busy === "analyzing" ? "Scanning…" : "Read and scan screenshot"}
              </button>
            </div>
          )}

          {error && (
            <p role="alert" className="mt-4 rounded-xl border border-risk/40 bg-risk/10 px-4 py-3 text-sm text-[#ffd0d0]">
              {error}
            </p>
          )}

          <div className="mt-6 border-t border-line pt-5">
            <p className="eyebrow">Or try a sample</p>
            <div className="mt-3 grid gap-2 sm:grid-cols-3 lg:grid-cols-1 xl:grid-cols-3">
              {SAMPLES.map((s) => (
                <button
                  key={s.id}
                  type="button"
                  disabled={!!busy}
                  onClick={() => {
                    setTab("text");
                    setText(s.text);
                    void analyze(s.text, "text", { sample: true });
                  }}
                  className="min-h-14 rounded-xl border border-line bg-white/[0.04] px-3.5 py-2.5 text-left transition-colors hover:border-white/25 hover:bg-white/[0.08] disabled:opacity-50"
                >
                  <span className="block text-sm font-medium">{s.label}</span>
                  <span className="mt-0.5 block text-xs leading-snug text-muted">{s.hint}</span>
                </button>
              ))}
            </div>
          </div>
        </Panel>

        <Panel title="Your recent scans" caption="Saved in this browser only. Scans are never uploaded; samples are not saved.">
          {historyError && <p className="mt-4 rounded-xl border border-warn/40 bg-warn/10 px-4 py-3 text-sm text-[#ffe2b3]">{historyError}</p>}
          {!storageAvailable && <p className="mt-4 text-sm text-muted">History is off because this browser blocks local storage.</p>}
          {storageAvailable && !historyError && history === null && <p className="mt-4 text-sm text-muted">Loading…</p>}
          {history && history.length === 0 && <p className="mt-4 text-sm text-muted">Nothing yet. Postings you scan will be listed here so you can reopen them.</p>}
          {history && history.length > 0 && (
            <ul className="mt-3 divide-y divide-white/[0.07]">
              {history.map((row) => (
                <li key={row.id} className="flex items-center gap-1">
                  <button
                    type="button"
                    onClick={() => void openScan(row.id)}
                    disabled={!!busy}
                    className="flex min-h-14 min-w-0 flex-1 items-center gap-3 rounded-lg py-2 pr-2 text-left hover:bg-white/[0.04] disabled:opacity-60"
                  >
                    <span className={`w-10 shrink-0 text-center font-mono text-base font-semibold tabular-nums ${BAND_META[row.band]?.text ?? ""}`}>{Math.round(row.score)}</span>
                    <span className="min-w-0 flex-1">
                      <span className="block truncate text-sm">{row.title}</span>
                      <span className="block text-xs text-muted">
                        {SOURCE_LABEL[row.source] ?? row.source} · {ago(row.createdAt)}
                        {row.feedback ? ` · you marked it ${row.feedback === "scam" ? "a scam" : "legitimate"}` : ""}
                      </span>
                    </span>
                  </button>
                  <button
                    type="button"
                    onClick={() => void deleteScan(row.id)}
                    aria-label={`Delete scan: ${row.title}`}
                    className="grid size-11 shrink-0 place-items-center rounded-lg text-muted hover:bg-white/[0.06] hover:text-fg"
                  >
                    <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" aria-hidden="true">
                      <path d="M3 4.5h10M6.5 4.5V3h3v1.5M4.5 4.5l.6 8.5h5.8l.6-8.5" />
                    </svg>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </Panel>
      </div>

      {/* ------------------------------------------------ result column */}
      <div ref={resultRef} className="grid min-w-0 scroll-mt-4 gap-6" aria-busy={!!busy}>
        {busy && (
          <div className="h-1 overflow-hidden rounded-full bg-white/10" role="status">
            <div className="sweep h-full w-1/3 rounded-full bg-uv" />
            <span className="sr-only">{busy === "ocr" ? "Reading screenshot" : "Scanning posting"}</span>
          </div>
        )}

        {!a && (
          <Panel className="text-center">
            <div className="mx-auto max-w-[280px] opacity-60">
              <svg viewBox="0 0 220 128" className="block w-full" aria-hidden="true">
                <path d="M 20 112 A 90 90 0 0 1 200 112" fill="none" stroke="rgba(255,255,255,0.14)" strokeWidth="14" strokeDasharray="3 5" />
              </svg>
            </div>
            <h2 className="mt-2 font-display text-xl font-semibold tracking-tight">The verdict appears here</h2>
            <p className="mx-auto mt-2 max-w-md text-sm leading-relaxed text-muted">
              You get a 0–100 risk score, the phrases that raised it highlighted in the text, and a checklist of the red flags that were found. Scan a posting or pick a sample to
              see it.
            </p>
          </Panel>
        )}

        {a && outcome && (
          <>
            <Panel key={`v-${a.score}-${a.text.length}`} className="rise">
              <div className="grid items-center gap-6 sm:grid-cols-[minmax(0,240px)_minmax(0,1fr)]">
                <RiskGauge score={a.score} band={a.band} />
                <div className="min-w-0">
                  <p className="eyebrow">Fraud risk score</p>
                  <p className={`mt-1 font-display text-3xl font-semibold tracking-tight ${BAND_META[a.band].text}`}>{BAND_META[a.band].label}</p>
                  <p className="mt-2 text-sm leading-relaxed">{BAND_META[a.band].advice}</p>
                </div>
              </div>
              <div className="mt-6 grid gap-5 border-t border-line pt-5 sm:grid-cols-2">
                <Meter label="Branch A · language" sub="How scam-like the wording reads" p={a.pText} />
                <Meter label="Branch B · structure" sub="15 forensic checks on contacts, money and detail" p={a.pMeta} />
              </div>
              <p className="mt-5 rounded-lg bg-black/30 px-3 py-2.5 font-mono text-xs leading-relaxed text-muted [overflow-wrap:anywhere]">
                100 × (0.65 × {a.pText.toFixed(3)} + 0.35 × {a.pMeta.toFixed(3)}) = <span className="text-fg">{a.score.toFixed(1)}</span>
              </p>
              <dl className="mt-4 grid grid-cols-3 gap-3 text-center">
                {[
                  ["Starting point", a.baseline.toFixed(1)],
                  ["Wording", signed(a.textPts)],
                  ["Structure", signed(a.metaPts)],
                ].map(([k, v]) => (
                  <div key={k} className="rounded-lg border border-line px-2 py-2.5">
                    <dd className="font-mono text-base font-medium tabular-nums">{v}</dd>
                    <dt className="mt-0.5 text-xs text-muted">{k}</dt>
                  </div>
                ))}
              </dl>
              <p className="mt-2 text-xs text-muted">The starting point is the score before any evidence is read; wording and structure then move it up or down.</p>
            </Panel>

            <Panel title="Why this score" caption="Each check shows how many points it moved the score (exact Shapley values from Branch B).">
              {flags.length > 0 ? (
                <>
                  <h3 className="eyebrow mt-5">Red flags</h3>
                  <ul className="divide-y divide-white/[0.07]">{flags.map((r) => <RuleRow key={r.key} rule={r} />)}</ul>
                </>
              ) : (
                <p className="mt-4 text-sm text-muted">None of the structural checks raised the score.</p>
              )}
              {reassuring.length > 0 && (
                <>
                  <h3 className="eyebrow mt-4">Reassuring signs</h3>
                  <ul className="divide-y divide-white/[0.07]">{reassuring.map((r) => <RuleRow key={r.key} rule={r} />)}</ul>
                </>
              )}
              {neutral.length > 0 && (
                <details className="mt-3 text-sm">
                  <summary className="cursor-pointer py-2 text-muted hover:text-fg">
                    {neutral.length} check{neutral.length > 1 ? "s" : ""} with little effect
                  </summary>
                  <ul className="mt-1 grid gap-1.5 text-muted">
                    {neutral.map((r) => (
                      <li key={r.key} className="flex justify-between gap-3">
                        <span className="min-w-0">{r.label}</span>
                        <span className="shrink-0 font-mono tabular-nums">{signed(r.pts)}</span>
                      </li>
                    ))}
                  </ul>
                </details>
              )}
            </Panel>

            <Panel title="Evidence in the text" caption="Phrases the language model weighed towards fraud. Hover or long-press a highlight for its points.">
              <div className="mt-3 flex flex-wrap gap-x-5 gap-y-1 text-xs text-muted">
                <span className="flex items-center gap-2">
                  <mark className="hl" data-level="red" style={{ "--i": 1 } as CSSProperties}>red</mark> raised the score strongly
                </span>
                <span className="flex items-center gap-2">
                  <mark className="hl" data-level="amber" style={{ "--i": 0.45 } as CSSProperties}>amber</mark> raised it somewhat
                </span>
              </div>
              <div className="mt-4 max-h-[30rem] overflow-y-auto rounded-xl border border-line bg-black/30 p-4" tabIndex={0} aria-label="Posting text with suspicious phrases highlighted">
                <Highlighted text={a.text} spans={a.spans} />
              </div>
              {a.spans.length === 0 && <p className="mt-3 text-sm text-muted">No phrase in this text pushed the score up noticeably.</p>}
              {a.truncated && (
                <p className="mt-3 text-xs text-muted">This posting is long: the language model read the first 768 tokens. The structural checks cover the whole text.</p>
              )}
              <div className="mt-5 grid gap-5 sm:grid-cols-2">
                <div className="min-w-0">
                  <h3 className="eyebrow">Raised the score</h3>
                  <ul className="mt-2 grid gap-1.5 text-sm">
                    {a.riskPhrases.length === 0 && <li className="text-muted">Nothing notable</li>}
                    {a.riskPhrases.map((p, i) => (
                      <li key={i} className="flex items-baseline justify-between gap-3">
                        <span className="min-w-0 [overflow-wrap:anywhere]">“{p.phrase}”</span>
                        <span className="shrink-0 font-mono text-risk tabular-nums">{signed(p.pts)}</span>
                      </li>
                    ))}
                  </ul>
                </div>
                <div className="min-w-0">
                  <h3 className="eyebrow">Lowered the score</h3>
                  <ul className="mt-2 grid gap-1.5 text-sm">
                    {a.safePhrases.length === 0 && <li className="text-muted">Nothing notable</li>}
                    {a.safePhrases.map((p, i) => (
                      <li key={i} className="flex items-baseline justify-between gap-3">
                        <span className="min-w-0 [overflow-wrap:anywhere]">“{p.phrase}”</span>
                        <span className="shrink-0 font-mono text-safe tabular-nums">{signed(p.pts)}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            </Panel>

            <Panel title="Extracted signals" caption="Structured details pulled out of the text during preprocessing.">
              <dl className="mt-5 grid gap-5 sm:grid-cols-2">
                <Chips label="Links" items={a.signals.urls} />
                <Chips label="Email domains" items={a.signals.emailDomains} />
                <Chips label="Phone numbers" items={a.signals.phones} />
                <Chips label="Pay figures" items={a.signals.salaries} />
                <Chips label="Urgency phrases" items={a.signals.urgency} />
                <Chips label="Messaging apps" items={a.signals.messaging} />
              </dl>
            </Panel>

            <Panel title="Pipeline trace" caption="Measured timings for this scan.">
              <ol className="mt-4 grid gap-2 sm:grid-cols-5">
                {[
                  ["Input", outcome.ocr ? `Screenshot · OCR ${outcome.ocr.ms.toLocaleString()} ms, ${outcome.ocr.confidence}% confidence` : (SOURCE_LABEL[outcome.source] ?? outcome.source)],
                  ["Preprocess", `${a.timings.preprocess} ms · ${a.wordCount.toLocaleString()} words`],
                  ["Dual branch", `A ${a.timings.text} ms · B ${a.timings.meta} ms`],
                  ["Fuse + explain", `${a.timings.explain} ms`],
                  ["Verdict", outcome.elapsedMs !== null ? `${outcome.elapsedMs.toLocaleString()} ms total` : "Reopened from history"],
                ].map(([k, v], i) => (
                  <li key={k} className="rounded-lg border border-line bg-black/20 px-3 py-2.5">
                    <p className="font-mono text-[0.6875rem] text-uv">0{i + 1}</p>
                    <p className="text-sm font-medium">{k}</p>
                    <p className="mt-0.5 font-mono text-xs leading-snug text-muted">{v}</p>
                  </li>
                ))}
              </ol>
              <p className="mt-3 font-mono text-xs text-muted">model {a.model.version}</p>
            </Panel>

            {outcome.id !== null && (
              <Panel title="Did you find out the truth?" caption="Your answer is saved with this scan in this browser.">
                <div className="mt-4 flex flex-wrap gap-2">
                  {(
                    [
                      ["scam", "It was a scam"],
                      ["legit", "It was legitimate"],
                    ] as const
                  ).map(([value, label]) => (
                    <button
                      key={value}
                      type="button"
                      aria-pressed={outcome.feedback === value}
                      onClick={() => void sendFeedback(value)}
                      className={`min-h-11 rounded-xl border px-4 text-sm font-medium transition-colors ${outcome.feedback === value ? "border-uv bg-uv/20 text-fg" : "border-line bg-white/[0.04] hover:bg-white/[0.08]"}`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
                {outcome.feedback && <p className="mt-3 text-sm text-muted">Saved. Press the same button again to undo.</p>}
              </Panel>
            )}
            {outcome.id === null && !outcome.sample && storageAvailable && !outcome.saved && (
              <p className="px-1 text-sm text-muted">This scan isn’t in your history.</p>
            )}
          </>
        )}
      </div>
    </div>
  );
}
