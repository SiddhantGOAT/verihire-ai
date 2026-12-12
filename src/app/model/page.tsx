import fs from "node:fs";
import path from "node:path";
import type { Metadata } from "next";
import type { ReactNode } from "react";

export const metadata: Metadata = { title: "Model card" };

interface Op { tp: number; fp: number; fn: number; tn: number; precision: number; recall: number; f1: number }
interface M { n: number; fraud: number; flag: Op; high: Op; prAuc: number; curve?: [number, number][] }
type Variants = { text: M; meta: M; fusion: M };
interface Count { n: number; fraud: number }
interface Metrics {
  version: string;
  trainedAt: string;
  trainSeconds: number;
  hyper: { indianWeight: number; textVocab: number; trees: number; l2: number; meta: { depth: number; lr: number } };
  data: { emscad: { rows: number; afterDedup: number; train: Count; val: Count; test: Count }; indian: { rows: number; train: Count; val: Count; test: Count } };
  shipped: { emscad: Variants; indian: Variants };
  ablation: { name: string; training: string; emscad: M; indian: M }[];
  featureImportance: { key: string; meanAbsShap: number }[];
  topTerms: { fraud: { term: string; w: number }[]; legit: { term: string; w: number }[] };
}

const FEATURE_NAME: Record<string, string> = {
  free_email: "Free personal email as contact",
  messaging_contact: "WhatsApp / Telegram contact",
  short_url: "Shortened or form link",
  no_company_site: "No company site or corporate email",
  upfront_fee: "Upfront fee or deposit",
  unrealistic_pay: "Easy-money pay claims",
  urgency_count: "Urgency phrases",
  caps_ratio: "Share of ALL-CAPS words",
  exclaim_density: "Exclamation marks",
  length_words: "Posting length",
  has_company_profile: "Company profile present",
  interview_mention: "Interview or selection step",
  sensitive_data: "Asks for bank or ID details",
  guarantee_claims: "Guarantee claims",
  role_detail: "Role detail",
};

const f2 = (v: number) => v.toFixed(2);
const n = (v: number) => v.toLocaleString("en-US");

function Card({ title, children, className = "" }: { title?: string; children: ReactNode; className?: string }) {
  return (
    <section className={`glass min-w-0 p-5 sm:p-6 ${className}`}>
      {title && <h2 className="font-display text-lg font-semibold tracking-tight">{title}</h2>}
      {children}
    </section>
  );
}

function ResultTable({ m }: { m: M }) {
  const rows: [string, Op][] = [
    ["Caution or higher (score ≥ 31)", m.flag],
    ["High fraud risk (score ≥ 70)", m.high],
  ];
  return (
    <div className="mt-4 overflow-x-auto">
      <table className="w-full min-w-[22rem] text-sm">
        <thead>
          <tr className="text-left text-xs text-muted">
            <th className="pb-2 font-medium">Fraud class, when flagged at</th>
            <th className="pb-2 text-right font-medium">Recall</th>
            <th className="pb-2 text-right font-medium">Precision</th>
            <th className="pb-2 text-right font-medium">F1</th>
          </tr>
        </thead>
        <tbody className="font-mono tabular-nums">
          {rows.map(([label, op]) => (
            <tr key={label} className="border-t border-white/[0.07]">
              <td className="py-2.5 font-sans">{label}</td>
              <td className="py-2.5 text-right">{f2(op.recall)}</td>
              <td className="py-2.5 text-right">{f2(op.precision)}</td>
              <td className="py-2.5 text-right">{f2(op.f1)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function PrCurve({ v }: { v: Variants }) {
  const W = 360, H = 250, L = 38, T = 10, R = 10, B = 34;
  const x = (r: number) => L + r * (W - L - R);
  const y = (p: number) => T + (1 - p) * (H - T - B);
  const line = (c: [number, number][] | undefined) => (c ?? []).map(([r, p]) => `${x(r).toFixed(1)},${y(p).toFixed(1)}`).join(" ");
  const series = [
    { key: "Fusion", m: v.fusion, color: "#a394ff", dash: undefined },
    { key: "Branch A (text)", m: v.text, color: "#6fb7ff", dash: undefined },
    { key: "Branch B (structure)", m: v.meta, color: "#9aa1b4", dash: "4 4" },
  ];
  return (
    <figure className="mt-4">
      <svg viewBox={`0 0 ${W} ${H}`} className="block w-full max-w-xl" role="img" aria-label="Precision-recall curves on the EMSCAD test split for the fusion and each branch">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t} className="fill-muted font-mono" fontSize="9">
            <line x1={x(0)} x2={x(1)} y1={y(t)} y2={y(t)} stroke="rgba(255,255,255,0.08)" />
            <line y1={y(0)} y2={y(1)} x1={x(t)} x2={x(t)} stroke="rgba(255,255,255,0.08)" />
            <text x={L - 6} y={y(t) + 3} textAnchor="end">{t}</text>
            <text x={x(t)} y={H - B + 14} textAnchor="middle">{t}</text>
          </g>
        ))}
        <text x={x(0.5)} y={H - 4} textAnchor="middle" fontSize="10" className="fill-muted">Recall</text>
        <text x={10} y={y(0.5)} textAnchor="middle" fontSize="10" className="fill-muted" transform={`rotate(-90 10 ${y(0.5)})`}>Precision</text>
        {series.map((s) => (
          <polyline key={s.key} points={line(s.m.curve)} fill="none" stroke={s.color} strokeWidth="2" strokeDasharray={s.dash} strokeLinejoin="round" />
        ))}
      </svg>
      <figcaption className="mt-3 flex flex-wrap gap-x-5 gap-y-1.5 text-sm">
        {series.map((s) => (
          <span key={s.key} className="flex items-center gap-2">
            <span className="h-0.5 w-5" style={{ background: s.color }} aria-hidden="true" />
            {s.key} <span className="font-mono text-muted">PR-AUC {f2(s.m.prAuc)}</span>
          </span>
        ))}
      </figcaption>
    </figure>
  );
}

function Confusion({ op, label }: { op: Op; label: string }) {
  const cell = (v: number, name: string, tone: string) => (
    <div className={`rounded-lg border border-line px-3 py-3 ${tone}`}>
      <p className="font-mono text-xl font-medium tabular-nums">{n(v)}</p>
      <p className="mt-0.5 text-xs text-muted">{name}</p>
    </div>
  );
  return (
    <div>
      <p className="text-sm font-medium">{label}</p>
      <div className="mt-2 grid grid-cols-2 gap-2">
        {cell(op.tp, "Scams caught", "bg-safe/10")}
        {cell(op.fn, "Scams missed", "bg-risk/10")}
        {cell(op.fp, "Real postings flagged", "bg-warn/10")}
        {cell(op.tn, "Real postings cleared", "bg-white/[0.03]")}
      </div>
    </div>
  );
}

export default function ModelCard() {
  const m = JSON.parse(fs.readFileSync(path.join(process.cwd(), "model", "metrics.json"), "utf8")) as Metrics;
  const e = m.shipped.emscad;
  const i = m.shipped.indian;
  const noAug = m.ablation.find((a) => a.training === "EMSCAD only");
  const maxImp = Math.max(...m.featureImportance.map((f) => f.meanAbsShap));

  return (
    <>
      <section className="pb-8 pt-4 sm:pt-8">
        <p className="eyebrow">Model card · {m.version}</p>
        <h1 className="mt-3 font-display text-4xl font-semibold tracking-tight sm:text-5xl">What is behind the score</h1>
        <p className="mt-4 max-w-2xl leading-relaxed text-muted">
          What runs, what it was trained on and how it does on postings it has never seen. Every number on this page was measured by the training script on held-out data on{" "}
          {new Date(m.trainedAt).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" })}; none of them are targets.
        </p>
      </section>

      <div className="grid gap-6">
        <div className="grid gap-6 md:grid-cols-2">
          <Card title="Branch A · language model">
            <p className="mt-2 text-sm leading-relaxed text-muted">
              TF-IDF over word unigrams and bigrams ({n(m.hyper.textVocab)} terms after pruning) feeding a class-weighted logistic regression, trained with full-batch Nesterov
              gradient descent. It reads up to 768 tokens and outputs P_text.
            </p>
            <p className="mt-3 text-sm leading-relaxed text-muted">
              This is a linear model, not a fine-tuned DistilBERT. It trains on CPU in under two minutes and its per-phrase attributions are exact rather than approximated from
              attention. A transformer exported to ONNX can replace it behind the same interface.
            </p>
          </Card>
          <Card title="Branch B · structural model">
            <p className="mt-2 text-sm leading-relaxed text-muted">
              {m.hyper.trees} gradient-boosted trees of depth {m.hyper.meta.depth} (LightGBM-style histogram boosting, written in TypeScript) over 15 engineered features: contact and
              domain anomalies, money requests, pressure language and completeness. Monotone constraints mean a missing red flag can never raise the score. It outputs P_meta.
            </p>
            <p className="mt-3 text-sm leading-relaxed text-muted">
              Explanations are exact path-dependent TreeSHAP values, scaled so they add up to the points Branch B contributes to the final score.
            </p>
          </Card>
        </div>

        <Card title="Held-out results for the shipped fusion">
          <div className="mt-2 grid gap-8 lg:grid-cols-2">
            <div className="min-w-0">
              <h3 className="mt-3 font-medium">EMSCAD test split</h3>
              <p className="mt-1 text-sm text-muted">
                {n(e.fusion.n)} real-world postings, {e.fusion.fraud} fraudulent. PR-AUC <span className="font-mono text-fg">{f2(e.fusion.prAuc)}</span>
              </p>
              <ResultTable m={e.fusion} />
            </div>
            <div className="min-w-0">
              <h3 className="mt-3 font-medium">Indian internship held-out split</h3>
              <p className="mt-1 text-sm text-muted">
                {n(i.fusion.n)} synthetic postings, {i.fusion.fraud} scams. PR-AUC <span className="font-mono text-fg">{f2(i.fusion.prAuc)}</span>
              </p>
              <ResultTable m={i.fusion} />
              <p className="mt-3 rounded-lg border border-warn/30 bg-warn/[0.07] px-3 py-2.5 text-sm leading-relaxed text-[#ffe2b3]">
                Read these with care. The Indian set is generated from hand-written templates; the held-out split uses phrasing the models never saw, but it comes from the same
                author and generator. Expect lower numbers on real WhatsApp forwards until this set is replaced with collected postings.
              </p>
            </div>
          </div>
        </Card>

        <div className="grid gap-6 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
          <Card title="Precision–recall on EMSCAD test">
            <PrCurve v={e} />
          </Card>
          <Card title="Confusion on EMSCAD test">
            <div className="mt-4 grid gap-5">
              <Confusion op={e.fusion.flag} label="Flagging at Caution or higher" />
              <Confusion op={e.fusion.high} label="Flagging at High fraud risk only" />
            </div>
          </Card>
        </div>

        <Card title="Ablation">
          <div className="mt-4 overflow-x-auto">
            <table className="w-full min-w-[44rem] text-sm">
              <thead>
                <tr className="text-left text-xs text-muted">
                  <th className="pb-1 font-medium" rowSpan={2}>Variant</th>
                  <th className="border-b border-white/[0.07] pb-1 text-center font-medium" colSpan={3}>EMSCAD test (real)</th>
                  <th className="border-b border-white/[0.07] pb-1 text-center font-medium" colSpan={3}>Indian held-out (synthetic)</th>
                </tr>
                <tr className="text-right text-xs text-muted">
                  {["PR-AUC", "F1 ≥70", "Recall ≥31", "PR-AUC", "F1 ≥70", "Recall ≥31"].map((h, k) => (
                    <th key={k} className="py-1.5 pl-3 font-medium">{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody className="font-mono tabular-nums">
                {m.ablation.map((row) => (
                  <tr key={row.name} className="border-t border-white/[0.07]">
                    <td className="py-2.5 pr-3 font-sans">
                      {row.name}
                      <span className="block text-xs text-muted">trained on {row.training}</span>
                    </td>
                    {[row.emscad, row.indian].flatMap((x, k) => [
                      <td key={`${k}a`} className="py-2.5 pl-3 text-right">{f2(x.prAuc)}</td>,
                      <td key={`${k}b`} className="py-2.5 pl-3 text-right">{f2(x.high.f1)}</td>,
                      <td key={`${k}c`} className="py-2.5 pl-3 text-right">{f2(x.flag.recall)}</td>,
                    ])}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <ul className="mt-5 grid gap-2 text-sm leading-relaxed text-muted">
            <li>
              {e.text.prAuc > e.fusion.prAuc
                ? `On EMSCAD the text branch alone ranks postings better than the fusion (PR-AUC ${f2(e.text.prAuc)} vs ${f2(e.fusion.prAuc)}). EMSCAD redacts emails, links and phone numbers, so most of Branch B's contact checks have nothing to read there.`
                : `On EMSCAD the fusion ranks postings at least as well as the text branch alone (PR-AUC ${f2(e.fusion.prAuc)} vs ${f2(e.text.prAuc)}).`}
            </li>
            {noAug && (
              <li>
                Adding the Indian set moves high-risk F1 on Indian postings from {f2(noAug.indian.high.f1)} to {f2(i.fusion.high.f1)}, and changes EMSCAD PR-AUC from{" "}
                {f2(noAug.emscad.prAuc)} to {f2(e.fusion.prAuc)}.
              </li>
            )}
            <li>The fusion weights (0.65 text, 0.35 structure) and the 30 / 70 band edges are fixed by design, not tuned on these splits.</li>
          </ul>
        </Card>

        <div className="grid gap-6 lg:grid-cols-2">
          <Card title="Training data">
            <dl className="mt-4 grid gap-4 text-sm">
              <div>
                <dt className="font-medium">EMSCAD (Employment Scam Aegean Dataset)</dt>
                <dd className="mt-1 leading-relaxed text-muted">
                  {n(m.data.emscad.rows)} postings, {n(m.data.emscad.afterDedup)} after removing re-posted duplicates so the same advert cannot sit in both train and test. Split
                  70 / 15 / 15: {n(m.data.emscad.train.n)} train ({m.data.emscad.train.fraud} fraud), {n(m.data.emscad.val.n)} validation, {n(m.data.emscad.test.n)} test.
                </dd>
              </div>
              <div>
                <dt className="font-medium">Indian internship augmentation (synthetic)</dt>
                <dd className="mt-1 leading-relaxed text-muted">
                  {n(m.data.indian.rows)} postings composed from hand-written fragments: fee traps, Telegram task scams, data-entry offers, WhatsApp-only recruiters, subtle
                  deposits and fake offer letters, plus genuine-style listings with fictional companies. {n(m.data.indian.train.n + m.data.indian.val.n)} for training and
                  validation, {n(m.data.indian.test.n)} held out. The CSV is in <span className="font-mono text-xs">model/indian_augmentation.csv</span>.
                </dd>
              </div>
              <div>
                <dt className="font-medium">Imbalance handling</dt>
                <dd className="mt-1 leading-relaxed text-muted">
                  Class weights are balanced inside each source, so a missed scam costs as much as all the real postings it hides among and “looks Indian” carries no fraud prior.
                  For Branch A, Indian rows are up-weighted ×{m.hyper.indianWeight}; for Branch B the two sources carry equal total weight, because its contact features only exist in the
                  Indian rows.
                </dd>
              </div>
            </dl>
          </Card>

          <Card title="What Branch B relies on">
            <p className="mt-1 text-sm text-muted">Mean absolute SHAP value per feature over 600 held-out postings.</p>
            <ul className="mt-4 grid gap-2">
              {m.featureImportance.map((f) => (
                <li key={f.key} className="grid grid-cols-[minmax(0,1fr)_3rem] items-center gap-3 text-sm">
                  <div className="min-w-0">
                    <span className="block truncate">{FEATURE_NAME[f.key] ?? f.key}</span>
                    <span className="mt-1 block h-1 rounded-full bg-uv/80" style={{ width: `${Math.max(1, (f.meanAbsShap / maxImp) * 100)}%` }} aria-hidden="true" />
                  </div>
                  <span className="text-right font-mono text-xs text-muted tabular-nums">{f2(f.meanAbsShap)}</span>
                </li>
              ))}
            </ul>
          </Card>
        </div>

        <Card title="What Branch A learned">
          <div className="mt-4 grid gap-6 md:grid-cols-2">
            {(
              [
                ["Pushes towards fraud", m.topTerms.fraud, "border-risk/30 bg-risk/10"],
                ["Pushes towards genuine", m.topTerms.legit, "border-safe/30 bg-safe/10"],
              ] as const
            ).map(([title, terms, tone]) => (
              <div key={title} className="min-w-0">
                <h3 className="eyebrow">{title}</h3>
                <p className="mt-3 flex flex-wrap gap-1.5">
                  {terms.map((t) => (
                    <span key={t.term} className={`rounded-md border px-2 py-1 font-mono text-xs ${tone}`}>{t.term}</span>
                  ))}
                </p>
              </div>
            ))}
          </div>
          <p className="mt-4 text-sm text-muted">
            Highest-weighted n-grams. <span className="font-mono text-xs">#inr</span> is a rupee amount marker, <span className="font-mono text-xs">#cur</span> any other
            currency symbol, and <span className="font-mono text-xs">#num</span> and <span className="font-mono text-xs">#url</span> stand for any number or link.
          </p>
        </Card>

        <Card title="Known limits">
          <ul className="mt-3 grid list-disc gap-2 pl-5 text-sm leading-relaxed text-muted">
            <li>English only. Hinglish and regional-language scams are not covered by the training data.</li>
            <li>The language model is a bag of n-grams: it does not understand negation or context beyond two words, so a posting that quotes scam wording to warn about it can score high.</li>
            <li>Branch B&apos;s contact features (free email, messaging apps, short links) are learned almost entirely from the synthetic Indian set, because EMSCAD redacts that information.</li>
            <li>Screenshots are read with Tesseract; stylised fonts, emoji and low-resolution images reduce accuracy, and OCR errors flow into the score.</li>
            <li>A careful scammer who copies a genuine listing and only changes the contact details may score low. Always verify the recruiter through the company&apos;s official site.</li>
          </ul>
        </Card>
      </div>
    </>
  );
}
