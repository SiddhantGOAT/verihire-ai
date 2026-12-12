// Stage 4 — fusion + explainability. Combines both branch probabilities into the 0-100
// risk score and decomposes that score into points per phrase and per forensic rule.
import { FEATURE_KEYS, preprocess, type FeatureHit, type FeatureKey, type Signals } from "./preprocess";
import {
  bandOf, fuse, gbdtShap, predictText, sigmoid, slope, W_META, W_TEXT,
  type Band, type GbdtModel, type TextModel,
} from "./model";

export interface ModelBundle {
  version: string;
  trainedAt: string;
  text: TextModel;
  meta: GbdtModel;
}

export interface PhraseSpan {
  s: number;
  e: number;
  /** points this phrase moved the final score (positive = riskier) */
  pts: number;
  /** 0..1 highlight strength */
  intensity: number;
}

export interface RuleItem {
  key: FeatureKey;
  label: string;
  value: number;
  /** exact Shapley value in log-odds of Branch B */
  shap: number;
  /** points this feature moved the final score */
  pts: number;
  evidence: string[];
}

export interface Analysis {
  text: string;
  score: number;
  band: Band;
  pText: number;
  pMeta: number;
  /** score a posting gets before any evidence is read (model priors) */
  baseline: number;
  textPts: number;
  metaPts: number;
  spans: PhraseSpan[];
  riskPhrases: { phrase: string; pts: number }[];
  safePhrases: { phrase: string; pts: number }[];
  rules: RuleItem[];
  signals: Signals;
  wordCount: number;
  truncated: boolean;
  timings: { preprocess: number; text: number; meta: number; explain: number; total: number };
  model: { version: string; trainedAt: string };
}

const pct = (v: number) => `${Math.round(v * 100)}%`;

const DESCRIBE: Record<FeatureKey, (h: FeatureHit) => string> = {
  free_email: (h) => (h.value ? "Recruiter contact is a free personal email address" : "No free personal email address used as contact"),
  messaging_contact: (h) => (h.value ? "Moves the conversation to WhatsApp or Telegram" : "No WhatsApp or Telegram contact channel"),
  short_url: (h) => (h.value ? "Uses a shortened or form link that hides the destination" : "No shortened links"),
  no_company_site: (h) => (h.value ? "No company website or corporate email domain given" : "Company website or corporate email domain is present"),
  upfront_fee: (h) => (h.value ? "Asks for money up front (fee, deposit or payment)" : "No request for fees or deposits"),
  unrealistic_pay: (h) => (h.value ? "Pay claims don't match the effort or experience asked for" : "No easy-money pay claims"),
  urgency_count: (h) => (h.value ? `Pressure language: ${h.value} urgency phrase${h.value > 1 ? "s" : ""}` : "No pressure or urgency language"),
  caps_ratio: (h) => `${pct(h.value)} of words are written in ALL CAPS`,
  exclaim_density: (h) => (h.value ? `${h.value} exclamation marks per 100 words` : "No exclamation marks"),
  length_words: (h) => `Posting length is ${h.value} words`,
  has_company_profile: (h) => (h.value ? "Describes the company behind the role" : "No company background or profile"),
  interview_mention: (h) => (h.value ? "Mentions a selection step (interview, resume or assessment)" : "No interview, resume or selection step mentioned"),
  sensitive_data: (h) => (h.value ? "Asks for banking or identity details" : "No request for banking or identity details"),
  guarantee_claims: (h) => (h.value ? "Makes guarantee-style claims" : "No \u201Cguaranteed\u201D or \u201C100%\u201D claims"),
  role_detail: (h) => `Role detail: ${h.value} of the usual role terms (responsibilities, skills, eligibility\u2026)`,
};

/** A token must move the score by at least this many points before it can glow at full strength. */
const HIGHLIGHT_FLOOR = 1.2;
const HIGHLIGHT_MIN = 0.28;

function mergeSpans(text: string, toks: { s: number; e: number; pts: number }[], sign: 1 | -1, cut: number): PhraseSpan[] {
  const out: PhraseSpan[] = [];
  let prevIndex = -2;
  toks.forEach((t, i) => {
    if (t.pts * sign < cut) return;
    const last = out[out.length - 1];
    const gap = last ? text.slice(last.e, t.s) : "";
    if (last && prevIndex === i - 1 && gap.length <= 3 && !gap.includes("\n")) {
      last.e = t.e;
      last.pts += t.pts;
    } else out.push({ s: t.s, e: t.e, pts: t.pts, intensity: 0 });
    prevIndex = i;
  });
  return out;
}

export function analyzeWith(bundle: ModelBundle, raw: string): Analysis {
  const t0 = performance.now();
  const pre = preprocess(raw);
  const t1 = performance.now();

  // Branch A — semantic text model
  const tp = predictText(bundle.text, pre.tokens);
  const t2 = performance.now();

  // Branch B — structural model + exact Shapley values
  const sh = gbdtShap(bundle.meta, pre.vector, FEATURE_KEYS.length);
  const pMeta = sigmoid(sh.logit);
  const t3 = performance.now();

  // Fusion + decomposition into points
  const score = fuse(tp.p, pMeta);
  const baseline = fuse(sigmoid(tp.bias), sigmoid(sh.base));
  const textScale = 100 * W_TEXT * slope(tp.bias, tp.sum);
  const metaScale = 100 * W_META * slope(sh.base, sh.logit - sh.base);

  const tokPts = pre.tokens.map((t, i) => ({ s: t.s, e: t.e, pts: tp.tokenLogit[i] * textScale }));
  const maxPts = tokPts.reduce((m, t) => Math.max(m, t.pts), 0);
  const ref = Math.max(maxPts, HIGHLIGHT_FLOOR);
  const spans = mergeSpans(pre.text, tokPts, 1, ref * HIGHLIGHT_MIN);
  for (const sp of spans) {
    let peak = 0;
    for (const t of tokPts) if (t.s >= sp.s && t.e <= sp.e) peak = Math.max(peak, t.pts);
    sp.intensity = Math.min(1, peak / ref);
    sp.pts = Math.round(sp.pts * 10) / 10;
  }
  const phrase = (sp: PhraseSpan) => ({ phrase: pre.text.slice(sp.s, sp.e).replace(/\s+/g, " "), pts: Math.round(sp.pts * 10) / 10 });
  const riskPhrases = [...spans].sort((a, b) => b.pts - a.pts).slice(0, 8).map(phrase);
  const minPts = tokPts.reduce((m, t) => Math.min(m, t.pts), 0);
  const safePhrases = mergeSpans(pre.text, tokPts, -1, Math.max(-minPts, HIGHLIGHT_FLOOR) * 0.3)
    .sort((a, b) => a.pts - b.pts)
    .slice(0, 6)
    .map(phrase);

  const rules: RuleItem[] = FEATURE_KEYS.map((key, i) => ({
    key,
    label: DESCRIBE[key](pre.features[key]),
    value: pre.features[key].value,
    shap: Math.round(sh.phi[i] * 1000) / 1000,
    pts: Math.round(sh.phi[i] * metaScale * 10) / 10,
    evidence: pre.features[key].evidence,
  })).sort((a, b) => b.pts - a.pts);
  const t4 = performance.now();

  const ms = (a: number, b: number) => Math.round((b - a) * 100) / 100;
  return {
    text: pre.text,
    score: Math.round(score * 10) / 10,
    band: bandOf(score),
    pText: Math.round(tp.p * 1000) / 1000,
    pMeta: Math.round(pMeta * 1000) / 1000,
    baseline: Math.round(baseline * 10) / 10,
    textPts: Math.round(100 * W_TEXT * (tp.p - sigmoid(tp.bias)) * 10) / 10,
    metaPts: Math.round(100 * W_META * (pMeta - sigmoid(sh.base)) * 10) / 10,
    spans,
    riskPhrases,
    safePhrases,
    rules,
    signals: pre.signals,
    wordCount: pre.wordCount,
    truncated: pre.truncated,
    timings: { preprocess: ms(t0, t1), text: ms(t1, t2), meta: ms(t2, t3), explain: ms(t3, t4), total: ms(t0, t4) },
    model: { version: bundle.version, trainedAt: bundle.trainedAt },
  };
}
