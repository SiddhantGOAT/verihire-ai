// Trains VeriHire's two branches and writes the model, public browser bundle and metrics.
// Run:  npx tsx scripts/train.ts        (downloads EMSCAD on first run, ~50 MB)
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { FEATURE_KEYS, preprocess } from "../src/lib/verihire/preprocess";
import { fuse, gbdtLogit, gbdtShap, predictText, sigmoid, type GbdtModel, type TextModel, type Tree } from "../src/lib/verihire/model";
import { analyzeWith, type ModelBundle } from "../src/lib/verihire/explain";
import { SAMPLES } from "../src/lib/verihire/samples";
import { generateIndian } from "./indian-data";

const EMSCAD_URL = "https://huggingface.co/datasets/victor/real-or-fake-fake-jobposting-prediction/resolve/main/fake_job_postings.csv";
const CACHE = path.join(os.tmpdir(), "verihire", "emscad.csv");
const OUT = path.join(process.cwd(), "model");
const PUBLIC = path.join(process.cwd(), "public");
const INDIAN_WEIGHT = 4; // domain-adaptation up-weighting of the Indian rows
const HYPER = { text: { minDf: 5, vocabFinal: 20000, l2Grid: [3e-6, 3e-5, 3e-4], lr: 2, momentum: 0.9, iters: [300, 150] }, meta: { rounds: 400, depth: 3, lr: 0.08, lambda: 1, minChildWeight: 1, patience: 60 } };

function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function shuffle<T>(a: T[], r: () => number): T[] {
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(r() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

function parseCsv(s: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let field = "";
  let q = false;
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (q) {
      if (ch === '"') {
        if (s[i + 1] === '"') { field += '"'; i++; } else q = false;
      } else field += ch;
    } else if (ch === '"') q = true;
    else if (ch === ",") { row.push(field); field = ""; }
    else if (ch === "\n") { row.push(field); rows.push(row); row = []; field = ""; }
    else if (ch !== "\r") field += ch;
  }
  if (field || row.length) { row.push(field); rows.push(row); }
  return rows;
}

type Src = "emscad" | "indian";
type Split = "train" | "val" | "test";
interface Doc { text: string; y: 0 | 1; src: Src; split: Split; vec: number[]; ids: Int32Array; w: number }

// ---------- token dictionary (ids keep the n-gram maps small) ----------
const tokStr: string[] = [];
const tokId = new Map<string, number>();
const M = 2 ** 21;
function idsOf(tokens: { t: string }[]): Int32Array {
  const out = new Int32Array(tokens.length);
  tokens.forEach((t, i) => {
    let id = tokId.get(t.t);
    if (id === undefined) { id = tokStr.length; tokStr.push(t.t); tokId.set(t.t, id); }
    out[i] = id;
  });
  return out;
}
const termOf = (key: number) => (key < M ? tokStr[key] : `${tokStr[Math.floor(key / M) - 1]} ${tokStr[key % M]}`);
function gramCounts(ids: Int32Array): Map<number, number> {
  const m = new Map<number, number>();
  for (let i = 0; i < ids.length; i++) {
    m.set(ids[i], (m.get(ids[i]) ?? 0) + 1);
    if (i + 1 < ids.length) { const k = (ids[i] + 1) * M + ids[i + 1]; m.set(k, (m.get(k) ?? 0) + 1); }
  }
  return m;
}
const toks = (d: Doc) => Array.from(d.ids, (id) => ({ t: tokStr[id], s: 0, e: 0 }));

function setWeights(docs: Doc[], indian: number | "equal") {
  const nIndian = docs.filter((d) => d.src === "indian").length;
  for (const src of ["emscad", "indian"] as Src[]) {
    const part = docs.filter((d) => d.src === src);
    const pos = part.filter((d) => d.y === 1).length;
    const neg = part.length - pos;
    // "equal": both sources carry the same total weight (used for Branch B, whose contact
    // features only exist in the Indian rows because EMSCAD redacts emails, links and phones)
    const mult = src !== "indian" ? 1 : indian === "equal" ? (docs.length - nIndian) / (nIndian || 1) : indian;
    // class weights are balanced inside each source, so "looks Indian" carries no fraud prior
    for (const d of part) d.w = (mult * part.length) / (2 * (d.y ? pos : neg));
  }
}

// ---------- Branch A: TF-IDF n-gram logistic regression ----------
interface Sparse { idx: Int32Array; val: Float32Array }
/** Full-batch Nesterov gradient descent on the class-weighted logistic loss + L2. */
function trainLR(X: Sparse[], docs: Doc[], dim: number, iters: number, l2: number, init: { w: Float64Array; b: number } | null) {
  let W = init ? Float64Array.from(init.w) : new Float64Array(dim);
  let prev = Float64Array.from(W);
  let b = init ? init.b : 0, prevB = b;
  const sumW = docs.reduce((a, d) => a + d.w, 0);
  const { lr, momentum } = HYPER.text;
  const grad = new Float64Array(dim);
  const Y = new Float64Array(dim);
  for (let it = 0; it < iters; it++) {
    for (let j = 0; j < dim; j++) Y[j] = W[j] + momentum * (W[j] - prev[j]);
    const yb = b + momentum * (b - prevB);
    grad.fill(0);
    let gb = 0;
    for (let i = 0; i < X.length; i++) {
      const { idx, val } = X[i];
      let z = yb;
      for (let k = 0; k < idx.length; k++) z += Y[idx[k]] * val[k];
      const g = ((sigmoid(z) - docs[i].y) * docs[i].w) / sumW;
      for (let k = 0; k < idx.length; k++) grad[idx[k]] += g * val[k];
      gb += g;
    }
    prev = W; prevB = b;
    const next = new Float64Array(dim);
    for (let j = 0; j < dim; j++) next[j] = Y[j] - lr * (grad[j] + l2 * Y[j]);
    W = next;
    b = yb - lr * gb;
  }
  return { w: W, b };
}

function avgPrecision(scores: number[], y: number[]) {
  const order = scores.map((_, i) => i).sort((p, q) => scores[q] - scores[p]);
  let tp = 0, ap = 0;
  order.forEach((i, rank) => { if (y[i]) { tp++; ap += tp / (rank + 1); } });
  return ap / (tp || 1);
}

function fitText(train: Doc[], val: Doc[], log: (s: string) => void): TextModel {
  const df = new Map<number, number>();
  const counts = train.map((d) => gramCounts(d.ids));
  for (const c of counts) for (const k of c.keys()) df.set(k, (df.get(k) ?? 0) + 1);
  let keys = [...df.entries()].filter(([, n]) => n >= HYPER.text.minDf).map(([k]) => k);
  const idf = (k: number) => Math.log((train.length + 1) / ((df.get(k) ?? 0) + 1)) + 1;
  const valCounts = val.map((d) => gramCounts(d.ids));

  const vectorize = (index: Map<number, number>, cs: Map<number, number>[]): Sparse[] =>
    cs.map((c) => {
      const idx: number[] = [];
      const vals: number[] = [];
      let norm = 0;
      for (const [k, tf] of c) {
        const j = index.get(k);
        if (j === undefined) continue;
        const x = (1 + Math.log(tf)) * idf(k);
        idx.push(j); vals.push(x); norm += x * x;
      }
      norm = Math.sqrt(norm) || 1;
      return { idx: Int32Array.from(idx), val: Float32Array.from(vals.map((v) => v / norm)) };
    });
  const valScore = (fit: { w: Float64Array; b: number }, Xv: Sparse[]) => {
    const z = Xv.map(({ idx, val: v }) => { let s = fit.b; for (let k = 0; k < idx.length; k++) s += fit.w[idx[k]] * v[k]; return s; });
    // mean of per-source average precision, so the small Indian split is not drowned out
    return (["emscad", "indian"] as Src[]).map((src) => {
      const pick = val.map((d, i) => (d.src === src ? i : -1)).filter((i) => i >= 0);
      return pick.length ? avgPrecision(pick.map((i) => z[i]), pick.map((i) => val[i].y)) : NaN;
    }).filter((v) => !Number.isNaN(v)).reduce((a, v, _, arr) => a + v / arr.length, 0);
  };

  let index = new Map(keys.map((k, j) => [k, j]));
  const X = vectorize(index, counts);
  const Xv = vectorize(index, valCounts);
  let best = { l2: HYPER.text.l2Grid[0], score: -1, fit: null as { w: Float64Array; b: number } | null };
  for (const l2 of HYPER.text.l2Grid) {
    const fit = trainLR(X, train, keys.length, HYPER.text.iters[0], l2, null);
    const score = valScore(fit, Xv);
    log(`  l2=${l2} first-pass vocab=${keys.length} val AP=${score.toFixed(4)}`);
    if (score > best.score) best = { l2, score, fit };
  }
  // prune to the most influential n-grams, then refit on the pruned vocabulary (this is what ships)
  const w0 = best.fit!.w;
  const ranked = keys.map((k, j) => ({ k, w: w0[j] })).sort((p, q) => Math.abs(q.w) - Math.abs(p.w)).slice(0, HYPER.text.vocabFinal);
  keys = ranked.map((x) => x.k);
  index = new Map(keys.map((k, j) => [k, j]));
  const fit = trainLR(vectorize(index, counts), train, keys.length, HYPER.text.iters[1], best.l2, { w: Float64Array.from(ranked.map((x) => x.w)), b: best.fit!.b });
  log(`  chosen l2=${best.l2}; pruned vocab=${keys.length} val AP=${valScore(fit, vectorize(index, valCounts)).toFixed(4)}`);
  chosenL2.push(best.l2);

  const vocab: Record<string, [number, number]> = {};
  keys.forEach((k, j) => { vocab[termOf(k)] = [Math.round(idf(k) * 1e4) / 1e4, Math.round(fit.w[j] * 1e4) / 1e4]; });
  return { bias: Math.round(fit.b * 1e4) / 1e4, vocab };
}
const chosenL2: number[] = [];

// ---------- Branch B: histogram gradient-boosted trees (LightGBM-style) ----------
// Monotone constraints (+1: more of it can only raise risk, -1: can only lower it, 0: free).
// They guarantee that the absence of a red flag never gets a positive SHAP value.
const MONO: Record<string, number> = {
  free_email: 1, messaging_contact: 1, short_url: 1, no_company_site: 1, upfront_fee: 1, unrealistic_pay: 1, urgency_count: 1,
  caps_ratio: 1, exclaim_density: 1, length_words: 0, has_company_profile: -1, interview_mention: -1, sensitive_data: 1,
  guarantee_claims: 1, role_detail: -1,
};
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
function fitMeta(train: Doc[], val: Doc[]): GbdtModel {
  const F = FEATURE_KEYS.length;
  const n = train.length;
  const { rounds, depth, lr, lambda, minChildWeight, patience } = HYPER.meta;
  const mono = FEATURE_KEYS.map((k) => MONO[k]);
  const thr: number[][] = [];
  for (let f = 0; f < F; f++) {
    const col = train.map((d) => d.vec[f]).sort((a, b) => a - b);
    const uniq = [...new Set(col)];
    let cuts: number[] = [];
    if (uniq.length <= 33) for (let i = 0; i + 1 < uniq.length; i++) cuts.push((uniq[i] + uniq[i + 1]) / 2);
    else {
      for (let q = 1; q < 32; q++) cuts.push(col[Math.floor((q / 32) * n)]);
      cuts = [...new Set(cuts)];
    }
    thr.push(cuts);
  }
  const B = 34;
  const bins = new Uint8Array(n * F);
  train.forEach((d, i) => {
    for (let f = 0; f < F; f++) {
      let k = 0;
      while (k < thr[f].length && d.vec[f] > thr[f][k]) k++;
      bins[i * F + f] = k;
    }
  });
  let sw1 = 0, sw0 = 0;
  for (const d of train) if (d.y) sw1 += d.w; else sw0 += d.w;
  const base = Math.log(sw1 / sw0);
  const score = new Float64Array(n).fill(base);
  const valScore = new Float64Array(val.length).fill(base);
  const trees: Tree[] = [];
  let best = Infinity, bestRound = 0;
  const g = new Float64Array(n), h = new Float64Array(n);
  const node = new Int32Array(n);

  for (let round = 0; round < rounds; round++) {
    for (let i = 0; i < n; i++) {
      const p = sigmoid(score[i]);
      g[i] = train[i].w * (p - train[i].y);
      h[i] = train[i].w * p * (1 - p);
    }
    const tree: Tree = { f: [-1], t: [0], l: [-1], r: [-1], v: [0], c: [0] };
    const lo = [-Infinity], hi = [Infinity];
    node.fill(0);
    let active = [0];
    for (let level = 0; level <= depth && active.length; level++) {
      const slot = new Map(active.map((id, s) => [id, s]));
      const hist = new Float64Array(active.length * F * B * 2);
      const tot = new Float64Array(active.length * 3);
      for (let i = 0; i < n; i++) {
        const s = slot.get(node[i]);
        if (s === undefined) continue;
        tot[s * 3] += g[i]; tot[s * 3 + 1] += h[i]; tot[s * 3 + 2] += train[i].w;
        const o = s * F * B * 2;
        for (let f = 0; f < F; f++) {
          const k = o + (f * B + bins[i * F + f]) * 2;
          hist[k] += g[i]; hist[k + 1] += h[i];
        }
      }
      const next: number[] = [];
      const splitOf = new Map<number, { f: number; k: number }>();
      active.forEach((id, s) => {
        const G = tot[s * 3], H = tot[s * 3 + 1];
        tree.c[id] = tot[s * 3 + 2];
        tree.v[id] = clamp(-G / (H + lambda), lo[id], hi[id]) * lr;
        if (level === depth) return;
        let bestGain = 1e-6, bf = -1, bk = -1, bwl = 0, bwr = 0;
        const o = s * F * B * 2;
        for (let f = 0; f < F; f++) {
          let gl = 0, hl = 0;
          for (let k = 0; k < thr[f].length; k++) {
            gl += hist[o + (f * B + k) * 2]; hl += hist[o + (f * B + k) * 2 + 1];
            const gr = G - gl, hr = H - hl;
            if (hl < minChildWeight || hr < minChildWeight) continue;
            const wl = clamp(-gl / (hl + lambda), lo[id], hi[id]), wr = clamp(-gr / (hr + lambda), lo[id], hi[id]);
            if ((mono[f] > 0 && wl > wr) || (mono[f] < 0 && wl < wr)) continue;
            const gain = (gl * gl) / (hl + lambda) + (gr * gr) / (hr + lambda) - (G * G) / (H + lambda);
            if (gain > bestGain) { bestGain = gain; bf = f; bk = k; bwl = wl; bwr = wr; }
          }
        }
        if (bf < 0) return;
        const l = tree.f.length, r = l + 1;
        for (let c = 0; c < 2; c++) { tree.f.push(-1); tree.t.push(0); tree.l.push(-1); tree.r.push(-1); tree.v.push(0); tree.c.push(0); }
        tree.f[id] = bf; tree.t[id] = thr[bf][bk]; tree.l[id] = l; tree.r[id] = r;
        const mid = (bwl + bwr) / 2;
        let llo = lo[id], lhi = hi[id], rlo = lo[id], rhi = hi[id];
        if (mono[bf] > 0) { lhi = Math.min(lhi, mid); rlo = Math.max(rlo, mid); }
        else if (mono[bf] < 0) { llo = Math.max(llo, mid); rhi = Math.min(rhi, mid); }
        lo.push(llo, rlo); hi.push(lhi, rhi);
        splitOf.set(id, { f: bf, k: bk });
        next.push(l, r);
      });
      for (let i = 0; i < n; i++) {
        const sp = splitOf.get(node[i]);
        if (sp) node[i] = bins[i * F + sp.f] <= sp.k ? tree.l[node[i]] : tree.r[node[i]];
      }
      active = next;
    }
    tree.v = tree.v.map((v) => Math.round(v * 1e5) / 1e5);
    tree.c = tree.c.map((v) => Math.round(v * 100) / 100);
    trees.push(tree);
    for (let i = 0; i < n; i++) score[i] += tree.v[node[i]];
    let loss = 0, wsum = 0;
    val.forEach((d, i) => {
      let nd = 0;
      while (tree.f[nd] >= 0) nd = d.vec[tree.f[nd]] <= tree.t[nd] ? tree.l[nd] : tree.r[nd];
      valScore[i] += tree.v[nd];
      const p = Math.min(1 - 1e-9, Math.max(1e-9, sigmoid(valScore[i])));
      loss -= d.w * (d.y ? Math.log(p) : Math.log(1 - p));
      wsum += d.w;
    });
    loss /= wsum;
    if (loss < best - 1e-5) { best = loss; bestRound = round + 1; }
    else if (round + 1 - bestRound >= patience) break;
  }
  return { base: Math.round(base * 1e5) / 1e5, trees: trees.slice(0, bestRound) };
}

// ---------- metrics ----------
const r3 = (v: number) => Math.round(v * 1000) / 1000;
function at(scores: number[], y: number[], cut: number) {
  let tp = 0, fp = 0, fn = 0, tn = 0;
  scores.forEach((s, i) => { const pred = Math.round(s) >= cut; if (pred && y[i]) tp++; else if (pred) fp++; else if (y[i]) fn++; else tn++; });
  const precision = tp + fp ? tp / (tp + fp) : 0, recall = tp + fn ? tp / (tp + fn) : 0;
  return { tp, fp, fn, tn, precision: r3(precision), recall: r3(recall), f1: r3(precision + recall ? (2 * precision * recall) / (precision + recall) : 0) };
}
function prCurve(scores: number[], y: number[]) {
  const order = scores.map((s, i) => i).sort((a, b) => scores[b] - scores[a]);
  const pos = y.reduce((a, b) => a + b, 0);
  let tp = 0, ap = 0;
  const pts: [number, number][] = [];
  order.forEach((i, rank) => {
    if (y[i]) { tp++; ap += tp / (rank + 1); pts.push([tp / pos, tp / (rank + 1)]); }
  });
  const step = Math.max(1, Math.floor(pts.length / 70));
  return { prAuc: r3(ap / (pos || 1)), curve: pts.filter((_, i) => i % step === 0 || i === pts.length - 1).map(([r, p]) => [r3(r), r3(p)]) };
}
function metrics(scores: number[], y: number[]) {
  const { prAuc, curve } = prCurve(scores, y);
  return { n: y.length, fraud: y.reduce((a, b) => a + b, 0), flag: at(scores, y, 31), high: at(scores, y, 70), prAuc, curve };
}

async function main() {
  const started = Date.now();
  if (!fs.existsSync(CACHE)) {
    console.log("Downloading EMSCAD…");
    fs.mkdirSync(path.dirname(CACHE), { recursive: true });
    const res = await fetch(EMSCAD_URL);
    if (!res.ok) throw new Error(`EMSCAD download failed: ${res.status}`);
    fs.writeFileSync(CACHE, Buffer.from(await res.arrayBuffer()));
  }
  const table = parseCsv(fs.readFileSync(CACHE, "utf8"));
  const head = table[0];
  const col = (name: string) => head.indexOf(name);
  const [cTitle, cLoc, cSal, cProf, cDesc, cReq, cBen, cY] = ["title", "location", "salary_range", "company_profile", "description", "requirements", "benefits", "fraudulent"].map(col);
  const r = rng(20240611);
  const seen = new Set<string>();
  const raw: { text: string; y: 0 | 1 }[] = [];
  let emscadRows = 0;
  for (const row of table.slice(1)) {
    if (row.length < head.length) continue;
    emscadRows++;
    const key = `${row[cTitle]}|${row[cProf]}|${row[cDesc]}`.toLowerCase().replace(/\s+/g, " ");
    if (seen.has(key)) continue; // EMSCAD contains re-posted duplicates; keeping them would leak across splits
    seen.add(key);
    const parts = [["Title", row[cTitle]], ["Location", row[cLoc]], ["Salary", row[cSal]], ["Company profile", row[cProf]], ["Description", row[cDesc]], ["Requirements", row[cReq]], ["Benefits", row[cBen]]];
    raw.push({ text: parts.filter(([, v]) => v && v.trim()).map(([k, v]) => `${k}: ${v}`).join("\n"), y: row[cY] === "1" ? 1 : 0 });
  }
  const docs: Doc[] = [];
  const mk = (text: string, y: 0 | 1, src: Src, split: Split) => {
    const pre = preprocess(text);
    docs.push({ text, y, src, split, vec: pre.vector, ids: idsOf(pre.tokens), w: 1 });
  };
  for (const y of [0, 1] as const) {
    const part = shuffle(raw.filter((d) => d.y === y), r);
    part.forEach((d, i) => mk(d.text, y, "emscad", i < part.length * 0.7 ? "train" : i < part.length * 0.85 ? "val" : "test"));
  }
  const indian = generateIndian();
  for (const row of indian) mk(row.text, row.label, "indian", row.split === "test" ? "test" : r() < 0.85 ? "train" : "val");
  console.log(`Preprocessed ${docs.length} docs in ${((Date.now() - started) / 1000).toFixed(1)}s, ${tokStr.length} distinct tokens`);

  const of = (split: Split, src?: Src) => docs.filter((d) => d.split === split && (!src || d.src === src));
  const fit = (train: Doc[], val: Doc[]): ModelBundle => {
    setWeights(train, INDIAN_WEIGHT); setWeights(val, INDIAN_WEIGHT);
    const text = fitText(train, val, console.log);
    setWeights(train, "equal"); setWeights(val, "equal");
    return { version: "", trainedAt: "", text, meta: fitMeta(train, val) };
  };
  const scoreAll = (b: ModelBundle, set: Doc[]) => {
    const pt = set.map((d) => predictText(b.text, toks(d)).p);
    const pm = set.map((d) => sigmoid(gbdtLogit(b.meta, d.vec)));
    return { y: set.map((d) => d.y as number), text: pt.map((p) => p * 100), meta: pm.map((p) => p * 100), fusion: pt.map((p, i) => fuse(p, pm[i])) };
  };

  console.log("Training shipped model (EMSCAD + Indian)…");
  const bundle = fit(of("train"), of("val"));
  bundle.version = `vh-${new Date().toISOString().slice(0, 10).replace(/-/g, "")}`;
  bundle.trainedAt = new Date().toISOString();
  console.log(`  text vocab ${Object.keys(bundle.text.vocab).length}, trees ${bundle.meta.trees.length}`);
  console.log("Training ablation model (EMSCAD only)…");
  const emscadOnly = fit(of("train", "emscad"), of("val", "emscad"));

  const sets = { emscad: of("test", "emscad"), indian: of("test", "indian"), emscadVal: of("val", "emscad"), indianVal: of("val", "indian") };
  const evalBundle = (b: ModelBundle) => {
    const out: Record<string, Record<string, ReturnType<typeof metrics>>> = {};
    for (const [name, set] of Object.entries(sets)) {
      const s = scoreAll(b, set);
      out[name] = { text: metrics(s.text, s.y), meta: metrics(s.meta, s.y), fusion: metrics(s.fusion, s.y) };
    }
    return out;
  };
  const shipped = evalBundle(bundle);
  const ablated = evalBundle(emscadOnly);
  const lite = (m: ReturnType<typeof metrics>) => ({ ...m, curve: undefined });
  const ablation = [
    { name: "Branch A only — text model", training: "EMSCAD + Indian", emscad: lite(shipped.emscad.text), indian: lite(shipped.indian.text) },
    { name: "Branch B only — 15 forensic features", training: "EMSCAD + Indian", emscad: lite(shipped.emscad.meta), indian: lite(shipped.indian.meta) },
    { name: "Fusion without Indian augmentation", training: "EMSCAD only", emscad: lite(ablated.emscad.fusion), indian: lite(ablated.indian.fusion) },
    { name: "Fusion, shipped model", training: "EMSCAD + Indian", emscad: lite(shipped.emscad.fusion), indian: lite(shipped.indian.fusion) },
  ];

  // global explanations
  const sample = shuffle([...sets.emscad, ...sets.indian], rng(5)).slice(0, 600);
  const imp = new Float64Array(FEATURE_KEYS.length);
  for (const d of sample) gbdtShap(bundle.meta, d.vec, FEATURE_KEYS.length).phi.forEach((v, i) => (imp[i] += Math.abs(v) / sample.length));
  const terms = Object.entries(bundle.text.vocab).map(([term, [idf, w]]) => ({ term, w, idf }));
  const count = (set: Doc[]) => ({ n: set.length, fraud: set.filter((d) => d.y).length });

  const out = {
    version: bundle.version,
    trainedAt: bundle.trainedAt,
    trainSeconds: Math.round((Date.now() - started) / 1000),
    hyper: { ...HYPER, indianWeight: INDIAN_WEIGHT, textVocab: terms.length, l2: chosenL2[0], trees: bundle.meta.trees.length },
    data: {
      emscad: { rows: emscadRows, afterDedup: raw.length, train: count(of("train", "emscad")), val: count(of("val", "emscad")), test: count(of("test", "emscad")) },
      indian: { rows: indian.length, train: count(of("train", "indian")), val: count(of("val", "indian")), test: count(of("test", "indian")) },
    },
    shipped,
    ablation,
    featureImportance: FEATURE_KEYS.map((key, i) => ({ key, meanAbsShap: r3(imp[i]) })).sort((a, b) => b.meanAbsShap - a.meanAbsShap),
    topTerms: {
      fraud: [...terms].sort((a, b) => b.w - a.w).slice(0, 24).map((t) => ({ term: t.term, w: t.w })),
      legit: [...terms].sort((a, b) => a.w - b.w).slice(0, 24).map((t) => ({ term: t.term, w: t.w })),
    },
    samples: SAMPLES.map((s) => { const a = analyzeWith(bundle, s.text); return { id: s.id, score: a.score, band: a.band, pText: a.pText, pMeta: a.pMeta }; }),
  };

  fs.mkdirSync(OUT, { recursive: true });
  const modelJson = JSON.stringify(bundle);
  fs.writeFileSync(path.join(OUT, "verihire-model.json"), modelJson);
  fs.mkdirSync(PUBLIC, { recursive: true });
  fs.writeFileSync(path.join(PUBLIC, "verihire-model.json"), modelJson);
  fs.writeFileSync(path.join(OUT, "metrics.json"), JSON.stringify(out));
  const csv = (v: string) => `"${v.replace(/"/g, '""')}"`;
  fs.writeFileSync(path.join(OUT, "indian_augmentation.csv"), ["text,fraudulent,category,split", ...indian.map((x) => [csv(x.text), x.label, x.category, x.split].join(","))].join("\n"));

  const show = (label: string, m: ReturnType<typeof metrics>) => console.log(`  ${label.padEnd(34)} F1 ${m.flag.f1}  R ${m.flag.recall}  P ${m.flag.precision}  | high: F1 ${m.high.f1} R ${m.high.recall} P ${m.high.precision} | PR-AUC ${m.prAuc}  (n=${m.n}, fraud=${m.fraud})`);
  for (const set of ["emscadVal", "indianVal", "emscad", "indian"]) {
    console.log(`\n[${set}]`);
    show("text", shipped[set].text); show("meta", shipped[set].meta); show("fusion", shipped[set].fusion); show("fusion (EMSCAD-only training)", ablated[set].fusion);
  }
  console.log("\nSamples:", JSON.stringify(out.samples));
  for (const smp of SAMPLES) { const a = analyzeWith(bundle, smp.text); console.log(`  ${smp.id}: base ${a.baseline} risk: ${a.riskPhrases.map((x) => `${x.phrase} (+${x.pts})`).join(" | ")}\n     safe: ${a.safePhrases.map((x) => `${x.phrase} (${x.pts})`).join(" | ")}\n     rules: ${a.rules.filter((x) => Math.abs(x.pts) >= 1).map((x) => `${x.key}=${x.value} (${x.pts})`).join(" | ")}`); }
  console.log("Importance:", out.featureImportance.map((f) => `${f.key}=${f.meanAbsShap}`).join(" "));
  console.log("Top fraud terms:", out.topTerms.fraud.map((t) => t.term).join(" | "));
  console.log("Top legit terms:", out.topTerms.legit.map((t) => t.term).join(" | "));
  console.log(`Model size ${(fs.statSync(path.join(OUT, "verihire-model.json")).size / 1e6).toFixed(2)} MB, done in ${Math.round((Date.now() - started) / 1000)}s`);
}

main().catch((e) => { console.error(e); process.exit(1); });
