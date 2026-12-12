// Stage 3 — the two model branches (inference side). Pure functions over plain JSON
// model objects so the training script can evaluate exactly what ships.
import type { Tok } from "./preprocess";

export interface TextModel {
  bias: number;
  /** term -> [idf, weight]; terms are unigrams ("fee") and bigrams ("registration fee") */
  vocab: Record<string, [number, number]>;
}

export interface Tree {
  /** feature index per node, -1 for leaves */
  f: number[];
  /** split threshold: go left when x[f] <= t */
  t: number[];
  l: number[];
  r: number[];
  /** leaf value (log-odds), already scaled by the learning rate */
  v: number[];
  /** cover: weighted number of training rows that reached the node */
  c: number[];
}

export interface GbdtModel {
  base: number;
  trees: Tree[];
}

export const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

/** term -> list of token positions where the n-gram starts */
export function ngrams(tokens: Tok[]): Map<string, number[]> {
  const map = new Map<string, number[]>();
  const add = (k: string, i: number) => {
    const hit = map.get(k);
    if (hit) hit.push(i);
    else map.set(k, [i]);
  };
  for (let i = 0; i < tokens.length; i++) {
    add(tokens[i].t, i);
    if (i + 1 < tokens.length) add(`${tokens[i].t} ${tokens[i + 1].t}`, i);
  }
  return map;
}

export interface TextPrediction {
  p: number;
  bias: number;
  /** sum of all term contributions in log-odds */
  sum: number;
  /** exact per-token share of the log-odds (weight x tf-idf, split over the tokens of each n-gram) */
  tokenLogit: Float64Array;
}

export function predictText(model: TextModel, tokens: Tok[]): TextPrediction {
  const grams = ngrams(tokens);
  const active: { pos: number[]; x: number; w: number; bigram: boolean }[] = [];
  let norm = 0;
  for (const [term, pos] of grams) {
    const entry = model.vocab[term];
    if (!entry) continue;
    const x = (1 + Math.log(pos.length)) * entry[0];
    norm += x * x;
    active.push({ pos, x, w: entry[1], bigram: term.includes(" ") });
  }
  norm = Math.sqrt(norm) || 1;
  const tokenLogit = new Float64Array(tokens.length);
  let sum = 0;
  for (const a of active) {
    const c = (a.w * a.x) / norm;
    sum += c;
    const share = c / a.pos.length;
    for (const i of a.pos) {
      if (a.bigram) {
        tokenLogit[i] += share / 2;
        tokenLogit[i + 1] += share / 2;
      } else tokenLogit[i] += share;
    }
  }
  return { p: sigmoid(model.bias + sum), bias: model.bias, sum, tokenLogit };
}

function leafOf(tree: Tree, x: ArrayLike<number>): number {
  let n = 0;
  while (tree.f[n] >= 0) n = x[tree.f[n]] <= tree.t[n] ? tree.l[n] : tree.r[n];
  return tree.v[n];
}

export function gbdtLogit(model: GbdtModel, x: ArrayLike<number>): number {
  let z = model.base;
  for (const tree of model.trees) z += leafOf(tree, x);
  return z;
}

const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const featCache = new WeakMap<Tree, number[]>();

function treeFeatures(tree: Tree): number[] {
  let feats = featCache.get(tree);
  if (!feats) {
    feats = [...new Set(tree.f.filter((f) => f >= 0))];
    featCache.set(tree, feats);
  }
  return feats;
}

/** E[tree(x) | the features in `mask` are known], path-dependent (cover-weighted) expectation. */
function conditional(tree: Tree, x: ArrayLike<number>, feats: number[], mask: number, n: number): number {
  const f = tree.f[n];
  if (f < 0) return tree.v[n];
  const l = tree.l[n];
  const r = tree.r[n];
  if ((mask >> feats.indexOf(f)) & 1) return conditional(tree, x, feats, mask, x[f] <= tree.t[n] ? l : r);
  const cl = tree.c[l];
  const cr = tree.c[r];
  return (cl * conditional(tree, x, feats, mask, l) + cr * conditional(tree, x, feats, mask, r)) / (cl + cr || 1);
}

export interface ShapResult {
  /** expected log-odds over the training data */
  base: number;
  /** exact Shapley value per feature in log-odds; base + sum(phi) == gbdtLogit(x) */
  phi: Float64Array;
  logit: number;
}

/**
 * Exact path-dependent TreeSHAP. Trees are shallow (<= 7 distinct features each), so the
 * Shapley sum is enumerated over every feature subset of each tree instead of using the
 * polynomial-time recursion — same values, simpler code.
 */
export function gbdtShap(model: GbdtModel, x: ArrayLike<number>, nFeatures: number): ShapResult {
  const phi = new Float64Array(nFeatures);
  let base = model.base;
  for (const tree of model.trees) {
    const feats = treeFeatures(tree);
    const m = feats.length;
    const size = 1 << m;
    const vals = new Float64Array(size);
    for (let mask = 0; mask < size; mask++) vals[mask] = conditional(tree, x, feats, mask, 0);
    base += vals[0];
    for (let i = 0; i < m; i++) {
      const bit = 1 << i;
      let acc = 0;
      for (let mask = 0; mask < size; mask++) {
        if (mask & bit) continue;
        let s = 0;
        for (let b = mask; b; b &= b - 1) s++;
        acc += ((FACT[s] * FACT[m - s - 1]) / FACT[m]) * (vals[mask | bit] - vals[mask]);
      }
      phi[feats[i]] += acc;
    }
  }
  let logit = base;
  for (const v of phi) logit += v;
  return { base, phi, logit };
}

/**
 * Converts log-odds contributions into probability units. (sigmoid(base+sum) - sigmoid(base)) / sum
 * is the exact average slope between the baseline and the prediction, so contributions scaled
 * by it add up exactly to p - p_baseline.
 */
export function slope(base: number, sum: number): number {
  const p0 = sigmoid(base);
  return Math.abs(sum) < 1e-9 ? p0 * (1 - p0) : (sigmoid(base + sum) - p0) / sum;
}

export const W_TEXT = 0.65;
export const W_META = 0.35;

export function fuse(pText: number, pMeta: number): number {
  return 100 * (W_TEXT * pText + W_META * pMeta);
}

export type Band = "low" | "caution" | "high";

export function bandOf(score: number): Band {
  const s = Math.round(score);
  return s <= 30 ? "low" : s < 70 ? "caution" : "high";
}
