# VeriHire AI

Explainable recruitment-fraud scanner: paste a posting, upload a screenshot, or scan a job page
from the Chrome extension. Returns a 0–100 risk score, highlighted phrases and a rule checklist.

## Layout

| Path | What it is |
| --- | --- |
| `src/lib/verihire/preprocess.ts` | Cleaning, signal extraction, tokenizer, the 15 forensic features |
| `src/lib/verihire/model.ts` | Branch A (TF-IDF n-gram logistic regression), Branch B (boosted trees), exact TreeSHAP, fusion |
| `src/lib/verihire/explain.ts` | Score decomposition into points per phrase and per rule |
| `scripts/train.ts` | Trains both branches, evaluates, writes `model/` |
| `scripts/indian-data.ts` | Synthetic Indian internship augmentation set (generator) |
| `model/` | Shipped model, metrics, the augmentation CSV, Tesseract language data |
| `extension/` | Manifest V3 Chrome extension (served pre-configured from `/api/extension`) |
| `src/app/api/*` | `analyze`, `ocr`, `scans`, `extension` endpoints |

## Retrain

```
NODE_OPTIONS=--max-old-space-size=6144 npx tsx scripts/train.ts
```

Downloads EMSCAD (~50 MB) to the OS temp directory on first run, takes about two minutes on CPU,
and rewrites `model/verihire-model.json`, `model/metrics.json` and `model/indian_augmentation.csv`.
The `/model` page reads `metrics.json`, so it always shows the numbers of the shipped model.

## API

`POST /api/analyze` with `{ "text": "...", "source": "text" | "screenshot" | "extension", "clientId": "optional" }`
returns `{ id, saved, result }`. CORS is open on this endpoint so the extension can call it.

## Differences from the original brief

- Branch A is a linear n-gram model trained in TypeScript, not a fine-tuned DistilBERT. `TextModel`
  in `model.ts` is the seam where an ONNX transformer would plug in.
- Branch B is a from-scratch histogram GBDT with monotone constraints rather than the LightGBM library;
  SHAP values are exact path-dependent TreeSHAP.
- Everything (API, OCR, UI) runs in one Next.js app with PostgreSQL instead of FastAPI + Vite.
- The Indian augmentation set is synthetic and should be replaced with collected postings.
