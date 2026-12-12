# VeriHire AI

An explainable recruitment-fraud screening tool. Paste a job posting or upload a screenshot to get a 0–100 risk score, highlighted phrases and a structural red-flag checklist.

## Privacy-first static app

The model, text processing and screenshot OCR run in the browser. Posting text and images are not sent to a server. Recent scans and feedback are stored in that browser's local storage; clearing browser data removes them. The model JSON is downloaded from the same static site, and Tesseract.js may download its English OCR worker and language data from its configured CDN.

The app is exported as static files and can be hosted on Firebase's no-cost Spark plan. It does not require PostgreSQL, server API routes or Firebase App Hosting.

## Develop and build

```powershell
npm install
npm run dev
npm run typecheck
npm run lint
npm run build
```

`npm run build` creates the deployable static site in `out/`.

## Deploy to Firebase Hosting

The repository is configured for the `verihire-ai-siddhant-20261212` Firebase project:

```powershell
firebase login
firebase deploy --only hosting --project verihire-ai-siddhant-20261212
```

No billing upgrade is needed for static Hosting. Firebase CLI must be installed and authenticated with an account that can deploy to this project.

## Layout

| Path | What it is |
| --- | --- |
| `src/lib/verihire/preprocess.ts` | Cleaning, signal extraction, tokenizer and 15 forensic features |
| `src/lib/verihire/model.ts` | TF-IDF logistic regression, boosted trees, TreeSHAP and fusion |
| `src/lib/verihire/explain.ts` | Score decomposition into points per phrase and per rule |
| `src/lib/verihire/browser.ts` | Browser model loader and local inference |
| `scripts/train.ts` | Trains both branches, evaluates them and updates both model bundles |
| `scripts/indian-data.ts` | Synthetic Indian internship augmentation set generator |
| `model/` | Shipped model, metrics and augmentation data |
| `public/verihire-model.json` | Model bundle loaded by the static client |
| `extension/` | Legacy extension source; not included in the static-hosted product |

## Retrain

```powershell
npx tsx scripts/train.ts
```

The script downloads EMSCAD (~50 MB) to the OS temp directory on first run, trains on CPU, and rewrites `model/verihire-model.json`, `public/verihire-model.json`, `model/metrics.json` and `model/indian_augmentation.csv`. The `/model` page reads its metrics at build time.

## Model notes

- Branch A is a linear n-gram model trained in TypeScript, not a fine-tuned DistilBERT.
- Branch B is a from-scratch histogram GBDT with monotone constraints and exact path-dependent TreeSHAP.
- The Indian augmentation set is synthetic and should be replaced with collected postings.
- VeriHire is a screening aid, not proof. Verify recruiters using the company's official website; never pay to get hired.
