# FridAI Web

Train machine-learning models on your own CSV without writing code and **without your data leaving the browser**.
This is the browser version of [FridAI](https://github.com/Jotis86/FridAI) (previously a Streamlit app).

Python (pandas + scikit-learn) runs inside the browser using [Pyodide](https://pyodide.org) in a Web Worker,
so the interface keeps responding while a model trains. The site is static and is hosted on Vercel; there is no server.

## What the MVP does

1. **Data**: upload a CSV (comma, semicolon or tab separated) or pick one of the example datasets. You get a quality profile: column types, missing values, unique counts, and flags for ID, constant and date columns.
2. **Train**: pick the target column. Classification or regression is detected for you, and you can change it. Choose the feature columns and the size of the test set. The model is a Random Forest inside a scikit-learn `Pipeline`, which fills in missing values and one-hot encodes categories. The preprocessing is fitted on the training split only.
3. **Results**: a plain-language summary that compares the model with a naive baseline, the metrics, a confusion matrix or actual-vs-predicted chart, feature importance, and a form to predict new cases.

## Architecture

```
React UI (Vite + TS + Tailwind, Zustand, ECharts)
   │  Comlink messages (JSON)
   ▼
Web Worker → Pyodide → python/fridai/*   (pure functions, no UI code)
```

- `python/fridai/` holds the ML logic, which has no dependency on the UI. Every function returns JSON-serialisable dicts, and `session.py` is the only stateful entry point the worker calls.
- `src/worker/` loads Pyodide from the jsDelivr CDN, writes the `fridai` package into Pyodide's virtual filesystem and exposes typed functions through `api.ts`.
- `src/pages/` has one component per step.

The pinned versions are Pyodide **314.0.8**, which ships Python 3.14, pandas 3.0.2 and scikit-learn 1.8.0. The local test environment uses the same library versions.

## Development

```bash
npm install
npm run dev                # http://localhost:5173

# Python tests (same pandas / scikit-learn versions as Pyodide)
uv venv --python 3.14 .venv && uv pip install --python .venv -r requirements-dev.txt
npm run test:py

# End-to-end tests in a real browser (loads Pyodide from the CDN)
npx playwright install chromium
npm run test:e2e
```

## Deploy

Import the repository in Vercel. `vercel.json` sets the Vite build, so no configuration is needed.

## Roadmap

- [x] MVP: upload → profile → train (Random Forest) → evaluate → predict
- [ ] More models, scaling, SMOTE, cross-validation
- [ ] Interactive exploration (EDA)
- [ ] Batch prediction and what-if analysis
- [ ] Export: `.pkl` model and a reproducible notebook
- [ ] CI, more example datasets, link from the portfolio
