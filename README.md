# FridAI Web

[![CI](https://github.com/Jotis86/Fridai_web/actions/workflows/ci.yml/badge.svg)](https://github.com/Jotis86/Fridai_web/actions/workflows/ci.yml)

No-code ML that runs 100% in your browser, with data-quality checks, model comparison and reproducible export.
Load a CSV, train a model and see what to watch out for, **without your data leaving the browser**.

This is the browser version of [FridAI](https://github.com/Jotis86/FridAI) (previously a Streamlit app).

**Live demo:** https://fridai-web.vercel.app

![Results page: plain-language summary, metrics, confusion matrix and the Export notebook button](docs/results.png)

| Compare all models | Data-quality warnings |
|---|---|
| ![Leaderboard with a technical tie, the suggested model and the baseline](docs/leaderboard.png) | ![Warnings about a column that gives the answer away and an ID column](docs/warnings.png) |

| Explore | What if…? |
|---|---|
| ![Correlation matrix and strongest relationships](docs/explore.png) | ![How the churn probability changes with tenure](docs/what-if.png) |

Python (pandas + scikit-learn) runs inside the browser using [Pyodide](https://pyodide.org) in a Web Worker,
so the interface keeps responding while a model trains. The site is static and is hosted on Vercel; there is no server.

## What it does

1. **Data**: upload a CSV (comma, semicolon or tab separated) or pick one of the example datasets. You get a quality profile: column types, missing values, unique counts, and flags for ID, constant and date columns.
2. **Explore**: four views of the data:
   - **Columns**: each column's distribution (histogram and box plot with statistics and skewness for numbers, top categories for text);
   - **Correlations**: a Pearson/Spearman heatmap with the strongest pairs;
   - **Relationships**: a scatter plot with a trend line and optional colour by category;
   - **Outliers**: outliers per column, using the same IQR rule as the training option.
3. **Train**: pick the target column. Classification or regression is detected for you, and you can change it, and classification targets show their class balance. Then choose:
   - the features;
   - one of 4 algorithms per task (Random Forest, Logistic/Linear Regression, SVM/SVR, Gradient Boosting) with tunable parameters;
   - how missing numbers are filled (median or mean), scaling (none, standard, min-max or robust), category encoding (one-hot or ordinal) and outlier handling (IQR rule: keep, cap or remove, training rows only);
   - SMOTE class balancing;
   - the test-set size and k-fold cross-validation.

   **Before you train** lists likely mistakes in that setup, and **Compare all models** helps you choose the algorithm (both described below).

   Everything runs in one scikit-learn / imbalanced-learn `Pipeline` that is fitted on the training split only, so SMOTE and preprocessing are re-fitted inside each CV fold.
4. **Results**: a plain-language summary that compares the model with a naive baseline, the metrics, a confusion matrix or actual-vs-predicted chart, the score of each cross-validation fold, what SMOTE and outlier handling changed, permutation feature importance (the same method for every model), and a form to predict new cases. **What if…?** then varies one column across its range for that case and plots how the prediction (or class probability) changes, with the other columns held fixed.

### Model comparison

**Compare all models** trains the 4 algorithms of the task with default parameters on the same split and the same cross-validation folds, next to a naive baseline (most frequent class or average).

- Models are ranked by their cross-validation mean, not by the test score. The metric is accuracy (F1 macro when classes are more than 3:1 imbalanced) or R².
- Models within one standard deviation of the best are shown as a **technical tie**, and the simplest or fastest is suggested. If none clearly beats the baseline, none is recommended.
- Each model gets its recommended scaling unless you picked one, and the table shows which was used.
- You get a rough time estimate first and can cancel between models. SVM is skipped above 3,000 training rows for classification (counting the ones SMOTE adds) and 5,000 for regression, because it gets too slow in the browser.

### Data-quality checks

- **Before training**: a missing header row, columns that almost give the answer away (possible leakage), ID-like columns, classes over 10:1 imbalanced without SMOTE, too few rows per column or per class, and small test sets.
- **After training**: near-perfect models that rely on one column, models no better than the baseline, test scores well below cross-validation, misleading accuracy, and small test sets.

The thresholds are conservative and documented in `python/fridai/quality.py`. The checks look for common mistakes only: no warnings means that nothing was detected, not that the data is free of problems.

### Notebook export

**Export notebook** downloads a `.ipynb` that repeats the trained model with pandas and scikit-learn (plus imbalanced-learn if SMOTE was on): loading, split, preprocessing, pipeline, cross-validation, metrics and permutation importance. It shows its metrics next to the ones from the app.

It starts by printing the Python, pandas, scikit-learn and imbalanced-learn versions that produced the results, and warns if yours are different, because the numbers may change.

**What's in the file:** the names of your CSV and its columns, your settings and the metrics, but not the rows of your data. If the CSV has no header row, its first row is taken as the column names, so it does appear; you get a warning when those names look like numbers. The built-in example datasets are the exception: they are embedded so the notebook runs on its own.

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

The pinned versions are Pyodide **314.0.8**, which ships Python 3.14, pandas 3.0.2 and scikit-learn 1.8.0, plus imbalanced-learn 0.14.2, which is installed from PyPI with micropip at start-up. If that install fails, only SMOTE is disabled. The local test environment uses the same library versions.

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
- [x] More models and parameters, scaling, encoding, outliers, SMOTE, cross-validation
- [x] Interactive exploration (EDA)
- [x] What-if analysis
- [ ] Batch prediction
- [x] Model comparison with a naive baseline
- [x] Data-quality warnings before and after training
- [x] Export: reproducible notebook
- [ ] Export: `.pkl` model
- [x] CI (pytest + Playwright on every push)
- [ ] More example datasets, link from the portfolio
