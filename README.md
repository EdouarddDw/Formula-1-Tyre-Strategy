# Formula 1 Tyre Strategy

S403011 Machine Learning project (UNIGE),
[Kaggle class competition](https://www.kaggle.com/competitions/s-403011-ml-project-formula-1-tyre-strategy).
From the laps of a Formula 1 race up to a cut at 30–50% of its distance, we predict for each car
the probability of the tyre it fits at its next pit stop: `SOFT`, `MEDIUM`, `HARD`,
`WET_OR_INTER`, or `NONE` (no further stop). The metric is the multi-class log loss (lower is
better; uniform guessing scores 1.609). Our final model averages the probabilities of three models:
0.5 logistic regression + 0.3 XGBoost + 0.2 neural network. It scores **1.0819 on Kaggle**, and
1.0140 ± 0.112 in cross-validation grouped by race, 1.0521 ± 0.153 grouped by circuit.

**Contents:** [Reproduce](#reproduce-the-final-submission) · [Layout](#repository-layout) ·
[The task](#the-task) · [Pipeline](#how-the-pipeline-works) · [Validation](#validation) ·
[Models](#models) · [Evaluate and submit](#evaluate-and-submit) · [Results](#results) ·
[What we learned](#what-we-learned) · [Setup](#setup) · [Troubleshooting](#troubleshooting)

## Reproduce the final submission

You need [uv](https://docs.astral.sh/uv/) and a Kaggle API token of an account that joined the
competition (details in [Setup](#setup)). From the repo folder:

```bash
uv sync                                  # installs the exact package versions of uv.lock
cp .env.example .env                     # then paste your Kaggle token in .env
uv run python scripts/make_final.py      # writes submissions/final_submission.csv
```

The data is downloaded on the first run and cached. The command takes about 3 minutes on an Apple
M3 laptop. It also prints the largest difference to the committed `submissions/final_submission.csv`
(0 on our machine; another processor can give tiny rounding differences).

Our last two submissions scored a bit better on Kaggle (1.0688 and 1.0686). `reproducibility.py`
rebuilds these two and the final model, and compares each with the file we uploaded:

```bash
uv run python reproducibility.py         # writes submissions/reproduced_<name>.csv
```

Both use `result_status`, a column of the test set that is only known after the race. The final model
does not use it.

## Repository layout

```
├── src/
│   ├── config.py               constants: seed, class order, cut range, paths
│   ├── data.py                 Kaggle download and loading
│   ├── target.py               official target definition (from Kaggle, unchanged)
│   ├── features.py             build_features(): features shared by all models
│   ├── race_features.py        extra features of the last two submissions
│   ├── late_blends.py          the last two submissions: look-ahead blend, two-stage blend
│   ├── validation.py           simulated test cut and CV folds
│   ├── metrics.py              official log loss, accuracy, confusion and calibration plots
│   └── models/
│       ├── __init__.py         MODELS registry: name -> class
│       ├── common.py           training window, calibration and design matrices
│       ├── baselines.py        prior, transition
│       ├── logreg.py           logreg
│       ├── xgboost_model.py    xgboost
│       ├── mlp.py              mlp
│       ├── random_forest.py    random_forest
│       ├── res_catboost.py     res_catboost
│       ├── ensemble.py         ensemble
│       └── robust.py           robust, weather_table (experimental)
├── reproducibility.py          rebuild the final model and the last two submissions
├── evaluate.py                 cross-validate one model, log it to results/results.csv
├── predict.py                  fit one model on all training races, write a submission
├── scripts/
│   ├── make_final.py           rebuild the final submission
│   ├── blend.py                average submission files
│   ├── blend_check.py          choose blend weights on out-of-fold predictions
│   ├── make_report_figures.py  figures of the report
│   ├── make_report_tables.py   tables of the report
│   ├── make_blend_diagnostics.py  diagnostic figures and numbers of the 3-way blend
│   ├── shift_check.py          train/test shift diagnostics
│   └── regime_breakdown.py     loss per weather regime
├── notebooks/EDA.ipynb         exploratory data analysis
├── report/                     report text, figures and tables
├── results/                    results.csv (log of CV runs), plots and diagnostics
├── submissions/                the final model and the last two submissions (others are not committed)
└── pyproject.toml, uv.lock     pinned dependencies
```

## The task

Lap-by-lap data of F1 races 2018–2026: **95 training races** (complete) and **92 test races**
(cut part-way through). The two sets contain different races.
For each car still running at the test cut, predict the probability of the compound it fits at
its **next** pit stop after its last visible lap:

| Class | Meaning |
|---|---|
| `SOFT`, `MEDIUM`, `HARD` | next dry compound, **relative to that race** (softest / middle / hardest of the three brought) |
| `WET_OR_INTER` | next tyre is intermediate or wet |
| `NONE` | no further pit stop: drives to the flag on the current tyres |

**Metric: multi-class log loss** (lower is better). We are scored on probabilities, not on the
predicted class, so calibration matters as much as ranking, and a single confident miss
(p ≈ 0 for the true class) dominates the score.

**Scored rows:** only cars that *finish* the race and have a known target. Cars that retire
after the cut still need a row in the submission but are ignored. There is a single public
leaderboard (no private split), so it is easy to overfit.

Key facts we checked in the data:

- **Official test cut:** each test race is cut when the leader finishes a lap between 30% and
  50% of the race (fraction `u ~ U(0.3, 0.5)` per race). Every car shows only the laps it had
  finished by then, so lapped cars show fewer laps.
- `*_Lplus14` columns (weather / safety car 14 laps ahead) are look-ahead features that
  Kaggle provides on purpose, even past the cut. Using them is allowed.
- `result_status` / `classified` (final race outcome) are present in test. 157 of the 1,740
  submission cars did not finish, so their rows are not scored.
- Submission `id = race_id + "_" + driver_code` (e.g. `2018_02_ALO`), 1,740 rows sorted by
  id. The 74 test cars missing from `sample_submission` retired before the cut.

## How the pipeline works

```
train_laps.parquet ──► add_next_compound (src/target.py, official)   target on the FULL race
                         │
                         ▼
               get_folds (src/validation.py)        grouped CV (race, circuit or chrono)
               ├─ train_df: all laps of the training races with a known target
               └─ eval_df : held-out races, cut at random u ∈ [0.3, 0.5] like the test set,
                            one row per car at its last visible lap (× n_cuts)
                         │
                         ▼
               model = build(name, **params).fit(train_df, y)        (src/models/)
               p = model.predict_proba(eval_df)                      columns in CLASSES order
                         │
                         ▼
               log_loss(y, p)  (src/metrics.py)  ──►  results/results.csv (+ plots)

predict.py: fit on all train races ──► each test car's last visible lap ──► predict
            ──► check against sample_submission ──► submissions/<model>_<date>.csv
scripts/make_final.py: the same steps for three models ──► weighted average ──► final_submission.csv
```

Three rules hold everywhere:

1. **Class order** is `CLASSES = ["SOFT", "MEDIUM", "HARD", "WET_OR_INTER", "NONE"]`
   (`src/config.py`): model outputs, metrics and submission all use it.
2. **The target is computed on the full race first, then the race is cut.** Never the other
   way around: a cut race does not show the future stop.
3. **Never split one race across train and evaluation.** Laps of the same car are nearly
   identical, so a random split leaks.

## Validation

`src/validation.py` copies how Kaggle builds the test set. For each held-out race and a random
fraction `u ~ U(0.3, 0.5)`:

1. The cut is the moment the leader finishes the first lap `k ≥ u · scheduled_laps`.
2. Each car keeps the laps it had finished by then; its last kept lap is the row we predict.
3. Cars that retired before the cut, or whose target is unknown, are dropped (not scored on Kaggle).

Each held-out race is cut 5 times. Measuring `u` in laps (`mode="laps"`) matches the test set: the
leader's last visible lap there is always between 30.0% and 50.0% of the scheduled laps.

| Scheme (`--cv`) | Split | Question it answers |
|---|---|---|
| `race` (default) | 5 folds grouped by race (76 train / 19 held-out races) | new races, known circuits |
| `circuit` | 5 folds grouped by circuit | circuits never seen in training |
| `chrono` | one split: train on 2018–2024, evaluate on 2025–2026 | future seasons |

The simulated cuts are the same in all schemes. Scores are the mean ± standard deviation over the
folds (`chrono` has a single split).

Class shares at the cut differ strongly from those over all laps, so models train on laps near the
cut window, not on full races:

| | SOFT | MEDIUM | HARD | WET_OR_INTER | NONE |
|---|---|---|---|---|---|
| simulated cut | 16.4% | 23.8% | 34.6% | 2.9% | 22.3% |
| `sample_submission` default values | 16.2% | 23.7% | 33.3% | 2.7% | 24.1% |
| all training laps | 12.1% | 16.7% | 25.5% | 2.0% | 43.7% |

`uv run python -m src.validation` prints these checks.

⚠️ Use `src.metrics.log_loss`, not `sklearn.metrics.log_loss`: sklearn assumes alphabetical
columns and silently gives wrong scores for our class order.

## Models

Every model is an sklearn-style estimator: `fit(X, y)` takes the laps table with all features, and
`predict_proba(X)` returns the five probabilities in `CLASSES` order. CV log loss with default
parameters unless stated:

| Name | Idea | Race CV | Circuit CV |
|---|---|---|---|
| `prior` | constant class shares at the cut | 1.4650 | 1.5052 |
| `transition` | P(next \| current compound, stint), smoothed | 1.2888 | 1.3404 |
| `logreg` | multinomial logistic regression with splines and interactions | 0.9437 | 0.9981 |
| `logreg`, old configuration **(final, 0.5)** | same, with the features and design used before PR #12 | 1.0148 | 1.0645 |
| `xgboost`, `max_depth=3, n_bags=5` **(final, 0.3)** | shallow regularised trees, no circuit / team / season columns | 1.0684 | 1.1071 |
| `mlp`, `feature_set="base"` **(final, 0.2)** | bagged one-layer neural network on the old features | 1.0380 | 1.0648 |
| `mlp` | same network on all features | 0.9687 | – |
| `random_forest` | forests bagged by race | 1.0431 | 1.1030 |
| `res_catboost` | CatBoost correcting the logistic regression | 0.9271 | –¹ |
| `ensemble` | 0.5 logreg + 0.3 res_catboost + 0.1 mlp + 0.1 random_forest | 0.9319 | –¹ |
| `robust` (experimental) | two-stage logistic regression mixed with a weather table | 1.0438 | 1.0942 |
| `weather_table` (experimental) | that weather table alone | 1.2917 | 1.3412 |

¹ Cannot be fitted: one CatBoost bag of the circuit folds has no `WET_OR_INTER` row.

All parameters are documented in the class docstrings. To add a model, write a class with `fit` /
`predict_proba` in `src/models/` and register it in `MODELS` (`src/models/__init__.py`);
`evaluate.py` and `predict.py` then find it by name.

## Evaluate and submit

```bash
# Cross-validate (appends one row to results/results.csv)
uv run python evaluate.py --model logreg                 # race CV: 0.94367
uv run python evaluate.py --model logreg --cv circuit    # or --cv chrono

# The old logistic regression of the final blend (race CV: 1.01475)
uv run python evaluate.py --model logreg --params '{"feature_set": "base", "design": "old", "out_lo": null, "out_hi": null, "calib_rows": "all", "C": 0.03}'

# Fit on all training races and write submissions/<model>_<date>.csv
uv run python predict.py --model logreg
```

`evaluate.py --save-plots` also saves the confusion matrix and calibration curves in `results/`.
`predict.py` checks ids, order, columns and probabilities before writing. Each script describes its
options with `--help`.

## Results

All our Kaggle submissions, best first. CV is the log loss of the submitted configuration (race CV /
circuit CV); only the first three files are committed (in `submissions/`).

| File | Model | Race CV | Circuit CV | Kaggle |
|---|---|---|---|---|
| `best_submission.csv` | two-stage blend: 0.5 logreg + 0.5 two-stage XGBoost, rain correction | 0.9437 | 0.9927 | 1.0686 |
| `look_ahead_submission.csv` | look-ahead blend: 0.4 logreg + 0.4 XGBoost + 0.2 MLP | 0.9854 | 1.0335 | 1.0688 |
| `final_submission.csv` (= `cand1_3way.csv`) | **3-way blend: 0.5 old logreg + 0.3 XGBoost (5 bags) + 0.2 MLP** | 1.0140 | 1.0521 | **1.0819** |
| `blend_oldlogreg70_robustxgb30.csv` | 2-way blend: 0.7 old logreg + 0.3 XGBoost (`max_depth=3`) | 1.0096 | 1.0533 | 1.0829 |
| `cand_testlaps.csv` | 3-way blend, also trained on labelled test laps | ≈ 1.003 | ≈ 1.047 | 1.0876 |
| `logreg_2026-12-09.csv` | old logreg | 1.0148 | 1.0645 | 1.1017 |
| `logreg_probeB_2026-12-16.csv` | probe B: current logreg with the old design | 0.9746 | 1.0153 | 1.1165 |
| `ensemble_2026-12-10.csv` | 4-model ensemble | 0.9374² | –¹ | 1.1282 |
| `logreg_probeA_2026-12-16.csv` | probe A: current logreg without the PR #12 features | 0.9868 | 1.0507 | 1.1332 |
| `logreg_2026-12-16.csv` | current logreg | 0.9437 | 0.9981 | 1.1548 |
| `res_catboost_2026-12-10.csv` | residual CatBoost | 0.9289² | –¹ | 1.1814³ |
| `transition_2026-11-27.csv` | transition table (`alpha=5`) | 1.2661 | 1.2978 | 1.3669 |

² Score at submission time, before the CatBoost leakage fix (now 0.9319 and 0.9271).
³ `report/rapport.md` mentions another residual CatBoost file, sent on 17 December after that fix:
Kaggle 1.221.

## What we learned

- **Better CV did not mean a better leaderboard score.** Our best CV models (residual CatBoost 0.929,
  ensemble 0.937, current logreg 0.944) score 1.13–1.18 on Kaggle, worse than the old logreg
  (CV 1.015, Kaggle 1.102). Circuit CV has the same problem: it ranks the old logreg last of
  the four logistic regressions, Kaggle ranks it first.
- **PR #12 caused the gap.** It added features and a richer design: CV improved from 1.015 to 0.944,
  Kaggle worsened from 1.102 to 1.155. Undoing one part at a time recovers part of the loss: 1.133
  without the new features (probe A), 1.117 with the old design (probe B).
- **What transfers:** few features, rigid models, and averaging models of different families. The
  blends gain about 0.02 on Kaggle over the old logreg alone, although XGBoost and the MLP are each
  worse than it in CV.
- **What did not help:** the `robust` model (best race CV 1.022) and a logistic regression without
  circuit, team and season (1.027) are both worse in race CV than the old logreg (1.015), so we did
  not submit them.
  Rescaling the blend with a temperature fitted on the other folds gains 0.002 in race CV and loses
  0.007 in circuit CV.
- **Labelled test laps:** training on the pit stops already visible in the test races improved CV
  (1.014 to about 1.003) but not Kaggle (1.0876 vs 1.0819). These laps are biased towards early stops
  and never have the class `NONE`.

With 92 test races, small leaderboard differences (such as 1.0819 vs 1.0829) are within noise. We
also used the leaderboard to compare configurations, so 1.0819 is a slightly optimistic estimate.

## Setup

### 1. Install uv

We use [uv](https://docs.astral.sh/uv/) to manage Python and the packages, so everyone
gets exactly the same versions (they are pinned in `uv.lock`).

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

(Or `brew install uv` / `pip install uv`.)

### 2. Install the dependencies

From the repo folder:

```bash
uv sync
```

This creates a `.venv/` folder with the right Python packages. You don't need to activate it:
prefix commands with `uv run` (e.g. `uv run python -m src.data`). If you prefer, activate it
with `source .venv/bin/activate` (macOS/Linux) or `.venv\Scripts\activate` (Windows), and
select `.venv` as the interpreter in VS Code / Jupyter.

To add a new package, use `uv add <package>` (not `pip install`) so it ends up in
`pyproject.toml` and `uv.lock` for everyone. Commit both files.

### 3. Get access to the Kaggle data

1. Create a [Kaggle](https://www.kaggle.com) account (or log in).
2. Open the [competition page](https://www.kaggle.com/competitions/s-403011-ml-project-formula-1-tyre-strategy)
   and **join the competition / accept the rules**. Without this the download fails with a
   403 / permission error.
3. Go to **Settings → API** ([kaggle.com/settings](https://www.kaggle.com/settings)) and click
   **Generate New Token**. Copy the token.

### 4. Add your API token

Copy the template and paste your token in it:

```bash
cp .env.example .env
```

`.env` should look like:

```
KAGGLE_API_TOKEN=your_kaggle_api_token_here
```

`.env` is in `.gitignore`. **Never commit it** — the token is personal.

### 5. Check that it works

```bash
uv run python -m src.data
```

The first run downloads the files (cached afterwards, under `~/.cache/kagglehub/`) and prints
the shape of each dataset.

## Troubleshooting

- **401 / unauthenticated**: `.env` is missing, is not in the repo root, or the token is wrong.
  Generate a new token and try again.
- **403 / forbidden**: you haven't joined the competition / accepted the rules on Kaggle.
- **`ModuleNotFoundError`**: run `uv sync`, and make sure you run with `uv run` or with
  `.venv` activated / selected as the interpreter.
- **Not using uv?** In a virtual environment, run
  `pip install catboost kagglehub pandas pyarrow python-dotenv matplotlib scikit-learn scipy xgboost` (the list in `pyproject.toml`).
  The versions won't be pinned like they are with `uv.lock`.
