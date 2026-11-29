# GridGuard: Power Grid Stability Prediction Using Machine Learning

Course project for CS 746 Perspectives on Data Science (Wichita State University, Fall 2026).
Author: Arham Sadid Hossain

## Overview

GridGuard uses supervised machine learning to classify a **simulated** decentralized electrical-grid condition as **stable** or **unstable**, based on participant reaction times, power production/consumption, and price-response values.

This is a course prototype. It uses simulated data from a single four-node grid and does **not** control real equipment or represent a real utility system. It is not production-ready and makes no claim about preventing real-world outages.

**Research question:** How accurately can machine-learning models predict whether a decentralized power-grid condition is stable or unstable using reaction times, power, and price-response data?

## Dataset

- **Name:** Electrical Grid Stability Simulated Data
- **Source:** UCI Machine Learning Repository, dataset ID 471 (DOI 10.24432/C5PG66)
- **Creator:** Vadim Arzamasov (2018)
- **Link:** https://archive.ics.uci.edu/dataset/471/electrical+grid+stability+simulated+data
- **Size:** 10,000 rows, 14 columns, no missing values, no duplicate rows

Each row is one simulated operating condition of a four-node star grid (one producer, three consumers).

| Columns | Meaning |
|---|---|
| `tau1`-`tau4` | Reaction time of the producer (1) and consumers (2-4) |
| `p1`-`p4` | Nominal power (producer positive, consumers negative) |
| `g1`-`g4` | Price elasticity of each participant |
| `stab` | Continuous stability value (**not used as an input**) |
| `stabf` | Label: `stable` or `unstable` (prediction target) |

Class balance: 6,380 unstable (63.8%) and 3,620 stable (36.2%).

All 11 input features are roughly uniformly distributed (reaction times about 0.5 to 10, consumer power about -2 to -0.5, price elasticity about 0.05 to 1), as expected from simulated data. A 1.5 x IQR check found 0 outlier values, so no rows or values were removed.

## Key Methodological Decisions

- **`stab` removed (target leakage).** `stabf` is derived directly from `stab` (positive = unstable, negative = stable). Including it would hand the model the answer. The code asserts that `stab` is never an input.
- **`p1` removed (redundant).** `p1 = abs(p2 + p3 + p4)`; verified across all rows (max difference about 6e-15, floating-point noise).
- **Stratified 80/20 train/test split** (`random_state=42`), so both sets keep the 63.8% / 36.2% class ratio.
- **Scaling inside a Pipeline** for Logistic Regression, so the scaler is fit on training data only.
- **Hyperparameters tuned on the training set only.** Grid search with 5-fold stratified cross-validation, selecting on F1. The test set was used once, after settings were fixed.
- **Positive class = unstable** (coded as 1), so precision and recall refer to the unstable class. A false negative (unstable predicted as stable) is treated as the more serious error.

Final input features (11): `tau1`-`tau4`, `p2`-`p4`, `g1`-`g4`.

## Results

Test-set results (2,000 held-out rows, unstable = positive class). One split, seed 42.

**Tuned models**

| Model | Accuracy | Precision | Recall | F1 | Missed unstable (FN) |
|---|---|---|---|---|---|
| Logistic Regression (C=0.1) | 0.820 | 0.840 | 0.886 | 0.862 | 145 |
| Decision Tree (max_depth=12, min_samples_leaf=20) | 0.852 | 0.875 | 0.897 | 0.886 | 132 |
| Random Forest (400 trees, min_samples_leaf=2) | 0.930 | 0.931 | 0.961 | 0.946 | 50 |

**Initial settings** (Logistic Regression C=1; Decision Tree max_depth=5, min_samples_leaf=20; Random Forest 200 trees, min_samples_leaf=5)

| Model | Accuracy | Precision | Recall | F1 | Missed unstable (FN) |
|---|---|---|---|---|---|
| Logistic Regression | 0.820 | 0.841 | 0.886 | 0.863 | 146 |
| Decision Tree | 0.792 | 0.822 | 0.861 | 0.841 | 178 |
| Random Forest | 0.928 | 0.928 | 0.962 | 0.945 | 48 |

**5-fold cross-validation on the training set (initial settings, mean ± std)**

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.815 ± 0.007 | 0.839 ± 0.006 | 0.878 ± 0.008 | 0.858 ± 0.006 |
| Decision Tree | 0.792 ± 0.012 | 0.803 ± 0.017 | 0.893 ± 0.021 | 0.845 ± 0.008 |
| Random Forest | 0.914 ± 0.008 | 0.913 ± 0.006 | 0.957 ± 0.007 | 0.935 ± 0.006 |

**10 random train/test splits (seeds 0-9), test-set mean ± std**

| Settings | Model | Accuracy | Unstable recall | F1 | Missed unstable (FN) |
|---|---|---|---|---|---|
| Initial | Logistic Regression | 0.813 ± 0.005 | 0.876 ± 0.008 | 0.857 ± 0.004 | 157.6 ± 10.4 |
| Initial | Decision Tree | 0.797 ± 0.011 | 0.873 ± 0.031 | 0.846 ± 0.010 | 162.6 ± 39.4 |
| Initial | Random Forest | 0.917 ± 0.008 | 0.957 ± 0.004 | 0.937 ± 0.006 | 54.4 ± 5.5 |
| Tuned | Logistic Regression | 0.813 ± 0.005 | 0.877 ± 0.008 | 0.857 ± 0.004 | 156.5 ± 10.2 |
| Tuned | Decision Tree | 0.854 ± 0.008 | 0.892 ± 0.007 | 0.886 ± 0.006 | 137.8 ± 8.7 |
| Tuned | Random Forest | 0.921 ± 0.007 | 0.957 ± 0.004 | 0.939 ± 0.005 | 54.4 ± 4.9 |

The tuned settings were chosen using the seed-42 training set, so the tuned rows are slightly optimistic on other seeds. The seed-42 split (tables above) was somewhat favorable compared with the 10-seed means.

**Decision threshold (tuned Random Forest, test set, seed 42)**

The default rule predicts "unstable" when the model's probability is at least 0.5. Lowering the threshold catches more unstable conditions at the cost of more false alarms. The threshold of 0.40 was chosen on the training set only, using out-of-fold predictions and the F2 score (which weights recall twice as much as precision), before looking at the test set.

| Threshold | Accuracy | Precision | Recall | F2 | Missed unstable (FN) | False alarms (FP) |
|---|---|---|---|---|---|---|
| 0.50 (default) | 0.930 | 0.931 | 0.961 | 0.955 | 50 | 91 |
| 0.40 | 0.906 | 0.879 | 0.990 | 0.965 | 13 | 174 |

This is the same model at a different operating point, not a better model. Whether 0.40 is preferable depends on how costly a missed unstable condition is compared with a false alarm, which this simulated data cannot say.

Baseline for context: always predicting "unstable" gives 63.8% accuracy.

**ROC-AUC (tuned models, test set, seed 42)**

AUC measures how well a model ranks unstable conditions above stable ones across all thresholds (0.5 = chance, 1.0 = perfect).

| Model | AUC |
|---|---|
| Logistic Regression | 0.892 |
| Decision Tree | 0.920 |
| Random Forest | 0.985 |

**95% bootstrap confidence intervals (tuned models, test set, seed 42)**

Computed by resampling the 2,000 test rows with replacement 1,000 times. This reflects test-set sampling noise only, not variation from different train/test splits.

| Model | Accuracy | Recall | F1 | AUC |
|---|---|---|---|---|
| Logistic Regression | 0.802 - 0.836 | 0.870 - 0.903 | 0.848 - 0.876 | 0.877 - 0.907 |
| Decision Tree | 0.836 - 0.868 | 0.878 - 0.913 | 0.872 - 0.899 | 0.906 - 0.932 |
| Random Forest | 0.918 - 0.942 | 0.950 - 0.971 | 0.936 - 0.955 | 0.981 - 0.988 |

The Random Forest intervals do not overlap with the other two models on any metric. The Logistic Regression and Decision Tree intervals overlap or touch, so this data does not clearly separate those two. All three models were scored on the same test rows, so a paired exact McNemar test was also run (seed 42 test set; rows where only one of the two models is right):

| Comparison | Only first right | Only second right | p-value |
|---|---|---|---|
| Logistic Regression vs Decision Tree | 173 | 239 | 0.0013 |
| Decision Tree vs Random Forest | 42 | 196 | < 0.001 |
| Random Forest vs Logistic Regression with squares and products | 40 | 96 | < 0.001 |

All three stay below 0.05 after a Bonferroni correction for three tests, so the differences are unlikely to be chance on this test set. They use the seed 42 split only, which was slightly favorable, so read them together with the 10-split results.

**Additional experiment: Logistic Regression with squares and pairwise products (77 features)**

Added after seeing the first results, to test whether nonlinear and interaction effects explain the Random Forest's lead. C = 1 was chosen by 5-fold cross-validation on the training set only (CV F1 0.952). This is an extra analysis, not part of the original three-model plan.

| Evaluation | Accuracy | Recall | F1 | AUC |
|---|---|---|---|---|
| Seed 42 test set (95% bootstrap interval) | 0.958 (0.948 - 0.966) | 0.968 (0.958 - 0.977) | 0.967 (0.960 - 0.973) | 0.990 (0.986 - 0.993) |
| 10 random splits, mean ± std | 0.940 ± 0.005 | 0.955 ± 0.005 | 0.953 ± 0.004 | 0.986 ± 0.002 |

Missed unstable conditions over 10 splits: 57.0 ± 6.7. Seed 42 scored higher than all ten other splits (0.932 to 0.945), so 0.940 is the number to quote. Its unstable recall is about the same as the Random Forest's (0.955 vs 0.957), so the gain comes mostly from fewer false alarms. The largest coefficients were the linear reaction-time terms (2.71 to 2.82) and price-elasticity terms (2.12 to 2.31), then products of one participant's own reaction time and price elasticity (tau2 x g2 = 1.43, tau3 x g3 = 1.34). Per-seed results are in `reports/poly_lr_seeds.csv`.

**Where the tuned Random Forest makes mistakes (test set, seed 42)**

Test rows were sorted into five equal groups by |stab|, the distance from the stability boundary. `stab` was used only after prediction to study the errors, never as an input.

| Distance from boundary | Closest fifth | 2nd | 3rd | 4th | Farthest fifth |
|---|---|---|---|---|---|
| Error rate | 27.0% | 7.0% | 0.75% | 0.5% | 0.0% |

About 77% of all errors (108 of 141) are in the closest fifth, so the model is almost never wrong far from the boundary.

**Observations**
- Reaction times (`tau1`-`tau4`) and price elasticities (`g1`-`g4`) show the strongest relationship with instability in the EDA, logistic coefficients, and Random Forest feature importance. Consumer power (`p2`-`p4`) contributes little.
- The Random Forest is the strongest model by a wide margin. Cross-validation and a 10-seed check agree, with a typical test accuracy of about 0.92 and unstable recall of about 0.96 (seed 42 was slightly favorable at 0.93).
- Tuning mainly helped the Decision Tree (accuracy 0.792 to 0.852); Logistic Regression and the Random Forest barely changed. The ranking of Logistic Regression vs the Decision Tree on recall is not stable across evaluations.
- The Random Forest's lead reflects nonlinear and interaction effects that a plain linear model cannot capture: Logistic Regression with squares and pairwise products reached 0.940 mean accuracy over 10 splits, above the Random Forest's 0.921, with about the same unstable recall.
- Feature importance describes what the model used, not what causes instability.

Figures are in `reports/figures/`: class counts, histograms, box plots by stability, tau-vs-g scatter plot, correlation heatmap, feature importance, model comparison, confusion matrices (initial and tuned versions), ROC curves, the error rate by distance from the stability boundary, and the decision-threshold trade-off. Result tables are saved as `reports/results_initial.csv`, `reports/results_tuned.csv`, `reports/ci_tuned.csv`, and `reports/poly_lr_seeds.csv`.

## Project Structure

```
GridGuard/
├── data/
│   ├── raw/            # original UCI file, never edited (not tracked by git)
│   └── processed/
├── notebooks/
│   └── gridguard_analysis.ipynb   # EDA, models, cross-validation, tuning, seeds, thresholds
├── src/
│   ├── data_processing.py         # load data, features, leakage checks, split
│   ├── train.py                   # model definitions (initial and tuned settings)
│   ├── evaluate.py                # metrics and confusion counts
│   └── run.py                     # run the whole pipeline from the terminal
├── tests/
│   └── test_data_processing.py    # leakage, redundancy, and split checks
├── reports/
│   └── figures/
├── requirements.txt
└── README.md
```

## How to Run

```bash
git clone https://github.com/sadidarham/GridGuard.git
cd GridGuard
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# download the raw data from UCI
mkdir -p data/raw
curl -L -o data/raw/grid_stability.zip "https://archive.ics.uci.edu/static/public/471/electrical+grid+stability+simulated+data.zip"
unzip data/raw/grid_stability.zip -d data/raw

# run the pipeline (tuned settings; add --initial for the initial settings)
python -m src.run

# run the checks
python -m pytest -q
```

The notebook (`notebooks/gridguard_analysis.ipynb`) expects `data/raw/Data_for_UCI_named.csv` and walks through the analysis step by step.

## Limitations

- The data is **simulated** and generated from fixed mathematical assumptions; features are sampled independently (near-zero correlation between them), unlike real grid telemetry.
- It covers **one four-node star grid**, so results will not automatically generalize to other grid structures or real grids.
- Headline test results use **one train/test split (seed 42)**, which was slightly favorable; a 10-seed check gives somewhat lower means with small spreads. Bootstrap 95% intervals are reported for the seed-42 test set (test-set sampling noise only), and paired McNemar tests were run on the seed-42 split only; tuned settings were chosen on the seed-42 training set.
- Models are not calibrated for real operational use, and this project does not include voltage, frequency, weather, demand, or time-series data.

## Status

Completed: data acquisition, inspection, EDA (including histograms, outlier check, scatter plot), leakage-safe preprocessing, three models with test-set evaluation, 5-fold cross-validation, hyperparameter tuning, 10-seed check, decision-threshold analysis, ROC-AUC, bootstrap confidence intervals, paired McNemar tests, error analysis, an interaction-feature experiment, feature importance, reusable `src/` pipeline, leakage tests.

Still to do: final report.

## Environment

Results were produced on a MacBook Pro (Apple M3 Pro, 18 GB memory, macOS 27.2) in a Python 3.14.8 virtual environment, with all random seeds fixed (`random_state=42` for the main split, seeds 0-9 for the repeated-split check). Key library versions:

| Library | Version |
|---|---|
| pandas | 3.1.1 |
| NumPy | 2.5.4 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.2 |
| seaborn | 0.13.2 |
| joblib | 1.6.0 |
| pytest | 9.2.0 |

`requirements.txt` pins these versions. All models train in seconds on this machine; no GPU is used.

## Tools

Python, pandas, NumPy, matplotlib, seaborn, scikit-learn, Jupyter, Git/GitHub.
