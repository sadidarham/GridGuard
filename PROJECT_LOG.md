# GridGuard Project Log

Author: Arham Sadid Hossain. CS 746 Perspectives on Data Science, Fall 2026.

Dates come from the git commit history (`git log --date=short`). I worked with Claude (an AI assistant) for guidance, explanations, and code review throughout; AI use is also disclosed in the final report.

---

## 2026-11-05: Data exploration and first models

**Work completed**
- Set up the repository and virtual environment; downloaded the UCI dataset into `data/raw/`.
- Inspected the data (10,000 rows, 14 columns, no missing values, no duplicates).
- Exploratory analysis: class counts, box plots by stability, correlation heatmap.
- Split the data (stratified 80/20, seed 42) and trained Logistic Regression, Decision Tree, and Random Forest with initial settings.
- Wrote the first README.

**Files changed**
`notebooks/` (analysis notebook), `reports/figures/` (class counts, box plots, heatmap, model comparison, feature importance), `README.md`, `.gitignore`

**Commands used**
`git init`/`clone`, `python3 -m venv .venv`, `pip install -r requirements.txt`, `git add`, `git commit`, `git push`

**Results (test set, seed 42, initial settings)**
Accuracy: Logistic Regression 0.820, Decision Tree 0.792, Random Forest 0.928. Class balance 63.8% unstable / 36.2% stable.

**Problems encountered**
- A shell command glued two lines together in `.gitignore` (`data/raw/data/raw/`); fixed with `sed`.
- A placeholder was pasted literally into a `git clone` command; fixed by using the real URL.

**Decisions made**
- Removed `stab` (target leakage) and `p1` (redundant, `p1 = abs(p2+p3+p4)`).
- Unstable is the positive class; recall on unstable is the key metric.
- Raw data is kept out of git.

**Next step**
Confusion matrices, cross-validation, hyperparameter tuning.

---

## 2026-11-16: Tuning, evaluation, and reusable code

**Work completed**
- Confusion matrices for all three models.
- 5-fold cross-validation and grid search on the training set only (selected on F1).
- Tuned-model figures and results; 10-seed repeated-split evaluation.
- Decision-threshold analysis for the tuned Random Forest (threshold chosen on the training set using out-of-fold predictions and F2).
- Refactored into `src/` (`data_processing.py`, `train.py`, `evaluate.py`, `run.py`) and added leakage tests with pytest.
- Renamed the notebook to `gridguard_analysis.ipynb`; updated the README.

**Files changed**
`src/*.py`, `tests/test_data_processing.py`, `notebooks/gridguard_analysis.ipynb`, `reports/results_initial.csv`, `reports/results_tuned.csv`, `reports/seed_summary.csv`, `reports/figures/` (confusion matrices, tuned comparison, tuned feature importance, threshold trade-off), `requirements.txt`, `README.md`

**Commands used**
`.venv/bin/python -m src.run`, `.venv/bin/python -m src.run --initial`, `python -m pytest -q`, `git mv`

**Results (test set, seed 42, tuned)**
Accuracy: Logistic Regression 0.820, Decision Tree 0.852, Random Forest 0.930. Unstable recall: 0.886, 0.897, 0.961. Over 10 seeds the Random Forest averaged about 0.92 accuracy; seed 42 was slightly favorable. Threshold 0.40 raised Random Forest recall from 0.961 to 0.990 at the cost of more false alarms (FP 91 to 174).

**Problems encountered**
- `ImportError: cannot import name 'load_raw'`: the notebook had imported the module before it was written; fixed with Restart + Run All.
- `python: command not found` / `No module named 'pandas'`: the terminal was not using the virtual environment; fixed by calling `.venv/bin/python` directly.
- Two copies of the notebook after renaming with `git mv`; kept the newest file under the new name.

**Decisions made**
- Tune on the training set only; use the test set once after settings are fixed.
- Report the 10-seed means alongside the single seed-42 split.
- Treat the threshold as an operating-point choice, not a better model.

**Next step**
Fill gaps against the final report guidelines: histograms, outlier check, ROC-AUC, confidence intervals, environment details.

---

## 2026-11-29: Final additions before the report

**Work completed**
- Histograms of all 11 inputs, IQR outlier check, and a tau-vs-g scatter plot.
- ROC curves and AUC for the tuned models.
- Bootstrap 95% confidence intervals (1,000 resamples of the test set) for accuracy, recall, F1, and AUC.
- Recorded hardware and library versions; pinned `requirements.txt`; updated the README.

**Files changed**
`notebooks/gridguard_analysis.ipynb`, `reports/figures/histograms.png`, `reports/figures/scatter_tau_g.png`, `reports/figures/roc_curves.png`, `reports/ci_tuned.csv`, `requirements.txt`, `README.md`, `.gitignore`

**Commands used**
`git status`, `printf '\n.DS_Store\n' >> .gitignore`, `sw_vers`, `sysctl -n machdep.cpu.brand_string`, `sysctl -n hw.memsize`, `.venv/bin/python -m pip freeze`, `git add`, `git commit`, `git push`

**Results (tuned models, test set, seed 42)**
- All inputs are roughly uniformly distributed; the IQR check found 0 outliers.
- AUC: Logistic Regression 0.892, Decision Tree 0.920, Random Forest 0.985.
- 95% intervals for accuracy: Logistic Regression 0.802-0.836, Decision Tree 0.836-0.868, Random Forest 0.918-0.942. The Random Forest does not overlap with the others; Logistic Regression and Decision Tree overlap or touch.

**Problems encountered**
- `.DS_Store` (macOS junk file) was untracked; added to `.gitignore`.

**Decisions made**
- No outliers found, so none removed.
- Confidence intervals cover test-set sampling noise only; no paired significance test was run (stated as a limitation).

**Next step**
Write the final report (Times New Roman 12 pt, 1.5 spacing, 8-12 pages, PDF).
