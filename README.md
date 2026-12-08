# Predictive Maintenance: Will a Machine Fail?

Predicting machine failures, and their type, from sensor readings, with a pipeline
built together with an AI coding agent (Claude Code).
FIN 410 Data Mining, Project 2, NJIT, Fall 2026.

**Team:** Joshua Castaneda (individual project; did every part: data, modeling, evaluation, repository, report and slides)

---

## 1. The problem

Machines break down without warning, and unplanned downtime costs far more than a
scheduled repair. The same idea drives fleet and vehicle maintenance: service the
machine *before* it breaks. This project asks:

1. **Task A – Predict:** will this machine cycle end in a failure? (yes / no)
2. **Task B – Classify:** if it fails, which type of failure is it?
3. **Task C – Discover:** which sensor readings drive failures?

**The main challenge is that failures are rare.** Only 339 of 10,000 cycles (3.4%) fail.
A model that always says "no failure" is 96.6% accurate and catches zero failures,
so accuracy is the wrong yardstick. Success is measured with **recall** (share of real
failures caught), **F1** and **ROC-AUC**, against simple baselines.

## 2. The dataset

| | |
|---|---|
| Name | AI4I 2020 Predictive Maintenance Dataset (Matzka, 2020) |
| Source | UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset |
| License | CC BY 4.0. Redistribution is allowed with attribution, so the CSV is included in `data/raw/` |
| Size | 10,000 rows × 14 columns, 522 KB, no missing values, no duplicates |
| Machine | A simulated milling machine. The data is **synthetic**, built to mirror real industrial data |
| Inputs | Product quality type (L 60% / M 30% / H 10%), air temperature, process temperature, rotational speed, torque, tool wear |
| Labels | Machine failure (339 = 3.4%) and 5 failure types: heat dissipation 115, overstrain 98, power 95, tool wear 46, random 19 |

Label quirks found during data understanding (`results/tables/data_overview.json`):
9 failures have no failure type, 18 of the 19 random-failure flags are on cycles that
did **not** fail, and 24 failures have more than one type.

## 3. Approach

`run_all.py` runs six steps in order (code in `src/`):

| Step | Script | What it does |
|---|---|---|
| 0 | `download_data.py` | Checks the CSV's SHA-256 checksum (downloads it from UCI only if it is missing) |
| 1 | `data_understanding.py` | Summary tables, class balance, failure types, distributions, correlations |
| 2 | `preprocessing.py` | Clean names, encode type L/M/H as 0/1/2, add 3 physics features (temperature gap, power = torque × speed, tool wear × torque), drop IDs and the failure-type flags (label leakage), stratified 80/20 split (seed 42) |
| 3 | `train_failure_model.py` | **Task A.** Compares logistic regression, random forest and XGBoost, each with no balancing / class weights / SMOTE, using stratified 5-fold CV on the training set. Tunes the decision threshold on out-of-fold predictions (best F1 with recall ≥ 80%), picks the model on CV only, then scores the untouched test set once, with bootstrap confidence intervals |
| 4 | `failure_type_model.py` | **Task B.** One yes/no classifier per failure type on the 339 failed cycles, evaluated with repeated stratified 5-fold CV (5 × 5) |
| 5 | `explain.py` | **Task C.** SHAP values for the final model and an analysis of which failures it missed |

### How the small number of failures was handled

The test set has only **68 failures** (one failure = 1.5 points of recall), and some
failure types have even fewer examples. The project deals with this in six ways:

1. **Stratified splitting** everywhere, so every fold and the test set keep the 3.4% failure rate.
2. **Imbalance handling compared, not assumed:** class weights and SMOTE vs. nothing. SMOTE runs *inside* the pipeline, so synthetic rows are only created from training folds and never reach the data being scored.
3. **Threshold tuning on out-of-fold training predictions**, never on the test set.
4. **Model selection on cross-validation only.** The test set is used once, at the end.
5. **Bootstrap 95% confidence intervals** (2,000 resamples) show how much the test numbers could move.
6. **Repeated CV for failure types** (25 fits each) instead of one split. Random failures (1 example among failed cycles) are reported, not modeled.

## 4. Results

### Task A – will it fail? (test set: 2,000 cycles, 68 failures)

Selected by cross-validation: **random forest, no balancing, threshold 0.61**.

| Model (test set) | Recall | Precision | F1 | ROC-AUC | Accuracy |
|---|---|---|---|---|---|
| Always "no failure" (baseline) | 0.000 | 0.000 | 0.000 | 0.500 | 0.966 |
| Logistic regression + class weights (baseline) | 0.853 | 0.213 | 0.341 | 0.939 | 0.888 |
| **Random forest (final)** | **0.779** | **0.964** | **0.862** | **0.977** | **0.992** |
| 95% bootstrap interval of the final model | 0.68 – 0.88 | 0.91 – 1.00 | 0.79 – 0.92 | 0.95 – 1.00 | 0.987 – 0.995 |

* Final confusion matrix: **53 of 68 failures caught**, only **2 false alarms** among 1,932 normal cycles.
* Proposal targets: ROC-AUC ≥ 0.95 **met** (0.977). Recall ≥ 0.80 **met in cross-validation (0.80) but missed narrowly on the test set (0.78)**. The 95% interval (0.68–0.88) includes 0.80. With 68 test failures, the gap is about one failure.
* Cross-validation (training set, 5 folds): ROC-AUC 0.978 ± 0.014, out-of-fold F1 0.886.
* The three physics features help: random forest out-of-fold F1 rose from 0.69 (6 raw inputs) to 0.89 (`taskA_feature_ablation.csv`).
* Class weights and SMOTE did **not** help the tree models (CV F1 0.87 and 0.82 vs 0.89 without balancing). Tuning the threshold did the same job.
* All 10 model configurations are in `results/tables/taskA_cv_results.csv` and `taskA_test_results.csv`. XGBoost without balancing scored slightly higher on the test set (F1 0.868), but it was not chosen. The model was picked by cross-validation before looking at test results, and was not switched afterwards.

### Task B – which failure type? (339 failed cycles, 5 × 5 repeated CV)

| Failure type | Examples | Random forest F1 (mean ± SD) | Logistic regression F1 |
|---|---|---|---|
| Heat dissipation | 115 | 0.982 ± 0.016 | 0.941 |
| Overstrain | 98 | 0.984 ± 0.025 | 0.941 |
| Power | 95 | 0.988 ± 0.019 | 0.924 |
| Tool wear | 46 | 0.887 ± 0.069 | 0.751 |
| **Macro average** | | **0.960** | 0.889 |

The rarest modeled type (tool wear) is the hardest and the most variable.
Random failures appear in only 1 failed cycle and are random by design, so they are not modeled.

### Task C – what drives failures? (SHAP, test set)

* Strongest drivers: **rotational speed** (low speed raises risk), **temperature gap** (a small gap raises risk) and **tool wear × torque** (high strain raises risk). These match the physical failure rules of the machine.
* **Every tool-wear failure in the test set was missed (9 of 9).** 45 of the 46 tool-wear failures happen after 200 minutes of wear, but 678 healthy cycles also run past 200 minutes, so sensor readings cannot tell which worn tool will fail. The other misses: 4 of 28 heat-dissipation failures and the 2 failures with no recorded type.

All figures are in `results/figures/`, all tables in `results/tables/`, the headline numbers in `results/metrics.json`, and the final model in `models/failure_model.joblib`.

## 5. Reproduce everything from a fresh clone

Tested from a fresh clone with **Python 3.13.18** and **Python 3.12.3** (Linux); both runs reproduced every table, figure and the model exactly.
No API keys, secrets or internet access are needed.
The full run takes about **3–4 minutes** on a laptop CPU, so no "quick" mode is required.

```bash
git clone https://github.com/Joshua-Castaneda/predictive-maintenance-ai4i.git
cd predictive-maintenance-ai4i

python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

pip install -r requirements.txt
python run_all.py
```

`run_all.py` rewrites everything in `results/` and `models/`. To check that you got the
same numbers, run `git diff --stat results/` after the run. If the run reproduced the
results, the tables and `metrics.json` are unchanged.

* All randomness is fixed with one seed (`SEED = 42` in `src/config.py`): the split, CV folds, SMOTE, the models and the bootstrap. Models use a single thread, so results do not depend on the number of CPU cores.
* All paths are relative to the repository (`src/config.py`).
* `requirements.txt` pins the direct dependencies. `requirements-lock.txt` is the full `pip freeze` of the environment used.
* Each step can also run alone, for example `python -m src.train_failure_model`, but it needs the outputs of the steps before it.

### Or run it in Google Colab

`notebooks/Predictive_Maintenance_AI4I.ipynb` is a self-contained version of the same
pipeline (the same code as `src/`, cell by cell, with the figures and tables shown inline).
Open it in [Google Colab](https://colab.research.google.com) (File → Upload notebook) and
choose **Runtime → Run all**. The first cell installs the pinned library versions; if it
changes any, Colab restarts once and you choose **Run all** again. It downloads the data
from UCI, takes about 4–5 minutes, and reproduces exactly the numbers above. (Tested in a
fresh Python 3.12 environment: every table, figure and `metrics.json` matched.)

## 6. Repository layout

```
run_all.py                 single entry point
notebooks/                 Google Colab version of the full pipeline
src/                       pipeline code (config, data, preprocessing, models, explanation)
data/raw/ai4i2020.csv      dataset (CC BY 4.0), see data/README.md
results/figures/           13 figures
results/tables/            CSV/JSON tables behind every number in this README
results/metrics.json       headline numbers
models/                    final Task A model (pipeline + threshold)
ai_log/                    prompts given to the AI coding agent and notes on what was kept or fixed
report/                    REPORT.md write-up (3 pages) + REPORT.pdf copy
slides/                    final presentation and the approved proposal
```

## 7. Acknowledgements

Dataset: S. Matzka, "Explainable Artificial Intelligence for Predictive Maintenance
Applications," AI4I 2020; UCI Machine Learning Repository, https://doi.org/10.24432/C5HS5C.
Code was written with the help of Claude Code. See `ai_log/` for the prompts and notes.
