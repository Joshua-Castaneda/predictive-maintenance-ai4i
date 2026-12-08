# Predicting Machine Failures with an AI Coding Agent

**Joshua Castaneda** · FIN 410 Data Mining, Project 2 · NJIT, Fall 2026  
Repository: this repo · Reproduce with `python run_all.py` (about 3–4 minutes)

## 1. Question and data

Can sensor readings tell us that a machine is about to fail, which type of failure it
will be, and why? I used the **AI4I 2020 Predictive Maintenance Dataset** (UCI, CC BY 4.0):
10,000 cycles of a simulated milling machine. Each cycle has the product quality type,
air and process temperature, rotational speed, torque and tool wear. The labels are a
failure flag and five failure types. The data is synthetic but modeled on a real process.

The central difficulty is **rarity**: only **339 cycles (3.4%) fail**. A model that always
predicts "no failure" is 96.6% accurate and useless. The failure types are rarer still:
tool wear has 46 examples, and random failures appear in only 1 failed cycle. Exploring the
data also found label quirks: 9 failures have no type, 18 of 19 random-failure flags sit
on cycles that did not fail, and 24 failures have two or more types.

## 2. Method

**Features.** On top of the six raw inputs I added three physics-based features:
the process–air temperature gap (cooling), power = torque × angular speed, and
tool wear × torque (strain). IDs and the five failure-type flags were removed from the
inputs, because the flags encode the answer (leakage).

**Handling few failures.** This shaped every design decision:

| Problem | What I did |
|---|---|
| 3.4% failures, so accuracy is misleading | Measured recall, precision, F1, ROC-AUC and PR-AUC; compared to an "always no failure" baseline |
| Splits could end up with too few failures | Stratified 80/20 split and stratified 5-fold CV (≈54 failures per validation fold) |
| Models ignore the rare class | Compared no balancing, class weights and SMOTE. SMOTE runs inside the pipeline on training folds only |
| The default 0.5 cut-off is arbitrary | Tuned the threshold on **out-of-fold** training predictions: best F1 among cut-offs with recall ≥ 80% |
| Only 68 test failures, so results are noisy | Chose the model on CV only, scored the test set once, and added 2,000-sample bootstrap 95% intervals |
| Failure types with 46 (or 1) examples | Repeated 5 × 5 stratified CV for Task B. Random failures reported but not modeled |

**Models.** Logistic regression, random forest (300 trees) and XGBoost (400 trees) × the
three balancing strategies = 9 configurations, plus the baseline. Everything is seeded
(seed 42) and single-threaded, so it re-runs to identical numbers.

## 3. Results

**Task A – will it fail?** Cross-validation selected the **random forest without
balancing** (out-of-fold F1 0.886, ROC-AUC 0.978 ± 0.014), with a threshold of 0.61.

| Test set (2,000 cycles, 68 failures) | Recall | Precision | F1 | ROC-AUC |
|---|---|---|---|---|
| Always "no failure" | 0.00 | 0.00 | 0.00 | 0.50 |
| Logistic regression + class weights | 0.85 | 0.21 | 0.34 | 0.94 |
| **Random forest (final)** | **0.78** [0.68, 0.88] | **0.96** [0.91, 1.00] | **0.86** [0.79, 0.92] | **0.98** [0.95, 1.00] |

The final model caught **53 of 68 failures with only 2 false alarms** among 1,932 normal
cycles. Logistic regression finds a similar share of failures, but only by raising about
210 false alarms. Against the proposal: **ROC-AUC ≥ 0.95 was met**. **Recall ≥ 0.80 was met
in CV (0.80) but missed on test by about one failure (0.78)**, and the bootstrap interval
(0.68–0.88) shows that this difference is within the noise of a 68-failure test set.

**Task B – which type?** On the 339 failed cycles, random forest reached a macro F1 of
**0.96** (logistic regression 0.89): heat dissipation 0.98, overstrain 0.98, power 0.99,
and **tool wear 0.89 ± 0.07**, the rarest and most variable type.

**Task C – why?** SHAP ranks **rotational speed** (low speed → risk), the **temperature
gap** (small gap → risk) and **tool wear × torque** (high strain → risk) as the top drivers.
These match the physical rules behind heat-dissipation, power and overstrain failures. The
error analysis explains the misses: **all 9 tool-wear failures in the test set were missed**,
along with 4 of 28 heat failures and the 2 failures with no type. 45 of 46 tool-wear
failures happen after 200 minutes of wear, but 678 healthy cycles also pass 200 minutes,
so the sensors cannot tell which worn tool will break next. That information is not in the data.

![Caught vs missed failures on the test set, by failure type](../results/figures/13_taskC_missed_failures.png){width=75%}

## 4. What worked and what did not

**Worked**

* **Physics features** were the biggest gain: random forest out-of-fold F1 rose from 0.69 with the raw inputs to 0.89.
* **Threshold tuning** on out-of-fold predictions turned high ROC-AUC into a usable operating point.
* **Bootstrap intervals and error analysis** turned "78% recall" into an explanation: the misses are mostly a type of failure the data cannot predict.

**Did not work / limits**

* **Class weights and SMOTE did not help the tree models** (CV F1 0.87 and 0.82 vs 0.89 without balancing), and SMOTE added false alarms at the default threshold. Tuning the threshold already handled the imbalance.
* **Logistic regression** cannot represent the "both too high and too low" rules (for example power failures at both extremes), so its precision stayed near 0.2.
* **Tuning the threshold exactly at 80% recall left no safety margin**, so the test recall fell just under the target. Next time I would aim for about 85% on CV.
* **The data is synthetic.** The rules are clean and the scores are higher than real factory data would give. The extra synthetic-data experiment I considered was not done. It would only add rows made with the same rules, and is listed as future work.

## 5. Working with an AI coding agent – lessons learned

1. **The agent is fast, but its facts must be checked.** It wrote the whole pipeline in one session, but it also stated a wrong product-type split (50/30/20 instead of 60/30/10) and gave dataset counts from memory. Recounting the real file caught both, and the pipeline now verifies the dataset checksum.
2. **Look at every output, not just the code.** Rendering each figure found overlapping labels, an empty panel and one chart title that described the data wrongly.
3. **Specify the evaluation rules before seeing results.** I agreed on "choose by CV, test once" up front, so when XGBoost turned out slightly better on the test set, I did not switch.
4. **Precise prompts give better results.** My first proposal prompt produced slides that showed results before any work was done. Restating the four required questions fixed it.
5. **Reproducibility has to be designed in.** Fixed seeds, single-threaded models, relative paths, pinned versions and a single `run_all.py` were part of the design from the start. Adding them at the end would be hard.

## 6. Conclusion

A random forest with three physics-based features predicts machine failures with
ROC-AUC 0.98, 96% precision and 78% recall on unseen data, and classifies the failure
type with macro F1 0.96. The remaining misses are mostly tool-wear failures, which the
sensor data cannot predict. Here the useful action is a maintenance rule: replace tools
before about 200 minutes of wear.
