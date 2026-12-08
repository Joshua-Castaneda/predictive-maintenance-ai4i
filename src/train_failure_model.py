"""Step 3 - Task A: will the machine fail? (binary classification)

How the small number of failures is handled:
1. Stratified split and stratified 5-fold CV, so every fold has its share
   of the rare failures (about 54 per validation fold, 68 in the test set).
2. Three imbalance strategies compared for every model: none, class weights
   and SMOTE (SMOTE runs inside the pipeline, on training folds only).
3. The decision threshold is tuned on out-of-fold training predictions (not
   on the test set) to reach the 80% recall target with the best F1.
4. The model is chosen on cross-validation only; the test set is scored once.
5. Bootstrap 95% confidence intervals show how much the test numbers can move
   when there are only 68 test failures (one failure = 1.5 points of recall).
"""
import json

import joblib
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import StratifiedKFold

from src.config import (
    FIG_DIR, FINAL_MODEL, METRICS_JSON, MIN_RECALL, N_BOOTSTRAP, N_FOLDS,
    SEED, TABLE_DIR, ensure_dirs,
)
from src.models import IMBALANCE_NAMES, MODEL_NAMES, make_model, scores, tune_threshold
from src.plot_style import ACCENT, INK, LIGHT, SLATE, plt, save
from src.preprocessing import FEATURES, RAW_FEATURES, TARGET, load_split

CONFIGS = [("dummy", "none")] + [
    (m, imb) for m in ("logreg", "rf", "xgb") for imb in ("none", "weights", "smote")
]


def label(model: str, imbalance: str) -> str:
    if model == "dummy":
        return MODEL_NAMES[model]
    return f"{MODEL_NAMES[model]} + {IMBALANCE_NAMES[imbalance]}"


def cross_validate(model, imbalance, X, y, pos_weight):
    """Stratified K-fold CV. Returns per-fold scores and out-of-fold probabilities."""
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(y))
    folds = []
    for tr, va in skf.split(X, y):
        est = make_model(model, imbalance, pos_weight)
        est.fit(X.iloc[tr], y.iloc[tr])
        p = est.predict_proba(X.iloc[va])[:, 1]
        oof[va] = p
        folds.append(scores(y.iloc[va].to_numpy(), p, 0.5))
    return pd.DataFrame(folds), oof


def bootstrap_ci(y, proba, threshold, n_boot=N_BOOTSTRAP):
    """Percentile bootstrap 95% CI for the test metrics."""
    rng = np.random.default_rng(SEED)
    n = len(y)
    rows = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].sum() == 0:
            continue
        rows.append(scores(y[idx], proba[idx], threshold))
    boot = pd.DataFrame(rows)
    return boot


def main() -> None:
    ensure_dirs()
    train, test = load_split()
    X_tr, y_tr = train[FEATURES], train[TARGET]
    X_te, y_te = test[FEATURES], test[TARGET].to_numpy()
    pos_weight = float((y_tr == 0).sum() / (y_tr == 1).sum())

    # ---- 1. cross-validation on the training set only --------------------
    cv_rows, oof_store = [], {}
    for model, imb in CONFIGS:
        folds, oof = cross_validate(model, imb, X_tr, y_tr, pos_weight)
        thr = 0.5 if model == "dummy" else tune_threshold(y_tr.to_numpy(), oof)
        oof_tuned = scores(y_tr.to_numpy(), oof, thr)
        oof_store[(model, imb)] = (oof, thr)
        cv_rows.append({
            "model": label(model, imb), "model_key": model, "imbalance": imb,
            "cv_roc_auc_mean": folds["roc_auc"].mean(), "cv_roc_auc_std": folds["roc_auc"].std(),
            "cv_pr_auc_mean": folds["pr_auc"].mean(), "cv_pr_auc_std": folds["pr_auc"].std(),
            "cv_recall_at_0.5_mean": folds["recall"].mean(), "cv_recall_at_0.5_std": folds["recall"].std(),
            "cv_f1_at_0.5_mean": folds["f1"].mean(), "cv_f1_at_0.5_std": folds["f1"].std(),
            "tuned_threshold": thr,
            "oof_recall_tuned": oof_tuned["recall"],
            "oof_precision_tuned": oof_tuned["precision"],
            "oof_f1_tuned": oof_tuned["f1"],
        })
        print(f"  CV  {label(model, imb):<45} ROC-AUC {folds['roc_auc'].mean():.3f}  "
              f"F1(tuned) {oof_tuned['f1']:.3f}  recall(tuned) {oof_tuned['recall']:.3f}")
    cv = pd.DataFrame(cv_rows)

    # Model selection: best out-of-fold F1 at the tuned threshold
    # (every tuned threshold already meets the 80% recall target).
    best = cv.loc[cv["oof_f1_tuned"].idxmax()]
    best_key = (best["model_key"], best["imbalance"])
    cv["selected"] = [(r.model_key, r.imbalance) == best_key for r in cv.itertuples()]
    cv.round(4).to_csv(TABLE_DIR / "taskA_cv_results.csv", index=False)
    print(f"  selected by CV: {best['model']} (threshold {best['tuned_threshold']:.3f})")

    # ---- 2. refit every configuration on the full training set; score test once
    test_rows, fitted = [], {}
    for model, imb in CONFIGS:
        est = make_model(model, imb, pos_weight).fit(X_tr, y_tr)
        fitted[(model, imb)] = est
        p = est.predict_proba(X_te)[:, 1]
        thr = oof_store[(model, imb)][1]
        for name, t in (("0.5 (default)", 0.5), ("tuned on CV", thr)):
            if model == "dummy" and name != "0.5 (default)":
                continue
            r = scores(y_te, p, t)
            test_rows.append({"model": label(model, imb), "threshold_rule": name,
                              "threshold": t, **r,
                              "selected": (model, imb) == best_key and name == "tuned on CV"})
    test_tab = pd.DataFrame(test_rows)
    test_tab.round(4).to_csv(TABLE_DIR / "taskA_test_results.csv", index=False)

    final = fitted[best_key]
    thr = float(best["tuned_threshold"])
    p_final = final.predict_proba(X_te)[:, 1]
    final_scores = scores(y_te, p_final, thr)
    joblib.dump({"pipeline": final, "threshold": thr, "features": FEATURES}, FINAL_MODEL)

    # ---- 3. how sure are we? bootstrap CIs on the 68 test failures ---------
    boot = bootstrap_ci(y_te, p_final, thr)
    ci = pd.DataFrame([{
        "metric": m, "test_value": final_scores[m],
        "ci95_low": boot[m].quantile(0.025), "ci95_high": boot[m].quantile(0.975),
    } for m in ("recall", "precision", "f1", "roc_auc", "pr_auc", "accuracy")])
    ci.round(4).to_csv(TABLE_DIR / "taskA_final_model_test_ci.csv", index=False)

    # ---- 4. feature ablation: do the engineered features help? -------------
    abl_rows = []
    for model, imb in (("logreg", "weights"), best_key):
        for feats_name, feats in (("6 raw inputs", RAW_FEATURES), ("raw + 3 engineered", FEATURES)):
            folds, oof = cross_validate(model, imb, train[feats], y_tr, pos_weight)
            t = tune_threshold(y_tr.to_numpy(), oof)
            o = scores(y_tr.to_numpy(), oof, t)
            abl_rows.append({"model": label(model, imb), "features": feats_name,
                             "cv_roc_auc_mean": folds["roc_auc"].mean(),
                             "cv_pr_auc_mean": folds["pr_auc"].mean(),
                             "oof_recall_tuned": o["recall"], "oof_f1_tuned": o["f1"]})
    abl = pd.DataFrame(abl_rows).drop_duplicates(subset=["model", "features"])
    abl.round(4).to_csv(TABLE_DIR / "taskA_feature_ablation.csv", index=False)

    # ---- 5. figures ---------------------------------------------------------
    # 5a. CV comparison
    c = cv[cv["model_key"] != "dummy"].sort_values("oof_f1_tuned")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    colors = [ACCENT if s else SLATE for s in c["selected"]]
    bars = ax.barh(c["model"], c["oof_f1_tuned"], color=colors, height=0.6)
    for b, v, a in zip(bars, c["oof_f1_tuned"], c["cv_roc_auc_mean"]):
        ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"F1 {v:.2f}  |  AUC {a:.3f}", va="center", fontsize=9)
    ax.set_xlim(0, 1.15)
    ax.set_xlabel(f"Cross-validated F1 at the tuned threshold (recall >= {MIN_RECALL:.0%})")
    ax.grid(axis="y", visible=False)
    ax.set_title("Tree models beat logistic regression; the chosen model is in red")
    save(fig, FIG_DIR / "05_taskA_model_comparison.png")

    # 5b. threshold choice on out-of-fold predictions
    oof, _ = oof_store[best_key]
    prec, rec, th = precision_recall_curve(y_tr, oof)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(th, rec[:-1], color=ACCENT, lw=2, label="Recall")
    ax.plot(th, prec[:-1], color=SLATE, lw=2, label="Precision")
    ax.axvline(thr, color=INK, lw=1, ls="--")
    ax.axhline(MIN_RECALL, color=LIGHT, lw=1)
    ax.text(thr + 0.01, 0.05, f"chosen threshold = {thr:.2f}", fontsize=9)
    ax.set_xlabel("Probability threshold for calling a failure")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="center right")
    ax.set_title("Threshold tuned on out-of-fold training predictions, not on the test set")
    save(fig, FIG_DIR / "06_taskA_threshold.png")

    # 5c. ROC and PR curves on the test set: final model vs logistic baseline
    base = fitted[("logreg", "weights")].predict_proba(X_te)[:, 1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for p, name, col in ((p_final, label(*best_key), ACCENT), (base, label("logreg", "weights"), SLATE)):
        fpr, tpr, _ = roc_curve(y_te, p)
        axes[0].plot(fpr, tpr, color=col, lw=2, label=name)
        pr, rc, _ = precision_recall_curve(y_te, p)
        axes[1].plot(rc, pr, color=col, lw=2, label=name)
    axes[0].plot([0, 1], [0, 1], color=LIGHT, lw=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate (recall)", title="ROC curve (test)")
    axes[1].axhline(y_te.mean(), color=LIGHT, lw=1)
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve (test)")
    axes[1].legend(loc="lower left", fontsize=8)
    save(fig, FIG_DIR / "07_taskA_roc_pr_test.png")

    # 5d. confusion matrix of the final model
    cm = np.array([[final_scores["tn"], final_scores["fp"]], [final_scores["fn"], final_scores["tp"]]])
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    ax.imshow(np.eye(2), cmap=ListedColormap(["white", "#EEF0F2"]), vmin=0, vmax=1)
    ax.tick_params(length=0)
    for (i, j), v in np.ndenumerate(cm):
        good = i == j
        ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=18, fontweight="bold",
                color=INK if good else ACCENT)
    ax.set_xticks([0, 1], ["Predicted\nno failure", "Predicted\nfailure"])
    ax.set_yticks([0, 1], ["Actual\nno failure", "Actual\nfailure"])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"Test set: caught {final_scores['tp']} of {final_scores['tp'] + final_scores['fn']} failures")
    save(fig, FIG_DIR / "08_taskA_confusion_matrix.png")

    # 5e. bootstrap distribution of test recall
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.hist(boot["recall"], bins=np.arange(0.6, 1.0001, 1 / 68), color=LIGHT, edgecolor="white")
    lo, hi = boot["recall"].quantile([0.025, 0.975])
    for v in (lo, hi):
        ax.axvline(v, color=SLATE, ls="--", lw=1)
    ax.axvline(final_scores["recall"], color=ACCENT, lw=2)
    ax.text(final_scores["recall"], ax.get_ylim()[1] * 0.92, f"  test recall {final_scores['recall']:.2f}",
            color=ACCENT, fontweight="bold")
    ax.set_xlabel(f"Recall in {len(boot):,} bootstrap resamples of the test set")
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title(f"With only 68 test failures, recall could plausibly be {lo:.2f} to {hi:.2f}")
    save(fig, FIG_DIR / "09_taskA_bootstrap_recall.png")

    # ---- 6. headline numbers -------------------------------------------------
    dummy = test_tab[test_tab["model"] == MODEL_NAMES["dummy"]].iloc[0]
    lr = test_tab[(test_tab["model"] == label("logreg", "weights")) & (test_tab["threshold_rule"] == "tuned on CV")].iloc[0]
    metrics = json.loads(METRICS_JSON.read_text()) if METRICS_JSON.exists() else {}
    metrics["task_a"] = {
        "selected_model": best["model"],
        "threshold": round(thr, 4),
        "n_test_rows": int(len(y_te)),
        "n_test_failures": int(y_te.sum()),
        "test": {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in final_scores.items()},
        "test_ci95": {r.metric: [round(r.ci95_low, 4), round(r.ci95_high, 4)] for r in ci.itertuples()},
        "cv_roc_auc_mean": round(float(best["cv_roc_auc_mean"]), 4),
        "cv_f1_tuned": round(float(best["oof_f1_tuned"]), 4),
        "baseline_always_no_failure_test": {"accuracy": round(float(dummy["accuracy"]), 4),
                                            "recall": round(float(dummy["recall"]), 4)},
        "baseline_logreg_weights_test": {m: round(float(lr[m]), 4) for m in ("recall", "precision", "f1", "roc_auc")},
    }
    METRICS_JSON.write_text(json.dumps(metrics, indent=2) + "\n")
    print("  final model on the test set:",
          ", ".join(f"{m} {final_scores[m]:.3f}" for m in ("recall", "precision", "f1", "roc_auc", "accuracy")))


if __name__ == "__main__":
    main()
