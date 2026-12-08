"""Step 4 - Task B: which type of failure? (one classifier per failure type)

Only the 339 failed cycles are used. A cycle can have more than one failure
type (24 do), so each type gets its own yes/no classifier ("one-vs-rest").

Why the set-up looks like this - the few-examples problem is at its worst here:
* Random failures (RNF) occur in only 1 of the 339 failed cycles (the other 18
  RNF flags are on cycles that did not fail), and they are random by design.
  There is nothing to learn, so RNF is reported but not modeled.
* Tool wear failures have only 46 examples. A single 80/20 split would leave
  about 9 in the test fold, so one lucky or unlucky row would swing the score
  by more than 10 points. Instead we use repeated stratified 5-fold CV
  (5 x 5 = 25 fits per model) and report the mean and standard deviation.
* 9 failed cycles have no failure type at all; they count as "no" for every type.
"""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

from src.config import FIG_DIR, METRICS_JSON, N_FOLDS, SEED, TABLE_DIR, TYPE_CV_REPEATS, ensure_dirs
from src.models import MODEL_NAMES, make_model, scores
from src.plot_style import ACCENT, LIGHT, SLATE, plt, save
from src.preprocessing import FEATURES, MODE_NAMES, TARGET, load_model_table

MODELED_TYPES = ["HDF", "OSF", "PWF", "TWF"]
MODELS = [("dummy", "none"), ("logreg", "weights"), ("rf", "weights")]


def main() -> None:
    ensure_dirs()
    df = load_model_table()
    failed = df[df[TARGET] == 1].reset_index(drop=True)
    X = failed[FEATURES]

    rows = []
    for mode in MODELED_TYPES:
        y = failed[mode]
        pos_weight = float((y == 0).sum() / (y == 1).sum())
        cv = RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=TYPE_CV_REPEATS, random_state=SEED)
        for model, imb in MODELS:
            fold_scores = []
            for tr, va in cv.split(X, y):
                est = make_model(model, imb, pos_weight).fit(X.iloc[tr], y.iloc[tr])
                p = est.predict_proba(X.iloc[va])[:, 1]
                fold_scores.append(scores(y.iloc[va].to_numpy(), p, 0.5))
            f = pd.DataFrame(fold_scores)
            rows.append({
                "failure_type": MODE_NAMES[mode], "code": mode,
                "positives_among_failures": int(y.sum()),
                "model": MODEL_NAMES[model] if model == "dummy" else f"{MODEL_NAMES[model]} + class weights",
                "model_key": model,
                **{f"{m}_mean": f[m].mean() for m in ("recall", "precision", "f1", "roc_auc")},
                **{f"{m}_std": f[m].std() for m in ("recall", "precision", "f1", "roc_auc")},
            })
            print(f"  {MODE_NAMES[mode]:<17} n={int(y.sum()):>3}  {rows[-1]['model']:<38} "
                  f"F1 {f['f1'].mean():.3f} +/- {f['f1'].std():.3f}  recall {f['recall'].mean():.3f}")

    res = pd.DataFrame(rows)
    res.round(4).to_csv(TABLE_DIR / "taskB_failure_type_cv.csv", index=False)
    macro = (res.groupby("model", sort=False)[["f1_mean", "recall_mean", "roc_auc_mean"]].mean()
                .rename(columns=lambda c: "macro_" + c.replace("_mean", "")).reset_index())
    macro.round(4).to_csv(TABLE_DIR / "taskB_macro_scores.csv", index=False)

    # ---- figure: F1 per failure type with spread across the 25 CV fits ---
    rf = res[res["model_key"] == "rf"].sort_values("positives_among_failures")
    lr = res[res["model_key"] == "logreg"].set_index("code").loc[rf["code"]]
    ypos = np.arange(len(rf))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(ypos + 0.2, lr["f1_mean"], height=0.38, color=LIGHT, label="Logistic regression")
    ax.barh(ypos - 0.2, rf["f1_mean"], height=0.38, color=SLATE, xerr=rf["f1_std"],
            error_kw={"ecolor": ACCENT, "lw": 1.5, "capsize": 3}, label="Random forest (+/- 1 SD)")
    ax.set_yticks(ypos, [f"{n} (n={k})" for n, k in zip(rf["failure_type"], rf["positives_among_failures"])])
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1 score, mean of 25 cross-validation fits (5 folds x 5 repeats)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8)
    ax.set_title("Failure type: the rarest type (tool wear) is hardest and most variable")
    save(fig, FIG_DIR / "10_taskB_failure_type_f1.png")

    metrics = json.loads(METRICS_JSON.read_text()) if METRICS_JSON.exists() else {}
    metrics["task_b"] = {
        "rows_used": int(len(failed)),
        "cv": f"repeated stratified {N_FOLDS}-fold x {TYPE_CV_REPEATS}",
        "random_forest_f1": {r.failure_type: [round(r.f1_mean, 4), round(r.f1_std, 4)]
                             for r in res[res["model_key"] == "rf"].itertuples()},
        "macro": {r.model: {"f1": round(r.macro_f1, 4), "recall": round(r.macro_recall, 4),
                            "roc_auc": round(r.macro_roc_auc, 4)} for r in macro.itertuples()},
        "random_failures_among_failed_cycles": int(failed["RNF"].sum()),
    }
    METRICS_JSON.write_text(json.dumps(metrics, indent=2) + "\n")
    print(macro.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
