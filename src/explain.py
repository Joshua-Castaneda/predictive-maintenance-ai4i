"""Step 5 - Task C: why does the model predict a failure? (SHAP) and error analysis.

* SHAP values for the final model on the test set show which inputs push a
  cycle toward "failure" and in which direction.
* Error analysis lists which failure types the final model missed on the test
  set - this tells us whether the misses are fixable or simply unpredictable.
"""
import json

import joblib
import numpy as np
import pandas as pd
import shap

from src.config import FIG_DIR, FINAL_MODEL, METRICS_JSON, SEED, TABLE_DIR, ensure_dirs
from src.plot_style import ACCENT, SLATE, plt, save
from src.preprocessing import FAILURE_MODES, FEATURE_LABELS, MODE_NAMES, TARGET, load_split


def positive_class(values: np.ndarray) -> np.ndarray:
    """SHAP returns (rows, features, classes) for some tree models."""
    return values[..., 1] if values.ndim == 3 else values


def main() -> None:
    ensure_dirs()
    bundle = joblib.load(FINAL_MODEL)
    pipe, thr, feats = bundle["pipeline"], bundle["threshold"], bundle["features"]
    _, test = load_split()
    X = test[feats]

    # The model sees standardized inputs; SHAP explains it in that space, and
    # the plots are colored with the original (unscaled) values for readability.
    X_scaled = pipe.named_steps["scale"].transform(X)
    explainer = shap.TreeExplainer(pipe.named_steps["clf"])
    sv = positive_class(np.asarray(explainer.shap_values(X_scaled)))
    names = [FEATURE_LABELS[f] for f in feats]

    imp = (pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(sv).mean(axis=0)})
             .sort_values("mean_abs_shap", ascending=False))
    imp["share_pct"] = 100 * imp["mean_abs_shap"] / imp["mean_abs_shap"].sum()
    imp.round(4).to_csv(TABLE_DIR / "taskC_shap_importance.csv", index=False)

    # Bar chart of mean |SHAP|.
    top = imp.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    colors = [ACCENT if i >= len(top) - 3 else SLATE for i in range(len(top))]
    ax.barh(top["feature"], top["mean_abs_shap"], color=colors, height=0.6)
    ax.set_xlabel("Mean |SHAP value| (average effect on the predicted failure probability)")
    ax.grid(axis="y", visible=False)
    ax.set_title("What drives the failure prediction (top three in red)")
    save(fig, FIG_DIR / "11_taskC_shap_importance.png")

    # Beeswarm: direction of each effect. SHAP jitters the dots with NumPy's
    # global random generator, so seed it to make the figure identical every run.
    np.random.seed(SEED)
    plt.figure()
    shap.summary_plot(sv, features=X.to_numpy(), feature_names=names, show=False,
                      plot_size=(8, 4.6), color_bar_label="Input value (low to high)")
    fig = plt.gcf()
    fig.axes[0].set_title("Low speed, a small temperature gap and high wear x torque raise failure risk",
                          loc="left", fontsize=11, fontweight="bold")
    fig.axes[0].set_xlabel("SHAP value (impact on predicted failure probability)")
    save(fig, FIG_DIR / "12_taskC_shap_beeswarm.png")

    # ---- error analysis: which failures were missed on the test set? ------
    proba = pipe.predict_proba(X)[:, 1]
    pred = (proba >= thr).astype(int)
    failed = test[test[TARGET] == 1].copy()
    failed["caught"] = pred[test[TARGET].to_numpy() == 1] == 1
    any_mode = failed[FAILURE_MODES].sum(axis=1)

    def group(row):
        if any_mode.loc[row.name] == 0:
            return "No failure type recorded"
        if any_mode.loc[row.name] > 1:
            return "More than one type"
        return MODE_NAMES[next(m for m in FAILURE_MODES if row[m] == 1)]

    failed["group"] = failed.apply(group, axis=1)
    err = (failed.groupby("group")["caught"].agg(test_failures="size", caught="sum").reset_index())
    err["missed"] = err["test_failures"] - err["caught"]
    err["recall"] = (err["caught"] / err["test_failures"]).round(3)
    order = ["Heat dissipation", "Overstrain", "Power", "Tool wear", "Random",
             "More than one type", "No failure type recorded"]
    err["order"] = err["group"].map({g: i for i, g in enumerate(order)})
    err = err.sort_values("order").drop(columns="order")
    err.to_csv(TABLE_DIR / "taskC_missed_failures_by_type.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    y = np.arange(len(err))[::-1]
    ax.barh(y, err["caught"], color=SLATE, height=0.6, label="Caught")
    ax.barh(y, err["missed"], left=err["caught"], color=ACCENT, height=0.6, label="Missed")
    ax.set_yticks(y, err["group"])
    for yi, c, m in zip(y, err["caught"], err["missed"]):
        ax.text(c + m + 0.3, yi, f"{m} missed" if m else "", va="center", color=ACCENT, fontsize=9)
    ax.set_xlabel("Failures in the test set")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Misses concentrate in tool wear and unlabeled failures")
    save(fig, FIG_DIR / "13_taskC_missed_failures.png")

    metrics = json.loads(METRICS_JSON.read_text()) if METRICS_JSON.exists() else {}
    metrics["task_c"] = {
        "top_features_mean_abs_shap": {r.feature: round(r.mean_abs_shap, 4) for r in imp.head(5).itertuples()},
        "missed_test_failures_by_type": {r.group: int(r.missed) for r in err.itertuples()},
    }
    METRICS_JSON.write_text(json.dumps(metrics, indent=2) + "\n")
    print(imp.round(4).to_string(index=False))
    print(err.to_string(index=False))


if __name__ == "__main__":
    main()
