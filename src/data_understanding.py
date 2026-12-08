"""Step 1 - data understanding.

Answers: how big is the data, is anything missing, how rare are failures,
which failure types occur, are the labels consistent, and how do the sensor
readings differ between normal and failed cycles.
"""
import json

import numpy as np
import pandas as pd

from src.config import FIG_DIR, TABLE_DIR, ensure_dirs
from src.plot_style import ACCENT, LIGHT, SLATE, plt, save
from src.preprocessing import (
    FAILURE_MODES, FEATURE_LABELS, MODE_NAMES, RAW_FEATURES, TARGET,
    load_model_table, load_raw,
)


def main() -> None:
    ensure_dirs()
    raw = load_raw()
    df = load_model_table()
    n = len(df)
    n_fail = int(df[TARGET].sum())
    any_mode = df[FAILURE_MODES].sum(axis=1)

    # --- overview -------------------------------------------------------
    overview = {
        "rows": n,
        "columns": raw.shape[1],
        "missing_values": int(raw.isna().sum().sum()),
        "duplicate_rows": int(raw.duplicated().sum()),
        "failures": n_fail,
        "failure_rate_pct": round(100 * n_fail / n, 2),
        "accuracy_of_always_no_failure_pct": round(100 * (1 - n_fail / n), 2),
        # Label quirks found while exploring:
        "failures_without_any_failure_type": int(((df[TARGET] == 1) & (any_mode == 0)).sum()),
        "random_failure_flag_but_no_machine_failure": int(((df[TARGET] == 0) & (df["RNF"] == 1)).sum()),
        "failures_with_more_than_one_type": int((any_mode > 1).sum()),
        # Why tool-wear failures are hard to predict: almost all happen after
        # 200 min of wear, but most cycles past 200 min do NOT fail.
        "tool_wear_failures_at_200_min_or_more": int(((df["TWF"] == 1) & (df["tool_wear_min"] >= 200)).sum()),
        "rows_at_200_min_wear_or_more": int((df["tool_wear_min"] >= 200).sum()),
        "healthy_rows_at_200_min_wear_or_more": int(((df[TARGET] == 0) & (df["tool_wear_min"] >= 200)).sum()),
    }
    (TABLE_DIR / "data_overview.json").write_text(json.dumps(overview, indent=2) + "\n")

    modes = pd.DataFrame({
        "failure_type": [MODE_NAMES[m] for m in FAILURE_MODES],
        "code": FAILURE_MODES,
        "flagged_rows": [int(df[m].sum()) for m in FAILURE_MODES],
        "flagged_rows_that_are_machine_failures": [
            int(((df[m] == 1) & (df[TARGET] == 1)).sum()) for m in FAILURE_MODES
        ],
    })
    modes.to_csv(TABLE_DIR / "failure_type_counts.csv", index=False)

    by_type = (df.groupby("type")[TARGET].agg(rows="size", failures="sum")
                 .reindex(["L", "M", "H"]).reset_index())
    by_type["share_of_rows_pct"] = (100 * by_type["rows"] / n).round(1)
    by_type["failure_rate_pct"] = (100 * by_type["failures"] / by_type["rows"]).round(2)
    by_type.to_csv(TABLE_DIR / "failure_rate_by_product_type.csv", index=False)

    desc = (df.groupby(TARGET)[RAW_FEATURES[1:]].agg(["mean", "std"]).round(2).T
              .rename(columns={0: "no_failure", 1: "failure"}))
    desc.to_csv(TABLE_DIR / "feature_summary_by_outcome.csv")

    # --- figure 1: class balance ----------------------------------------
    fig, ax = plt.subplots(figsize=(6.4, 2.2))
    ax.barh([0], [n - n_fail], color=LIGHT, height=0.5)
    ax.barh([0], [n_fail], left=[n - n_fail], color=ACCENT, height=0.5)
    ax.set_yticks([])
    ax.set_xlim(0, n)
    ax.grid(False)
    ax.set_xlabel("Machine cycles")
    ax.text((n - n_fail) / 2, 0, f"No failure: {n - n_fail:,} ({100 - overview['failure_rate_pct']:.1f}%)",
            ha="center", va="center", fontsize=10)
    ax.annotate(f"Failure: {n_fail} ({overview['failure_rate_pct']:.1f}%)", xy=(n - n_fail / 2, -0.25),
                xytext=(n - 2900, -0.62), color=ACCENT, fontweight="bold", va="center",
                arrowprops={"arrowstyle": "-", "color": ACCENT})
    ax.set_ylim(-0.8, 0.4)
    ax.set_title("Only 3.4% of the 10,000 cycles end in a failure")
    save(fig, FIG_DIR / "01_class_balance.png")

    # --- figure 2: failure types ----------------------------------------
    m = modes.sort_values("flagged_rows")
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    bars = ax.barh(m["failure_type"], m["flagged_rows"], color=SLATE, height=0.6)
    for b, v in zip(bars, m["flagged_rows"]):
        ax.text(v + 1.5, b.get_y() + b.get_height() / 2, str(v), va="center")
    ax.set_xlabel("Rows flagged with this failure type")
    ax.grid(axis="y", visible=False)
    ax.set_title("Failure types: very few examples, especially tool wear and random")
    save(fig, FIG_DIR / "02_failure_types.png")

    # --- figure 3: sensor distributions, normal vs failed ---------------
    feats = RAW_FEATURES[1:] + ["temp_diff_k"]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.4))
    for ax, f in zip(axes.ravel(), feats):
        lo, hi = np.percentile(df[f], [0.5, 99.5])
        bins = np.linspace(lo, hi, 40)
        ax.hist(df.loc[df[TARGET] == 0, f], bins=bins, density=True, color=LIGHT, label="No failure")
        ax.hist(df.loc[df[TARGET] == 1, f], bins=bins, density=True, histtype="step",
                linewidth=2, color=ACCENT, label="Failure")
        ax.set_title(FEATURE_LABELS[f], fontsize=10)
        ax.set_yticks([])
        ax.grid(False)
    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Failed cycles show higher torque, more tool wear, extreme speeds and a smaller temperature gap",
                 x=0.01, ha="left", fontweight="bold")
    save(fig, FIG_DIR / "03_feature_distributions.png")

    # --- figure 4: correlation matrix -----------------------------------
    cols = RAW_FEATURES + [TARGET]
    corr = df[cols].corr().round(2) + 0.0  # "+ 0.0" turns -0.0 into 0.0
    corr.to_csv(TABLE_DIR / "correlation_matrix.csv")
    labels = [FEATURE_LABELS.get(c, "Machine failure") for c in cols]
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), labels)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.6 else "#222222")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Speed vs torque and air vs process temperature are strongly linked")
    save(fig, FIG_DIR / "04_correlations.png")

    for k, v in overview.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
