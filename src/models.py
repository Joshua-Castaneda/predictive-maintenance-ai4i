"""Model factory and metric helpers shared by the modeling steps."""
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import MIN_RECALL, SEED

MODEL_NAMES = {
    "dummy": "Always 'no failure'",
    "logreg": "Logistic regression",
    "rf": "Random forest",
    "xgb": "XGBoost",
}
IMBALANCE_NAMES = {
    "none": "no balancing",
    "weights": "class weights",
    "smote": "SMOTE",
}


def make_model(model: str, imbalance: str, pos_weight: float = 1.0) -> Pipeline:
    """Build one model + imbalance-handling strategy as a single pipeline.

    Every pipeline starts with a StandardScaler: it is needed for logistic
    regression and for SMOTE (which measures distances between rows), and it
    does not change tree models. SMOTE sits inside the pipeline, so during
    cross-validation it only ever sees the training folds - synthetic rows
    never leak into the data used for scoring.
    """
    weighted = imbalance == "weights"
    if model == "dummy":
        clf = DummyClassifier(strategy="most_frequent")
    elif model == "logreg":
        clf = LogisticRegression(
            max_iter=5000, class_weight="balanced" if weighted else None)
    elif model == "rf":
        clf = RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2,
            class_weight="balanced" if weighted else None,
            random_state=SEED, n_jobs=1)
    elif model == "xgb":
        clf = XGBClassifier(
            n_estimators=400, learning_rate=0.05, max_depth=4,
            subsample=0.9, colsample_bytree=0.9,
            scale_pos_weight=pos_weight if weighted else 1.0,
            tree_method="hist", eval_metric="logloss",
            random_state=SEED, n_jobs=1)
    else:
        raise ValueError(model)

    steps = [("scale", StandardScaler())]
    if imbalance == "smote":
        steps.append(("smote", SMOTE(random_state=SEED)))
    steps.append(("clf", clf))
    return Pipeline(steps)


def tune_threshold(y_true, proba, min_recall: float = MIN_RECALL) -> float:
    """Pick the probability cut-off with the best F1 among cut-offs that
    still reach the recall target. Falls back to the best-F1 cut-off."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    precision, recall = precision[:-1], recall[:-1]  # align with thresholds
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    ok = recall >= min_recall
    candidates = np.where(ok)[0] if ok.any() else np.arange(len(thresholds))
    best = candidates[np.argmax(f1[candidates])]
    return float(thresholds[best])


def scores(y_true, proba, threshold: float) -> dict:
    """All metrics for one set of predictions."""
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    one_class = len(np.unique(proba)) == 1
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": 0.5 if one_class else roc_auc_score(y_true, proba),
        "pr_auc": float(np.mean(y_true)) if one_class else average_precision_score(y_true, proba),
        "tp": int(tp), "fn": int(fn), "fp": int(fp), "tn": int(tn),
    }
