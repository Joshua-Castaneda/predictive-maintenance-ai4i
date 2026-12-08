"""Project-wide settings: paths, random seed and experiment parameters.

All paths are built relative to the repository root, so the project runs
from any location on any machine.
"""
from pathlib import Path

# Repository root = the folder that contains this "src" folder.
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "raw" / "ai4i2020.csv"
PROCESSED_DIR = DATA_DIR / "processed"

RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"
METRICS_JSON = RESULTS_DIR / "metrics.json"
MODEL_DIR = ROOT / "models"
FINAL_MODEL = MODEL_DIR / "failure_model.joblib"

# Official source (UCI Machine Learning Repository, dataset id 601, CC BY 4.0).
DATA_URL = (
    "https://archive.ics.uci.edu/static/public/601/"
    "ai4i+2020+predictive+maintenance+dataset.zip"
)
DATA_SHA256 = "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"

# Reproducibility: one seed drives every split, model and resampling step.
SEED = 42

# Experiment settings.
TEST_SIZE = 0.20      # 20% stratified hold-out test set, touched once at the end
N_FOLDS = 5           # stratified K-fold cross-validation on the training set
MIN_RECALL = 0.80     # proposal target: catch at least 80% of failures
N_BOOTSTRAP = 2000    # bootstrap resamples for test-set confidence intervals
TYPE_CV_REPEATS = 5   # repeated CV for the (very small) failure-type task


def ensure_dirs() -> None:
    """Create every output folder the pipeline writes to."""
    for d in (PROCESSED_DIR, FIG_DIR, TABLE_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
