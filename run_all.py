"""Single entry point: reproduces every number, table, figure and the model.

Usage (from the repository root):
    python run_all.py

Runs in about 3-4 minutes on a laptop CPU. No API keys or internet access are
needed (the dataset is in data/raw/; it is downloaded only if missing).
"""
import time
import warnings

from src import (
    data_understanding, download_data, explain, failure_type_model,
    preprocessing, train_failure_model,
)
from src.config import METRICS_JSON, ROOT, ensure_dirs

warnings.filterwarnings("ignore")

STEPS = [
    ("0  Check / download data", download_data.main),
    ("1  Data understanding", data_understanding.main),
    ("2  Preprocessing and train/test split", preprocessing.main),
    ("3  Task A - will it fail? (models, CV, test, bootstrap)", train_failure_model.main),
    ("4  Task B - which failure type? (repeated CV)", failure_type_model.main),
    ("5  Task C - explanation (SHAP) and error analysis", explain.main),
]


def main() -> None:
    ensure_dirs()
    METRICS_JSON.unlink(missing_ok=True)  # rebuilt from scratch on every run
    start = time.time()
    for name, step in STEPS:
        t = time.time()
        print(f"\n=== Step {name} ===")
        step()
        print(f"    ({time.time() - t:.0f}s)")
    print(f"\nDone in {time.time() - start:.0f}s. Outputs are in "
          f"{(ROOT / 'results').relative_to(ROOT)}/ and {(ROOT / 'models').relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
