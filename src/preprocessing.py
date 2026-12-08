"""Step 2 - preprocessing.

* rename columns to clean snake_case names (XGBoost rejects "[" and "]")
* encode product quality type L/M/H as an ordered number 0/1/2
* add three physics-based features
* drop identifiers and the five failure-type flags from the inputs
  (the flags describe the answer, so using them would be label leakage)
* split into a stratified 80/20 train/test set with a fixed seed
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import PROCESSED_DIR, RAW_CSV, SEED, TABLE_DIR, TEST_SIZE, ensure_dirs

RENAME = {
    "UDI": "udi",
    "Product ID": "product_id",
    "Type": "type",
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rot_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "machine_failure",
}
FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]
MODE_NAMES = {
    "TWF": "Tool wear",
    "HDF": "Heat dissipation",
    "PWF": "Power",
    "OSF": "Overstrain",
    "RNF": "Random",
}
TYPE_ORDER = {"L": 0, "M": 1, "H": 2}
TARGET = "machine_failure"

RAW_FEATURES = [
    "type_code", "air_temp_k", "process_temp_k",
    "rot_speed_rpm", "torque_nm", "tool_wear_min",
]
ENGINEERED = ["temp_diff_k", "power_w", "wear_x_torque"]
FEATURES = RAW_FEATURES + ENGINEERED

FEATURE_LABELS = {
    "type_code": "Product type (L/M/H)",
    "air_temp_k": "Air temperature [K]",
    "process_temp_k": "Process temperature [K]",
    "rot_speed_rpm": "Rotational speed [rpm]",
    "torque_nm": "Torque [Nm]",
    "tool_wear_min": "Tool wear [min]",
    "temp_diff_k": "Temp. difference [K]",
    "power_w": "Power [W]",
    "wear_x_torque": "Tool wear x torque",
}


def load_raw() -> pd.DataFrame:
    # The file starts with a byte-order mark, hence utf-8-sig.
    return pd.read_csv(RAW_CSV, encoding="utf-8-sig")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=RENAME).copy()
    df["type_code"] = df["type"].map(TYPE_ORDER).astype(int)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features that mirror how the machine actually breaks."""
    df = df.copy()
    # Heat leaves the process through the air: a small gap means poor cooling.
    df["temp_diff_k"] = df["process_temp_k"] - df["air_temp_k"]
    # Mechanical power P = torque x angular speed (rad/s).
    df["power_w"] = df["torque_nm"] * df["rot_speed_rpm"] * 2 * np.pi / 60
    # Strain on the tool grows with both wear and torque.
    df["wear_x_torque"] = df["tool_wear_min"] * df["torque_nm"]
    return df


def load_model_table() -> pd.DataFrame:
    """Cleaned table with engineered features (all rows, all columns)."""
    return add_features(clean(load_raw()))


def split(df: pd.DataFrame):
    train, test = train_test_split(
        df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=SEED
    )
    return train.sort_index(), test.sort_index()


def load_split():
    """Read the train/test files written by main()."""
    train = pd.read_csv(PROCESSED_DIR / "train.csv")
    test = pd.read_csv(PROCESSED_DIR / "test.csv")
    return train, test


def main() -> None:
    ensure_dirs()
    df = load_model_table()
    train, test = split(df)
    keep = ["udi"] + FEATURES + [TARGET] + FAILURE_MODES
    train[keep].to_csv(PROCESSED_DIR / "train.csv", index=False)
    test[keep].to_csv(PROCESSED_DIR / "test.csv", index=False)

    summary = pd.DataFrame([
        {"set": name, "rows": len(d), "failures": int(d[TARGET].sum()),
         "failure_rate_pct": round(100 * d[TARGET].mean(), 2)}
        for name, d in (("train", train), ("test", test), ("all", df))
    ])
    summary.to_csv(TABLE_DIR / "split_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"  inputs used by the models ({len(FEATURES)}): {', '.join(FEATURES)}")


if __name__ == "__main__":
    main()
