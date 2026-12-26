"""Leakage-free preprocessing and stratified data splitting utilities.

Responsibilities:
- Load raw credit card fraud dataset without modifying it.
- Perform stratified 70% / 15% / 15% train / validation / test split.
- Fit StandardScaler ONLY on training Time and Amount columns, then transform
  train, validation, and test sets.
- Persist processed splits to data/processed/ and the fitted scaler to models/.
"""

from pathlib import Path
import sys
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import DEFAULT_DATA_PATH, load_credit_card_data

PROCESSED_DIR = Path("data") / "processed"
SCALER_PATH = Path("models") / "scaler.joblib"
SCALE_COLS = ["Time", "Amount"]
TARGET_COL = "Class"
RANDOM_STATE = 42


def split_data(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Split dataset into stratified 70% train, 15% validation, and 15% test sets."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    X = df.drop(columns=[target_col]).copy()
    y = df[target_col].copy()

    # 70% train, 30% temporary (validation + test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        stratify=y,
        random_state=random_state,
    )

    # Split 30% temporary evenly into 15% validation and 15% test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=random_state,
    )

    for name, target_split in [("train", y_train), ("validation", y_val), ("test", y_test)]:
        unique_classes = set(target_split.unique())
        if not {0, 1}.issubset(unique_classes):
            raise ValueError(
                f"Split '{name}' does not contain both classes. Found: {sorted(unique_classes)}"
            )

    return X_train, X_val, X_test, y_train, y_val, y_test


def scale_time_and_amount(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    scale_cols: list[str] = SCALE_COLS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Fit StandardScaler on training Time and Amount columns only, then transform all splits."""
    missing = [c for c in scale_cols if c not in X_train.columns]
    if missing:
        raise ValueError(f"Scaling column(s) missing from features: {missing}")

    X_train_scaled = X_train.copy()
    X_val_scaled = X_val.copy()
    X_test_scaled = X_test.copy()

    scaler = StandardScaler()
    scaler.fit(X_train_scaled[scale_cols])

    X_train_scaled[scale_cols] = scaler.transform(X_train_scaled[scale_cols])
    X_val_scaled[scale_cols] = scaler.transform(X_val_scaled[scale_cols])
    X_test_scaled[scale_cols] = scaler.transform(X_test_scaled[scale_cols])

    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


def run_preprocessing(
    data_path: Path | str = DEFAULT_DATA_PATH,
    processed_dir: Path | str = PROCESSED_DIR,
    scaler_path: Path | str = SCALER_PATH,
    random_state: int = RANDOM_STATE,
) -> dict:
    """Execute the full preprocessing stage and save processed splits and scaler."""
    df = load_credit_card_data(data_path)

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
        df, target_col=TARGET_COL, random_state=random_state
    )
    X_train_s, X_val_s, X_test_s, scaler = scale_time_and_amount(
        X_train, X_val, X_test, scale_cols=SCALE_COLS
    )

    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scaler_file = Path(scaler_path)
    scaler_file.parent.mkdir(parents=True, exist_ok=True)

    train_df = X_train_s.copy()
    train_df[TARGET_COL] = y_train
    val_df = X_val_s.copy()
    val_df[TARGET_COL] = y_val
    test_df = X_test_s.copy()
    test_df[TARGET_COL] = y_test

    train_path = out_dir / "train.csv"
    val_path = out_dir / "val.csv"
    test_path = out_dir / "test.csv"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    joblib.dump(scaler, scaler_file)

    splits = {"train": train_df, "validation": val_df, "test": test_df}
    summary = {}
    for name, split_df in splits.items():
        vc = split_df[TARGET_COL].value_counts().sort_index()
        summary[name] = {
            "shape": split_df.shape,
            "legit": int(vc.get(0, 0)),
            "fraud": int(vc.get(1, 0)),
            "missing": int(split_df.isnull().sum().sum()),
        }

    return {
        "splits": summary,
        "scaler_n_samples_seen": int(scaler.n_samples_seen_),
        "saved_files": {
            "train": str(train_path),
            "val": str(val_path),
            "test": str(test_path),
            "scaler": str(scaler_file),
        },
    }


if __name__ == "__main__":
    try:
        res = run_preprocessing()
        print("Preprocessing completed successfully.")
        print("-" * 55)
        for name, info in res["splits"].items():
            print(
                f"{name.capitalize():10s} | shape={info['shape']} | "
                f"Legit(0)={info['legit']:,} | Fraud(1)={info['fraud']:,} | "
                f"Missing={info['missing']}"
            )
        print("-" * 55)
        print(
            f"Scaler confirmation: StandardScaler fitted ONLY on training data "
            f"(columns={SCALE_COLS}, n_samples_seen_={res['scaler_n_samples_seen']:,})."
        )
        print("Saved files:")
        for key, path in res["saved_files"].items():
            print(f"  - {key}: {path}")
    except Exception as exc:
        print(f"ERROR during preprocessing: {exc}", file=sys.stderr)
        sys.exit(1)
