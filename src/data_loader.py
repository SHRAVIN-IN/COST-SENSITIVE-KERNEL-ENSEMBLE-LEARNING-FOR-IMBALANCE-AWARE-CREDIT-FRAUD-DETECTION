"""Data loading utilities for the credit card fraud detection dataset."""

from pathlib import Path
import pandas as pd

DEFAULT_DATA_PATH = Path("data") / "raw" / "creditcard.csv"


def load_credit_card_data(data_path: Path | str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the raw credit card fraud dataset without modifying it.

    Parameters
    ----------
    data_path:
        Relative or absolute path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Loaded dataset.

    Raises
    ------
    FileNotFoundError
        If the dataset file does not exist at ``data_path``.
    ValueError
        If the file is empty or missing required columns (``Class``, ``Amount``).
    """
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Place creditcard.csv in data/raw/."
        )
    if not path.is_file():
        raise ValueError(f"Expected a file path, got: '{path}'.")

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Dataset file '{path}' is empty.") from exc
    except Exception as exc:
        raise RuntimeError(f"Failed to read CSV file '{path}': {exc}") from exc

    required_cols = {"Class", "Amount"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Dataset is missing required column(s): {sorted(missing_cols)}"
        )

    return df
