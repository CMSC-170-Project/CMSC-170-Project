import csv
import os
import numpy as np


MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none"}


def _is_missing(value):
    return value is None or str(value).strip().lower() in MISSING_TOKENS


def load_csv(filepath, feature_cols, target_col="var"):
    """Load numeric features and integer hazard labels from a CSV file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset file not found: {filepath}")

    rows_X = []
    rows_y = []
    skipped_rows = 0

    with open(filepath, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file is empty: {filepath}")

        missing_cols = [c for c in feature_cols + [target_col] if c not in reader.fieldnames]
        if missing_cols:
            raise ValueError(f"Missing expected columns in CSV: {missing_cols}")

        for row in reader:
            raw_target = row.get(target_col)
            if _is_missing(raw_target):
                skipped_rows += 1
                continue

            try:
                # Allow strings like "1" or "1.0" for integer hazard labels
                target_val = int(float(str(raw_target).strip()))
            except ValueError:
                skipped_rows += 1
                continue

            feature_vals = []
            for col in feature_cols:
                raw_val = row.get(col)
                if _is_missing(raw_val):
                    feature_vals.append(np.nan)
                else:
                    try:
                        feature_vals.append(float(str(raw_val).strip()))
                    except ValueError:
                        feature_vals.append(np.nan)

            rows_X.append(feature_vals)
            rows_y.append(target_val)

    if not rows_X:
        raise ValueError("No valid rows loaded from CSV.")

    X = np.array(rows_X, dtype=np.float64)
    y = np.array(rows_y, dtype=np.int64)
    return X, y, skipped_rows
