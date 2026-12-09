import csv
import json
import os
import random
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


def train_test_split(X, y, test_ratio=0.2, seed=42, split_file="results/split_indices.json"):
    """Split dataset into train/test sets with a fixed seed and save indices for teammates."""
    n_samples = len(X)
    indices = list(range(n_samples))

    # Fixed seed ensures KNN, Naive Bayes, and K-Means evaluate on the exact same split
    rng = random.Random(seed)
    rng.shuffle(indices)

    split_point = int(n_samples * (1.0 - test_ratio))
    train_idx = indices[:split_point]
    test_idx = indices[split_point:]

    if split_file:
        split_dir = os.path.dirname(split_file)
        if split_dir:
            os.makedirs(split_dir, exist_ok=True)
        payload = {
            "seed": seed,
            "test_ratio": test_ratio,
            "n_samples": n_samples,
            "train_indices": train_idx,
            "test_indices": test_idx,
        }
        with open(split_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx], train_idx, test_idx


def handle_missing_values(X_train, X_test):
    """Fill NaN entries using column means computed only from the training split."""
    X_train_clean = X_train.copy()
    X_test_clean = X_test.copy()

    for col_idx in range(X_train_clean.shape[1]):
        train_col = X_train_clean[:, col_idx]
        valid_mask = ~np.isnan(train_col)

        # Compute mean only on training rows to avoid data leakage from the test set
        fill_val = float(np.mean(train_col[valid_mask])) if np.any(valid_mask) else 0.0

        train_nan_mask = np.isnan(X_train_clean[:, col_idx])
        test_nan_mask = np.isnan(X_test_clean[:, col_idx])

        X_train_clean[train_nan_mask, col_idx] = fill_val
        X_test_clean[test_nan_mask, col_idx] = fill_val

    return X_train_clean, X_test_clean


def min_max_scale(X_train, X_test):
    """Scale features to [0, 1] using min and max values learned from the training set."""
    # Fit bounds strictly on X_train so test range never influences training scaling
    mins = np.min(X_train, axis=0)
    maxs = np.max(X_train, axis=0)
    ranges = maxs - mins

    X_train_scaled = np.zeros_like(X_train, dtype=np.float64)
    X_test_scaled = np.zeros_like(X_test, dtype=np.float64)

    for col_idx in range(X_train.shape[1]):
        if ranges[col_idx] == 0.0:
            # Constant feature carries no distance signal; keep as 0.0 to avoid 0/0
            X_train_scaled[:, col_idx] = 0.0
            X_test_scaled[:, col_idx] = 0.0
        else:
            X_train_scaled[:, col_idx] = (X_train[:, col_idx] - mins[col_idx]) / ranges[col_idx]
            X_test_scaled[:, col_idx] = (X_test[:, col_idx] - mins[col_idx]) / ranges[col_idx]

    return X_train_scaled, X_test_scaled, mins, maxs
