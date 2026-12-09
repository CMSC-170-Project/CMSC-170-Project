from data_prep import load_csv, train_test_split, handle_missing_values, min_max_scale
from knn import tune_k, knn_predict
from evaluate import (
    compute_metrics,
    print_evaluation_report,
    print_location_breakdown,
    plot_k_vs_accuracy,
    plot_flood_map,
)


DATA_PATH = "data/noah_flood_subset.csv"
SPLIT_FILE = "results/split_indices.json"
PLOT_PATH = "results/k_vs_accuracy.png"
MAP_PATH = "results/laguna_flood_map.png"

FEATURE_COLS = [
    "lon",
    "lat",
    "hazard_5yr",
    "hazard_25yr",
]
TARGET_COL = "var"

RANDOM_SEED = 42
TEST_RATIO = 0.2
K_VALUES = [1, 3, 5, 7, 9, 11, 13, 15]
CV_FOLDS = 5


def main():
    print("1. Loading dataset...")
    X, y, skipped = load_csv(DATA_PATH, FEATURE_COLS, target_col=TARGET_COL)
    print(f"   Loaded {len(X)} samples with {X.shape[1]} features (skipped {skipped} invalid rows).")

    print("2. Splitting into train and test sets...")
    X_train, X_test, y_train, y_test, train_idx, test_idx = train_test_split(
        X, y, test_ratio=TEST_RATIO, seed=RANDOM_SEED, split_file=SPLIT_FILE
    )
    print(f"   Train: {len(train_idx)} | Test: {len(test_idx)} (saved to {SPLIT_FILE})")

    print("3. Handling missing values...")
    X_train, X_test = handle_missing_values(X_train, X_test)

    print(f"4. Tuning k using {CV_FOLDS}-fold cross-validation on training set...")
    best_k, k_accuracies = tune_k(
        X_train,
        y_train,
        K_VALUES,
        n_folds=CV_FOLDS,
        seed=RANDOM_SEED,
        scale_fn=min_max_scale,
    )
    for k in K_VALUES:
        print(f"   k = {k:>2} -> CV Accuracy = {k_accuracies[k] * 100:.2f}%")
    print(f"   Selected best_k = {best_k}")

    plot_k_vs_accuracy(K_VALUES, k_accuracies, best_k=best_k, save_path=PLOT_PATH)
    print(f"   Saved k-tuning plot to {PLOT_PATH}")

    print(f"5. Scaling full train/test split and evaluating KNN (k={best_k})...")
    X_train_scaled, X_test_scaled, _, _ = min_max_scale(X_train, X_test)
    y_pred = knn_predict(X_train_scaled, y_train, X_test_scaled, k=best_k)
    metrics = compute_metrics(y_test, y_pred)
    print_evaluation_report(metrics)

    # Use raw lon/lat columns (0 and 1) for Laguna town summaries and spatial flood map
    print_location_breakdown(X_test[:, :2], y_test, y_pred)
    plot_flood_map(
        all_coords=X[:, :2],
        all_labels=y,
        test_coords=X_test[:, :2],
        y_test=y_test,
        y_pred=y_pred,
        best_k=best_k,
        save_path=MAP_PATH,
    )
    print(f"\n   Saved Laguna flood risk map to {MAP_PATH}")


if __name__ == "__main__":
    main()
