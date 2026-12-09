import utils.session
import utils.net
import utils.http_session
import argparse
import random

from data_prep import load_csv, train_test_split, handle_missing_values, min_max_scale
from knn import tune_k, knn_predict
from kmeans import elbow, best_kmeans, standardize, unstandardize
from evaluate import (
    compute_metrics,
    print_evaluation_report,
    print_location_breakdown,
    plot_k_vs_accuracy,
    plot_flood_map,
    plot_kmeans_flood_map,
)
import matplotlib.pyplot as plt

DATA_PATH = "data/noah_flood_subset.csv"
SPLIT_FILE = "results/split_indices.json"
PLOT_PATH = "results/k_vs_accuracy.png"
MAP_PATH = "results/laguna_flood_map.png"
ELBOW_PLOT_PATH = "results/kmeans_elbow.png"
KMEANS_MAP_PATH = "results/kmeans_flood_map.png"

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
KMEANS_K_VALUES = [1, 2, 3, 4, 5, 6]
KMEANS_K = 3
KMEANS_RESTARTS = 10


def run_knn():
    print("1. Loading dataset...")
    X, y, skipped = load_csv(DATA_PATH, FEATURE_COLS, target_col=TARGET_COL)
    print(
        f"   Loaded {len(X)} samples with {X.shape[1]} features (skipped {skipped} invalid rows)."
    )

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


def plot_kmeans_elbow(k_values, sse_values, save_path=ELBOW_PLOT_PATH):
    import os

    out_dir = os.path.dirname(save_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(k_values, [sse_values[k] for k in k_values], marker="o", linewidth=2)
    plt.title("K-Means Elbow Curve")
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("Within-Cluster SSE")
    plt.xticks(k_values)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def run_kmeans():
    print("1. Loading dataset...")
    X, y, skipped = load_csv(DATA_PATH, FEATURE_COLS, target_col=TARGET_COL)
    print(
        f"   Loaded {len(X)} samples with {X.shape[1]} features (skipped {skipped} invalid rows)."
    )

    print("2. Filling missing values...")
    X_clean, _ = handle_missing_values(X, X)

    print("3. Standardizing features...")
    points, means, stds = standardize([row.tolist() for row in X_clean])

    print(f"4. Evaluating K-Means for k = {KMEANS_K_VALUES}...")
    random.seed(RANDOM_SEED)
    sse_by_k = elbow(points, KMEANS_K_VALUES, restarts=KMEANS_RESTARTS)
    for k in KMEANS_K_VALUES:
        print(f"   k = {k:>2} -> SSE = {sse_by_k[k]:.4f}")

    plot_kmeans_elbow(KMEANS_K_VALUES, sse_by_k)
    print(f"   Saved elbow plot to {ELBOW_PLOT_PATH}")

    print(f"5. Running final K-Means model (k={KMEANS_K})...")
    result = best_kmeans(points, KMEANS_K, restarts=KMEANS_RESTARTS)
    original_centroids = unstandardize(result["final"], means, stds)

    print(f"   Converged in {result['iterations']} iterations")
    print(f"   SSE = {result['sse']:.4f}")
    print("   Centroids (original feature units):")
    for cluster_id, centroid in enumerate(original_centroids):
        cluster_size = result["labels"].count(cluster_id)
        values = ", ".join(f"{value:.4f}" for value in centroid)
        print(f"   Cluster {cluster_id}: {cluster_size} points | [{values}]")

    plot_kmeans_flood_map(
        all_coords=X_clean[:, :2],
        all_labels=y,
        cluster_labels=result["labels"],
        k=KMEANS_K,
        save_path=KMEANS_MAP_PATH,
    )
    print(f"   Saved Laguna K-Means flood map to {KMEANS_MAP_PATH}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run flood-risk analysis models.")
    parser.add_argument(
        "model",
        nargs="?",
        choices=("knn", "kmeans"),
        default="knn",
        help="Model to run (default: knn)",
    )
    args = parser.parse_args(argv)

    if args.model == "kmeans":
        run_kmeans()
    else:
        run_knn()


if __name__ == "__main__":
    main()
