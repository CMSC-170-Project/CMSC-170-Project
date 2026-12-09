import utils.session
import utils.net
import utils.http_session
import argparse
import json
import math
import os
import random

import matplotlib.pyplot as plt
import numpy as np

from data_prep import handle_missing_values, load_csv, min_max_scale, train_test_split
from evaluate import (
    compute_metrics,
    plot_flood_map,
    plot_k_vs_accuracy,
    plot_kmeans_flood_map,
    print_evaluation_report,
    print_location_breakdown,
)
from kmeans import best_kmeans, elbow, standardize, unstandardize
from knn import knn_predict, tune_k
from metrics import macro_f1, summarize
from naive_bayes import CategoricalNB, GaussianNB

DATA_PATH = "data/noah_flood_subset.csv"
SPLIT_FILE = "results/split_indices.json"

# KNN paths
PLOT_PATH = "results/k_vs_accuracy.png"
MAP_PATH = "results/laguna_flood_map.png"

# K-Means paths
ELBOW_PLOT_PATH = "results/kmeans_elbow.png"
KMEANS_MAP_PATH = "results/kmeans_flood_map.png"

# Naive Bayes paths
NB_RESULTS_JSON = "results/nb_results.json"
NB_TUNING_PLOT = "results/nb_tuning.png"
NB_MAP_PLOT = "results/nb_flood_map.png"

FEATURE_COLS = [
    "lon",
    "lat",
    "hazard_5yr",
    "hazard_25yr",
]
TARGET_COL = "var"

RANDOM_SEED = 42
TEST_RATIO = 0.2
CV_FOLDS = 5

# KNN hyperparameters
K_VALUES = [1, 3, 5, 7, 9, 11, 13, 15]

# K-Means hyperparameters
KMEANS_K_VALUES = [1, 2, 3, 4, 5, 6]
KMEANS_K = 3
KMEANS_RESTARTS = 10

# Naive Bayes hyperparameters
NB_K_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]
NB_BINS_GRID = [5, 10, 20, 30]
NB_VS_GRID = [1e-9, 1e-6, 1e-3, 1e-1, 1.0]

HAZARD_STYLES = {
    1: ("Low (1: 0–0.5m)", "#f1c40f"),
    2: ("Medium (2: >0.5–1.5m)", "#e67e22"),
    3: ("High (3: >1.5m)", "#d62728"),
}


# ---------------------------------------------------------------------------
# KNN Pipeline
# ---------------------------------------------------------------------------

# run_knn: runs the whole KNN pipeline from start to finish.
#   1. loads the CSV (features + hazard label, skipping invalid rows)
#   2. splits it into train/test (80/20) and saves the split indices so the
#      other models can reuse the exact same split
#   3. fills in missing values
#   4. picks the best k using 5-fold cross-validation on the training set only
#   5. scales the features, predicts the test set with the best k, and prints
#      the metrics plus a per-town breakdown
#   6. saves the k-vs-accuracy plot and the Laguna flood map
# returns: the summary metrics (accuracy, macro precision/recall/F1)
def run_knn():
    print("\n" + "=" * 70)
    print("RUNNING MODEL 1: K-NEAREST NEIGHBORS (KNN)")
    print("=" * 70)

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
    return summarize(y_test, y_pred)


# ---------------------------------------------------------------------------
# K-Means Pipeline
# ---------------------------------------------------------------------------

# plot_kmeans_elbow: draws the elbow curve for K-Means.
#   x-axis = number of clusters (k), y-axis = within-cluster SSE (how spread
#   out the points are around their cluster centers). The "bend" in the line
#   hints at a good number of clusters.
# inputs: the list of k values, a dict of {k: SSE}, and where to save the image
# returns: nothing, it just saves the picture
def plot_kmeans_elbow(k_values, sse_values, save_path=ELBOW_PLOT_PATH):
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


# run_kmeans: runs the whole K-Means pipeline. K-Means is unsupervised, so it
# groups the points by similarity and does not learn from the hazard labels.
#   1. loads the CSV and fills in missing values
#   2. standardizes the features (so lon/lat and the hazard levels count equally)
#   3. tries k = 1..6 (with random restarts) and prints the SSE for each,
#      then saves the elbow plot
#   4. fits the final model with the fixed KMEANS_K (3, one per hazard level)
#   5. converts the centroids back to the original units and prints the
#      cluster sizes
#   6. saves a map of the clusters next to the actual hazard levels
# note: it uses all the data (no train/test split) and gives no accuracy
# returns: the final K-Means result (labels, centroids, SSE, iterations)
def run_kmeans():
    print("\n" + "=" * 70)
    print("RUNNING MODEL 2: K-MEANS CLUSTERING")
    print("=" * 70)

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
    return result


# ---------------------------------------------------------------------------
# Naive Bayes Pipeline
# ---------------------------------------------------------------------------

# _make_folds: makes the train/validation splits for k-fold cross-validation.
#   shuffles the sample indices (using the seed so it is repeatable), deals
#   them out into n_folds groups, then yields one (train_indices,
#   validation_indices) pair per fold. Each group is used as the validation
#   set exactly once.
# the leading underscore means it is a helper used only inside this file
def _make_folds(n_samples, n_folds=5, seed=42):
    indices = list(range(n_samples))
    random.Random(seed).shuffle(indices)
    folds = [indices[i::n_folds] for i in range(n_folds)]
    for i in range(n_folds):
        val_idx = np.array(folds[i], dtype=np.int64)
        tr_idx = np.array(
            [idx for j, f in enumerate(folds) if j != i for idx in f], dtype=np.int64
        )
        yield tr_idx, val_idx


# _nb_cv_score: scores one Naive Bayes setting using cross-validation.
#   make_model is a function that builds a fresh model with the settings being
#   tested. For each fold it trains on the training part, predicts the
#   validation part, and measures macro-F1.
# returns: the average macro-F1 across all folds (higher = better setting)
def _nb_cv_score(make_model, X_train, y_train, n_folds=5, seed=42):
    scores = []
    for tr_idx, val_idx in _make_folds(len(X_train), n_folds=n_folds, seed=seed):
        model = make_model().fit(X_train[tr_idx], y_train[tr_idx])
        preds = model.predict(X_train[val_idx])
        scores.append(macro_f1(y_train[val_idx], preds))
    return float(np.mean(scores))


# plot_nb_tuning: saves a figure with two side-by-side graphs showing how the
# Naive Bayes settings affected the cross-validation macro-F1.
#   left:  CategoricalNB, smoothing k (x-axis) with one line per number of bins
#   right: GaussianNB, var_smoothing (x-axis)
# inputs: dicts of CV scores for each setting (cat_scores, vs_scores)
# returns: nothing, it just saves the picture
def plot_nb_tuning(cat_scores, vs_scores, save_path=NB_TUNING_PLOT):
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    for nb_ in NB_BINS_GRID:
        ys = [cat_scores[(nb_, k)] for k in NB_K_GRID]
        ax1.plot(NB_K_GRID, ys, marker="o", label=f"n_bins={nb_}")
    ax1.set_xscale("log")
    ax1.set_title("CategoricalNB: Laplace Smoothing (k) vs. CV Macro-F1")
    ax1.set_xlabel("Smoothing k (log scale)")
    ax1.set_ylabel("5-Fold CV Macro-F1")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    ax2.plot(NB_VS_GRID, [vs_scores[v] for v in NB_VS_GRID], marker="o", color="#d62728")
    ax2.set_xscale("log")
    ax2.set_title("GaussianNB: var_smoothing vs. CV Macro-F1")
    ax2.set_xlabel("var_smoothing (log scale)")
    ax2.set_ylabel("5-Fold CV Macro-F1")
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# plot_nb_flood_map: draws two maps of Laguna side by side and saves them.
#   left:  the actual hazard level of every point (yellow/orange/red)
#   right: the model's predictions for the test points, colored by predicted
#          level. Correct predictions are dots with an outline, wrong ones are
#          X marks. Training points are shown in light gray as the background.
#   the title shows the test accuracy, and the aspect ratio is adjusted for
#   Laguna's latitude so the map is not stretched.
# inputs: all coordinates + labels, the test coordinates, the true and
# predicted test labels, and the name of the model used
# returns: nothing, it just saves the picture
def plot_nb_flood_map(
    all_coords, all_labels, test_coords, y_test, y_pred, model_name, save_path=NB_MAP_PLOT
):
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig, (ax_actual, ax_pred) = plt.subplots(1, 2, figsize=(15, 7), sharex=True, sharey=True)

    for level in (1, 2, 3):
        label_text, color = HAZARD_STYLES[level]
        mask = all_labels == level
        ax_actual.scatter(
            all_coords[mask, 0], all_coords[mask, 1], s=14, color=color, alpha=0.8, label=label_text
        )
    ax_actual.set_title("Actual 100-Year Flood Hazard Map (Laguna Sample)")

    ax_pred.scatter(
        all_coords[:, 0], all_coords[:, 1], s=10, color="#d5dbe1", alpha=0.45, label="Train / Footprint"
    )
    correct_mask = y_pred == y_test
    for level in (1, 2, 3):
        label_text, color = HAZARD_STYLES[level]
        ok = (y_pred == level) & correct_mask
        err = (y_pred == level) & (~correct_mask)
        if np.any(ok):
            ax_pred.scatter(
                test_coords[ok, 0],
                test_coords[ok, 1],
                s=24,
                color=color,
                edgecolor="#222222",
                linewidth=0.35,
                label=f"Pred {label_text}",
            )
        if np.any(err):
            ax_pred.scatter(
                test_coords[err, 0], test_coords[err, 1], marker="x", s=28, color=color, linewidth=1.3
            )

    ax_pred.scatter([], [], marker="x", s=30, color="#333333", linewidth=1.3, label="Misclassified Test Pt")
    acc_pct = float(np.mean(correct_mask)) * 100.0
    ax_pred.set_title(f"{model_name} Predicted Flood Risk (Test Acc={acc_pct:.2f}%)")

    geo_aspect = 1.0 / math.cos(math.radians(14.28))
    for ax in (ax_actual, ax_pred):
        ax.set_aspect(geo_aspect)
        ax.set_xlabel("Longitude (°E)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="upper left", fontsize=8, framealpha=0.92)
    ax_actual.set_ylabel("Latitude (°N)")

    fig.suptitle(
        "Project NOAH 100-Year Flood Risk Levels Across Laguna (Naive Bayes)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close()


# run_nb: runs the whole Naive Bayes pipeline (two versions of the model).
#   1. loads the CSV, splits train/test with the same saved split as KNN,
#      and fills in missing values
#   2. computes a baseline that always predicts the most common class, to see
#      whether the models do better than just guessing the majority
#   3. tunes CategoricalNB (number of bins and smoothing k) with 5-fold CV
#      and tests the best one on the test set
#   4. tunes GaussianNB (var_smoothing) the same way
#   5. prints a comparison table of the baseline and both models
#   6. picks the better model by macro-F1, prints its per-town breakdown,
#      and saves the tuning plot, the flood map, and a results JSON file
# returns: a dict with the results of the baseline and both models
def run_nb():
    print("\n" + "=" * 70)
    print("RUNNING MODEL 3: NAIVE BAYES (CATEGORICAL & GAUSSIAN)")
    print("=" * 70)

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

    results = {}
    maj = int(np.bincount(y_train.astype(int)).argmax())
    results["baseline_majority"] = summarize(y_test, np.full(len(y_test), maj))

    print(f"4. Tuning CategoricalNB ({CV_FOLDS}-fold CV)...")
    cat_scores = {}
    best_cat = (-1.0, None)
    for nb_ in NB_BINS_GRID:
        for k in NB_K_GRID:
            score = _nb_cv_score(
                lambda k=k, nb_=nb_: CategoricalNB(k=k, n_bins=nb_),
                X_train,
                y_train,
                CV_FOLDS,
                RANDOM_SEED,
            )
            cat_scores[(nb_, k)] = score
            if score > best_cat[0]:
                best_cat = (score, (k, nb_))

    best_k, best_bins = best_cat[1]
    print(f"   Selected CategoricalNB: k={best_k}, n_bins={best_bins} (CV Macro-F1={best_cat[0]:.4f})")
    cat_model = CategoricalNB(k=best_k, n_bins=best_bins).fit(X_train, y_train)
    cat_pred = cat_model.predict(X_test)
    cat_res = summarize(y_test, cat_pred)
    cat_res["params"] = {"k": best_k, "n_bins": best_bins, "cv_macro_f1": best_cat[0]}
    results["CategoricalNB"] = cat_res

    print(f"5. Tuning GaussianNB ({CV_FOLDS}-fold CV)...")
    vs_scores = {}
    best_gauss = (-1.0, None)
    for vs in NB_VS_GRID:
        score = _nb_cv_score(
            lambda vs=vs: GaussianNB(var_smoothing=vs),
            X_train,
            y_train,
            CV_FOLDS,
            RANDOM_SEED,
        )
        vs_scores[vs] = score
        if score > best_gauss[0]:
            best_gauss = (score, vs)

    best_vs = best_gauss[1]
    print(f"   Selected GaussianNB: var_smoothing={best_vs} (CV Macro-F1={best_gauss[0]:.4f})")
    gauss_model = GaussianNB(var_smoothing=best_vs).fit(X_train, y_train)
    gauss_pred = gauss_model.predict(X_test)
    gauss_res = summarize(y_test, gauss_pred)
    gauss_res["params"] = {"var_smoothing": best_vs, "cv_macro_f1": best_gauss[0]}
    results["GaussianNB"] = gauss_res

    print(
        f"\n{'Method':20s} | {'Accuracy':>8s} | {'Macro-P':>8s} | {'Macro-R':>8s} | {'Macro-F1':>8s}"
    )
    print("-" * 64)
    for name, r in results.items():
        print(
            f"{name:20s} | {r['accuracy']*100:7.2f}% | {r['macro_precision']:8.4f} | "
            f"{r['macro_recall']:8.4f} | {r['macro_f1']:8.4f}"
        )

    best_name, best_pred = (
        ("CategoricalNB", cat_pred)
        if cat_res["macro_f1"] >= gauss_res["macro_f1"]
        else ("GaussianNB", gauss_pred)
    )
    print_location_breakdown(X_test[:, :2], y_test, best_pred)

    plot_nb_tuning(cat_scores, vs_scores)
    plot_nb_flood_map(X[:, :2], y, X_test[:, :2], y_test, best_pred, best_name)

    os.makedirs("results", exist_ok=True)
    with open(NB_RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n   Saved {NB_RESULTS_JSON}, {NB_TUNING_PLOT}, and {NB_MAP_PLOT}")
    return results


# ---------------------------------------------------------------------------
# Run All & Entry Point
# ---------------------------------------------------------------------------

# run_all: runs KNN, K-Means, and Naive Bayes one after another, then prints
# a final comparison.
#   - a table comparing the supervised models (majority baseline, KNN,
#     CategoricalNB, GaussianNB) on accuracy and macro precision/recall/F1
#   - a separate short summary for K-Means (SSE and iterations), since
#     clustering has no accuracy to compare
def run_all():
    knn_res = run_knn()
    kmeans_res = run_kmeans()
    nb_res = run_nb()

    print("\n" + "=" * 70)
    print("FINAL SIDE-BY-SIDE COMPARISON (SUPERVISED CLASSIFIERS)")
    print("=" * 70)
    summary_rows = {
        "Majority Baseline": nb_res["baseline_majority"],
        "KNN": knn_res,
        "CategoricalNB": nb_res["CategoricalNB"],
        "GaussianNB": nb_res["GaussianNB"],
    }
    print(
        f"{'Model':20s} | {'Accuracy':>8s} | {'Macro-P':>8s} | {'Macro-R':>8s} | {'Macro-F1':>8s}"
    )
    print("-" * 64)
    for name, r in summary_rows.items():
        print(
            f"{name:20s} | {r['accuracy']*100:7.2f}% | {r['macro_precision']:8.4f} | "
            f"{r['macro_recall']:8.4f} | {r['macro_f1']:8.4f}"
        )

    print("\nUNSUPERVISED CLUSTERING SUMMARY (K-MEANS)")
    print("-" * 64)
    print(
        f"K-Means (k={KMEANS_K})     | SSE = {kmeans_res['sse']:.4f} | "
        f"Iterations = {kmeans_res['iterations']}"
    )


# main: the entry point. Reads which model to run from the command line and
# calls the matching function.
#   python main.py          -> runs everything (default)
#   python main.py knn      -> KNN only
#   python main.py kmeans   -> K-Means only
#   python main.py nb       -> Naive Bayes only ("naive_bayes" also works)
# argv is optional so the function can also be called from other code
def main(argv=None):
    parser = argparse.ArgumentParser(description="Run flood-risk analysis models.")
    parser.add_argument(
        "model",
        nargs="?",
        choices=("all", "knn", "kmeans", "nb", "naive_bayes"),
        default="all",
        help="Model to run: all, knn, kmeans, or nb (default: all)",
    )
    args = parser.parse_args(argv)

    if args.model == "knn":
        run_knn()
    elif args.model == "kmeans":
        run_kmeans()
    elif args.model in ("nb", "naive_bayes"):
        run_nb()
    else:
        run_all()


if __name__ == "__main__":
    main()