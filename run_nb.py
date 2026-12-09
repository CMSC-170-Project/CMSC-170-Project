import csv
import json
import math
import os
import random
import numpy as np
import matplotlib.pyplot as plt
from naive_bayes import CategoricalNB, GaussianNB
from metrics import summarize, macro_f1

DATA_PATH = "data/noah_flood_subset.csv"
SPLIT_PATH = "results/split_indices.json"
RESULTS_JSON = "results/nb_results.json"
TUNING_PLOT = "results/nb_tuning.png"
MAP_PLOT = "results/nb_flood_map.png"

FEATURE_COLS = ["lon", "lat", "hazard_5yr", "hazard_25yr"]
TARGET_COL = "var"
MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none"}

RANDOM_SEED = 42
CV_FOLDS = 5

K_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]
BINS_GRID = [5, 10, 20, 30]
VS_GRID = [1e-9, 1e-6, 1e-3, 1e-1, 1.0]

HAZARD_STYLES = {
    1: ("Low (1: 0–0.5m)", "#f1c40f"),
    2: ("Medium (2: >0.5–1.5m)", "#e67e22"),
    3: ("High (3: >1.5m)", "#d62728"),
}


def load_shared_dataset(csv_path=DATA_PATH, split_path=SPLIT_PATH):
    rows_X, rows_y = [], []
    with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            raw_y = (row.get(TARGET_COL) or "").strip()
            if raw_y.lower() in MISSING_TOKENS:
                continue
            vals = []
            for col in FEATURE_COLS:
                raw_v = (row.get(col) or "").strip()
                vals.append(np.nan if raw_v.lower() in MISSING_TOKENS else float(raw_v))
            rows_X.append(vals)
            rows_y.append(int(float(raw_y)))

    X = np.array(rows_X, dtype=np.float64)
    y = np.array(rows_y, dtype=np.int64)

    with open(split_path, "r", encoding="utf-8") as f:
        split = json.load(f)
    train_idx = np.array(split["train_indices"], dtype=np.int64)
    test_idx = np.array(split["test_indices"], dtype=np.int64)

    X_train, X_test = X[train_idx].copy(), X[test_idx].copy()
    y_train, y_test = y[train_idx], y[test_idx]

    for j in range(X_train.shape[1]):
        tr_nan = np.isnan(X_train[:, j])
        te_nan = np.isnan(X_test[:, j])
        if tr_nan.any() or te_nan.any():
            fill = float(np.mean(X_train[~tr_nan, j])) if (~tr_nan).any() else 0.0
            X_train[tr_nan, j] = fill
            X_test[te_nan, j] = fill

    return X, y, X_train, X_test, y_train, y_test


def make_folds(n_samples, n_folds=5, seed=42):
    indices = list(range(n_samples))
    random.Random(seed).shuffle(indices)
    folds = [indices[i::n_folds] for i in range(n_folds)]
    for i in range(n_folds):
        val_idx = np.array(folds[i], dtype=np.int64)
        tr_idx = np.array([idx for j, f in enumerate(folds) if j != i for idx in f], dtype=np.int64)
        yield tr_idx, val_idx


def cv_score(make_model, X_train, y_train, n_folds=5, seed=42):
    scores = []
    for tr_idx, val_idx in make_folds(len(X_train), n_folds=n_folds, seed=seed):
        model = make_model().fit(X_train[tr_idx], y_train[tr_idx])
        preds = model.predict(X_train[val_idx])
        scores.append(macro_f1(y_train[val_idx], preds))
    return float(np.mean(scores))


def plot_tuning(cat_scores, vs_scores, save_path=TUNING_PLOT):
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    for nb_ in BINS_GRID:
        ys = [cat_scores[(nb_, k)] for k in K_GRID]
        ax1.plot(K_GRID, ys, marker="o", label=f"n_bins={nb_}")
    ax1.set_xscale("log")
    ax1.set_title("CategoricalNB: Laplace Smoothing (k) vs. CV Macro-F1")
    ax1.set_xlabel("Smoothing k (log scale)")
    ax1.set_ylabel("5-Fold CV Macro-F1")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    ax2.plot(VS_GRID, [vs_scores[v] for v in VS_GRID], marker="o", color="#d62728")
    ax2.set_xscale("log")
    ax2.set_title("GaussianNB: var_smoothing vs. CV Macro-F1")
    ax2.set_xlabel("var_smoothing (log scale)")
    ax2.set_ylabel("5-Fold CV Macro-F1")
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_flood_map(all_coords, all_labels, test_coords, y_test, y_pred, model_name, save_path=MAP_PLOT):
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig, (ax_actual, ax_pred) = plt.subplots(1, 2, figsize=(15, 7), sharex=True, sharey=True)

    for level in (1, 2, 3):
        label_text, color = HAZARD_STYLES[level]
        mask = all_labels == level
        ax_actual.scatter(all_coords[mask, 0], all_coords[mask, 1], s=14, color=color, alpha=0.8, label=label_text)
    ax_actual.set_title("Actual 100-Year Flood Hazard Map (Laguna Sample)")

    ax_pred.scatter(all_coords[:, 0], all_coords[:, 1], s=10, color="#d5dbe1", alpha=0.45, label="Train / Footprint")
    correct_mask = y_pred == y_test
    for level in (1, 2, 3):
        label_text, color = HAZARD_STYLES[level]
        ok = (y_pred == level) & correct_mask
        err = (y_pred == level) & (~correct_mask)
        if np.any(ok):
            ax_pred.scatter(test_coords[ok, 0], test_coords[ok, 1], s=24, color=color, edgecolor="#222222", linewidth=0.35, label=f"Pred {label_text}")
        if np.any(err):
            ax_pred.scatter(test_coords[err, 0], test_coords[err, 1], marker="x", s=28, color=color, linewidth=1.3)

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

    fig.suptitle("Project NOAH 100-Year Flood Risk Levels Across Laguna (Naive Bayes)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close()


def main():
    X, y, X_train, X_test, y_train, y_test = load_shared_dataset()
    print(f"Loaded Train: {X_train.shape}, Test: {X_test.shape}, Classes: {np.unique(y_train).tolist()}")

    results = {}

    maj = int(np.bincount(y_train).argmax())
    results["baseline_majority"] = summarize(y_test, np.full(len(y_test), maj))

    #CategoricalNB
    cat_scores = {}
    best_cat = (-1.0, None)
    for nb_ in BINS_GRID:
        for k in K_GRID:
            score = cv_score(lambda k=k, nb_=nb_: CategoricalNB(k=k, n_bins=nb_), X_train, y_train, CV_FOLDS, RANDOM_SEED)
            cat_scores[(nb_, k)] = score
            if score > best_cat[0]:
                best_cat = (score, (k, nb_))

    best_k, best_bins = best_cat[1]
    cat_model = CategoricalNB(k=best_k, n_bins=best_bins).fit(X_train, y_train)
    cat_pred = cat_model.predict(X_test)
    cat_res = summarize(y_test, cat_pred)
    cat_res["params"] = {"k": best_k, "n_bins": best_bins, "cv_macro_f1": best_cat[0]}
    results["CategoricalNB"] = cat_res

    # GaussianNB
    vs_scores = {}
    best_gauss = (-1.0, None)
    for vs in VS_GRID:
        score = cv_score(lambda vs=vs: GaussianNB(var_smoothing=vs), X_train, y_train, CV_FOLDS, RANDOM_SEED)
        vs_scores[vs] = score
        if score > best_gauss[0]:
            best_gauss = (score, vs)

    best_vs = best_gauss[1]
    gauss_model = GaussianNB(var_smoothing=best_vs).fit(X_train, y_train)
    gauss_pred = gauss_model.predict(X_test)
    gauss_res = summarize(y_test, gauss_pred)
    gauss_res["params"] = {"var_smoothing": best_vs, "cv_macro_f1": best_gauss[0]}
    results["GaussianNB"] = gauss_res

    print(f"\n{'Method':20s} | {'Accuracy':>8s} | {'Macro-P':>8s} | {'Macro-R':>8s} | {'Macro-F1':>8s}")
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
    plot_tuning(cat_scores, vs_scores)
    plot_flood_map(X[:, :2], y, X_test[:, :2], y_test, best_pred, best_name)

    os.makedirs("results", exist_ok=True)
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {RESULTS_JSON}, {TUNING_PLOT}, and {MAP_PLOT}")


if __name__ == "__main__":
    main()