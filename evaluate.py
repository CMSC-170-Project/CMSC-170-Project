import math
import os
import numpy as np
import matplotlib.pyplot as plt


# Reference town/city hall coordinates in Laguna (lat, lon) for spatial labeling & summaries
LAGUNA_LOCATIONS = [
    ("San Pedro", 14.3518, 121.0384),
    ("Biñan", 14.3427, 121.0807),
    ("Santa Rosa", 14.2843, 121.0889),
    ("Cabuyao", 14.2726, 121.1262),
    ("Calamba", 14.2117, 121.1653),
    ("Los Baños", 14.1788, 121.2419),
    ("Bay", 14.1320, 121.2569),
    ("Alaminos", 14.0635, 121.2451),
    ("Calauan", 14.1466, 121.3148),
    ("San Pablo", 14.0683, 121.3256),
    ("Victoria", 14.2250, 121.3250),
    ("Pila", 14.2347, 121.3641),
    ("Santa Cruz", 14.2814, 121.4161),
    ("Nagcarlan", 14.1364, 121.4165),
    ("Liliw", 14.1300, 121.4360),
    ("Pagsanjan", 14.2729, 121.4558),
    ("Lumban", 14.2905, 121.4582),
    ("Majayjay", 14.1463, 121.4729),
    ("Cavinti", 14.2450, 121.5070),
    ("Luisiana", 14.1850, 121.5109),
    ("Paete", 14.3647, 121.4829),
    ("Pakil", 14.3808, 121.4786),
    ("Siniloan", 14.4215, 121.4444),
    ("Mabitac", 14.4283, 121.4263),
    ("Santa Maria", 14.4700, 121.4300),
]

# Well-spaced subset of towns to label directly on the map without overlapping text
MAP_LABEL_OFFSETS = {
    "San Pedro": (-8, 6),
    "Santa Rosa": (-18, -10),
    "Calamba": (-16, -11),
    "Los Baños": (-12, -11),
    "San Pablo": (-12, -11),
    "Calauan": (6, 4),
    "Victoria": (-20, 6),
    "Santa Cruz": (-22, 8),
    "Pagsanjan": (-8, -13),
    "Siniloan": (6, -6),
    "Santa Maria": (-18, 7),
    "Cavinti": (6, 5),
    "Nagcarlan": (-18, -10),
}

HAZARD_STYLES = {
    1: ("Low (1: 0–0.5m)", "#f1c40f"),
    2: ("Medium (2: >0.5–1.5m)", "#e67e22"),
    3: ("High (3: >1.5m)", "#d62728"),
}


def build_confusion_matrix(y_true, y_pred, labels=None):
    """Build a C x C confusion matrix where rows are actual labels and columns are predicted."""
    if labels is None:
        labels = sorted(set(int(v) for v in y_true) | set(int(v) for v in y_pred))

    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)

    for actual, predicted in zip(y_true, y_pred):
        r = label_to_idx[int(actual)]
        c = label_to_idx[int(predicted)]
        matrix[r, c] += 1

    return matrix, labels


def compute_metrics(y_true, y_pred, labels=None):
    """Compute accuracy, per-class precision/recall/F1, macro averages, and confusion matrix."""
    if len(y_true) == 0:
        raise ValueError("y_true cannot be empty.")

    matrix, labels = build_confusion_matrix(y_true, y_pred, labels=labels)
    total = int(np.sum(matrix))
    correct = int(np.trace(matrix))
    accuracy = correct / total

    per_class = {}
    precisions = []
    recalls = []
    f1_scores = []

    for idx, label in enumerate(labels):
        tp = int(matrix[idx, idx])
        fp = int(np.sum(matrix[:, idx]) - tp)
        fn = int(np.sum(matrix[idx, :]) - tp)
        support = int(np.sum(matrix[idx, :]))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

    return {
        "accuracy": accuracy,
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1_scores)),
        "per_class": per_class,
        "confusion_matrix": matrix,
        "labels": labels,
    }


def print_evaluation_report(metrics):
    """Print summary scores, per-class breakdown, and confusion matrix."""
    print("\n=== KNN Evaluation Report ===")
    print(f"Accuracy        : {metrics['accuracy'] * 100:.2f}%")
    print(f"Macro Precision : {metrics['macro_precision']:.4f}")
    print(f"Macro Recall    : {metrics['macro_recall']:.4f}")
    print(f"Macro F1-Score  : {metrics['macro_f1']:.4f}")

    print("\nPer-Class Metrics:")
    print(f"{'Class':>8} | {'Precision':>9} | {'Recall':>8} | {'F1-Score':>8} | {'Support':>7}")
    print("-" * 52)
    for label in metrics["labels"]:
        stats = metrics["per_class"][label]
        print(
            f"{label:>8} | {stats['precision']:>9.4f} | {stats['recall']:>8.4f} | "
            f"{stats['f1']:>8.4f} | {stats['support']:>7}"
        )

    labels = metrics["labels"]
    cm = metrics["confusion_matrix"]
    print("\nConfusion Matrix (Rows = Actual, Cols = Predicted):")
    header = "Actual\\Pred | " + " | ".join(f"{lbl:>6}" for lbl in labels)
    print(header)
    print("-" * len(header))
    for i, lbl in enumerate(labels):
        row_vals = " | ".join(f"{cm[i, j]:>6}" for j in range(len(labels)))
        print(f"{lbl:>11} | {row_vals}")


def plot_k_vs_accuracy(
    k_values,
    k_accuracies,
    best_k=None,
    save_path="results/k_vs_accuracy.png",
    show_plot=False,
):
    """Plot cross-validation accuracy across tested k values and save the figure."""
    out_dir = os.path.dirname(save_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    scores = [k_accuracies[k] * 100.0 for k in k_values]

    plt.figure(figsize=(8, 5))
    plt.plot(k_values, scores, marker="o", linewidth=2, color="#1f77b4", label="CV Accuracy")

    # Add vertical padding so peak point annotations stay clear of the top frame
    pad = max(0.5, (max(scores) - min(scores)) * 0.18)
    plt.ylim(min(scores) - pad, max(scores) + pad * 1.4)

    if best_k is not None and best_k in k_accuracies:
        best_score = k_accuracies[best_k] * 100.0
        plt.scatter([best_k], [best_score], color="#d62728", s=100, zorder=5, label=f"Best k = {best_k}")
        align = "left" if best_k == min(k_values) else ("right" if best_k == max(k_values) else "center")
        plt.annotate(
            f"k={best_k} ({best_score:.2f}%)",
            xy=(best_k, best_score),
            xytext=(0, 10),
            textcoords="offset points",
            ha=align,
            fontsize=9,
            fontweight="bold",
        )

    plt.title("KNN Hyperparameter Tuning: k vs. Cross-Validation Accuracy")
    plt.xlabel("Number of Neighbors (k)")
    plt.ylabel("Validation Accuracy (%)")
    plt.xticks(k_values)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)

    if show_plot:
        plt.show()
    plt.close()


def assign_nearest_location(lon, lat, locations=LAGUNA_LOCATIONS):
    """Find the nearest Laguna city/municipality center using cosine-adjusted Euclidean distance."""
    cos_lat = math.cos(math.radians(lat))
    best_name = None
    best_dist_sq = float("inf")

    for name, town_lat, town_lon in locations:
        dx = (lon - town_lon) * cos_lat
        dy = lat - town_lat
        dist_sq = dx * dx + dy * dy
        if dist_sq < best_dist_sq:
            best_dist_sq = dist_sq
            best_name = name

    return best_name


def print_location_breakdown(coords, y_true, y_pred):
    """Print test accuracy and hazard-level counts grouped by nearest Laguna municipality."""
    grouped = {}
    for (lon, lat), actual, pred in zip(coords, y_true, y_pred):
        town = assign_nearest_location(float(lon), float(lat))
        if town not in grouped:
            grouped[town] = {
                "total": 0,
                "correct": 0,
                "actual": {1: 0, 2: 0, 3: 0},
                "pred": {1: 0, 2: 0, 3: 0},
            }
        entry = grouped[town]
        entry["total"] += 1
        if int(actual) == int(pred):
            entry["correct"] += 1
        entry["actual"][int(actual)] += 1
        entry["pred"][int(pred)] += 1

    print("\nFlood Risk Breakdown by Nearest Laguna Location (Test Set, approx. town centers):")
    print(
        f"{'Location':<14} | {'Pts':>3} | {'Acc':>6} | "
        f"{'Actual (L/M/H)':>14} | {'Pred (L/M/H)':>14}"
    )
    print("-" * 64)

    for town, stats in sorted(grouped.items(), key=lambda kv: (-kv[1]["total"], kv[0])):
        acc = (stats["correct"] / stats["total"]) * 100.0
        act_str = f"{stats['actual'][1]:>2}/{stats['actual'][2]:>2}/{stats['actual'][3]:>2}"
        pred_str = f"{stats['pred'][1]:>2}/{stats['pred'][2]:>2}/{stats['pred'][3]:>2}"
        print(f"{town:<14} | {stats['total']:>3} | {acc:>5.1f}% | {act_str:>14} | {pred_str:>14}")


def _draw_laguna_town_labels(ax):
    """Overlay reference Laguna municipality pins and non-overlapping text labels."""
    for name, town_lat, town_lon in LAGUNA_LOCATIONS:
        if name not in MAP_LABEL_OFFSETS:
            continue
        ax.scatter(
            [town_lon],
            [town_lat],
            marker="^",
            s=36,
            color="#111111",
            edgecolor="white",
            linewidth=0.6,
            zorder=6,
        )
        dx, dy = MAP_LABEL_OFFSETS[name]
        ax.annotate(
            name,
            xy=(town_lon, town_lat),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.5,
            fontweight="bold",
            color="#111111",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75),
            zorder=7,
        )


def plot_flood_map(
    all_coords,
    all_labels,
    test_coords,
    y_test,
    y_pred,
    best_k,
    save_path="results/laguna_flood_map.png",
    show_plot=False,
):
    """Plot actual vs. KNN-predicted 100-year flood risk levels across Laguna."""
    out_dir = os.path.dirname(save_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(15, 7), sharex=True, sharey=True)
    ax_actual, ax_pred = axes

    # Left panel: all sampled Laguna flood points colored by ground-truth 100-year hazard level
    for level in (1, 2, 3):
        label_text, color = HAZARD_STYLES[level]
        mask = all_labels == level
        ax_actual.scatter(
            all_coords[mask, 0],
            all_coords[mask, 1],
            s=14,
            color=color,
            alpha=0.8,
            label=label_text,
            zorder=level + 1,
        )

    ax_actual.set_title("Actual 100-Year Flood Hazard Map (Laguna Sample)")

    # Right panel: faint full-sample footprint + test set predictions (correct vs. missed)
    ax_pred.scatter(
        all_coords[:, 0],
        all_coords[:, 1],
        s=10,
        color="#d5dbe1",
        alpha=0.45,
        label="Train / Footprint",
        zorder=1,
    )

    correct_mask = y_pred == y_test
    for level in (1, 2, 3):
        label_text, color = HAZARD_STYLES[level]
        level_ok = (y_pred == level) & correct_mask
        level_err = (y_pred == level) & (~correct_mask)
        if np.any(level_ok):
            ax_pred.scatter(
                test_coords[level_ok, 0],
                test_coords[level_ok, 1],
                s=24,
                color=color,
                edgecolor="#222222",
                linewidth=0.35,
                label=f"Pred {label_text}",
                zorder=level + 2,
            )
        if np.any(level_err):
            ax_pred.scatter(
                test_coords[level_err, 0],
                test_coords[level_err, 1],
                marker="x",
                s=28,
                color=color,
                linewidth=1.3,
                zorder=level + 3,
            )

    # Dummy legend entry explaining X markers for misclassified test points
    ax_pred.scatter([], [], marker="x", s=30, color="#333333", linewidth=1.3, label="Misclassified Test Pt")
    acc_pct = float(np.mean(correct_mask)) * 100.0
    ax_pred.set_title(f"KNN Predicted Flood Risk (Test Set, k={best_k}, Acc={acc_pct:.2f}%)")

    # Preserve approximate geographic proportions at Laguna's latitude (~14.28° N)
    geo_aspect = 1.0 / math.cos(math.radians(14.28))
    for ax in axes:
        _draw_laguna_town_labels(ax)
        ax.set_aspect(geo_aspect)
        ax.set_xlabel("Longitude (°E)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="upper left", fontsize=8, framealpha=0.92)

    ax_actual.set_ylabel("Latitude (°N)")
    fig.suptitle("Project NOAH 100-Year Flood Risk Levels Across Laguna", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)

    if show_plot:
        plt.show()
    plt.close()


def plot_kmeans_flood_map(
    all_coords,
    all_labels,
    cluster_labels,
    k,
    save_path="results/kmeans_flood_map.png",
    show_plot=False,
):
    """Plot actual flood-risk levels beside K-Means cluster assignments."""
    if len(all_coords) != len(all_labels) or len(all_coords) != len(cluster_labels):
        raise ValueError("Coordinates, flood labels, and cluster labels must have equal lengths.")

    out_dir = os.path.dirname(save_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(15, 7), sharex=True, sharey=True)
    ax_actual, ax_clusters = axes

    for level in sorted(HAZARD_STYLES):
        label_text, color = HAZARD_STYLES[level]
        mask = all_labels == level
        if np.any(mask):
            ax_actual.scatter(
                all_coords[mask, 0],
                all_coords[mask, 1],
                s=14,
                color=color,
                alpha=0.8,
                label=label_text,
                zorder=level + 1,
            )
    ax_actual.set_title("Actual 100-Year Flood Hazard")

    cluster_labels = np.asarray(cluster_labels)
    cmap = plt.get_cmap("tab10")
    for color_idx, cluster_id in enumerate(sorted(np.unique(cluster_labels))):
        mask = cluster_labels == cluster_id
        ax_clusters.scatter(
            all_coords[mask, 0],
            all_coords[mask, 1],
            s=14,
            color=cmap(color_idx % 10),
            alpha=0.8,
            label=f"Cluster {cluster_id}",
            zorder=color_idx + 1,
        )
    ax_clusters.set_title(f"K-Means Clusters (k={k})")

    geo_aspect = 1.0 / math.cos(math.radians(14.28))
    for ax in axes:
        _draw_laguna_town_labels(ax)
        ax.set_aspect(geo_aspect)
        ax.set_xlabel("Longitude (°E)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="upper left", fontsize=8, framealpha=0.92)

    ax_actual.set_ylabel("Latitude (°N)")
    fig.suptitle("Project NOAH Flood Risk and K-Means Clusters Across Laguna", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)

    if show_plot:
        plt.show()
    plt.close()
