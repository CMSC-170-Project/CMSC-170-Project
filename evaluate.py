import os
import numpy as np
import matplotlib.pyplot as plt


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
