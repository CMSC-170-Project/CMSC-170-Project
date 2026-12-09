from collections import Counter
import math
import random
import numpy as np


def euclidean_distance(point1, point2):
    """Compute Euclidean (L2) distance between two 1D feature vectors."""
    diff = point1 - point2
    return math.sqrt(float(np.dot(diff, diff)))


def get_sorted_neighbors(X_train, y_train, test_point):
    """Return all training (distance, label) pairs sorted from nearest to farthest."""
    distances = []
    for train_point, label in zip(X_train, y_train):
        dist = euclidean_distance(train_point, test_point)
        distances.append((dist, int(label)))

    # Sort by distance first, then label so exact-distance ties remain deterministic
    distances.sort(key=lambda item: (item[0], item[1]))
    return distances


def majority_vote(neighbors):
    """Pick the most common label among k neighbors, breaking ties by nearest neighbor."""
    counts = Counter(label for _, label in neighbors)
    max_votes = max(counts.values())
    tied_labels = {label for label, count in counts.items() if count == max_votes}

    if len(tied_labels) == 1:
        return next(iter(tied_labels))

    # Walk neighbors from closest to farthest and return the first tied class
    for _, label in neighbors:
        if label in tied_labels:
            return label

    return min(tied_labels)


def knn_predict(X_train, y_train, X_test, k=5):
    """Predict class labels for all rows in X_test using K-Nearest Neighbors."""
    if k < 1:
        raise ValueError("k must be at least 1.")
    if k > len(X_train):
        raise ValueError(f"k ({k}) cannot exceed number of training samples ({len(X_train)}).")

    predictions = []
    for test_point in X_test:
        sorted_neighbors = get_sorted_neighbors(X_train, y_train, test_point)
        k_nearest = sorted_neighbors[:k]
        predictions.append(majority_vote(k_nearest))

    return np.array(predictions, dtype=np.int64)


def tune_k(X_train, y_train, k_values, n_folds=5, seed=42, scale_fn=None):
    """Find the best k using k-fold cross-validation inside the training set."""
    n_samples = len(X_train)
    indices = list(range(n_samples))
    rng = random.Random(seed)
    rng.shuffle(indices)

    # Split indices evenly into n_folds validation chunks
    folds = [indices[i::n_folds] for i in range(n_folds)]
    correct_counts = {k: 0 for k in k_values}
    total_counts = {k: 0 for k in k_values}

    for fold_idx in range(n_folds):
        val_idx = folds[fold_idx]
        train_idx = [idx for i, fold in enumerate(folds) if i != fold_idx for idx in fold]

        X_tr, y_tr = X_train[train_idx], y_train[train_idx]
        X_val, y_val = X_train[val_idx], y_train[val_idx]

        # Fit scaling strictly inside each fold so validation rows never leak bounds
        if scale_fn is not None:
            X_tr, X_val, _, _ = scale_fn(X_tr, X_val)

        # Compute sorted distances once per validation sample, then slice for every k
        for x_point, true_label in zip(X_val, y_val):
            sorted_neighbors = get_sorted_neighbors(X_tr, y_tr, x_point)
            for k in k_values:
                if k <= len(sorted_neighbors):
                    pred = majority_vote(sorted_neighbors[:k])
                    if pred == int(true_label):
                        correct_counts[k] += 1
                    total_counts[k] += 1

    k_accuracies = {}
    for k in k_values:
        k_accuracies[k] = (
            correct_counts[k] / total_counts[k] if total_counts[k] > 0 else 0.0
        )

    # Choose the k with highest CV accuracy (tie-break by smaller k for simpler boundary)
    best_k = max(k_values, key=lambda k: (k_accuracies[k], -k))
    return best_k, k_accuracies
