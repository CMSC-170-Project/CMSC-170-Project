"""
K-Means Clustering algorithm implementation for Project NOAH's Flood Risk Level dataset
"""

import math
import random


def standardize(points):
    # Standardize the features to have mean 0 and standard deviation 1
    n, m = len(points), len(points[0])
    means = [sum(point[i] for point in points) / n for i in range(m)]
    stds = [
        math.sqrt(sum((point[i] - means[i]) ** 2 for point in points) / n)
        for i in range(m)
    ]
    scaled = [
        [(point[i] - means[i]) / stds[i] if stds[i] > 0 else 0 for i in range(m)]
        for point in points
    ]
    return scaled, means, stds


def unstandardize(centroids, means, stds):
    # Convert standardized centroids back to the original units
    return [[c[i] * stds[i] + means[i] for i in range(len(c))] for c in centroids]


def euclidean_distance(point1, point2):
    # Calculate the Euclidean distance between two points
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(point1, point2)))


def assign_clusters(points, centroids):
    # Assign each point to the nearest centroid
    clusters = []
    for point in points:
        distances = [euclidean_distance(point, centroid) for centroid in centroids]
        clusters.append(distances.index(min(distances)))
    return clusters


def update_centroids(points, clusters, centroids):
    # Update the centroids based on the assigned clusters
    new_centroids = []
    for i in range(len(centroids)):
        cluster_points = [
            point for point, cluster in zip(points, clusters) if cluster == i
        ]
        if cluster_points:
            # New centroid = mean of the points assigned to the cluster
            new_centroids.append(
                [sum(dim) / len(cluster_points) for dim in zip(*cluster_points)]
            )
        else:
            # Empty cluster: keep the old centroid (deterministic, so convergence is reliable)
            new_centroids.append(centroids[i])
    return new_centroids


def kmeans(points, initial, tol=1e-6, max_iter=300):
    # K-Means clustering algorithm implementation
    centroids = [list(centroid) for centroid in initial]
    iterations = 0

    # Run the algorithm until convergence
    while iterations < max_iter:
        iterations += 1
        clusters = assign_clusters(points, centroids)
        new_centroids = update_centroids(points, clusters, centroids)
        moved = max(
            euclidean_distance(c1, c2) for c1, c2 in zip(centroids, new_centroids)
        )
        centroids = new_centroids

        if moved < tol:
            break

    clusters = assign_clusters(points, centroids)
    return centroids, clusters, iterations


def sse(points, centroids, clusters):
    # Sum of squared distances from each point to its centroid
    return sum(
        euclidean_distance(p, centroids[l]) ** 2 for p, l in zip(points, clusters)
    )


def best_kmeans(points, k, restarts=RESTARTS):
    # Run K-Means multiple times and return the best result based on SSE
    # Inital centroids are from random points in the dataset to avoid identical centroids and empty clusters
    unique = [list(p) for p in sorted({tuple(p) for p in points})]
    if len(unique) < k:
        raise ValueError(f"Only {len(unique)} distinct points; cannot use k={k}")

    # Run K-Means multiple times and keep the best result based on SSE
    best = None
    for _ in range(restarts):
        initial = random.sample(unique, k)
        centroids, clusters, iterations = kmeans(points, initial)
        current_sse = sse(points, centroids, clusters)

        # Keep the run with the lowest SSE
        if best is None or current_sse < best["sse"]:
            best = {
                "initial": initial,
                "final": centroids,
                "labels": clusters,
                "iterations": iterations,
                "sse": current_sse,
            }

    return best


def elbow(points, k_values, restarts=10):
    # SSE for each k, used to pick a good number of clusters
    return {k: best_kmeans(points, k, restarts)["sse"] for k in k_values}
