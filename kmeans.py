"""
K-Means Clustering algorithm implementation for Project NOAH's Flood Risk Level dataset

Libraries used:
* glob - for file pattern matching and retrieval
* math - for mathematical operations
* os - for interacting with the operating system
* random - for generating random numbers
* pandas - for data manipulation and analysis
* geopandas - for geospatial data
* matplotlib - for visualization and plotting
* numpy - for numerical operations
* shapely - for manipulation and analysis of planar geometric objects
"""

import utils.clients
import utils.http_session
import utils.transport
import utils.session
import glob
import math
import os
import sys
import random
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import box

# configuration
RETURN_PERIODS = [5, 25, 100]
METRIC_CRS = 32651
GRID_SIZE = 500  # meters
RESTARTS = 10
ELBOW_RANGE = range(2, 9)
SEED = 0

COLORS = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
]


def load_hazard(folder):
    # Read the shapefile for each folder, combine, then reproject to meters
    files = sorted(glob.glob(os.path.join(folder, "*.shp")))
    if not files:
        raise FileNotFoundError(f"No shapefiles found in folder: {folder}")

    # Read all shapefiles and concatenate them into a single GeoDataFrame
    parts = [gpd.read_file(f) for f in files]
    gdf = pd.concat(parts, ignore_index=True)
    gdf = gpd.GeoDataFrame(gdf, geometry="geometry", crs=parts[0].crs)

    # Find the Hazard classification indicator (Var)
    hazard_col = next(
        (col for col in gdf.columns if col.startswith("Var") or col.lower() == "var"),
        None,
    )
    if hazard_col is None:
        raise ValueError("No hazard classification column found in the shapefiles.")

    # Rename the hazard classification column to "Var" and filter out invalid geometries
    gdf = gdf.rename(columns={hazard_col: "Var"})
    gdf = gdf[gdf.geometry.is_valid]
    return gdf.to_crs(METRIC_CRS)


def build_features(base):
    # Build features for K-Means clustering from the hazard data
    # Filename format: Laguna_Flood_{rp}.shp
    features = []
    for rp in RETURN_PERIODS:
        hazard_folder = os.path.join(base, f"Laguna_Flood_{rp}")
        gdf = load_hazard(hazard_folder)
        features.append(gdf[["Var", "geometry"]])

    return pd.concat(features, ignore_index=True)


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


def euclidean_distance(point1, point2):
    # Calculate the Euclidean distance between two points
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(point1, point2)))


def assign_clusters(points, centroids):
    # Assign each point to the nearest centroid
    clusters = []
    for point in points:
        distances = [euclidean_distance(point, centroid) for centroid in centroids]
        cluster_index = distances.index(min(distances))
        clusters.append(cluster_index)
    return clusters


def update_centroids(points, clusters, k):
    # Update the centroids based on the assigned clusters
    new_centroids = []
    for i in range(k):
        cluster_points = [
            point for point, cluster in zip(points, clusters) if cluster == i
        ]
        if cluster_points:
            # If a cluster has points assigned, calculate the new centroid as the mean of the points
            new_centroid = [
                sum(dim) / len(cluster_points) for dim in zip(*cluster_points)
            ]
            new_centroids.append(new_centroid)
        else:
            # If a cluster has no points assigned, randomly select a new centroid from the points
            new_centroids.append(random.choice(points))
    return new_centroids


def kmeans(points, k, initial):
    # K-Means clustering algorithm implementation
    centroids = [list(centroid) for centroid in initial]
    iterations = 0

    # Run the algorithm until convergence
    while True:
        iterations += 1
        clusters = assign_clusters(points, centroids)
        new_centroids = update_centroids(points, clusters, k)

        # Check for convergence (if centroids do not change)
        if all(
            euclidean_distance(c1, c2) < 1e-6
            for c1, c2 in zip(centroids, new_centroids)
        ):
            break

        centroids = new_centroids
    return centroids, clusters, iterations


def sse(points, centroids, clusters):
    # Calculate the Sum of Squared Errors (SSE) for the clustering
    sse = 0.0
    for point, cluster in zip(points, clusters):
        centroid = centroids[cluster]
        sse += euclidean_distance(point, centroid) ** 2
    return sse


def best_kmeans(points, k, restarts=RESTARTS):
    # Run K-Means multiple times and return the best result based on SSE
    best_sse = float("inf")
    best_result = None
    for _ in range(restarts):
        initial = random.sample(points, k)
        centroids, clusters, iterations = kmeans(points, k, initial)
        current_sse = sse(points, centroids, clusters)

        # Update the best result if the current SSE is lower than the best SSE found so far
        if current_sse < best_sse:
            best_sse = current_sse
            best_result = (centroids, clusters, iterations)

    return best_result


def main():
    base = sys.argv[1] if len(sys.argv) > 1 else "dataset"
    return


if __name__ == "__main__":
    main()
