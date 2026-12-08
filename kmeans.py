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

HAZARD_FILES = {  # One feature per return period
    "5yr": "Laguna_Flood_5year.shp",
    "25yr": "Laguna_Flood_25year.shp",
    "100yr": "Laguna_Flood_100year.shp",
}
DEFAULT_FOLDER = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "dataset"
)  # Default folder for hazard data
RETURN_PERIODS = [5, 25, 100]  # Return periods in years for flood hazard data
METRIC_CRS = 32651  # EPSG code for UTM zone 51N (WGS 84 / UTM zone 51N) used for metric measurements
GRID_SIZE = 500  # Meters
RESTARTS = 10  # Number of random restarts for K-Means to avoid local minima
ELBOW_RANGE = range(
    2, 9
)  # Range of k values to test for the elbow method (2 to 8 clusters)
SEED = 0  # Random seed for reproducibility of results

# Color palette for plotting clusters (up to 10 clusters)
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


def find_shapefile(base, filename):
    # Search for a shapefile in the base directory and its subdirectories
    for root, _, files in os.walk(base):
        for f in files:
            if f.lower() == filename.lower():
                return os.path.join(root, f)
    raise FileNotFoundError(
        f"Could not find {filename} in {base} or its subfolders. "
        "Check the file name (HAZARD_FILES at the top of the script)."
    )


def load_hazard(path):
    # Read one hazard shapefile and reproject it to meters
    stem = os.path.splitext(path)[0]
    for ext in (".dbf", ".shx"):
        if not os.path.exists(stem + ext):
            raise FileNotFoundError(
                f"Missing {os.path.basename(stem + ext)} next to the .shp. "
                "The .dbf, .shx (and .prj) files must be in the same folder."
            )

    gdf = gpd.read_file(path)
    if gdf.crs is None:
        gdf = gdf.set_crs(4326)  # Assume WGS 84 if no CRS is defined

    # Find the Hazard classification indicator (Var)
    hazard_col = next(
        (col for col in gdf.columns if col.startswith("Var") or col.lower() == "var"),
        None,
    )
    if hazard_col is None:
        raise ValueError("No hazard classification column found in the shapefiles.")

    # Keep only the hazard column and geometry, drop rows with missing values, and ensure geometries are valid
    gdf = gdf.rename(columns={hazard_col: "Var"})[["Var", "geometry"]].dropna()
    invalid = ~gdf.geometry.is_valid
    if invalid.any():
        print(f"  repairing {int(invalid.sum())} invalid geometries")
        gdf.loc[invalid, "geometry"] = gdf.loc[invalid, "geometry"].make_valid()
    return gdf.to_crs(METRIC_CRS)


def build_features(base):
    # Build one row per grid cell: area-weighted mean hazard for each return period
    # (0 = no flood, 1 = low, 2 = medium, 3 = high)
    hazards = {}
    for rp, filename in HAZARD_FILES.items():
        print(f"Loading {filename} ...")
        hazards[rp] = load_hazard(find_shapefile(base, filename))

    # Grid covering all three extents
    minx = min(g.total_bounds[0] for g in hazards.values())
    miny = min(g.total_bounds[1] for g in hazards.values())
    maxx = max(g.total_bounds[2] for g in hazards.values())
    maxy = max(g.total_bounds[3] for g in hazards.values())
    cells = [
        box(x, y, x + GRID_SIZE, y + GRID_SIZE)
        for x in np.arange(minx, maxx, GRID_SIZE)
        for y in np.arange(miny, maxy, GRID_SIZE)
    ]
    grid = gpd.GeoDataFrame(
        {"cell_id": range(len(cells))}, geometry=cells, crs=METRIC_CRS
    )
    print(f"Grid: {len(grid)} cells of {GRID_SIZE} m")

    # sum(area * Var) / cell area, computed separately for each return period
    feats = pd.DataFrame(index=grid["cell_id"])
    for rp, gdf in hazards.items():
        print(f"Overlaying {rp} ...")
        inter = gpd.overlay(grid, gdf, how="intersection", keep_geom_type=False)
        inter["w"] = inter.area * inter["Var"]
        feats[f"haz_{rp}"] = inter.groupby("cell_id")["w"].sum() / (GRID_SIZE**2)
    feats = feats.fillna(0.0)

    # Keep only the cells that flood in at least one return period
    feats = feats[feats.sum(axis=1) > 0]
    print(f"{len(feats)} cells flood in at least one return period")
    return feats, grid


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
    total = 0.0
    for point, cluster in zip(points, clusters):
        total += euclidean_distance(point, centroids[cluster]) ** 2
    return total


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


def fmt(c):
    # Format a centroid for display
    return "(" + ", ".join(str(v) for v in c) + ")"


def write_output(path, base, k, result, feats, centers):
    # Write the K-Means clustering results to a text file
    names = list(feats.columns)
    labels = result["labels"]
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"K-Means Clustering Output from {base}\n")
        f.write(f"k = {k}\n")
        f.write(f"Features (standardized): {', '.join(names)}\n\n")

        f.write("Initial Centroids (standardized)\n")
        for c in result["initial"]:
            f.write(fmt(c) + "\n")
        f.write("\nFinal Centroids (standardized)\n")
        for c in result["final"]:
            f.write(fmt(c) + "\n")

        f.write(f"\nIterations: {result['iterations']}\n")
        f.write(f"SSE: {result['sse']}\n\n")

        f.write("Cluster summary (mean hazard in original units, 0-3 scale)\n")
        f.write(f"cluster  size  " + "  ".join(names) + "\n")
        tmp = feats.copy()
        tmp["cluster"] = labels
        for j in range(k):
            sub = tmp[tmp["cluster"] == j]
            means = (
                "  ".join(f"{sub[n].mean():.4f}" for n in names) if len(sub) else "-"
            )
            f.write(f"{j:<8} {len(sub):<5} {means}\n")

        f.write("\nLabeled Dataset (cluster : cell_id - lon, lat  [features])\n")
        for lab, (cid, row) in zip(labels, feats.iterrows()):
            lon, lat = centers.loc[cid]
            vals = [round(float(row[n]), 4) for n in names]
            f.write(f"{lab} : {cid} - ({lon:.5f}, {lat:.5f})  {vals}\n")


def plot_map(grid, feats, labels, k):
    # Plot the K-Means clustering results on a map
    g = grid.loc[feats.index].copy()
    g["cluster"] = labels
    fig, ax = plt.subplots(figsize=(8, 8))
    for j in range(k):
        sub = g[g["cluster"] == j]
        if len(sub):
            sub.plot(ax=ax, color=COLORS[j], label=f"Cluster {j}")
    ax.set_title("Flood hazard clusters (grid cells)")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.legend()
    return fig


def plot_3d(feats, labels, k):
    # Plot the K-Means clustering results in a 3D scatter plot
    names = list(feats.columns)
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    vals = feats.values
    for j in range(k):
        idx = [i for i, l in enumerate(labels) if l == j]
        if idx:
            ax.scatter(
                vals[idx, 0],
                vals[idx, 1],
                vals[idx, 2],
                c=COLORS[j],
                s=6,
                label=f"Cluster {j}",
            )
    ax.set_xlabel(f"{names[0]} (mean hazard)")
    ax.set_ylabel(f"{names[1]} (mean hazard)")
    ax.set_zlabel(f"{names[2]} (mean hazard)")
    ax.set_title("Clustering of flood-affected cells")
    ax.legend()
    return fig


def main():
    # Main function to execute the K-Means clustering process
    base = sys.argv[1] if len(sys.argv) > 1 else "dataset"
    if SEED is not None:
        random.seed(SEED)

    # Build features and standardize them
    feats, grid = build_features(base)
    points = standardize(feats.values.tolist())

    # Determine the best k using the elbow method
    print("\nk   SSE          iterations")
    for k in ELBOW_RANGE:
        if k <= len(points):
            r = best_kmeans(points, k)
            print(f"{k:<3} {r['sse']:<12.1f} {r['iterations']}")

    while True:
        k = int(input("\nEnter number of clusters (k, max 10): "))
        if 1 <= k <= 10:
            break
        print("k must be between 1 and 10.")

    result = best_kmeans(points, k)

    cents = grid.loc[feats.index].geometry.centroid
    cents = gpd.GeoSeries(cents, crs=METRIC_CRS).to_crs(4326)
    centers = pd.DataFrame({"lon": cents.x, "lat": cents.y}, index=feats.index)

    write_output("output.txt", base, k, result, feats, centers)
    print(
        f"\nWrote output.txt  (iterations: {result['iterations']}, SSE: {result['sse']:.1f})"
    )

    plot_map(grid, feats, result["labels"], k)
    plot_3d(feats, result["labels"], k)
    plt.show()
    return


if __name__ == "__main__":
    main()
