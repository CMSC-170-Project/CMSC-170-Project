# CMSC 170 AI Project — Laguna Flood Risk Classification (KNN, K-Means, Naive Bayes)

From-scratch implementations of three models — K-Nearest Neighbors (KNN), K-Means clustering, and Naive Bayes (Categorical and Gaussian) — for predicting 100-year flood hazard levels (`1` = Low, `2` = Medium, `3` = High) across Laguna using Project NOAH Flood Hazard Maps. Built using only the Python standard library, `numpy`, and `matplotlib`.

## Group Members

- **Escarilla, Kristan Louie**
- **Dy, Lara Franchesca** (`chescasxtn`)
- **Mangalao, Janelle Maxine** (`jnllaee`)
- **Prudencio, Yhannis Geosh** (`yhannis4`)

## Links

- **GitHub Repository:** [github.com/CMSC-170-Project/CMSC-170-Project](https://github.com/CMSC-170-Project/CMSC-170-Project)
- **GitHub Pages Site:** [cmsc-170-project.github.io/CMSC-170-Project](https://cmsc-170-project.github.io/CMSC-170-Project/)
- **Presentation Slides:** [CMSC 170 Canva Deck](https://canva.link/jesm4qrfmrsliof)

## Task and Features

Each row of the dataset is a sampled map point in Laguna.

| Column        | Role    | Description                                                               |
| ------------- | ------- | ------------------------------------------------------------------------- |
| `lon`, `lat`  | feature | Longitude and latitude of the point                                       |
| `hazard_5yr`  | feature | Hazard level (0–3, where 0 = dry) at that point in the 5-year scenario    |
| `hazard_25yr` | feature | Hazard level (0–3, where 0 = dry) at that point in the 25-year scenario   |
| `var`         | target  | Hazard level (1–3) at that point in the **100-year** rain scenario        |

The models therefore predict a point's 100-year hazard from its location and its hazard level in the two smaller flood scenarios. Hazard classes used in the plots:

- `1` Low (0–0.5 m)
- `2` Medium (>0.5–1.5 m)
- `3` High (>1.5 m)

## Repository Files

- `extract_subset.py` — Pure-Python ESRI `.shp` / `.dbf` reader that samples a 300 m spatial grid (`0.0027°`) across Laguna and builds `data/noah_flood_subset.csv`.
- `data_prep.py` — CSV loader (skips invalid rows), missing-value imputation, reproducible 80/20 train-test split (`seed=42`) saved to a split file, and Min-Max normalization fitted strictly on training data.
- `knn.py` — Euclidean ($L_2$) distance, majority voting with nearest-neighbor tie-breaking, and 5-fold cross-validation tuning for $k$.
- `kmeans.py` — From-scratch K-Means: standardization / un-standardization, random restarts, and the elbow (SSE) analysis.
- `naive_bayes.py` — From-scratch `CategoricalNB` (binned features with Laplace smoothing) and `GaussianNB` (with variance smoothing).
- `run_nb.py` — Standalone Naive Bayes benchmark script.
- `metrics.py` — Macro-F1 and the summary metrics (Accuracy, Macro-Precision, Macro-Recall, Macro-F1) shared by the supervised models.
- `evaluate.py` — Confusion matrix, evaluation report, Laguna location breakdown, and Matplotlib plots (k-vs-accuracy, KNN flood map, K-Means flood map).
- `main.py` — End-to-end pipeline script for all three models.
- `index.html`, `style.css` — Static GitHub Pages project write-up covering all required sections.
- `data/noah_flood_subset.csv` — Extracted tabular subset (2,500 rows, ~68 KB) used by the models.
- `results/` — Output folder (see [Output Files](#output-files)).

## Requirements

- Python 3.10+
- `numpy`
- `matplotlib`

```bash
pip install numpy matplotlib
```

## Running the Pipeline

`main.py` takes an optional model name. With no argument it runs everything.

```bash
python main.py            # run KNN, K-Means, and Naive Bayes, then print the comparison
python main.py knn        # KNN only
python main.py kmeans     # K-Means only
python main.py nb         # Naive Bayes only ("naive_bayes" also works)
```

## What Each Model Does

### Model 1 — KNN

1. Loads the CSV and creates an 80/20 train/test split (`seed=42`), saved to `results/split_indices.json`.
2. Fills missing values.
3. Tunes $k \in \{1, 3, 5, 7, 9, 11, 13, 15\}$ with 5-fold cross-validation on the training set, selecting by accuracy. Min-Max scaling is fitted inside each fold.
4. Scales the full train/test split, predicts the test set with the best $k$, and prints accuracy, precision, recall, macro-F1, and a per-town breakdown.
5. Saves the k-tuning plot and the Laguna flood map.

### Model 2 — K-Means (unsupervised)

1. Loads the CSV, fills missing values, and standardizes the features.
2. Runs an elbow analysis for $k \in \{1, \dots, 6\}$ with 10 random restarts per $k$.
3. Fits the final model with a fixed $k = 3$ (one cluster per hazard level) and prints the cluster sizes and centroids in original units.
4. Saves the elbow plot and a map of the clusters.

K-Means does not learn from the hazard labels, uses all rows with no train/test split, and reports SSE and iterations instead of accuracy.

### Model 3 — Naive Bayes

1. Uses the same saved train/test split as KNN and fills missing values.
2. Computes a **majority-class baseline** (always predict the most common training class).
3. Tunes `CategoricalNB` over `n_bins` ∈ {5, 10, 20, 30} and Laplace smoothing `k` ∈ {0.001, 0.01, 0.1, 1, 10}.
4. Tunes `GaussianNB` over `var_smoothing` ∈ {1e-9, 1e-6, 1e-3, 1e-1, 1}.
5. Both are tuned with 5-fold cross-validation on training-set macro-F1, then evaluated once on the test set.
6. The model with the higher test macro-F1 is used for the per-town breakdown and the flood map.

### Final comparison

`python main.py` (or `all`) prints one table with Accuracy, Macro-Precision, Macro-Recall, and Macro-F1 for the Majority Baseline, KNN, CategoricalNB, and GaussianNB, followed by the K-Means summary (SSE and iterations).

## Output Files

All outputs are written to `results/`:

| File                   | Produced by      | Contents                                                               |
| ---------------------- | ---------------- | ---------------------------------------------------------------------- |
| `split_indices.json`   | KNN, Naive Bayes | Train/test row indices (`seed=42`)                                     |
| `k_vs_accuracy.png`    | KNN              | Cross-validation accuracy for each $k$                                 |
| `laguna_flood_map.png` | KNN              | Actual vs. predicted flood hazard map                                  |
| `kmeans_elbow.png`     | K-Means          | Elbow curve (SSE vs. number of clusters)                               |
| `kmeans_flood_map.png` | K-Means          | Map of the K-Means clusters                                            |
| `nb_results.json`      | Naive Bayes      | Metrics and chosen hyperparameters for the baseline and both models    |
| `nb_tuning.png`        | Naive Bayes      | Cross-validation macro-F1 for each hyperparameter setting              |
| `nb_flood_map.png`     | Naive Bayes      | Actual vs. predicted flood hazard map for the better Naive Bayes model |

## Dataset Download & Reproduction

The raw Project NOAH Laguna shapefiles (`~294 MB` zipped + extracted) exceed comfortable Git file limits, so `data/Flood/` is excluded via `.gitignore` and only the extracted `data/noah_flood_subset.csv` is tracked in this branch.

To run the pipeline immediately using the included CSV subset:

```bash
python main.py
```

To re-download and re-extract the raw shapefiles from scratch:

1. Download the Laguna archives from the [Project NOAH Flood Hazard Maps dataset on Hugging Face](https://huggingface.co/datasets/bettergovph/project-noah-hazard-maps/tree/main/Flood):
   - 5-year: https://huggingface.co/datasets/bettergovph/project-noah-hazard-maps/resolve/main/Flood/5yr/Laguna.zip
   - 25-year: https://huggingface.co/datasets/bettergovph/project-noah-hazard-maps/resolve/main/Flood/25yr/Laguna.zip
   - 100-year: https://huggingface.co/datasets/bettergovph/project-noah-hazard-maps/resolve/main/Flood/100yr/Laguna.zip
2. Extract them into `data/Flood/` so the shapefiles sit at:
   - `data/Flood/5yr/Laguna_Flood_5year.shp`
   - `data/Flood/25yr/Laguna_Flood_25year.shp`
   - `data/Flood/100yr/Laguna/Laguna_Flood_100year.shp`
3. Regenerate the CSV subset and run the pipeline:

```bash
python extract_subset.py
python main.py
```

## Reusing the Same Split (For Group Comparison)

KNN and Naive Bayes both call `train_test_split` with `seed=42` and the shared file `results/split_indices.json`, so they are evaluated on exactly the same train/test rows of `data/noah_flood_subset.csv` (the split is 80/20, i.e. 2,000 train / 500 test rows when the CSV has 2,500 valid rows). K-Means does not use this split: it clusters all rows and is judged by SSE rather than test accuracy.

## Summary of Results (`seed = 42`)

| Model | Settings | Accuracy | Macro Precision | Macro Recall | Macro F1 | SSE |
| --- | --- | --- | --- | --- | --- | --- |
| Majority Baseline | Always Class 2 | 38.40% | 0.1280 | 0.3333 | 0.1850 | — |
| **K-Nearest Neighbors** | **`k = 9`, Euclidean L2** | **66.80%** | **0.6726** | **0.6738** | **0.6714** | — |
| Categorical Naive Bayes | `k = 10.0`, `n_bins = 20` | 62.60% | 0.6449 | 0.6369 | 0.6272 | — |
| Gaussian Naive Bayes | `var_smoothing = 1.0` | 51.40% | 0.6794 | 0.5099 | 0.5047 | — |
| K-Means Clustering | `k = 3`, 10 restarts (13 iters) | N/A (Unsupervised) | N/A | N/A | N/A | 3812.3936 |

## Task Log of Member Contributions

| Member | Branch / Commits | Completed Work |
| --- | --- | --- |
| **Lara** (`chescasxtn`) | `dy-knn`, `escarilla-main` | Built pure-stdlib Project NOAH shapefile extractor (`extract_subset.py`), reproducible CSV/split/scaling loader (`data_prep.py`), from-scratch KNN and 5-fold CV tuning (`knn.py`), custom metrics and 25-town Laguna evaluation map (`evaluate.py`), initial `README.md`, and static GitHub Pages site (`index.html`, `style.css`). |
| **Kristan Louie Escarilla** | `escarilla-main` | Unified KNN, K-Means, and Naive Bayes into `main.py`, updated `README.md` documentation, co-analyzed KNN hyperparameter selection (`k=9` vs `k=1`), and reviewed municipal error breakdowns. |
| **Yhannis** (`yhannis4`) | `yhannis-Naive`, `escarilla-main` | Implemented from-scratch `QuantileBinner`, `CategoricalNB`, and `GaussianNB` (`naive_bayes.py`), built the 5-fold Macro-F1 benchmark (`run_nb.py`), added NumPy evaluation metrics (`metrics.py`), exported `results/nb_*` outputs, and resolved `escarilla-main` merges. |
| **Janelle Maxine Mangalao** (`jnllaee`) | `jnllaee-KMeans`, `escarilla-main` | Implemented K-Means standardization, Lloyd's iteration loop, multi-restart SSE optimization, and elbow sweep (`kmeans.py`), integrated K-Means into `main.py`, added `plot_kmeans_flood_map` to `evaluate.py`, and generated `results/kmeans_*` figures. |
