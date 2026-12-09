# CMSC 170 AI Project — Laguna Flood Risk Classification (KNN)

From-scratch K-Nearest Neighbors (KNN) implementation for predicting 100-year flood hazard levels (`1` = Low, `2` = Medium, `3` = High) across Laguna using Project NOAH Flood Hazard Maps. Built using only the Python standard library, `numpy`, and `matplotlib`.

## Repository Files

- `extract_subset.py` — Pure-Python ESRI `.shp` / `.dbf` reader that samples a 300 m spatial grid (`0.0027°`) across Laguna and builds `data/noah_flood_subset.csv`.
- `data_prep.py` — CSV loader, missing-value imputation, reproducible 80/20 train-test split (`seed=42`), and Min-Max normalization fitted strictly on training data.
- `knn.py` — Euclidean ($L_2$) distance, majority voting with nearest-neighbor tie-breaking, and 5-fold cross-validation tuning for $k$.
- `evaluate.py` — Confusion matrix, Accuracy, Precision, Recall, Macro-F1, Laguna location breakdown, and Matplotlib plots.
- `main.py` — End-to-end pipeline script.
- `data/noah_flood_subset.csv` — Extracted 2,500-row tabular subset (`~68 KB`) used by the model.
- `results/` — Saved train/test split indices (`split_indices.json`), tuning plot (`k_vs_accuracy.png`), and flood map (`laguna_flood_map.png`).

## Requirements

- Python 3.10+
- `numpy`
- `matplotlib`

## Dataset Download & Reproduction

The raw Project NOAH Laguna shapefiles (`~294 MB` zipped + extracted) exceed comfortable Git file limits, so `data/Flood/` is excluded via `.gitignore` and only the extracted `data/noah_flood_subset.csv` (`2,500` rows) is tracked in this branch.

To run the KNN pipeline immediately using the included CSV subset:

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

`main.py` saves the exact 2,000 / 500 train-test row indices (`seed=42`) to `results/split_indices.json` so Naive Bayes and K-Means can load `data/noah_flood_subset.csv` and evaluate on the exact same data split.
