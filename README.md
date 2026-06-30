# Project 3 — Customer Segmentation (Unsupervised Learning)

DecodeLabs Industrial Training Kit — Batch 2026

## Goal

Use distance-based algorithms to discover hidden mathematical groupings in unlabeled retail data, then translate those groupings into actionable business personas.

## Pipeline (IPO Architecture)

1. **Scale** — `StandardScaler` normalizes every feature to mean=0, std=1, preventing large-magnitude features (e.g. income) from dominating distance calculations.
2. **Compress** — `PCA` reduces 20+ behavioral columns into 2 principal components, fighting the curse of dimensionality while preserving the most variance.
3. **Cluster** — `K-Means` groups customers, with the optimal `K` mathematically proven using two diagnostics:
   - **Elbow Method** — finds the inflection point in the Within-Cluster Sum of Squares (WCSS) curve.
   - **Silhouette Score** — measures cluster cohesion vs. separation (`s(i) = (b(i) - a(i)) / max(a(i), b(i))`); closer to +1 is better.
4. **Translate** — cluster centroids are inverse-transformed back through PCA and the scaler into original, human-readable units (age, income, spending score), then mapped to business personas with recommended actions.

## Dataset

Designed for the **Mall Customer Segmentation** dataset (Kaggle):
https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python

Expected columns: `CustomerID`, `Gender`, `Age`, `Annual Income (k$)`, `Spending Score (1-100)`.

Download `Mall_Customers.csv` and place it in the project root. Any retail dataset with numeric/categorical behavioral columns will work — the pipeline auto-encodes categoricals and scales to however many features you give it.

## Setup

```bash
pip install pandas numpy scikit-learn matplotlib seaborn kneed
```

`kneed` is optional — it auto-detects the elbow point. Without it, the script falls back to a manual second-derivative heuristic.

## Run

```bash
python customer_segmentation.py
```

## Outputs

| File | Description |
|---|---|
| `pca_variance.png` | Cumulative explained variance vs. number of components, with the 95% threshold marked |
| `k_selection_diagnostics.png` | Side-by-side Elbow Method and Silhouette Score plots across K=2–10 |
| `clusters_pca_space.png` | 2D scatter plot of customer segments in PCA space, with centroids marked |
| `customer_segments_output.csv` | Original dataset with an added `Cluster` column |

## Key Engineering Notes

- **Why scale before PCA?** PCA finds directions of maximum variance — if features aren't on comparable scales, the "maximum variance" direction is just whichever feature has the largest raw numbers, not the most informative pattern.
- **Why PCA before K-Means?** K-Means uses Euclidean distance, which breaks down in high-dimensional space (the curse of dimensionality) — points become artificially equidistant.
- **Why two diagnostics for K?** K-Means can't determine the "right" number of clusters on its own — it will force data into any K you give it. The Elbow Method and Silhouette Score are independent mathematical checks that should roughly agree; this script uses Silhouette Score as the deciding vote when they differ slightly.
- **Why reverse-engineer centroids?** Clustering happens in abstract PCA-space coordinates (e.g. `[-2.14, 0.88]`), which mean nothing to a business stakeholder. Inverse-transforming back through PCA and the StandardScaler recovers real units like "Age: 32, Income: $86k."

## Author's Next Steps

- Manually name each cluster (e.g. "High-Value Trendsetters," "Conservative Minimizers") based on its printed feature averages.
- Pair each persona with a marketing action (loyalty programs, flash sales, influencer campaigns, etc.).
- Optionally extend to 3D PCA + an interactive 3D scatter plot for deeper exploration.
