# customer_segmentation.py — DecodeLabs Project 3: Unsupervised Learning
#                             (Customer Segmentation)
# =================================================================================
# Goal    : Use PCA + K-Means to discover hidden customer segments in unlabeled
#           retail data, mathematically validate K, and translate clusters into
#           actionable business personas.
#
# Dataset : "Mall Customers" dataset works great for this template —
#           https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python
#           Columns typically: CustomerID, Gender, Age, Annual Income (k$), Spending Score (1-100)
#           Swap in any retail dataset with 20+ numeric behavioral columns — the
#           pipeline scales to that automatically.
#
# Install : pip install pandas numpy scikit-learn matplotlib seaborn kneed
# Run     : python customer_segmentation.py
# =================================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

try:
    from kneed import KneeLocator
    HAS_KNEED = True
except ImportError:
    HAS_KNEED = False
    print("NOTE: 'kneed' not installed — falling back to manual elbow inspection.")
    print("      Install with: pip install kneed\n")


# ── SECTION 1: Load & Inspect ─────────────────────────────────────────────────

print("=" * 60)
print(" SECTION 1 — Loading data")
print("=" * 60)

df = pd.read_csv("Mall_Customers.csv")

print(f"Dataset shape : {df.shape}")
print(f"\nColumns: {list(df.columns)}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nMissing values:\n{df.isnull().sum()}")
print(f"\nSummary statistics:\n{df.describe()}")


# ── SECTION 2: Feature Selection ──────────────────────────────────────────────

print("\n" + "=" * 60)
print(" SECTION 2 — Feature Selection")
print("=" * 60)

# Drop identifier columns (not behavioral signals)
id_cols = [c for c in df.columns if "id" in c.lower()]
features_df = df.drop(columns=id_cols, errors="ignore")

# Encode categorical columns (e.g. Gender) numerically so they participate
# in distance calculations
for col in features_df.select_dtypes(include="object").columns:
    print(f"Encoding categorical column: {col}")
    features_df[col] = features_df[col].astype("category").cat.codes

print(f"\nFeatures used for clustering: {list(features_df.columns)}")
X = features_df.values


# ── SECTION 3: Phase 1 — SCALE (Standardization) ──────────────────────────────

print("\n" + "=" * 60)
print(" SECTION 3 — Phase 1: Scale (StandardScaler)")
print("=" * 60)
print("\n>>> Euclidean distance treats all axes equally. An unscaled 'Income'")
print(">>> axis (range: thousands) would completely swallow a 'Spending Score'")
print(">>> axis (range: 1-100). We normalize every feature to mean=0, std=1.\n")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"Pre-scaling means : {X.mean(axis=0).round(2)}")
print(f"Post-scaling means: {X_scaled.mean(axis=0).round(2)}  (should be ~0)")
print(f"Post-scaling stds : {X_scaled.std(axis=0).round(2)}  (should be ~1)")


# ── SECTION 4: Phase 2 — COMPRESS (PCA) ────────────────────────────────────────

print("\n" + "=" * 60)
print(" SECTION 4 — Phase 2: Compress (PCA)")
print("=" * 60)
print("\n>>> In high dimensions, points become equidistant and distance metrics")
print(">>> break down (curse of dimensionality). PCA finds the axes of maximum")
print(">>> variance and projects the data onto fewer dimensions.\n")

# Fit PCA with all components first to inspect the variance curve
pca_full = PCA(n_components=min(X_scaled.shape[1], X_scaled.shape[0]))
pca_full.fit(X_scaled)

cum_var = np.cumsum(pca_full.explained_variance_ratio_)
print("Cumulative explained variance by component count:")
for i, v in enumerate(cum_var, start=1):
    print(f"  {i} component(s): {v:.4f}")

# 95% rule — find smallest n_components that retains >= 95% variance
n_components_95 = int(np.argmax(cum_var >= 0.95) + 1)
print(f"\n>>> Components needed for >=95% variance: {n_components_95}")

# For visualization purposes we also keep a 2D version regardless of the 95% rule
n_components_viz = 2
print(f">>> Using {n_components_viz}D PCA for visualization in this script.")

plt.figure(figsize=(7, 4))
plt.plot(range(1, len(cum_var) + 1), cum_var, marker="o", color="steelblue")
plt.axhline(0.95, color="goldenrod", linestyle="--", label="95% threshold")
plt.axvline(n_components_95, color="tomato", linestyle="--",
            label=f"{n_components_95} components")
plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("PCA — Explained Variance (95% Rule)")
plt.legend()
plt.tight_layout()
plt.savefig("pca_variance.png", dpi=150)
plt.show()
print("Saved: pca_variance.png")

# Final PCA used for clustering — 2 components, for clean 2D visualization.
# Swap n_components_95 in here if you prefer the full 95%-variance space
# (clustering quality may differ; visualization would need n_components_viz separately).
pca = PCA(n_components=n_components_viz, random_state=42)
X_pca = pca.fit_transform(X_scaled)

print(f"\nReduced shape: {X_pca.shape}")
print(f"Variance explained by {n_components_viz}D projection: "
      f"{pca.explained_variance_ratio_.sum():.4f}")


# ── SECTION 5: Phase 3 — CLUSTER, proving optimal K ────────────────────────────

print("\n" + "=" * 60)
print(" SECTION 5 — Phase 3: Cluster (K-Means + Elbow + Silhouette)")
print("=" * 60)
print("\n>>> K-Means cannot determine K on its own — it forces data into")
print(">>> whatever K is given. We mathematically prove the optimal K using")
print(">>> two gatekeepers: the Elbow Method (WCSS) and the Silhouette Score.\n")

K_RANGE = range(2, 11)
wcss_scores = []
silhouette_scores = []

for k in K_RANGE:
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
    labels = km.fit_predict(X_pca)
    wcss_scores.append(km.inertia_)                       # Within-Cluster Sum of Squares
    silhouette_scores.append(silhouette_score(X_pca, labels))
    print(f"K={k:2d}  |  WCSS={km.inertia_:9.2f}  |  Silhouette={silhouette_scores[-1]:.4f}")

# --- Gatekeeper 1: Elbow Method ---
if HAS_KNEED:
    kl = KneeLocator(list(K_RANGE), wcss_scores, curve="convex", direction="decreasing")
    elbow_k = kl.elbow
    print(f"\n[Elbow Method] Detected elbow at K = {elbow_k}")
else:
    # Manual fallback: largest second-derivative drop
    diffs = np.diff(wcss_scores)
    diffs2 = np.diff(diffs)
    elbow_k = list(K_RANGE)[int(np.argmax(diffs2)) + 1]
    print(f"\n[Elbow Method] Estimated elbow at K = {elbow_k} (manual heuristic)")

# --- Gatekeeper 2: Silhouette Score ---
best_silhouette_k = list(K_RANGE)[int(np.argmax(silhouette_scores))]
print(f"[Silhouette Score] Best K = {best_silhouette_k} "
      f"(score = {max(silhouette_scores):.4f})")

# Plot both diagnostics side by side
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

axes[0].plot(list(K_RANGE), wcss_scores, marker="o", color="steelblue")
axes[0].axvline(elbow_k, color="tomato", linestyle="--", label=f"Elbow at K={elbow_k}")
axes[0].set_xlabel("Number of Clusters (K)")
axes[0].set_ylabel("WCSS (Inertia)")
axes[0].set_title("Elbow Method")
axes[0].legend()

axes[1].plot(list(K_RANGE), silhouette_scores, marker="o", color="goldenrod")
axes[1].axvline(best_silhouette_k, color="tomato", linestyle="--",
                 label=f"Best K={best_silhouette_k}")
axes[1].set_xlabel("Number of Clusters (K)")
axes[1].set_ylabel("Silhouette Score")
axes[1].set_title("Silhouette Score")
axes[1].legend()

plt.tight_layout()
plt.savefig("k_selection_diagnostics.png", dpi=150)
plt.show()
print("Saved: k_selection_diagnostics.png")

# Final K decision — prefer silhouette score as the deciding vote when they
# disagree, since it directly measures cluster cohesion/separation.
OPTIMAL_K = best_silhouette_k
print(f"\n>>> FINAL DECISION: Using K = {OPTIMAL_K} "
      f"(elbow suggested {elbow_k}, silhouette confirmed {best_silhouette_k})")

# Fit the final K-Means model
kmeans_final = KMeans(n_clusters=OPTIMAL_K, init="k-means++", n_init=10, random_state=42)
cluster_labels = kmeans_final.fit_predict(X_pca)
features_df["Cluster"] = cluster_labels

print(f"\nFinal silhouette score @ K={OPTIMAL_K}: "
      f"{silhouette_score(X_pca, cluster_labels):.4f}")
print(f"\nCluster sizes:\n{pd.Series(cluster_labels).value_counts().sort_index()}")


# ── SECTION 6: Visualize Clusters in PCA Space ─────────────────────────────────

print("\n" + "=" * 60)
print(" SECTION 6 — Visualizing Clusters")
print("=" * 60)

plt.figure(figsize=(8, 6))
palette = sns.color_palette("Set2", OPTIMAL_K)
for c in range(OPTIMAL_K):
    mask = cluster_labels == c
    plt.scatter(X_pca[mask, 0], X_pca[mask, 1],
                s=40, color=palette[c], label=f"Cluster {c}", alpha=0.8)

centroids_pca = kmeans_final.cluster_centers_
plt.scatter(centroids_pca[:, 0], centroids_pca[:, 1],
            s=250, c="black", marker="X", label="Centroids", zorder=5)

plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
plt.title(f"Customer Segments in PCA Space (K={OPTIMAL_K})")
plt.legend()
plt.tight_layout()
plt.savefig("clusters_pca_space.png", dpi=150)
plt.show()
print("Saved: clusters_pca_space.png")


# ── SECTION 7: Phase 4 — TRANSLATE (Reverse-Engineer Centroids) ────────────────

print("\n" + "=" * 60)
print(" SECTION 7 — Phase 4: Translate (Reverse-Engineering Personas)")
print("=" * 60)
print("\n>>> Cluster centroids live in abstract PCA space and mean nothing to")
print(">>> a marketing team. We map original (scaled, pre-PCA) feature values")
print(">>> back through inverse scaling to get human-readable persona profiles.\n")

# Inverse-transform centroids: PCA-space -> scaled-feature-space -> original-feature-space
centroids_scaled  = pca.inverse_transform(centroids_pca)
centroids_original = scaler.inverse_transform(centroids_scaled)

feature_cols = [c for c in features_df.columns if c != "Cluster"]
centroid_df = pd.DataFrame(centroids_original, columns=feature_cols)
centroid_df.index.name = "Cluster"

print("Cluster centroids (original, human-readable units):")
print(centroid_df.round(2).to_string())

# Also compute actual per-cluster means directly from the raw data (sanity check —
# should closely match the inverse-transformed centroids above)
cluster_means = features_df.groupby("Cluster")[feature_cols].mean()
print("\nActual per-cluster feature means (sanity check):")
print(cluster_means.round(2).to_string())


# ── SECTION 8: Build the Persona Matrix ────────────────────────────────────────

print("\n" + "=" * 60)
print(" SECTION 8 — The Strategic Persona Matrix")
print("=" * 60)

cluster_sizes = pd.Series(cluster_labels).value_counts().sort_index()
cluster_pct   = (cluster_sizes / len(cluster_labels) * 100).round(1)

print("\n" + "─" * 70)
for c in range(OPTIMAL_K):
    print(f"\nCLUSTER {c}  —  {cluster_sizes[c]} customers ({cluster_pct[c]}% of total)")
    print("-" * 50)
    for col in feature_cols:
        print(f"   {col:<25}: {cluster_means.loc[c, col]:.2f}")
    print("   >>> Suggested action: [fill in based on profile — see below]")
print("\n" + "─" * 70)

print("""
>>> HOW TO NAME YOUR PERSONAS (manual business step):
    Look at each cluster's average Income, Spending Score, and Age, then
    assign a label + action, e.g.:

      High income + High spending  -> "High-Value Trendsetters"
                                       Action: exclusive perks, early access
      High income + Low spending   -> "Affluent Conservatives"
                                       Action: high-touch support, loyalty programs
      Low income  + High spending  -> "Budget-Conscious Explorers"
                                       Action: influencer campaigns, flash sales
      Low income  + Low spending   -> "Conservative Minimizers"
                                       Action: minimize spend, clear price/value
""")

# Save the full annotated dataset with cluster assignments
features_df.to_csv("customer_segments_output.csv", index=False)
print("Saved: customer_segments_output.csv (original data + Cluster column)")


# ── SUMMARY ───────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print(" PIPELINE COMPLETE — Summary")
print("=" * 60)
print(f"""
  Pipeline        : Scale -> Compress (PCA) -> Cluster (K-Means) -> Translate
  PCA components  : {n_components_viz} (95% variance achievable with {n_components_95})
  Optimal K       : {OPTIMAL_K}  (Elbow suggested {elbow_k}, Silhouette confirmed {best_silhouette_k})
  Silhouette score: {silhouette_score(X_pca, cluster_labels):.4f}

  Outputs saved   : pca_variance.png
                    k_selection_diagnostics.png
                    clusters_pca_space.png
                    customer_segments_output.csv
""")
