import os
import joblib
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

warnings.filterwarnings("ignore")

# ==================== CONFIG ====================
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

DATA_PATH = "data/Mall_Customers.csv"
RANDOM_STATE = 42

# ==================== LOAD DATA ====================
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found at {DATA_PATH}\n"
        "Download from: https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python"
    )

df = pd.read_csv(DATA_PATH)
print("Dataset Loaded:", df.shape)
print(df.head())

# Clean column names
df.columns = [c.strip().replace(" ", "_").replace("(", "").replace(")", "").replace("$", "") 
              for c in df.columns]
# Typical columns: CustomerID, Gender, Age, Annual_Income_k, Spending_Score_1-100

# ==================== EDA ====================
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

# 1. Pairplot
features_for_pair = ["Age", "Annual_Income_k", "Spending_Score_1-100"]
sns.pairplot(df[features_for_pair + ["Gender"]], hue="Gender", palette="husl", diag_kind="kde")
plt.suptitle("Feature Pairplot by Gender", y=1.02, fontsize=14)
plt.savefig("outputs/eda_pairplot.png", dpi=150, bbox_inches="tight")
plt.close()

# 2. Correlation heatmap (numeric)
plt.figure(figsize=(8, 6))
numeric_df = df.select_dtypes(include=[np.number]).drop("CustomerID", axis=1, errors="ignore")
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("outputs/eda_correlation.png", dpi=150, bbox_inches="tight")
plt.close()

# 3. Distributions
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for idx, col in enumerate(features_for_pair):
    sns.histplot(df[col], kde=True, ax=axes[idx], color="steelblue")
    axes[idx].set_title(f"Distribution of {col}")
plt.suptitle("Feature Distributions", fontsize=16)
plt.tight_layout()
plt.savefig("outputs/eda_distributions.png", dpi=150, bbox_inches="tight")
plt.close()

# ==================== PREPROCESSING ====================
df_model = df.copy()
le = LabelEncoder()
df_model["Gender_Encoded"] = le.fit_transform(df_model["Gender"])  # Male=1, Female=0

# Features for clustering
feature_cols = ["Gender_Encoded", "Age", "Annual_Income_k", "Spending_Score_1-100"]
X = df_model[feature_cols].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(le, "models/label_encoder.pkl")

# ==================== K-MEANS OPTIMIZATION ====================
inertias = []
silhouettes = []
K_range = range(2, 11)

for k in K_range:
    kmeans_temp = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels_temp = kmeans_temp.fit_predict(X_scaled)
    inertias.append(kmeans_temp.inertia_)
    silhouettes.append(silhouette_score(X_scaled, labels_temp))

# Elbow Curve
plt.figure(figsize=(10, 5))
plt.plot(K_range, inertias, "bo-", linewidth=2, markersize=8)
plt.axvline(x=5, color="red", linestyle="--", alpha=0.7, label="Optimal k=5")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia (WCSS)")
plt.title("Elbow Method for Optimal k")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/elbow_curve.png", dpi=150, bbox_inches="tight")
plt.close()

# Silhouette Score Plot
plt.figure(figsize=(10, 5))
plt.plot(K_range, silhouettes, "go-", linewidth=2, markersize=8)
plt.axvline(x=5, color="red", linestyle="--", alpha=0.7, label="Optimal k=5")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Analysis")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/silhouette_plot.png", dpi=150, bbox_inches="tight")
plt.close()

# ==================== FINAL K-MEANS (k=5) ====================
OPTIMAL_K = 5
kmeans = KMeans(n_clusters=OPTIMAL_K, random_state=RANDOM_STATE, n_init=10)
df_model["Cluster"] = kmeans.fit_predict(X_scaled)

joblib.dump(kmeans, "models/kmeans_model.pkl")

# ==================== PCA VISUALIZATION ====================
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
df_model["PCA1"] = X_pca[:, 0]
df_model["PCA2"] = X_pca[:, 1]

plt.figure(figsize=(10, 7))
palette = sns.color_palette("tab10", OPTIMAL_K)
sns.scatterplot(data=df_model, x="PCA1", y="PCA2", hue="Cluster", palette=palette, s=80, edgecolor="black", alpha=0.8)
plt.title("Customer Segments — PCA Projection")
plt.legend(title="Cluster", bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()
plt.savefig("outputs/pca_clusters.png", dpi=150, bbox_inches="tight")
plt.close()

# ==================== t-SNE VISUALIZATION ====================
tsne = TSNE(n_components=2, random_state=RANDOM_STATE, perplexity=30, learning_rate=200)
X_tsne = tsne.fit_transform(X_scaled)
df_model["tSNE1"] = X_tsne[:, 0]
df_model["tSNE2"] = X_tsne[:, 1]

plt.figure(figsize=(10, 7))
sns.scatterplot(data=df_model, x="tSNE1", y="tSNE2", hue="Cluster", palette=palette, s=80, edgecolor="black", alpha=0.8)
plt.title("Customer Segments — t-SNE Projection")
plt.legend(title="Cluster", bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()
plt.savefig("outputs/tsne_clusters.png", dpi=150, bbox_inches="tight")
plt.close()

# ==================== CLUSTER PROFILING ====================
profile = df_model.groupby("Cluster")[["Age", "Annual_Income_k", "Spending_Score_1-100"]].mean().round(2)
profile["Count"] = df_model["Cluster"].value_counts().sort_index()
profile["Percentage"] = (profile["Count"] / len(df_model) * 100).round(1)

print("\n================ CLUSTER PROFILES ================")
print(profile)

profile.to_csv("models/cluster_profiles.csv")

# ==================== SILHOUETTE DETAIL PLOT ====================
fig, ax = plt.subplots(figsize=(10, 6))
silhouette_vals = silhouette_samples(X_scaled, df_model["Cluster"])
y_lower = 10

for i in range(OPTIMAL_K):
    cluster_silhouette_vals = silhouette_vals[df_model["Cluster"] == i]
    cluster_silhouette_vals.sort()
    size_cluster_i = cluster_silhouette_vals.shape[0]
    y_upper = y_lower + size_cluster_i
    color = palette[i]
    ax.fill_betweenx(np.arange(y_lower, y_upper), 0, cluster_silhouette_vals, facecolor=color, edgecolor=color, alpha=0.7)
    ax.text(-0.05, y_lower + 0.5 * size_cluster_i, str(i))
    y_lower = y_upper + 10

ax.axvline(x=silhouette_score(X_scaled, df_model["Cluster"]), color="red", linestyle="--", label="Avg Score")
ax.set_title("Silhouette Plot by Cluster")
ax.set_xlabel("Silhouette Coefficient")
ax.set_ylabel("Cluster")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/silhouette_detail.png", dpi=150, bbox_inches="tight")
plt.close()

# Save final dataset with clusters
df_model.to_csv("models/customers_with_clusters.csv", index=False)

print("\n✅ All outputs saved to outputs/ and models/")
