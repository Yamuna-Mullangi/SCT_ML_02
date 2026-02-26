import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from kneed import KneeLocator
from yellowbrick.cluster import SilhouetteVisualizer
import warnings
warnings.filterwarnings('ignore')
# Load & Prepare Data
print("Loading Mall Customers dataset...")
url = "https://raw.githubusercontent.com/tirthajyoti/Machine-Learning-with-Python/master/Datasets/Mall_Customers.csv"
df = pd.read_csv(url)
print(df.head())
print("\nDataset shape:", df.shape)
print(df.info())
features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
X = df[features].copy()
le = LabelEncoder()
df['Gender_Code'] = le.fit_transform(df['Gender'])  # 'Genre' is common typo in this dataset

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
inertias = []
sil_scores = []
K = range(2, 11)

for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)
    sil_scores.append(silhouette_score(X_scaled, kmeans.labels_))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(K, inertias, 'bo-', linewidth=2)
kl = KneeLocator(K, inertias, curve='convex', direction='decreasing')
ax1.axvline(x=kl.elbow, color='r', linestyle='--', label=f'Elbow = {kl.elbow}')
ax1.set_title('Elbow Method')
ax1.set_xlabel('Number of Clusters (k)')
ax1.set_ylabel('Inertia')
ax1.legend()
ax1.grid(True, alpha=0.3)
ax2.plot(K, sil_scores, 'go-', linewidth=2)
ax2.set_title('Silhouette Score')
ax2.set_xlabel('Number of Clusters (k)')
ax2.set_ylabel('Silhouette Score')
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

best_k = kl.elbow if kl.elbow else np.argmax(sil_scores) + 2
print(f"\nRecommended number of clusters: {best_k} (Elbow + Silhouette)")
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
kmeans.fit(X_scaled)
df['Cluster'] = kmeans.labels_

fig, ax = plt.subplots(figsize=(10, 6))
visualizer = SilhouetteVisualizer(kmeans, colors='yellowbrick', ax=ax)
visualizer.fit(X_scaled)
visualizer.show()
sil_final = silhouette_score(X_scaled, df['Cluster'])
print(f"Final Silhouette Score: {sil_final:.4f}")


#Visualizations
# 2D - Annual Income vs Spending Score
plt.figure(figsize=(10, 7))
sns.scatterplot(data=df, x='Annual Income (k$)', y='Spending Score (1-100)',
                hue='Cluster', palette='deep', s=80, alpha=0.8)
centers = scaler.inverse_transform(kmeans.cluster_centers_)
plt.scatter(centers[:, 1], centers[:, 2], c='black', s=300, marker='*', 
            label='Centroids')
plt.title(f'Mall Customers - {best_k} Clusters (Income vs Spending)')
plt.legend(title='Cluster')
plt.grid(True, alpha=0.3)
plt.show()

# 3D Plot
fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection='3d')

scatter = ax.scatter(X['Age'], X['Annual Income (k$)'], X['Spending Score (1-100)'],
                     c=df['Cluster'], cmap='viridis', s=60, alpha=0.7)

ax.set_xlabel('Age')
ax.set_ylabel('Annual Income (k$)')
ax.set_zlabel('Spending Score (1-100)')
ax.set_title(f'3D Customer Clusters (k={best_k})')

# Plot centroids in 3D
ax.scatter(centers[:,0], centers[:,1], centers[:,2], c='red', s=400, marker='X', 
           label='Centroids')

plt.colorbar(scatter)
ax.legend()
plt.show()

#  PCA 2D projection
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(10, 7))
sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=df['Cluster'], palette='deep', s=80)
plt.title(f'PCA 2D Projection of Clusters (k={best_k})')
plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')
plt.grid(True, alpha=0.3)
plt.show()

#  Cluster Interpretation 
cluster_summary = df.groupby('Cluster')[features + ['Gender_Code']].mean()
cluster_summary['Count'] = df['Cluster'].value_counts()
cluster_summary['% Female'] = (1 - cluster_summary['Gender_Code']) * 100  # 0=Male, 1=Female

print("\nCluster Profiles:")
print(cluster_summary.round(1))

segment_names = {
    0: "High-Spenders",
    1: "Moderate-Spenders",
    2: "Low-Spenders",
    3: "Careful Spenders",
    4: "Budget Shoppers",
    
}
print("\nBusiness Segment Interpretation:")
for cluster, row in cluster_summary.iterrows():
    name = segment_names.get(cluster, f"Cluster {cluster}")
    print(f"• {name}: {int(row['Count'])} customers")
    print(f"  Age ~{row['Age']:.1f} | Income ~${row['Annual Income (k$)']*1000:,.0f} | "
          f"Spending Score ~{row['Spending Score (1-100)']:.1f} | "
          f"{row['% Female']:.1f}% Female")
    print()


