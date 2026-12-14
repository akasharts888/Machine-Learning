import pandas as pd
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

df = pd.read_csv("/Users/akashsharma/Documents/Study/ML_Concepts/london_merged.csv")

df_readable = df.drop(columns=["timestamp"]).copy()

numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns
# print(numerical_cols)
scaler = StandardScaler()

df[numerical_cols] = scaler.fit_transform(df[numerical_cols])

# Start implementing K-Means clustering algorithm

class KMeansFromScratch:

    """"We need to make sure we don't use any for or while loops , as much as we can use vectorized operations and broadcasting to make the code efficient and fast. """
    def __init__(self, n_clusters=3, max_iter=100, random_state=None):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.random_state = random_state
        self.centroids = None
        self.labels = None
        self.inertia_ = None

    def _compute_distances(self, X, centroids):
        """
        Compute Euclidean distance between each data point and each centroid 
        using vectorized broadcasting.
        X shape: (N, D)
        centroids shape: (K, D)
        Returns distance matrix shape: (N, K)
        """
        # Broadcasting trick: (N, 1, D) - (1, K, D) -> (N, K, D)
        # Then take the L2 norm (Euclidean distance) along the feature axis (axis=2)
        return np.sqrt(np.sum((X[:, np.newaxis, :] - centroids[np.newaxis, :, :]) ** 2, axis=2))

    def fit(self, X):
        
        # Initialize centroids randomly from the dataset
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        random_indices = np.random.choice(X.shape[0], self.n_clusters, replace=False)
        self.centroids = X[random_indices]

        # Iterate until convergence or max_iter
        for _ in range(self.max_iter):
            # Step 1: Assign labels based on closest centroid
            distances = self._compute_distances(X, self.centroids)
            self.labels = np.argmin(distances, axis=1)

            # Step 2: Update centroids based on the mean of assigned points
            new_centroids = np.zeros_like(self.centroids)


            for i in range(self.n_clusters):
                cluster_points = X[self.labels == i]
                
                # Edge Case Handling: If a cluster ends up empty, reassign it 
                # to a random point to prevent NaN corruption
                if len(cluster_points) == 0:
                    new_centroids[i] = X[np.random.choice(X.shape[0])]
                else:
                    new_centroids[i] = cluster_points.mean(axis=0)

            # Step 3: Check for convergence (if centroids stop moving)
            if np.allclose(new_centroids, self.centroids):
                break

            self.centroids = new_centroids

        # Inertia: sum of squared distances from each point to its assigned centroid
        final_distances = self._compute_distances(X, self.centroids)
        self.inertia_ = np.sum(final_distances[np.arange(X.shape[0]), self.labels] ** 2)

    def predict(self, X_test):
        """Assign new data points to the closest learned centroids."""
        distances = self._compute_distances(X_test, self.centroids)
        return np.argmin(distances, axis=1)

df = df.drop(columns=["timestamp"])

## Let's apply Elbow Method to find the optimal number of clusters and. visualize the results using matplotlib and seaborn.

# interias = []
# for k in range(1, 11):
#     km = KMeansFromScratch(n_clusters=k, max_iter=100, random_state=42)
#     km.fit(df_readable.values)
#     print(f"k={k}, Inertia={km.inertia_:.4f}")
#     interias.append(km.inertia_)

# plt.figure(figsize=(8, 5))
# plt.plot(range(1, 11), interias, marker='o')
# plt.title('Elbow Method for Optimal k')
# plt.xlabel('Number of clusters (k)')
# plt.ylabel('Inertia')
# plt.xticks(range(1, 11))
# plt.grid()
# plt.show()

km = KMeansFromScratch(n_clusters=3, max_iter=100, random_state=42)
km.fit(df.values)

print("Centroids:\n", km.centroids)
print("Labels:\n", km.labels)
print("Inertia:\n", km.inertia_)

# Attach cluster labels back onto the original, human-readable data
df_readable = df_readable.loc[df.index].copy()
df_readable["cluster"] = km.labels

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

# Profile each cluster: mean of numeric columns
print("\nCluster sizes:\n", df_readable["cluster"].value_counts())
cluster_profile = df_readable.groupby("cluster").mean()
print("\nCluster profile (numeric means):\n", cluster_profile)

# Name each cluster into a "cycling regime" based on its profile, instead of a bare index:
# - coldest average temperature -> Freezing & Low Usage
# - among the rest, highest ridership -> Perfect Commuter Weather & High Usage
# - the remaining one -> Wet/Windy Weekend Lulls
remaining = list(cluster_profile.index)

freezing_cluster = cluster_profile["t1"].idxmin()
remaining.remove(freezing_cluster)

commuter_cluster = cluster_profile.loc[remaining, "cnt"].idxmax()
remaining.remove(commuter_cluster)

weekend_cluster = remaining[0]

regime_names = {
    freezing_cluster: "Freezing & Low Usage",
    commuter_cluster: "Perfect Commuter Weather & High Usage",
    weekend_cluster: "Wet/Windy Weekend Lulls",
}
df_readable["regime"] = df_readable["cluster"].map(regime_names)

print("\nCluster -> Regime mapping:\n", regime_names)

plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df_readable,
    x='t1',
    y='cnt',
    hue='regime',
    palette='Set1',
    alpha=0.5,
    s=30
)

# Plot actual data points using original uncompressed features
plt.title('K-Means Clusters: Cycling Regimes', fontsize=14)
plt.xlabel('Actual Temperature (t1)', fontsize=12)
plt.ylabel('Bike Share Count (cnt)', fontsize=12)
plt.legend(title='Regime')
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()




