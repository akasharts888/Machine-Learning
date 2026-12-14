import pandas as pd
from sklearn.preprocessing import LabelEncoder
# from torch import le
import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt
# from seaborn import heatmap
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
le = LabelEncoder()

df_recs = pd.read_csv(
    "/Users/akashsharma/Documents/Study/ML_Concepts/credit_card_dataset/application_record.csv",
)

df_credit = pd.read_csv(
    "/Users/akashsharma/Documents/Study/ML_Concepts/credit_card_dataset/credit_record.csv",
)

df = df_recs.merge(df_credit, how="inner", left_on="ID", right_on="ID")

# Keep only those rows where Occupation_Type is not null
df = df[df["OCCUPATION_TYPE"].notnull()]
# print(df.columns)
# print(df.isnull().sum())
df = df.sample(100000).reset_index(drop=True)
# print(df.info())

# print(df["OCCUPATION_TYPE"].value_counts())
df_readable = df.copy()

categorical_cols = df.select_dtypes(include=['object']).columns

categorical_cols = categorical_cols.append(pd.Index(["FLAG_MOBIL", "FLAG_WORK_PHONE", "FLAG_PHONE", "FLAG_EMAIL"]))
# print("Categorical Columns:", categorical_cols)

numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns
#remove ["FLAG_MOBIL", "FLAG_WORK_PHONE", "FLAG_PHONE", "FLAG_EMAIL"] from numerical_cols
numerical_cols = numerical_cols.drop(["FLAG_MOBIL", "FLAG_WORK_PHONE", "FLAG_PHONE", "FLAG_EMAIL"])
# print("Numerical Columns:", numerical_cols)

# Apply One-Hot encoding to categorical columns

# for col in categorical_cols:
#     # 1. Fill missing values with a placeholder string to avoid errors
#     df[col] = df[col].fillna("Missing")
    
#     # 2. Convert text categories to numeric form
#     df[col] = le.fit_transform(df[col])

# Apply One-Hot encoding
encoder = OneHotEncoder(sparse_output=False)
encoded_cols = encoder.fit_transform(df[categorical_cols])
encoded_df = pd.DataFrame(encoded_cols, columns=encoder.get_feature_names_out(categorical_cols), index=df.index)

# Concatenate the encoded columns with the original DataFrame (excluding the original categorical columns)
df = pd.concat([df.drop(columns=categorical_cols), encoded_df], axis=1)


# Apply StandardScaler to the numerical columns except those which have been one-hot encoded
scaler = StandardScaler()
df[numerical_cols] = scaler.fit_transform(df[numerical_cols])


# pd.set_option('display.max_columns', None)
# pd.set_option('display.width', 1000)
# print(df.describe())
# print("Status :",df["STATUS"].value_counts())

# Finding Centroid Distance without using for loops
def cenrtroids_distance(centroids, data):
    # centroids: (k, d)
    # data: (n, d)
    # Output: (n, k) distance matrix
    # Using broadcasting to calculate the distance between each data point and each centroid
    distances = np.sqrt(((data[:, np.newaxis, :] - centroids[np.newaxis, :, :]) ** 2).sum(axis=2))
    return distances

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



# remove the id column from the dataset
df = df.drop(columns=["ID"], axis=1)


# Let's apply Elbow Method to find the optimal number of clusters and. visualize the results using matplotlib and seaborn.

# interias = []
# for k in range(1, 11):
#     km = KMeansFromScratch(n_clusters=k, max_iter=100, random_state=42)
#     km.fit(df.values)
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
km = KMeansFromScratch(n_clusters=4, max_iter=100, random_state=42)
km.fit(df.values)

print("Centroids:\n", km.centroids)
print("Labels:\n", km.labels)
print("Inertia:\n", km.inertia_)

# Attach cluster labels back onto the original, human-readable data
df_readable = df_readable.loc[df.index].copy()
df_readable["cluster"] = km.labels

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

# Profile each cluster: mean of numeric columns, most common category otherwise
print("\nCluster sizes:\n", df_readable["cluster"].value_counts())
print("\nCluster profile (numeric means):\n",
      df_readable.groupby("cluster")[numerical_cols.drop("ID")].mean())
for col in ["OCCUPATION_TYPE", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "STATUS"]:
    print(f"\nMost common {col} per cluster:\n",
          df_readable.groupby("cluster")[col].agg(lambda s: s.mode().iat[0]))


sns.scatterplot(
    data=df_readable, 
    x='AMT_INCOME_TOTAL', 
    y='DAYS_BIRTH', 
    hue='cluster', 
    palette='Set1', 
    alpha=0.5,
    s=30
)
plt.figure(figsize=(9, 6))

# Plot actual data points using original uncompressed features
plt.title('K-Means Clusters: Income vs Age (Direct Features)', fontsize=14)
plt.xlabel('Total Income (Scaled/Original)', fontsize=12)
plt.ylabel('Days Birth (Age indicator)', fontsize=12)
plt.legend(title='Cluster')
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()