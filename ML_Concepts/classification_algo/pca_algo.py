import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler



class PCA:
    def __init__(self, n_components):
        """
        Initialize PCA with the number of principal components to keep.
        """
        self.n_components = n_components
        self.mean = None
        self.components = None
    
    def fit(self, X):
        """
        Compute PCA on dataset X.
        """
        
        scaled_data = X

        # Calculate the Covariance matrix
        c = np.dot(scaled_data.T, scaled_data) / (scaled_data.shape[0]-1)
        eigenvalues, eigenvectors = np.linalg.eig(c)

        # Step 4: Sort Eigenvalues & Eigenvectors
        sorted_indices = np.argsort(eigenvalues)[::-1]
        eigenvectors = eigenvectors[:, sorted_indices]


        # Step 5: Select Top n_components
        self.components = eigenvectors[:, :self.n_components]


    def transform(self, X):
        """
        Project dataset X onto the principal components.
        """
        self.mean = np.mean(X, axis=0)
        X_centered = X - self.mean
        return np.dot(X_centered, self.components)

    def fit_transform(self, X):
        """
        Fit PCA and transform data in one step.
        """
        self.fit(X)
        return self.transform(X)

df = pd.read_csv('/Users/akashsharma/Documents/Study/ML_Concepts/Titanic-Dataset.csv')

columns_to_drop = ["PassengerId","Name","Ticket","Cabin","Embarked"]
data_clean = df.drop(columns=columns_to_drop,axis=1)

le = LabelEncoder()
data_clean["Sex"] = le.fit_transform(data_clean["Sex"])
data_clean = data_clean.fillna(data_clean["Age"].mean())
print("dataset before standardization")
# np_data_clean = 

pca = PCA(n_components=2)
data_clean_reduced = pca.fit_transform(data_clean)

print("Original Data Shape:", data_clean.shape)
print("Reduced Data Shape:", data_clean_reduced.shape)


