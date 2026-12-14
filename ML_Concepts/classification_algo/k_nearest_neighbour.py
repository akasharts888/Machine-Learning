import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score

class KNN:
    def __init__(self, k=3, metric="euclidean", p=3):
        self.k = k
        self.metric = metric
        self.p = p  # only used when metric="minkowski"

    def fit(self,X,y):
        self.X_train = np.asarray(X)
        self.y_train = np.asarray(y)

    def _distance(self, x1, x2):
        if self.metric == "euclidean":
            return np.sqrt(np.sum((x1 - x2) ** 2))
        elif self.metric == "manhattan":
            return np.sum(np.abs(x1 - x2))
        elif self.metric == "chebyshev":
            return np.max(np.abs(x1 - x2))
        elif self.metric == "minkowski":
            return np.sum(np.abs(x1 - x2) ** self.p) ** (1 / self.p)
        else:
            raise ValueError(f"Unknown metric: {self.metric}")

    def _distances(self, x):
        """Distance from x to every training row at once."""
        diff = self.X_train - x
        if self.metric == "euclidean":
            return np.sqrt(np.sum(diff ** 2, axis=1))
        elif self.metric == "manhattan":
            return np.sum(np.abs(diff), axis=1)
        elif self.metric == "chebyshev":
            return np.max(np.abs(diff), axis=1)
        elif self.metric == "minkowski":
            return np.sum(np.abs(diff) ** self.p, axis=1) ** (1 / self.p)
        else:
            raise ValueError(f"Unknown metric: {self.metric}")

    def predict(self, X):
        X = np.asarray(X)
        y_pred = [self._predict(x) for x in X]
        return np.array(y_pred)

    def _predict(self, x):
        # Compute distances between x and all examples in the training set
        distances = self._distances(x)
        # Sort by distance and return indices of the first k neighbors
        k_indices = np.argsort(distances)[:self.k]
        # Extract the labels of the k nearest neighbor training samples
        k_nearest_labels = [self.y_train[i] for i in k_indices]
        # Return the most common class label
        most_common = np.bincount(k_nearest_labels).argmax()
        return most_common


if __name__ == "__main__":
    # Same above dataset but with more 10000 points and 2 features (Age, Income) and a binary target (Bought)
    df = pd.read_csv('/Users/akashsharma/Documents/Study/ML_Concepts/Titanic-Dataset.csv')

    columns_to_drop = ["PassengerId","Name","Ticket","Cabin","Embarked"]
    data_clean = df.drop(columns=columns_to_drop,axis=1)

    le = LabelEncoder()
    data_clean["Sex"] = le.fit_transform(data_clean["Sex"])
    data_clean = data_clean.fillna(data_clean["Age"].mean())



    X = data_clean[['Pclass','Sex','Age','SibSp', 'Parch', 'Fare']]
    y = data_clean["Survived"]

    # using the train test split function
    X_train, X_test,y_train, y_test = train_test_split(X,y ,
                                    random_state=104, 
                                    test_size=0.25, 
                                    shuffle=True)

    metrics = ["euclidean", "manhattan", "chebyshev", "minkowski"]
    k_values = range(1, 16)

    results = []
    for metric in metrics:
        for k in k_values:
            knn = KNN(k=k, metric=metric)
            knn.fit(X_train, y_train)
            prediction = knn.predict(X_test)
            acc = accuracy_score(y_test, prediction)
            results.append({"metric": metric, "k": k, "accuracy": acc})

    results_df = pd.DataFrame(results)
    pivot = results_df.pivot(index="k", columns="metric", values="accuracy")
    print("Accuracy by k and distance metric:\n", pivot)

    best = results_df.loc[results_df["accuracy"].idxmax()]
    print(f"\nBest: k={best['k']}, metric={best['metric']}, accuracy={best['accuracy']:.4f}")

    # Re-run and show the confusion matrix for the best combination
    best_knn = KNN(k=int(best["k"]), metric=best["metric"])
    best_knn.fit(X_train, y_train)
    best_prediction = best_knn.predict(X_test)
    print("\nConfusion Matrix (best combo):\n", confusion_matrix(y_test, best_prediction))

