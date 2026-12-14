import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


# Decision Tree Classifier (sklearn-style API: fit / predict / predict_proba / score)

def entropy(col):
    """Entropy of a label array."""
    counts = np.unique(col, return_counts=True)[1]
    p = counts / float(col.shape[0])
    return np.sum(-1.0 * p * np.log2(p))


def gini(col):
    """Gini impurity of a label array."""
    counts = np.unique(col, return_counts=True)[1]
    p = counts / float(col.shape[0])
    return 1.0 - np.sum(p ** 2)


class _Node:
    __slots__ = ("feature", "threshold", "left", "right", "proba")

    def __init__(self, proba):
        self.feature = None      # None means leaf
        self.threshold = None
        self.left = None
        self.right = None
        self.proba = proba       # class distribution of the samples reaching this node


class DecisionTree(ClassifierMixin, BaseEstimator):
    """
    Parameters
    ----------
    criterion : 'entropy' or 'gini'
    max_depth : int or None (grow until leaves are pure / too small)
    min_samples_split : minimum samples a node needs to be split
    min_samples_leaf : minimum samples each child must keep after a split
    """

    def __init__(self, criterion="entropy", max_depth=None,
                 min_samples_split=2, min_samples_leaf=1):
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    # ---------- training ----------
    def _impurity(self, counts):
        """Impurity for each row of a (n_splits, n_classes) array of class counts."""
        total = counts.sum(axis=1, keepdims=True)
        p = counts / np.maximum(total, 1)
        if self.criterion == "gini":
            return 1.0 - np.sum(p ** 2, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return -np.sum(np.where(p > 0, p * np.log2(p), 0.0), axis=1)

    def _best_split(self, X, y_idx):
        """Return (feature, threshold, gain) of the best split, or (None, None, 0)."""
        n = X.shape[0]
        k = len(self.classes_)
        parent_counts = np.bincount(y_idx, minlength=k)[None, :]
        parent_imp = self._impurity(parent_counts)[0]
        onehot = np.eye(k)[y_idx]

        best_feature, best_threshold, best_gain = None, None, 0.0
        for f in range(X.shape[1]):
            order = np.argsort(X[:, f], kind="stable")
            xs = X[order, f]
            left_counts = np.cumsum(onehot[order], axis=0)[:-1]      # split after position i
            right_counts = parent_counts - left_counts
            n_left = np.arange(1, n)
            n_right = n - n_left

            valid = (xs[:-1] < xs[1:]) & (n_left >= self.min_samples_leaf) \
                    & (n_right >= self.min_samples_leaf)
            if not valid.any():
                continue

            child_imp = (n_left * self._impurity(left_counts)
                         + n_right * self._impurity(right_counts)) / n
            gain = np.where(valid, parent_imp - child_imp, -np.inf)
            i = int(np.argmax(gain))
            if gain[i] > best_gain:
                best_gain = gain[i]
                best_feature = f
                best_threshold = (xs[i] + xs[i + 1]) / 2.0           # midpoint, like sklearn
        return best_feature, best_threshold, best_gain

    def _build(self, X, y_idx, depth):
        counts = np.bincount(y_idx, minlength=len(self.classes_))
        node = _Node(counts / counts.sum())

        if (len(np.unique(y_idx)) == 1
                or X.shape[0] < self.min_samples_split
                or (self.max_depth is not None and depth >= self.max_depth)):
            return node

        feature, threshold, gain = self._best_split(X, y_idx)
        if feature is None:
            return node

        self.feature_importances_[feature] += gain * X.shape[0]
        go_left = X[:, feature] <= threshold
        node.feature, node.threshold = feature, threshold
        node.left = self._build(X[go_left], y_idx[go_left], depth + 1)
        node.right = self._build(X[~go_left], y_idx[~go_left], depth + 1)
        return node

    def fit(self, X, y):
        if self.criterion not in ("entropy", "gini"):
            raise ValueError("criterion must be 'entropy' or 'gini'")
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y have different numbers of samples")

        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.n_features_in_ = X.shape[1]
        self.feature_importances_ = np.zeros(self.n_features_in_)
        self.tree_ = self._build(X, y_idx, depth=0)

        total = self.feature_importances_.sum()
        if total > 0:
            self.feature_importances_ /= total
        return self

    def train(self, X, y):
        """Backward-compatible alias for fit()."""
        return self.fit(X, y)

    # ---------- prediction ----------
    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"expected {self.n_features_in_} features, got {X.shape[1]}")
        out = np.zeros((X.shape[0], len(self.classes_)))

        def route(node, idx):
            if node.feature is None:
                out[idx] = node.proba
                return
            go_left = X[idx, node.feature] <= node.threshold
            route(node.left, idx[go_left])
            route(node.right, idx[~go_left])

        route(self.tree_, np.arange(X.shape[0]))
        return out

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


if __name__ == "__main__":
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder

    df = pd.read_csv('/Users/akashsharma/Documents/Study/ML_Concepts/classification_algo/Titanic-Dataset.csv')

    data_clean = df.drop(columns=["PassengerId", "Name", "Ticket", "Cabin", "Embarked"])
    data_clean["Sex"] = LabelEncoder().fit_transform(data_clean["Sex"])
    data_clean = data_clean.fillna(data_clean["Age"].mean())

    X = data_clean.drop(columns=["Survived"])
    y = data_clean["Survived"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=104, test_size=0.25)

    dt = DecisionTree(max_depth=5)
    dt.fit(X_train, y_train)
    y_pred = dt.predict(X_test)

    print(f"Model Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
    print("Feature importances:", dict(zip(X.columns, dt.feature_importances_.round(3))))

    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)

    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Dead (0)', 'Survive (1)'],
                yticklabels=['Dead (0)', 'Survive (1)'])
    plt.xlabel('Predicted Label')
    plt.ylabel('Actual Label')
    plt.title('Decision Tree Confusion Matrix')
    plt.show()
