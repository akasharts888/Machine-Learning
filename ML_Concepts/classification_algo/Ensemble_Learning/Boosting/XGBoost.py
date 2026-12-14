from functools import lru_cache
import numpy as np
import os
import argparse
import pandas as pd
from scipy.io import arff
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.base import BaseEstimator, ClassifierMixin
from scipy.special import expit  # Sigmoid function
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report, confusion_matrix

HERE = "C:/Study/ML_Concepts/classification_algo/"
CREDIT_G_PATH = os.path.join(HERE, "dataset_31_credit-g.arff")
TITANIC_PATH = os.path.join(HERE, "Titanic-Dataset.csv")
RANDOM_STATE = 104


def build_credit_g_preprocessor(X):
    numerical_features = X.select_dtypes(
        include=[np.number]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object","str"]
    ).columns.tolist()

    # (bytes -> str decoding is done once in load_credit_g_raw)
    preprocessor = ColumnTransformer(transformers=[
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())]), numerical_features),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
        categorical_features),
    ])
    return preprocessor

def load_credit_g_raw():
    """German credit data: raw, unprocessed."""
    data, _ = arff.loadarff(CREDIT_G_PATH)
    df = pd.DataFrame(data)
    X = df.drop(columns=["class"])
    y = df["class"].apply(lambda v: 1 if v == b"good" else 0).to_numpy()
    categorical_features = X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    for column in categorical_features:
        X[column] = X[column].str.decode("utf-8")
    
    return X, y

def preprocessor_factory(X):
    """Return a preprocessor for the credit-g dataset."""
    return build_credit_g_preprocessor(X)


@lru_cache(maxsize=8)
def load_credit_g(test_size=0.20, val_size=0.25,
                  random_state=RANDOM_STATE):

    X, y = load_credit_g_raw()

    # First: Separate the final test set (20%)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    # Second: Split the remaining 80% into train (60%) and validation (20%)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_size,
        random_state=random_state,
        stratify=y_train_val
    )

    # Fit preprocessing ONLY on training data
    preprocessor = build_credit_g_preprocessor(X_train)

    X_train = preprocessor.fit_transform(X_train)
    X_val = preprocessor.transform(X_val)
    X_test = preprocessor.transform(X_test)

    return (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    )




@lru_cache(maxsize=8)
def load_titanic(test_size=0.25, random_state=RANDOM_STATE):
    df = pd.read_csv(TITANIC_PATH)
    df["Sex"] = LabelEncoder().fit_transform(df["Sex"])
    df = df.fillna(df["Age"].mean())
    X = df[["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"]].to_numpy(dtype=float)
    y = df["Survived"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=random_state, test_size=test_size, shuffle=True)
    scaler = StandardScaler().fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_test), y_train, y_test

BUILTIN_DATASETS = {
    "credit_g": ("German credit (1000 rows, 61 features)", load_credit_g),
    "titanic": ("Titanic (891 rows, 6 features)", load_titanic),
}

def calculate_gradients(y_true, raw_predictions):
    """Calculate first and second derivatives."""
    probabilities = expit(raw_predictions)
    gradients = probabilities - y_true
    hessians = probabilities * (1 - probabilities)
    return gradients, hessians
    
def soft_thresholding(value, alpha):
    """Apply L1 regularization using soft thresholding."""
    if value > alpha:
        return value - alpha
    elif value < -alpha:
        return value + alpha
    return 0.0
    
def calculate_leaf_weight(G,H,reg_lambda=1.0,reg_alpha=0.0):
    """Calculate the optimal leaf weight for a given leaf node."""
    G = soft_thresholding(G, reg_alpha)
    
    return -G / (H + reg_lambda)
    
def calculate_split_gain(G_left,H_left,G_right,H_right,reg_lambda=1.0,reg_alpha=0.0,gamma=0.0):
    """Calculate the gain from a potential split."""
    G_parent = G_left + G_right
    H_parent = H_left + H_right
    
    left_score = soft_thresholding(G_left, reg_alpha) ** 2 / (H_left + reg_lambda)
    right_score = soft_thresholding(G_right, reg_alpha) ** 2 / (H_right + reg_lambda)
    parent_score = soft_thresholding(G_parent, reg_alpha) ** 2 / (H_parent + reg_lambda)
    
    gain = 0.5 * ( left_score + right_score - parent_score ) - gamma
    return gain
class XGBoostTree:

    def __init__(
        self,
        max_depth=3,
        reg_lambda=1.0,
        reg_alpha=0.0,
        gamma=0.0
    ):
        self.max_depth = max_depth
        self.reg_lambda = reg_lambda
        self.reg_alpha = reg_alpha
        self.gamma = gamma

    def fit(self, X, gradients, hessians):
        self.root = self._build_tree(
            X, gradients, hessians, depth=0
        )
        return self

        
    def _predict_row(self, row, node):

        # Leaf node
        if "weight" in node:
            return node["weight"]

        feature_idx = node["feature_idx"]
        threshold = node["threshold"]

        if row[feature_idx] <= threshold:
            return self._predict_row(row, node["left"])

        return self._predict_row(row, node["right"])


    def predict(self, X):

        return np.array([
            self._predict_row(row, self.root)
            for row in X
        ])

    def _find_best_split(self, X, gradients, hessians):
        """Its job is to:
            - Iterate over every feature.
            - Generate candidate thresholds from sorted unique values.
            - Divide samples into left and right groups.
            - Calculate the gradient and Hessian sums for both groups.
            - Calculate split gain.
            - Return the split with the highest positive gain.
        """
        best_split = None
        best_gain = 0.0

        n_samples, n_features = X.shape

        for feature_idx in range(n_features):
            values = np.unique(X[:, feature_idx])

            if len(values) < 2:
                continue

            thresholds = (values[:-1] + values[1:]) / 2

            for threshold in thresholds:
                left_mask = X[:, feature_idx] <= threshold
                right_mask = X[:, feature_idx] > threshold

                G_left = gradients[left_mask].sum()
                H_left = hessians[left_mask].sum()

                G_right = gradients[right_mask].sum()
                H_right = hessians[right_mask].sum()

                gain = calculate_split_gain(
                    G_left, H_left,
                    G_right, H_right,
                    reg_lambda=self.reg_lambda,
                    reg_alpha=self.reg_alpha,
                    gamma=self.gamma
                )

                if gain > best_gain:
                    best_gain = gain
                    best_split = {
                        "feature_idx": feature_idx,
                        "threshold": threshold,
                        "gain": gain
                    }

        return best_split

    
    def _build_tree(self, X, gradients, hessians, depth):

        G = gradients.sum()
        H = hessians.sum()

        leaf_weight = calculate_leaf_weight(
            G, H,
            reg_lambda=self.reg_lambda,
            reg_alpha=self.reg_alpha
        )

        # Stopping condition: maximum depth reached
        if depth >= self.max_depth:
            return {"weight": leaf_weight}

        # Find the best split
        best_split = self._find_best_split(
            X, gradients, hessians
        )

        # No beneficial split found
        if best_split is None:
            return {"weight": leaf_weight}

        feature_idx = best_split["feature_idx"]
        threshold = best_split["threshold"]

        left_mask = X[:, feature_idx] <= threshold
        right_mask = X[:, feature_idx] > threshold

        # Recursively build child nodes
        left_child = self._build_tree(
            X[left_mask],
            gradients[left_mask],
            hessians[left_mask],
            depth + 1
        )

        right_child = self._build_tree(
            X[right_mask],
            gradients[right_mask],
            hessians[right_mask],
            depth + 1
        )

        return {
            "feature_idx": feature_idx,
            "threshold": threshold,
            "left": left_child,
            "right": right_child
        }

class XGBoostingClassifier(BaseEstimator, ClassifierMixin):
    
    def __init__(self,n_estimators=100,learning_rate=0.1,max_depth=3, reg_lambda=1.0, reg_alpha=0.0, gamma=0.0, random_state=None):
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.reg_lambda = reg_lambda
        self.reg_alpha = reg_alpha
        self.gamma = gamma


    def fit(self,X_train, y_train):
        self.preds_ = []
        self.models_ = []

        self.classes_ = np.unique(y_train)

        if len(self.classes_) != 2:
            raise ValueError("This implementation supports binary classification only.")


        eps = 1e-15

        y_binary = (y_train == self.classes_[1]).astype(float)
        positive_rate = np.clip(y_binary.mean(), eps, 1 - eps)

        initial_pred = np.log(positive_rate / (1 - positive_rate))

        self.initial_preds_ = initial_pred
        raw_predictions = np.full(
            X_train.shape[0],
            initial_pred
        )
        self.preds_.append(raw_predictions.copy())
        

        
        for i in range(self.n_estimators):
            gradients, hessians = calculate_gradients(
                y_binary,
                raw_predictions
            )
            tree = XGBoostTree(max_depth=self.max_depth,reg_lambda=self.reg_lambda,reg_alpha=self.reg_alpha,gamma=self.gamma)
            tree.fit(X_train, gradients, hessians)
            
            # Predict on the entire training dataset
            tree_predictions = tree.predict(X_train)
            raw_predictions += ( self.learning_rate * tree_predictions )
            
            self.preds_.append(raw_predictions.copy())

            self.models_.append(tree)
        
        return self

    
    def predict_proba(self, X):

        raw_predictions = np.full(
            X.shape[0],
            self.initial_preds_
        )

        for tree in self.models_:
            raw_predictions += (
                self.learning_rate * tree.predict(X)
            )

        probabilities = expit(raw_predictions)

        return np.column_stack([
            1 - probabilities,
            probabilities
        ])

    def predict(self, X):

        if len(self.models_) == 0:
            raise ValueError("No weak learners were successfully trained.")
        # print("Initial prediction (log-odds):", self.initial_preds_)
        raw_predictions = np.full(
            X.shape[0],
            self.initial_preds_
        )

        for tree in self.models_:
            raw_predictions += (
                self.learning_rate * tree.predict(X)
            )

        # print("Raw predictions (log-odds):", raw_predictions)
        probabilities = expit(raw_predictions)


        # Convert predictions back to original class labels
        predictions = np.where(
            probabilities >= 0.5,
            self.classes_[1],
            self.classes_[0]
        )

        # print("Final predictions (log-odds):", raw_predictions)
        return predictions
        

def main(argv=None):    
    parser = argparse.ArgumentParser(description="Train / cross-validate the hand-written classifiers.")
    parser.add_argument("--dataset", choices=list(BUILTIN_DATASETS), default="credit_g")
    parser.add_argument("--voting_type", default="hard")
    args = parser.parse_args(argv)

    X_train, X_val, X_test, y_train, y_val, y_test = (
        BUILTIN_DATASETS[args.dataset][1]()
    )
    bagger = XGBoostingClassifier(n_estimators=100, learning_rate=0.05,max_depth=3, reg_lambda=10.0,reg_alpha=1.0, gamma=0.0, random_state=104)
    
    print("Configuration:")
    print("Estimators:", bagger.n_estimators)
    print("Learning rate:", bagger.learning_rate)
    print("Max depth:", bagger.max_depth)
    print("Lambda:", bagger.reg_lambda)
    print("Alpha:", bagger.reg_alpha)
    print("Gamma:", bagger.gamma)
    
    bagger.fit(X_train,y_train)

    train_prob = bagger.predict_proba(X_train)[:, 1]

    print("\nTraining ROC-AUC:",
          roc_auc_score(y_train, train_prob))
    
    y_val_pred = bagger.predict(X_val)
    y_val_prob = bagger.predict_proba(X_val)[:, 1]

    print("\n--- Validation Results ---")

    print("Accuracy:",
          accuracy_score(y_val, y_val_pred))

    print("Precision:",
          precision_score(
              y_val, y_val_pred,
              average="weighted",
              zero_division=0
          ))

    print("Recall:",
          recall_score(
              y_val, y_val_pred,
              average="weighted",
              zero_division=0
          ))

    print("F1:",
          f1_score(
              y_val, y_val_pred,
              average="weighted",
              zero_division=0
          ))

    print("ROC-AUC:",
          roc_auc_score(y_val, y_val_prob))

    print("\nClassification Report:")
    print(classification_report(y_val, y_val_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_val, y_val_pred))

    thresholds = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]

    for threshold in thresholds:

        predictions = np.where(
            y_val_prob >= threshold,
            1,
            0
        )

        print(f"\nThreshold: {threshold}")

        print("Bad-credit recall:",
            recall_score(y_val, predictions, pos_label=0))

        print("Bad-credit precision:",
            precision_score(y_val, predictions, pos_label=0))

        print("Macro F1:",
            f1_score(y_val, predictions, average="macro"))

        print("Confusion matrix:")
        print(confusion_matrix(y_val, predictions))

    print("\nActual validation distribution:")
    print(np.unique(y_val, return_counts=True))

    print("\nPredicted validation distribution:")
    print(np.unique(y_val_pred, return_counts=True))

    print("\nValidation probability statistics:")
    print("Min:", y_val_prob.min())
    print("Max:", y_val_prob.max())
    print("Mean:", y_val_prob.mean())

    
    


    

    # print("Training probability statistics:")
    # print("Min:", train_prob.min())
    # print("Max:", train_prob.max())
    # print("Mean:", train_prob.mean())

    # print("Training predictions:")
    # print(np.unique(bagger.predict(X_train), return_counts=True))
    
    # y_pred = bagger.predict(X_test)

    # y_prob = bagger.predict_proba(X_test)[:, 1]



    # thresholds = np.arange(0.3, 0.75, 0.05)
    
    # for threshold in thresholds:
    #     predictions = (y_prob >= threshold).astype(int)
    
    #     print(
    #         f"Threshold: {threshold:.2f} | "
    #         f"Predicted classes: {np.unique(predictions, return_counts=True)[1]}"
    #     )

    # print("\n--- Prediction Diagnostics ---")

    # print("Actual class distribution:")
    # print(np.unique(y_test, return_counts=True))

    # print("\nPredicted class distribution:")
    # print(np.unique(y_pred, return_counts=True))

    # print("\nProbability statistics:")
    # print("Minimum:", y_prob.min())
    # print("Maximum:", y_prob.max())
    # print("Mean:", y_prob.mean())

    # print("\nProbability distribution:")
    # print(np.percentile(y_prob, [0, 25, 50, 75, 100]))

    # print("\nConfusion Matrix:")
    # print(confusion_matrix(y_test, y_pred))

    # print("\n--- Boosting Diagnostics ---")

    # print("Initial prediction (log-odds):", bagger.initial_preds_)

    # print("Learning rate:", bagger.learning_rate)

    # print("Number of trees:", len(bagger.models_))

#     print("\nTraining ROC-AUC:")
#     train_prob = bagger.predict_proba(X_train)[:, 1]
#     print(roc_auc_score(y_train, train_prob))

#     print("\nTest ROC-AUC:")
#     print(roc_auc_score(y_test, y_prob))

#     raw_predictions = np.full(
#     X_test.shape[0],
#     bagger.initial_preds_
# )

#     for tree in bagger.models_:
#         raw_predictions += bagger.learning_rate * tree.predict(X_test)

#     print("\nFinal raw prediction statistics:")
#     print("Min:", raw_predictions.min())
#     print("Max:", raw_predictions.max())
#     print("Mean:", raw_predictions.mean())


    # for i, tree in enumerate(bagger.models_[:5]):
    #     predictions = tree.predict(X_test)

    #     print(
    #         f"Tree {i + 1}: "
    #         f"Min={predictions.min():.5f}, "
    #         f"Max={predictions.max():.5f}, "
    #         f"Mean={predictions.mean():.5f}"
    #     )
    # result =  {
    #         "test_accuracy": accuracy_score(y_test, y_pred),
    #         "test_precision": precision_score(y_test, y_pred, average='weighted', zero_division=0),
    #         "test_recall": recall_score(y_test, y_pred, average='weighted', zero_division=0),
    #         "test_f1": f1_score(y_test, y_pred, average='weighted', zero_division=0)
    # }

    # print("Result : \n")
    # print(result)

    # Baseline: Decision Tree on the SAME training/validation split
    tree = DecisionTreeClassifier(random_state = RANDOM_STATE)
    tree.fit(X_train, y_train)

    y_val_dt = tree.predict(X_val)

    print("\n--- Decision Tree Validation Results ---")
    print("Accuracy:",
          accuracy_score(y_val, y_val_dt))
    print("F1:",
          f1_score(
              y_val, y_val_dt,
              average="weighted",
              zero_division=0
          ))
    # print(
    #     "ROC-AUC:",
    #     roc_auc_score(y_test, y_prob)
    # )


if __name__ == "__main__":

    main()
