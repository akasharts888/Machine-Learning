from functools import lru_cache
from matplotlib.pyplot import clf
import numpy as np
import os
import argparse
import pandas as pd
from scipy.stats import mode
from scipy.io import arff
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.model_selection import cross_val_score

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV

HERE = "/Users/akashsharma/Documents/Study/ML_Concepts/classification_algo/"
CREDIT_G_PATH = os.path.join(HERE, "dataset_31_credit-g.arff")
TITANIC_PATH = os.path.join(HERE, "Titanic-Dataset.csv")
RANDOM_STATE = 104

def build_credit_g_preprocessor(X):
    numerical_features = X.select_dtypes(
        include=[np.number]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object"]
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
def load_credit_g(test_size=0.25, random_state=RANDOM_STATE):
    """German credit data: numeric columns imputed+scaled, categorical ones one-hot encoded."""
    # data, _ = arff.loadarff(CREDIT_G_PATH)
    # df = pd.DataFrame(data)

    # X = df.drop(columns=["class"])
    # y = df["class"].apply(lambda v: 1 if v == b"good" else 0).to_numpy()
    X, y = load_credit_g_raw()
    preprocessor = build_credit_g_preprocessor(X)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=random_state,
                            test_size=test_size, shuffle=True)
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)
    return X_train_transformed, X_test_transformed, y_train, y_test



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

class VotingClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, classifiers,voting_type):
        self.classifiers = classifiers
        self.voting_type = voting_type
    def fit(self, X, y):
        for name,clf in self.classifiers:
            clf.fit(X, y)
        self.classes_ = self.classifiers[0][1].classes_
        return self

    def predict(self, X):
        if self.voting_type.lower() == "hard":
            # Collect predictions: shape (n_classifiers, n_samples)
            predictions = np.array([clf.predict(X) for name, clf in self.classifiers])
            
            # Use scipy.stats.mode to safely find the most frequent prediction 
            # (works with strings, non-zero integers, etc.)
            majority_vote, _ = mode(predictions, axis=0, keepdims=False)
            return majority_vote

        elif self.voting_type.lower() == "soft":
            # Collect predicted probabilities: shape (n_classifiers, n_samples, n_classes)
            probabilities = np.array([clf.predict_proba(X) for name, clf in self.classifiers])
            
            # Average probabilities across all classifiers
            avg_probabilities = np.mean(probabilities, axis=0)
            
            # Return the class corresponding to the highest average probability
            return self.classes_[np.argmax(avg_probabilities, axis=1)]
        else:
            raise ValueError("voting_type must be either 'hard' or 'soft'.")

def voting_ensemble(X_train, X_test, y_train, y_test, voting_type):
    """Return Results after running through our Voting Classifier and Results of each individual Classifiers too"""
    estimators = [
        ('logistic_regression', LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ('k_neighbors', KNeighborsClassifier()),
        ('decision_tree', DecisionTreeClassifier(random_state=RANDOM_STATE)),
        ('gaussian_nb', GaussianNB()),
        ('svc', CalibratedClassifierCV(SVC(random_state=RANDOM_STATE), method='sigmoid'))
    ]
    
    metrics = {}

    # 1. Evaluate Individual Classifiers
    for name, clf in estimators:
        # Use cross_val_score on training data to judge model stability & performance
        cv_scores = cross_val_score(clf, X_train, y_train, cv=5, scoring="accuracy")
        
        # Fit on full training set to make final test set predictions
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        
        metrics[name] = {
            "cv_accuracy_mean": cv_scores.mean(),
            "cv_accuracy_std": cv_scores.std(),
            "test_accuracy": accuracy_score(y_test, y_pred),
            "test_precision": precision_score(y_test, y_pred, average='weighted', zero_division=0),
            "test_recall": recall_score(y_test, y_pred, average='weighted', zero_division=0),
            "test_f1": f1_score(y_test, y_pred, average='weighted', zero_division=0)
        }

    # 2. Evaluate the Custom Voting Classifier
    voting_clf = VotingClassifier(estimators, voting_type)
    # Calculate cross-validation scores using X_train and y_train
    voting_cv_scores = cross_val_score(voting_clf, X_train, y_train, cv=5, scoring="accuracy")
    voting_clf.fit(X_train, y_train)
    y_pred_voting = voting_clf.predict(X_test)

    metrics["Voting_Classifier"] = {
        "cv_accuracy_mean": voting_cv_scores.mean(),
        "cv_accuracy_std": voting_cv_scores.std(),
        "test_accuracy": accuracy_score(y_test, y_pred_voting),
        "test_precision": precision_score(y_test, y_pred_voting, average='weighted', zero_division=0),
        "test_recall": recall_score(y_test, y_pred_voting, average='weighted', zero_division=0),
        "test_f1": f1_score(y_test, y_pred_voting, average='weighted', zero_division=0)
    }

    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train / cross-validate the hand-written classifiers.")
    parser.add_argument("--dataset", choices=list(BUILTIN_DATASETS), default="credit_g")
    parser.add_argument("--voting_type", default="hard")
    args = parser.parse_args(argv)

    X_train, X_test, y_train, y_test = BUILTIN_DATASETS[args.dataset][1]()
    print(args)

    r = voting_ensemble(X_train, X_test, y_train, y_test,args.voting_type)

    for clf,result in r.items():
        print(f"--- {clf} ---")
        for metric_name, value in result.items():
            if value is None:
                print(f"  {metric_name}: N/A")
            else:
                print(f"  {metric_name}: {value:.4f}")
        print("\n")


if __name__ == "__main__":
    main()