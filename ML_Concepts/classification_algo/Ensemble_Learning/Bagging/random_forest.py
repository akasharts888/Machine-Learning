from functools import lru_cache
from matplotlib.pyplot import clf
import numpy as np
import os
import argparse
import pandas as pd
from scipy.stats import mode
from scipy.io import arff
# from sklearn.linear_model import LogisticRegression
# from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
# from sklearn.naive_bayes import GaussianNB
# from sklearn.svm import SVC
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

HERE = "C:/Study/ML_Concepts/classification_algo/"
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

class BaggingClassfier(BaseEstimator, ClassifierMixin):
    def __init__(self,n_models=100, max_features="sqrt",
                 random_state=None):
        self.n_models = n_models
        self.max_features = max_features
        self.random_state = random_state

    def bootstrapping(self,X_train,y_train,rng):
        indices = rng.choice(len(X_train),size=len(X_train),replace=True)
        return X_train[indices], y_train[indices], indices
    
    def fit(self,X_train, y_train):
        rng = np.random.default_rng(self.random_state)
        n_samples = len(X_train)

        self.models_ = []
        self.classes_ = np.unique(y_train)
        n_classes = len(self.classes_)

        oob_votes = np.zeros(
            (n_samples, n_classes),
            dtype=int
        )

        oob_counts = np.zeros(n_samples, dtype=int)

        for i in range(self.n_models):
            X_sample, y_sample, indices = self.bootstrapping(
                X_train, y_train, rng
            )
            tree = DecisionTreeClassifier(
                max_features=self.max_features,
                random_state=int(rng.integers(0, 2**31))
            )
            tree.fit(X_sample, y_sample)
            self.models_.append(tree)

            # Identify observations NOT selected in bootstrap
            in_bag = np.zeros(n_samples, dtype=bool)
            in_bag[indices] = True

            oob_indices = np.where(~in_bag)[0]
            if len(oob_indices) == 0:
                continue
            # Predict only on OOB observations
            oob_pred = tree.predict(X_train[oob_indices])
            # Update OOB votes
            for idx, prediction in zip(oob_indices, oob_pred):

                class_idx = np.where(
                    self.classes_ == prediction
                )[0][0]

                oob_votes[idx, class_idx] += 1
                oob_counts[idx] += 1
        # Store OOB information
        self.oob_counts_ = oob_counts

        # Calculate OOB decision function
        self.oob_decision_function_ = np.full(
            (n_samples, n_classes),
            np.nan
        )

        valid = oob_counts > 0

        self.oob_decision_function_[valid] = (
            oob_votes[valid] / oob_counts[valid, None]
        )

        # Generate OOB predictions
        self.oob_predictions_ = np.empty(
            n_samples,
            dtype=self.classes_.dtype
        )
        # Fill with a placeholder
        self.oob_predictions_[:] = self.classes_[0]

        self.oob_predictions_[valid] = self.classes_[
            np.argmax(oob_votes[valid], axis=1)
        ]

        # Calculate OOB accuracy
        self.oob_score_ = accuracy_score(
            y_train[valid],
            self.oob_predictions_[valid]
        )

        self.oob_coverage_ = valid.mean()

        return self

    def predict(self,X):
        predictions = np.array([
            model.predict(X)
            for model in self.models_
        ])
        majority_vote, _ = mode(predictions, axis=0, keepdims=False)
        return majority_vote
        

# def random_forest(X_train, X_test, y_train, y_test):
#     bagger = BaggingClassfier(5)

def main(argv=None):    
    parser = argparse.ArgumentParser(description="Train / cross-validate the hand-written classifiers.")
    parser.add_argument("--dataset", choices=list(BUILTIN_DATASETS), default="credit_g")
    parser.add_argument("--voting_type", default="hard")
    args = parser.parse_args(argv)

    X_train, X_test, y_train, y_test = BUILTIN_DATASETS[args.dataset][1]()


    bagger = BaggingClassfier(n_models=100,
        # max_features=None,
        max_features="sqrt",
        random_state=104
    )
    bagger.fit(X_train,y_train)
    y_pred = bagger.predict(X_test)

    result =  {
            "test_accuracy": accuracy_score(y_test, y_pred),
            "OOB Accuracy:": bagger.oob_score_,
            "OOB Coverage:": bagger.oob_coverage_,
            "Observations without OOB predictions:":np.sum(bagger.oob_counts_ == 0),
            "test_precision": precision_score(y_test, y_pred, average='weighted', zero_division=0),
            "test_recall": recall_score(y_test, y_pred, average='weighted', zero_division=0),
            "test_f1": f1_score(y_test, y_pred, average='weighted', zero_division=0)
    }

    print("Result : \n")
    print(result)
    tree = DecisionTreeClassifier(random_state = int(np.random.default_rng(104).integers(0, 2**31)))
    tree.fit(X_train, y_train)

    y_pred_dt = tree.predict(X_test)

    print("Decision Tree Accuracy:",
        accuracy_score(y_test, y_pred_dt))

if __name__ == "__main__":

    main()
