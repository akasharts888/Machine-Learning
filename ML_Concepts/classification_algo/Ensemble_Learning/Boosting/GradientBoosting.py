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



class GradientBoostingClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self,n_estimators=100,learning_rate=0.1, random_state=None):
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.learning_rate = learning_rate
    
    def fit(self,X_train, y_train):
        self.preds_ = []
        self.residuals_ = []
        self.models_ = []
        self.classes_ = np.unique(y_train)
        if len(self.classes_) != 2:
            raise ValueError("This implementation supports binary classification only.")


        eps = 1e-15

        y_binary = (y_train == self.classes_[1]).astype(float)
        positive_rate = np.clip(y_binary.mean(), eps, 1 - eps)

        initial_pred = np.log(positive_rate / (1 - positive_rate))

        self.initial_preds_ = initial_pred
        self.preds_.append(np.full(len(X_train), initial_pred))
        initial_probabilities = expit(self.preds_[-1])
        self.residuals_.append(
            y_binary - initial_probabilities
        )

        for i in range(self.n_estimators):
            tree = DecisionTreeRegressor(
                max_depth=8,
                max_features=None,
                random_state=(
                    None if self.random_state is None
                    else self.random_state + i
                )
            )
            tree.fit(X_train, self.residuals_[-1])
            
            # Predict on the entire training dataset
            preds_ = tree.predict(X_train)
            new_preds = (self.preds_[-1] + self.learning_rate * preds_)
            new_probabilities = expit(new_preds)
            new_residuals_ =  (
                y_binary - new_probabilities
            )

            self.residuals_.append(new_residuals_)
            self.preds_.append(new_preds)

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

    X_train, X_test, y_train, y_test = BUILTIN_DATASETS[args.dataset][1]()


    bagger = GradientBoostingClassifier(n_estimators=500, learning_rate=0.005, random_state=104)
    bagger.fit(X_train,y_train)
    y_pred = bagger.predict(X_test)

    y_prob = bagger.predict_proba(X_test)[:, 1]


    result =  {
            "test_accuracy": accuracy_score(y_test, y_pred),
            "test_precision": precision_score(y_test, y_pred, average='weighted', zero_division=0),
            "test_recall": recall_score(y_test, y_pred, average='weighted', zero_division=0),
            "test_f1": f1_score(y_test, y_pred, average='weighted', zero_division=0)
    }

    print("Result : \n")
    print(result)
    tree = DecisionTreeClassifier(random_state = RANDOM_STATE)
    tree.fit(X_train, y_train)

    y_pred_dt = tree.predict(X_test)

    print("Decision Tree Accuracy:",
        accuracy_score(y_test, y_pred_dt))

    print(
        "ROC-AUC:",
        roc_auc_score(y_test, y_prob)
    )

if __name__ == "__main__":

    main()
