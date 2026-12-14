from functools import lru_cache
from matplotlib.pyplot import clf
import numpy as np
import os
import argparse
import pandas as pd
from scipy.stats import mode
from scipy.io import arff
from sklearn.tree import DecisionTreeClassifier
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

class AdaBoostClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self,n_estimators=100,
                 random_state=None):
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.sample_weights_ = None
    
    def fit(self,X_train, y_train):

        n_samples = len(X_train)

        self.classes_ = np.unique(y_train)
        if len(self.classes_) != 2:
            raise ValueError("This implementation supports binary classification only.")

        # Encode labels as -1 and +1
        y_encoded = np.where(
            y_train == self.classes_[0], -1, 1
        )

        # Initialize equal sample weights
        self.sample_weights_ = np.ones(n_samples) / n_samples

        self.models_ = []
        self.estimator_weights_ = []
        self.estimator_errors_ = []

        for i in range(self.n_estimators):
            # X_sample, y_sample, indices = self.sampling(
            #     X_train, y_train
            # )
            tree = DecisionTreeClassifier(
                max_depth=1,
                max_features=None,
                random_state=self.random_state + i
            )
            tree.fit(X_train, y_train, sample_weight=self.sample_weights_)
            
            # Predict on the entire training dataset
            y_pred = tree.predict(X_train)

            y_pred_encoded = np.where(
                y_pred == self.classes_[0], -1, 1
            )

            # Calculate weighted error
            incorrect = (y_pred_encoded != y_encoded)

            error = np.sum(
                self.sample_weights_ * incorrect
            )

            # Stop if learner performs no better than random
            if error >= 0.5:
                break

            # Calculate estimator importance
            if error == 0:
                alpha = 1.0  # Simplified perfect-learner handling
            else:
                alpha = 0.5 * np.log(
                    (1 - error) / error
                )
            
            self.models_.append(tree)
            self.estimator_weights_.append(alpha)
            self.estimator_errors_.append(error)
            if error == 0:
               break

            # Update sample weights
            self.sample_weights_ *= np.exp(
                alpha * incorrect
            )

            # Normalize weights
            self.sample_weights_ /= np.sum(
                self.sample_weights_
            )
        
        
        if len(self.models_) == 0:
            raise ValueError(
                "No valid weak learner could be trained."
            )
        print("Estimators trained:", len(self.models_))

        for i, (error, alpha) in enumerate(
            zip(self.estimator_errors_, self.estimator_weights_)
        ):
            print(
                f"Estimator {i+1}: "
                f"Error={error:.4f}, "
                f"Alpha={alpha:.4f}"
            )
        
        return self
           

    def predict(self, X):

        if len(self.models_) == 0:
            raise ValueError("No weak learners were successfully trained.")

        weighted_sum = np.zeros(X.shape[0])

        for tree, alpha in zip(
            self.models_, self.estimator_weights_
        ):
            y_pred = tree.predict(X)

            # Encode predictions as -1 and +1
            y_pred_encoded = np.where(
                y_pred == self.classes_[0], -1, 1
            )

            weighted_sum += alpha * y_pred_encoded

        # Convert predictions back to original class labels
        predictions = np.where(
            weighted_sum >= 0,
            self.classes_[1],
            self.classes_[0]
        )

        return predictions
        

# def random_forest(X_train, X_test, y_train, y_test):
#     bagger = BaggingClassfier(5)

def main(argv=None):    
    parser = argparse.ArgumentParser(description="Train / cross-validate the hand-written classifiers.")
    parser.add_argument("--dataset", choices=list(BUILTIN_DATASETS), default="credit_g")
    parser.add_argument("--voting_type", default="hard")
    args = parser.parse_args(argv)

    X_train, X_test, y_train, y_test = BUILTIN_DATASETS[args.dataset][1]()


    bagger = AdaBoostClassifier(n_estimators=500, random_state=104)
    bagger.fit(X_train,y_train)
    y_pred = bagger.predict(X_test)

    result =  {
            "test_accuracy": accuracy_score(y_test, y_pred),
            "test_precision": precision_score(y_test, y_pred, average='weighted', zero_division=0),
            "test_recall": recall_score(y_test, y_pred, average='weighted', zero_division=0),
            "test_f1": f1_score(y_test, y_pred, average='weighted', zero_division=0)
    }

    print("Result : \n")
    print(result)
    tree = DecisionTreeClassifier(random_state = int(np.random.randint(0, 2**31)))
    tree.fit(X_train, y_train)

    y_pred_dt = tree.predict(X_test)

    print("Decision Tree Accuracy:",
        accuracy_score(y_test, y_pred_dt))

if __name__ == "__main__":

    main()
