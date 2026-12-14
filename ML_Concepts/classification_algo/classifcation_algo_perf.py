f"""Compare / tune the hand-written classifiers.

Run directly (`python classifcation_algo_perf.py`) to train every model with its default
hyperparameters on the credit-g dataset and print the metrics. The same functions are
imported by logistic_regression_dashboard/backend/app.py, which is the ML backend of the
dashboard.
"""
import os
import time
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from logisttic_regression import LogisticRegression
from k_nearest_neighbour import KNN
from decision_tree import DecisionTree
from gausian_naive_bayes import CategoricalNaiveBayes
from SVM import SVM

HERE = os.path.dirname(os.path.abspath(__file__))
CREDIT_G_PATH = os.path.join(HERE, "dataset_31_credit-g.arff")
TITANIC_PATH = os.path.join(HERE, "Titanic-Dataset.csv")
RANDOM_STATE = 104


# ---------------------------------------------------------------- data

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
    print(X.shape)
    print(y.shape)
    print(X.dtypes)
    print(X.head())
    print(np.unique(y, return_counts=True))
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


# ---------------------------------------------------------------- models

def _num(name, label, default, lo, hi, step="any", integer=False, when=None, hint=None):
    return {"name": name, "label": label, "type": "int" if integer else "float",
            "default": default, "min": lo, "max": hi, "step": 1 if integer else step,
            "when": when, "hint": hint}


def _choice(name, label, default, options, when=None):
    return {"name": name, "label": label, "type": "choice", "default": default,
            "options": options, "when": when}


class _SVMAdapter(SVM):
    """SVM.predict returns -1/+1; the rest of the code compares against 0/1 labels."""

    def predict(self, X):
        return np.where(super().predict(X) > 0, 1, 0)


def _build_svm(p):
    gamma = "scale" if not p["gamma"] else p["gamma"]
    return _SVMAdapter(kernel=p["kernel"], C=p["C"], lr=p["lr"], n_iterations=p["n_iterations"],
                       degree=p["degree"], gamma=gamma, coef0=p["coef0"])


# params -> model. `iterative` models expose .history (loss/accuracy per epoch).
MODEL_SPECS = {
    "logistic_regression": {
        "label": "Logistic regression", "iterative": True,
        "build": lambda p: LogisticRegression(
            learning_rate=p["learning_rate"], n_iterations=p["n_iterations"],
            init_weight=p["init_weight"], init_bias=p["init_bias"]),
        "params": [
            _num("learning_rate", "Learning rate", 0.1, 0.0001, 5),
            _num("n_iterations", "Epochs", 300, 1, 3000, integer=True),
            _num("init_weight", "Initial weight", 0.0, -5, 5),
            _num("init_bias", "Initial bias", 0.0, -5, 5),
        ],
    },
    "svm": {
        "label": "SVM", "iterative": True, "build": _build_svm,
        "params": [
            _choice("kernel", "Kernel", "linear", ["linear", "poly", "rbf"]),
            _num("C", "C", 1.0, 0.001, 1000),
            _num("lr", "Learning rate", 0.01, 0.00001, 1),
            _num("n_iterations", "Epochs", 100, 1, 1000, integer=True,
                 hint="Linear kernel runs a Python loop over samples, so large values are slow."),
            _num("degree", "Degree", 3, 1, 8, integer=True, when={"kernel": ["poly"]}),
            _num("gamma", "Gamma (0 = auto)", 0.0, 0, 10, when={"kernel": ["poly", "rbf"]}),
            _num("coef0", "coef0", 1.0, -5, 5, when={"kernel": ["poly"]}),
        ],
    },
    "knn": {
        "label": "KNN", "iterative": False,
        "build": lambda p: KNN(k=p["k"], metric=p["metric"], p=p["p"]),
        "params": [
            _num("k", "k (neighbours)", 5, 1, 100, integer=True),
            _choice("metric", "Distance metric", "euclidean",
                    ["euclidean", "manhattan", "chebyshev", "minkowski"]),
            _num("p", "Minkowski p", 3, 1, 10, integer=True, when={"metric": ["minkowski"]}),
        ],
    },
    "decision_tree": {
        "label": "Decision tree", "iterative": False,
        "build": lambda p: DecisionTree(
            criterion=p["criterion"], max_depth=p["max_depth"],
            min_samples_split=p["min_samples_split"], min_samples_leaf=p["min_samples_leaf"]),
        "params": [
            _choice("criterion", "Criterion", "entropy", ["entropy", "gini"]),
            _num("max_depth", "Max depth", 5, 1, 40, integer=True),
            _num("min_samples_split", "Min samples to split", 2, 2, 200, integer=True),
            _num("min_samples_leaf", "Min samples per leaf", 1, 1, 100, integer=True),
        ],
    },
    "naive_bayes": {
        "label": "Naive Bayes (categorical)", "iterative": False,
        "build": lambda p: CategoricalNaiveBayes(alpha=p["alpha"]),
        "params": [_num("alpha", "Laplace smoothing (alpha)", 1.0, 0.0001, 100)],
    },
}


def model_catalog():
    """JSON-friendly description of the models and their tunable hyperparameters."""
    return {name: {"label": s["label"], "iterative": s["iterative"], "params": s["params"]}
            for name, s in MODEL_SPECS.items()}


def resolve_params(model_name, overrides):
    """Defaults from the spec, overridden by (and cast from) the caller's values."""
    spec = MODEL_SPECS[model_name]
    resolved = {}
    for p in spec["params"]:
        value = (overrides or {}).get(p["name"], p["default"])
        if p["type"] == "int":
            value = int(value)
        elif p["type"] == "float":
            value = float(value)
        elif value not in p["options"]:
            raise ValueError(f"{p['name']} must be one of {p['options']}")
        if p["type"] != "choice" and not (p["min"] <= value <= p["max"]):
            raise ValueError(f"{p['label']} must be between {p['min']} and {p['max']}")
        resolved[p["name"]] = value
    return resolved


# ---------------------------------------------------------------- training / evaluation

def evaluate(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else None,
        "confusion": {
            "tp": int(np.sum((y_true == 1) & (y_pred == 1))),
            "tn": int(np.sum((y_true == 0) & (y_pred == 0))),
            "fp": int(np.sum((y_true == 0) & (y_pred == 1))),
            "fn": int(np.sum((y_true == 1) & (y_pred == 0))),
        },
    }


def train_model(model_name, params, X_train, X_test, y_train, y_test):
    """Fit one model and return train/test metrics (+ per-epoch history for iterative models)."""
    spec = MODEL_SPECS[model_name]
    resolved = resolve_params(model_name, params)
    model = spec["build"](resolved)

    started = time.perf_counter()
    if spec["iterative"]:
        model.fit(X_train, y_train, eval_set=(X_test, y_test))
    else:
        model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - started

    return {
        "model": model_name,
        "params": resolved,
        "train": evaluate(y_train, model.predict(X_train)),
        "test": evaluate(y_test, model.predict(X_test)),
        "history": getattr(model, "history", None) if spec["iterative"] else None,
        "fit_seconds": fit_seconds,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
    }


def sweep_param(model_name, param_name, values, params, X_train, X_test, y_train, y_test):
    """Train once per value of one hyperparameter; return train/test accuracy for each."""
    results = []
    for value in values:
        r = train_model(model_name, {**(params or {}), param_name: value},
                        X_train, X_test, y_train, y_test)
        results.append({
            "value": r["params"][param_name],
            "train_accuracy": r["train"]["accuracy"],
            "test_accuracy": r["test"]["accuracy"],
            "test_f1": r["test"]["f1"],
            "fit_seconds": r["fit_seconds"],
        })
    return results


def cross_validation(X, y, k=5, shuffle=True, random_state=None, model=None, verbose=True,preprocessor_factory=None):
    """Perform cross-validation from scratch on the dataset and return the mean accuracy and
    standard deviation across folds.

    `model` is either a model instance (re-fitted on every fold) or a zero-argument callable
    that returns a fresh, unfitted model (preferred: nothing carries over between folds).
    `preprocessor_factory` is optional: a callable that receives a fold's training rows and
    returns a fresh, unfitted transformer (fit_transform / transform). Without it, X is used
    as is, so already-preprocessed arrays behave exactly as before.
    Returns a dict with per-fold validation/train accuracy and MSE, plus mean and std of the
    validation accuracy."""
    # X may be a DataFrame (column names are kept) or an array-like; y is always an array
    if not isinstance(X, pd.DataFrame):
        X = np.asarray(X)
    y = np.asarray(y)
    if not 2 <= k <= len(X):
        raise ValueError(f"k must be between 2 and the number of samples ({len(X)})")

    def take(rows):
        """Select rows by position; .iloc keeps a DataFrame's columns intact."""
        return X.iloc[rows] if isinstance(X, pd.DataFrame) else X[rows]

    # Shuffle a positional index instead of X itself. local generator: seeding it does not
    # touch NumPy's global random state
    if shuffle:
        indices = np.random.RandomState(random_state).permutation(len(X))
    else:
        indices = np.arange(len(X))

    # Determine fold sizes
    fold_sizes = np.full(k, len(X) // k)
    fold_sizes[:len(X) % k] += 1  # Distribute remainder elements evenly

    current_idx = 0
    val_scores, train_scores, mse_scores = [], [], []

    for fold in range(k):
        start, end = current_idx, current_idx + fold_sizes[fold]

        # Positions of the validation fold and of the training folds (everything else)
        val_idx = indices[start:end]
        train_idx = np.concatenate([indices[:start], indices[end:]])

        X_val, y_val = take(val_idx), y[val_idx]
        X_train, y_train = take(train_idx), y[train_idx]

        # Advance the index pointer
        current_idx = end

        # Optional per-fold preprocessing: a fresh preprocessor learns from this fold's
        # training rows only and is then merely applied to the validation rows
        if preprocessor_factory is not None:
            preprocessor = preprocessor_factory(X_train)
            X_train = preprocessor.fit_transform(X_train)
            X_val = preprocessor.transform(X_val)

        # Initialize and fit model
        fold_model = model() if callable(model) else model
        fold_model.fit(X_train, y_train)

        # Predict and evaluate: accuracy (reported) and Mean Squared Error (= error rate for 0/1 labels)
        predictions = fold_model.predict(X_val)
        mse = float(np.mean((y_val - predictions) ** 2))
        accuracy = float(np.mean(predictions == y_val))
        train_accuracy = float(np.mean(fold_model.predict(X_train) == y_train))
        val_scores.append(accuracy)
        train_scores.append(train_accuracy)
        mse_scores.append(mse)

        if verbose:
            print(f"Fold {fold + 1}/{k} | Train Size: {len(X_train)} | Val Size: {len(X_val)} | "
                  f"MSE: {mse:.4f} | Val Accuracy: {accuracy:.4f}")

    result = {
        "k": k,
        "fold_scores": val_scores,
        "train_scores": train_scores,
        "fold_mse": mse_scores,
        "mean": float(np.mean(val_scores)),
        "std": float(np.std(val_scores)),
        "train_mean": float(np.mean(train_scores)),
        "mean_mse": float(np.mean(mse_scores)),
    }
    if verbose:
        print(f"Mean accuracy: {result['mean']:.4f} (+/- {result['std']:.4f})")
    return result


def cross_validate_model(model_name, params, X, y, k=5, shuffle=True, random_state=RANDOM_STATE,
                         preprocessor_factory=None):
    """Run cross_validation() for one registered model with the given hyperparameters.
    `preprocessor_factory` (optional) is forwarded to cross_validation() for per-fold preprocessing."""
    spec = MODEL_SPECS[model_name]
    resolved = resolve_params(model_name, params)
    started = time.perf_counter()
    result = cross_validation(X, y, k=k, shuffle=shuffle, random_state=random_state,
                              model=lambda: spec["build"](resolved), verbose=False,
                              preprocessor_factory=preprocessor_factory)
    result.update({"model": model_name, "label": spec["label"], "params": resolved,
                   "fit_seconds": time.perf_counter() - started})
    return result


def cross_validate_models(params_by_model, X, y, k=5, shuffle=True, random_state=RANDOM_STATE,
                          names=None, preprocessor_factory=None):
    """Cross-validate several models on the same folds, ranked by mean validation accuracy
    (ties: smaller std). A model that fails is reported with an "error".
    `preprocessor_factory` (optional) is passed to every model's cross-validation."""
    rows = []
    for name in (names or MODEL_SPECS):
        try:
            rows.append(cross_validate_model(name, (params_by_model or {}).get(name, {}),
                                             X, y, k, shuffle, random_state,
                                             preprocessor_factory=preprocessor_factory))
        except ValueError as e:
            if "k must be" in str(e):
                raise
            rows.append({"model": name, "label": MODEL_SPECS[name]["label"], "error": str(e)})
        except Exception as e:  # noqa: BLE001
            rows.append({"model": name, "label": MODEL_SPECS[name]["label"], "error": str(e)})

    ok = sorted((r for r in rows if "error" not in r), key=lambda r: (-r["mean"], r["std"]))
    for rank, r in enumerate(ok, start=1):
        r["rank"] = rank
        r["best"] = rank == 1
    return ok + [r for r in rows if "error" in r]


def compare_models(params_by_model, X_train, X_test, y_train, y_test):
    """Train every model on the same split, ranked best-first by test accuracy (ties: F1).

    params_by_model maps model name -> hyperparameter overrides (missing = defaults).
    A model that fails to train is reported with an "error" instead of stopping the rest."""
    rows = []
    for name, spec in MODEL_SPECS.items():
        try:
            r = train_model(name, (params_by_model or {}).get(name, {}),
                            X_train, X_test, y_train, y_test)
            rows.append({
                "model": name, "label": spec["label"], "params": r["params"],
                "train": r["train"], "test": r["test"], "fit_seconds": r["fit_seconds"],
                "history": r["history"], "n_train": r["n_train"], "n_test": r["n_test"],
                "gap": r["train"]["accuracy"] - r["test"]["accuracy"],
            })
        except Exception as e:  # noqa: BLE001
            rows.append({"model": name, "label": spec["label"], "error": str(e)})

    ok = sorted((r for r in rows if "error" not in r),
                key=lambda r: (r["test"]["accuracy"], r["test"]["f1"]), reverse=True)
    for rank, r in enumerate(ok, start=1):
        r["rank"] = rank
        r["best"] = rank == 1
    return ok + [r for r in rows if "error" in r]


# ---------------------------------------------------------------- CLI

def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Train / cross-validate the hand-written classifiers.")
    parser.add_argument("--dataset", choices=list(BUILTIN_DATASETS), default="credit_g")
    parser.add_argument("--cv", type=int, metavar="K", default=0,
                        help="run K-fold cross-validation for every model instead of a single split")
    args = parser.parse_args(argv)

    X_train, X_test, y_train, y_test = BUILTIN_DATASETS[args.dataset][1]()

    if args.cv:
        X = np.vstack([X_train, X_test])
        y = np.concatenate([y_train, y_test])
        print(f"{args.cv}-fold cross-validation on {args.dataset} ({len(y)} samples)\n")
        for r in cross_validate_models({}, X, y, k=args.cv):
            if "error" in r:
                print(f"{r['label']}: failed ({r['error']})")
                continue
            print("{}{}: validation accuracy {:.3f} +/- {:.3f}  (train {:.3f})  folds: {}".format(
                "* " if r["best"] else "  ", r["label"], r["mean"], r["std"], r["train_mean"],
                " ".join(f"{v:.3f}" for v in r["fold_scores"])))
        print("\n* = best mean validation accuracy")
        return

    for name, spec in MODEL_SPECS.items():
        r = train_model(name, {}, X_train, X_test, y_train, y_test)
        t = r["test"]
        print("{}: Accuracy: {:.2f}, Precision: {:.2f}, Recall: {:.2f}, F1 Score: {:.2f}, "
              "ROC-AUC: {:.2f}  (train accuracy {:.2f})".format(
                  spec["label"], t["accuracy"], t["precision"], t["recall"], t["f1"],
                  t["roc_auc"], r["train"]["accuracy"]))


if __name__ == "__main__":
    main()
