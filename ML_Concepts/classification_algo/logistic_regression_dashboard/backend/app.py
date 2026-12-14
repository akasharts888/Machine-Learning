import csv
import io
import json
import os
import sys

# The ML backend lives in classifcation_algo_perf.py (one folder up); matplotlib is imported
# by the model files, so keep it headless.
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np
from flask import Flask, jsonify, request

import classifcation_algo_perf as perf

app = Flask(__name__, static_folder="../frontend", static_url_path="")

RNG_SEED = 42
MAX_SWEEP_POINTS = 20
MAX_SAMPLES_PER_CLASS = 1000


# ---------- extra datasets (the built-in ones come from classifcation_algo_perf) ----------

def default_small_dataset():
    X = np.array(
        [[1, 1], [2, 1], [2, 2], [3, 2], [4, 3], [5, 4], [6, 5], [7, 5]], dtype=float
    )
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=int)
    return X, y, ["x1", "x2"]


def default_blob_dataset():
    rng = np.random.RandomState(RNG_SEED)
    X0 = rng.randn(50, 2) + np.array([2, 2])
    X1 = rng.randn(50, 2) + np.array([6, 6])
    X = np.vstack([X0, X1])
    y = np.hstack([np.zeros(50), np.ones(50)]).astype(int)
    return X, y, ["x1", "x2"]


def synthetic_dataset(n_per_class, separation, noise, seed=None):
    n_per_class = int(np.clip(n_per_class, 5, MAX_SAMPLES_PER_CLASS))
    noise = max(float(noise), 1e-6)
    rng = np.random.RandomState(int(seed)) if seed is not None else np.random.RandomState()
    half_sep = float(separation) / 2
    X0 = rng.randn(n_per_class, 2) * noise + np.array([-half_sep, -half_sep])
    X1 = rng.randn(n_per_class, 2) * noise + np.array([half_sep, half_sep])
    X = np.vstack([X0, X1])
    y = np.hstack([np.zeros(n_per_class), np.ones(n_per_class)]).astype(int)
    return X, y, ["x1", "x2"]


def _is_number(value):
    try:
        float(value)
        return True
    except ValueError:
        return False


def parse_csv_dataset(file_storage):
    text = file_storage.read().decode("utf-8-sig")
    rows = [row for row in csv.reader(io.StringIO(text)) if row]
    if len(rows) < 2:
        raise ValueError("CSV must have a header/first row plus at least one data row.")

    has_header = not all(_is_number(v) for v in rows[0])
    if has_header:
        feature_names = rows[0][:-1]
        data_rows = rows[1:]
    else:
        feature_names = [f"x{i + 1}" for i in range(len(rows[0]) - 1)]
        data_rows = rows

    try:
        data = np.array(data_rows, dtype=float)
    except ValueError:
        raise ValueError("CSV must contain only numeric values (besides an optional header row).")

    if data.shape[1] < 2:
        raise ValueError("CSV needs at least one feature column plus a label column.")

    X = data[:, :-1]
    y = data[:, -1]
    classes = np.unique(y)
    if classes.size != 2:
        raise ValueError("The label column must be binary (exactly two distinct classes).")
    y = (y == classes.max()).astype(int)
    return X, y, feature_names


def train_test_split(X, y, test_size, seed=RNG_SEED):
    rng = np.random.RandomState(seed)
    n = X.shape[0]
    idx = rng.permutation(n)
    n_test = max(1, int(round(n * test_size)))
    n_test = min(n_test, n - 1)
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def standardize(X_train, X_test):
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1
    return (X_train - mean) / std, (X_test - mean) / std


def load_splits(config):
    """Return (X_train, X_test, y_train, y_test, feature_names) for the requested dataset."""
    dataset = config.get("dataset", "credit_g")
    test_size = float(np.clip(config.get("test_size", 0.25), 0.1, 0.5))

    if dataset in perf.BUILTIN_DATASETS:
        _, loader = perf.BUILTIN_DATASETS[dataset]
        X_train, X_test, y_train, y_test = loader(round(test_size, 2))
        return X_train, X_test, y_train, y_test, None

    if dataset == "default_small":
        X, y, names = default_small_dataset()
    elif dataset == "default_blob":
        X, y, names = default_blob_dataset()
    elif dataset == "synthetic":
        X, y, names = synthetic_dataset(
            config.get("n_samples", 50), config.get("separation", 4),
            config.get("noise", 1), config.get("seed"))
    elif dataset == "csv":
        file_storage = request.files.get("file")
        if file_storage is None:
            raise ValueError("No CSV file uploaded.")
        X, y, names = parse_csv_dataset(file_storage)
    else:
        raise ValueError(f"Unknown dataset type: {dataset}")

    if X.shape[0] < 4:
        raise ValueError("Dataset needs at least 4 samples.")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size)
    if config.get("standardize", True):
        X_train, X_test = standardize(X_train, X_test)
    return X_train, X_test, y_train, y_test, names


def sweep_values(spec, config):
    """Values to try for one hyperparameter: all options for a choice, else a grid."""
    if spec["type"] == "choice":
        return list(spec["options"])

    lo, hi = float(config["from"]), float(config["to"])
    steps = int(np.clip(int(config.get("steps", 8)), 2, MAX_SWEEP_POINTS))
    if lo <= 0 or hi <= 0:
        config = {**config, "scale": "linear"}
    if config.get("scale") == "log":
        values = np.geomspace(lo, hi, steps)
    else:
        values = np.linspace(lo, hi, steps)
    if spec["type"] == "int":
        values = np.unique(np.round(values).astype(int))
    return [v.item() for v in values]


# ---------- routes ----------

@app.route("/")
def index():
    return app.send_static_file("index.html")


@app.route("/api/models")
def models():
    datasets = {key: label for key, (label, _) in perf.BUILTIN_DATASETS.items()}
    return jsonify({"models": perf.model_catalog(), "builtin_datasets": datasets})


def _read_config():
    return json.loads(request.form.get("params", "{}"))


def _check_model(config):
    name = config.get("model", "logistic_regression")
    if name not in perf.MODEL_SPECS:
        raise ValueError(f"Unknown model: {name}")
    return name


@app.route("/api/train", methods=["POST"])
def train():
    try:
        config = _read_config()
        model_name = _check_model(config)
        X_train, X_test, y_train, y_test, names = load_splits(config)
        result = perf.train_model(model_name, config.get("hyperparams", {}),
                                  X_train, X_test, y_train, y_test)
        result["feature_names"] = names
        result["n_features"] = int(X_train.shape[1])
        return jsonify(result)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:  # noqa: BLE001 - surface any failure to the dashboard
        app.logger.exception("Training failed")
        return jsonify({"error": f"Training failed: {e}"}), 500


@app.route("/api/compare", methods=["POST"])
def compare():
    try:
        config = _read_config()
        X_train, X_test, y_train, y_test, _ = load_splits(config)
        results = perf.compare_models(config.get("hyperparams_by_model", {}),
                                      X_train, X_test, y_train, y_test)
        return jsonify({"results": results, "n_train": int(len(y_train)),
                        "n_test": int(len(y_test)), "n_features": int(X_train.shape[1])})
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:  # noqa: BLE001
        app.logger.exception("Comparison failed")
        return jsonify({"error": f"Comparison failed: {e}"}), 500


@app.route("/api/cross_validate", methods=["POST"])
def cross_validate():
    try:
        config = _read_config()
        X_train, X_test, y_train, y_test, _ = load_splits(config)
        # cross-validation replaces the fixed split, so use every row
        X = np.vstack([X_train, X_test])
        y = np.concatenate([y_train, y_test])

        k_requested = int(config.get("folds", 5))
        if k_requested < 2:
            raise ValueError("Folds (K) must be at least 2.")
        k = min(k_requested, len(y))  # K can't exceed the rows: len(y) folds = leave-one-out
        model_name = config.get("model", "all")
        names = None if model_name == "all" else [_check_model(config)]
        results = perf.cross_validate_models(config.get("hyperparams_by_model", {}), X, y, k=k,
                                             random_state=int(config.get("seed", 104)), names=names)
        return jsonify({"results": results, "k": k, "k_requested": k_requested,
                        "n_samples": int(len(y)),
                        "n_features": int(X.shape[1])})
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:  # noqa: BLE001
        app.logger.exception("Cross-validation failed")
        return jsonify({"error": f"Cross-validation failed: {e}"}), 500


@app.route("/api/sweep", methods=["POST"])
def sweep():
    try:
        config = _read_config()
        model_name = _check_model(config)
        param_name = config.get("sweep_param")
        spec = next((p for p in perf.MODEL_SPECS[model_name]["params"]
                     if p["name"] == param_name), None)
        if spec is None:
            raise ValueError(f"Unknown hyperparameter for {model_name}: {param_name}")

        X_train, X_test, y_train, y_test, _ = load_splits(config)
        values = sweep_values(spec, config.get("sweep", {}))
        results = perf.sweep_param(model_name, param_name, values, config.get("hyperparams", {}),
                                   X_train, X_test, y_train, y_test)
        return jsonify({"param": param_name, "label": spec["label"], "results": results})
    except (ValueError, KeyError) as e:
        return jsonify({"error": f"Invalid sweep: {e}"}), 400
    except Exception as e:  # noqa: BLE001
        app.logger.exception("Sweep failed")
        return jsonify({"error": f"Sweep failed: {e}"}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5050)
