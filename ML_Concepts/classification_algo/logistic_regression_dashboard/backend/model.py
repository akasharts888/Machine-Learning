import numpy as np


class LogisticRegression:
    """Batch gradient-descent logistic regression that records its own
    training history (loss/weights/bias per epoch) so a dashboard can
    plot how the parameters evolve."""

    def __init__(self, learning_rate=0.01, n_iterations=1000, init_weight=0.0, init_bias=0.0):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.init_weight = init_weight
        self.init_bias = init_bias
        self.weights = None
        self.bias = None
        self.history = {"train_loss": [], "test_loss": [], "weights": [], "bias": []}

    def fit(self, X, y, X_test=None, y_test=None):
        n_samples, n_features = X.shape
        self.weights = np.full(n_features, self.init_weight, dtype=float)
        self.bias = float(self.init_bias)

        for _ in range(self.n_iterations):
            linear_model = np.dot(X, self.weights) + self.bias
            y_predicted = self._sigmoid(linear_model)

            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
            db = (1 / n_samples) * np.sum(y_predicted - y)

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            self.history["weights"].append(self.weights.tolist())
            self.history["bias"].append(self.bias)
            self.history["train_loss"].append(self._bce(y, y_predicted))

            if X_test is not None and y_test is not None:
                test_pred = self._sigmoid(np.dot(X_test, self.weights) + self.bias)
                self.history["test_loss"].append(self._bce(y_test, test_pred))

        return self

    def predict_proba(self, X):
        return self._sigmoid(np.dot(X, self.weights) + self.bias)

    def predict(self, X):
        return (self.predict_proba(X) > 0.5).astype(int)

    @staticmethod
    def _sigmoid(x):
        x = np.clip(x, -500, 500)
        return 1 / (1 + np.exp(-x))

    @staticmethod
    def _bce(y_true, y_pred, eps=1e-12):
        y_pred = np.clip(y_pred, eps, 1 - eps)
        return float(-np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)))
