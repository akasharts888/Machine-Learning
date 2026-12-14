import numpy as np


class LogisticRegression:
    def __init__(self, learning_rate=0.01, n_iterations=1000, init_weight=0.0, init_bias=0.0):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.init_weight = init_weight
        self.init_bias = init_bias
        self.weights = None
        self.bias = None
        self.history = {}

    def fit(self, X, y, eval_set=None):
        """eval_set=(X_val, y_val) is optional; when given, validation loss/accuracy are
        recorded every epoch next to the training ones (in self.history)."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n_samples, n_features = X.shape
        self.weights = np.full(n_features, self.init_weight, dtype=float)
        self.bias = float(self.init_bias)
        self.history = {"train_loss": [], "train_accuracy": [], "weights": [], "bias": []}
        if eval_set is not None:
            X_val, y_val = np.asarray(eval_set[0], dtype=float), np.asarray(eval_set[1], dtype=float)
            self.history.update({"test_loss": [], "test_accuracy": []})

        for _ in range(self.n_iterations):
            linear_model = np.dot(X, self.weights) + self.bias
            y_predicted = self._sigmoid(linear_model)

            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))

            db = (1 / n_samples) * np.sum(y_predicted - y)

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            # metrics of the parameters after this update
            p_train = self._sigmoid(np.dot(X, self.weights) + self.bias)
            self.history["train_loss"].append(self._bce(y, p_train))
            self.history["train_accuracy"].append(float(np.mean((p_train > 0.5) == y)))
            self.history["weights"].append(self.weights.tolist())
            self.history["bias"].append(float(self.bias))
            if eval_set is not None:
                p_val = self._sigmoid(np.dot(X_val, self.weights) + self.bias)
                self.history["test_loss"].append(self._bce(y_val, p_val))
                self.history["test_accuracy"].append(float(np.mean((p_val > 0.5) == y_val)))

        return self

    @staticmethod
    def _bce(y_true, y_pred, eps=1e-12):
        y_pred = np.clip(y_pred, eps, 1 - eps)
        return float(-np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)))

    def predict(self, X):
        linear_model = np.dot(np.asarray(X, dtype=float), self.weights) + self.bias
        # print("Linear model output:", linear_model)  # Debugging line to check the linear model output
        y_predicted = self._sigmoid(linear_model)
        # print("Predicted probabilities:", y_predicted)  # Debugging line to check the predicted probabilities
        y_predicted_cls = [1 if i > 0.5 else 0 for i in y_predicted]
        return np.array(y_predicted_cls)

    def _sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))


if __name__ == "__main__":
   
    X = np.array([
        [1, 1],
        [2, 1],
        [2, 2],
        [3, 2],
        [4, 3],
        [5, 4],
        [6, 5],
        [7, 5]
    ])

    y = np.array([
        0, 0, 0, 0,
        1, 1, 1, 1
    ])

    X0 = np.random.randn(50, 2) + np.array([2, 2])

    # Class 1
    X1 = np.random.randn(50, 2) + np.array([6, 6])

    # Combine
    X_linear = np.vstack([X0, X1])
    y_linear = np.hstack([
        np.zeros(50),
        np.ones(50)
    ])

    model = LogisticRegression(learning_rate=0.01, n_iterations=1000)
    model.fit(X, y)
    predictions = model.predict(X)

    print(predictions)

    # model2 = LogisticRegression(learning_rate=0.01, n_iterations=1000)
    # model2.fit(X_linear, y_linear)
    # predictions2 = model2.predict(X_linear)

    # print(predictions2)
