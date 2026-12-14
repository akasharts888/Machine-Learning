import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,precision_score, recall_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

class SVM:
    def __init__(self, lr=0.01, n_iterations=1000, kernel='linear', C=1.0,
                 degree=3, gamma='scale', coef0=1.0):
        if kernel not in ('linear', 'poly', 'rbf'):
            raise ValueError("kernel must be 'linear', 'poly' or 'rbf'")
        self.lr = lr
        self.n_iterations = n_iterations
        self.kernel = kernel
        self.C = C
        self.degree = degree      # poly only
        self.gamma = gamma        # poly and rbf; 'scale' = 1 / (n_features * X.var())
        self.coef0 = coef0        # poly only
        self.weights = None
        self.bias = None
        self.alpha = None         # dual coefficients (poly / rbf)
        self.X_train = None
        self.history = {}

    def _kernel_matrix(self, A, B):
        if self.kernel == 'poly':
            return (self.gamma_ * (A @ B.T) + self.coef0) ** self.degree
        if self.kernel == 'rbf':
            sq_dists = (np.sum(A ** 2, axis=1)[:, None]
                        + np.sum(B ** 2, axis=1)[None, :]
                        - 2 * A @ B.T)
            return np.exp(-self.gamma_ * sq_dists)
        return A @ B.T

    @staticmethod
    def _hinge_and_accuracy(scores, y_):
        return float(np.mean(np.maximum(0, 1 - y_ * scores))), float(np.mean(np.sign(scores) == y_))

    def _record(self, scores_train, y_, scores_val=None, y_val=None):
        loss, acc = self._hinge_and_accuracy(scores_train, y_)
        self.history["train_loss"].append(loss)
        self.history["train_accuracy"].append(acc)
        if scores_val is not None:
            loss, acc = self._hinge_and_accuracy(scores_val, y_val)
            self.history["test_loss"].append(loss)
            self.history["test_accuracy"].append(acc)

    def fit(self, X, y, eval_set=None):
        """eval_set=(X_val, y_val) is optional; when given, mean hinge loss and accuracy are
        recorded every epoch for train and validation data (in self.history)."""
        X = np.asarray(X, dtype=float)
        n_samples, n_features = X.shape
        y_ = np.where(np.asarray(y) <= 0, -1, 1)  # Convert labels to -1 and 1

        self.history = {"train_loss": [], "train_accuracy": []}
        X_val = y_val = None
        if eval_set is not None:
            X_val = np.asarray(eval_set[0], dtype=float)
            y_val = np.where(np.asarray(eval_set[1]) <= 0, -1, 1)
            self.history.update({"test_loss": [], "test_accuracy": []})

        if self.kernel == 'linear':
            self.weights = np.zeros(n_features)
            self.bias = 0

            for _ in range(self.n_iterations):
                for idx, x_i in enumerate(X):
                    condition = y_[idx] * (np.dot(x_i, self.weights) + self.bias) >= 1
                    if condition:
                        self.weights -= self.lr * self.weights
                    else:
                        self.weights -= self.lr * (self.weights - self.C * y_[idx] * x_i)
                        self.bias -= self.lr * (-self.C * y_[idx])
                self._record(X @ self.weights + self.bias, y_,
                             None if X_val is None else X_val @ self.weights + self.bias, y_val)
            return

        # Kernel SVM: f(x) = sum_j alpha_j * K(x_j, x) + b, trained by gradient
        # descent on 0.5 * alpha^T K alpha + C * sum(hinge loss)
        self.gamma_ = 1.0 / (n_features * X.var()) if self.gamma == 'scale' else self.gamma
        self.X_train = X
        K = self._kernel_matrix(X, X)
        K_val = None if X_val is None else self._kernel_matrix(X_val, X)
        self.alpha = np.zeros(n_samples)
        self.bias = 0

        for _ in range(self.n_iterations):
            scores = K @ self.alpha + self.bias
            margins = y_ * scores
            violators = y_ * (margins < 1)  # y_i for margin violators, 0 otherwise
            grad_alpha = K @ self.alpha - self.C * (K @ violators)
            grad_b = -self.C * violators.sum()
            self.alpha -= self.lr * grad_alpha / n_samples
            self.bias -= self.lr * grad_b / n_samples
            self._record(K @ self.alpha + self.bias, y_,
                         None if K_val is None else K_val @ self.alpha + self.bias, y_val)

    def decision_function(self, X):
        X = np.asarray(X, dtype=float)
        if self.kernel == 'linear':
            return np.dot(X, self.weights) + self.bias
        return self._kernel_matrix(X, self.X_train) @ self.alpha + self.bias

    def predict(self, X):
        return np.sign(self.decision_function(X))


def plot_svc_decision_function(model, ax=None, plot_support=True):
    """Plot the decision function for a 2D SVC"""
    if ax is None:
        ax = plt.gca()
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()

    # create grid to evaluate model
    xx = np.linspace(xlim[0], xlim[1], 30)
    yy = np.linspace(ylim[0], ylim[1], 30)
    YY, XX = np.meshgrid(yy, xx)
    xy = np.vstack([XX.ravel(), YY.ravel()]).T
    Z = model.decision_function(xy).reshape(XX.shape)

    # plot decision boundary and margins
    ax.contour(XX, YY, Z, colors='k', levels=[-1, 0, 1], alpha=0.5,
               linestyles=['--', '-', '--'])

    # plot support vectors
    if plot_support:
        ax.scatter(model.support_vectors_[:, 0],
                   model.support_vectors_[:, 1],
                   s=300, linewidth=1, facecolors='none', edgecolors='k')
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)


def plot_decision_boundary_pca(model, X_train, y_train, X_test, y_test):
    """The model is trained on all features. Each grid point in the 2D PCA plane is
    mapped back to the original feature space (the other components set to 0), so the
    boundary shown is the model's real 4D boundary cut along the plane of PC1/PC2."""
    pca = PCA(n_components=2).fit(X_train)
    P_train, P_test = pca.transform(X_train), pca.transform(X_test)

    allp = np.vstack([P_train, P_test])
    pad = 0.5
    xx, yy = np.meshgrid(
        np.linspace(allp[:, 0].min() - pad, allp[:, 0].max() + pad, 300),
        np.linspace(allp[:, 1].min() - pad, allp[:, 1].max() + pad, 300))
    grid = pca.inverse_transform(np.c_[xx.ravel(), yy.ravel()])
    Z = model.decision_function(grid).reshape(xx.shape)

    survived, died = '#2a6fdb', '#e8833a'
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.contourf(xx, yy, Z, levels=[Z.min(), 0, Z.max()], colors=[died, survived], alpha=0.12)
    ax.contour(xx, yy, Z, levels=[-1, 0, 1], colors='k', alpha=0.6,
               linestyles=['--', '-', '--'], linewidths=1.2)

    rng = np.random.default_rng(0)
    for P, y_, marker, label in [(P_train, y_train, 'o', 'train'), (P_test, y_test, '^', 'test')]:
        P = P + rng.normal(0, 0.04, P.shape)  # jitter: many passengers share identical features
        for cls, color, name in [(-1, died, 'did not survive'), (1, survived, 'survived')]:
            m = y_ == cls
            ax.scatter(P[m, 0], P[m, 1], s=20, alpha=0.6, color=color, marker=marker,
                       edgecolors='none', label=f'{name} ({label})')

    ax.set_xlabel('PC 1')
    ax.set_ylabel('PC 2')
    ax.set_title(f'SVM decision boundary ({model.kernel} kernel) in PCA view')
    ax.legend(frameon=False, fontsize=8)
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    df = pd.read_csv('/Users/akashsharma/Documents/Study/ML_Concepts/classification_algo/Titanic-Dataset.csv')

    le = LabelEncoder()
    df["Sex"] = le.fit_transform(df["Sex"])
    df = df.fillna(df["Age"].mean())

    columns_to_drop = ["PassengerId","Name","Ticket","Cabin","Embarked"]
    data_clean = df.drop(columns=columns_to_drop)

    X = data_clean[['Pclass','Sex','SibSp', 'Parch']]

    y = data_clean["Survived"]


    # Scale features to have mean=0 and variance=1
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, random_state=104, test_size=0.25, shuffle=True
    )

    # from sklearn.datasets._samples_generator import make_blobs
    # from sklearn.svm import SVC
    # X_train = X_train.to_numpy()
    # y_train = y_train.to_numpy()
    # X_test = X_test.to_numpy()
    # y_test = y_test.to_numpy()

    y_train = np.where(y_train <= 0, -1, 1)
    y_test = np.where(y_test <= 0, -1, 1)
    # X, y = make_blobs(n_samples=50, centers=2, random_state=0,cluster_std=0.60)

    # plt.scatter(X[:, 0], X[:, 1], c=y, s=50, cmap='winter')
    # plt.show()

    KERNEL = 'poly'  # 'linear', 'poly' or 'rbf'
    model = SVM(lr=0.001, kernel=KERNEL, C=1.0)

    model.fit(X_train, y_train)

    # plt.scatter(X[:, 0], X[:, 1], c=y, s=50, cmap='winter')
    # plot_svc_decision_function(model)
    # plt.show()
    y_pred_raw = model.predict(X_test)

    y_pred = np.where(y_pred_raw == -1, 0, 1) # convert back to 0 and 1

    # Convert y_test back to 0 and 1 to match y_pred
    y_test_eval = np.where(y_test == -1, 0, 1)

    print("Accuracy:", accuracy_score(y_test_eval, y_pred))
    print("Precision:", precision_score(y_test_eval, y_pred,zero_division=0))
    print("Recall:", recall_score(y_test_eval, y_pred,zero_division=0))
    print("F1-Score:", f1_score(y_test_eval, y_pred,zero_division=0))


    # ---- Decision boundary of the 4-feature model, drawn on a 2D PCA view ----
   
    plot_decision_boundary_pca(model, X_train, y_train, X_test, y_test)
