"""Small, auditable implementations; NumPy only. No network or package installation."""
import numpy as np


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def binary_loss(y, logits):
    return float(np.mean(np.logaddexp(0, logits) - y * logits))


class Standardizer:
    def fit(self, x):
        self.mean_ = np.mean(x, axis=0)
        self.scale_ = np.std(x, axis=0)
        self.scale_[self.scale_ == 0] = 1
        return self

    def transform(self, x):
        return (np.asarray(x) - self.mean_) / self.scale_


class LogisticRegression:
    """Mean binary cross-entropy + l2/2 * ||w||^2; unpenalized intercept.

    Damped Newton method with Armijo backtracking; no validation used in fit.
    """
    def __init__(self, l2=0.001, max_iter=100, tol=1e-8, seed=42):
        self.l2, self.max_iter, self.tol = l2, max_iter, tol

    def objective_gradient(self, x, y, w):
        n = len(y)
        z = x @ w
        loss = binary_loss(y, z) + self.l2 * np.sum(w[:-1] ** 2) / 2
        grad = x.T @ (sigmoid(z) - y) / n
        grad[:-1] += self.l2 * w[:-1]
        return loss, grad

    def fit(self, x, y):
        x = np.column_stack([x, np.ones(len(x))])
        self.w_ = np.zeros(x.shape[1])
        self.history_ = []
        self.converged_ = False
        for epoch in range(self.max_iter):
            loss, grad = self.objective_gradient(x, y, self.w_)
            self.history_.append(loss)
            if np.max(np.abs(grad)) < self.tol:
                self.converged_ = True
                break
            p = sigmoid(x @ self.w_)
            hessian = x.T @ ((p * (1 - p))[:, None] * x) / len(y)
            hessian += np.diag([self.l2] * (x.shape[1] - 1) + [0])
            step = np.linalg.solve(hessian + np.eye(x.shape[1]) * 1e-10, grad)
            rate = 1.0
            for _ in range(40):
                candidate = self.w_ - rate * step
                if self.objective_gradient(x, y, candidate)[0] <= loss - 1e-4 * rate * grad @ step:
                    break
                rate *= 0.5
            self.w_ = candidate
        self.n_iter_ = epoch + 1
        return self

    def predict_proba(self, x):
        return sigmoid(np.column_stack([x, np.ones(len(x))]) @ self.w_)

    def state(self):
        return {"w": self.w_}


class MLP:
    """One ReLU hidden layer, sigmoid output, full-batch Adam.

    Mean BCE + l2/2 * sum of squared weight matrices; biases unpenalized.
    Runs a fixed epoch budget. No hidden validation split or early stopping.
    """
    def __init__(self, hidden=16, l2=0.001, epochs=600, learning_rate=0.003, seed=42):
        self.hidden, self.l2, self.epochs = hidden, l2, epochs
        self.learning_rate, self.seed = learning_rate, seed

    def initialize(self, d):
        rng = np.random.default_rng(self.seed)
        self.params_ = [rng.normal(0, np.sqrt(2 / d), (d, self.hidden)),
                        np.zeros(self.hidden),
                        rng.normal(0, np.sqrt(1 / self.hidden), self.hidden), np.zeros(1)]

    def objective_gradient(self, x, y):
        w1, b1, w2, b2 = self.params_
        pre = x @ w1 + b1
        hidden = np.maximum(pre, 0)
        logits = hidden @ w2 + b2[0]
        loss = binary_loss(y, logits) + self.l2 / 2 * (np.sum(w1 ** 2) + np.sum(w2 ** 2))
        delta = (sigmoid(logits) - y) / len(y)
        dw2 = hidden.T @ delta + self.l2 * w2
        dh = delta[:, None] * w2 * (pre > 0)
        return loss, [x.T @ dh + self.l2 * w1, dh.sum(axis=0), dw2, np.array([delta.sum()])]

    def fit(self, x, y):
        self.initialize(x.shape[1])
        moment = [np.zeros_like(v) for v in self.params_]
        variance = [np.zeros_like(v) for v in self.params_]
        self.history_ = []
        for epoch in range(1, self.epochs + 1):
            loss, grads = self.objective_gradient(x, y)
            if not np.isfinite(loss):
                raise FloatingPointError("ANN loss became non-finite")
            self.history_.append(loss)
            for j, g in enumerate(grads):
                moment[j] = .9 * moment[j] + .1 * g
                variance[j] = .999 * variance[j] + .001 * g * g
                corrected_m = moment[j] / (1 - .9 ** epoch)
                corrected_v = variance[j] / (1 - .999 ** epoch)
                self.params_[j] -= self.learning_rate * corrected_m / (np.sqrt(corrected_v) + 1e-8)
        self.n_iter_ = self.epochs
        return self

    def predict_proba(self, x):
        w1, b1, w2, b2 = self.params_
        return sigmoid(np.maximum(x @ w1 + b1, 0) @ w2 + b2[0])

    def state(self):
        return dict(zip(["w1", "b1", "w2", "b2"], self.params_))


class KMeans:
    """Lloyd's algorithm with k-means++ seeding and independent restarts."""
    def __init__(self, k=2, restarts=10, max_iter=300, seed=42):
        self.k, self.restarts, self.max_iter, self.seed = k, restarts, max_iter, seed

    def fit(self, x):
        rng = np.random.default_rng(self.seed)
        best = float('inf')
        for _ in range(self.restarts):
            centers = [x[rng.integers(len(x))].copy()]
            for _ in range(1, self.k):
                distances = ((x[:, None] - np.array(centers)) ** 2).sum(axis=2).min(axis=1)
                idx = rng.choice(len(x), p=distances / distances.sum()) if distances.sum() else rng.integers(len(x))
                centers.append(x[idx].copy())
            centers = np.array(centers)
            for iteration in range(self.max_iter):
                dist = ((x[:, None] - centers) ** 2).sum(axis=2)
                labels = dist.argmin(axis=1)
                updated = np.array([x[labels == j].mean(axis=0) if np.any(labels == j)
                                    else x[dist.min(axis=1).argmax()] for j in range(self.k)])
                if np.max(np.abs(updated - centers)) < 1e-6:
                    centers = updated
                    break
                centers = updated
            labels = ((x[:, None] - centers) ** 2).sum(axis=2).argmin(axis=1)
            inertia = float(((x - centers[labels]) ** 2).sum())
            if inertia < best:
                best = inertia
                self.centers_, self.labels_ = centers.copy(), labels.copy()
                self.n_iter_ = iteration + 1
        self.inertia_ = best
        return self

    def predict(self, x):
        return ((x[:, None] - self.centers_) ** 2).sum(axis=2).argmin(axis=1)
