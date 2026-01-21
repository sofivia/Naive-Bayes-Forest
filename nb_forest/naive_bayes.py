from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass
class GaussianNB:
    var_smoothing: float = 1e-9

    classes_: np.ndarray | None = None
    class_log_prior_: np.ndarray | None = None
    theta_: np.ndarray | None = None
    var_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianNB":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        classes = np.unique(y)
        C = classes.size
        n, d = X.shape

        theta = np.zeros((C, d), dtype=float)
        var = np.zeros((C, d), dtype=float)
        class_log_prior = np.zeros(C, dtype=float)

        for i, c in enumerate(classes):
            Xc = X[y == c]

            if Xc.shape[0] == 0:
                raise ValueError("Empty class in training set")

            theta[i] = Xc.mean(axis=0)
            var[i] = Xc.var(axis=0)
            class_log_prior[i] = np.log(Xc.shape[0] / n)

        #Numerical stability:
        #var_smoothing prevents division by zero and improves stability.
        eps = float(self.var_smoothing) * float(X.var(axis=0).max() + 1e-12)
        var += eps

        self.classes_ = classes
        self.theta_ = theta
        self.var_ = var
        self.class_log_prior_ = class_log_prior

        return self

    @staticmethod
    def _logsumexp(a: np.ndarray, axis: int = 1) -> np.ndarray:
        m = np.max(a, axis=axis, keepdims=True)
        return (m + np.log(np.sum(np.exp(a-m), axis=axis, keepdims=True))).squeeze(axis)

    def _joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        if self.classes_ is None or self.theta_ is None or self.var_ is None or self.class_log_prior_ is None:
            raise RuntimeError("Model not fitted")

        X = np.asarray(X, dtype=float)

        mu = self.theta_[None, :, :] #(1, C, d)
        var = self.var_[None, :, :] #(1, C, d)
        x = X[:, None, :] #(n, 1, d)

        log_prob = -0.5 * (np.log(2.0 * np.pi * var) + ((x - mu) ** 2) / var) #(n, C, d)
        jll = self.class_log_prior_[None, :] + log_prob.sum(axis=2)
        return jll

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        jll = self._joint_log_likelihood(X)
        log_norm = self._logsumexp(jll, axis=1) #(n,)
        log_proba = jll - log_norm[:, None]
        proba = np.exp(log_proba)
        proba = np.clip(proba, 1e-12, 1.0)
        proba /= proba.sum(axis=1, keepdims=True)
        return proba

    def predict(self, X: np.ndarray) -> np.ndarray:
        jll = self._joint_log_likelihood(X)
        idx = np.argmax(jll, axis=1)
        return self.classes_[idx]