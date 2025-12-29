from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, Optional, List
import numpy as np

from .naive_bayes import GaussianNB
from .metrics import accuracy, log_loss

AggMode = Literal["vote", "proba_mean"]
WeightMode = Literal["none", "val_accuracy", "val_log_loss"]

@dataclass
class _Member:
    model: GaussianNB
    feat_idx: np.ndarray
    weight: float

class NaiveBayesForest:

    def __init__(
            self,
            n_estimators: int = 25,
            max_features: int | float | str = "sqrt",
            agg: AggMode = "proba_mean",
            weight_mode: WeightMode = "none",
            val_size: float = 0.2,
            random_state: Optional[int] = 42,
            var_smoothing: float = 1e-9,
    ):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.agg = agg
        self.weight_mode = weight_mode
        self.val_size = val_size
        self.random_state = random_state
        self.var_smoothing = var_smoothing

        self.members_: List[_Member] = []
        self._rng: Optinal[np.random.Generator] = None

    def _resolve_k(self, d: int) -> int:
        mf = self.max_features

        if isinstance(mf, int):
            return max(1, min(d, mf))
        elif isinstance(mf, float):
            return max(1, min(d, int(round(mf * d))))
        elif isinstance(mf, str):
            if mf == "sqrt":
                return max(1, int(np.sqrt(d)))
            elif mf == "log2":
                return max(1, int(np.log2(d)))
            raise ValueError(f"Unknown max_features: {mf}")
        raise ValueError(f"max_features must be int|float|str")

    def _stratifies_split(self, X: np.ndarray, y: np.ndarray):
        rng = self._rng
        classes = np.unique(y)

        tr_idx = []
        val_idx = []

        for c in classes:
            idx = np.where(y == c)[0]
            rng.shuffle(idx)
            n_val = max(1, int(round(self.val_size * idx.size)))
            val_idx.append(idx[:n_val])
            tr_idx.append(idx[n_val:])

        tr_idx = np.concatenate(tr_idx)
        val_idx = np.concatenate(val_idx)
        rng.shuffle(tr_idx)
        rng.shuffle(val_idx)
        return X[tr_idx], X[val_idx], y[tr_idx], y[val_idx]

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NaiveBayesForest":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n, d = X.shape

        self._rng = np.random.default_rng(self.random_state)
        k = self._resolve_k(d)
        self.members_.clear()

        if self.weight_mode != "none":
            X_tr, X_val, y_tr, y_val = self._stratifies_split(X, y)
        else:
            X_tr, y_tr = X, y
            X_val = y_val = None

        for _ in range(self.n_estimators):
            boot = self._rng.integers(0, X_tr.shape[0], size=X_tr.shape[0])
            feat_idx = self._rng.choice(d, size=k, replace=False)

            Xb = X_tr[boot][:, feat_idx]
            yb = y_tr[boot]

            model = GaussianNB(var_smoothing=self.var_smoothing)
            model.fit(Xb, yb)

            w = 1.0
            if self.weight_mode != "none":
                Xv = X_val[:, feat_idx]
                proba = model.predict_proba(Xv)
                pred = model.predict(Xv)

                if self.weight_mode == "val_accuracy":
                    w = accuracy(y_val, pred)
                elif self.weight_mode == "val_log_loss":
                    ll = log_loss(y_val, proba, model.classes_)
                    w = float(np.exp(-ll))
                else:
                    raise ValueError(f"Unknown weight_mode: {self.weight_mode}")

            self.members_.append(_Member(model=model, feat_idx=feat_idx, weight=w))

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.members_:
            raise RuntimeError("Model not fitted")
        X = np.asarray(X, dtype=float)

        classes = self.members_[0].model.classes_
        C = classes.size
        out = np.zeros((X.shape[0], C), dtype=float)

        weights = np.array([m.weight for m in self.members_], dtype=float)
        wsum = float(weights.sum()) if float(weights.sum()) > 0 else 1.0

        for m in self.members_:
            out += m.weight * m.model.predict_proba(X[:, m.feat_idx])

        out /= wsum
        out = np.clip(out, 1e-12, 1.0)
        out /= out.sum(axis=1, keepdims=True)

        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.members_:
            raise RuntimeError("Model not fitted")
        X = np.asarray(X, dtype=float)

        classes = self.members_[0].model.classes_

        if self.agg == "proba_mean":
            proba = self.predict_proba(X)
            return classes[np.argmax(proba, axis=1)]

        elif self.agg == "vote":
            votes = np.zeros((X.shape[0], classes.size), dtype=float)

            for m in self.members_:
                pred = m.model.predict(X[:, m.feat_idx])
                idx = np.searchsorted(classes, pred)
                votes[np.arange(X.shape[0]), idx] += m.weight

            return classes[np.argmax(votes, axis=1)]

        raise ValueError(f"Unknown agg: {self.agg}")