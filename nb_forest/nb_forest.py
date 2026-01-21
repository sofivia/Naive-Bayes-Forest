from __future__ import annotations
from dataclasses import dataclass
from typing import List, Literal, Optional, Protocol
import numpy as np
from .metrics import accuracy, log_loss
from .naive_bayes import GaussianNB as CustomGaussianNB

AggMode = Literal["vote", "proba_mean"]
WeightMode = Literal["none", "val_accuracy", "val_log_loss"]
BaseEstimator = Literal["custom", "sklearn"]


class _NBModel(Protocol):
    classes_: np.ndarray

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_NBModel":
        ...

    def predict(self, X: np.ndarray) -> np.ndarray:
        ...

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        ...

@dataclass
class _Member:
    model: _NBModel
    feat_idx: np.ndarray
    weight: float

class NaiveBayesForest:

    def __init__(
            self,
            n_estimators: int = 25,
            max_features: int | float | str = "sqrt",
            agg: AggMode = "proba_mean",
            weight_mode: WeightMode = "none",
            base_estimator: BaseEstimator = "sklearn",
            val_size: float = 0.2,
            random_state: Optional[int] = 42,
            var_smoothing: float = 1e-9):

        # - base_estimator: "sklearn" = reference GaussianNB (scikit-learn), "custom" = our own NB implementation
        # - max_features: int = number of features per estimator; float = fraction; "sqrt"/"log2" like RandomForest
        # - agg: "vote" = majority vote, "proba_mean" = mean of predicted probabilities (usually better for logloss)
        # - weight_mode: "none" = uniform weights; "val_accuracy"/"val_log_loss" = weights computed on a validation split

        self.n_estimators = n_estimators
        self.max_features = max_features
        self.agg = agg
        self.weight_mode = weight_mode
        self.base_estimator = base_estimator
        self.val_size = val_size
        self.random_state = random_state
        self.var_smoothing = var_smoothing

        self.members_: List[_Member] = []
        self._rng: Optional[np.random.Generator] = None
        self.classes_: Optional[np.ndarray] = None

    def _make_base_model(self) -> _NBModel:
        if self.base_estimator == "custom":
            return CustomGaussianNB(var_smoothing=self.var_smoothing)

        if self.base_estimator == "sklearn":
            from sklearn.naive_bayes import GaussianNB as SklearnGaussianNB

            return SklearnGaussianNB(var_smoothing=self.var_smoothing)

        raise ValueError(f"Unknown base_estimator: {self.base_estimator}")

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
        raise ValueError("max_features must be int|float|str")

    def _stratified_split(self, X: np.ndarray, y: np.ndarray):
        rng = self._rng
        if rng is None:
            raise RuntimeError("RNG not initialized")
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
        self.classes_ = np.unique(y)

        self._rng = np.random.default_rng(self.random_state)
        k = self._resolve_k(d)
        self.members_.clear()

        if self.weight_mode != "none":
            X_tr, X_val, y_tr, y_val = self._stratified_split(X, y)
        else:
            X_tr, y_tr = X, y
            X_val = y_val = None

        for _ in range(self.n_estimators):
            #Bagging: bootstrap sampling per estimator to increase diversity and reduce variance.
            #Feature subsampling (like Random Forest) to reduce correlation between estimators.
            boot = self._rng.integers(0, X_tr.shape[0], size=X_tr.shape[0])
            feat_idx = self._rng.choice(d, size=k, replace=False)

            Xb = X_tr[boot][:, feat_idx]
            yb = y_tr[boot]

            model = self._make_base_model()
            model.fit(Xb, yb)

            w = 1.0
            if self.weight_mode != "none":
                Xv = X_val[:, feat_idx]
                proba_raw = model.predict_proba(Xv)
                proba = self._align_proba(proba_raw, model.classes_)
                pred = model.predict(Xv)

                if self.weight_mode == "val_accuracy":
                    w = accuracy(y_val, pred)
                elif self.weight_mode == "val_log_loss":
                    ll = log_loss(y_val, proba, self.classes_)
                    #logloss: lower is better. We convert it to a positive weight via exp(-logloss),
                    #so better models get higher influence without negative weights.
                    w = float(np.exp(-ll))
                else:
                    raise ValueError(f"Unknown weight_mode: {self.weight_mode}")

            self.members_.append(_Member(model=model, feat_idx=feat_idx, weight=w))

        return self

    def _align_proba(self, proba: np.ndarray, model_classes: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError("Model not fitted")
        proba = np.asarray(proba, dtype=float)
        model_classes = np.asarray(model_classes)

        if np.array_equal(model_classes, self.classes_):
            return proba

        #A bootstrap sample may miss some classes, so a base model can output probabilities only
        #for the classes it has seen. Here we align per-model probabilities to the global class
        #vector (missing classes get probability 0) so aggregation is correct.

        out = np.zeros((proba.shape[0], self.classes_.size), dtype=float)
        idx = np.searchsorted(self.classes_, model_classes)
        out[:, idx] = proba
        return out

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.members_:
            raise RuntimeError("Model not fitted")
        X = np.asarray(X, dtype=float)

        if self.classes_ is None:
            raise RuntimeError("Model not fitted")
        C = self.classes_.size
        out = np.zeros((X.shape[0], C), dtype=float)

        weights = np.array([m.weight for m in self.members_], dtype=float)
        wsum = float(weights.sum()) if float(weights.sum()) > 0 else 1.0

        for m in self.members_:
            proba_raw = m.model.predict_proba(X[:, m.feat_idx])
            out += m.weight * self._align_proba(proba_raw, m.model.classes_)

        out /= wsum
        out = np.clip(out, 1e-12, 1.0)
        out /= out.sum(axis=1, keepdims=True)

        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.members_:
            raise RuntimeError("Model not fitted")
        X = np.asarray(X, dtype=float)

        if self.classes_ is None:
            raise RuntimeError("Model not fitted")
        classes = self.classes_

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