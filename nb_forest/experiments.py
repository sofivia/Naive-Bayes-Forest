from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier

from .nb_forest import NaiveBayesForest
from .metrics import accuracy, f1_macro, log_loss

@dataclass
class Result:
    name: str
    acc_mean: float
    f1_mean: float
    logloss_mean: float

def evaluate_models(X: np.ndarray, y: np.ndarray, seed: int = 42, n_splits: int = 5) -> list[Result]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    classes = np.unique(y)

    models = [
        ("NB-Forest (mean)", NaiveBayesForest(
            n_estimators=25, max_features="sqrt",
            agg="proba_mean", weight_mode="none", random_state=seed
        )),
        ("NB-Forest (w=acc)", NaiveBayesForest(
            n_estimators=25, max_features="sqrt",
            agg="proba_mean", weight_mode="val_accuracy", random_state=seed
        )),
        ("NB-Forest (w=logloss)", NaiveBayesForest(
            n_estimators=25, max_features="sqrt",
            agg="proba_mean", weight_mode="val_log_loss", random_state=seed
        )),
        ("RF baseline", RandomForestClassifier(
            n_estimators=200, random_state=seed
        )),
    ]

    results: list[Result] = []

    for name, model in models:
        accs, f1s, lls = [], [], []
        for tr, te in skf.split(X, y):
            X_tr, X_te = X[tr], X[te]
            y_tr, y_te = y[tr], y[te]

            model.fit(X_tr, y_tr)
            y_pred = model.predict(X_te)

            accs.append(accuracy(y_te, y_pred))
            f1s.append(f1_macro(y_te, y_pred))

            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X_te)
                lls.append(log_loss(y_te, proba, classes))
            else:
                lls.append(float("nan"))

        results.append(Result(
            name=name,
            acc_mean=float(np.mean(accs)),
            f1_mean=float(np.mean(f1s)),
            logloss_mean=float(np.mean(np.log(lls))),
        ))

    return results