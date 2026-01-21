from __future__ import annotations
from dataclasses import dataclass
import time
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
    fit_time_mean: float

@dataclass
class GridResult:
    name: str
    n_estimators: int
    max_features: int | float | str
    agg: str
    weight_mode: str
    acc_mean: float
    f1_mean: float
    logloss_mean: float
    fit_time_mean: float

@dataclass
class SmoothingResult:
    name: str
    var_smoothing: float
    acc_mean: float
    f1_mean: float
    logloss_mean: float
    fit_time_mean: float

def evaluate_models(X: np.ndarray, y: np.ndarray, seed: int = 42, n_splits: int = 5) -> list[Result]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)

    # Stratified CV keeps class proportions and uses a fixed seed to make results reproducible.
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    classes = np.unique(y)

    # We compare:
    # 1) NaiveBayesForest variants (aggregation, weighting, base_estimator: sklearn vs custom)
    # 2) RandomForestClassifier as a strong baseline
    # All evaluated on the same CV splits for fair comparison.
    models = [
        ("NB-Forest (vote)", NaiveBayesForest(
            n_estimators=25, max_features="sqrt",
            agg="vote", weight_mode="none",
            base_estimator="sklearn",
            random_state=seed
        )),
        ("NB-Forest (mean)", NaiveBayesForest(
            n_estimators=25, max_features="sqrt",
            agg="proba_mean", weight_mode="none",
            base_estimator="sklearn",
            random_state=seed
        )),
        ("NB-Forest (vote, custom)", NaiveBayesForest(
            n_estimators=25, max_features="sqrt",
            agg="vote", weight_mode="none",
            base_estimator="custom",
            random_state=seed
        )),
        ("NB-Forest (mean, custom)", NaiveBayesForest(
            n_estimators=25, max_features="sqrt",
            agg="proba_mean", weight_mode="none",
            base_estimator="custom",
            random_state=seed
        )),
        ("NB-Forest (vote, w=acc)", NaiveBayesForest(
            n_estimators=25, max_features="sqrt",
            agg="vote", weight_mode="val_accuracy",
            base_estimator="sklearn",
            random_state=seed
        )),
        ("NB-Forest (mean, w=acc)", NaiveBayesForest(
            n_estimators=25, max_features="sqrt",
            agg="proba_mean", weight_mode="val_accuracy",
            base_estimator="sklearn",
            random_state=seed
        )),
        ("NB-Forest (vote, w=logloss)", NaiveBayesForest(
            n_estimators=25, max_features="sqrt",
            agg="vote", weight_mode="val_log_loss",
            base_estimator="sklearn",
            random_state=seed
        )),
        ("NB-Forest (mean, w=logloss)", NaiveBayesForest(
            n_estimators=25, max_features="sqrt",
            agg="proba_mean", weight_mode="val_log_loss",
            base_estimator="sklearn",
            random_state=seed
        )),
        ("RF baseline", RandomForestClassifier(
            n_estimators=200, random_state=seed
        )),
    ]

    results: list[Result] = []

    for name, model in models:
        accs, f1s, lls, fit_times = [], [], [], []
        for tr, te in skf.split(X, y):
            X_tr, X_te = X[tr], X[te]
            y_tr, y_te = y[tr], y[te]

            t0 = time.perf_counter()
            model.fit(X_tr, y_tr)
            fit_times.append(time.perf_counter() - t0)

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
            logloss_mean=float(np.nanmean(lls)),
            fit_time_mean=float(np.mean(fit_times)),
        ))

    return results


def evaluate_grid(
    X: np.ndarray,
    y: np.ndarray,
    *,
    seed: int = 42,
    n_splits: int = 5,
    n_estimators_grid: list[int] | None = None,
    max_features_grid: list[int | float | str] | None = None,
    agg_grid: list[str] | None = None,
    weight_mode_grid: list[str] | None = None,
) -> list[GridResult]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)

    if n_estimators_grid is None:
        n_estimators_grid = [5, 10, 25, 50]
    if max_features_grid is None:
        max_features_grid = ["sqrt", 0.5]
    if agg_grid is None:
        agg_grid = ["vote", "proba_mean"]
    if weight_mode_grid is None:
        weight_mode_grid = ["none", "val_accuracy", "val_log_loss"]

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    classes = np.unique(y)

    out: list[GridResult] = []

    for n_estimators in n_estimators_grid:
        for max_features in max_features_grid:
            for agg in agg_grid:
                for weight_mode in weight_mode_grid:
                    name = "NB-Forest grid"
                    model = NaiveBayesForest(
                        n_estimators=n_estimators,
                        max_features=max_features,
                        agg=agg,
                        weight_mode=weight_mode,
                        base_estimator="sklearn",
                        random_state=seed,
                    )

                    accs, f1s, lls, fit_times = [], [], [], []
                    for tr, te in skf.split(X, y):
                        X_tr, X_te = X[tr], X[te]
                        y_tr, y_te = y[tr], y[te]

                        t0 = time.perf_counter()
                        model.fit(X_tr, y_tr)
                        fit_times.append(time.perf_counter() - t0)

                        y_pred = model.predict(X_te)
                        accs.append(accuracy(y_te, y_pred))
                        f1s.append(f1_macro(y_te, y_pred))

                        proba = model.predict_proba(X_te)
                        lls.append(log_loss(y_te, proba, classes))

                    out.append(GridResult(
                        name=name,
                        n_estimators=n_estimators,
                        max_features=max_features,
                        agg=agg,
                        weight_mode=weight_mode,
                        acc_mean=float(np.mean(accs)),
                        f1_mean=float(np.mean(f1s)),
                        logloss_mean=float(np.nanmean(lls)),
                        fit_time_mean=float(np.mean(fit_times)),
                    ))

    return out


def evaluate_smoothing(
    X: np.ndarray,
    y: np.ndarray,
    *,
    seed: int = 42,
    n_splits: int = 5,
    var_smoothing_grid: list[float] | None = None,
    n_estimators: int = 25,
    max_features: int | float | str = "sqrt",
    agg: str = "proba_mean",
    weight_mode: str = "none",
) -> list[SmoothingResult]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)

    if var_smoothing_grid is None:
        var_smoothing_grid = [1e-12, 1e-10, 1e-9, 1e-8]

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    classes = np.unique(y)

    out: list[SmoothingResult] = []
    for vs in var_smoothing_grid:
        model = NaiveBayesForest(
            n_estimators=n_estimators,
            max_features=max_features,
            agg=agg,
            weight_mode=weight_mode,
            base_estimator="sklearn",
            var_smoothing=float(vs),
            random_state=seed,
        )

        accs, f1s, lls, fit_times = [], [], [], []
        for tr, te in skf.split(X, y):
            X_tr, X_te = X[tr], X[te]
            y_tr, y_te = y[tr], y[te]

            t0 = time.perf_counter()
            model.fit(X_tr, y_tr)
            fit_times.append(time.perf_counter() - t0)

            y_pred = model.predict(X_te)
            accs.append(accuracy(y_te, y_pred))
            f1s.append(f1_macro(y_te, y_pred))

            proba = model.predict_proba(X_te)
            lls.append(log_loss(y_te, proba, classes))

        out.append(SmoothingResult(
            name="NB-Forest smoothing",
            var_smoothing=float(vs),
            acc_mean=float(np.mean(accs)),
            f1_mean=float(np.mean(f1s)),
            logloss_mean=float(np.nanmean(lls)),
            fit_time_mean=float(np.mean(fit_times)),
        ))
    return out
