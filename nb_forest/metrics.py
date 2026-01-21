from __future__ import annotations
import numpy as np

def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float((y_true == y_pred).mean())

def f1_macro(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    classes = np.unique(y_true)

    f1s = []
    for c in classes:
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))

        # Small epsilons prevent division by zero in edge cases
        # (when a class is never predicted in a fold).
        prec = tp / (tp + fp + 1e-12)
        rec = tp / (tp + fn + 1e-12)
        f1 = 2 * prec * rec / (prec + rec + 1e-12)

        f1s.append(f1)

    return float(np.mean(f1s))

def log_loss(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    classes = np.asarray(classes)

    idx = np.searchsorted(classes, y_true)
    p = proba[np.arange(y_true.size), idx]
    # Clipping avoids log(0) which would produce inf and break evaluation numerically.
    p = np.clip(p, 1e-12, 1.0)

    return float(-np.mean(np.log(p)))