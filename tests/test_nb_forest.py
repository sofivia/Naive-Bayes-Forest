import numpy as np
from sklearn.datasets import load_wine

from nb_forest.nb_forest import NaiveBayesForest


def test_nb_forest_fit_predict_shapes():
    data = load_wine()
    X = data.data.astype(float)
    y = data.target.astype(int)

    model = NaiveBayesForest(n_estimators=10, max_features="sqrt", weight_mode="none")
    model.fit(X, y)

    pred = model.predict(X[:15])
    proba = model.predict_proba(X[:15])

    assert pred.shape == (15,)
    assert proba.shape == (15, len(np.unique(y)))
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_nb_forest_weighted_has_nonnegative_weights():
    data = load_wine()
    X = data.data.astype(float)
    y = data.target.astype(int)

    model = NaiveBayesForest(n_estimators=12, max_features="sqrt", weight_mode="val_log_loss")
    model.fit(X, y)

    weights = np.array([m.weight for m in model.members_], dtype=float)
    assert weights.shape == (12,)
    assert np.all(weights >= 0.0)