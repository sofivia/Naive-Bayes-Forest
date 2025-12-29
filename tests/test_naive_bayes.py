import numpy as np
from sklearn.datasets import load_wine

from nb_forest.naive_bayes import GaussianNB

def test_gaussian_nb_proba_sums_to_1():
    data = load_wine()
    X = data.data.astype(float)
    y = data.target.astype(int)

    nb = GaussianNB()
    nb.fit(X, y)
    proba = nb.predict_proba(X[:20])

    assert proba.shape == (20, len(np.unique(y)))
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)

def test_gaussian_nb_predict_matches_argmax_proba():
    data = load_wine()
    X = data.data.astype(float)
    y = data.target.astype(int)

    nb = GaussianNB()
    nb.fit(X, y)

    proba = nb.predict_proba(X[:30])
    pred1 = nb.predict(X[:30])
    pred2 = nb.classes_[np.argmax(proba, axis=1)]
    assert np.array_equal(pred1, pred2)