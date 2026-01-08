import numpy as np
import pytest
from sklearn.datasets import load_wine, load_iris, load_breast_cancer

from nb_forest.naive_bayes import GaussianNB

@pytest.mark.parametrize(
    "loader",
    [load_wine, load_iris, load_breast_cancer])
def test_gaussian_nb_proba_sums_to_1(loader):
    data = loader()
    X = data.data.astype(float)
    y = data.target.astype(int)

    nb = GaussianNB()
    nb.fit(X, y)
    proba = nb.predict_proba(X[:20])

    assert proba.shape == (20, len(np.unique(y)))
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)

@pytest.mark.parametrize(
    "loader",
    [load_wine, load_iris, load_breast_cancer])
def test_gaussian_nb_predict_matches_argmax_proba(loader):
    data = loader()
    X = data.data.astype(float)
    y = data.target.astype(int)

    nb = GaussianNB()
    nb.fit(X, y)

    proba = nb.predict_proba(X[:30])
    pred1 = nb.predict(X[:30])
    pred2 = nb.classes_[np.argmax(proba, axis=1)]
    assert np.array_equal(pred1, pred2)